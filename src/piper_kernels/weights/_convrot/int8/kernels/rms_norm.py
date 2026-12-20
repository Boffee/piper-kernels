"""Pure Triton fused RMSNorm, collective all-reduce, ConvRot, and INT8 quantization kernels."""

# Triton's constexpr annotations reject the Python literals its JIT accepts, and its
# launcher accepts compile-time options outside its Python signature.
# pyright: reportArgumentType=false, reportCallIssue=false, reportInvalidTypeForm=false

from __future__ import annotations

import triton
import triton.language as tl

from piper_kernels._rms_norm.kernels import (
    apply_rms_norm_residual_tile,
    compute_row_inv_rms_two_pass,
    eval_norm_gate,
    load_scaled_optional_residual_tile,
)
from piper_kernels._triton.collectives import (
    _advance_step,
    _all_reduce_canonical_sum,
    _all_reduce_single_chunk_exchange,
    _tile_offs,
)
from piper_kernels._triton.primitives import gdc_launch_dependents, int8_scale_from_max
from piper_kernels.weights._convrot.kernels import rotate_hadamard_groups

from .quantize import quantize_int8


@triton.jit
def _load_norm_gate_act(
    gate_ptr,
    g_row_off,
    offs_i64,
    mask,
    gate_is_sigmoid: tl.constexpr,
    gate_broadcast_width: tl.constexpr = 1,
):
    g_offs = offs_i64 if gate_broadcast_width == 1 else (offs_i64 // gate_broadcast_width)
    g_vals = tl.load(gate_ptr + g_row_off + g_offs, mask=mask, other=0.0).to(tl.float32)
    return eval_norm_gate(g_vals, gate_is_sigmoid)


@triton.jit
def _apply_norm_scale_gate(
    vals,
    w_ptr,
    w_group_off,
    gate_ptr,
    g_row_off,
    offs_i64,
    sw,
    mask,
    weight_offset,
    has_norm_weight: tl.constexpr,
    has_norm_weight_offset: tl.constexpr,
    has_norm_gate: tl.constexpr,
    gate_is_sigmoid: tl.constexpr,
    gate_broadcast_width: tl.constexpr = 1,
):
    if has_norm_weight:
        w_vals = tl.load(w_ptr + w_group_off + offs_i64 * sw, mask=mask, other=0.0).to(tl.float32)
        if has_norm_weight_offset:
            w_vals = w_vals + weight_offset
        vals = vals * w_vals
    if has_norm_gate:
        vals = vals * _load_norm_gate_act(
            gate_ptr, g_row_off, offs_i64, mask, gate_is_sigmoid, gate_broadcast_width
        )
    return tl.where(mask, vals, 0.0)


@triton.jit
def _norm_rotate_quantize_tile(
    vals,
    res_ptr,
    w_ptr,
    w_group_off,
    gate_ptr,
    norm_out_ptr,
    q_ptr,
    scale_ptr,
    static_scale_ptr,
    row,
    row_width,
    r_row_stride,
    g_row_stride,
    n_row_stride,
    offs_i64,
    sw,
    mask,
    eps,
    weight_offset,
    in_w_ptr,
    in_sw,
    in_eps,
    in_weight_offset,
    group_size: tl.constexpr,
    has_residual: tl.constexpr,
    has_rms_norm: tl.constexpr,
    has_norm_weight: tl.constexpr,
    has_norm_weight_offset: tl.constexpr,
    has_norm_gate: tl.constexpr,
    gate_is_sigmoid: tl.constexpr,
    has_norm_out: tl.constexpr,
    has_static_scale: tl.constexpr,
    block_k: tl.constexpr,
    accelerator_backend: tl.constexpr,
    reciprocal_scale: tl.constexpr,
    gate_broadcast_width: tl.constexpr = 1,
    use_warp32: tl.constexpr = False,
    norm_before_gate: tl.constexpr = True,
    has_input_norm: tl.constexpr = False,
    has_input_norm_weight: tl.constexpr = False,
    in_w_is_unit_stride: tl.constexpr = False,
):
    """Apply optional input norm, residual add, RMSNorm, gate, ConvRot, and INT8 quantize."""
    vals = apply_rms_norm_residual_tile(
        vals,
        res_ptr,
        row * r_row_stride,
        in_w_ptr,
        offs_i64,
        in_sw,
        mask,
        row_width,
        in_eps,
        in_weight_offset,
        has_input_norm=has_input_norm,
        has_input_norm_weight=has_input_norm_weight,
        has_residual=has_residual,
        in_w_is_unit_stride=in_w_is_unit_stride,
    )
    if has_rms_norm:
        if has_norm_gate and not norm_before_gate:
            vals = vals * _load_norm_gate_act(
                gate_ptr,
                row * g_row_stride,
                offs_i64,
                mask,
                gate_is_sigmoid,
                gate_broadcast_width,
            )
        vals = tl.where(mask, vals, 0.0)
        inv_rms = tl.rsqrt(tl.sum(vals * vals, axis=0) / tl.cast(row_width, tl.float32) + eps)
        vals = vals * inv_rms
    if has_rms_norm or has_norm_gate:
        vals = _apply_norm_scale_gate(
            vals,
            w_ptr,
            w_group_off,
            gate_ptr,
            row * g_row_stride,
            offs_i64,
            sw,
            mask,
            weight_offset,
            has_norm_weight,
            has_norm_weight_offset,
            has_norm_gate and (norm_before_gate or not has_rms_norm),
            gate_is_sigmoid,
            gate_broadcast_width,
        )
        if has_norm_out:
            tl.store(
                norm_out_ptr + row * n_row_stride + offs_i64,
                vals.to(norm_out_ptr.dtype.element_ty),
                mask=mask,
            )
    else:
        vals = tl.where(mask, vals, 0.0)
    rotated = rotate_hadamard_groups(
        vals,
        block_k,
        group_size,
        normalize=True,
        use_warp32=use_warp32,
        accelerator_backend=accelerator_backend,
    )
    if has_static_scale:
        scale = tl.load(static_scale_ptr)
    else:
        row_amax = tl.max(tl.abs(rotated), axis=0)
        scale = tl.maximum(int8_scale_from_max(row_amax, reciprocal_scale), 1e-30)
    quantized = quantize_int8(rotated, scale)
    tl.store(q_ptr + row * tl.cast(row_width, tl.int64) + offs_i64, quantized, mask=mask)
    tl.store(scale_ptr + row, scale)


@triton.jit
def _rms_norm_rotate_quantize_two_pass(
    x_ptr,
    res_ptr,
    w_ptr,
    w_group_off,
    gate_ptr,
    norm_out_ptr,
    q_ptr,
    scale_ptr,
    static_scale_ptr,
    row,
    row_width,
    x_row_off,
    r_row_off,
    g_row_off,
    n_row_off,
    out_row_off,
    sw,
    eps,
    weight_offset,
    in_w_ptr,
    in_sw,
    in_eps,
    in_weight_offset,
    group_size: tl.constexpr,
    has_residual: tl.constexpr,
    has_rms_norm: tl.constexpr,
    has_norm_weight: tl.constexpr,
    has_norm_weight_offset: tl.constexpr,
    has_norm_gate: tl.constexpr,
    gate_is_sigmoid: tl.constexpr,
    has_norm_out: tl.constexpr,
    has_static_scale: tl.constexpr,
    block_k: tl.constexpr,
    accelerator_backend: tl.constexpr,
    reciprocal_scale: tl.constexpr,
    gate_broadcast_width: tl.constexpr = 1,
    use_warp32: tl.constexpr = False,
    norm_before_gate: tl.constexpr = True,
    has_input_norm: tl.constexpr = False,
    has_input_norm_weight: tl.constexpr = False,
):
    # Linearity of Hadamard rotation lets Pass 1 measure the unnormalized rotated row maximum
    # alongside sum_sq, then scale by inv_rms once before Pass 2 quantizes. When neither
    # RMSNorm nor dynamic scaling needs a row reduction, stream in a single pass instead.
    needs_first_pass = has_rms_norm or not has_static_scale
    chunk_offsets = tl.arange(0, block_k)
    in_inv_rms = (
        compute_row_inv_rms_two_pass(x_ptr, x_row_off, row_width, in_eps, block_k)
        if has_input_norm
        else tl.full((), 1.0, dtype=tl.float32)
    )
    sum_sq = tl.full((), 0.0, dtype=tl.float32)
    row_amax = tl.full((), 0.0, dtype=tl.float32)
    if needs_first_pass:
        for chunk_start in range(0, row_width, block_k):
            offs = chunk_start + chunk_offsets
            offs_i64 = offs.to(tl.int64)
            mask = offs < row_width
            vals = load_scaled_optional_residual_tile(
                x_ptr,
                res_ptr,
                in_w_ptr,
                x_row_off,
                r_row_off,
                offs_i64,
                in_sw,
                mask,
                in_inv_rms,
                in_weight_offset,
                has_input_norm=has_input_norm,
                has_input_norm_weight=has_input_norm_weight,
                has_residual=has_residual,
            )
            if has_rms_norm:
                if has_norm_gate and not norm_before_gate:
                    vals = vals * _load_norm_gate_act(
                        gate_ptr, g_row_off, offs_i64, mask, gate_is_sigmoid, gate_broadcast_width
                    )
                vals = tl.where(mask, vals, 0.0)
                sum_sq += tl.sum(vals * vals, axis=0)
            if not has_static_scale:
                y_vals = (
                    _apply_norm_scale_gate(
                        vals,
                        w_ptr,
                        w_group_off,
                        gate_ptr,
                        g_row_off,
                        offs_i64,
                        sw,
                        mask,
                        weight_offset,
                        has_norm_weight,
                        has_norm_weight_offset,
                        has_norm_gate and (norm_before_gate or not has_rms_norm),
                        gate_is_sigmoid,
                        gate_broadcast_width,
                    )
                    if (has_rms_norm or has_norm_gate)
                    else tl.where(mask, vals, 0.0)
                )
                rot = rotate_hadamard_groups(
                    y_vals,
                    block_k,
                    group_size,
                    normalize=True,
                    use_warp32=use_warp32,
                    accelerator_backend=accelerator_backend,
                )
                row_amax = tl.maximum(row_amax, tl.max(tl.abs(rot), axis=0))

    inv_rms = (
        tl.rsqrt(sum_sq / row_width + eps) if has_rms_norm else tl.full((), 1.0, dtype=tl.float32)
    )
    if has_static_scale:
        scale = tl.load(static_scale_ptr)
    else:
        scale = tl.maximum(int8_scale_from_max(row_amax * inv_rms, reciprocal_scale), 1e-30)
    tl.store(scale_ptr + row, scale)

    if needs_first_pass and has_residual:
        # Pass 1 stores updated residuals to res_ptr and Pass 2 reloads res_ptr.
        # Triton may assign different CTA thread layouts to the store and reload
        # (e.g. sizePerThread=[1] vs [8] on strided rows), so explicitly order
        # global stores across warps/waves rather than relying on reduction barriers.
        tl.debug_barrier()

    src_ptr = res_ptr if has_residual else x_ptr
    src_row_off = r_row_off if has_residual else x_row_off
    for chunk_start in range(0, row_width, block_k):
        offs = chunk_start + chunk_offsets
        offs_i64 = offs.to(tl.int64)
        mask = offs < row_width
        if needs_first_pass:
            vals = tl.load(src_ptr + src_row_off + offs_i64, mask=mask, other=0.0).to(tl.float32)
        else:
            vals = load_scaled_optional_residual_tile(
                x_ptr,
                res_ptr,
                in_w_ptr,
                x_row_off,
                r_row_off,
                offs_i64,
                in_sw,
                mask,
                in_inv_rms,
                in_weight_offset,
                has_input_norm=has_input_norm,
                has_input_norm_weight=has_input_norm_weight,
                has_residual=has_residual,
            )
        if has_rms_norm:
            if has_norm_gate and not norm_before_gate:
                vals = vals * _load_norm_gate_act(
                    gate_ptr, g_row_off, offs_i64, mask, gate_is_sigmoid, gate_broadcast_width
                )
            vals = vals * inv_rms
        if has_rms_norm or has_norm_gate:
            vals = _apply_norm_scale_gate(
                vals,
                w_ptr,
                w_group_off,
                gate_ptr,
                g_row_off,
                offs_i64,
                sw,
                mask,
                weight_offset,
                has_norm_weight,
                has_norm_weight_offset,
                has_norm_gate and (norm_before_gate or not has_rms_norm),
                gate_is_sigmoid,
                gate_broadcast_width,
            )
            if has_norm_out:
                tl.store(
                    norm_out_ptr + n_row_off + offs_i64,
                    vals.to(norm_out_ptr.dtype.element_ty),
                    mask=mask,
                )
        else:
            vals = tl.where(mask, vals, 0.0)
        rot = rotate_hadamard_groups(
            vals,
            block_k,
            group_size,
            normalize=True,
            use_warp32=use_warp32,
            accelerator_backend=accelerator_backend,
        )
        quantized = quantize_int8(rot, scale)
        tl.store(q_ptr + out_row_off + offs_i64, quantized, mask=mask)


@triton.jit
def _grouped_in_row_single_pass(
    x_ptr,
    res_ptr,
    w_ptr,
    gate_ptr,
    norm_out_ptr,
    q_ptr,
    scale_ptr,
    static_scale_ptr,
    row,
    num_groups,
    group_dim,
    x_row_off,
    r_row_off,
    g_row_off,
    n_row_off,
    out_row_off,
    sw_group,
    sw,
    eps,
    weight_offset,
    group_size: tl.constexpr,
    has_residual: tl.constexpr,
    has_rms_norm: tl.constexpr,
    has_norm_weight: tl.constexpr,
    has_norm_weight_offset: tl.constexpr,
    has_norm_gate: tl.constexpr,
    gate_is_sigmoid: tl.constexpr,
    has_norm_out: tl.constexpr,
    has_static_scale: tl.constexpr,
    block_g: tl.constexpr,
    block_k: tl.constexpr,
    accelerator_backend: tl.constexpr,
    reciprocal_scale: tl.constexpr,
    use_warp32: tl.constexpr = False,
    norm_before_gate: tl.constexpr = True,
):
    """Single-pass grouped RMSNorm + ConvRot + INT8 for rows with ``block_g * block_k <= 8192``."""
    offs_g = tl.arange(0, block_g)[:, None]
    offs_h = tl.arange(0, block_k)[None, :]
    mask = (offs_g < num_groups) & (offs_h < group_dim)
    elem_off = offs_g.to(tl.int64) * group_dim + offs_h.to(tl.int64)

    vals = tl.load(x_ptr + x_row_off + elem_off, mask=mask, other=0.0).to(tl.float32)
    if has_residual:
        r_vals = tl.load(res_ptr + r_row_off + elem_off, mask=mask, other=0.0).to(tl.float32)
        h_vals = (vals + r_vals).to(res_ptr.dtype.element_ty)
        tl.store(res_ptr + r_row_off + elem_off, h_vals, mask=mask)
        vals = h_vals.to(tl.float32)
    vals = tl.where(mask, vals, 0.0)
    if has_rms_norm:
        if has_norm_gate and not norm_before_gate:
            vals = tl.where(
                mask,
                vals * _load_norm_gate_act(gate_ptr, g_row_off, elem_off, mask, gate_is_sigmoid),
                0.0,
            )
        inv_rms = tl.rsqrt(tl.sum(vals * vals, axis=1) / group_dim + eps)[:, None]
        vals = vals * inv_rms
        if has_norm_weight:
            w_off = offs_g.to(tl.int64) * sw_group + offs_h.to(tl.int64) * sw
            w_vals = tl.load(w_ptr + w_off, mask=mask, other=0.0).to(tl.float32)
            if has_norm_weight_offset:
                w_vals = w_vals + weight_offset
            vals = vals * w_vals
        if has_norm_gate and norm_before_gate:
            vals = vals * _load_norm_gate_act(gate_ptr, g_row_off, elem_off, mask, gate_is_sigmoid)
        vals = tl.where(mask, vals, 0.0)
        if has_norm_out:
            tl.store(
                norm_out_ptr + n_row_off + elem_off,
                vals.to(norm_out_ptr.dtype.element_ty),
                mask=mask,
            )

    # Precondition checked at launch: either group_size divides both group_dim and block_k,
    # or group_dim divides group_size with block_k == group_dim and (num_groups * group_dim)
    # divisible by group_size, so Hadamard groups never straddle valid/masked boundaries.
    flat = tl.reshape(vals, (block_g * block_k,))
    rot_flat = rotate_hadamard_groups(
        flat,
        block_g * block_k,
        group_size,
        normalize=True,
        use_warp32=use_warp32,
        accelerator_backend=accelerator_backend,
    )
    rotated = tl.reshape(rot_flat, (block_g, block_k))
    if has_static_scale:
        scale = tl.load(static_scale_ptr)
    else:
        row_amax = tl.max(tl.abs(rotated))
        scale = tl.maximum(int8_scale_from_max(row_amax, reciprocal_scale), 1e-30)
    quantized = quantize_int8(rotated, scale)
    tl.store(q_ptr + out_row_off + elem_off, quantized, mask=mask)
    tl.store(scale_ptr + row, scale)


@triton.jit(do_not_specialize=["rows"])
def convrot_int8_rms_norm_rotate_quantize_rows_kernel(
    x_ptr,
    res_ptr,
    w_ptr,
    gate_ptr,
    norm_out_ptr,
    q_ptr,
    scale_ptr,
    static_scale_ptr,
    rows,
    row_width,
    num_groups,
    group_dim,
    sx_row,
    sr_row,
    sw_group,
    sw,
    sg_row,
    sn_row,
    eps,
    weight_offset,
    in_w_ptr,
    in_sw,
    in_eps,
    in_weight_offset,
    group_size: tl.constexpr,
    has_residual: tl.constexpr,
    has_rms_norm: tl.constexpr,
    has_norm_weight: tl.constexpr,
    is_grouped_weight: tl.constexpr,
    grouped_in_row: tl.constexpr,
    has_norm_weight_offset: tl.constexpr,
    has_norm_gate: tl.constexpr,
    gate_is_sigmoid: tl.constexpr,
    has_norm_out: tl.constexpr,
    has_static_scale: tl.constexpr,
    single_pass: tl.constexpr,
    block_g: tl.constexpr,
    block_k: tl.constexpr,
    accelerator_backend: tl.constexpr,
    reciprocal_scale: tl.constexpr = False,
    all_row_contiguous: tl.constexpr = False,
    gate_broadcast_width: tl.constexpr = 1,
    use_warp32: tl.constexpr = False,
    pdl_launch_dependents: tl.constexpr = False,
    norm_before_gate: tl.constexpr = True,
    has_input_norm: tl.constexpr = False,
    has_input_norm_weight: tl.constexpr = False,
):
    """Fuse optional sandwich RMSNorm, residual add, input gate, ConvRot, and INT8 quantize."""
    gdc_launch_dependents(pdl_launch_dependents, 8)
    row = tl.program_id(0).to(tl.int64)
    if row >= rows:
        return
    # ConvRot validates row_width % group_size == 0. For grouped_in_row with group_dim <
    # group_size, group_dim == block_k (a power-of-2 divisor of group_size); otherwise
    # group_dim % group_size == 0. Re-materializing that alignment preserves 128-bit vector
    # loads/stores and FP32 reduction layout under torch.compile(dynamic=True).
    aligned_width = tl.cast((tl.cast(row_width, tl.uint32) // group_size) * group_size, tl.int32)
    if grouped_in_row and block_k < group_size:
        aligned_group_dim = tl.full((), block_k, tl.int32)
    else:
        aligned_group_dim = tl.cast(
            (tl.cast(group_dim, tl.uint32) // group_size) * group_size, tl.int32
        )
    width_i64 = tl.cast(aligned_width, tl.int64)
    x_row_stride = width_i64 if all_row_contiguous else tl.cast(sx_row, tl.int64)
    r_row_stride = width_i64 if all_row_contiguous else tl.cast(sr_row, tl.int64)
    g_row_stride = (
        (width_i64 if gate_broadcast_width == 1 else (width_i64 // gate_broadcast_width))
        if all_row_contiguous
        else tl.cast(sg_row, tl.int64)
    )
    n_row_stride = width_i64 if all_row_contiguous else tl.cast(sn_row, tl.int64)
    aligned_sw_group = (
        tl.cast(aligned_group_dim, tl.int64) if all_row_contiguous else tl.cast(sw_group, tl.int64)
    )
    x_row_off = row * x_row_stride

    if grouped_in_row:
        _grouped_in_row_single_pass(
            x_ptr,
            res_ptr,
            w_ptr,
            gate_ptr,
            norm_out_ptr,
            q_ptr,
            scale_ptr,
            static_scale_ptr,
            row,
            num_groups,
            aligned_group_dim,
            x_row_off,
            row * r_row_stride,
            row * g_row_stride,
            row * n_row_stride,
            row * width_i64,
            aligned_sw_group,
            sw,
            eps,
            weight_offset,
            group_size=group_size,
            has_residual=has_residual,
            has_rms_norm=has_rms_norm,
            has_norm_weight=has_norm_weight,
            has_norm_weight_offset=has_norm_weight_offset,
            has_norm_gate=has_norm_gate,
            gate_is_sigmoid=gate_is_sigmoid,
            has_norm_out=has_norm_out,
            has_static_scale=has_static_scale,
            block_g=block_g,
            block_k=block_k,
            accelerator_backend=accelerator_backend,
            reciprocal_scale=reciprocal_scale,
            use_warp32=use_warp32,
            norm_before_gate=norm_before_gate,
        )
    else:
        w_group_off = (
            (row % num_groups) * aligned_sw_group if (has_norm_weight and is_grouped_weight) else 0
        )
        if single_pass:
            offs = tl.arange(0, block_k)
            offs_i64 = offs.to(tl.int64)
            mask = offs < aligned_width
            vals = tl.load(x_ptr + x_row_off + offs_i64, mask=mask, other=0.0).to(tl.float32)
            _norm_rotate_quantize_tile(
                vals,
                res_ptr,
                w_ptr,
                w_group_off,
                gate_ptr,
                norm_out_ptr,
                q_ptr,
                scale_ptr,
                static_scale_ptr,
                row,
                aligned_width,
                r_row_stride,
                g_row_stride,
                n_row_stride,
                offs_i64,
                sw,
                mask,
                eps,
                weight_offset,
                in_w_ptr,
                in_sw,
                in_eps,
                in_weight_offset,
                group_size=group_size,
                has_residual=has_residual,
                has_rms_norm=has_rms_norm,
                has_norm_weight=has_norm_weight,
                has_norm_weight_offset=has_norm_weight_offset,
                has_norm_gate=has_norm_gate,
                gate_is_sigmoid=gate_is_sigmoid,
                has_norm_out=has_norm_out,
                has_static_scale=has_static_scale,
                block_k=block_k,
                accelerator_backend=accelerator_backend,
                reciprocal_scale=reciprocal_scale,
                gate_broadcast_width=gate_broadcast_width,
                use_warp32=use_warp32,
                norm_before_gate=norm_before_gate,
                has_input_norm=has_input_norm,
                has_input_norm_weight=has_input_norm_weight,
            )
        else:
            _rms_norm_rotate_quantize_two_pass(
                x_ptr,
                res_ptr,
                w_ptr,
                w_group_off,
                gate_ptr,
                norm_out_ptr,
                q_ptr,
                scale_ptr,
                static_scale_ptr,
                row,
                aligned_width,
                x_row_off,
                row * r_row_stride,
                row * g_row_stride,
                row * n_row_stride,
                row * width_i64,
                sw,
                eps,
                weight_offset,
                in_w_ptr,
                in_sw,
                in_eps,
                in_weight_offset,
                group_size=group_size,
                has_residual=has_residual,
                has_rms_norm=has_rms_norm,
                has_norm_weight=has_norm_weight,
                has_norm_weight_offset=has_norm_weight_offset,
                has_norm_gate=has_norm_gate,
                gate_is_sigmoid=gate_is_sigmoid,
                has_norm_out=has_norm_out,
                has_static_scale=has_static_scale,
                block_k=block_k,
                accelerator_backend=accelerator_backend,
                reciprocal_scale=reciprocal_scale,
                gate_broadcast_width=gate_broadcast_width,
                use_warp32=use_warp32,
                norm_before_gate=norm_before_gate,
                has_input_norm=has_input_norm,
                has_input_norm_weight=has_input_norm_weight,
            )


@triton.jit(
    do_not_specialize=(
        "x_ptr",
        "res_ptr",
        "w_ptr",
        "gate_ptr",
        "norm_out_ptr",
        "q_ptr",
        "scale_ptr",
        "static_scale_ptr",
        "data_ptrs_ptr",
        "flag_ptrs_ptr",
        "state_ptr",
        "rank",
        "rows",
        "row_units",
        "slot_units",
        "row_slot_units",
        "flag_row_stride",
        "sr_row",
        "sw",
        "sg_row",
        "sn_row",
        "timeout_ns",
        "in_w_ptr",
        "in_sw",
    ),
)
def convrot_int8_all_reduce_rms_norm_rotate_quantize_rows_kernel(
    x_ptr,
    res_ptr,
    w_ptr,
    gate_ptr,
    norm_out_ptr,
    q_ptr,
    scale_ptr,
    static_scale_ptr,
    data_ptrs_ptr,
    flag_ptrs_ptr,
    state_ptr,
    rank: tl.int32,
    rows: tl.int32,
    row_units: tl.int32,
    slot_units: tl.int64,
    row_slot_units: tl.int32,
    flag_row_stride: tl.int32,
    sr_row: tl.int64,
    sw: tl.int64,
    sg_row: tl.int64,
    sn_row: tl.int64,
    eps,
    weight_offset,
    timeout_ns: tl.int64,
    in_w_ptr,
    in_sw: tl.int64,
    in_eps,
    in_weight_offset,
    group_size: tl.constexpr,
    world_size: tl.constexpr,
    num_slots: tl.constexpr,
    block_k: tl.constexpr,
    vec_elems: tl.constexpr,
    is_p2p_push: tl.constexpr,
    is_vec16: tl.constexpr,
    has_residual: tl.constexpr,
    has_rms_norm: tl.constexpr,
    has_norm_weight: tl.constexpr,
    has_norm_weight_offset: tl.constexpr,
    has_norm_gate: tl.constexpr,
    gate_is_sigmoid: tl.constexpr,
    has_norm_out: tl.constexpr,
    has_static_scale: tl.constexpr,
    accelerator_backend: tl.constexpr,
    reciprocal_scale: tl.constexpr = False,
    use_warp32: tl.constexpr = False,
    pdl_launch_dependents: tl.constexpr = False,
    norm_before_gate: tl.constexpr = True,
    has_input_norm: tl.constexpr = False,
    has_input_norm_weight: tl.constexpr = False,
    in_w_is_unit_stride: tl.constexpr = False,
):
    """Single-CTA/row fused ``all_reduce + sandwich norm + ConvRot + INT8``."""
    if tl.load(state_ptr + 2) != 0:
        return

    pid = tl.program_id(0)
    row = pid.to(tl.int64)
    base_step = tl.load(state_ptr) + 1
    elem_ty = x_ptr.dtype.element_ty
    elem_ptr_ty = tl.pointer_type(elem_ty)
    unit_scale = vec_elems if is_vec16 else 1
    row_width = tl.cast(row_units, tl.int64) * unit_scale
    slot_elems = tl.cast(slot_units, tl.int64) * unit_scale
    row_stride_slot = tl.cast(row_slot_units, tl.int64) * vec_elems

    offs = _tile_offs(0, block_k, vec_elems, is_vec16)
    mask = offs < row_width
    x_row_off = row * row_width
    row_slot_off = row * row_stride_slot

    ok, x, slot_base_row = _all_reduce_single_chunk_exchange(
        x_ptr + x_row_off,
        data_ptrs_ptr,
        flag_ptrs_ptr,
        pid,
        base_step,
        row_slot_off,
        offs,
        mask,
        slot_elems,
        timeout_ns,
        rank,
        flag_row_stride,
        elem_ptr_ty,
        world_size,
        num_slots,
        vec_elems,
        is_p2p_push,
        is_vec16,
    )
    if ok:
        acc = _all_reduce_canonical_sum(
            x,
            data_ptrs_ptr,
            slot_base_row,
            offs,
            mask,
            slot_elems,
            rank,
            elem_ptr_ty,
            world_size,
            vec_elems,
            is_p2p_push,
            is_vec16,
        )
        vals = acc.to(elem_ty).to(tl.float32)
        _norm_rotate_quantize_tile(
            vals,
            res_ptr,
            w_ptr,
            0,
            gate_ptr,
            norm_out_ptr,
            q_ptr,
            scale_ptr,
            static_scale_ptr,
            row,
            row_width,
            sr_row,
            sg_row,
            sn_row,
            offs,
            sw,
            mask,
            eps,
            weight_offset,
            in_w_ptr,
            in_sw,
            in_eps,
            in_weight_offset,
            group_size=group_size,
            has_residual=has_residual,
            has_rms_norm=has_rms_norm,
            has_norm_weight=has_norm_weight,
            has_norm_weight_offset=has_norm_weight_offset,
            has_norm_gate=has_norm_gate,
            gate_is_sigmoid=gate_is_sigmoid,
            has_norm_out=has_norm_out,
            has_static_scale=has_static_scale,
            block_k=block_k,
            accelerator_backend=accelerator_backend,
            reciprocal_scale=reciprocal_scale,
            use_warp32=use_warp32,
            norm_before_gate=norm_before_gate,
            has_input_norm=has_input_norm,
            has_input_norm_weight=has_input_norm_weight,
            in_w_is_unit_stride=in_w_is_unit_stride,
        )
    else:
        tl.atomic_store(state_ptr + 2, base_step, sem="release", scope="gpu")

    _advance_step(state_ptr, base_step, rows)
    gdc_launch_dependents(pdl_launch_dependents)


__all__ = [
    "convrot_int8_all_reduce_rms_norm_rotate_quantize_rows_kernel",
    "convrot_int8_rms_norm_rotate_quantize_rows_kernel",
]
