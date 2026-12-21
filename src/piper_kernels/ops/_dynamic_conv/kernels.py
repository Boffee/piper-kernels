"""Shared pure-Triton kernels for block-local grouped dynamic causal 1-D convolution."""

# Triton JIT kernels use constexpr/layout patterns not modeled by static type stubs.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false
# pyright: reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false

from __future__ import annotations

import triton
import triton.language as tl

from piper_kernels._triton.primitives import (
    gdc_launch_dependents,
    int8_scale_from_max,
    round_to_int8,
)
from piper_kernels.weights._convrot.kernels import rotate_hadamard_groups


@triton.jit
def _load_tap_term(
    x_row,
    base_ptr,
    d_row,
    stride_xs,
    stride_bk,
    stride_dk,
    offs_c,
    g_offs,
    c_mask,
    tap,
    has_base: tl.constexpr,
):
    """Load one causal tap's ``(base + delta) * x[t - tap]`` contribution in FP32."""
    tap64 = tl.cast(tap, tl.int64)
    xt = tl.load(x_row - tap64 * stride_xs + offs_c, mask=c_mask, other=0.0).to(tl.float32)
    dt = tl.load(d_row + tap64 * stride_dk + g_offs, mask=c_mask, other=0.0).to(tl.float32)
    if has_base:
        bt = tl.load(base_ptr + tap64 * stride_bk + offs_c, mask=c_mask, other=0.0).to(tl.float32)
        return (bt + dt) * xt
    return dt * xt


@triton.jit
def _eval_conv_and_residual_tile(
    x_row,
    base_ptr,
    d_row,
    r_row,
    o_row,
    stride_xs,
    stride_bk,
    stride_dk,
    stride_dg,
    stride_rc,
    pos,
    offs_c_i32,
    channels,
    kernel_size,
    group_size,
    block_c: tl.constexpr,
    static_k: tl.constexpr,
    group_shift: tl.constexpr,
    has_base: tl.constexpr,
    has_residual: tl.constexpr,
    store_out: tl.constexpr,
):
    """Evaluate one dynamic conv channel tile, apply optional residual add, and return FP32."""
    c_mask = offs_c_i32 < channels
    offs_c = offs_c_i32.to(tl.int64)
    g_idx = ((offs_c_i32 >> group_shift) if group_shift >= 0 else (offs_c_i32 // group_size)).to(
        tl.int64
    )
    g_offs = g_idx * stride_dg

    acc = tl.zeros([block_c], dtype=tl.float32)
    if static_k > 0:
        for tap in tl.static_range(static_k):
            if tap == 0 or pos >= tap:
                term = _load_tap_term(
                    x_row,
                    base_ptr,
                    d_row,
                    stride_xs,
                    stride_bk,
                    stride_dk,
                    offs_c,
                    g_offs,
                    c_mask,
                    tap,
                    has_base=has_base,
                )
                acc = term if tap == 0 else (acc + term)
    else:
        for tap in range(tl.minimum(pos + 1, kernel_size)):
            acc += _load_tap_term(
                x_row,
                base_ptr,
                d_row,
                stride_xs,
                stride_bk,
                stride_dk,
                offs_c,
                g_offs,
                c_mask,
                tap,
                has_base=has_base,
            )

    if has_residual:
        r_ptrs = r_row + offs_c * stride_rc
        r_vals = tl.load(r_ptrs, mask=c_mask, other=0.0).to(tl.float32)
        h_vals = (r_vals + acc).to(r_row.dtype.element_ty)
        tl.store(r_ptrs, h_vals, mask=c_mask)
    else:
        # Round through input's logical dtype (not o_row, which is int8 under fused ConvRot prep).
        h_vals = acc.to(x_row.dtype.element_ty)
    if store_out:
        tl.store(o_row + offs_c, h_vals, mask=c_mask)
    return tl.where(c_mask, h_vals.to(tl.float32), 0.0)


@triton.jit
def _norm_and_rotate_tile(
    vals,
    inv_rms,
    w_ptr,
    offs_c_i32,
    eff_channels,
    stride_w,
    norm_weight_offset,
    block_c: tl.constexpr,
    has_norm: tl.constexpr,
    has_norm_weight: tl.constexpr,
    do_rotate: tl.constexpr,
    convrot_group_size: tl.constexpr,
    use_warp32: tl.constexpr,
    accelerator_backend: tl.constexpr,
):
    """Apply optional RMSNorm scaling and optional normalized ConvRot H4 rotation to one tile."""
    c_mask = offs_c_i32 < eff_channels
    if has_norm:
        vals = vals * inv_rms
        if has_norm_weight:
            w_vals = tl.load(w_ptr + offs_c_i32.to(tl.int64) * stride_w, mask=c_mask, other=0.0).to(
                tl.float32
            )
            vals = vals * (w_vals + norm_weight_offset)
        vals = tl.where(c_mask, vals, 0.0)
    if do_rotate:
        vals = rotate_hadamard_groups(
            vals,
            block_c,
            convrot_group_size,
            normalize=True,
            use_warp32=use_warp32,
            accelerator_backend=accelerator_backend,
        )
    return vals


@triton.jit
def _resolve_and_store_int8_scale(
    amax_vec,
    amax_mult,
    scale_ptr,
    pid_tok,
    static_scale_ptr,
    is_convrot: tl.constexpr,
    has_static_scale: tl.constexpr,
    recip_scale: tl.constexpr,
):
    """Resolve and store the per-row INT8 quantization scale (or return ``1.0``)."""
    if not is_convrot:
        return tl.full((), 1.0, dtype=tl.float32)
    if has_static_scale:
        scale = tl.load(static_scale_ptr).to(tl.float32)
    else:
        row_amax = tl.max(amax_vec, axis=0) * amax_mult
        scale = tl.maximum(int8_scale_from_max(row_amax, recip_scale), 1e-30)
    tl.store(scale_ptr + pid_tok, scale)
    return scale


@triton.jit
def _store_row_tile(
    o_row,
    offs_i32,
    eff_channels,
    vals,
    scale,
    is_convrot: tl.constexpr,
):
    """Quantize (when ConvRot) or cast and store one channel tile to ``o_row``."""
    out_vals = round_to_int8(vals / scale) if is_convrot else vals.to(o_row.dtype.element_ty)
    tl.store(o_row + offs_i32.to(tl.int64), out_vals, mask=offs_i32 < eff_channels)


@triton.jit
def dynamic_conv1d_kernel(
    x_ptr,
    base_ptr,
    delta_ptr,
    res_ptr,
    out_ptr,
    seq_len,
    block_size,
    channels,
    kernel_size,
    group_size,
    stride_xb,
    stride_xs,
    stride_bk,
    stride_db,
    stride_ds,
    stride_dk,
    stride_dg,
    stride_rb,
    stride_rs,
    stride_rc,
    num_c_tiles,
    block_c: tl.constexpr,
    static_k: tl.constexpr,
    group_shift: tl.constexpr,
    has_base: tl.constexpr,
    has_residual: tl.constexpr,
    store_out: tl.constexpr = True,
):
    """Channel-tiled grouped dynamic causal 1-D conv with optional in-place residual add."""
    pid = tl.program_id(0).to(tl.int64)
    num_c_tiles64 = tl.cast(num_c_tiles, tl.int64)
    pid_tok = pid // num_c_tiles64
    pid_c = (pid - pid_tok * num_c_tiles64).to(tl.int32)
    seq_len64 = tl.cast(seq_len, tl.int64)
    b = pid_tok // seq_len64
    s = pid_tok - b * seq_len64
    pos = s % tl.cast(block_size, tl.int64)

    _eval_conv_and_residual_tile(
        x_ptr + b * stride_xb + s * stride_xs,
        base_ptr,
        delta_ptr + b * stride_db + s * stride_ds,
        res_ptr + b * stride_rb + s * stride_rs,
        out_ptr + pid_tok * tl.cast(channels, tl.int64),
        stride_xs,
        stride_bk,
        stride_dk,
        stride_dg,
        stride_rc,
        pos,
        pid_c * block_c + tl.arange(0, block_c),
        channels,
        kernel_size,
        group_size,
        block_c=block_c,
        static_k=static_k,
        group_shift=group_shift,
        has_base=has_base,
        has_residual=has_residual,
        store_out=store_out,
    )


@triton.jit(do_not_specialize=["total_tokens"])
def dynamic_conv1d_row_kernel(
    x_ptr,
    base_ptr,
    delta_ptr,
    res_ptr,
    out_ptr,
    scale_ptr,
    static_scale_ptr,
    total_tokens,
    seq_len,
    block_size,
    channels,
    kernel_size,
    group_size,
    stride_xb,
    stride_xs,
    stride_bk,
    stride_db,
    stride_ds,
    stride_dk,
    stride_dg,
    stride_rb,
    stride_rs,
    stride_rc,
    w_ptr,
    stride_w,
    norm_eps,
    norm_weight_offset,
    block_c: tl.constexpr,
    static_k: tl.constexpr,
    group_shift: tl.constexpr,
    has_base: tl.constexpr,
    has_residual: tl.constexpr,
    has_norm: tl.constexpr,
    has_norm_weight: tl.constexpr,
    single_pass: tl.constexpr,
    num_chunks: tl.constexpr = 1,
    convrot_group_size: tl.constexpr = 0,
    has_static_scale: tl.constexpr = False,
    use_warp32: tl.constexpr = False,
    accelerator_backend: tl.constexpr = "cuda",
    pdl_launch_dependents: tl.constexpr = False,
):
    """Fused grouped dynamic conv + optional residual + RMSNorm + ConvRot INT8 (1- or 2-pass)."""
    gdc_launch_dependents(pdl_launch_dependents, 8)
    pid_tok = tl.program_id(0).to(tl.int64)
    if pid_tok >= total_tokens:
        return

    # Re-materialize ConvRot width alignment so dynamic shapes preserve vector loads & warp32.
    eff_channels = (
        tl.cast((tl.cast(channels, tl.uint32) // convrot_group_size) * convrot_group_size, tl.int32)
        if convrot_group_size > 0
        else channels
    )
    seq_len64 = tl.cast(seq_len, tl.int64)
    b = pid_tok // seq_len64
    s = pid_tok - b * seq_len64
    pos = s % tl.cast(block_size, tl.int64)

    x_row = x_ptr + b * stride_xb + s * stride_xs
    d_row = delta_ptr + b * stride_db + s * stride_ds
    r_row = res_ptr + b * stride_rb + s * stride_rs
    o_row = out_ptr + pid_tok * tl.cast(eff_channels, tl.int64)
    recip_scale: tl.constexpr = accelerator_backend == "hip"
    is_convrot: tl.constexpr = convrot_group_size > 0
    base_offs = tl.arange(0, block_c)

    if single_pass:
        v0 = _eval_conv_and_residual_tile(
            x_row,
            base_ptr,
            d_row,
            r_row,
            o_row,
            stride_xs,
            stride_bk,
            stride_dk,
            stride_dg,
            stride_rc,
            pos,
            base_offs,
            eff_channels,
            kernel_size,
            group_size,
            block_c=block_c,
            static_k=static_k,
            group_shift=group_shift,
            has_base=has_base,
            has_residual=has_residual,
            store_out=False,
        )
        offs1 = block_c + base_offs
        if num_chunks == 2:
            v1 = _eval_conv_and_residual_tile(
                x_row,
                base_ptr,
                d_row,
                r_row,
                o_row,
                stride_xs,
                stride_bk,
                stride_dk,
                stride_dg,
                stride_rc,
                pos,
                offs1,
                eff_channels,
                kernel_size,
                group_size,
                block_c=block_c,
                static_k=static_k,
                group_shift=group_shift,
                has_base=has_base,
                has_residual=has_residual,
                store_out=False,
            )
            sq_vec = (v0 * v0 + v1 * v1) if has_norm else v0
        else:
            v1 = v0
            sq_vec = (v0 * v0) if has_norm else v0

        inv_rms = (
            tl.rsqrt(tl.sum(sq_vec, axis=0) / tl.cast(eff_channels, tl.float32) + norm_eps)
            if has_norm
            else tl.full((), 1.0, dtype=tl.float32)
        )
        v0 = _norm_and_rotate_tile(
            v0,
            inv_rms,
            w_ptr,
            base_offs,
            eff_channels,
            stride_w,
            norm_weight_offset,
            block_c=block_c,
            has_norm=has_norm,
            has_norm_weight=has_norm_weight,
            do_rotate=is_convrot,
            convrot_group_size=convrot_group_size,
            use_warp32=use_warp32,
            accelerator_backend=accelerator_backend,
        )
        if num_chunks == 2:
            v1 = _norm_and_rotate_tile(
                v1,
                inv_rms,
                w_ptr,
                offs1,
                eff_channels,
                stride_w,
                norm_weight_offset,
                block_c=block_c,
                has_norm=has_norm,
                has_norm_weight=has_norm_weight,
                do_rotate=is_convrot,
                convrot_group_size=convrot_group_size,
                use_warp32=use_warp32,
                accelerator_backend=accelerator_backend,
            )

        amax_vec = (
            (tl.maximum(tl.abs(v0), tl.abs(v1)) if num_chunks == 2 else tl.abs(v0))
            if (is_convrot and not has_static_scale)
            else v0
        )
        scale = _resolve_and_store_int8_scale(
            amax_vec,
            tl.full((), 1.0, dtype=tl.float32),
            scale_ptr,
            pid_tok,
            static_scale_ptr,
            is_convrot=is_convrot,
            has_static_scale=has_static_scale,
            recip_scale=recip_scale,
        )
        _store_row_tile(o_row, base_offs, eff_channels, v0, scale, is_convrot=is_convrot)
        if num_chunks == 2:
            _store_row_tile(o_row, offs1, eff_channels, v1, scale, is_convrot=is_convrot)
        return

    needs_first_pass: tl.constexpr = has_norm or (is_convrot and not has_static_scale)
    # Plain wide RMSNorm caches rounded conv output in o_row during Pass 1; under ConvRot prep,
    # o_row is int8 so non-residual Pass 2 re-evaluates conv from L2-hot inputs with 0 scratch.
    cache_conv_in_out: tl.constexpr = (not has_residual) and (not is_convrot)
    pass1_rotate: tl.constexpr = is_convrot and not has_static_scale

    sum_sq_vec = tl.zeros([block_c], dtype=tl.float32)
    amax_vec = tl.zeros([block_c], dtype=tl.float32)
    if needs_first_pass:
        for c_start in range(0, eff_channels, block_c):
            offs_i32 = c_start + base_offs
            vals = _eval_conv_and_residual_tile(
                x_row,
                base_ptr,
                d_row,
                r_row,
                o_row,
                stride_xs,
                stride_bk,
                stride_dk,
                stride_dg,
                stride_rc,
                pos,
                offs_i32,
                eff_channels,
                kernel_size,
                group_size,
                block_c=block_c,
                static_k=static_k,
                group_shift=group_shift,
                has_base=has_base,
                has_residual=has_residual,
                store_out=cache_conv_in_out,
            )
            if has_norm:
                sum_sq_vec += vals * vals
            if pass1_rotate:
                # Hadamard linearity lets Pass 1 measure pre-inv_rms rotated maxima once per row.
                rot = _norm_and_rotate_tile(
                    vals,
                    tl.full((), 1.0, dtype=tl.float32),
                    w_ptr,
                    offs_i32,
                    eff_channels,
                    stride_w,
                    norm_weight_offset,
                    block_c=block_c,
                    has_norm=has_norm,
                    has_norm_weight=has_norm_weight,
                    do_rotate=True,
                    convrot_group_size=convrot_group_size,
                    use_warp32=use_warp32,
                    accelerator_backend=accelerator_backend,
                )
                amax_vec = tl.maximum(amax_vec, tl.abs(rot))

    inv_rms = (
        tl.rsqrt(tl.sum(sum_sq_vec, axis=0) / tl.cast(eff_channels, tl.float32) + norm_eps)
        if has_norm
        else tl.full((), 1.0, dtype=tl.float32)
    )
    scale = _resolve_and_store_int8_scale(
        amax_vec,
        inv_rms,
        scale_ptr,
        pid_tok,
        static_scale_ptr,
        is_convrot=is_convrot,
        has_static_scale=has_static_scale,
        recip_scale=recip_scale,
    )

    reloads_global: tl.constexpr = needs_first_pass and (has_residual or cache_conv_in_out)
    if reloads_global:
        # Pass 1 stores rounded activations to res_ptr (or o_row) and Pass 2 reloads them.
        # Explicitly order global stores across warps/waves instead of relying on reductions.
        tl.debug_barrier()

    for c_start in range(0, eff_channels, block_c):
        offs_i32 = c_start + base_offs
        c_mask = offs_i32 < eff_channels
        offs_c = offs_i32.to(tl.int64)
        if reloads_global:
            src_ptrs = (r_row + offs_c * stride_rc) if has_residual else (o_row + offs_c)
            vals = tl.load(src_ptrs, mask=c_mask, other=0.0).to(tl.float32)
        else:
            vals = _eval_conv_and_residual_tile(
                x_row,
                base_ptr,
                d_row,
                r_row,
                o_row,
                stride_xs,
                stride_bk,
                stride_dk,
                stride_dg,
                stride_rc,
                pos,
                offs_i32,
                eff_channels,
                kernel_size,
                group_size,
                block_c=block_c,
                static_k=static_k,
                group_shift=group_shift,
                has_base=has_base,
                has_residual=has_residual,
                store_out=False,
            )
        vals = _norm_and_rotate_tile(
            vals,
            inv_rms,
            w_ptr,
            offs_i32,
            eff_channels,
            stride_w,
            norm_weight_offset,
            block_c=block_c,
            has_norm=has_norm,
            has_norm_weight=has_norm_weight,
            do_rotate=is_convrot,
            convrot_group_size=convrot_group_size,
            use_warp32=use_warp32,
            accelerator_backend=accelerator_backend,
        )
        _store_row_tile(o_row, offs_i32, eff_channels, vals, scale, is_convrot=is_convrot)


__all__ = [
    "dynamic_conv1d_kernel",
    "dynamic_conv1d_row_kernel",
]
