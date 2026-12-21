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
def _apply_norm_weight_tile(
    vals,
    w_ptr,
    offs_c,
    stride_w,
    c_mask,
    norm_weight_offset,
    has_norm_weight: tl.constexpr,
):
    """Apply optional ``(weight + offset)`` RMSNorm scaling and zero masked tail lanes."""
    if has_norm_weight:
        w_vals = tl.load(w_ptr + offs_c * stride_w, mask=c_mask, other=0.0).to(tl.float32)
        vals = vals * (w_vals + norm_weight_offset)
    return tl.where(c_mask, vals, 0.0)


@triton.jit
def _resolve_int8_scale(
    row_amax,
    static_scale_ptr,
    has_static_scale: tl.constexpr,
    recip_scale: tl.constexpr,
):
    """Resolve static or clamped dynamic per-row INT8 quantization scale."""
    if has_static_scale:
        return tl.load(static_scale_ptr).to(tl.float32)
    return tl.maximum(int8_scale_from_max(row_amax, recip_scale), 1e-30)


@triton.jit
def _eval_row_chunk(
    x_row,
    base_ptr,
    d_row,
    r_row,
    o_row,
    w_ptr,
    stride_xs,
    stride_bk,
    stride_dk,
    stride_dg,
    stride_rc,
    stride_w,
    pos,
    offs_c_i32,
    eff_channels,
    kernel_size,
    group_size,
    norm_weight_offset,
    block_c: tl.constexpr,
    static_k: tl.constexpr,
    group_shift: tl.constexpr,
    has_base: tl.constexpr,
    has_residual: tl.constexpr,
    has_norm: tl.constexpr,
    has_norm_weight: tl.constexpr,
    store_out: tl.constexpr,
    do_rotate: tl.constexpr,
    convrot_group_size: tl.constexpr,
    use_warp32: tl.constexpr,
    accelerator_backend: tl.constexpr,
):
    """Evaluate one row chunk's conv (+ residual), sum_sq, and optional norm-weight + ConvRot."""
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
        offs_c_i32,
        eff_channels,
        kernel_size,
        group_size,
        block_c=block_c,
        static_k=static_k,
        group_shift=group_shift,
        has_base=has_base,
        has_residual=has_residual,
        store_out=store_out,
    )
    chunk_sq = tl.sum(vals * vals, axis=0) if has_norm else tl.full((), 0.0, dtype=tl.float32)
    if do_rotate:
        if has_norm:
            vals = _apply_norm_weight_tile(
                vals,
                w_ptr,
                offs_c_i32.to(tl.int64),
                stride_w,
                offs_c_i32 < eff_channels,
                norm_weight_offset,
                has_norm_weight=has_norm_weight,
            )
        vals = rotate_hadamard_groups(
            vals,
            block_c,
            convrot_group_size,
            normalize=True,
            use_warp32=use_warp32,
            accelerator_backend=accelerator_backend,
        )
    return vals, chunk_sq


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
    base_offs_i32 = tl.arange(0, block_c)

    if single_pass:
        mask0 = base_offs_i32 < eff_channels
        offs0 = base_offs_i32.to(tl.int64)
        # Under ConvRot, Hadamard linearity lets each chunk rotate before applying inv_rms,
        # enabling the 0 B rotation LDS 2-chunk warp32 path for 4096 < channels <= 8192.
        v0, sq0 = _eval_row_chunk(
            x_row,
            base_ptr,
            d_row,
            r_row,
            o_row,
            w_ptr,
            stride_xs,
            stride_bk,
            stride_dk,
            stride_dg,
            stride_rc,
            stride_w,
            pos,
            base_offs_i32,
            eff_channels,
            kernel_size,
            group_size,
            norm_weight_offset,
            block_c=block_c,
            static_k=static_k,
            group_shift=group_shift,
            has_base=has_base,
            has_residual=has_residual,
            has_norm=has_norm,
            has_norm_weight=has_norm_weight,
            store_out=False,
            do_rotate=is_convrot,
            convrot_group_size=convrot_group_size,
            use_warp32=use_warp32,
            accelerator_backend=accelerator_backend,
        )
        if not is_convrot:
            if has_norm:
                inv_rms = tl.rsqrt(sq0 / tl.cast(eff_channels, tl.float32) + norm_eps)
                v0 = _apply_norm_weight_tile(
                    v0 * inv_rms,
                    w_ptr,
                    offs0,
                    stride_w,
                    mask0,
                    norm_weight_offset,
                    has_norm_weight=has_norm_weight,
                )
            tl.store(o_row + offs0, v0.to(o_row.dtype.element_ty), mask=mask0)
            return

        if num_chunks == 2:
            offs1_i32 = block_c + base_offs_i32
            mask1 = offs1_i32 < eff_channels
            offs1 = offs1_i32.to(tl.int64)
            v1, sq1 = _eval_row_chunk(
                x_row,
                base_ptr,
                d_row,
                r_row,
                o_row,
                w_ptr,
                stride_xs,
                stride_bk,
                stride_dk,
                stride_dg,
                stride_rc,
                stride_w,
                pos,
                offs1_i32,
                eff_channels,
                kernel_size,
                group_size,
                norm_weight_offset,
                block_c=block_c,
                static_k=static_k,
                group_shift=group_shift,
                has_base=has_base,
                has_residual=has_residual,
                has_norm=has_norm,
                has_norm_weight=has_norm_weight,
                store_out=False,
                do_rotate=True,
                convrot_group_size=convrot_group_size,
                use_warp32=use_warp32,
                accelerator_backend=accelerator_backend,
            )
            if has_norm:
                inv_rms = tl.rsqrt((sq0 + sq1) / tl.cast(eff_channels, tl.float32) + norm_eps)
                v0 = v0 * inv_rms
                v1 = v1 * inv_rms
            row_amax = (
                tl.full((), 0.0, dtype=tl.float32)
                if has_static_scale
                else tl.maximum(tl.max(tl.abs(v0), axis=0), tl.max(tl.abs(v1), axis=0))
            )
            scale = _resolve_int8_scale(row_amax, static_scale_ptr, has_static_scale, recip_scale)
            tl.store(o_row + offs0, round_to_int8(v0 / scale), mask=mask0)
            tl.store(o_row + offs1, round_to_int8(v1 / scale), mask=mask1)
        else:
            if has_norm:
                v0 = v0 * tl.rsqrt(sq0 / tl.cast(eff_channels, tl.float32) + norm_eps)
            row_amax = (
                tl.full((), 0.0, dtype=tl.float32)
                if has_static_scale
                else tl.max(tl.abs(v0), axis=0)
            )
            scale = _resolve_int8_scale(row_amax, static_scale_ptr, has_static_scale, recip_scale)
            tl.store(o_row + offs0, round_to_int8(v0 / scale), mask=mask0)
        tl.store(scale_ptr + pid_tok, scale)
        return

    needs_first_pass: tl.constexpr = has_norm or (is_convrot and not has_static_scale)
    # Plain wide RMSNorm caches rounded conv output in o_row during Pass 1; under ConvRot prep,
    # o_row is int8 so non-residual Pass 2 re-evaluates conv from L2-hot inputs with 0 scratch.
    cache_conv_in_out: tl.constexpr = (not has_residual) and (not is_convrot)
    pass1_rotate: tl.constexpr = is_convrot and not has_static_scale

    sum_sq = tl.full((), 0.0, dtype=tl.float32)
    row_amax = tl.full((), 0.0, dtype=tl.float32)
    if needs_first_pass:
        for c_start in range(0, eff_channels, block_c):
            vals, chunk_sq = _eval_row_chunk(
                x_row,
                base_ptr,
                d_row,
                r_row,
                o_row,
                w_ptr,
                stride_xs,
                stride_bk,
                stride_dk,
                stride_dg,
                stride_rc,
                stride_w,
                pos,
                c_start + base_offs_i32,
                eff_channels,
                kernel_size,
                group_size,
                norm_weight_offset,
                block_c=block_c,
                static_k=static_k,
                group_shift=group_shift,
                has_base=has_base,
                has_residual=has_residual,
                has_norm=has_norm,
                has_norm_weight=has_norm_weight,
                store_out=cache_conv_in_out,
                do_rotate=pass1_rotate,
                convrot_group_size=convrot_group_size,
                use_warp32=use_warp32,
                accelerator_backend=accelerator_backend,
            )
            if has_norm:
                sum_sq += chunk_sq
            if pass1_rotate:
                row_amax = tl.maximum(row_amax, tl.max(tl.abs(vals), axis=0))

    inv_rms = (
        tl.rsqrt(sum_sq / tl.cast(eff_channels, tl.float32) + norm_eps)
        if has_norm
        else tl.full((), 1.0, dtype=tl.float32)
    )
    if is_convrot:
        scale = _resolve_int8_scale(
            row_amax * inv_rms, static_scale_ptr, has_static_scale, recip_scale
        )
        tl.store(scale_ptr + pid_tok, scale)
    else:
        scale = tl.full((), 1.0, dtype=tl.float32)

    reloads_global: tl.constexpr = needs_first_pass and (has_residual or cache_conv_in_out)
    if reloads_global:
        # Pass 1 stores rounded activations to res_ptr (or o_row) and Pass 2 reloads them.
        # Explicitly order global stores across warps/waves instead of relying on reductions.
        tl.debug_barrier()

    for c_start in range(0, eff_channels, block_c):
        offs_c_i32 = c_start + base_offs_i32
        c_mask = offs_c_i32 < eff_channels
        offs_c = offs_c_i32.to(tl.int64)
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
                offs_c_i32,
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
        if has_norm:
            vals = _apply_norm_weight_tile(
                vals * inv_rms,
                w_ptr,
                offs_c,
                stride_w,
                c_mask,
                norm_weight_offset,
                has_norm_weight=has_norm_weight,
            )
        if is_convrot:
            rot = rotate_hadamard_groups(
                vals,
                block_c,
                convrot_group_size,
                normalize=True,
                use_warp32=use_warp32,
                accelerator_backend=accelerator_backend,
            )
            tl.store(o_row + offs_c, round_to_int8(rot / scale), mask=c_mask)
        else:
            tl.store(o_row + offs_c, vals.to(o_row.dtype.element_ty), mask=c_mask)


__all__ = [
    "dynamic_conv1d_kernel",
    "dynamic_conv1d_row_kernel",
]
