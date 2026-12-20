"""Shared pure-Triton kernels for block-local grouped dynamic causal 1-D convolution."""

# Triton JIT kernels use constexpr/layout patterns not modeled by static type stubs.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false
# pyright: reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false

from __future__ import annotations

import triton
import triton.language as tl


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
    offs_c,
    c_mask,
    kernel_size,
    group_size,
    block_c: tl.constexpr,
    static_k: tl.constexpr,
    group_shift: tl.constexpr,
    has_base: tl.constexpr,
    has_residual: tl.constexpr,
    store_non_residual: tl.constexpr,
):
    """Evaluate one dynamic conv channel tile, apply optional residual add, and return FP32."""
    g_idx = ((offs_c_i32 >> group_shift) if group_shift >= 0 else (offs_c_i32 // group_size)).to(
        tl.int64
    )
    g_offs = g_idx * stride_dg

    acc = tl.zeros([block_c], dtype=tl.float32)
    if static_k > 0:
        for tap in tl.static_range(static_k):
            if tap == 0:
                acc = _load_tap_term(
                    x_row,
                    base_ptr,
                    d_row,
                    stride_xs,
                    stride_bk,
                    stride_dk,
                    offs_c,
                    g_offs,
                    c_mask,
                    0,
                    has_base=has_base,
                )
            elif pos >= tap:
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
        return tl.where(c_mask, h_vals.to(tl.float32), 0.0)
    h_vals = acc.to(o_row.dtype.element_ty)
    if store_non_residual:
        tl.store(o_row + offs_c, h_vals, mask=c_mask)
    return tl.where(c_mask, h_vals.to(tl.float32), 0.0)


@triton.jit
def _store_rms_norm_tile(
    h_vals,
    inv_rms,
    o_row,
    w_ptr,
    offs_c,
    stride_w,
    c_mask,
    norm_weight_offset,
    has_norm_weight: tl.constexpr,
):
    """Scale ``h_vals`` by ``inv_rms`` and optional ``(weight + offset)`` and store to ``o_row``."""
    out_vals = h_vals * inv_rms
    if has_norm_weight:
        w_vals = tl.load(w_ptr + offs_c * stride_w, mask=c_mask, other=0.0).to(tl.float32)
        out_vals = out_vals * (w_vals + norm_weight_offset)
    tl.store(o_row + offs_c, out_vals.to(o_row.dtype.element_ty), mask=c_mask)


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

    offs_c_i32 = pid_c * block_c + tl.arange(0, block_c)
    c_mask = offs_c_i32 < channels
    offs_c = offs_c_i32.to(tl.int64)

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
        offs_c_i32,
        offs_c,
        c_mask,
        kernel_size,
        group_size,
        block_c=block_c,
        static_k=static_k,
        group_shift=group_shift,
        has_base=has_base,
        has_residual=has_residual,
        store_non_residual=True,
    )


@triton.jit
def dynamic_conv1d_norm_kernel(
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
    w_ptr,
    stride_w,
    norm_eps,
    norm_weight_offset,
    block_c: tl.constexpr,
    static_k: tl.constexpr,
    group_shift: tl.constexpr,
    has_base: tl.constexpr,
    has_residual: tl.constexpr,
    has_norm_weight: tl.constexpr,
    single_pass: tl.constexpr,
):
    """Fused grouped dynamic conv + optional in-place residual + FP32 RMSNorm (1- or 2-pass)."""
    pid_tok = tl.program_id(0).to(tl.int64)
    seq_len64 = tl.cast(seq_len, tl.int64)
    b = pid_tok // seq_len64
    s = pid_tok - b * seq_len64
    pos = s % tl.cast(block_size, tl.int64)

    x_row = x_ptr + b * stride_xb + s * stride_xs
    d_row = delta_ptr + b * stride_db + s * stride_ds
    r_row = res_ptr + b * stride_rb + s * stride_rs
    o_row = out_ptr + pid_tok * tl.cast(channels, tl.int64)

    if single_pass:
        offs_c_i32 = tl.arange(0, block_c)
        c_mask = offs_c_i32 < channels
        offs_c = offs_c_i32.to(tl.int64)
        norm_in = _eval_conv_and_residual_tile(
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
            offs_c,
            c_mask,
            kernel_size,
            group_size,
            block_c=block_c,
            static_k=static_k,
            group_shift=group_shift,
            has_base=has_base,
            has_residual=has_residual,
            store_non_residual=False,
        )
        inv_rms = tl.rsqrt(
            tl.sum(norm_in * norm_in, axis=0) / tl.cast(channels, tl.float32) + norm_eps
        )
        _store_rms_norm_tile(
            norm_in,
            inv_rms,
            o_row,
            w_ptr,
            offs_c,
            stride_w,
            c_mask,
            norm_weight_offset,
            has_norm_weight=has_norm_weight,
        )
        return

    base_offs_i32 = tl.arange(0, block_c)
    sum_sq = tl.zeros([block_c], dtype=tl.float32)
    for c_start in range(0, channels, block_c):
        offs_c_i32 = c_start + base_offs_i32
        c_mask = offs_c_i32 < channels
        offs_c = offs_c_i32.to(tl.int64)
        norm_in = _eval_conv_and_residual_tile(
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
            offs_c,
            c_mask,
            kernel_size,
            group_size,
            block_c=block_c,
            static_k=static_k,
            group_shift=group_shift,
            has_base=has_base,
            has_residual=has_residual,
            store_non_residual=True,
        )
        sum_sq += norm_in * norm_in

    inv_rms = tl.rsqrt(tl.sum(sum_sq, axis=0) / tl.cast(channels, tl.float32) + norm_eps)
    # Pass 1 stores rounded activations to res_ptr (or out_ptr) and Pass 2 reloads them.
    # Explicitly order global stores across warps/waves instead of relying on tl.sum's barrier.
    tl.debug_barrier()
    for c_start in range(0, channels, block_c):
        offs_c_i32 = c_start + base_offs_i32
        c_mask = offs_c_i32 < channels
        offs_c = offs_c_i32.to(tl.int64)
        src_ptrs = (r_row + offs_c * stride_rc) if has_residual else (o_row + offs_c)
        h_vals = tl.load(src_ptrs, mask=c_mask, other=0.0).to(tl.float32)
        _store_rms_norm_tile(
            h_vals,
            inv_rms,
            o_row,
            w_ptr,
            offs_c,
            stride_w,
            c_mask,
            norm_weight_offset,
            has_norm_weight=has_norm_weight,
        )


__all__ = [
    "dynamic_conv1d_kernel",
    "dynamic_conv1d_norm_kernel",
]
