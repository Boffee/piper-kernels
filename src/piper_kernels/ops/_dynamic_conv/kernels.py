"""Shared pure-Triton kernels for block-local grouped dynamic causal 1-D convolution."""

# Triton JIT kernels use constexpr/layout patterns not modeled by static type stubs.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false
# pyright: reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def _load_tap_term(
    x_ptr,
    base_ptr,
    delta_ptr,
    x_tok_off,
    stride_xs,
    stride_bk,
    d_tok_off,
    stride_dk,
    offs_c,
    g_offs,
    c_mask,
    tap,
    has_base: tl.constexpr,
):
    """Load one causal tap's ``(base + delta) * x[t - tap]`` contribution in FP32."""
    tap64 = tl.cast(tap, tl.int64)
    xt = tl.load(x_ptr + x_tok_off - tap64 * stride_xs + offs_c, mask=c_mask, other=0.0).to(
        tl.float32
    )
    dt = tl.load(delta_ptr + d_tok_off + tap64 * stride_dk + g_offs, mask=c_mask, other=0.0).to(
        tl.float32
    )
    if has_base:
        bt = tl.load(base_ptr + tap64 * stride_bk + offs_c, mask=c_mask, other=0.0).to(tl.float32)
        coeff = bt + dt
    else:
        coeff = dt
    return coeff * xt


@triton.jit
def _eval_dynamic_conv_tile(
    x_ptr,
    base_ptr,
    delta_ptr,
    x_tok_off,
    stride_xs,
    stride_bk,
    d_tok_off,
    stride_dk,
    stride_dg,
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
    d_unit_g: tl.constexpr,
):
    """Evaluate FP32-accumulated block-local causal dynamic conv for one channel tile."""
    g_idx_i32 = (offs_c_i32 >> group_shift) if group_shift >= 0 else (offs_c_i32 // group_size)
    g_idx = g_idx_i32.to(tl.int64)
    g_offs = g_idx if d_unit_g else (g_idx * stride_dg)

    if static_k > 0:
        acc = _load_tap_term(
            x_ptr,
            base_ptr,
            delta_ptr,
            x_tok_off,
            stride_xs,
            stride_bk,
            d_tok_off,
            stride_dk,
            offs_c,
            g_offs,
            c_mask,
            0,
            has_base=has_base,
        )
        for tap in tl.static_range(1, static_k):
            if pos >= tap:
                acc += _load_tap_term(
                    x_ptr,
                    base_ptr,
                    delta_ptr,
                    x_tok_off,
                    stride_xs,
                    stride_bk,
                    d_tok_off,
                    stride_dk,
                    offs_c,
                    g_offs,
                    c_mask,
                    tap,
                    has_base=has_base,
                )
        return acc

    acc = tl.zeros([block_c], dtype=tl.float32)
    n_taps = tl.minimum(pos + 1, kernel_size)
    for tap in range(n_taps):
        acc += _load_tap_term(
            x_ptr,
            base_ptr,
            delta_ptr,
            x_tok_off,
            stride_xs,
            stride_bk,
            d_tok_off,
            stride_dk,
            offs_c,
            g_offs,
            c_mask,
            tap,
            has_base=has_base,
        )
    return acc


@triton.jit
def _apply_residual_and_round(
    vals,
    res_ptr,
    out_ptr,
    r_tok_off,
    o_tok_off,
    offs_c,
    stride_rc,
    stride_oc,
    c_mask,
    has_residual: tl.constexpr,
    res_unit_c: tl.constexpr,
    out_unit_c: tl.constexpr,
    store_non_residual: tl.constexpr,
):
    """Apply optional in-place residual add, round to target dtype, and return masked FP32."""
    if has_residual:
        r_offs = offs_c if res_unit_c else (offs_c * stride_rc)
        r_vals = tl.load(res_ptr + r_tok_off + r_offs, mask=c_mask, other=0.0).to(tl.float32)
        h_vals = (r_vals + vals).to(res_ptr.dtype.element_ty)
        tl.store(res_ptr + r_tok_off + r_offs, h_vals, mask=c_mask)
        return tl.where(c_mask, h_vals.to(tl.float32), 0.0)
    h_vals = vals.to(out_ptr.dtype.element_ty)
    if store_non_residual:
        o_offs = offs_c if out_unit_c else (offs_c * stride_oc)
        tl.store(out_ptr + o_tok_off + o_offs, h_vals, mask=c_mask)
    return tl.where(c_mask, h_vals.to(tl.float32), 0.0)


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
    num_c_tiles,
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
    stride_ob,
    stride_os,
    stride_oc,
    block_c: tl.constexpr,
    static_k: tl.constexpr,
    group_shift: tl.constexpr,
    has_base: tl.constexpr,
    d_unit_g: tl.constexpr,
    has_residual: tl.constexpr,
    res_unit_c: tl.constexpr,
    out_unit_c: tl.constexpr,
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

    vals = _eval_dynamic_conv_tile(
        x_ptr,
        base_ptr,
        delta_ptr,
        b * stride_xb + s * stride_xs,
        stride_xs,
        stride_bk,
        b * stride_db + s * stride_ds,
        stride_dk,
        stride_dg,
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
        d_unit_g=d_unit_g,
    )
    _apply_residual_and_round(
        vals,
        res_ptr,
        out_ptr,
        b * stride_rb + s * stride_rs,
        b * stride_ob + s * stride_os,
        offs_c,
        stride_rc,
        stride_oc,
        c_mask,
        has_residual=has_residual,
        res_unit_c=res_unit_c,
        out_unit_c=out_unit_c,
        store_non_residual=True,
    )


@triton.jit
def dynamic_conv1d_norm_kernel(
    x_ptr,
    base_ptr,
    delta_ptr,
    res_ptr,
    out_ptr,
    w_ptr,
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
    stride_ob,
    stride_os,
    stride_oc,
    stride_w,
    norm_eps,
    norm_weight_offset,
    block_c: tl.constexpr,
    static_k: tl.constexpr,
    group_shift: tl.constexpr,
    has_base: tl.constexpr,
    d_unit_g: tl.constexpr,
    has_residual: tl.constexpr,
    res_unit_c: tl.constexpr,
    out_unit_c: tl.constexpr,
    has_norm_weight: tl.constexpr,
    w_unit_stride: tl.constexpr,
    single_pass: tl.constexpr,
):
    """Fused grouped dynamic conv + optional in-place residual + FP32 RMSNorm (1- or 2-pass)."""
    pid_tok = tl.program_id(0).to(tl.int64)
    seq_len64 = tl.cast(seq_len, tl.int64)
    b = pid_tok // seq_len64
    s = pid_tok - b * seq_len64
    pos = s % tl.cast(block_size, tl.int64)

    x_tok_off = b * stride_xb + s * stride_xs
    d_tok_off = b * stride_db + s * stride_ds
    r_tok_off = b * stride_rb + s * stride_rs
    o_tok_off = b * stride_ob + s * stride_os

    if single_pass:
        offs_c_i32 = tl.arange(0, block_c)
        c_mask = offs_c_i32 < channels
        offs_c = offs_c_i32.to(tl.int64)
        vals = _eval_dynamic_conv_tile(
            x_ptr,
            base_ptr,
            delta_ptr,
            x_tok_off,
            stride_xs,
            stride_bk,
            d_tok_off,
            stride_dk,
            stride_dg,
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
            d_unit_g=d_unit_g,
        )
        norm_in = _apply_residual_and_round(
            vals,
            res_ptr,
            out_ptr,
            r_tok_off,
            o_tok_off,
            offs_c,
            stride_rc,
            stride_oc,
            c_mask,
            has_residual=has_residual,
            res_unit_c=res_unit_c,
            out_unit_c=out_unit_c,
            store_non_residual=False,
        )
        inv_rms = tl.rsqrt(
            tl.sum(norm_in * norm_in, axis=0) / tl.cast(channels, tl.float32) + norm_eps
        )
        out_vals = norm_in * inv_rms
        if has_norm_weight:
            w_offs = offs_c if w_unit_stride else (offs_c * stride_w)
            w_vals = tl.load(w_ptr + w_offs, mask=c_mask, other=0.0).to(tl.float32)
            out_vals = out_vals * (w_vals + norm_weight_offset)
        o_offs = offs_c if out_unit_c else (offs_c * stride_oc)
        tl.store(out_ptr + o_tok_off + o_offs, out_vals.to(out_ptr.dtype.element_ty), mask=c_mask)
        return

    base_offs_i32 = tl.arange(0, block_c)
    sum_sq = tl.zeros([block_c], dtype=tl.float32)
    for c_start in range(0, channels, block_c):
        offs_c_i32 = c_start + base_offs_i32
        c_mask = offs_c_i32 < channels
        offs_c = offs_c_i32.to(tl.int64)
        vals = _eval_dynamic_conv_tile(
            x_ptr,
            base_ptr,
            delta_ptr,
            x_tok_off,
            stride_xs,
            stride_bk,
            d_tok_off,
            stride_dk,
            stride_dg,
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
            d_unit_g=d_unit_g,
        )
        norm_in = _apply_residual_and_round(
            vals,
            res_ptr,
            out_ptr,
            r_tok_off,
            o_tok_off,
            offs_c,
            stride_rc,
            stride_oc,
            c_mask,
            has_residual=has_residual,
            res_unit_c=res_unit_c,
            out_unit_c=out_unit_c,
            store_non_residual=True,
        )
        sum_sq += norm_in * norm_in

    inv_rms = tl.rsqrt(tl.sum(sum_sq, axis=0) / tl.cast(channels, tl.float32) + norm_eps)
    for c_start in range(0, channels, block_c):
        offs_c_i32 = c_start + base_offs_i32
        c_mask = offs_c_i32 < channels
        offs_c = offs_c_i32.to(tl.int64)
        if has_residual:
            r_offs = offs_c if res_unit_c else (offs_c * stride_rc)
            h_vals = tl.load(res_ptr + r_tok_off + r_offs, mask=c_mask, other=0.0).to(tl.float32)
        else:
            o_offs = offs_c if out_unit_c else (offs_c * stride_oc)
            h_vals = tl.load(out_ptr + o_tok_off + o_offs, mask=c_mask, other=0.0).to(tl.float32)
        out_vals = h_vals * inv_rms
        if has_norm_weight:
            w_offs = offs_c if w_unit_stride else (offs_c * stride_w)
            w_vals = tl.load(w_ptr + w_offs, mask=c_mask, other=0.0).to(tl.float32)
            out_vals = out_vals * (w_vals + norm_weight_offset)
        o_offs = offs_c if out_unit_c else (offs_c * stride_oc)
        tl.store(out_ptr + o_tok_off + o_offs, out_vals.to(out_ptr.dtype.element_ty), mask=c_mask)


__all__ = [
    "dynamic_conv1d_kernel",
    "dynamic_conv1d_norm_kernel",
]
