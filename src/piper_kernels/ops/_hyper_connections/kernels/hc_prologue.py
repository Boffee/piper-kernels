"""Pure-Triton Hyper-Connections residual-combine and grouped-RMSNorm prologue kernel."""

# Triton JIT kernels do not use Python runtime type annotations or narrow signatures.
# pyright: reportArgumentType=false, reportAttributeAccessIssue=false, reportCallIssue=false
# pyright: reportGeneralTypeIssues=false, reportIndexIssue=false

from __future__ import annotations

import triton
import triton.language as tl

from piper_kernels._rms_norm.kernels import apply_rms_scale_and_gate


@triton.jit
def hc_load_with_optional_residual(
    x_ptr,
    res_ptr,
    x_row_off,
    r_row_off,
    res_scale_val,
    offs_d,
    d_mask,
    has_residual: tl.constexpr,
    has_residual_scale: tl.constexpr,
):
    """Load an HC input tile in FP32 with optional scaled in-place residual combine."""
    x_val = tl.load(x_ptr + x_row_off + offs_d, mask=d_mask, other=0.0).to(tl.float32)
    if has_residual:
        if has_residual_scale:
            x_val = x_val * res_scale_val
        r_val = tl.load(res_ptr + r_row_off + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        h_val = (r_val + x_val).to(res_ptr.dtype.element_ty)
        tl.store(res_ptr + r_row_off + offs_d, h_val, mask=d_mask)
        x_val = h_val.to(tl.float32)
    return x_val


@triton.jit
def _resolve_hc_prologue_row_offsets(
    row,
    num_groups,
    n1,
    n2,
    sx0,
    sx1,
    sx2,
    sr0,
    sr1,
    sr2,
    sw_group,
    is_2d_strided: tl.constexpr,
    has_residual_scale: tl.constexpr,
    has_weight: tl.constexpr,
    is_grouped_weight: tl.constexpr,
):
    tok_idx = (row // num_groups) if has_residual_scale else row
    if is_2d_strided:
        r_row_off = row * sr2
        x_row_off = tok_idx * sx2
    else:
        r2 = row % n2
        rem = row // n2
        r1 = rem % n1
        r0 = rem // n1
        r_row_off = r0 * sr0 + r1 * sr1 + r2 * sr2
        x_row_off = tok_idx * sx2 if has_residual_scale else (r0 * sx0 + r1 * sx1 + r2 * sx2)
    w_group_off = (row % num_groups) * sw_group if (has_weight and is_grouped_weight) else 0
    return x_row_off, r_row_off, w_group_off


@triton.jit
def hc_prologue_kernel(
    x_ptr,
    res_ptr,
    res_scale_ptr,
    w_ptr,
    y_ptr,
    hidden_dim,
    num_groups,
    n1,
    n2,
    sx0,
    sx1,
    sx2,
    sr0,
    sr1,
    sr2,
    srs_row,
    sw_group,
    sw,
    sy_row,
    eps,
    weight_offset,
    is_2d_strided: tl.constexpr,
    has_residual: tl.constexpr,
    has_residual_scale: tl.constexpr,
    res_scale_hc_sigmoid: tl.constexpr,
    has_weight: tl.constexpr,
    is_grouped_weight: tl.constexpr,
    has_weight_offset: tl.constexpr,
    single_pass: tl.constexpr,
    block_d: tl.constexpr,
    apply_norm: tl.constexpr = True,
):
    """Apply standalone HC residual combine and optional per-stream RMSNorm in FP32."""
    row = tl.program_id(0).to(tl.int64)
    y_row_off = row * sy_row
    x_row_off, r_row_off, w_group_off = _resolve_hc_prologue_row_offsets(
        row,
        num_groups,
        n1,
        n2,
        sx0,
        sx1,
        sx2,
        sr0,
        sr1,
        sr2,
        sw_group,
        is_2d_strided=is_2d_strided,
        has_residual_scale=has_residual_scale,
        has_weight=has_weight,
        is_grouped_weight=is_grouped_weight,
    )
    if has_residual_scale:
        rs_val = tl.load(res_scale_ptr + row * srs_row).to(tl.float32)
        if res_scale_hc_sigmoid:
            rs_val = 2.0 * tl.sigmoid(rs_val / tl.cast(num_groups, tl.float32))
    else:
        rs_val = 1.0

    # Use if/else (not early return) on constexpr flags so TTIR never emits unreachable
    # dead stores to y_ptr when apply_norm=False (which confuses Dynamo's TTIR mutation pass).
    if single_pass:
        offs_d = tl.arange(0, block_d).to(tl.int64)
        d_mask = offs_d < hidden_dim
        x_val = hc_load_with_optional_residual(
            x_ptr,
            res_ptr,
            x_row_off,
            r_row_off,
            rs_val,
            offs_d,
            d_mask,
            has_residual,
            has_residual_scale,
        )
        if apply_norm:
            inv_rms = tl.rsqrt(tl.sum(x_val * x_val, axis=0) / hidden_dim + eps)
            out = apply_rms_scale_and_gate(
                x_val * inv_rms,
                w_ptr,
                w_group_off,
                w_ptr,
                0,
                offs_d,
                sw,
                d_mask,
                weight_offset,
                has_weight,
                has_weight_offset,
                False,
                False,
            )
            tl.store(y_ptr + y_row_off + offs_d, out.to(y_ptr.dtype.element_ty), mask=d_mask)
    else:
        sum_sq = tl.zeros([block_d], dtype=tl.float32)
        for d_start in range(0, hidden_dim, block_d):
            offs_d = d_start + tl.arange(0, block_d).to(tl.int64)
            d_mask = offs_d < hidden_dim
            x_tile = hc_load_with_optional_residual(
                x_ptr,
                res_ptr,
                x_row_off,
                r_row_off,
                rs_val,
                offs_d,
                d_mask,
                has_residual,
                has_residual_scale,
            )
            if apply_norm:
                sum_sq += x_tile * x_tile
        if apply_norm:
            inv_rms = tl.rsqrt(tl.sum(sum_sq, axis=0) / hidden_dim + eps)
            for d_start in range(0, hidden_dim, block_d):
                offs_d = d_start + tl.arange(0, block_d).to(tl.int64)
                d_mask = offs_d < hidden_dim
                src_ptr = res_ptr if has_residual else x_ptr
                src_row_off = r_row_off if has_residual else x_row_off
                x_tile = tl.load(src_ptr + src_row_off + offs_d, mask=d_mask, other=0.0).to(
                    tl.float32
                )
                out = apply_rms_scale_and_gate(
                    x_tile * inv_rms,
                    w_ptr,
                    w_group_off,
                    w_ptr,
                    0,
                    offs_d,
                    sw,
                    d_mask,
                    weight_offset,
                    has_weight,
                    has_weight_offset,
                    False,
                    False,
                )
                tl.store(y_ptr + y_row_off + offs_d, out.to(y_ptr.dtype.element_ty), mask=d_mask)


__all__ = [
    "hc_load_with_optional_residual",
    "hc_prologue_kernel",
]
