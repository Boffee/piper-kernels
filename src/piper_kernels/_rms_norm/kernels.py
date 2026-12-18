"""Pure-Triton single-stream generalized RMSNorm kernels and reusable fusion helpers."""

# Triton JIT kernels do not use Python runtime type annotations or narrow signatures.
# pyright: reportArgumentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def _load_optional_residual(
    x_ptr,
    res_ptr,
    x_row_off,
    r_row_off,
    offs_d,
    d_mask,
    has_residual: tl.constexpr,
):
    """Load an input tile in FP32 with optional single-stream in-place residual addition."""
    x_val = tl.load(x_ptr + x_row_off + offs_d, mask=d_mask, other=0.0).to(tl.float32)
    if has_residual:
        r_val = tl.load(res_ptr + r_row_off + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        h_val = (r_val + x_val).to(res_ptr.dtype.element_ty)
        tl.store(res_ptr + r_row_off + offs_d, h_val, mask=d_mask)
        x_val = h_val.to(tl.float32)
    return x_val


@triton.jit
def eval_norm_gate(g_val, gate_is_sigmoid: tl.constexpr):
    """Evaluate FP32 RMSNorm gate activation (``sigmoid(g)`` or ``silu(g)``)."""
    return tl.sigmoid(g_val) if gate_is_sigmoid else (g_val * tl.sigmoid(g_val))


@triton.jit
def _load_gate_act(
    gate_ptr,
    g_row_off,
    offs_d,
    d_mask,
    gate_is_sigmoid: tl.constexpr,
):
    g_val = tl.load(gate_ptr + g_row_off + offs_d, mask=d_mask, other=0.0).to(tl.float32)
    return eval_norm_gate(g_val, gate_is_sigmoid)


@triton.jit
def apply_rms_scale_and_gate(
    out,
    w_ptr,
    w_group_off,
    gate_ptr,
    g_row_off,
    offs_d,
    sw,
    d_mask,
    weight_offset,
    has_weight: tl.constexpr,
    has_weight_offset: tl.constexpr,
    has_gate: tl.constexpr,
    gate_is_sigmoid: tl.constexpr,
):
    """Apply optional weight (+ offset) scaling and optional SiLU/sigmoid gating in FP32."""
    if has_weight:
        w_val = tl.load(w_ptr + w_group_off + offs_d * sw, mask=d_mask, other=0.0).to(tl.float32)
        if has_weight_offset:
            w_val = w_val + weight_offset
        out = out * w_val
    if has_gate:
        out = out * _load_gate_act(gate_ptr, g_row_off, offs_d, d_mask, gate_is_sigmoid)
    return out


@triton.jit
def _resolve_rms_norm_row_offsets(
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
    sg0,
    sg1,
    sg2,
    is_2d_strided: tl.constexpr,
    has_weight: tl.constexpr,
    is_grouped_weight: tl.constexpr,
):
    if is_2d_strided:
        x_row_off = row * sx2
        r_row_off = row * sr2
        g_row_off = row * sg2
    else:
        r2 = row % n2
        rem = row // n2
        r1 = rem % n1
        r0 = rem // n1
        x_row_off = r0 * sx0 + r1 * sx1 + r2 * sx2
        r_row_off = r0 * sr0 + r1 * sr1 + r2 * sr2
        g_row_off = r0 * sg0 + r1 * sg1 + r2 * sg2
    w_group_off = (row % num_groups) * sw_group if (has_weight and is_grouped_weight) else 0
    return x_row_off, r_row_off, g_row_off, w_group_off


@triton.jit
def rms_norm_kernel(
    x_ptr,
    res_ptr,
    w_ptr,
    gate_ptr,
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
    sw_group,
    sw,
    sg0,
    sg1,
    sg2,
    sy_row,
    eps,
    weight_offset,
    is_2d_strided: tl.constexpr,
    has_residual: tl.constexpr,
    has_weight: tl.constexpr,
    is_grouped_weight: tl.constexpr,
    has_weight_offset: tl.constexpr,
    has_gate: tl.constexpr,
    gate_is_sigmoid: tl.constexpr,
    single_pass: tl.constexpr,
    block_d: tl.constexpr,
    norm_before_gate: tl.constexpr = True,
):
    """Apply FP32-accumulated single-stream RMSNorm with optional residual add and gating."""
    row = tl.program_id(0).to(tl.int64)
    y_row_off = row * sy_row
    x_row_off, r_row_off, g_row_off, w_group_off = _resolve_rms_norm_row_offsets(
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
        sg0,
        sg1,
        sg2,
        is_2d_strided=is_2d_strided,
        has_weight=has_weight,
        is_grouped_weight=is_grouped_weight,
    )

    if single_pass:
        offs_d = tl.arange(0, block_d).to(tl.int64)
        d_mask = offs_d < hidden_dim
        x_val = _load_optional_residual(
            x_ptr,
            res_ptr,
            x_row_off,
            r_row_off,
            offs_d,
            d_mask,
            has_residual,
        )
        if has_gate and not norm_before_gate:
            x_val = x_val * _load_gate_act(gate_ptr, g_row_off, offs_d, d_mask, gate_is_sigmoid)
        inv_rms = tl.rsqrt(tl.sum(x_val * x_val, axis=0) / hidden_dim + eps)
        out = apply_rms_scale_and_gate(
            x_val * inv_rms,
            w_ptr,
            w_group_off,
            gate_ptr,
            g_row_off,
            offs_d,
            sw,
            d_mask,
            weight_offset,
            has_weight,
            has_weight_offset,
            has_gate and norm_before_gate,
            gate_is_sigmoid,
        )
        tl.store(y_ptr + y_row_off + offs_d, out.to(y_ptr.dtype.element_ty), mask=d_mask)
    else:
        # Two-pass reduction for very wide hidden dimensions (hidden_dim > _SINGLE_PASS_MAX_DIM).
        sum_sq = tl.zeros([block_d], dtype=tl.float32)
        for d_start in range(0, hidden_dim, block_d):
            offs_d = d_start + tl.arange(0, block_d).to(tl.int64)
            d_mask = offs_d < hidden_dim
            x_tile = _load_optional_residual(
                x_ptr,
                res_ptr,
                x_row_off,
                r_row_off,
                offs_d,
                d_mask,
                has_residual,
            )
            if has_gate and not norm_before_gate:
                x_tile = x_tile * _load_gate_act(
                    gate_ptr, g_row_off, offs_d, d_mask, gate_is_sigmoid
                )
            sum_sq += x_tile * x_tile
        inv_rms = tl.rsqrt(tl.sum(sum_sq, axis=0) / hidden_dim + eps)
        for d_start in range(0, hidden_dim, block_d):
            offs_d = d_start + tl.arange(0, block_d).to(tl.int64)
            d_mask = offs_d < hidden_dim
            src_ptr = res_ptr if has_residual else x_ptr
            src_row_off = r_row_off if has_residual else x_row_off
            x_tile = tl.load(src_ptr + src_row_off + offs_d, mask=d_mask, other=0.0).to(tl.float32)
            if has_gate and not norm_before_gate:
                x_tile = x_tile * _load_gate_act(
                    gate_ptr, g_row_off, offs_d, d_mask, gate_is_sigmoid
                )
            out = apply_rms_scale_and_gate(
                x_tile * inv_rms,
                w_ptr,
                w_group_off,
                gate_ptr,
                g_row_off,
                offs_d,
                sw,
                d_mask,
                weight_offset,
                has_weight,
                has_weight_offset,
                has_gate and norm_before_gate,
                gate_is_sigmoid,
            )
            tl.store(y_ptr + y_row_off + offs_d, out.to(y_ptr.dtype.element_ty), mask=d_mask)


__all__ = [
    "apply_rms_scale_and_gate",
    "eval_norm_gate",
    "rms_norm_kernel",
]
