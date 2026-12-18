"""Pure-Triton generalized RMSNorm kernels and reusable prologue/epilogue fusion helpers."""

# Triton JIT kernels do not use Python runtime type annotations or narrow signatures.
# pyright: reportArgumentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def load_with_optional_residual(
    x_ptr,
    res_ptr,
    aux_ptr,
    x_row_off,
    r_row_off,
    aux_row_off,
    res_scale_val,
    aux_gate_val,
    offs_d,
    d_mask,
    has_residual: tl.constexpr,
    has_residual_scale: tl.constexpr,
    has_residual_aux: tl.constexpr,
    has_residual_aux_gate: tl.constexpr,
):
    """Load an input tile in FP32 with optional gated auxiliary and in-place residual combine."""
    x_val = tl.load(x_ptr + x_row_off + offs_d, mask=d_mask, other=0.0).to(tl.float32)
    if has_residual_aux:
        aux_val = tl.load(aux_ptr + aux_row_off + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        if has_residual_aux_gate:
            aux_val = tl.sigmoid(aux_gate_val) * aux_val
        x_val = x_val + aux_val
    if has_residual:
        if has_residual_scale:
            x_val = x_val * res_scale_val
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
    saux_row,
    sw_group,
    sg0,
    sg1,
    sg2,
    is_2d_strided: tl.constexpr,
    has_residual_scale: tl.constexpr,
    has_residual_aux: tl.constexpr,
    has_weight: tl.constexpr,
    is_grouped_weight: tl.constexpr,
):
    tok_idx = (row // num_groups) if has_residual_scale else row
    if is_2d_strided:
        r_row_off = row * sr2
        g_row_off = row * sg2
        x_row_off = tok_idx * sx2
    else:
        r2 = row % n2
        rem = row // n2
        r1 = rem % n1
        r0 = rem // n1
        r_row_off = r0 * sr0 + r1 * sr1 + r2 * sr2
        g_row_off = r0 * sg0 + r1 * sg1 + r2 * sg2
        x_row_off = tok_idx * sx2 if has_residual_scale else (r0 * sx0 + r1 * sx1 + r2 * sx2)
    w_group_off = (row % num_groups) * sw_group if (has_weight and is_grouped_weight) else 0
    aux_row_off = tok_idx * saux_row if has_residual_aux else 0
    return tok_idx, x_row_off, r_row_off, g_row_off, w_group_off, aux_row_off


@triton.jit
def rms_norm_kernel(
    x_ptr,
    res_ptr,
    res_scale_ptr,
    aux_ptr,
    aux_gate_ptr,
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
    srs_row,
    saux_row,
    sag_row,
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
    has_residual_scale: tl.constexpr,
    res_scale_hc_sigmoid: tl.constexpr,
    has_residual_aux: tl.constexpr,
    has_residual_aux_gate: tl.constexpr,
    has_weight: tl.constexpr,
    is_grouped_weight: tl.constexpr,
    has_weight_offset: tl.constexpr,
    has_gate: tl.constexpr,
    gate_is_sigmoid: tl.constexpr,
    single_pass: tl.constexpr,
    block_d: tl.constexpr,
    apply_norm: tl.constexpr = True,
    norm_before_gate: tl.constexpr = True,
):
    """Apply FP32-accumulated RMSNorm with optional residual combine, scale, and gate."""
    row = tl.program_id(0).to(tl.int64)
    y_row_off = row * sy_row
    tok_idx, x_row_off, r_row_off, g_row_off, w_group_off, aux_row_off = (
        _resolve_rms_norm_row_offsets(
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
            saux_row,
            sw_group,
            sg0,
            sg1,
            sg2,
            is_2d_strided=is_2d_strided,
            has_residual_scale=has_residual_scale,
            has_residual_aux=has_residual_aux,
            has_weight=has_weight,
            is_grouped_weight=is_grouped_weight,
        )
    )
    if has_residual_scale:
        rs_val = tl.load(res_scale_ptr + row * srs_row).to(tl.float32)
        if res_scale_hc_sigmoid:
            rs_val = 2.0 * tl.sigmoid(rs_val / tl.cast(num_groups, tl.float32))
    else:
        rs_val = 1.0
    if has_residual_aux and has_residual_aux_gate:
        ag_val = tl.load(aux_gate_ptr + tok_idx * sag_row).to(tl.float32)
    else:
        ag_val = 0.0

    # Use if/else (not early return) on constexpr flags so TTIR never emits unreachable
    # dead stores to y_ptr when apply_norm=False (which confuses Dynamo's TTIR mutation pass).
    if single_pass:
        offs_d = tl.arange(0, block_d).to(tl.int64)
        d_mask = offs_d < hidden_dim
        x_val = load_with_optional_residual(
            x_ptr,
            res_ptr,
            aux_ptr,
            x_row_off,
            r_row_off,
            aux_row_off,
            rs_val,
            ag_val,
            offs_d,
            d_mask,
            has_residual,
            has_residual_scale,
            has_residual_aux,
            has_residual_aux_gate,
        )
        if apply_norm:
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
            x_tile = load_with_optional_residual(
                x_ptr,
                res_ptr,
                aux_ptr,
                x_row_off,
                r_row_off,
                aux_row_off,
                rs_val,
                ag_val,
                offs_d,
                d_mask,
                has_residual,
                has_residual_scale,
                has_residual_aux,
                has_residual_aux_gate,
            )
            if apply_norm:
                if has_gate and not norm_before_gate:
                    x_tile = x_tile * _load_gate_act(
                        gate_ptr, g_row_off, offs_d, d_mask, gate_is_sigmoid
                    )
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
    "load_with_optional_residual",
    "rms_norm_kernel",
]
