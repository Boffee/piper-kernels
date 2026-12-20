"""Pure-Triton single-stream generalized RMSNorm kernels and reusable fusion helpers."""

# Triton JIT kernels do not use Python runtime type annotations or narrow signatures.
# pyright: reportArgumentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def _scale_and_add_residual_tile(
    vals,
    res_ptr,
    r_row_off,
    in_w_ptr,
    offs,
    in_sw,
    mask,
    in_inv_rms,
    in_weight_offset,
    has_input_norm: tl.constexpr,
    has_input_norm_weight: tl.constexpr,
    in_w_is_unit_stride: tl.constexpr,
    has_residual: tl.constexpr,
):
    """Apply optional precomputed input RMSNorm scaling and in-place residual add to ``vals``."""
    if has_input_norm:
        vals = vals * in_inv_rms
        if has_input_norm_weight:
            in_w_offs = offs if in_w_is_unit_stride else (offs * in_sw)
            in_w = tl.load(in_w_ptr + in_w_offs, mask=mask, other=0.0).to(tl.float32)
            vals = vals * (in_w + in_weight_offset)
    if has_residual:
        r_vals = tl.load(res_ptr + r_row_off + offs, mask=mask, other=0.0).to(tl.float32)
        h_vals = (r_vals + vals).to(res_ptr.dtype.element_ty)
        tl.store(res_ptr + r_row_off + offs, h_vals, mask=mask)
        vals = h_vals.to(tl.float32)
    return vals


@triton.jit
def apply_rms_norm_residual_tile(
    vals,
    res_ptr,
    r_row_off,
    in_w_ptr,
    offs,
    in_sw,
    mask,
    row_width,
    in_eps,
    in_weight_offset,
    has_input_norm: tl.constexpr,
    has_input_norm_weight: tl.constexpr,
    has_residual: tl.constexpr,
    in_w_is_unit_stride: tl.constexpr = False,
):
    """Apply optional single-pass FP32 input RMSNorm and in-place residual add to a row tile."""
    in_inv_rms = tl.full((), 1.0, dtype=tl.float32)
    if has_input_norm:
        vals = tl.where(mask, vals, 0.0)
        in_inv_rms = tl.rsqrt(tl.sum(vals * vals, axis=0) / tl.cast(row_width, tl.float32) + in_eps)
    return _scale_and_add_residual_tile(
        vals,
        res_ptr,
        r_row_off,
        in_w_ptr,
        offs,
        in_sw,
        mask,
        in_inv_rms,
        in_weight_offset,
        has_input_norm=has_input_norm,
        has_input_norm_weight=has_input_norm_weight,
        in_w_is_unit_stride=in_w_is_unit_stride,
        has_residual=has_residual,
    )


@triton.jit
def compute_row_inv_rms_two_pass(
    x_ptr,
    x_row_off,
    row_width,
    eps,
    block_d: tl.constexpr,
):
    """Compute FP32 ``inv_rms`` over a wide row via tiled vector accumulation."""
    sum_sq = tl.zeros([block_d], dtype=tl.float32)
    base_offs = tl.arange(0, block_d).to(tl.int64)
    for d_start in range(0, row_width, block_d):
        offs = d_start + base_offs
        mask = offs < row_width
        x_tile = tl.load(x_ptr + x_row_off + offs, mask=mask, other=0.0).to(tl.float32)
        sum_sq += x_tile * x_tile
    return tl.rsqrt(tl.sum(sum_sq, axis=0) / tl.cast(row_width, tl.float32) + eps)


@triton.jit
def load_scaled_optional_residual_tile(
    x_ptr,
    res_ptr,
    in_w_ptr,
    x_row_off,
    r_row_off,
    offs,
    in_sw,
    mask,
    in_inv_rms,
    in_weight_offset,
    has_input_norm: tl.constexpr,
    has_input_norm_weight: tl.constexpr,
    has_residual: tl.constexpr,
):
    """Load an FP32 tile with precomputed two-pass input RMSNorm scaling and residual add."""
    vals = tl.load(x_ptr + x_row_off + offs, mask=mask, other=0.0).to(tl.float32)
    return _scale_and_add_residual_tile(
        vals,
        res_ptr,
        r_row_off,
        in_w_ptr,
        offs,
        in_sw,
        mask,
        in_inv_rms,
        in_weight_offset,
        has_input_norm=has_input_norm,
        has_input_norm_weight=has_input_norm_weight,
        in_w_is_unit_stride=False,
        has_residual=has_residual,
    )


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
    in_w_ptr,
    in_sw,
    in_eps,
    in_weight_offset,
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
    has_input_norm: tl.constexpr = False,
    has_input_norm_weight: tl.constexpr = False,
    has_rms_norm: tl.constexpr = True,
    store_out: tl.constexpr = True,
):
    """Apply FP32-accumulated single-stream RMSNorm with optional sandwich norm and gating."""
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
        x_val = tl.load(x_ptr + x_row_off + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        x_val = apply_rms_norm_residual_tile(
            x_val,
            res_ptr,
            r_row_off,
            in_w_ptr,
            offs_d,
            in_sw,
            d_mask,
            hidden_dim,
            in_eps,
            in_weight_offset,
            has_input_norm=has_input_norm,
            has_input_norm_weight=has_input_norm_weight,
            has_residual=has_residual,
        )
        if has_rms_norm:
            if has_gate and not norm_before_gate:
                x_val = x_val * _load_gate_act(gate_ptr, g_row_off, offs_d, d_mask, gate_is_sigmoid)
            inv_rms = tl.rsqrt(tl.sum(x_val * x_val, axis=0) / hidden_dim + eps)
            x_val = apply_rms_scale_and_gate(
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
        if store_out:
            tl.store(y_ptr + y_row_off + offs_d, x_val.to(y_ptr.dtype.element_ty), mask=d_mask)
    else:
        # Multi-pass reduction for very wide hidden dimensions (hidden_dim > _SINGLE_PASS_MAX_DIM).
        in_inv_rms = (
            compute_row_inv_rms_two_pass(x_ptr, x_row_off, hidden_dim, in_eps, block_d)
            if has_input_norm
            else tl.full((), 1.0, dtype=tl.float32)
        )
        sum_sq = tl.zeros([block_d], dtype=tl.float32)
        for d_start in range(0, hidden_dim, block_d):
            offs_d = d_start + tl.arange(0, block_d).to(tl.int64)
            d_mask = offs_d < hidden_dim
            x_tile = load_scaled_optional_residual_tile(
                x_ptr,
                res_ptr,
                in_w_ptr,
                x_row_off,
                r_row_off,
                offs_d,
                in_sw,
                d_mask,
                in_inv_rms,
                in_weight_offset,
                has_input_norm=has_input_norm,
                has_input_norm_weight=has_input_norm_weight,
                has_residual=has_residual,
            )
            if has_rms_norm:
                if has_gate and not norm_before_gate:
                    x_tile = x_tile * _load_gate_act(
                        gate_ptr, g_row_off, offs_d, d_mask, gate_is_sigmoid
                    )
                sum_sq += x_tile * x_tile
            elif store_out:
                tl.store(y_ptr + y_row_off + offs_d, x_tile.to(y_ptr.dtype.element_ty), mask=d_mask)
        if has_rms_norm:
            inv_rms = tl.rsqrt(tl.sum(sum_sq, axis=0) / hidden_dim + eps)
            if has_residual:
                # Pass 1 stores updated residuals to res_ptr and Pass 2 reloads res_ptr.
                # Explicitly order global stores across warps/waves rather than relying
                # on tl.sum's internal LDS reduction barrier to fence global memory.
                tl.debug_barrier()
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
    "apply_rms_norm_residual_tile",
    "apply_rms_scale_and_gate",
    "compute_row_inv_rms_two_pass",
    "eval_norm_gate",
    "load_scaled_optional_residual_tile",
    "rms_norm_kernel",
]
