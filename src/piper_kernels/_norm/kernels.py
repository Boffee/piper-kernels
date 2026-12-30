"""Pure-Triton single-stream generalized normalization kernels and reusable fusion helpers."""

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
    in_b_ptr,
    offs,
    in_sw,
    in_sb,
    mask,
    in_mean,
    in_inv_std,
    in_weight_offset,
    has_input_norm: tl.constexpr,
    input_norm_is_layer: tl.constexpr,
    has_input_norm_weight: tl.constexpr,
    has_input_norm_bias: tl.constexpr,
    in_w_is_unit_stride: tl.constexpr,
    in_b_is_unit_stride: tl.constexpr,
    has_residual: tl.constexpr,
):
    """Apply optional precomputed input norm scaling/bias and in-place residual add to ``vals``."""
    if has_input_norm:
        if input_norm_is_layer:
            vals = tl.where(mask, vals - in_mean, 0.0)
        vals = vals * in_inv_std
        if has_input_norm_weight:
            in_w_offs = offs if in_w_is_unit_stride else (offs.to(tl.int64) * in_sw)
            in_w = tl.load(in_w_ptr + in_w_offs, mask=mask, other=0.0).to(tl.float32)
            vals = vals * (in_w + in_weight_offset)
        if has_input_norm_bias:
            in_b_offs = offs if in_b_is_unit_stride else (offs.to(tl.int64) * in_sb)
            in_b = tl.load(in_b_ptr + in_b_offs, mask=mask, other=0.0).to(tl.float32)
            vals = vals + in_b
    if has_residual:
        r_base = res_ptr + r_row_off
        r_vals = tl.load(r_base + offs, mask=mask, other=0.0).to(tl.float32)
        h_vals = (r_vals + vals).to(res_ptr.dtype.element_ty)
        tl.store(r_base + offs, h_vals, mask=mask)
        vals = h_vals.to(tl.float32)
    return vals


@triton.jit
def apply_norm_residual_tile(
    vals,
    res_ptr,
    r_row_off,
    in_w_ptr,
    in_b_ptr,
    offs,
    in_sw,
    in_sb,
    mask,
    row_width,
    in_eps,
    in_weight_offset,
    has_input_norm: tl.constexpr,
    has_input_norm_weight: tl.constexpr,
    has_residual: tl.constexpr,
    input_norm_is_layer: tl.constexpr = False,
    has_input_norm_bias: tl.constexpr = False,
    in_w_is_unit_stride: tl.constexpr = False,
    in_b_is_unit_stride: tl.constexpr = False,
):
    """Apply optional single-pass FP32 input RMSNorm/LayerNorm and in-place residual add."""
    in_inv_std = tl.full((), 1.0, dtype=tl.float32)
    if has_input_norm:
        vals = tl.where(mask, vals, 0.0)
        width_f = tl.cast(row_width, tl.float32)
        if input_norm_is_layer:
            in_mean = tl.sum(vals, axis=0) / width_f
            vals = tl.where(mask, vals - in_mean, 0.0)
        in_inv_std = tl.rsqrt(tl.sum(vals * vals, axis=0) / width_f + in_eps)
    return _scale_and_add_residual_tile(
        vals,
        res_ptr,
        r_row_off,
        in_w_ptr,
        in_b_ptr,
        offs,
        in_sw,
        in_sb,
        mask,
        0.0,
        in_inv_std,
        in_weight_offset,
        has_input_norm=has_input_norm,
        input_norm_is_layer=False,
        has_input_norm_weight=has_input_norm_weight,
        has_input_norm_bias=has_input_norm_bias,
        in_w_is_unit_stride=in_w_is_unit_stride,
        in_b_is_unit_stride=in_b_is_unit_stride,
        has_residual=has_residual,
    )


@triton.jit
def compute_row_stats_two_pass(
    x_ptr,
    x_row_off,
    row_width,
    eps,
    block_d: tl.constexpr,
    is_layer_norm: tl.constexpr = False,
):
    """Compute FP32 ``(mean, inv_std)`` over a wide row without ``E[x^2] - E[x]^2`` cancellation."""
    width_f = tl.cast(row_width, tl.float32)
    base_offs = tl.arange(0, block_d).to(tl.int64)
    mean = tl.full((), 0.0, dtype=tl.float32)
    if is_layer_norm:
        sum_x = tl.zeros([block_d], dtype=tl.float32)
        for d_start in range(0, row_width, block_d):
            offs = d_start + base_offs
            mask = offs < row_width
            x_tile = tl.load(x_ptr + x_row_off + offs, mask=mask, other=0.0).to(tl.float32)
            sum_x += x_tile
        mean = tl.sum(sum_x, axis=0) / width_f
    sum_sq = tl.zeros([block_d], dtype=tl.float32)
    for d_start in range(0, row_width, block_d):
        offs = d_start + base_offs
        mask = offs < row_width
        x_tile = tl.load(x_ptr + x_row_off + offs, mask=mask, other=0.0).to(tl.float32)
        if is_layer_norm:
            x_tile = tl.where(mask, x_tile - mean, 0.0)
        sum_sq += x_tile * x_tile
    inv_std = tl.rsqrt(tl.sum(sum_sq, axis=0) / width_f + eps)
    return mean, inv_std


@triton.jit
def load_scaled_optional_residual_tile(
    x_ptr,
    res_ptr,
    in_w_ptr,
    in_b_ptr,
    x_row_off,
    r_row_off,
    offs,
    in_sw,
    in_sb,
    mask,
    in_mean,
    in_inv_std,
    in_weight_offset,
    has_input_norm: tl.constexpr,
    has_input_norm_weight: tl.constexpr,
    has_residual: tl.constexpr,
    input_norm_is_layer: tl.constexpr = False,
    has_input_norm_bias: tl.constexpr = False,
):
    """Load an FP32 tile with precomputed two-pass input norm scaling/bias and residual add."""
    vals = tl.load(x_ptr + x_row_off + offs, mask=mask, other=0.0).to(tl.float32)
    return _scale_and_add_residual_tile(
        vals,
        res_ptr,
        r_row_off,
        in_w_ptr,
        in_b_ptr,
        offs,
        in_sw,
        in_sb,
        mask,
        in_mean,
        in_inv_std,
        in_weight_offset,
        has_input_norm=has_input_norm,
        input_norm_is_layer=input_norm_is_layer,
        has_input_norm_weight=has_input_norm_weight,
        has_input_norm_bias=has_input_norm_bias,
        in_w_is_unit_stride=False,
        in_b_is_unit_stride=False,
        has_residual=has_residual,
    )


@triton.jit
def eval_norm_gate(g_val, gate_is_sigmoid: tl.constexpr):
    """Evaluate FP32 norm gate activation (``sigmoid(g)`` or ``silu(g)``)."""
    return tl.sigmoid(g_val) if gate_is_sigmoid else (g_val * tl.sigmoid(g_val))


@triton.jit
def load_norm_gate_act(
    gate_ptr,
    g_row_off,
    offs_d,
    d_mask,
    gate_is_sigmoid: tl.constexpr,
    gate_broadcast_width: tl.constexpr = 1,
):
    """Load an optional broadcast norm gate tile and evaluate ``sigmoid`` or ``silu`` in FP32."""
    g_offs = offs_d if gate_broadcast_width == 1 else (offs_d // gate_broadcast_width)
    g_val = tl.load((gate_ptr + g_row_off) + g_offs, mask=d_mask, other=0.0).to(tl.float32)
    return eval_norm_gate(g_val, gate_is_sigmoid)


@triton.jit
def resolve_mod_row_offsets(
    row,
    mod_idx_ptr,
    num_cond,
    ms_row_stride,
    mt_row_stride,
    mod_repeat,
    mod_period,
    has_mod_scale: tl.constexpr,
    has_mod_shift: tl.constexpr,
    mod_is_indexed: tl.constexpr,
    mod_python_indexing: tl.constexpr,
    mod_has_repeat: tl.constexpr,
    mod_has_period: tl.constexpr,
):
    """Resolve ``(scale_row_off, shift_row_off)`` from one shared modulation row index."""
    zero = tl.full((), 0, dtype=tl.int64)
    if not (has_mod_scale or has_mod_shift):
        return zero, zero
    if mod_is_indexed:
        mod_row = tl.load(mod_idx_ptr + row).to(tl.int64)
        if mod_python_indexing:
            mod_row = tl.where(mod_row < 0, mod_row + num_cond, mod_row)
    else:
        mod_row = (row // mod_repeat) if mod_has_repeat else row
        if mod_has_period:
            mod_row = mod_row % mod_period
    return (
        mod_row * ms_row_stride if has_mod_scale else zero,
        mod_row * mt_row_stride if has_mod_shift else zero,
    )


@triton.jit
def apply_norm_weight(
    out,
    w_ptr,
    w_group_off,
    offs_d,
    sw,
    d_mask,
    weight_offset,
    has_weight: tl.constexpr,
    has_weight_offset: tl.constexpr = True,
    w_is_unit_stride: tl.constexpr = False,
):
    """Apply optional FP32 weight (+ offset) scaling to a normalized tile."""
    if has_weight:
        w_offs = offs_d if w_is_unit_stride else (offs_d.to(tl.int64) * sw)
        w_val = tl.load((w_ptr + w_group_off) + w_offs, mask=d_mask, other=0.0).to(tl.float32)
        if has_weight_offset:
            w_val = w_val + weight_offset
        out = out * w_val
    return out


@triton.jit
def apply_norm_affine_and_post(
    out,
    w_ptr,
    w_group_off,
    b_ptr,
    b_group_off,
    gate_ptr,
    g_row_off,
    ms_ptr,
    ms_row_off,
    mt_ptr,
    mt_row_off,
    offs_d,
    sw,
    sb,
    d_mask,
    weight_offset,
    mod_scale_offset,
    has_weight: tl.constexpr,
    has_bias: tl.constexpr,
    has_gate: tl.constexpr,
    gate_is_sigmoid: tl.constexpr,
    has_mod_scale: tl.constexpr = False,
    has_mod_shift: tl.constexpr = False,
    gate_broadcast_width: tl.constexpr = 1,
    affine_unit_stride: tl.constexpr = False,
):
    """Apply optional static affine ``(w, b)`` and optional gating or AdaLN modulation in FP32."""
    out = apply_norm_weight(
        out,
        w_ptr,
        w_group_off,
        offs_d,
        sw,
        d_mask,
        weight_offset,
        has_weight=has_weight,
        has_weight_offset=True,
        w_is_unit_stride=affine_unit_stride,
    )
    if has_bias:
        b_offs = offs_d if affine_unit_stride else (offs_d.to(tl.int64) * sb)
        b_val = tl.load((b_ptr + b_group_off) + b_offs, mask=d_mask, other=0.0).to(tl.float32)
        out = out + b_val
    if has_gate:
        out = out * load_norm_gate_act(
            gate_ptr, g_row_off, offs_d, d_mask, gate_is_sigmoid, gate_broadcast_width
        )
    if has_mod_scale:
        ms_val = tl.load((ms_ptr + ms_row_off) + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        out = out * (ms_val + mod_scale_offset)
    if has_mod_shift:
        mt_val = tl.load((mt_ptr + mt_row_off) + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        out = out + mt_val
    return out


@triton.jit
def _resolve_norm_row_offsets(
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
    sb_group,
    sg0,
    sg1,
    sg2,
    is_2d_strided: tl.constexpr,
    has_weight: tl.constexpr,
    has_bias: tl.constexpr,
    is_grouped_affine: tl.constexpr,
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
    group_idx = row % num_groups
    w_group_off = group_idx * sw_group if (has_weight and is_grouped_affine) else 0
    b_group_off = group_idx * sb_group if (has_bias and is_grouped_affine) else 0
    return x_row_off, r_row_off, g_row_off, w_group_off, b_group_off


@triton.jit
def _run_norm_multipass(
    x_ptr,
    res_ptr,
    w_ptr,
    b_ptr,
    gate_ptr,
    ms_ptr,
    mt_ptr,
    y_ptr,
    hidden_dim,
    x_row_off,
    r_row_off,
    g_row_off,
    w_group_off,
    b_group_off,
    ms_row_off,
    mt_row_off,
    y_row_off,
    sw,
    sb,
    eps,
    weight_offset,
    mod_scale_offset,
    width_f,
    in_w_ptr,
    in_sw,
    in_b_ptr,
    in_sb,
    in_eps,
    in_weight_offset,
    has_residual: tl.constexpr,
    has_norm: tl.constexpr,
    is_layer_norm: tl.constexpr,
    has_weight: tl.constexpr,
    has_bias: tl.constexpr,
    has_gate: tl.constexpr,
    gate_is_sigmoid: tl.constexpr,
    has_mod_scale: tl.constexpr,
    has_mod_shift: tl.constexpr,
    block_d: tl.constexpr,
    norm_before_gate: tl.constexpr,
    has_input_norm: tl.constexpr,
    input_norm_is_layer: tl.constexpr,
    has_input_norm_weight: tl.constexpr,
    has_input_norm_bias: tl.constexpr,
    store_out: tl.constexpr,
):
    """Multi-pass reduction and output store for wide hidden dims (> single-pass limit)."""
    if has_input_norm:
        in_mean, in_inv_std = compute_row_stats_two_pass(
            x_ptr,
            x_row_off,
            hidden_dim,
            in_eps,
            block_d,
            is_layer_norm=input_norm_is_layer,
        )
    else:
        in_mean = tl.full((), 0.0, dtype=tl.float32)
        in_inv_std = tl.full((), 1.0, dtype=tl.float32)

    src_ptr = res_ptr if has_residual else x_ptr
    src_row_off = r_row_off if has_residual else x_row_off
    mean = tl.full((), 0.0, dtype=tl.float32)
    inv_std = tl.full((), 1.0, dtype=tl.float32)

    # Pass 1: apply optional input_norm + residual store and accumulate sum(x) or sum(x^2).
    acc = tl.zeros([block_d], dtype=tl.float32)
    for d_start in range(0, hidden_dim, block_d):
        offs_d = d_start + tl.arange(0, block_d).to(tl.int64)
        d_mask = offs_d < hidden_dim
        x_tile = load_scaled_optional_residual_tile(
            x_ptr,
            res_ptr,
            in_w_ptr,
            in_b_ptr,
            x_row_off,
            r_row_off,
            offs_d,
            in_sw,
            in_sb,
            d_mask,
            in_mean,
            in_inv_std,
            in_weight_offset,
            has_input_norm=has_input_norm,
            has_input_norm_weight=has_input_norm_weight,
            has_residual=has_residual,
            input_norm_is_layer=input_norm_is_layer,
            has_input_norm_bias=has_input_norm_bias,
        )
        if has_norm:
            if has_gate and not norm_before_gate:
                x_tile = x_tile * load_norm_gate_act(
                    gate_ptr, g_row_off, offs_d, d_mask, gate_is_sigmoid
                )
            acc += tl.where(d_mask, x_tile, 0.0) if is_layer_norm else (x_tile * x_tile)
        elif store_out:
            tl.store(y_ptr + y_row_off + offs_d, x_tile.to(y_ptr.dtype.element_ty), mask=d_mask)

    if has_norm:
        if has_residual:
            # Explicitly order Pass 1 residual stores across warps/waves before reload.
            tl.debug_barrier()
        if is_layer_norm:
            mean = tl.sum(acc, axis=0) / width_f
            # Pass 2: centered variance (avoids E[x^2] - E[x]^2 catastrophic cancellation).
            sum_sq = tl.zeros([block_d], dtype=tl.float32)
            for d_start in range(0, hidden_dim, block_d):
                offs_d = d_start + tl.arange(0, block_d).to(tl.int64)
                d_mask = offs_d < hidden_dim
                x_tile = tl.load(src_ptr + src_row_off + offs_d, mask=d_mask, other=0.0).to(
                    tl.float32
                )
                if has_gate and not norm_before_gate:
                    x_tile = x_tile * load_norm_gate_act(
                        gate_ptr, g_row_off, offs_d, d_mask, gate_is_sigmoid
                    )
                centered = tl.where(d_mask, x_tile - mean, 0.0)
                sum_sq += centered * centered
            inv_std = tl.rsqrt(tl.sum(sum_sq, axis=0) / width_f + eps)
        else:
            inv_std = tl.rsqrt(tl.sum(acc, axis=0) / width_f + eps)

        for d_start in range(0, hidden_dim, block_d):
            offs_d = d_start + tl.arange(0, block_d).to(tl.int64)
            d_mask = offs_d < hidden_dim
            x_tile = tl.load(src_ptr + src_row_off + offs_d, mask=d_mask, other=0.0).to(tl.float32)
            if has_gate and not norm_before_gate:
                x_tile = x_tile * load_norm_gate_act(
                    gate_ptr, g_row_off, offs_d, d_mask, gate_is_sigmoid
                )
            normed = (x_tile - mean) * inv_std if is_layer_norm else x_tile * inv_std
            out = apply_norm_affine_and_post(
                normed,
                w_ptr,
                w_group_off,
                b_ptr,
                b_group_off,
                gate_ptr,
                g_row_off,
                ms_ptr,
                ms_row_off,
                mt_ptr,
                mt_row_off,
                offs_d,
                sw,
                sb,
                d_mask,
                weight_offset,
                mod_scale_offset,
                has_weight=has_weight,
                has_bias=has_bias,
                has_gate=has_gate and norm_before_gate,
                gate_is_sigmoid=gate_is_sigmoid,
                has_mod_scale=has_mod_scale,
                has_mod_shift=has_mod_shift,
            )
            tl.store(y_ptr + y_row_off + offs_d, out.to(y_ptr.dtype.element_ty), mask=d_mask)


@triton.jit(do_not_specialize=("num_cond", "mod_repeat", "mod_period", "n1", "n2"))
def norm_kernel(
    x_ptr,
    res_ptr,
    w_ptr,
    b_ptr,
    gate_ptr,
    ms_ptr,
    mt_ptr,
    mod_idx_ptr,
    y_ptr,
    hidden_dim,
    num_groups,
    num_cond,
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
    sb_group,
    sb,
    sg0,
    sg1,
    sg2,
    ms_row_stride,
    mt_row_stride,
    mod_repeat,
    mod_period,
    sy_row,
    eps,
    weight_offset,
    mod_scale_offset,
    in_w_ptr,
    in_sw,
    in_b_ptr,
    in_sb,
    in_eps,
    in_weight_offset,
    is_2d_strided: tl.constexpr,
    has_residual: tl.constexpr,
    has_norm: tl.constexpr,
    is_layer_norm: tl.constexpr,
    has_weight: tl.constexpr,
    has_bias: tl.constexpr,
    is_grouped_affine: tl.constexpr,
    has_gate: tl.constexpr,
    gate_is_sigmoid: tl.constexpr,
    has_mod_scale: tl.constexpr,
    has_mod_shift: tl.constexpr,
    mod_is_indexed: tl.constexpr,
    mod_python_indexing: tl.constexpr,
    mod_has_repeat: tl.constexpr,
    mod_has_period: tl.constexpr,
    single_pass: tl.constexpr,
    block_d: tl.constexpr,
    norm_before_gate: tl.constexpr = True,
    has_input_norm: tl.constexpr = False,
    input_norm_is_layer: tl.constexpr = False,
    has_input_norm_weight: tl.constexpr = False,
    has_input_norm_bias: tl.constexpr = False,
    store_out: tl.constexpr = True,
):
    """Apply FP32-accumulated RMSNorm/LayerNorm with optional gating, AdaLN, or sandwich norm."""
    row = tl.program_id(0).to(tl.int64)
    y_row_off = row * sy_row
    x_row_off, r_row_off, g_row_off, w_group_off, b_group_off = _resolve_norm_row_offsets(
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
        sb_group,
        sg0,
        sg1,
        sg2,
        is_2d_strided=is_2d_strided,
        has_weight=has_weight,
        has_bias=has_bias,
        is_grouped_affine=is_grouped_affine,
    )
    width_f = tl.cast(hidden_dim, tl.float32)
    ms_row_off, mt_row_off = resolve_mod_row_offsets(
        row,
        mod_idx_ptr,
        num_cond,
        ms_row_stride,
        mt_row_stride,
        mod_repeat,
        mod_period,
        has_mod_scale=has_mod_scale,
        has_mod_shift=has_mod_shift,
        mod_is_indexed=mod_is_indexed,
        mod_python_indexing=mod_python_indexing,
        mod_has_repeat=mod_has_repeat,
        mod_has_period=mod_has_period,
    )

    if single_pass:
        offs_d = tl.arange(0, block_d).to(tl.int64)
        d_mask = offs_d < hidden_dim
        x_val = tl.load(x_ptr + x_row_off + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        x_val = apply_norm_residual_tile(
            x_val,
            res_ptr,
            r_row_off,
            in_w_ptr,
            in_b_ptr,
            offs_d,
            in_sw,
            in_sb,
            d_mask,
            hidden_dim,
            in_eps,
            in_weight_offset,
            has_input_norm=has_input_norm,
            has_input_norm_weight=has_input_norm_weight,
            has_residual=has_residual,
            input_norm_is_layer=input_norm_is_layer,
            has_input_norm_bias=has_input_norm_bias,
        )
        if has_norm:
            if has_gate and not norm_before_gate:
                x_val = x_val * load_norm_gate_act(
                    gate_ptr, g_row_off, offs_d, d_mask, gate_is_sigmoid
                )
            x_val = tl.where(d_mask, x_val, 0.0)
            if is_layer_norm:
                mean = tl.sum(x_val, axis=0) / width_f
                x_val = tl.where(d_mask, x_val - mean, 0.0)
            inv_std = tl.rsqrt(tl.sum(x_val * x_val, axis=0) / width_f + eps)
            x_val = apply_norm_affine_and_post(
                x_val * inv_std,
                w_ptr,
                w_group_off,
                b_ptr,
                b_group_off,
                gate_ptr,
                g_row_off,
                ms_ptr,
                ms_row_off,
                mt_ptr,
                mt_row_off,
                offs_d,
                sw,
                sb,
                d_mask,
                weight_offset,
                mod_scale_offset,
                has_weight=has_weight,
                has_bias=has_bias,
                has_gate=has_gate and norm_before_gate,
                gate_is_sigmoid=gate_is_sigmoid,
                has_mod_scale=has_mod_scale,
                has_mod_shift=has_mod_shift,
            )
        if store_out:
            tl.store(y_ptr + y_row_off + offs_d, x_val.to(y_ptr.dtype.element_ty), mask=d_mask)
    else:
        _run_norm_multipass(
            x_ptr,
            res_ptr,
            w_ptr,
            b_ptr,
            gate_ptr,
            ms_ptr,
            mt_ptr,
            y_ptr,
            hidden_dim,
            x_row_off,
            r_row_off,
            g_row_off,
            w_group_off,
            b_group_off,
            ms_row_off,
            mt_row_off,
            y_row_off,
            sw,
            sb,
            eps,
            weight_offset,
            mod_scale_offset,
            width_f,
            in_w_ptr,
            in_sw,
            in_b_ptr,
            in_sb,
            in_eps,
            in_weight_offset,
            has_residual=has_residual,
            has_norm=has_norm,
            is_layer_norm=is_layer_norm,
            has_weight=has_weight,
            has_bias=has_bias,
            has_gate=has_gate,
            gate_is_sigmoid=gate_is_sigmoid,
            has_mod_scale=has_mod_scale,
            has_mod_shift=has_mod_shift,
            block_d=block_d,
            norm_before_gate=norm_before_gate,
            has_input_norm=has_input_norm,
            input_norm_is_layer=input_norm_is_layer,
            has_input_norm_weight=has_input_norm_weight,
            has_input_norm_bias=has_input_norm_bias,
            store_out=store_out,
        )


__all__ = [
    "apply_norm_affine_and_post",
    "apply_norm_residual_tile",
    "apply_norm_weight",
    "compute_row_stats_two_pass",
    "eval_norm_gate",
    "load_norm_gate_act",
    "load_scaled_optional_residual_tile",
    "norm_kernel",
    "resolve_mod_row_offsets",
]
