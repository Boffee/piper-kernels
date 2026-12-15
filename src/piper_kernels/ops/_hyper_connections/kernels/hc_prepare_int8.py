"""Pure-Triton shared ConvRot INT8 small-batch Tensor-Core/WMMA kernels for ``hc_prepare``."""

# Triton JIT kernels do not use Python runtime type annotations or narrow signatures.
# pyright: reportArgumentType=false, reportAttributeAccessIssue=false, reportCallIssue=false
# pyright: reportGeneralTypeIssues=false, reportIndexIssue=false

from __future__ import annotations

import triton
import triton.language as tl

from piper_kernels._rms_norm.kernels import (
    apply_rms_scale_and_gate,
    load_with_optional_residual,
)
from piper_kernels._triton.primitives import (
    gdc_launch_dependents,
    gdc_wait,
    int8_scale_from_max,
    round_to_int8,
)
from piper_kernels.weights._convrot.kernels import rotate_hadamard_groups


@triton.jit(do_not_specialize=["total_rows"])
def hc_prep_int8_streams_kernel(
    x_ptr,
    res_ptr,
    res_scale_ptr,
    aux_ptr,
    aux_gate_ptr,
    nw_ptr,
    act_scale_ptr,
    y_norm_ptr,
    xq_ptr,
    xs_ptr,
    total_rows,
    num_streams,
    hidden_dim,
    sx_row,
    sr_row,
    srs_row,
    saux_row,
    sag_row,
    snw_group,
    snw_d,
    eps,
    weight_offset,
    block_h: tl.constexpr,
    group_size: tl.constexpr,
    inv_sqrt_g: tl.constexpr,
    has_residual: tl.constexpr,
    has_residual_scale: tl.constexpr,
    res_scale_hc_sigmoid: tl.constexpr,
    has_residual_aux: tl.constexpr,
    has_residual_aux_gate: tl.constexpr,
    has_norm: tl.constexpr,
    has_norm_weight: tl.constexpr,
    is_grouped_norm_weight: tl.constexpr,
    has_norm_weight_offset: tl.constexpr,
    write_y_norm: tl.constexpr,
    has_static_scale: tl.constexpr,
    accelerator_backend: tl.constexpr,
    use_warp32: tl.constexpr,
    use_pdl: tl.constexpr,
):
    """Per-stream fused residual combine + RMSNorm + ConvRot H4 + INT8 quant with optional PDL."""
    gdc_launch_dependents(use_pdl, 64)
    pid = tl.program_id(0).to(tl.int64)
    total_streams = tl.cast(total_rows, tl.int64) * num_streams
    if pid >= total_streams:
        return
    tok_idx = pid // num_streams
    g_idx = pid % num_streams
    h_dim_i64 = tl.cast(hidden_dim, tl.int64)

    x_row_off = (tok_idx if has_residual_scale else pid) * tl.cast(sx_row, tl.int64)
    r_row_off = pid * tl.cast(sr_row, tl.int64)
    aux_row_off = (tok_idx if has_residual_scale else pid) * tl.cast(saux_row, tl.int64)
    w_group_off = (
        g_idx * tl.cast(snw_group, tl.int64)
        if (has_norm_weight and is_grouped_norm_weight)
        else tl.cast(0, tl.int64)
    )
    if has_residual_scale:
        rs_val = tl.load(res_scale_ptr + pid * tl.cast(srs_row, tl.int64)).to(tl.float32)
        if res_scale_hc_sigmoid:
            rs_val = 2.0 * tl.sigmoid(rs_val / tl.cast(num_streams, tl.float32))
    else:
        rs_val = 1.0
    if has_residual_aux and has_residual_aux_gate:
        ag_idx = tok_idx if has_residual_scale else pid
        ag_val = tl.load(aux_gate_ptr + ag_idx * tl.cast(sag_row, tl.int64)).to(tl.float32)
    else:
        ag_val = 0.0

    offs_h = tl.arange(0, block_h).to(tl.int64)
    h_mask = offs_h < hidden_dim
    x_val = load_with_optional_residual(
        x_ptr,
        res_ptr,
        aux_ptr,
        x_row_off,
        r_row_off,
        aux_row_off,
        rs_val,
        ag_val,
        offs_h,
        h_mask,
        has_residual,
        has_residual_scale,
        has_residual_aux,
        has_residual_aux_gate,
    )
    if has_norm:
        inv_rms = tl.rsqrt(tl.sum(x_val * x_val, axis=0) / hidden_dim + eps)
        x_val = apply_rms_scale_and_gate(
            x_val * inv_rms,
            nw_ptr,
            w_group_off,
            nw_ptr,
            0,
            offs_h,
            tl.cast(snw_d, tl.int64),
            h_mask,
            weight_offset,
            has_norm_weight,
            has_norm_weight_offset,
            False,
            False,
        )
        if write_y_norm:
            y_out = x_val.to(y_norm_ptr.dtype.element_ty)
            tl.store(y_norm_ptr + pid * h_dim_i64 + offs_h, y_out, mask=h_mask)
            x_val = y_out.to(tl.float32)

    rot = rotate_hadamard_groups(x_val, block_h, group_size, False, use_warp32, accelerator_backend)
    reciprocal_scale: tl.constexpr = accelerator_backend == "hip"
    if has_static_scale:
        scale = tl.load(act_scale_ptr).to(tl.float32)
        tl.store(xs_ptr + pid, scale)
        q_scale = scale / inv_sqrt_g
    else:
        amax = tl.max(tl.abs(rot), axis=0)
        q_scale = tl.maximum(int8_scale_from_max(amax, reciprocal_scale), 1e-30 / inv_sqrt_g)
        tl.store(xs_ptr + pid, q_scale * inv_sqrt_g)
    tl.store(
        xq_ptr + pid * h_dim_i64 + offs_h,
        round_to_int8(rot / q_scale),
        mask=h_mask,
    )


@triton.jit
def _hc_down_unquantized_inj_accum(
    winj_unquantized_ptr,
    x_hp_ptr,
    inj_n,
    inj_mask,
    m_i64,
    m_mask,
    sx_i64,
    sw_i64,
    k_start,
    k_end,
    block_k: tl.constexpr,
    one_shot: tl.constexpr,
    use_pdl: tl.constexpr,
):
    # Prefetch first cold unquantized inject weight tile BEFORE gdc_wait so DRAM overlaps Stage 1
    # (which writes x_hp_ptr when residual or RMSNorm prologue is fused).
    offs_k0 = k_start + tl.arange(0, block_k)
    k_mask0 = offs_k0 < k_end
    k0_i64 = offs_k0.to(tl.int64)
    w0 = tl.load(
        winj_unquantized_ptr + inj_n[:, None].to(tl.int64) * sw_i64 + k0_i64[None, :],
        mask=inj_mask[:, None] & k_mask0[None, :],
        other=0.0,
        eviction_policy="evict_first",
    )
    gdc_wait(use_pdl)
    x0 = tl.load(
        x_hp_ptr + m_i64[:, None] * sx_i64 + k0_i64[None, :],
        mask=m_mask[:, None] & k_mask0[None, :],
        other=0.0,
    )
    acc_f = tl.dot(x0, tl.trans(w0), out_dtype=tl.float32)
    if not one_shot:
        for k0 in range(k_start + block_k, k_end, block_k):
            offs_k = k0 + tl.arange(0, block_k)
            k_mask = offs_k < k_end
            k_i64 = offs_k.to(tl.int64)
            w_tile = tl.load(
                winj_unquantized_ptr + inj_n[:, None].to(tl.int64) * sw_i64 + k_i64[None, :],
                mask=inj_mask[:, None] & k_mask[None, :],
                other=0.0,
                eviction_policy="evict_first",
            )
            x_tile = tl.load(
                x_hp_ptr + m_i64[:, None] * sx_i64 + k_i64[None, :],
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            acc_f = tl.dot(x_tile, tl.trans(w_tile), acc_f, out_dtype=tl.float32)
    return acc_f


@triton.jit(do_not_specialize=["total_rows"])
def hc_down_int8_tc_kernel(
    xq_ptr,
    xs_ptr,
    wq_ptr,
    ws_ptr,
    x_hp_ptr,
    winj_unquantized_ptr,
    winj_q_ptr,
    winj_s_ptr,
    partials_ptr,
    total_rows,
    rank,
    flat_dim,
    n_down,
    sx_hp_row,
    sw_inj_row,
    inject_mode: tl.constexpr,
    split_k: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
    use_pdl: tl.constexpr,
    num_streams: tl.constexpr,
    hidden_dim: tl.constexpr,
    one_shot: tl.constexpr,
):
    """Small-batch INT8 Tensor-Core/WMMA Split-K ``down_proj`` (+ optional ``inject_proj``)."""
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_k = tl.program_id(2)

    offs_m = pid_m * block_m + tl.arange(0, block_m)
    m_mask = offs_m < total_rows
    m_i64 = offs_m.to(tl.int64)
    offs_n = pid_n * block_n + tl.arange(0, block_n)
    n_mask = offs_n < n_down
    n_i64 = offs_n.to(tl.int64)
    flat_i64 = tl.cast(flat_dim, tl.int64)
    total_rows_i64 = tl.cast(total_rows, tl.int64)

    k_per_split = ((flat_dim + split_k - 1) // split_k + block_k - 1) // block_k * block_k
    k_start = pid_k * k_per_split
    k_end = tl.minimum(k_start + k_per_split, flat_dim)
    out_base = (pid_k.to(tl.int64) * total_rows_i64 + m_i64[:, None]) * n_down + n_i64[None, :]

    if k_start >= k_end:
        tl.store(
            partials_ptr + out_base,
            tl.zeros((block_m, block_n), dtype=tl.float32),
            mask=m_mask[:, None] & n_mask[None, :],
        )
        return

    if inject_mode == 1 and pid_n * block_n >= rank:
        acc_f = _hc_down_unquantized_inj_accum(
            winj_unquantized_ptr,
            x_hp_ptr,
            offs_n - rank,
            (offs_n >= rank) & n_mask,
            m_i64,
            m_mask,
            tl.cast(sx_hp_row, tl.int64),
            tl.cast(sw_inj_row, tl.int64),
            k_start,
            k_end,
            block_k,
            one_shot,
            use_pdl,
        )
        tl.store(partials_ptr + out_base, acc_f, mask=m_mask[:, None] & n_mask[None, :])
        return

    if inject_mode == 2:
        is_inj = offs_n >= rank
        w_row_ptrs = tl.where(
            is_inj, winj_q_ptr + (n_i64 - rank) * flat_i64, wq_ptr + n_i64 * flat_i64
        )
        ws_ptrs = tl.where(is_inj, winj_s_ptr + (n_i64 - rank), ws_ptr + n_i64)
    else:
        w_row_ptrs = wq_ptr + n_i64 * flat_i64
        ws_ptrs = ws_ptr + n_i64

    # Prefetch first cold weight tile + scales BEFORE gdc_wait so DRAM overlaps input prep.
    offs_k0 = k_start + tl.arange(0, block_k)
    k_mask0 = offs_k0 < k_end
    k0_i64 = offs_k0.to(tl.int64)
    w0 = tl.load(
        w_row_ptrs[:, None] + k0_i64[None, :],
        mask=n_mask[:, None] & k_mask0[None, :],
        other=0,
        eviction_policy="evict_first",
    )
    ws = tl.load(ws_ptrs, mask=n_mask, other=0.0)
    gdc_wait(use_pdl)

    x0 = tl.load(
        xq_ptr + m_i64[:, None] * flat_i64 + k0_i64[None, :],
        mask=m_mask[:, None] & k_mask0[None, :],
        other=0,
    )
    acc_i32 = tl.dot(x0, tl.trans(w0), out_dtype=tl.int32)
    if not one_shot:
        for k0 in range(k_start + block_k, k_end, block_k):
            offs_k = k0 + tl.arange(0, block_k)
            k_mask = offs_k < k_end
            k_i64 = offs_k.to(tl.int64)
            w_tile = tl.load(
                w_row_ptrs[:, None] + k_i64[None, :],
                mask=n_mask[:, None] & k_mask[None, :],
                other=0,
                eviction_policy="evict_first",
            )
            x_tile = tl.load(
                xq_ptr + m_i64[:, None] * flat_i64 + k_i64[None, :],
                mask=m_mask[:, None] & k_mask[None, :],
                other=0,
            )
            acc_i32 = tl.dot(x_tile, tl.trans(w_tile), acc_i32, out_dtype=tl.int32)
    g0 = k_start // hidden_dim
    xs = tl.load(xs_ptr + m_i64 * num_streams + g0, mask=m_mask, other=0.0)
    res = acc_i32.to(tl.float32) * (xs[:, None] * ws[None, :])
    tl.store(partials_ptr + out_base, res, mask=m_mask[:, None] & n_mask[None, :])


@triton.jit(do_not_specialize=["total_rows", "down_scale"])
def hc_reduce_rot_quant_kernel(
    partials_ptr,
    down_bias_ptr,
    inj_bias_ptr,
    up_act_scale_ptr,
    hq_ptr,
    hs_ptr,
    inj_out_ptr,
    total_rows,
    rank,
    num_streams,
    n_down,
    active_split_k,
    down_scale,
    use_silu: tl.constexpr,
    has_down_bias: tl.constexpr,
    has_inj: tl.constexpr,
    has_inj_bias: tl.constexpr,
    has_static_scale: tl.constexpr,
    split_k: tl.constexpr,
    group_size: tl.constexpr,
    inv_sqrt_g: tl.constexpr,
    block_r: tl.constexpr,
    block_g: tl.constexpr,
    accelerator_backend: tl.constexpr,
    use_pdl: tl.constexpr,
):
    """Unified Split-K reduction + bias + SiLU + ConvRot INT8 quant for ``M=1`` and ``M=2..128``."""
    row = tl.program_id(0).to(tl.int64)
    if row >= total_rows:
        return
    total_rows_i64 = tl.cast(total_rows, tl.int64)
    rank_i64 = tl.cast(rank, tl.int64)
    gdc_wait(use_pdl)
    gdc_launch_dependents(use_pdl, 128)

    offs_r = tl.arange(0, block_r)
    r_mask = offs_r < rank
    r_i64 = offs_r.to(tl.int64)
    if split_k * block_r <= 8192:
        offs_sk = tl.arange(0, split_k)
        sk_mask = offs_sk < active_split_k
        p = tl.load(
            partials_ptr
            + (offs_sk[:, None].to(tl.int64) * total_rows_i64 + row) * n_down
            + r_i64[None, :],
            mask=sk_mask[:, None] & r_mask[None, :],
            other=0.0,
        )
        h = tl.sum(p, axis=0)
    else:
        chunk_sk: tl.constexpr = 8192 // block_r
        h = tl.zeros((block_r,), dtype=tl.float32)
        for sk0 in tl.static_range(0, split_k, chunk_sk):
            offs_sk = sk0 + tl.arange(0, chunk_sk)
            sk_mask = offs_sk < active_split_k
            p = tl.load(
                partials_ptr
                + (offs_sk[:, None].to(tl.int64) * total_rows_i64 + row) * n_down
                + r_i64[None, :],
                mask=sk_mask[:, None] & r_mask[None, :],
                other=0.0,
            )
            h += tl.sum(p, axis=0)
    h = h * down_scale
    if has_down_bias:
        h = h + tl.load(down_bias_ptr + r_i64, mask=r_mask, other=0.0).to(tl.float32)
    if use_silu:
        h = h * tl.sigmoid(h)
    h = tl.where(r_mask, h, 0.0)

    rot = (
        rotate_hadamard_groups(h, block_r, group_size, False, False, accelerator_backend)
        * inv_sqrt_g
    )
    rot = tl.where(r_mask, rot, 0.0)
    if has_static_scale:
        scale = tl.load(up_act_scale_ptr).to(tl.float32)
    else:
        amax = tl.max(tl.abs(rot), axis=0)
        reciprocal_scale: tl.constexpr = accelerator_backend == "hip"
        scale = tl.maximum(int8_scale_from_max(amax, reciprocal_scale=reciprocal_scale), 1e-30)
    hq = round_to_int8(rot / scale)
    tl.store(hs_ptr + row, scale)
    tl.store(hq_ptr + row * rank_i64 + r_i64, hq, mask=r_mask)

    if has_inj:
        g_offs = tl.arange(0, block_g)
        g_mask = g_offs < num_streams
        g_i64 = g_offs.to(tl.int64)
        offs_sk = tl.arange(0, split_k)
        sk_mask = offs_sk < active_split_k
        ip = tl.load(
            partials_ptr
            + (offs_sk[:, None].to(tl.int64) * total_rows_i64 + row) * n_down
            + rank
            + g_i64[None, :],
            mask=sk_mask[:, None] & g_mask[None, :],
            other=0.0,
        )
        inj = tl.sum(ip, axis=0)
        if has_inj_bias:
            inj = inj + tl.load(inj_bias_ptr + g_i64, mask=g_mask, other=0.0).to(tl.float32)
        tl.store(
            inj_out_ptr + row * num_streams + g_i64,
            inj.to(inj_out_ptr.dtype.element_ty),
            mask=g_mask,
        )


@triton.jit(do_not_specialize=["total_rows"])
def hc_up_mix_int8_tc_kernel(
    hq_ptr,
    hs_ptr,
    wq_ptr,
    ws_ptr,
    x_ptr,
    up_bias_ptr,
    out_ptr,
    total_rows,
    rank,
    hidden_dim,
    sx_row,
    num_streams: tl.constexpr,
    block_g: tl.constexpr,
    has_up_bias: tl.constexpr,
    r_fits: tl.constexpr,
    block_m: tl.constexpr,
    block_h: tl.constexpr,
    block_r: tl.constexpr,
    use_pdl: tl.constexpr,
):
    """Packed INT8 Tensor-Core/WMMA ``up_proj`` + ``sigmoid`` gating + stream mean over ``G``."""
    pid_h = tl.program_id(0)
    pid_m = tl.program_id(1)

    offs_m = pid_m * block_m + tl.arange(0, block_m)
    m_mask = offs_m < total_rows
    m_i64 = offs_m.to(tl.int64)

    gh: tl.constexpr = block_g * block_h
    offs_gh = tl.arange(0, gh)
    g_idx = offs_gh // block_h
    h_local = offs_gh % block_h
    h_abs = pid_h * block_h + h_local
    gh_mask = (g_idx < num_streams) & (h_abs < hidden_dim)

    h_dim_i64 = tl.cast(hidden_dim, tl.int64)
    rank_i64 = tl.cast(rank, tl.int64)
    sx_i64 = tl.cast(sx_row, tl.int64)
    row_ids = g_idx.to(tl.int64) * h_dim_i64 + h_abs.to(tl.int64)

    # Prefetch first cold up_weight tile + scales + bias BEFORE gdc_wait!
    offs_r0 = tl.arange(0, block_r)
    r_mask0 = offs_r0 < rank
    r0_i64 = offs_r0.to(tl.int64)
    w0 = tl.load(
        wq_ptr + row_ids[:, None] * rank_i64 + r0_i64[None, :],
        mask=gh_mask[:, None] & r_mask0[None, :],
        other=0,
        eviction_policy="evict_first",
    )
    ws = tl.load(ws_ptr + row_ids, mask=gh_mask, other=0.0)
    b_vals = (
        tl.load(up_bias_ptr + row_ids, mask=gh_mask, other=0.0).to(tl.float32)
        if has_up_bias
        else ws
    )
    gdc_wait(use_pdl)

    h0 = tl.load(
        hq_ptr + m_i64[:, None] * rank_i64 + r0_i64[None, :],
        mask=m_mask[:, None] & r_mask0[None, :],
        other=0,
    )
    hs = tl.load(hs_ptr + m_i64, mask=m_mask, other=0.0)
    acc_i32 = tl.dot(h0, tl.trans(w0), out_dtype=tl.int32)
    if not r_fits:
        for r0 in range(block_r, rank, block_r):
            offs_r = r0 + tl.arange(0, block_r)
            r_mask = offs_r < rank
            r_i64 = offs_r.to(tl.int64)
            w_q = tl.load(
                wq_ptr + row_ids[:, None] * rank_i64 + r_i64[None, :],
                mask=gh_mask[:, None] & r_mask[None, :],
                other=0,
                eviction_policy="evict_first",
            )
            h_q = tl.load(
                hq_ptr + m_i64[:, None] * rank_i64 + r_i64[None, :],
                mask=m_mask[:, None] & r_mask[None, :],
                other=0,
            )
            acc_i32 = tl.dot(h_q, tl.trans(w_q), acc_i32, out_dtype=tl.int32)

    gate = acc_i32.to(tl.float32) * (hs[:, None] * ws[None, :])
    if has_up_bias:
        gate = gate + b_vals[None, :]

    xv = tl.load(
        x_ptr + m_i64[:, None] * sx_i64 + row_ids[None, :],
        mask=m_mask[:, None] & gh_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    prod = tl.where(gh_mask[None, :], tl.sigmoid(gate) * xv, 0.0).reshape(block_m, block_g, block_h)
    mix = tl.sum(prod, axis=1) * (1.0 / num_streams)

    offs_h = pid_h * block_h + tl.arange(0, block_h)
    h_mask = offs_h < hidden_dim
    tl.store(
        out_ptr + m_i64[:, None] * h_dim_i64 + offs_h.to(tl.int64)[None, :],
        mix.to(out_ptr.dtype.element_ty),
        mask=m_mask[:, None] & h_mask[None, :],
    )
