"""Pure-Triton shared ConvRot INT8 small-batch Tensor-Core/WMMA kernels for ``hc_prepare``."""

# Triton JIT kernels do not use Python runtime type annotations or narrow signatures.
# pyright: reportArgumentType=false, reportAttributeAccessIssue=false, reportCallIssue=false
# pyright: reportGeneralTypeIssues=false, reportIndexIssue=false

from __future__ import annotations

import triton
import triton.language as tl

from piper_kernels._rms_norm.kernels import apply_rms_scale_and_gate
from piper_kernels._triton.primitives import (
    gdc_launch_dependents,
    gdc_wait,
    int8_scale_from_max,
    round_to_int8,
)
from piper_kernels.weights._convrot.kernels import rotate_hadamard_groups

from .hc_prologue import hc_load_with_optional_residual


@triton.jit(do_not_specialize=["total_rows"])
def hc_prep_int8_streams_kernel(
    x_ptr,
    res_ptr,
    res_scale_ptr,
    nw_ptr,
    act_scale_ptr,
    winj_ptr,
    y_norm_ptr,
    xq_ptr,
    xs_ptr,
    inj_part_ptr,
    total_rows,
    num_streams,
    hidden_dim,
    sx_row,
    sr_row,
    srs_row,
    snw_group,
    snw_d,
    sw_inj_row,
    eps,
    weight_offset,
    block_h: tl.constexpr,
    block_g: tl.constexpr,
    group_size: tl.constexpr,
    inv_sqrt_g: tl.constexpr,
    has_residual: tl.constexpr,
    has_residual_scale: tl.constexpr,
    res_scale_hc_sigmoid: tl.constexpr,
    has_norm: tl.constexpr,
    has_norm_weight: tl.constexpr,
    is_grouped_norm_weight: tl.constexpr,
    has_norm_weight_offset: tl.constexpr,
    write_y_norm: tl.constexpr,
    has_static_scale: tl.constexpr,
    has_unquantized_inj: tl.constexpr,
    accelerator_backend: tl.constexpr,
    use_warp32: tl.constexpr,
    use_pdl: tl.constexpr,
):
    """Per-stream fused residual + RMSNorm + optional unquantized inject + ConvRot H4 + INT8."""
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

    offs_h = tl.arange(0, block_h).to(tl.int64)
    h_mask = offs_h < hidden_dim
    x_val = hc_load_with_optional_residual(
        x_ptr,
        res_ptr,
        x_row_off,
        r_row_off,
        rs_val,
        offs_h,
        h_mask,
        has_residual,
        has_residual_scale,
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

    if has_unquantized_inj:
        # Compute each stream's partial dot against unquantized inject_weight while x_val is
        # already in registers; hc_reduce_rot_quant_kernel sums the num_streams partials.
        sw_inj_i64 = tl.cast(sw_inj_row, tl.int64)
        col_off = g_idx * h_dim_i64 + offs_h
        inj_base = pid * num_streams
        if block_g * block_h <= 16384:
            og = tl.arange(0, block_g)
            og_mask = og < num_streams
            wi = tl.load(
                winj_ptr + og[:, None].to(tl.int64) * sw_inj_i64 + col_off[None, :],
                mask=og_mask[:, None] & h_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            dots = tl.sum(wi * x_val[None, :], axis=1)
            tl.store(inj_part_ptr + inj_base + og.to(tl.int64), dots, mask=og_mask)
        else:
            for og in range(num_streams):
                wi = tl.load(
                    winj_ptr + tl.cast(og, tl.int64) * sw_inj_i64 + col_off,
                    mask=h_mask,
                    other=0.0,
                ).to(tl.float32)
                tl.store(inj_part_ptr + inj_base + og, tl.sum(x_val * wi, axis=0))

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


@triton.jit(do_not_specialize=["total_rows"])
def hc_down_int8_tc_kernel(
    xq_ptr,
    xs_ptr,
    wq_ptr,
    ws_ptr,
    winj_q_ptr,
    winj_s_ptr,
    partials_ptr,
    total_rows,
    rank,
    flat_dim,
    partials_stride,
    has_quant_inj: tl.constexpr,
    split_k: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
    use_pdl: tl.constexpr,
    num_streams: tl.constexpr,
    hidden_dim: tl.constexpr,
    pdl_prefetch_w0: tl.constexpr = False,
):
    """Small-batch INT8 Tensor-Core/WMMA Split-K ``down_proj`` (+ optional quantized inject).

    Dedicated ``pid_n`` tiles cover ``down_proj`` (``[0, cdiv(rank, block_n))``) and optional
    quantized ``inject_proj`` (``[cdiv(rank, block_n), ...)``) so every CTA reads from a single
    uniform base pointer (preserving ``cp.async`` pipelining with zero spills).
    """
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_k = tl.program_id(2)

    offs_m = pid_m * block_m + tl.arange(0, block_m)
    m_mask = offs_m < total_rows
    m_i64 = offs_m.to(tl.int64)
    # Stage-1 dispatch enforces hidden_dim % block_k == 0 (block_k >= 64) and pads partials rows
    # to a multiple of 16 so INT8 loads and FP32 partial stores stay 128-bit vectorized.
    flat_i64 = tl.multiple_of(tl.cast(flat_dim, tl.int64), 16)
    pstride_i64 = tl.multiple_of(tl.cast(partials_stride, tl.int64), 16)
    total_rows_i64 = tl.cast(total_rows, tl.int64)

    if has_quant_inj:
        down_n_tiles = (rank + block_n - 1) // block_n
        is_inj_tile = pid_n >= down_n_tiles
    else:
        down_n_tiles = 0
        is_inj_tile = False

    if is_inj_tile:
        col_start = (pid_n - down_n_tiles) * block_n
        n_limit = num_streams
        w_base = winj_q_ptr
        ws_base = winj_s_ptr
        out_col_start = rank + col_start
    else:
        col_start = pid_n * block_n
        n_limit = rank
        w_base = wq_ptr
        ws_base = ws_ptr
        out_col_start = col_start

    offs_n = col_start + tl.arange(0, block_n)
    n_mask = offs_n < n_limit
    n_i64 = offs_n.to(tl.int64)
    out_n_i64 = (out_col_start + tl.arange(0, block_n)).to(tl.int64)

    k_per_split = ((flat_dim + split_k - 1) // split_k + block_k - 1) // block_k * block_k
    k_start = pid_k * k_per_split
    k_end = tl.minimum(k_start + k_per_split, flat_dim)
    out_base = (pid_k.to(tl.int64) * total_rows_i64 + m_i64[:, None]) * pstride_i64 + out_n_i64[
        None, :
    ]

    if k_start >= k_end:
        tl.store(
            partials_ptr + out_base,
            tl.zeros((block_m, block_n), dtype=tl.float32),
            mask=m_mask[:, None] & n_mask[None, :],
        )
        return

    ws = tl.load(ws_base + n_i64, mask=n_mask, other=0.0)
    if pdl_prefetch_w0:
        # Prefetch first cold weight tile BEFORE gdc_wait on num_stages=1 tiles so DRAM
        # overlaps Stage 1 without breaking multi-stage cp.async pipeline warmup.
        offs_k0 = tl.multiple_of(k_start + tl.arange(0, block_k), 16)
        k0_i64 = offs_k0.to(tl.int64)
        w0 = tl.load(
            w_base + n_i64[:, None] * flat_i64 + k0_i64[None, :],
            mask=n_mask[:, None],
            other=0,
            eviction_policy="evict_first",
        )
        gdc_wait(use_pdl)
        x0 = tl.load(
            xq_ptr + m_i64[:, None] * flat_i64 + k0_i64[None, :],
            mask=m_mask[:, None],
            other=0,
        )
        acc_i32 = tl.dot(x0, tl.trans(w0), out_dtype=tl.int32)
        for k0 in range(k_start + block_k, k_end, block_k):
            offs_k = tl.multiple_of(k0 + tl.arange(0, block_k), 16)
            k_i64 = offs_k.to(tl.int64)
            x_tile = tl.load(
                xq_ptr + m_i64[:, None] * flat_i64 + k_i64[None, :],
                mask=m_mask[:, None],
                other=0,
            )
            w_tile = tl.load(
                w_base + n_i64[:, None] * flat_i64 + k_i64[None, :],
                mask=n_mask[:, None],
                other=0,
                eviction_policy="evict_first",
            )
            acc_i32 = tl.dot(x_tile, tl.trans(w_tile), acc_i32, out_dtype=tl.int32)
    else:
        gdc_wait(use_pdl)
        acc_i32 = tl.zeros((block_m, block_n), dtype=tl.int32)
        for k0 in range(k_start, k_end, block_k):
            offs_k = tl.multiple_of(k0 + tl.arange(0, block_k), 16)
            k_i64 = offs_k.to(tl.int64)
            x_tile = tl.load(
                xq_ptr + m_i64[:, None] * flat_i64 + k_i64[None, :],
                mask=m_mask[:, None],
                other=0,
            )
            w_tile = tl.load(
                w_base + n_i64[:, None] * flat_i64 + k_i64[None, :],
                mask=n_mask[:, None],
                other=0,
                eviction_policy="evict_first",
            )
            acc_i32 = tl.dot(x_tile, tl.trans(w_tile), acc_i32, out_dtype=tl.int32)

    g0 = k_start // hidden_dim
    xs = tl.load(xs_ptr + m_i64 * num_streams + g0, mask=m_mask, other=0.0)
    res = acc_i32.to(tl.float32) * (xs[:, None] * ws[None, :])
    tl.store(partials_ptr + out_base, res, mask=m_mask[:, None] & n_mask[None, :])


@triton.jit(do_not_specialize=["total_rows", "down_scale"])
def hc_reduce_rot_quant_kernel(
    partials_ptr,
    inj_part_ptr,
    down_bias_ptr,
    inj_bias_ptr,
    up_act_scale_ptr,
    hq_ptr,
    hs_ptr,
    inj_out_ptr,
    total_rows,
    rank,
    num_streams,
    partials_stride,
    active_split_k,
    down_scale,
    use_silu: tl.constexpr,
    has_down_bias: tl.constexpr,
    has_inj: tl.constexpr,
    has_inj_bias: tl.constexpr,
    inj_from_prep: tl.constexpr,
    has_static_scale: tl.constexpr,
    split_k: tl.constexpr,
    group_size: tl.constexpr,
    inv_sqrt_g: tl.constexpr,
    block_r: tl.constexpr,
    block_g: tl.constexpr,
    accelerator_backend: tl.constexpr,
    use_pdl: tl.constexpr,
):
    """Unified Split-K reduction + bias + SiLU + ConvRot INT8 quant for ``M=1`` and small-batch."""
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
            + (offs_sk[:, None].to(tl.int64) * total_rows_i64 + row) * partials_stride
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
                + (offs_sk[:, None].to(tl.int64) * total_rows_i64 + row) * partials_stride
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
        if inj_from_prep:
            ip = tl.load(
                inj_part_ptr + (row * num_streams + g_i64[:, None]) * num_streams + g_i64[None, :],
                mask=g_mask[:, None] & g_mask[None, :],
                other=0.0,
            )
            inj = tl.sum(ip, axis=0)
        else:
            offs_sk = tl.arange(0, split_k)
            sk_mask = offs_sk < active_split_k
            ip = tl.load(
                partials_ptr
                + (offs_sk[:, None].to(tl.int64) * total_rows_i64 + row) * partials_stride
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

    # ConvRot INT8 guarantees hidden_dim % group_size == 0 and rank % group_size == 0 (gs >= 16).
    h_dim_i64 = tl.multiple_of(tl.cast(hidden_dim, tl.int64), 16)
    rank_i64 = tl.multiple_of(tl.cast(rank, tl.int64), 16)
    sx_i64 = tl.cast(sx_row, tl.int64)
    row_ids = g_idx.to(tl.int64) * h_dim_i64 + h_abs.to(tl.int64)

    h_row_ptrs = hq_ptr + m_i64 * rank_i64
    w_row_ptrs = wq_ptr + row_ids * rank_i64

    if use_pdl or r_fits:
        # Prefetch chunk-0 cold up_weight (+ scales/bias under PDL) BEFORE gdc_wait so DRAM
        # overlaps Stage-3 reduction; defer scales/bias on non-PDL GPUs to save K-loop registers.
        ws = tl.load(ws_ptr + row_ids, mask=gh_mask, other=0.0) if use_pdl else None
        b_vals = (
            tl.load(up_bias_ptr + row_ids, mask=gh_mask, other=0.0).to(tl.float32)
            if (use_pdl and has_up_bias)
            else None
        )
        offs_r0 = tl.multiple_of(tl.arange(0, block_r), 16)
        r0_i64 = offs_r0.to(tl.int64)
        r_mask0 = r0_i64 < rank_i64
        w0 = tl.load(
            w_row_ptrs[:, None] + r0_i64[None, :],
            mask=gh_mask[:, None] & r_mask0[None, :],
            other=0,
            eviction_policy="evict_first",
        )
        gdc_wait(use_pdl)
        h0 = tl.load(
            h_row_ptrs[:, None] + r0_i64[None, :],
            mask=m_mask[:, None] & r_mask0[None, :],
            other=0,
        )
        acc_i32 = tl.dot(h0, tl.trans(w0), out_dtype=tl.int32)
        if not r_fits:
            for r0 in range(block_r, rank, block_r):
                offs_r = tl.multiple_of(r0 + tl.arange(0, block_r), 16)
                r_i64 = offs_r.to(tl.int64)
                r_mask = r_i64 < rank_i64
                h_q = tl.load(
                    h_row_ptrs[:, None] + r_i64[None, :],
                    mask=m_mask[:, None] & r_mask[None, :],
                    other=0,
                )
                w_q = tl.load(
                    w_row_ptrs[:, None] + r_i64[None, :],
                    mask=gh_mask[:, None] & r_mask[None, :],
                    other=0,
                    eviction_policy="evict_first",
                )
                acc_i32 = tl.dot(h_q, tl.trans(w_q), acc_i32, out_dtype=tl.int32)
    else:
        ws = None
        b_vals = None
        acc_i32 = tl.zeros((block_m, gh), dtype=tl.int32)
        for r0 in range(0, rank, block_r):
            offs_r = tl.multiple_of(r0 + tl.arange(0, block_r), 16)
            r_i64 = offs_r.to(tl.int64)
            r_mask = r_i64 < rank_i64
            h_q = tl.load(
                h_row_ptrs[:, None] + r_i64[None, :],
                mask=m_mask[:, None] & r_mask[None, :],
                other=0,
            )
            w_q = tl.load(
                w_row_ptrs[:, None] + r_i64[None, :],
                mask=gh_mask[:, None] & r_mask[None, :],
                other=0,
                eviction_policy="evict_first",
            )
            acc_i32 = tl.dot(h_q, tl.trans(w_q), acc_i32, out_dtype=tl.int32)

    if ws is None:
        ws = tl.load(ws_ptr + row_ids, mask=gh_mask, other=0.0)
    hs = tl.load(hs_ptr + m_i64, mask=m_mask, other=0.0)
    gate = acc_i32.to(tl.float32) * (hs[:, None] * ws[None, :])
    if has_up_bias:
        if b_vals is None:
            b_vals = tl.load(up_bias_ptr + row_ids, mask=gh_mask, other=0.0).to(tl.float32)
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
