"""Fused WMMA/Tensor-Core ReLU-sum sparse indexer block scoring kernels (float and INT8)."""

# Triton JIT kernels use untyped pointer and constexpr signatures not modeled by static type stubs.
# pyright: reportArgumentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false, reportOptionalMemberAccess=false, reportUnboundVariable=false

from __future__ import annotations

import triton
import triton.language as tl

from piper_kernels._triton.primitives import (
    f32_to_sortable_u32,
    gdc_launch_dependents,
    gdc_wait,
    round_to_int8,
)

from ._bounds import _as_i64, _load_row_bounds, _row_visibility_bounds

_SORTABLE_ZERO_U32 = tl.constexpr(0x80000000)


@triton.jit
def sparse_indexer_quantize_q_int8_kernel(
    q_ptr,  # [B, Q, H, D] fp16/bf16/fp32
    w_ptr,  # [B, Q, H] or dummy
    q_i8_ptr,  # [B, Q, H, D] int8 contiguous
    q_eff_sc_ptr,  # [B, Q, H] fp32 contiguous (= q_scale * scale * optional_w)
    stride_qb,
    stride_qq,
    stride_qh,
    stride_wb,
    stride_wq,
    stride_wh,
    stride_qib,
    stride_qiq,
    stride_qih,
    stride_qsb,
    stride_qsq,
    num_idx_heads,
    idx_dim,
    scale,
    has_weights: tl.constexpr,
    block_d: tl.constexpr,
    use_pdl: tl.constexpr = False,
):
    """Symmetric per-(b, q, h) INT8 quantization of query with folded dot scale & head weight."""
    pid_qh = tl.program_id(0)
    pid_b = tl.program_id(1)
    q_idx = pid_qh // num_idx_heads
    h_idx = pid_qh - q_idx * num_idx_heads

    b_i64 = _as_i64(pid_b)
    q_i64 = _as_i64(q_idx)
    h_i64 = _as_i64(h_idx)

    d_offs = tl.arange(0, block_d)
    d_mask = d_offs < idx_dim
    d_i64 = d_offs.to(tl.int64)

    q_base = q_ptr + b_i64 * stride_qb + q_i64 * stride_qq + h_i64 * stride_qh
    x = tl.load(q_base + d_i64, mask=d_mask, other=0.0).to(tl.float32)
    amax = tl.max(tl.where(d_mask, tl.abs(x), 0.0), axis=0)
    inv_sc = tl.where(amax > 0.0, 127.0 / amax, 0.0)
    x_i8 = round_to_int8(x * inv_sc, symmetric=True)

    out_base = q_i8_ptr + b_i64 * stride_qib + q_i64 * stride_qiq + h_i64 * stride_qih
    tl.store(out_base + d_i64, x_i8, mask=d_mask)

    q_eff_sc = (amax / 127.0) * scale
    if has_weights:
        w_val = tl.load(w_ptr + b_i64 * stride_wb + q_i64 * stride_wq + h_i64 * stride_wh).to(
            tl.float32
        )
        q_eff_sc = q_eff_sc * w_val
    tl.store(q_eff_sc_ptr + b_i64 * stride_qsb + q_i64 * stride_qsq + h_i64, q_eff_sc)
    gdc_launch_dependents(use_pdl)


@triton.jit
def _vectorized_need_q(
    q_local0,
    q_mask0,
    q_off,
    q_start,
    avail,
    k_tile_start,
    k_tile_end,
    top_k,
    block_tokens_i64,
    win_l_i64,
    eff_r_i64,
    block_q: tl.constexpr,
):
    """Compute per-row mask indicating which query rows need scoring for this K tile."""
    p_q = q_off + (q_start + q_local0).to(tl.int64)
    if eff_r_i64 >= 0:
        max_tok = p_q + eff_r_i64
        complete_blocks = tl.where(max_tok >= 0, (max_tok + 1) // block_tokens_i64, 0)
        b_end_q = tl.minimum(avail, complete_blocks)
    else:
        b_end_q = tl.full((block_q,), avail, dtype=tl.int64)

    if win_l_i64 >= 0:
        min_tok = p_q - win_l_i64
        raw_b_start = tl.where(min_tok > 0, min_tok // block_tokens_i64, 0)
        b_start_q = tl.minimum(raw_b_start, b_end_q)
    else:
        b_start_q = tl.zeros((block_q,), dtype=tl.int64)

    vis_q = tl.maximum(b_end_q - b_start_q, 0)
    return q_mask0 & (vis_q > top_k) & (k_tile_start < b_end_q) & (k_tile_end > b_start_q)


@triton.jit
def _load_masked_2d(ptrs, m0, m1, exact_1: tl.constexpr, is_int8: tl.constexpr):
    """Load a 2-D tile with mask ``m0`` (or ``m0 & m1`` when ``not EXACT_1``)."""
    return tl.load(ptrs, mask=m0 if exact_1 else (m0 & m1), other=0 if is_int8 else 0.0)


@triton.jit
def _dot_tile(q_tile, k_tile, acc, is_int8: tl.constexpr, use_ieee_dot: tl.constexpr):
    """Compute or accumulate ``q_tile @ k_tile`` for INT8, IEEE FP32, or BF16/FP16."""
    if acc is None:
        if is_int8:
            return tl.dot(q_tile, k_tile, out_dtype=tl.int32)
        elif use_ieee_dot:
            return tl.dot(q_tile, k_tile, out_dtype=tl.float32, input_precision="ieee")
        else:
            return tl.dot(q_tile, k_tile, out_dtype=tl.float32)
    elif is_int8:
        return tl.dot(q_tile, k_tile, acc, out_dtype=tl.int32)
    elif use_ieee_dot:
        return tl.dot(q_tile, k_tile, acc, out_dtype=tl.float32, input_precision="ieee")
    else:
        return tl.dot(q_tile, k_tile, acc, out_dtype=tl.float32)


@triton.jit
def _weighted_relu_sum(
    acc,
    w_row_base,
    stride_wh,
    q_mask0,
    h0,
    num_idx_heads,
    scale,
    block_q: tl.constexpr,
    block_h: tl.constexpr,
    block_k: tl.constexpr,
    is_int8: tl.constexpr,
    has_weights: tl.constexpr,
    exact_h: tl.constexpr,
):
    """Apply ReLU, optional head weights/masking, and reduce across ``BLOCK_H`` heads."""
    pos = tl.maximum(acc, 0).to(tl.float32) if is_int8 else tl.maximum(acc * scale, 0.0)
    acc_3d = tl.reshape(pos, (block_q, block_h, block_k))
    h_local = h0 + tl.arange(0, block_h)
    h_valid = h_local < num_idx_heads
    if has_weights:
        w_ptrs = w_row_base + h_local.to(tl.int64)[None, :] * stride_wh
        w_mask = q_mask0[:, None] if exact_h else (q_mask0[:, None] & h_valid[None, :])
        acc_3d = acc_3d * tl.load(w_ptrs, mask=w_mask, other=0.0).to(tl.float32)[:, :, None]
    elif not exact_h:
        acc_3d = tl.where(h_valid[None, :, None], acc_3d, 0.0)
    return tl.sum(acc_3d, axis=1)


@triton.jit
def sparse_indexer_score_kernel(
    q_ptr,  # [B, Q, H, D] float, or pre-quantized int8 when IS_INT8
    k_ptr,  # [B, K_blocks, D] float, or int8 when IS_INT8
    k_sc_ptr,  # [B, K_blocks] fp32 when IS_INT8, or dummy
    w_ptr,  # [B, Q, H] optional head_weights, or pre-folded q_eff_sc when IS_INT8
    q_offsets_ptr,  # [B] int32 or dummy
    num_key_blocks_ptr,  # [B] int32 or dummy
    u_ptr,  # [B, Q_chunk, K_blocks] uint32
    stride_qb,
    stride_qq,
    stride_qh,
    stride_kb,
    stride_kk,
    stride_ksb,
    stride_wb,
    stride_wq,
    stride_wh,
    stride_ub,
    stride_uq,
    q_start,
    q_offset_scalar,
    q_chunk,
    k_blocks,
    num_idx_heads,
    idx_dim,
    top_k,
    block_tokens,
    window_left,
    eff_right,
    scale,
    is_int8: tl.constexpr,
    has_weights: tl.constexpr,
    has_q_offsets: tl.constexpr,
    has_num_key_blocks: tl.constexpr,
    use_ieee_dot: tl.constexpr,
    single_h_chunk: tl.constexpr,
    exact_h: tl.constexpr,
    exact_d: tl.constexpr,
    swap_grid: tl.constexpr,
    block_q: tl.constexpr,
    block_h: tl.constexpr,
    block_k: tl.constexpr,
    block_d: tl.constexpr,
    q_subs: tl.constexpr = 1,
    wait_q_pdl: tl.constexpr = False,
    use_pdl: tl.constexpr = False,
):
    """Score one ``[Q_SUBS * BLOCK_Q, BLOCK_K]`` tile (float or W8A8 INT8) into sortable uint32."""
    if swap_grid:
        pid_q = tl.program_id(0)
        pid_k = tl.program_id(1)
        pid_b = tl.program_id(2)
    else:
        pid_k = tl.program_id(0)
        pid_q = tl.program_id(1)
        pid_b = tl.program_id(2)

    b_i64 = _as_i64(pid_b)
    k_blocks_i64 = _as_i64(k_blocks)
    block_tokens_i64 = _as_i64(block_tokens)
    win_l_i64 = _as_i64(window_left)
    eff_r_i64 = _as_i64(eff_right)

    if has_q_offsets:
        q_off = tl.load(q_offsets_ptr + pid_b).to(tl.int64)
    else:
        q_off = _as_i64(q_offset_scalar)

    if has_num_key_blocks:
        avail = tl.minimum(
            tl.maximum(tl.load(num_key_blocks_ptr + pid_b).to(tl.int64), 0), k_blocks_i64
        )
    else:
        avail = k_blocks_i64

    k_tile_start = (pid_k * block_k).to(tl.int64)
    k_tile_end = tl.minimum(k_tile_start + block_k, avail)
    if k_tile_start >= avail:
        gdc_launch_dependents(use_pdl)
        return

    k_offs0 = k_tile_start + tl.arange(0, block_k).to(tl.int64)
    k_mask = k_offs0 < avail

    m: tl.constexpr = block_q * block_h
    m_offs = tl.arange(0, m)
    m_q = m_offs // block_h
    m_h = m_offs % block_h

    q_base = q_ptr + b_i64 * stride_qb
    k_base = k_ptr + b_i64 * stride_kb

    if q_subs > 1:
        # Single-D-tile K-reuse path (IS_INT8 & SINGLE_H_CHUNK & D_idx <= BLOCK_D):
        # load k_tile and k_sc once, then sweep Q_SUBS consecutive BLOCK_Q sub-tiles.
        q_group_start = pid_q * (q_subs * block_q)
        if q_group_start >= q_chunk:
            gdc_launch_dependents(use_pdl)
            return
        q_group_last = tl.minimum(q_group_start + q_subs * block_q - 1, q_chunk - 1)
        b_start_first, b_end_first, _, _ = _row_visibility_bounds(
            q_off + (q_start + q_group_start).to(tl.int64),
            avail,
            block_tokens_i64,
            win_l_i64,
            eff_r_i64,
        )
        b_start_last, b_end_last, _, _ = _row_visibility_bounds(
            q_off + (q_start + q_group_last).to(tl.int64),
            avail,
            block_tokens_i64,
            win_l_i64,
            eff_r_i64,
        )
        if (
            (k_tile_start >= b_end_last)
            | (k_tile_end <= b_start_first)
            | ((b_end_last - b_start_first) <= top_k)
        ):
            gdc_launch_dependents(use_pdl)
            return
        all_in_window = (
            (k_tile_end <= b_end_first)
            & (k_tile_start >= b_start_last)
            & ((b_end_first - b_start_last) > top_k)
        )

        d_offs = tl.arange(0, block_d)
        d_mask = d_offs < idx_dim
        k_ptrs = k_base + k_offs0[None, :] * stride_kk + d_offs[:, None]
        k_tile = _load_masked_2d(k_ptrs, k_mask[None, :], d_mask[:, None], exact_d, is_int8)
        if is_int8:
            k_sc = tl.load(k_sc_ptr + b_i64 * stride_ksb + k_offs0, mask=k_mask, other=0.0).to(
                tl.float32
            )

        # Wait for quantize_q_int8 after cold K tile prefetch has issued.
        gdc_wait(wait_q_pdl)
        for qs in range(q_subs):
            q_sub_base = q_group_start + qs * block_q
            q_local0 = q_sub_base + tl.arange(0, block_q)
            q_mask0 = q_local0 < q_chunk
            q_row_local = q_sub_base + m_q
            q_row_mask = q_row_local < q_chunk
            q_row_global = (q_start + q_row_local).to(tl.int64)
            qh_mask = q_row_mask if exact_h else (q_row_mask & (m_h < num_idx_heads))

            q_ptrs = (
                q_base
                + q_row_global[:, None] * stride_qq
                + m_h.to(tl.int64)[:, None] * stride_qh
                + d_offs[None, :]
            )
            q_tile = _load_masked_2d(q_ptrs, qh_mask[:, None], d_mask[None, :], exact_d, is_int8)

            acc = _dot_tile(q_tile, k_tile, None, is_int8, use_ieee_dot)

            q_global_w = (q_start + q_local0).to(tl.int64)
            w_sub_base = w_ptr + b_i64 * stride_wb + q_global_w[:, None] * stride_wq
            row_score = _weighted_relu_sum(
                acc,
                w_sub_base,
                stride_wh,
                q_mask0,
                0,
                num_idx_heads,
                scale,
                block_q=block_q,
                block_h=block_h,
                block_k=block_k,
                is_int8=is_int8,
                has_weights=has_weights,
                exact_h=exact_h,
            )
            if is_int8:
                row_score = row_score * k_sc[None, :]

            if all_in_window:
                need_q = q_mask0
            else:
                need_q = _vectorized_need_q(
                    q_local0,
                    q_mask0,
                    q_off,
                    q_start,
                    avail,
                    k_tile_start,
                    k_tile_end,
                    top_k,
                    block_tokens_i64,
                    win_l_i64,
                    eff_r_i64,
                    block_q=block_q,
                )
            u_val = f32_to_sortable_u32(row_score)
            u_ptrs = (
                u_ptr
                + b_i64 * stride_ub
                + q_local0.to(tl.int64)[:, None] * stride_uq
                + k_offs0[None, :]
            )
            tl.store(u_ptrs, u_val, mask=need_q[:, None] & k_mask[None, :])
        gdc_launch_dependents(use_pdl)
        return

    q_local0 = pid_q * block_q + tl.arange(0, block_q)
    q_mask0 = q_local0 < q_chunk
    need_q = _vectorized_need_q(
        q_local0,
        q_mask0,
        q_off,
        q_start,
        avail,
        k_tile_start,
        k_tile_end,
        top_k,
        block_tokens_i64,
        win_l_i64,
        eff_r_i64,
        block_q=block_q,
    )
    if tl.sum(need_q.to(tl.int32), axis=0) == 0:
        gdc_launch_dependents(use_pdl)
        return

    q_row_local = pid_q * block_q + m_q
    q_row_mask = q_row_local < q_chunk
    q_row_global = (q_start + q_row_local).to(tl.int64)

    gdc_wait(wait_q_pdl)
    q_global_w = (q_start + q_local0).to(tl.int64)
    w_row_base = w_ptr + b_i64 * stride_wb + q_global_w[:, None] * stride_wq
    if single_h_chunk:
        qh_mask = q_row_mask if exact_h else (q_row_mask & (m_h < num_idx_heads))
        acc = tl.zeros((m, block_k), dtype=tl.int32 if is_int8 else tl.float32)
        for d0 in range(0, idx_dim, block_d):
            d_offs = d0 + tl.arange(0, block_d)
            d_mask = d_offs < idx_dim
            q_ptrs = (
                q_base
                + q_row_global[:, None] * stride_qq
                + m_h.to(tl.int64)[:, None] * stride_qh
                + d_offs[None, :]
            )
            k_ptrs = k_base + k_offs0[None, :] * stride_kk + d_offs[:, None]
            q_tile = _load_masked_2d(q_ptrs, qh_mask[:, None], d_mask[None, :], exact_d, is_int8)
            k_tile = _load_masked_2d(k_ptrs, k_mask[None, :], d_mask[:, None], exact_d, is_int8)
            acc = _dot_tile(q_tile, k_tile, acc, is_int8=is_int8, use_ieee_dot=use_ieee_dot)

        row_score = _weighted_relu_sum(
            acc,
            w_row_base,
            stride_wh,
            q_mask0,
            0,
            num_idx_heads,
            scale,
            block_q=block_q,
            block_h=block_h,
            block_k=block_k,
            is_int8=is_int8,
            has_weights=has_weights,
            exact_h=exact_h,
        )
    else:
        row_score = tl.zeros((block_q, block_k), dtype=tl.float32)
        for h0 in range(0, num_idx_heads, block_h):
            h_idx = h0 + m_h
            qh_mask = q_row_mask & (h_idx < num_idx_heads)
            acc = tl.zeros((m, block_k), dtype=tl.int32 if is_int8 else tl.float32)
            for d0 in range(0, idx_dim, block_d):
                d_offs = d0 + tl.arange(0, block_d)
                d_mask = d_offs < idx_dim
                q_ptrs = (
                    q_base
                    + q_row_global[:, None] * stride_qq
                    + h_idx.to(tl.int64)[:, None] * stride_qh
                    + d_offs[None, :]
                )
                k_ptrs = k_base + k_offs0[None, :] * stride_kk + d_offs[:, None]
                q_tile = _load_masked_2d(
                    q_ptrs, qh_mask[:, None], d_mask[None, :], exact_d, is_int8
                )
                k_tile = _load_masked_2d(k_ptrs, k_mask[None, :], d_mask[:, None], exact_d, is_int8)
                acc = _dot_tile(q_tile, k_tile, acc, is_int8=is_int8, use_ieee_dot=use_ieee_dot)

            row_score += _weighted_relu_sum(
                acc,
                w_row_base,
                stride_wh,
                q_mask0,
                h0,
                num_idx_heads,
                scale,
                block_q=block_q,
                block_h=block_h,
                block_k=block_k,
                is_int8=is_int8,
                has_weights=has_weights,
                exact_h=False,
            )

    if is_int8:
        k_sc = tl.load(k_sc_ptr + b_i64 * stride_ksb + k_offs0, mask=k_mask, other=0.0).to(
            tl.float32
        )
        row_score = row_score * k_sc[None, :]

    u_val = f32_to_sortable_u32(row_score)
    u_ptrs = (
        u_ptr + b_i64 * stride_ub + q_local0.to(tl.int64)[:, None] * stride_uq + k_offs0[None, :]
    )
    tl.store(u_ptrs, u_val, mask=need_q[:, None] & k_mask[None, :])
    gdc_launch_dependents(use_pdl)


@triton.jit
def _load_q_chunk_f32(
    q_p0,
    d_offs,
    h_mask,
    idx_dim,
    offset: tl.constexpr,
    exact_h: tl.constexpr,
    exact_d: tl.constexpr,
):
    """Load one ``[BLOCK_H, BLOCK_D]`` query slice at ``OFFSET`` cast to FP32."""
    ptrs = q_p0 + offset if offset > 0 else q_p0
    if exact_h and exact_d:
        return tl.load(ptrs).to(tl.float32)
    d_valid = (d_offs + offset) < idx_dim if offset > 0 else d_offs < idx_dim
    mask = (
        h_mask[:, None]
        if (exact_d and not exact_h)
        else (
            d_valid[None, :] if (exact_h and not exact_d) else (h_mask[:, None] & d_valid[None, :])
        )
    )
    return tl.load(ptrs, mask=mask, other=0.0).to(tl.float32)


@triton.jit
def _load_k_chunk_i8(
    k_col,
    d_offs,
    in_b,
    idx_dim,
    offset: tl.constexpr,
    exact_d: tl.constexpr,
):
    """Load one ``[BLOCK_D, BLOCK_K]`` INT8 key slice at ``OFFSET``."""
    d_idx = d_offs + offset if offset > 0 else d_offs
    ptrs = k_col + d_idx[:, None]
    if exact_d:
        return tl.load(ptrs, mask=in_b[None, :], other=0)
    return tl.load(ptrs, mask=(d_idx[:, None] < idx_dim) & in_b[None, :], other=0)


@triton.jit
def sparse_indexer_score_hist_kernel(
    q_ptr,  # [B, Q, H, D] float (inline quantized to int8)
    k_ptr,  # [B, K_blocks, D] int8
    k_sc_ptr,  # [B, K_blocks] fp32
    w_ptr,  # [B, Q, H] optional head_weights, or dummy
    q_offsets_ptr,  # [B] int32 or dummy
    num_key_blocks_ptr,  # [B] int32 or dummy
    u_ptr,  # [B, Q_chunk, K_blocks] uint32
    hist_ptr,  # [B * Q_chunk, 2^HIST_BITS + 2] int32 (or dummy when not COMPUTE_HIST)
    stride_qb,
    stride_qq,
    stride_qh,
    stride_kb,
    stride_kk,
    stride_ksb,
    stride_wb,
    stride_wq,
    stride_wh,
    stride_ub,
    stride_uq,
    stride_hist_row,
    q_start,
    q_offset_scalar,
    q_chunk,
    k_blocks,
    num_idx_heads,
    idx_dim,
    top_k,
    num_splits,
    block_tokens,
    window_left,
    eff_right,
    scale,
    has_weights: tl.constexpr,
    has_q_offsets: tl.constexpr,
    has_num_key_blocks: tl.constexpr,
    exact_h: tl.constexpr,
    exact_d: tl.constexpr,
    hist_bits: tl.constexpr,
    block_h: tl.constexpr,
    block_k: tl.constexpr,
    block_d: tl.constexpr,
    d_chunks: tl.constexpr = 1,
    compute_hist: tl.constexpr = True,
    hist_block: tl.constexpr = 1024,
    wait_zero_pdl: tl.constexpr = False,
    use_pdl: tl.constexpr = False,
):
    """Fused INT8 decode scoring + inline Q quant + optional post-loop Pass-0 histogram.

    Grid: ``(num_splits, Q_chunk, batch)``. Each CTA loads and INT8-quantizes Q once
    (supporting both ``D_CHUNKS=1`` for ``D <= 128`` and ``D_CHUNKS=4, BLOCK_D=64`` for
    ``128 < D <= 256``), streams its K-tile split into ``u_buf``, and when ``COMPUTE_HIST``
    is true reloads its split's freshly written ``u_buf`` slice via ``.cg`` in ``HIST_BLOCK``
    chunks so ``tl.histogram`` runs outside the WMMA/MMA dot loop (8-16x fewer LDS passes).
    """
    num_bins: tl.constexpr = 1 << hist_bits
    top_shift: tl.constexpr = 32 - hist_bits

    split_id = tl.program_id(0)
    q_local = tl.program_id(1)
    pid_b = tl.program_id(2)

    b_i64 = _as_i64(pid_b)
    q_loc_i64 = _as_i64(q_local)
    q_glob_i64 = _as_i64(q_start + q_local)

    _p_q, _avail, b_start_i64, b_end_i64, visible_i64, _ = _load_row_bounds(
        pid_b,
        q_glob_i64,
        q_offsets_ptr,
        num_key_blocks_ptr,
        q_offset_scalar,
        k_blocks,
        block_tokens,
        window_left,
        eff_right,
        has_q_offsets=has_q_offsets,
        has_num_key_blocks=has_num_key_blocks,
    )
    if visible_i64 <= top_k:
        gdc_wait(wait_zero_pdl)
        gdc_launch_dependents(use_pdl)
        return

    b_start = b_start_i64.to(tl.int32)
    b_end = b_end_i64.to(tl.int32)
    aligned_start = (b_start // block_k) * block_k
    num_tiles = tl.cdiv(b_end - aligned_start, block_k)
    tiles_per_split = tl.cdiv(num_tiles, num_splits)
    t_start = split_id * tiles_per_split
    t_end = tl.minimum(t_start + tiles_per_split, num_tiles)
    if t_start >= t_end:
        gdc_wait(wait_zero_pdl)
        gdc_launch_dependents(use_pdl)
        return

    h_offs = tl.arange(0, block_h)
    h_mask = h_offs < num_idx_heads
    d_offs = tl.arange(0, block_d)

    q_base = (
        q_ptr
        + b_i64 * stride_qb
        + q_glob_i64 * stride_qq
        + h_offs.to(tl.int64)[:, None] * stride_qh
    )
    k_base = k_ptr + b_i64 * stride_kb
    q_p0 = q_base + d_offs[None, :]

    if d_chunks == 1:
        q_f = _load_q_chunk_f32(
            q_p0, d_offs, h_mask, idx_dim, offset=0, exact_h=exact_h, exact_d=exact_d
        )
        amax = tl.max(tl.abs(q_f), axis=1)
        inv_sc = tl.where(amax > 0.0, 127.0 / amax, 0.0)
        qt0 = round_to_int8(q_f * inv_sc[:, None], symmetric=True)
    else:
        # Four BLOCK_D=64 chunks (128 < D <= 256): stream one FP32 chunk at a time for amax
        # then quantize into four compact INT8 register tiles (zero spills across all targets).
        amax = tl.zeros((block_h,), dtype=tl.float32)
        for c in tl.static_range(3):
            qf = _load_q_chunk_f32(
                q_p0, d_offs, h_mask, idx_dim, offset=c * block_d, exact_h=exact_h, exact_d=exact_d
            )
            amax = tl.maximum(amax, tl.max(tl.abs(qf), axis=1))
        qf3 = _load_q_chunk_f32(
            q_p0, d_offs, h_mask, idx_dim, offset=3 * block_d, exact_h=exact_h, exact_d=exact_d
        )
        amax = tl.maximum(amax, tl.max(tl.abs(qf3), axis=1))
        inv_sc = tl.where(amax > 0.0, 127.0 / amax, 0.0)
        qt3 = round_to_int8(qf3 * inv_sc[:, None], symmetric=True)
        qt0 = round_to_int8(
            _load_q_chunk_f32(
                q_p0, d_offs, h_mask, idx_dim, offset=0, exact_h=exact_h, exact_d=exact_d
            )
            * inv_sc[:, None],
            symmetric=True,
        )
        qt1 = round_to_int8(
            _load_q_chunk_f32(
                q_p0, d_offs, h_mask, idx_dim, offset=block_d, exact_h=exact_h, exact_d=exact_d
            )
            * inv_sc[:, None],
            symmetric=True,
        )
        qt2 = round_to_int8(
            _load_q_chunk_f32(
                q_p0, d_offs, h_mask, idx_dim, offset=2 * block_d, exact_h=exact_h, exact_d=exact_d
            )
            * inv_sc[:, None],
            symmetric=True,
        )

    q_sc = (amax / 127.0) * scale
    if has_weights:
        w_ptrs = (
            w_ptr + b_i64 * stride_wb + q_glob_i64 * stride_wq + h_offs.to(tl.int64) * stride_wh
        )
        w_val = (
            tl.load(w_ptrs).to(tl.float32)
            if exact_h
            else tl.load(w_ptrs, mask=h_mask, other=0.0).to(tl.float32)
        )
        q_sc = q_sc * w_val
    if not exact_h:
        q_sc = tl.where(h_mask, q_sc, 0.0)

    row_u = u_ptr + b_i64 * stride_ub + q_loc_i64 * stride_uq

    for t in range(t_start, t_end):
        k_offs32 = aligned_start + t * block_k + tl.arange(0, block_k)
        in_b = (k_offs32 >= b_start) & (k_offs32 < b_end)
        k_offs0 = k_offs32.to(tl.int64)
        k_col = k_base + k_offs0[None, :] * stride_kk
        if d_chunks == 1:
            k_tile = _load_k_chunk_i8(k_col, d_offs, in_b, idx_dim, offset=0, exact_d=exact_d)
            acc = tl.dot(qt0, k_tile, out_dtype=tl.int32)
        else:
            acc = tl.dot(
                qt0,
                _load_k_chunk_i8(k_col, d_offs, in_b, idx_dim, offset=0, exact_d=exact_d),
                out_dtype=tl.int32,
            )
            acc = tl.dot(
                qt1,
                _load_k_chunk_i8(k_col, d_offs, in_b, idx_dim, offset=block_d, exact_d=exact_d),
                acc,
                out_dtype=tl.int32,
            )
            acc = tl.dot(
                qt2,
                _load_k_chunk_i8(k_col, d_offs, in_b, idx_dim, offset=2 * block_d, exact_d=exact_d),
                acc,
                out_dtype=tl.int32,
            )
            acc = tl.dot(
                qt3,
                _load_k_chunk_i8(k_col, d_offs, in_b, idx_dim, offset=3 * block_d, exact_d=exact_d),
                acc,
                out_dtype=tl.int32,
            )

        pos = tl.maximum(acc, 0).to(tl.float32) * q_sc[:, None]
        row_score = tl.sum(pos, axis=0)
        k_sc = tl.load(k_sc_ptr + b_i64 * stride_ksb + k_offs0, mask=in_b, other=0.0).to(tl.float32)
        u_val = f32_to_sortable_u32(row_score * k_sc)
        if compute_hist:
            # Store at L2/WGP-L1 scope so the post-loop reload sees every wave's writes cleanly.
            tl.store(row_u + k_offs0, u_val, mask=in_b, cache_modifier=".cg")
        else:
            tl.store(row_u + k_offs0, u_val, mask=in_b)

    if compute_hist:
        tl.debug_barrier()
        k_lo = tl.maximum(aligned_start + t_start * block_k, b_start)
        k_hi = tl.minimum(aligned_start + t_end * block_k, b_end)
        hist = tl.zeros((num_bins,), dtype=tl.int32)
        zero_cnt = tl.zeros((), dtype=tl.int32)
        for k0 in range(k_lo, k_hi, hist_block):
            idx = (k0 + tl.arange(0, hist_block)).to(tl.int64)
            in_h = idx < k_hi
            u_c = tl.load(row_u + idx, mask=in_h, other=0, cache_modifier=".cg")
            digit = (u_c >> top_shift).to(tl.int32)
            hist += tl.histogram(digit, num_bins, mask=in_h)
            zero_cnt += tl.sum((in_h & (u_c == _SORTABLE_ZERO_U32)).to(tl.int32), axis=0)

        # Wait for the overlapped zero-hist kernel only right before atomic accumulation.
        gdc_wait(wait_zero_pdl)
        row_id = b_i64 * q_chunk + q_loc_i64
        row_h = hist_ptr + row_id * stride_hist_row
        bins = tl.arange(0, num_bins)
        tl.atomic_add(row_h + bins, hist, mask=hist != 0, sem="relaxed")
        if zero_cnt != 0:
            tl.atomic_add(row_h + num_bins, zero_cnt, sem="relaxed")

    gdc_launch_dependents(use_pdl)
