"""Fused WMMA/Tensor-Core ReLU-sum sparse indexer block scoring kernels (float and INT8)."""

# Triton JIT kernels use uppercase constexpr conventions and wide pointer signatures.
# ruff: noqa: N803, N806, PLR0912, PLR0915
# pyright: reportArgumentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false, reportOptionalMemberAccess=false, reportUnboundVariable=false

from __future__ import annotations

import triton
import triton.language as tl

from ._common import _as_i64, _load_row_bounds, _round_symmetric_i8, _row_visibility_bounds

_SORTABLE_ZERO_U32 = tl.constexpr(0x80000000)


@triton.jit
def _fp32_to_sortable_u32(x):
    """Map any finite FP32 value monotonically to uint32 (canonicalizing -0.0 to +0.0)."""
    x = tl.where(x == 0.0, 0.0, x)
    bits = x.to(tl.uint32, bitcast=True)
    is_neg = (bits & 0x80000000) != 0
    return tl.where(is_neg, ~bits, bits ^ 0x80000000)


@triton.jit
def _sparse_indexer_quantize_q_int8_kernel(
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
    H_idx,
    D_idx,
    scale,
    HAS_WEIGHTS: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Symmetric per-(b, q, h) INT8 quantization of query with folded dot scale & head weight."""
    pid_qh = tl.program_id(0)
    pid_b = tl.program_id(1)
    q_idx = pid_qh // H_idx
    h_idx = pid_qh - q_idx * H_idx

    b_i64 = _as_i64(pid_b)
    q_i64 = _as_i64(q_idx)
    h_i64 = _as_i64(h_idx)

    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < D_idx
    d_i64 = d_offs.to(tl.int64)

    q_base = q_ptr + b_i64 * stride_qb + q_i64 * stride_qq + h_i64 * stride_qh
    x = tl.load(q_base + d_i64, mask=d_mask, other=0.0).to(tl.float32)
    amax = tl.max(tl.where(d_mask, tl.abs(x), 0.0), axis=0)
    inv_sc = tl.where(amax > 0.0, 127.0 / amax, 0.0)
    x_i8 = _round_symmetric_i8(x * inv_sc)

    out_base = q_i8_ptr + b_i64 * stride_qib + q_i64 * stride_qiq + h_i64 * stride_qih
    tl.store(out_base + d_i64, x_i8, mask=d_mask)

    q_eff_sc = (amax / 127.0) * scale
    if HAS_WEIGHTS:
        w_val = tl.load(w_ptr + b_i64 * stride_wb + q_i64 * stride_wq + h_i64 * stride_wh).to(
            tl.float32
        )
        q_eff_sc = q_eff_sc * w_val
    tl.store(q_eff_sc_ptr + b_i64 * stride_qsb + q_i64 * stride_qsq + h_i64, q_eff_sc)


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
    k_group_i64,
    win_l_i64,
    eff_r_i64,
    BLOCK_Q: tl.constexpr,
):
    """Compute per-row mask indicating which query rows need scoring for this K tile."""
    p_q = q_off + (q_start + q_local0).to(tl.int64)
    if eff_r_i64 >= 0:
        max_tok = p_q + eff_r_i64
        complete_blocks = tl.where(max_tok >= 0, (max_tok + 1) // k_group_i64, 0)
        b_end_q = tl.minimum(avail, complete_blocks)
    else:
        b_end_q = tl.full((BLOCK_Q,), avail, dtype=tl.int64)

    if win_l_i64 >= 0:
        min_tok = p_q - win_l_i64
        raw_b_start = tl.where(min_tok > 0, min_tok // k_group_i64, 0)
        b_start_q = tl.minimum(raw_b_start, b_end_q)
    else:
        b_start_q = tl.zeros((BLOCK_Q,), dtype=tl.int64)

    vis_q = tl.maximum(b_end_q - b_start_q, 0)
    return q_mask0 & (vis_q > top_k) & (k_tile_start < b_end_q) & (k_tile_end > b_start_q)


@triton.jit
def _sparse_indexer_score_kernel(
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
    Q_chunk,
    K_blocks,
    H_idx,
    D_idx,
    top_k,
    k_group,
    window_left,
    eff_right,
    scale,
    IS_INT8: tl.constexpr,
    HAS_WEIGHTS: tl.constexpr,
    HAS_Q_OFFSETS: tl.constexpr,
    HAS_NUM_KEY_BLOCKS: tl.constexpr,
    USE_IEEE_DOT: tl.constexpr,
    SINGLE_H_CHUNK: tl.constexpr,
    EXACT_H: tl.constexpr,
    EXACT_D: tl.constexpr,
    SWAP_GRID: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_D: tl.constexpr,
    Q_SUBS: tl.constexpr = 1,
):
    """Score one ``[Q_SUBS * BLOCK_Q, BLOCK_K]`` tile (float or W8A8 INT8) into sortable uint32."""
    if SWAP_GRID:
        pid_q = tl.program_id(0)
        pid_k = tl.program_id(1)
        pid_b = tl.program_id(2)
    else:
        pid_k = tl.program_id(0)
        pid_q = tl.program_id(1)
        pid_b = tl.program_id(2)

    b_i64 = _as_i64(pid_b)
    k_blocks_i64 = _as_i64(K_blocks)
    k_group_i64 = _as_i64(k_group)
    win_l_i64 = _as_i64(window_left)
    eff_r_i64 = _as_i64(eff_right)

    if HAS_Q_OFFSETS:
        q_off = tl.load(q_offsets_ptr + pid_b).to(tl.int64)
    else:
        q_off = _as_i64(q_offset_scalar)

    if HAS_NUM_KEY_BLOCKS:
        avail = tl.minimum(
            tl.maximum(tl.load(num_key_blocks_ptr + pid_b).to(tl.int64), 0), k_blocks_i64
        )
    else:
        avail = k_blocks_i64

    k_tile_start = (pid_k * BLOCK_K).to(tl.int64)
    k_tile_end = tl.minimum(k_tile_start + BLOCK_K, avail)
    if k_tile_start >= avail:
        return

    k_offs0 = k_tile_start + tl.arange(0, BLOCK_K).to(tl.int64)
    k_mask = k_offs0 < avail

    M: tl.constexpr = BLOCK_Q * BLOCK_H
    m_offs = tl.arange(0, M)
    m_q = m_offs // BLOCK_H
    m_h = m_offs % BLOCK_H

    q_base = q_ptr + b_i64 * stride_qb
    k_base = k_ptr + b_i64 * stride_kb

    if Q_SUBS > 1:
        # Single-D-tile K-reuse path (IS_INT8 & SINGLE_H_CHUNK & D_idx <= BLOCK_D):
        # load k_tile and k_sc once, then sweep Q_SUBS consecutive BLOCK_Q sub-tiles.
        q_group_start = pid_q * (Q_SUBS * BLOCK_Q)
        if q_group_start >= Q_chunk:
            return
        q_group_last = tl.minimum(q_group_start + Q_SUBS * BLOCK_Q - 1, Q_chunk - 1)
        b_start_first, b_end_first, _, _ = _row_visibility_bounds(
            q_off + (q_start + q_group_start).to(tl.int64), avail, k_group_i64, win_l_i64, eff_r_i64
        )
        b_start_last, b_end_last, _, _ = _row_visibility_bounds(
            q_off + (q_start + q_group_last).to(tl.int64), avail, k_group_i64, win_l_i64, eff_r_i64
        )
        if (
            (k_tile_start >= b_end_last)
            | (k_tile_end <= b_start_first)
            | ((b_end_last - b_start_first) <= top_k)
        ):
            return
        all_in_window = (
            (k_tile_end <= b_end_first)
            & (k_tile_start >= b_start_last)
            & ((b_end_first - b_start_last) > top_k)
        )

        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < D_idx
        k_ptrs = k_base + k_offs0[None, :] * stride_kk + d_offs[:, None]
        if EXACT_D:
            k_tile = tl.load(k_ptrs, mask=k_mask[None, :], other=0 if IS_INT8 else 0.0)
        else:
            k_tile = tl.load(
                k_ptrs, mask=d_mask[:, None] & k_mask[None, :], other=0 if IS_INT8 else 0.0
            )
        if IS_INT8:
            k_sc = tl.load(k_sc_ptr + b_i64 * stride_ksb + k_offs0, mask=k_mask, other=0.0).to(
                tl.float32
            )

        for qs in range(Q_SUBS):
            q_sub_base = q_group_start + qs * BLOCK_Q
            q_local0 = q_sub_base + tl.arange(0, BLOCK_Q)
            q_mask0 = q_local0 < Q_chunk
            q_row_local = q_sub_base + m_q
            q_row_mask = q_row_local < Q_chunk
            q_row_global = (q_start + q_row_local).to(tl.int64)
            qh_mask = q_row_mask if EXACT_H else (q_row_mask & (m_h < H_idx))

            q_ptrs = (
                q_base
                + q_row_global[:, None] * stride_qq
                + m_h.to(tl.int64)[:, None] * stride_qh
                + d_offs[None, :]
            )
            if EXACT_D:
                q_tile = tl.load(q_ptrs, mask=qh_mask[:, None], other=0 if IS_INT8 else 0.0)
            else:
                q_tile = tl.load(
                    q_ptrs,
                    mask=qh_mask[:, None] & d_mask[None, :],
                    other=0 if IS_INT8 else 0.0,
                )

            if IS_INT8:
                acc = tl.dot(q_tile, k_tile, out_dtype=tl.int32)
            elif USE_IEEE_DOT:
                acc = tl.dot(q_tile, k_tile, out_dtype=tl.float32, input_precision="ieee")
            else:
                acc = tl.dot(q_tile, k_tile, out_dtype=tl.float32)

            pos = tl.maximum(acc, 0).to(tl.float32) if IS_INT8 else tl.maximum(acc * scale, 0.0)
            acc_3d = tl.reshape(pos, (BLOCK_Q, BLOCK_H, BLOCK_K))
            if HAS_WEIGHTS:
                h_local = tl.arange(0, BLOCK_H)
                h_valid = h_local < H_idx
                q_global_w = (q_start + q_local0).to(tl.int64)
                w_ptrs = (
                    w_ptr
                    + b_i64 * stride_wb
                    + q_global_w[:, None] * stride_wq
                    + h_local.to(tl.int64)[None, :] * stride_wh
                )
                w_mask = q_mask0[:, None] if EXACT_H else (q_mask0[:, None] & h_valid[None, :])
                w_val = tl.load(w_ptrs, mask=w_mask, other=0.0).to(tl.float32)
                acc_3d = acc_3d * w_val[:, :, None]
            elif not EXACT_H:
                h_valid = tl.arange(0, BLOCK_H) < H_idx
                acc_3d = tl.where(h_valid[None, :, None], acc_3d, 0.0)

            row_score = tl.sum(acc_3d, axis=1)
            if IS_INT8:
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
                    k_group_i64,
                    win_l_i64,
                    eff_r_i64,
                    BLOCK_Q=BLOCK_Q,
                )
            u_val = _fp32_to_sortable_u32(row_score)
            u_ptrs = (
                u_ptr
                + b_i64 * stride_ub
                + q_local0.to(tl.int64)[:, None] * stride_uq
                + k_offs0[None, :]
            )
            tl.store(u_ptrs, u_val, mask=need_q[:, None] & k_mask[None, :])
        return

    q_local0 = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)
    q_mask0 = q_local0 < Q_chunk
    need_q = _vectorized_need_q(
        q_local0,
        q_mask0,
        q_off,
        q_start,
        avail,
        k_tile_start,
        k_tile_end,
        top_k,
        k_group_i64,
        win_l_i64,
        eff_r_i64,
        BLOCK_Q=BLOCK_Q,
    )
    if tl.sum(need_q.to(tl.int32), axis=0) == 0:
        return

    q_row_local = pid_q * BLOCK_Q + m_q
    q_row_mask = q_row_local < Q_chunk
    q_row_global = (q_start + q_row_local).to(tl.int64)

    if SINGLE_H_CHUNK:
        qh_mask = q_row_mask if EXACT_H else (q_row_mask & (m_h < H_idx))
        acc = tl.zeros((M, BLOCK_K), dtype=tl.int32 if IS_INT8 else tl.float32)
        for d0 in range(0, D_idx, BLOCK_D):
            d_offs = d0 + tl.arange(0, BLOCK_D)
            d_mask = d_offs < D_idx
            q_ptrs = (
                q_base
                + q_row_global[:, None] * stride_qq
                + m_h.to(tl.int64)[:, None] * stride_qh
                + d_offs[None, :]
            )
            if EXACT_D:
                q_tile = tl.load(q_ptrs, mask=qh_mask[:, None], other=0 if IS_INT8 else 0.0)
            else:
                q_tile = tl.load(
                    q_ptrs, mask=qh_mask[:, None] & d_mask[None, :], other=0 if IS_INT8 else 0.0
                )
            k_ptrs = k_base + k_offs0[None, :] * stride_kk + d_offs[:, None]
            if EXACT_D:
                k_tile = tl.load(k_ptrs, mask=k_mask[None, :], other=0 if IS_INT8 else 0.0)
            else:
                k_tile = tl.load(
                    k_ptrs, mask=d_mask[:, None] & k_mask[None, :], other=0 if IS_INT8 else 0.0
                )
            if IS_INT8:
                acc = tl.dot(q_tile, k_tile, acc, out_dtype=tl.int32)
            elif USE_IEEE_DOT:
                acc = tl.dot(q_tile, k_tile, acc, out_dtype=tl.float32, input_precision="ieee")
            else:
                acc = tl.dot(q_tile, k_tile, acc, out_dtype=tl.float32)

        pos = tl.maximum(acc, 0).to(tl.float32) if IS_INT8 else tl.maximum(acc * scale, 0.0)
        acc_3d = tl.reshape(pos, (BLOCK_Q, BLOCK_H, BLOCK_K))
        if HAS_WEIGHTS:
            h_local = tl.arange(0, BLOCK_H)
            h_valid = h_local < H_idx
            q_local_w = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)
            q_mask_w = q_local_w < Q_chunk
            q_global_w = (q_start + q_local_w).to(tl.int64)
            w_ptrs = (
                w_ptr
                + b_i64 * stride_wb
                + q_global_w[:, None] * stride_wq
                + h_local.to(tl.int64)[None, :] * stride_wh
            )
            w_mask = q_mask_w[:, None] if EXACT_H else (q_mask_w[:, None] & h_valid[None, :])
            w_val = tl.load(w_ptrs, mask=w_mask, other=0.0).to(tl.float32)
            acc_3d = acc_3d * w_val[:, :, None]
        elif not EXACT_H:
            h_valid = tl.arange(0, BLOCK_H) < H_idx
            acc_3d = tl.where(h_valid[None, :, None], acc_3d, 0.0)
        row_score = tl.sum(acc_3d, axis=1)
    else:
        row_score = tl.zeros((BLOCK_Q, BLOCK_K), dtype=tl.float32)
        for h0 in range(0, H_idx, BLOCK_H):
            h_idx = h0 + m_h
            qh_mask = q_row_mask & (h_idx < H_idx)
            acc = tl.zeros((M, BLOCK_K), dtype=tl.int32 if IS_INT8 else tl.float32)
            for d0 in range(0, D_idx, BLOCK_D):
                d_offs = d0 + tl.arange(0, BLOCK_D)
                d_mask = d_offs < D_idx
                q_ptrs = (
                    q_base
                    + q_row_global[:, None] * stride_qq
                    + h_idx.to(tl.int64)[:, None] * stride_qh
                    + d_offs[None, :]
                )
                if EXACT_D:
                    q_tile = tl.load(q_ptrs, mask=qh_mask[:, None], other=0 if IS_INT8 else 0.0)
                else:
                    q_tile = tl.load(
                        q_ptrs, mask=qh_mask[:, None] & d_mask[None, :], other=0 if IS_INT8 else 0.0
                    )
                k_ptrs = k_base + k_offs0[None, :] * stride_kk + d_offs[:, None]
                if EXACT_D:
                    k_tile = tl.load(k_ptrs, mask=k_mask[None, :], other=0 if IS_INT8 else 0.0)
                else:
                    k_tile = tl.load(
                        k_ptrs, mask=d_mask[:, None] & k_mask[None, :], other=0 if IS_INT8 else 0.0
                    )
                if IS_INT8:
                    acc = tl.dot(q_tile, k_tile, acc, out_dtype=tl.int32)
                elif USE_IEEE_DOT:
                    acc = tl.dot(q_tile, k_tile, acc, out_dtype=tl.float32, input_precision="ieee")
                else:
                    acc = tl.dot(q_tile, k_tile, acc, out_dtype=tl.float32)

            pos = tl.maximum(acc, 0).to(tl.float32) if IS_INT8 else tl.maximum(acc * scale, 0.0)
            acc_3d = tl.reshape(pos, (BLOCK_Q, BLOCK_H, BLOCK_K))

            h_local = h0 + tl.arange(0, BLOCK_H)
            h_valid = h_local < H_idx
            if HAS_WEIGHTS:
                q_local_w = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)
                q_mask_w = q_local_w < Q_chunk
                q_global_w = (q_start + q_local_w).to(tl.int64)
                w_ptrs = (
                    w_ptr
                    + b_i64 * stride_wb
                    + q_global_w[:, None] * stride_wq
                    + h_local.to(tl.int64)[None, :] * stride_wh
                )
                w_val = tl.load(w_ptrs, mask=q_mask_w[:, None] & h_valid[None, :], other=0.0).to(
                    tl.float32
                )
                acc_3d = acc_3d * w_val[:, :, None]
            else:
                acc_3d = tl.where(h_valid[None, :, None], acc_3d, 0.0)

            row_score += tl.sum(acc_3d, axis=1)

    if IS_INT8:
        k_sc = tl.load(k_sc_ptr + b_i64 * stride_ksb + k_offs0, mask=k_mask, other=0.0).to(
            tl.float32
        )
        row_score = row_score * k_sc[None, :]

    u_val = _fp32_to_sortable_u32(row_score)
    q_local_st = (pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)).to(tl.int64)
    store_mask = need_q[:, None] & k_mask[None, :]
    u_ptrs = u_ptr + b_i64 * stride_ub + q_local_st[:, None] * stride_uq + k_offs0[None, :]
    tl.store(u_ptrs, u_val, mask=store_mask)


@triton.jit
def _load_q_chunk_f32(
    q_p0,
    d_offs,
    h_mask,
    D_idx,
    OFFSET: tl.constexpr,
    EXACT_H: tl.constexpr,
    EXACT_D: tl.constexpr,
):
    """Load one ``[BLOCK_H, BLOCK_D]`` query slice at ``OFFSET`` cast to FP32."""
    ptrs = q_p0 + OFFSET if OFFSET > 0 else q_p0
    if EXACT_H and EXACT_D:
        return tl.load(ptrs).to(tl.float32)
    d_valid = (d_offs + OFFSET) < D_idx if OFFSET > 0 else d_offs < D_idx
    mask = (
        h_mask[:, None]
        if (EXACT_D and not EXACT_H)
        else (
            d_valid[None, :] if (EXACT_H and not EXACT_D) else (h_mask[:, None] & d_valid[None, :])
        )
    )
    return tl.load(ptrs, mask=mask, other=0.0).to(tl.float32)


@triton.jit
def _load_k_chunk_i8(
    k_col,
    d_offs,
    in_b,
    D_idx,
    OFFSET: tl.constexpr,
    EXACT_D: tl.constexpr,
):
    """Load one ``[BLOCK_D, BLOCK_K]`` INT8 key slice at ``OFFSET``."""
    d_idx = d_offs + OFFSET if OFFSET > 0 else d_offs
    ptrs = k_col + d_idx[:, None]
    if EXACT_D:
        return tl.load(ptrs, mask=in_b[None, :], other=0)
    return tl.load(ptrs, mask=(d_idx[:, None] < D_idx) & in_b[None, :], other=0)


@triton.jit
def _sparse_indexer_score_hist_kernel(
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
    Q_chunk,
    K_blocks,
    H_idx,
    D_idx,
    top_k,
    num_splits,
    k_group,
    window_left,
    eff_right,
    scale,
    HAS_WEIGHTS: tl.constexpr,
    HAS_Q_OFFSETS: tl.constexpr,
    HAS_NUM_KEY_BLOCKS: tl.constexpr,
    EXACT_H: tl.constexpr,
    EXACT_D: tl.constexpr,
    HIST_BITS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_D: tl.constexpr,
    D_CHUNKS: tl.constexpr = 1,
    COMPUTE_HIST: tl.constexpr = True,
    HIST_BLOCK: tl.constexpr = 1024,
):
    """Fused INT8 decode scoring + inline Q quant + optional post-loop Pass-0 histogram.

    Grid: ``(num_splits, Q_chunk, batch)``. Each CTA loads and INT8-quantizes Q once
    (supporting both ``D_CHUNKS=1`` for ``D <= 128`` and ``D_CHUNKS=4, BLOCK_D=64`` for
    ``128 < D <= 256``), streams its K-tile split into ``u_buf``, and when ``COMPUTE_HIST``
    is true reloads its split's freshly written ``u_buf`` slice via ``.cg`` in ``HIST_BLOCK``
    chunks so ``tl.histogram`` runs outside the WMMA/MMA dot loop (8-16x fewer LDS passes).
    """
    NUM_BINS: tl.constexpr = 1 << HIST_BITS
    TOP_SHIFT: tl.constexpr = 32 - HIST_BITS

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
        K_blocks,
        k_group,
        window_left,
        eff_right,
        HAS_Q_OFFSETS=HAS_Q_OFFSETS,
        HAS_NUM_KEY_BLOCKS=HAS_NUM_KEY_BLOCKS,
    )
    if visible_i64 <= top_k:
        return

    b_start = b_start_i64.to(tl.int32)
    b_end = b_end_i64.to(tl.int32)
    aligned_start = (b_start // BLOCK_K) * BLOCK_K
    num_tiles = tl.cdiv(b_end - aligned_start, BLOCK_K)
    tiles_per_split = tl.cdiv(num_tiles, num_splits)
    t_start = split_id * tiles_per_split
    t_end = tl.minimum(t_start + tiles_per_split, num_tiles)
    if t_start >= t_end:
        return

    h_offs = tl.arange(0, BLOCK_H)
    h_mask = h_offs < H_idx
    d_offs = tl.arange(0, BLOCK_D)

    q_base = (
        q_ptr
        + b_i64 * stride_qb
        + q_glob_i64 * stride_qq
        + h_offs.to(tl.int64)[:, None] * stride_qh
    )
    k_base = k_ptr + b_i64 * stride_kb
    q_p0 = q_base + d_offs[None, :]

    if D_CHUNKS == 1:
        q_f = _load_q_chunk_f32(
            q_p0, d_offs, h_mask, D_idx, OFFSET=0, EXACT_H=EXACT_H, EXACT_D=EXACT_D
        )
        amax = tl.max(tl.abs(q_f), axis=1)
        inv_sc = tl.where(amax > 0.0, 127.0 / amax, 0.0)
        qt0 = _round_symmetric_i8(q_f * inv_sc[:, None])
    else:
        # Four BLOCK_D=64 chunks (128 < D <= 256): stream one FP32 chunk at a time for amax
        # then quantize into four compact INT8 register tiles (zero spills across all targets).
        amax = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for c in tl.static_range(3):
            qf = _load_q_chunk_f32(
                q_p0, d_offs, h_mask, D_idx, OFFSET=c * BLOCK_D, EXACT_H=EXACT_H, EXACT_D=EXACT_D
            )
            amax = tl.maximum(amax, tl.max(tl.abs(qf), axis=1))
        qf3 = _load_q_chunk_f32(
            q_p0, d_offs, h_mask, D_idx, OFFSET=3 * BLOCK_D, EXACT_H=EXACT_H, EXACT_D=EXACT_D
        )
        amax = tl.maximum(amax, tl.max(tl.abs(qf3), axis=1))
        inv_sc = tl.where(amax > 0.0, 127.0 / amax, 0.0)
        qt3 = _round_symmetric_i8(qf3 * inv_sc[:, None])
        qt0 = _round_symmetric_i8(
            _load_q_chunk_f32(
                q_p0, d_offs, h_mask, D_idx, OFFSET=0, EXACT_H=EXACT_H, EXACT_D=EXACT_D
            )
            * inv_sc[:, None]
        )
        qt1 = _round_symmetric_i8(
            _load_q_chunk_f32(
                q_p0, d_offs, h_mask, D_idx, OFFSET=BLOCK_D, EXACT_H=EXACT_H, EXACT_D=EXACT_D
            )
            * inv_sc[:, None]
        )
        qt2 = _round_symmetric_i8(
            _load_q_chunk_f32(
                q_p0, d_offs, h_mask, D_idx, OFFSET=2 * BLOCK_D, EXACT_H=EXACT_H, EXACT_D=EXACT_D
            )
            * inv_sc[:, None]
        )

    q_sc = (amax / 127.0) * scale
    if HAS_WEIGHTS:
        w_ptrs = (
            w_ptr + b_i64 * stride_wb + q_glob_i64 * stride_wq + h_offs.to(tl.int64) * stride_wh
        )
        w_val = (
            tl.load(w_ptrs).to(tl.float32)
            if EXACT_H
            else tl.load(w_ptrs, mask=h_mask, other=0.0).to(tl.float32)
        )
        q_sc = q_sc * w_val
    if not EXACT_H:
        q_sc = tl.where(h_mask, q_sc, 0.0)

    row_u = u_ptr + b_i64 * stride_ub + q_loc_i64 * stride_uq

    for t in range(t_start, t_end):
        k_offs32 = aligned_start + t * BLOCK_K + tl.arange(0, BLOCK_K)
        in_b = (k_offs32 >= b_start) & (k_offs32 < b_end)
        k_offs0 = k_offs32.to(tl.int64)
        k_col = k_base + k_offs0[None, :] * stride_kk
        if D_CHUNKS == 1:
            k_tile = _load_k_chunk_i8(k_col, d_offs, in_b, D_idx, OFFSET=0, EXACT_D=EXACT_D)
            acc = tl.dot(qt0, k_tile, out_dtype=tl.int32)
        else:
            acc = tl.dot(
                qt0,
                _load_k_chunk_i8(k_col, d_offs, in_b, D_idx, OFFSET=0, EXACT_D=EXACT_D),
                out_dtype=tl.int32,
            )
            acc = tl.dot(
                qt1,
                _load_k_chunk_i8(k_col, d_offs, in_b, D_idx, OFFSET=BLOCK_D, EXACT_D=EXACT_D),
                acc,
                out_dtype=tl.int32,
            )
            acc = tl.dot(
                qt2,
                _load_k_chunk_i8(k_col, d_offs, in_b, D_idx, OFFSET=2 * BLOCK_D, EXACT_D=EXACT_D),
                acc,
                out_dtype=tl.int32,
            )
            acc = tl.dot(
                qt3,
                _load_k_chunk_i8(k_col, d_offs, in_b, D_idx, OFFSET=3 * BLOCK_D, EXACT_D=EXACT_D),
                acc,
                out_dtype=tl.int32,
            )

        pos = tl.maximum(acc, 0).to(tl.float32) * q_sc[:, None]
        row_score = tl.sum(pos, axis=0)
        k_sc = tl.load(k_sc_ptr + b_i64 * stride_ksb + k_offs0, mask=in_b, other=0.0).to(tl.float32)
        u_val = _fp32_to_sortable_u32(row_score * k_sc)
        if COMPUTE_HIST:
            # Store at L2/WGP-L1 scope so the post-loop reload sees every wave's writes cleanly.
            tl.store(row_u + k_offs0, u_val, mask=in_b, cache_modifier=".cg")
        else:
            tl.store(row_u + k_offs0, u_val, mask=in_b)

    if COMPUTE_HIST:
        tl.debug_barrier()
        k_lo = tl.maximum(aligned_start + t_start * BLOCK_K, b_start)
        k_hi = tl.minimum(aligned_start + t_end * BLOCK_K, b_end)
        hist = tl.zeros((NUM_BINS,), dtype=tl.int32)
        zero_cnt = tl.zeros((), dtype=tl.int32)
        for k0 in range(k_lo, k_hi, HIST_BLOCK):
            idx = (k0 + tl.arange(0, HIST_BLOCK)).to(tl.int64)
            in_h = idx < k_hi
            u_c = tl.load(row_u + idx, mask=in_h, other=0, cache_modifier=".cg")
            digit = (u_c >> TOP_SHIFT).to(tl.int32)
            hist += tl.histogram(digit, NUM_BINS, mask=in_h)
            zero_cnt += tl.sum((in_h & (u_c == _SORTABLE_ZERO_U32)).to(tl.int32), axis=0)

        row_id = b_i64 * Q_chunk + q_loc_i64
        row_h = hist_ptr + row_id * stride_hist_row
        bins = tl.arange(0, NUM_BINS)
        tl.atomic_add(row_h + bins, hist, mask=hist != 0)
        if zero_cnt != 0:
            tl.atomic_add(row_h + NUM_BINS, zero_cnt)
