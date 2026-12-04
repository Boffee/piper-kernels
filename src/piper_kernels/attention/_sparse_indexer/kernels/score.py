"""Fused WMMA/Tensor-Core ReLU-sum sparse indexer block scoring kernels (float and INT8)."""

# Triton JIT kernels use uppercase constexpr conventions and wide pointer signatures.
# ruff: noqa: N803, N806, PLR0912, PLR0915
# pyright: reportArgumentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false, reportOptionalMemberAccess=false, reportUnboundVariable=false

from __future__ import annotations

import triton
import triton.language as tl

from ._common import _as_i64, _round_symmetric_i8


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
    SWAP_GRID: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Score one ``[BLOCK_Q, BLOCK_K]`` tile (float or W8A8 INT8) into sortable uint32 scores."""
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

    q_local0 = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)
    q_mask0 = q_local0 < Q_chunk
    p_q = q_off + (q_start + q_local0).to(tl.int64)

    # Vectorized per-query bounds to skip short-sequence and out-of-window tiles.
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
    need_q = q_mask0 & (vis_q > top_k) & (k_tile_start < b_end_q) & (k_tile_end > b_start_q)
    if tl.sum(need_q.to(tl.int32), axis=0) == 0:
        return

    k_offs0 = k_tile_start + tl.arange(0, BLOCK_K).to(tl.int64)
    k_mask = k_offs0 < avail

    M: tl.constexpr = BLOCK_Q * BLOCK_H
    m_offs = tl.arange(0, M)
    m_q = m_offs // BLOCK_H
    m_h = m_offs % BLOCK_H

    q_row_local = pid_q * BLOCK_Q + m_q
    q_row_mask = q_row_local < Q_chunk
    q_row_global = (q_start + q_row_local).to(tl.int64)

    q_base = q_ptr + b_i64 * stride_qb
    k_base = k_ptr + b_i64 * stride_kb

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
            q_tile = tl.load(
                q_ptrs, mask=qh_mask[:, None] & d_mask[None, :], other=0 if IS_INT8 else 0.0
            )
            k_ptrs = k_base + k_offs0[None, :] * stride_kk + d_offs[:, None]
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
                q_tile = tl.load(
                    q_ptrs, mask=qh_mask[:, None] & d_mask[None, :], other=0 if IS_INT8 else 0.0
                )
                k_ptrs = k_base + k_offs0[None, :] * stride_kk + d_offs[:, None]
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
