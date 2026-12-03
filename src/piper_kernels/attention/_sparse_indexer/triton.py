"""Single-source Triton kernels for sparse indexer scoring, radix top-k, and key compression.

Shared across NVIDIA SM8x/SM12x and AMD RDNA4 without vendor divergence:
- Fused WMMA/Tensor-Core ReLU-sum scoring over bounded query chunks (never materializing
  full ``[B, Q, K_blocks]`` FP32 score matrices at long contexts).
- Exact deterministic 4-pass 8-bit (256-bin, 1 KB SMEM) radix ``topk_per_row`` with
  1-CTA-per-row prefill and 2-level split-row decode/MTP parallelism, emitting strictly
  ascending ``int32`` block IDs and matching ``stable_sort`` tie-breaking on exact ties.
- Fused Qwen4 ``mean(k_group) -> optional RMSNorm -> optional group-start split-half RoPE``
  key compression and race-free open-tail state management for incremental decode and MTP
  speculative verify/rollback.
"""

# Triton JIT kernels use uppercase constexpr conventions and wide pointer signatures.
# ruff: noqa: N803, N806, PLR0912, PLR0915
# pyright: reportArgumentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false, reportOptionalMemberAccess=false, reportUnboundVariable=false

from __future__ import annotations

import torch
import triton
import triton.language as tl

from piper_kernels._triton.runtime import device_context

# Cap transient uint32 score workspace to 64 MiB (16M uint32 entries) so 1M-context prefill
# saturates all CUs/SMs (Q_chunk=64 at 262K blocks) while staying inside L2/Infinity Cache.
_MAX_SCORE_WORKSPACE_BYTES = 64 * 1024 * 1024


def _next_power_of_2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


@triton.jit
def _as_i64(x):
    """Promote any Triton scalar or specialized Python int literal (e.g. 1) to int64."""
    return tl.zeros((), dtype=tl.int64) + x


@triton.jit
def _as_f32(x):
    """Promote any Triton scalar or specialized Python int literal (e.g. 1) to float32."""
    return tl.zeros((), dtype=tl.float32) + x


@triton.jit
def _fp32_to_sortable_u32(x):
    """Map any finite FP32 value monotonically to uint32 (canonicalizing -0.0 to +0.0)."""
    x = tl.where(x == 0.0, 0.0, x)
    bits = x.to(tl.uint32, bitcast=True)
    is_neg = (bits & 0x80000000) != 0
    return tl.where(is_neg, ~bits, bits ^ 0x80000000)


@triton.jit
def _row_visibility_bounds(
    p_q,
    avail_blocks,
    k_group,
    window_left,
    eff_right,
):
    """Compute scalar ``(b_start, b_end, visible, complete_blocks)`` in int64 for one row."""
    if eff_right >= 0:
        max_tok = p_q + eff_right
        complete_blocks = tl.where(max_tok >= 0, (max_tok + 1) // k_group, 0)
        b_end = tl.minimum(avail_blocks, complete_blocks)
    else:
        complete_blocks = avail_blocks
        b_end = avail_blocks

    if window_left >= 0:
        min_tok = p_q - window_left
        raw_b_start = tl.where(min_tok > 0, min_tok // k_group, 0)
        b_start = tl.minimum(raw_b_start, b_end)
    else:
        b_start = tl.zeros((), dtype=tl.int64)

    visible = tl.maximum(b_end - b_start, 0)
    return b_start, b_end, visible, complete_blocks


@triton.jit
def _row_open_tail(
    p_q,
    avail_blocks,
    complete_blocks,
    k_group,
    window_left,
    eff_right,
):
    """Compute scalar ``(tail_start, tail_len)`` in int32 for one row's open-group tail."""
    if eff_right >= 0:
        max_tok = p_q + eff_right
        raw_tail_start = complete_blocks * k_group
        raw_tail_end = tl.maximum(max_tok + 1, 0)
        if window_left >= 0:
            min_tok = p_q - window_left
            tail_start = tl.maximum(raw_tail_start, min_tok)
        else:
            tail_start = raw_tail_start
        tail_start = tl.where(max_tok >= 0, tail_start, 0)
        tail_len = tl.maximum(raw_tail_end - tail_start, 0)
    else:
        tail_start = avail_blocks * k_group
        tail_len = tl.zeros((), dtype=tl.int64)
    return tail_start.to(tl.int32), tail_len.to(tl.int32)


@triton.jit
def _sparse_indexer_score_kernel(
    q_ptr,  # [B, Q, H, D]
    k_ptr,  # [B, K_blocks, D]
    w_ptr,  # [B, Q, H] or dummy
    q_offsets_ptr,  # [B] int32 or dummy
    num_key_blocks_ptr,  # [B] int32 or dummy
    u_ptr,  # [B, Q_chunk, K_blocks] uint32
    stride_qb,
    stride_qq,
    stride_qh,
    stride_kb,
    stride_kk,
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
    HAS_WEIGHTS: tl.constexpr,
    HAS_Q_OFFSETS: tl.constexpr,
    HAS_NUM_KEY_BLOCKS: tl.constexpr,
    USE_IEEE_DOT: tl.constexpr,
    SINGLE_H_CHUNK: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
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

    q_local = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)
    q_mask = q_local < Q_chunk
    q_global = q_start + q_local
    p_q = q_off + q_global.to(tl.int64)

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
    need_q = q_mask & (vis_q > top_k) & (k_tile_start < b_end_q) & (k_tile_end > b_start_q)
    if tl.sum(need_q.to(tl.int32), axis=0) == 0:
        return

    k_offs = k_tile_start + tl.arange(0, BLOCK_K).to(tl.int64)
    k_mask = k_offs < avail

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
        h_idx = m_h
        qh_mask = q_row_mask & (h_idx < H_idx)
        acc = tl.zeros((M, BLOCK_K), dtype=tl.float32)
        for d0 in range(0, D_idx, BLOCK_D):
            d_offs = (d0 + tl.arange(0, BLOCK_D)).to(tl.int64)
            d_mask = d_offs < D_idx
            q_ptrs = (
                q_base
                + q_row_global[:, None] * stride_qq
                + h_idx.to(tl.int64)[:, None] * stride_qh
                + d_offs[None, :]
            )
            q_tile = tl.load(q_ptrs, mask=qh_mask[:, None] & d_mask[None, :], other=0.0)
            k_ptrs = k_base + k_offs[None, :] * stride_kk + d_offs[:, None]
            k_tile = tl.load(k_ptrs, mask=d_mask[:, None] & k_mask[None, :], other=0.0)
            if USE_IEEE_DOT:
                acc = tl.dot(q_tile, k_tile, acc, out_dtype=tl.float32, input_precision="ieee")
            else:
                acc = tl.dot(q_tile, k_tile, acc, out_dtype=tl.float32)

        acc_3d = tl.reshape(acc, (BLOCK_Q, BLOCK_H, BLOCK_K))
        relu_acc = tl.maximum(acc_3d * scale, 0.0)
        h_local = tl.arange(0, BLOCK_H)
        h_valid = h_local < H_idx
        if HAS_WEIGHTS:
            w_ptrs = (
                w_ptr
                + b_i64 * stride_wb
                + q_global.to(tl.int64)[:, None] * stride_wq
                + h_local.to(tl.int64)[None, :] * stride_wh
            )
            w_val = tl.load(w_ptrs, mask=q_mask[:, None] & h_valid[None, :], other=0.0).to(
                tl.float32
            )
            relu_acc = relu_acc * w_val[:, :, None]
        else:
            relu_acc = tl.where(h_valid[None, :, None], relu_acc, 0.0)
        row_score = tl.sum(relu_acc, axis=1)
    else:
        row_score = tl.zeros((BLOCK_Q, BLOCK_K), dtype=tl.float32)
        for h0 in range(0, H_idx, BLOCK_H):
            h_idx = h0 + m_h
            qh_mask = q_row_mask & (h_idx < H_idx)

            acc = tl.zeros((M, BLOCK_K), dtype=tl.float32)
            for d0 in range(0, D_idx, BLOCK_D):
                d_offs = (d0 + tl.arange(0, BLOCK_D)).to(tl.int64)
                d_mask = d_offs < D_idx

                q_ptrs = (
                    q_base
                    + q_row_global[:, None] * stride_qq
                    + h_idx.to(tl.int64)[:, None] * stride_qh
                    + d_offs[None, :]
                )
                q_tile = tl.load(q_ptrs, mask=qh_mask[:, None] & d_mask[None, :], other=0.0)

                k_ptrs = k_base + k_offs[None, :] * stride_kk + d_offs[:, None]
                k_tile = tl.load(k_ptrs, mask=d_mask[:, None] & k_mask[None, :], other=0.0)

                if USE_IEEE_DOT:
                    acc = tl.dot(q_tile, k_tile, acc, out_dtype=tl.float32, input_precision="ieee")
                else:
                    acc = tl.dot(q_tile, k_tile, acc, out_dtype=tl.float32)

            acc_3d = tl.reshape(acc, (BLOCK_Q, BLOCK_H, BLOCK_K))
            relu_acc = tl.maximum(acc_3d * scale, 0.0)

            h_local = h0 + tl.arange(0, BLOCK_H)
            h_valid = h_local < H_idx
            if HAS_WEIGHTS:
                w_ptrs = (
                    w_ptr
                    + b_i64 * stride_wb
                    + q_global.to(tl.int64)[:, None] * stride_wq
                    + h_local.to(tl.int64)[None, :] * stride_wh
                )
                w_val = tl.load(w_ptrs, mask=q_mask[:, None] & h_valid[None, :], other=0.0).to(
                    tl.float32
                )
                relu_acc = relu_acc * w_val[:, :, None]
            else:
                relu_acc = tl.where(h_valid[None, :, None], relu_acc, 0.0)

            row_score += tl.sum(relu_acc, axis=1)

    u_val = _fp32_to_sortable_u32(row_score)
    store_mask = need_q[:, None] & k_mask[None, :]
    u_ptrs = u_ptr + b_i64 * stride_ub + q_local.to(tl.int64)[:, None] * stride_uq + k_offs[None, :]
    tl.store(u_ptrs, u_val, mask=store_mask)


@triton.jit
def _radix_select_8bit(
    row_u,
    row_in_ids,
    b_start,
    count_len,
    top_k,
    HAS_IN_IDS: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Find exact ``(threshold, tie_budget, done_flag)`` via 4-pass 8-bit radix histogram."""
    bins = tl.arange(0, 256)
    prefix = tl.zeros((), dtype=tl.uint32)
    prefix_mask = tl.zeros((), dtype=tl.uint32)
    remaining_k = top_k
    n_greater = 0
    done = 0

    for p in tl.static_range(4):
        shift = 24 - 8 * p
        if done == 0:
            hist = tl.zeros((256,), dtype=tl.int32)
            for off in range(0, count_len, BLOCK_N):
                idx = b_start + off + tl.arange(0, BLOCK_N)
                in_b = idx < (b_start + count_len)
                if HAS_IN_IDS:
                    cid = tl.load(row_in_ids + idx, mask=in_b, other=-1)
                    in_b = in_b & (cid >= 0)
                u = tl.load(row_u + idx, mask=in_b, other=0)
                active = in_b & ((u & prefix_mask) == prefix)
                digit = ((u >> shift) & 0xFF).to(tl.int32)
                hist += tl.histogram(digit, 256, mask=active)

            csum = tl.cumsum(hist, axis=0)
            total = tl.sum(hist, axis=0)
            suffix_excl = total - csum
            suffix_incl = suffix_excl + hist
            is_win = (suffix_excl < remaining_k) & (suffix_incl >= remaining_k)
            win_bin = tl.sum(tl.where(is_win, bins, 0), axis=0)
            count_above = tl.sum(tl.where(is_win, suffix_excl, 0), axis=0)
            win_count = tl.sum(tl.where(is_win, hist, 0), axis=0)

            prefix = prefix | (win_bin.to(tl.uint32) << shift)
            prefix_mask = prefix_mask | (tl.full((), 0xFF, tl.uint32) << shift)
            n_greater += count_above
            remaining_k -= count_above
            if win_count == remaining_k:
                done = 1

    tie_budget = tl.where(done != 0, 0, top_k - n_greater)
    return prefix, tie_budget, done


@triton.jit
def _sparse_indexer_short_fill_kernel(
    q_offsets_ptr,  # [B] int32 or dummy
    num_key_blocks_ptr,  # [B] int32 or dummy
    out_ids_ptr,  # [B, Q, top_k] int32
    out_counts_ptr,  # [B, Q] int32
    out_tail_starts_ptr,  # [B, Q] int32 or dummy
    out_tail_lens_ptr,  # [B, Q] int32 or dummy
    stride_ob,
    stride_oq,
    stride_cb,
    stride_cq,
    q_offset_scalar,
    K_blocks,
    top_k,
    k_group,
    window_left,
    eff_right,
    HAS_Q_OFFSETS: tl.constexpr,
    HAS_NUM_KEY_BLOCKS: tl.constexpr,
    STORE_OPEN_TAIL: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Fast path when ``K_blocks <= top_k``: emit ``[b_start, ..., b_end - 1]`` without scoring."""
    pid_q = tl.program_id(0)
    pid_b = tl.program_id(1)

    b_i64 = _as_i64(pid_b)
    q_i64 = _as_i64(pid_q)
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

    p_q = q_off + q_i64
    b_start, _b_end, visible, complete_blocks = _row_visibility_bounds(
        p_q, avail, k_group_i64, win_l_i64, eff_r_i64
    )

    c_off = b_i64 * stride_cb + q_i64 * stride_cq
    clamped_count = tl.minimum(visible, _as_i64(top_k))
    tl.store(out_counts_ptr + c_off, clamped_count.to(tl.int32))
    if STORE_OPEN_TAIL:
        t_start, t_len = _row_open_tail(
            p_q, avail, complete_blocks, k_group_i64, win_l_i64, eff_r_i64
        )
        tl.store(out_tail_starts_ptr + c_off, t_start)
        tl.store(out_tail_lens_ptr + c_off, t_len)

    row_out = out_ids_ptr + b_i64 * stride_ob + q_i64 * stride_oq
    vis_i32 = clamped_count.to(tl.int32)
    b_start_i32 = b_start.to(tl.int32)
    for off in range(0, top_k, BLOCK_N):
        idx = off + tl.arange(0, BLOCK_N)
        m = idx < top_k
        val = tl.where(idx < vis_i32, b_start_i32 + idx, -1).to(tl.int32)
        tl.store(row_out + idx, val, mask=m)


@triton.jit
def _sparse_indexer_radix_1cta_kernel(
    u_ptr,  # [B, Q_chunk, K_blocks] uint32
    q_offsets_ptr,  # [B] int32 or dummy
    num_key_blocks_ptr,  # [B] int32 or dummy
    out_ids_ptr,  # [B, Q, top_k] int32
    out_counts_ptr,  # [B, Q] int32
    out_tail_starts_ptr,  # [B, Q] int32 or dummy
    out_tail_lens_ptr,  # [B, Q] int32 or dummy
    stride_ub,
    stride_uq,
    stride_ob,
    stride_oq,
    stride_cb,
    stride_cq,
    q_start,
    q_offset_scalar,
    Q_chunk,
    K_blocks,
    top_k,
    k_group,
    window_left,
    eff_right,
    HAS_Q_OFFSETS: tl.constexpr,
    HAS_NUM_KEY_BLOCKS: tl.constexpr,
    STORE_OPEN_TAIL: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    pid_b = row // Q_chunk
    q_local = row % Q_chunk
    q_global = q_start + q_local

    b_i64 = _as_i64(pid_b)
    q_loc_i64 = _as_i64(q_local)
    q_glob_i64 = _as_i64(q_global)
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

    p_q = q_off + q_glob_i64
    b_start_i64, b_end_i64, visible_i64, complete_blocks = _row_visibility_bounds(
        p_q, avail, k_group_i64, win_l_i64, eff_r_i64
    )

    c_off = b_i64 * stride_cb + q_glob_i64 * stride_cq
    if STORE_OPEN_TAIL:
        t_start, t_len = _row_open_tail(
            p_q, avail, complete_blocks, k_group_i64, win_l_i64, eff_r_i64
        )
        tl.store(out_tail_starts_ptr + c_off, t_start)
        tl.store(out_tail_lens_ptr + c_off, t_len)

    row_out = out_ids_ptr + b_i64 * stride_ob + q_glob_i64 * stride_oq
    b_start = b_start_i64.to(tl.int32)
    b_end = b_end_i64.to(tl.int32)
    visible = visible_i64.to(tl.int32)

    if visible <= top_k:
        tl.store(out_counts_ptr + c_off, visible)
        for off in range(0, top_k, BLOCK_N):
            idx = off + tl.arange(0, BLOCK_N)
            m = idx < top_k
            val = tl.where(idx < visible, b_start + idx, -1).to(tl.int32)
            tl.store(row_out + idx, val, mask=m)
        return

    tl.store(out_counts_ptr + c_off, top_k)
    row_u = u_ptr + b_i64 * stride_ub + q_loc_i64 * stride_uq

    threshold, tie_budget, done = _radix_select_8bit(
        row_u, row_u, b_start, visible, top_k, HAS_IN_IDS=False, BLOCK_N=BLOCK_N
    )

    write_pos = 0
    ties_taken = 0
    for off in range(0, visible, BLOCK_N):
        if write_pos < top_k:
            k_idx = b_start + off + tl.arange(0, BLOCK_N)
            in_b = k_idx < b_end
            u = tl.load(row_u + k_idx, mask=in_b, other=0)
            if done != 0:
                take = in_b & (u >= threshold)
            else:
                is_gt = in_b & (u > threshold)
                is_eq = in_b & (u == threshold)
                eq_rank = ties_taken + tl.cumsum(is_eq.to(tl.int32), axis=0)
                take = is_gt | (is_eq & (eq_rank <= tie_budget))
                ties_taken += tl.sum(is_eq.to(tl.int32), axis=0)
            out_slot = write_pos + tl.cumsum(take.to(tl.int32), axis=0) - 1
            tl.store(row_out + out_slot, k_idx.to(tl.int32), mask=take)
            write_pos += tl.sum(take.to(tl.int32), axis=0)


@triton.jit
def _sparse_indexer_split_stage1_kernel(
    u_ptr,  # [B, Q_chunk, K_blocks] uint32
    q_offsets_ptr,  # [B] int32 or dummy
    num_key_blocks_ptr,  # [B] int32 or dummy
    cand_u_ptr,  # [B * Q_chunk, num_splits * top_k] uint32
    cand_ids_ptr,  # [B * Q_chunk, num_splits * top_k] int32
    stride_ub,
    stride_uq,
    stride_cand_row,
    q_start,
    q_offset_scalar,
    Q_chunk,
    K_blocks,
    top_k,
    num_splits,
    k_group,
    window_left,
    eff_right,
    HAS_Q_OFFSETS: tl.constexpr,
    HAS_NUM_KEY_BLOCKS: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    split_id = tl.program_id(0)
    row = tl.program_id(1)
    pid_b = row // Q_chunk
    q_local = row % Q_chunk
    q_global = q_start + q_local

    b_i64 = _as_i64(pid_b)
    q_loc_i64 = _as_i64(q_local)
    q_glob_i64 = _as_i64(q_global)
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

    p_q = q_off + q_glob_i64
    b_start_i64, b_end_i64, visible_i64, _ = _row_visibility_bounds(
        p_q, avail, k_group_i64, win_l_i64, eff_r_i64
    )
    visible = visible_i64.to(tl.int32)
    if visible <= top_k:
        return

    b_start = b_start_i64.to(tl.int32)
    b_end = b_end_i64.to(tl.int32)
    chunk = tl.cdiv(visible, num_splits)
    s_start = tl.minimum(b_start + split_id * chunk, b_end)
    s_end = tl.minimum(s_start + chunk, b_end)
    s_len = tl.maximum(s_end - s_start, 0)

    row_u = u_ptr + b_i64 * stride_ub + q_loc_i64 * stride_uq
    out_base = row.to(tl.int64) * stride_cand_row + (split_id * top_k).to(tl.int64)
    out_u = cand_u_ptr + out_base
    out_ids = cand_ids_ptr + out_base

    if s_len <= top_k:
        for off in range(0, top_k, BLOCK_N):
            idx = off + tl.arange(0, BLOCK_N)
            m = idx < top_k
            v = idx < s_len
            src = s_start + idx
            u = tl.load(row_u + src, mask=v, other=0)
            tl.store(out_u + idx, u, mask=m)
            tl.store(out_ids + idx, tl.where(v, src, -1).to(tl.int32), mask=m)
        return

    threshold, tie_budget, done = _radix_select_8bit(
        row_u, row_u, s_start, s_len, top_k, HAS_IN_IDS=False, BLOCK_N=BLOCK_N
    )

    write_pos = 0
    ties_taken = 0
    for off in range(0, s_len, BLOCK_N):
        if write_pos < top_k:
            k_idx = s_start + off + tl.arange(0, BLOCK_N)
            in_b = k_idx < s_end
            u = tl.load(row_u + k_idx, mask=in_b, other=0)
            if done != 0:
                take = in_b & (u >= threshold)
            else:
                is_gt = in_b & (u > threshold)
                is_eq = in_b & (u == threshold)
                eq_rank = ties_taken + tl.cumsum(is_eq.to(tl.int32), axis=0)
                take = is_gt | (is_eq & (eq_rank <= tie_budget))
                ties_taken += tl.sum(is_eq.to(tl.int32), axis=0)
            out_slot = write_pos + tl.cumsum(take.to(tl.int32), axis=0) - 1
            tl.store(out_u + out_slot, u, mask=take)
            tl.store(out_ids + out_slot, k_idx.to(tl.int32), mask=take)
            write_pos += tl.sum(take.to(tl.int32), axis=0)


@triton.jit
def _sparse_indexer_split_merge_kernel(
    cand_u_ptr,  # [B * Q_chunk, total_cands] uint32
    cand_ids_ptr,  # [B * Q_chunk, total_cands] int32
    q_offsets_ptr,  # [B] int32 or dummy
    num_key_blocks_ptr,  # [B] int32 or dummy
    out_ids_ptr,  # [B, Q, top_k] int32
    out_counts_ptr,  # [B, Q] int32
    out_tail_starts_ptr,  # [B, Q] int32 or dummy
    out_tail_lens_ptr,  # [B, Q] int32 or dummy
    stride_cand_row,
    stride_ob,
    stride_oq,
    stride_cb,
    stride_cq,
    q_start,
    q_offset_scalar,
    Q_chunk,
    K_blocks,
    total_cands,
    top_k,
    k_group,
    window_left,
    eff_right,
    HAS_Q_OFFSETS: tl.constexpr,
    HAS_NUM_KEY_BLOCKS: tl.constexpr,
    STORE_OPEN_TAIL: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    pid_b = row // Q_chunk
    q_local = row % Q_chunk
    q_global = q_start + q_local

    b_i64 = _as_i64(pid_b)
    q_glob_i64 = _as_i64(q_global)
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

    p_q = q_off + q_glob_i64
    b_start_i64, _b_end_i64, visible_i64, complete_blocks = _row_visibility_bounds(
        p_q, avail, k_group_i64, win_l_i64, eff_r_i64
    )

    c_off = b_i64 * stride_cb + q_glob_i64 * stride_cq
    if STORE_OPEN_TAIL:
        t_start, t_len = _row_open_tail(
            p_q, avail, complete_blocks, k_group_i64, win_l_i64, eff_r_i64
        )
        tl.store(out_tail_starts_ptr + c_off, t_start)
        tl.store(out_tail_lens_ptr + c_off, t_len)

    row_out = out_ids_ptr + b_i64 * stride_ob + q_glob_i64 * stride_oq
    b_start = b_start_i64.to(tl.int32)
    visible = visible_i64.to(tl.int32)

    if visible <= top_k:
        tl.store(out_counts_ptr + c_off, visible)
        for off in range(0, top_k, BLOCK_N):
            idx = off + tl.arange(0, BLOCK_N)
            m = idx < top_k
            val = tl.where(idx < visible, b_start + idx, -1).to(tl.int32)
            tl.store(row_out + idx, val, mask=m)
        return

    tl.store(out_counts_ptr + c_off, top_k)
    row_u = cand_u_ptr + row.to(tl.int64) * stride_cand_row
    row_ids = cand_ids_ptr + row.to(tl.int64) * stride_cand_row

    threshold, tie_budget, done = _radix_select_8bit(
        row_u, row_ids, 0, total_cands, top_k, HAS_IN_IDS=True, BLOCK_N=BLOCK_N
    )

    write_pos = 0
    ties_taken = 0
    for off in range(0, total_cands, BLOCK_N):
        if write_pos < top_k:
            idx = off + tl.arange(0, BLOCK_N)
            in_b = idx < total_cands
            cid = tl.load(row_ids + idx, mask=in_b, other=-1)
            valid = in_b & (cid >= 0)
            u = tl.load(row_u + idx, mask=valid, other=0)
            if done != 0:
                take = valid & (u >= threshold)
            else:
                is_gt = valid & (u > threshold)
                is_eq = valid & (u == threshold)
                eq_rank = ties_taken + tl.cumsum(is_eq.to(tl.int32), axis=0)
                take = is_gt | (is_eq & (eq_rank <= tie_budget))
                ties_taken += tl.sum(is_eq.to(tl.int32), axis=0)
            out_slot = write_pos + tl.cumsum(take.to(tl.int32), axis=0) - 1
            tl.store(row_out + out_slot, cid, mask=take)
            write_pos += tl.sum(take.to(tl.int32), axis=0)


def _select_score_tiling(q_chunk: int, h_idx: int, d_idx: int) -> tuple[int, int, int, int]:
    """Select ``(BLOCK_Q, BLOCK_H, BLOCK_K, BLOCK_D)`` keeping ``BLOCK_Q * BLOCK_H >= 16``."""
    if h_idx <= 4:
        block_h = 4
        block_q = 4 if q_chunk <= 4 else 16
    elif h_idx <= 8:
        block_h = 8
        block_q = 2 if q_chunk <= 2 else 8
    elif h_idx <= 16:
        block_h = 16
        block_q = 1 if q_chunk == 1 else 4
    elif h_idx <= 32:
        block_h = 32
        block_q = 1 if q_chunk == 1 else 2
    else:
        block_h = 64
        block_q = 1
    block_k = 64
    block_d = 64 if d_idx >= 64 else max(16, _next_power_of_2(d_idx))
    return block_q, block_h, block_k, block_d


def sparse_indexer_topk_triton(
    query: torch.Tensor,
    key: torch.Tensor,
    top_k: int,
    *,
    head_weights: torch.Tensor | None,
    k_group: int,
    scale: float,
    window_left: int,
    eff_right: int,
    query_offsets: torch.Tensor | None,
    query_offset_scalar: int,
    num_key_blocks: torch.Tensor | None,
    return_open_tail: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Launch fused ReLU-sum scoring + deterministic radix ``topk_per_row`` on GPU."""
    batch, seq_q, h_idx, d_idx = query.shape
    k_blocks = key.shape[1]
    device = query.device

    out_ids = torch.empty((batch, seq_q, top_k), dtype=torch.int32, device=device)
    out_counts = torch.empty((batch, seq_q), dtype=torch.int32, device=device)
    if return_open_tail:
        out_tail_starts = torch.empty((batch, seq_q), dtype=torch.int32, device=device)
        out_tail_lens = torch.empty((batch, seq_q), dtype=torch.int32, device=device)
    else:
        out_tail_starts = torch.empty((0,), dtype=torch.int32, device=device)
        out_tail_lens = torch.empty((0,), dtype=torch.int32, device=device)

    if batch == 0 or seq_q == 0:
        return out_ids, out_counts, out_tail_starts, out_tail_lens

    has_q_off = query_offsets is not None
    has_nkb = num_key_blocks is not None
    q_off_buf = query_offsets if query_offsets is not None else out_counts
    nkb_buf = num_key_blocks if num_key_blocks is not None else out_counts

    # Fast short-sequence / empty-key / top_k==0 path: skip scoring and workspace completely.
    if top_k == 0 or k_blocks <= top_k:
        block_n = min(2048, max(64, _next_power_of_2(max(top_k, 1))))
        with device_context(device):
            _sparse_indexer_short_fill_kernel[(seq_q, batch)](
                q_off_buf,
                nkb_buf,
                out_ids,
                out_counts,
                out_tail_starts,
                out_tail_lens,
                out_ids.stride(0),
                out_ids.stride(1),
                out_counts.stride(0),
                out_counts.stride(1),
                query_offset_scalar,
                k_blocks,
                top_k,
                k_group,
                window_left,
                eff_right,
                HAS_Q_OFFSETS=has_q_off,
                HAS_NUM_KEY_BLOCKS=has_nkb,
                STORE_OPEN_TAIL=return_open_tail,
                BLOCK_N=block_n,
                num_warps=4,
            )
        return out_ids, out_counts, out_tail_starts, out_tail_lens

    # Bounded query chunking so transient uint32 score buffer stays <= 32 MiB.
    max_rows = max(batch, (_MAX_SCORE_WORKSPACE_BYTES // 4) // k_blocks)
    q_chunk_cap = max(1, max_rows // batch)
    q_chunk_size = min(seq_q, q_chunk_cap)

    block_q, block_h, block_k, block_d = _select_score_tiling(q_chunk_size, h_idx, d_idx)
    if q_chunk_size > block_q:
        q_chunk_size = (q_chunk_size // block_q) * block_q

    u_buf = torch.empty((batch, q_chunk_size, k_blocks), dtype=torch.uint32, device=device)

    has_weights = head_weights is not None
    w_buf = head_weights if head_weights is not None else query
    stride_wb = head_weights.stride(0) if head_weights is not None else 0
    stride_wq = head_weights.stride(1) if head_weights is not None else 0
    stride_wh = head_weights.stride(2) if head_weights is not None else 0
    use_ieee_dot = query.dtype is torch.float32

    # Choose 2-level split-row radix when B*Q_chunk is small and K_blocks is large.
    max_chunk_rows = batch * q_chunk_size
    num_splits = 1
    if max_chunk_rows <= 16 and k_blocks >= 8192:
        by_rows = max(1, 32 // max_chunk_rows)
        by_k = k_blocks // max(2048, 2 * top_k)
        num_splits = min(32, by_rows, by_k)

    cand_u: torch.Tensor | None = None
    cand_ids: torch.Tensor | None = None
    if num_splits >= 2:
        total_cands = num_splits * top_k
        cand_u = torch.empty((max_chunk_rows, total_cands), dtype=torch.uint32, device=device)
        cand_ids = torch.empty((max_chunk_rows, total_cands), dtype=torch.int32, device=device)

    radix_block_n = 2048 if k_blocks >= 2048 else max(256, _next_power_of_2(k_blocks))

    with device_context(device):
        for q_start in range(0, seq_q, q_chunk_size):
            cur_q = min(q_chunk_size, seq_q - q_start)
            cur_rows = batch * cur_q

            score_grid = (triton.cdiv(k_blocks, block_k), triton.cdiv(cur_q, block_q), batch)
            _sparse_indexer_score_kernel[score_grid](
                query,
                key,
                w_buf,
                q_off_buf,
                nkb_buf,
                u_buf,
                query.stride(0),
                query.stride(1),
                query.stride(2),
                key.stride(0),
                key.stride(1),
                stride_wb,
                stride_wq,
                stride_wh,
                u_buf.stride(0),
                u_buf.stride(1),
                q_start,
                query_offset_scalar,
                cur_q,
                k_blocks,
                h_idx,
                d_idx,
                top_k,
                k_group,
                window_left,
                eff_right,
                scale,
                HAS_WEIGHTS=has_weights,
                HAS_Q_OFFSETS=has_q_off,
                HAS_NUM_KEY_BLOCKS=has_nkb,
                USE_IEEE_DOT=use_ieee_dot,
                SINGLE_H_CHUNK=h_idx <= block_h,
                BLOCK_Q=block_q,
                BLOCK_H=block_h,
                BLOCK_K=block_k,
                BLOCK_D=block_d,
                num_warps=4,
                num_stages=2,
            )

            if num_splits >= 2 and cand_u is not None and cand_ids is not None:
                total_cands = num_splits * top_k
                _sparse_indexer_split_stage1_kernel[(num_splits, cur_rows)](
                    u_buf,
                    q_off_buf,
                    nkb_buf,
                    cand_u,
                    cand_ids,
                    u_buf.stride(0),
                    u_buf.stride(1),
                    cand_u.stride(0),
                    q_start,
                    query_offset_scalar,
                    cur_q,
                    k_blocks,
                    top_k,
                    num_splits,
                    k_group,
                    window_left,
                    eff_right,
                    HAS_Q_OFFSETS=has_q_off,
                    HAS_NUM_KEY_BLOCKS=has_nkb,
                    BLOCK_N=radix_block_n,
                    num_warps=4,
                )
                merge_bn = min(2048, max(256, _next_power_of_2(total_cands)))
                _sparse_indexer_split_merge_kernel[(cur_rows,)](
                    cand_u,
                    cand_ids,
                    q_off_buf,
                    nkb_buf,
                    out_ids,
                    out_counts,
                    out_tail_starts,
                    out_tail_lens,
                    cand_u.stride(0),
                    out_ids.stride(0),
                    out_ids.stride(1),
                    out_counts.stride(0),
                    out_counts.stride(1),
                    q_start,
                    query_offset_scalar,
                    cur_q,
                    k_blocks,
                    total_cands,
                    top_k,
                    k_group,
                    window_left,
                    eff_right,
                    HAS_Q_OFFSETS=has_q_off,
                    HAS_NUM_KEY_BLOCKS=has_nkb,
                    STORE_OPEN_TAIL=return_open_tail,
                    BLOCK_N=merge_bn,
                    num_warps=4,
                )
            else:
                _sparse_indexer_radix_1cta_kernel[(cur_rows,)](
                    u_buf,
                    q_off_buf,
                    nkb_buf,
                    out_ids,
                    out_counts,
                    out_tail_starts,
                    out_tail_lens,
                    u_buf.stride(0),
                    u_buf.stride(1),
                    out_ids.stride(0),
                    out_ids.stride(1),
                    out_counts.stride(0),
                    out_counts.stride(1),
                    q_start,
                    query_offset_scalar,
                    cur_q,
                    k_blocks,
                    top_k,
                    k_group,
                    window_left,
                    eff_right,
                    HAS_Q_OFFSETS=has_q_off,
                    HAS_NUM_KEY_BLOCKS=has_nkb,
                    STORE_OPEN_TAIL=return_open_tail,
                    BLOCK_N=radix_block_n,
                    num_warps=8,
                )

    return out_ids, out_counts, out_tail_starts, out_tail_lens


# ---------------------------------------------------------------------------
# Block-key compression kernels (Qwen4 pool -> norm -> group-start M-RoPE)
# ---------------------------------------------------------------------------


@triton.jit
def _compress_one_group(
    raw_k_ptr,
    tail_k_ptr,
    pooled_k_ptr,
    cos_ptr,
    sin_ptr,
    tail_cos_ptr,
    tail_sin_ptr,
    norm_w_ptr,
    stride_rkb,
    stride_rks,
    stride_tkb,
    stride_tks,
    stride_pkb,
    stride_pkblk,
    stride_cb,
    stride_cs,
    stride_sb,
    stride_ss,
    stride_tcb,
    stride_tsb,
    b_idx,
    g_idx,
    old_blocks,
    old_tail_len,
    max_blocks,
    k_group,
    D_idx,
    D_rope,
    norm_eps,
    weight_offset,
    HAS_TAIL: tl.constexpr,
    HAS_NORM: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    HAS_PASS: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HALF_ROPE_PAD: tl.constexpr,
    PASS_PAD: tl.constexpr,
):
    """Compress one ``k_group``-token block: mean -> optional RMSNorm -> group-start RoPE."""
    dest_block = old_blocks + g_idx
    if dest_block >= max_blocks:
        return

    b_i64 = _as_i64(b_idx)
    inv_k_group = 1.0 / _as_f32(k_group)

    if HAS_ROPE:
        half_rope = D_rope // 2
        r_offs = tl.arange(0, HALF_ROPE_PAD)
        r_mask = r_offs < half_rope
        r_lo = r_offs.to(tl.int64)
        r_hi = (half_rope + r_offs).to(tl.int64)

        acc_lo = tl.zeros((HALF_ROPE_PAD,), dtype=tl.float32)
        acc_hi = tl.zeros((HALF_ROPE_PAD,), dtype=tl.float32)
        if HAS_PASS:
            pass_len = D_idx - D_rope
            p_offs = tl.arange(0, PASS_PAD)
            p_mask = p_offs < pass_len
            p_d = (D_rope + p_offs).to(tl.int64)
            acc_pass = tl.zeros((PASS_PAD,), dtype=tl.float32)

        for t in range(k_group):
            vpos = g_idx * k_group + t
            if HAS_TAIL:
                if vpos < old_tail_len:
                    base = tail_k_ptr + b_i64 * stride_tkb + _as_i64(vpos) * stride_tks
                else:
                    raw_t = _as_i64(vpos - old_tail_len)
                    base = raw_k_ptr + b_i64 * stride_rkb + raw_t * stride_rks
            else:
                raw_t = _as_i64(vpos)
                base = raw_k_ptr + b_i64 * stride_rkb + raw_t * stride_rks
            acc_lo += tl.load(base + r_lo, mask=r_mask, other=0.0).to(tl.float32)
            acc_hi += tl.load(base + r_hi, mask=r_mask, other=0.0).to(tl.float32)
            if HAS_PASS:
                acc_pass += tl.load(base + p_d, mask=p_mask, other=0.0).to(tl.float32)

        acc_lo = acc_lo * inv_k_group
        acc_hi = acc_hi * inv_k_group
        if HAS_PASS:
            acc_pass = acc_pass * inv_k_group

        if HAS_NORM:
            sq = tl.sum(tl.where(r_mask, acc_lo * acc_lo + acc_hi * acc_hi, 0.0), axis=0)
            if HAS_PASS:
                sq += tl.sum(tl.where(p_mask, acc_pass * acc_pass, 0.0), axis=0)
            inv_rms = tl.rsqrt(sq / _as_f32(D_idx) + norm_eps)
            w_lo = weight_offset + tl.load(norm_w_ptr + r_lo, mask=r_mask, other=0.0).to(tl.float32)
            w_hi = weight_offset + tl.load(norm_w_ptr + r_hi, mask=r_mask, other=0.0).to(tl.float32)
            acc_lo = (acc_lo * inv_rms) * w_lo
            acc_hi = (acc_hi * inv_rms) * w_hi
            if HAS_PASS:
                w_p = weight_offset + tl.load(norm_w_ptr + p_d, mask=p_mask, other=0.0).to(
                    tl.float32
                )
                acc_pass = (acc_pass * inv_rms) * w_p

        if HAS_TAIL:
            if g_idx == 0 and old_tail_len > 0:
                c_base = tail_cos_ptr + b_i64 * stride_tcb
                s_base = tail_sin_ptr + b_i64 * stride_tsb
            else:
                raw_start = _as_i64(g_idx * k_group - old_tail_len)
                c_base = cos_ptr + b_i64 * stride_cb + raw_start * stride_cs
                s_base = sin_ptr + b_i64 * stride_sb + raw_start * stride_ss
        else:
            raw_start = _as_i64(g_idx * k_group)
            c_base = cos_ptr + b_i64 * stride_cb + raw_start * stride_cs
            s_base = sin_ptr + b_i64 * stride_sb + raw_start * stride_ss

        c_lo = tl.load(c_base + r_lo, mask=r_mask, other=0.0).to(tl.float32)
        c_hi = tl.load(c_base + r_hi, mask=r_mask, other=0.0).to(tl.float32)
        s_lo = tl.load(s_base + r_lo, mask=r_mask, other=0.0).to(tl.float32)
        s_hi = tl.load(s_base + r_hi, mask=r_mask, other=0.0).to(tl.float32)

        rot_lo = acc_lo * c_lo - acc_hi * s_lo
        rot_hi = acc_hi * c_hi + acc_lo * s_hi

        out_base = pooled_k_ptr + b_i64 * stride_pkb + _as_i64(dest_block) * stride_pkblk
        out_dtype = pooled_k_ptr.dtype.element_ty
        tl.store(out_base + r_lo, rot_lo.to(out_dtype), mask=r_mask)
        tl.store(out_base + r_hi, rot_hi.to(out_dtype), mask=r_mask)
        if HAS_PASS:
            tl.store(out_base + p_d, acc_pass.to(out_dtype), mask=p_mask)
    else:
        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < D_idx
        d_i64 = d_offs.to(tl.int64)
        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for t in range(k_group):
            vpos = g_idx * k_group + t
            if HAS_TAIL:
                if vpos < old_tail_len:
                    base = tail_k_ptr + b_i64 * stride_tkb + _as_i64(vpos) * stride_tks
                else:
                    raw_t = _as_i64(vpos - old_tail_len)
                    base = raw_k_ptr + b_i64 * stride_rkb + raw_t * stride_rks
            else:
                raw_t = _as_i64(vpos)
                base = raw_k_ptr + b_i64 * stride_rkb + raw_t * stride_rks
            acc += tl.load(base + d_i64, mask=d_mask, other=0.0).to(tl.float32)

        pooled = acc * inv_k_group
        if HAS_NORM:
            sq = tl.sum(tl.where(d_mask, pooled * pooled, 0.0), axis=0)
            inv_rms = tl.rsqrt(sq / _as_f32(D_idx) + norm_eps)
            w = weight_offset + tl.load(norm_w_ptr + d_i64, mask=d_mask, other=0.0).to(tl.float32)
            pooled = (pooled * inv_rms) * w

        out_base = pooled_k_ptr + b_i64 * stride_pkb + _as_i64(dest_block) * stride_pkblk
        out_dtype = pooled_k_ptr.dtype.element_ty
        tl.store(out_base + d_i64, pooled.to(out_dtype), mask=d_mask)


@triton.jit
def _commit_tail_for_batch(
    raw_k_ptr,
    tail_k_ptr,
    cos_ptr,
    sin_ptr,
    tail_cos_ptr,
    tail_sin_ptr,
    num_tokens_ptr,
    stride_rkb,
    stride_rks,
    stride_tkb,
    stride_tks,
    stride_cb,
    stride_cs,
    stride_sb,
    stride_ss,
    stride_tcb,
    stride_tsb,
    b_idx,
    old_tokens,
    old_tail_len,
    n_valid,
    new_blocks,
    new_tail_len,
    k_group,
    D_idx,
    D_rope,
    HAS_TAIL: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Update open-group tail buffers and committed token count for one batch item."""
    b_i64 = _as_i64(b_idx)
    if HAS_TAIL and new_tail_len > 0:
        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < D_idx
        d_i64 = d_offs.to(tl.int64)
        if new_blocks > 0:
            tail_src_start = new_blocks * k_group - old_tail_len
            for t in range(new_tail_len):
                raw_t = _as_i64(tail_src_start + t)
                src = raw_k_ptr + b_i64 * stride_rkb + raw_t * stride_rks
                dst = tail_k_ptr + b_i64 * stride_tkb + _as_i64(t) * stride_tks
                val = tl.load(src + d_i64, mask=d_mask, other=0.0)
                tl.store(dst + d_i64, val, mask=d_mask)
            if HAS_ROPE:
                r_mask = d_offs < D_rope
                c_src = cos_ptr + b_i64 * stride_cb + _as_i64(tail_src_start) * stride_cs
                s_src = sin_ptr + b_i64 * stride_sb + _as_i64(tail_src_start) * stride_ss
                c_dst = tail_cos_ptr + b_i64 * stride_tcb
                s_dst = tail_sin_ptr + b_i64 * stride_tsb
                tl.store(c_dst + d_i64, tl.load(c_src + d_i64, mask=r_mask, other=0.0), mask=r_mask)
                tl.store(s_dst + d_i64, tl.load(s_src + d_i64, mask=r_mask, other=0.0), mask=r_mask)
        elif n_valid > 0:
            for t in range(n_valid):
                src = raw_k_ptr + b_i64 * stride_rkb + _as_i64(t) * stride_rks
                dst = tail_k_ptr + b_i64 * stride_tkb + _as_i64(old_tail_len + t) * stride_tks
                val = tl.load(src + d_i64, mask=d_mask, other=0.0)
                tl.store(dst + d_i64, val, mask=d_mask)
            if HAS_ROPE and old_tail_len == 0:
                r_mask = d_offs < D_rope
                c_src = cos_ptr + b_i64 * stride_cb
                s_src = sin_ptr + b_i64 * stride_sb
                c_dst = tail_cos_ptr + b_i64 * stride_tcb
                s_dst = tail_sin_ptr + b_i64 * stride_tsb
                tl.store(c_dst + d_i64, tl.load(c_src + d_i64, mask=r_mask, other=0.0), mask=r_mask)
                tl.store(s_dst + d_i64, tl.load(s_src + d_i64, mask=r_mask, other=0.0), mask=r_mask)

    tl.store(num_tokens_ptr + b_idx, (old_tokens + n_valid).to(tl.int32))


@triton.jit
def _compress_and_update_small_kernel(
    raw_k_ptr,
    tail_k_ptr,
    pooled_k_ptr,
    cos_ptr,
    sin_ptr,
    tail_cos_ptr,
    tail_sin_ptr,
    norm_w_ptr,
    num_tokens_ptr,
    valid_tokens_ptr,
    out_num_blocks_ptr,
    stride_rkb,
    stride_rks,
    stride_tkb,
    stride_tks,
    stride_pkb,
    stride_pkblk,
    stride_cb,
    stride_cs,
    stride_sb,
    stride_ss,
    stride_tcb,
    stride_tsb,
    seq_len,
    max_blocks,
    k_group,
    D_idx,
    D_rope,
    norm_eps,
    weight_offset,
    HAS_TAIL: tl.constexpr,
    HAS_NORM: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    HAS_PASS: tl.constexpr,
    HAS_VALID_TOKENS: tl.constexpr,
    COMMIT: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HALF_ROPE_PAD: tl.constexpr,
    PASS_PAD: tl.constexpr,
):
    """Single-launch decode / small-MTP update (``S <= k_group``): zero cross-CTA races."""
    b_idx = tl.program_id(0)
    old_tokens = tl.maximum(tl.load(num_tokens_ptr + b_idx), 0)
    if HAS_VALID_TOKENS:
        n_valid = tl.minimum(tl.maximum(tl.load(valid_tokens_ptr + b_idx), 0), seq_len)
    else:
        n_valid = seq_len

    old_blocks = old_tokens // k_group
    old_tail_len = old_tokens % k_group
    total_avail = old_tail_len + n_valid
    new_blocks = total_avail // k_group
    new_tail_len = total_avail % k_group

    for g_idx in range(new_blocks):
        _compress_one_group(
            raw_k_ptr,
            tail_k_ptr,
            pooled_k_ptr,
            cos_ptr,
            sin_ptr,
            tail_cos_ptr,
            tail_sin_ptr,
            norm_w_ptr,
            stride_rkb,
            stride_rks,
            stride_tkb,
            stride_tks,
            stride_pkb,
            stride_pkblk,
            stride_cb,
            stride_cs,
            stride_sb,
            stride_ss,
            stride_tcb,
            stride_tsb,
            b_idx,
            g_idx,
            old_blocks,
            old_tail_len,
            max_blocks,
            k_group,
            D_idx,
            D_rope,
            norm_eps,
            weight_offset,
            HAS_TAIL=HAS_TAIL,
            HAS_NORM=HAS_NORM,
            HAS_ROPE=HAS_ROPE,
            HAS_PASS=HAS_PASS,
            BLOCK_D=BLOCK_D,
            HALF_ROPE_PAD=HALF_ROPE_PAD,
            PASS_PAD=PASS_PAD,
        )

    if COMMIT:
        _commit_tail_for_batch(
            raw_k_ptr,
            tail_k_ptr,
            cos_ptr,
            sin_ptr,
            tail_cos_ptr,
            tail_sin_ptr,
            num_tokens_ptr,
            stride_rkb,
            stride_rks,
            stride_tkb,
            stride_tks,
            stride_cb,
            stride_cs,
            stride_sb,
            stride_ss,
            stride_tcb,
            stride_tsb,
            b_idx,
            old_tokens,
            old_tail_len,
            n_valid,
            new_blocks,
            new_tail_len,
            k_group,
            D_idx,
            D_rope,
            HAS_TAIL=HAS_TAIL,
            HAS_ROPE=HAS_ROPE,
            BLOCK_D=BLOCK_D,
        )

    eff_blocks = tl.minimum(old_blocks + new_blocks, max_blocks)
    tl.store(out_num_blocks_ptr + b_idx, eff_blocks.to(tl.int32))


@triton.jit
def _compress_blocks_parallel_kernel(
    raw_k_ptr,
    tail_k_ptr,
    pooled_k_ptr,
    cos_ptr,
    sin_ptr,
    tail_cos_ptr,
    tail_sin_ptr,
    norm_w_ptr,
    num_tokens_ptr,
    valid_tokens_ptr,
    stride_rkb,
    stride_rks,
    stride_tkb,
    stride_tks,
    stride_pkb,
    stride_pkblk,
    stride_cb,
    stride_cs,
    stride_sb,
    stride_ss,
    stride_tcb,
    stride_tsb,
    seq_len,
    max_blocks,
    k_group,
    D_idx,
    D_rope,
    norm_eps,
    weight_offset,
    HAS_TAIL: tl.constexpr,
    HAS_NORM: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    HAS_PASS: tl.constexpr,
    HAS_VALID_TOKENS: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HALF_ROPE_PAD: tl.constexpr,
    PASS_PAD: tl.constexpr,
):
    """Parallel block compression for prefill / multi-block updates (read-only on tail)."""
    g_idx = tl.program_id(0)
    b_idx = tl.program_id(1)

    old_tokens = tl.maximum(tl.load(num_tokens_ptr + b_idx), 0)
    if HAS_VALID_TOKENS:
        n_valid = tl.minimum(tl.maximum(tl.load(valid_tokens_ptr + b_idx), 0), seq_len)
    else:
        n_valid = seq_len

    old_blocks = old_tokens // k_group
    old_tail_len = old_tokens % k_group
    new_blocks = (old_tail_len + n_valid) // k_group
    if g_idx >= new_blocks:
        return

    _compress_one_group(
        raw_k_ptr,
        tail_k_ptr,
        pooled_k_ptr,
        cos_ptr,
        sin_ptr,
        tail_cos_ptr,
        tail_sin_ptr,
        norm_w_ptr,
        stride_rkb,
        stride_rks,
        stride_tkb,
        stride_tks,
        stride_pkb,
        stride_pkblk,
        stride_cb,
        stride_cs,
        stride_sb,
        stride_ss,
        stride_tcb,
        stride_tsb,
        b_idx,
        g_idx,
        old_blocks,
        old_tail_len,
        max_blocks,
        k_group,
        D_idx,
        D_rope,
        norm_eps,
        weight_offset,
        HAS_TAIL=HAS_TAIL,
        HAS_NORM=HAS_NORM,
        HAS_ROPE=HAS_ROPE,
        HAS_PASS=HAS_PASS,
        BLOCK_D=BLOCK_D,
        HALF_ROPE_PAD=HALF_ROPE_PAD,
        PASS_PAD=PASS_PAD,
    )


@triton.jit
def _finalize_tail_and_counts_kernel(
    raw_k_ptr,
    tail_k_ptr,
    cos_ptr,
    sin_ptr,
    tail_cos_ptr,
    tail_sin_ptr,
    num_tokens_ptr,
    valid_tokens_ptr,
    out_num_blocks_ptr,
    stride_rkb,
    stride_rks,
    stride_tkb,
    stride_tks,
    stride_cb,
    stride_cs,
    stride_sb,
    stride_ss,
    stride_tcb,
    stride_tsb,
    seq_len,
    max_blocks,
    k_group,
    D_idx,
    D_rope,
    HAS_TAIL: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    HAS_VALID_TOKENS: tl.constexpr,
    COMMIT: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Post-compression tail update and effective block count output (1 CTA per batch item)."""
    b_idx = tl.program_id(0)
    old_tokens = tl.maximum(tl.load(num_tokens_ptr + b_idx), 0)
    if HAS_VALID_TOKENS:
        n_valid = tl.minimum(tl.maximum(tl.load(valid_tokens_ptr + b_idx), 0), seq_len)
    else:
        n_valid = seq_len

    old_blocks = old_tokens // k_group
    old_tail_len = old_tokens % k_group
    total_avail = old_tail_len + n_valid
    new_blocks = total_avail // k_group
    new_tail_len = total_avail % k_group

    if COMMIT:
        _commit_tail_for_batch(
            raw_k_ptr,
            tail_k_ptr,
            cos_ptr,
            sin_ptr,
            tail_cos_ptr,
            tail_sin_ptr,
            num_tokens_ptr,
            stride_rkb,
            stride_rks,
            stride_tkb,
            stride_tks,
            stride_cb,
            stride_cs,
            stride_sb,
            stride_ss,
            stride_tcb,
            stride_tsb,
            b_idx,
            old_tokens,
            old_tail_len,
            n_valid,
            new_blocks,
            new_tail_len,
            k_group,
            D_idx,
            D_rope,
            HAS_TAIL=HAS_TAIL,
            HAS_ROPE=HAS_ROPE,
            BLOCK_D=BLOCK_D,
        )

    eff_blocks = tl.minimum(old_blocks + new_blocks, max_blocks)
    tl.store(out_num_blocks_ptr + b_idx, eff_blocks.to(tl.int32))


def update_sparse_indexer_keys_triton_(
    raw_keys: torch.Tensor,
    pooled_keys: torch.Tensor,
    num_tokens: torch.Tensor,
    *,
    k_group: int,
    tail_keys: torch.Tensor | None,
    tail_cos: torch.Tensor | None,
    tail_sin: torch.Tensor | None,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    norm_weight: torch.Tensor | None,
    norm_eps: float,
    weight_offset: float,
    valid_tokens: torch.Tensor | None,
    commit: bool,
) -> torch.Tensor:
    """Launch fused Qwen4 block-key compression and open-tail maintenance kernels on GPU."""
    batch, seq_len, d_idx = raw_keys.shape
    max_blocks = pooled_keys.shape[1]
    device = raw_keys.device

    out_num_blocks = torch.empty((batch,), dtype=torch.int32, device=device)
    if batch == 0:
        return out_num_blocks

    has_tail = k_group > 1 and tail_keys is not None
    has_norm = norm_weight is not None
    has_rope = cos is not None and sin is not None
    has_valid = valid_tokens is not None

    d_rope = int(cos.shape[-1]) if has_rope and cos is not None else 0
    has_pass = has_rope and d_rope < d_idx
    block_d = max(16, _next_power_of_2(d_idx))
    half_rope_pad = max(16, _next_power_of_2(d_rope // 2)) if has_rope else 16
    pass_pad = max(16, _next_power_of_2(d_idx - d_rope)) if has_pass else 16

    tk_buf = tail_keys if has_tail and tail_keys is not None else raw_keys
    stride_tkb = tail_keys.stride(0) if has_tail and tail_keys is not None else 0
    stride_tks = tail_keys.stride(1) if has_tail and tail_keys is not None else 0

    c_buf = cos if has_rope and cos is not None else raw_keys
    s_buf = sin if has_rope and sin is not None else raw_keys
    stride_cb = (0 if cos.shape[0] == 1 else cos.stride(0)) if has_rope and cos is not None else 0
    stride_cs = cos.stride(1) if has_rope and cos is not None else 0
    stride_sb = (0 if sin.shape[0] == 1 else sin.stride(0)) if has_rope and sin is not None else 0
    stride_ss = sin.stride(1) if has_rope and sin is not None else 0

    tc_buf = tail_cos if has_tail and has_rope and tail_cos is not None else c_buf
    ts_buf = tail_sin if has_tail and has_rope and tail_sin is not None else s_buf
    stride_tcb = tail_cos.stride(0) if has_tail and has_rope and tail_cos is not None else 0
    stride_tsb = tail_sin.stride(0) if has_tail and has_rope and tail_sin is not None else 0

    nw_buf = norm_weight if has_norm and norm_weight is not None else raw_keys
    vt_buf = valid_tokens if has_valid and valid_tokens is not None else num_tokens

    use_small = not isinstance(seq_len, torch.SymInt) and seq_len <= k_group
    with device_context(device):
        if use_small:
            _compress_and_update_small_kernel[(batch,)](
                raw_keys,
                tk_buf,
                pooled_keys,
                c_buf,
                s_buf,
                tc_buf,
                ts_buf,
                nw_buf,
                num_tokens,
                vt_buf,
                out_num_blocks,
                raw_keys.stride(0),
                raw_keys.stride(1),
                stride_tkb,
                stride_tks,
                pooled_keys.stride(0),
                pooled_keys.stride(1),
                stride_cb,
                stride_cs,
                stride_sb,
                stride_ss,
                stride_tcb,
                stride_tsb,
                seq_len,
                max_blocks,
                k_group,
                d_idx,
                d_rope,
                norm_eps,
                weight_offset,
                HAS_TAIL=has_tail,
                HAS_NORM=has_norm,
                HAS_ROPE=has_rope,
                HAS_PASS=has_pass,
                HAS_VALID_TOKENS=has_valid,
                COMMIT=commit,
                BLOCK_D=block_d,
                HALF_ROPE_PAD=half_rope_pad,
                PASS_PAD=pass_pad,
                num_warps=4,
            )
        else:
            # Upper bound on newly completed blocks (worst case: tail_len = k_group - 1).
            max_new_blocks = max(1, (seq_len + k_group - 1) // k_group)
            _compress_blocks_parallel_kernel[(max_new_blocks, batch)](
                raw_keys,
                tk_buf,
                pooled_keys,
                c_buf,
                s_buf,
                tc_buf,
                ts_buf,
                nw_buf,
                num_tokens,
                vt_buf,
                raw_keys.stride(0),
                raw_keys.stride(1),
                stride_tkb,
                stride_tks,
                pooled_keys.stride(0),
                pooled_keys.stride(1),
                stride_cb,
                stride_cs,
                stride_sb,
                stride_ss,
                stride_tcb,
                stride_tsb,
                seq_len,
                max_blocks,
                k_group,
                d_idx,
                d_rope,
                norm_eps,
                weight_offset,
                HAS_TAIL=has_tail,
                HAS_NORM=has_norm,
                HAS_ROPE=has_rope,
                HAS_PASS=has_pass,
                HAS_VALID_TOKENS=has_valid,
                BLOCK_D=block_d,
                HALF_ROPE_PAD=half_rope_pad,
                PASS_PAD=pass_pad,
                num_warps=4,
            )
            _finalize_tail_and_counts_kernel[(batch,)](
                raw_keys,
                tk_buf,
                c_buf,
                s_buf,
                tc_buf,
                ts_buf,
                num_tokens,
                vt_buf,
                out_num_blocks,
                raw_keys.stride(0),
                raw_keys.stride(1),
                stride_tkb,
                stride_tks,
                stride_cb,
                stride_cs,
                stride_sb,
                stride_ss,
                stride_tcb,
                stride_tsb,
                seq_len,
                max_blocks,
                k_group,
                d_idx,
                d_rope,
                HAS_TAIL=has_tail,
                HAS_ROPE=has_rope,
                HAS_VALID_TOKENS=has_valid,
                COMMIT=commit,
                BLOCK_D=block_d,
                num_warps=4,
            )

    return out_num_blocks
