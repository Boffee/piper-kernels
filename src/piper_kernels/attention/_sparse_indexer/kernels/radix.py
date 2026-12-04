"""Deterministic radix top-k selection kernels (short-fill, 1-CTA, and 2-pass parallel)."""

# Triton JIT kernels use uppercase constexpr conventions and wide pointer signatures.
# ruff: noqa: N803, PLR0915
# pyright: reportArgumentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false, reportOptionalMemberAccess=false, reportUnboundVariable=false

from __future__ import annotations

import triton
import triton.language as tl

from ._common import _as_i64, _load_row_bounds, _row_open_tail

_HIST_11BIT_BINS = 2048
_HIST_11BIT_STRIDE = _HIST_11BIT_BINS + 2  # 2048 bins + exact-zero count + cand write cursor
_SORTABLE_ZERO_U32 = tl.constexpr(0x80000000)
_ZERO_BIN_11BIT = tl.constexpr(0x400)


@triton.jit
def _select_histogram_bin(hist, remaining_k, NUM_BINS: tl.constexpr):
    """Return ``(win_bin, count_above, win_count)`` for the bin containing ``remaining_k``."""
    bins = tl.arange(0, NUM_BINS)
    csum = tl.cumsum(hist, axis=0)
    total = tl.sum(hist, axis=0)
    suffix_excl = total - csum
    suffix_incl = suffix_excl + hist
    is_win = (suffix_excl < remaining_k) & (suffix_incl >= remaining_k)
    win_bin = tl.sum(tl.where(is_win, bins, 0), axis=0)
    count_above = tl.sum(tl.where(is_win, suffix_excl, 0), axis=0)
    win_count = tl.sum(tl.where(is_win, hist, 0), axis=0)
    return win_bin, count_above, win_count


@triton.jit
def _emit_short_row(row_out, b_start, visible, top_k, BLOCK_N: tl.constexpr):
    """Emit ``[b_start, ..., b_start + visible - 1]`` padded with ``-1`` to ``top_k``."""
    for off in range(0, top_k, BLOCK_N):
        idx = off + tl.arange(0, BLOCK_N)
        m = idx < top_k
        val = tl.where(idx < visible, b_start + idx, -1).to(tl.int32)
        tl.store(row_out + idx, val, mask=m)


@triton.jit
def _emit_ordered_topk(
    row_u,
    row_out,
    b_start,
    b_end,
    visible,
    top_k,
    threshold,
    tie_budget,
    done,
    BLOCK_N: tl.constexpr,
):
    """Scan ``row_u[b_start:b_end]`` in ascending ID order and emit deterministic top-k IDs."""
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
def _radix_select_8bit(
    row_u,
    b_start,
    count_len,
    top_k,
    BLOCK_N: tl.constexpr,
):
    """Find exact ``(threshold, tie_budget, done_flag)`` via 4-pass 8-bit radix histogram."""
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
                u = tl.load(row_u + idx, mask=in_b, other=0)
                active = in_b & ((u & prefix_mask) == prefix)
                digit = ((u >> shift) & 0xFF).to(tl.int32)
                hist += tl.histogram(digit, 256, mask=active)

            win_bin, count_above, win_count = _select_histogram_bin(hist, remaining_k, NUM_BINS=256)
            prefix = prefix | (win_bin.to(tl.uint32) << shift)
            prefix_mask = prefix_mask | (tl.full((), 0xFF, tl.uint32) << shift)
            n_greater += count_above
            remaining_k -= count_above
            if win_count == remaining_k:
                done = 1

    tie_budget = tl.where(done != 0, 0, top_k - n_greater)
    return prefix, tie_budget, done


@triton.jit
def _radix_select_11bit(
    row_u,
    b_start,
    count_len,
    top_k,
    BLOCK_N: tl.constexpr,
):
    """Find exact ``(threshold, tie_budget, done_flag)`` via 3-pass 11-11-10 radix."""
    hist0 = tl.zeros((2048,), dtype=tl.int32)
    zero_cnt = tl.zeros((), dtype=tl.int32)
    for off in range(0, count_len, BLOCK_N):
        idx = b_start + off + tl.arange(0, BLOCK_N)
        in_b = idx < (b_start + count_len)
        u = tl.load(row_u + idx, mask=in_b, other=0)
        digit = (u >> 21).to(tl.int32)
        hist0 += tl.histogram(digit, 2048, mask=in_b)
        zero_cnt += tl.sum((in_b & (u == _SORTABLE_ZERO_U32)).to(tl.int32), axis=0)

    win_bin0, n_greater, win_count0 = _select_histogram_bin(hist0, top_k, NUM_BINS=2048)

    prefix = win_bin0.to(tl.uint32) << 21
    prefix_mask = tl.full((), 0xFFE00000, dtype=tl.uint32)
    remaining_k = top_k - n_greater
    done = tl.where(win_count0 == remaining_k, 1, 0)
    exact_zero = tl.where((win_bin0 == _ZERO_BIN_11BIT) & (zero_cnt == win_count0), 1, 0)
    if exact_zero != 0:
        prefix = tl.full((), 0x80000000, dtype=tl.uint32)

    if (done == 0) & (exact_zero == 0):
        hist1 = tl.zeros((2048,), dtype=tl.int32)
        for off in range(0, count_len, BLOCK_N):
            idx = b_start + off + tl.arange(0, BLOCK_N)
            in_b = idx < (b_start + count_len)
            u = tl.load(row_u + idx, mask=in_b, other=0)
            active = in_b & ((u & prefix_mask) == prefix)
            digit = ((u >> 10) & 0x7FF).to(tl.int32)
            hist1 += tl.histogram(digit, 2048, mask=active)
        win_bin1, ca1, wc1 = _select_histogram_bin(hist1, remaining_k, NUM_BINS=2048)
        prefix = prefix | (win_bin1.to(tl.uint32) << 10)
        prefix_mask = prefix_mask | tl.full((), 0x001FFC00, dtype=tl.uint32)
        n_greater += ca1
        remaining_k -= ca1
        if wc1 == remaining_k:
            done = 1

    if (done == 0) & (exact_zero == 0):
        hist2 = tl.zeros((1024,), dtype=tl.int32)
        for off in range(0, count_len, BLOCK_N):
            idx = b_start + off + tl.arange(0, BLOCK_N)
            in_b = idx < (b_start + count_len)
            u = tl.load(row_u + idx, mask=in_b, other=0)
            active = in_b & ((u & prefix_mask) == prefix)
            digit = (u & 0x3FF).to(tl.int32)
            hist2 += tl.histogram(digit, 1024, mask=active)
        win_bin2, ca2, wc2 = _select_histogram_bin(hist2, remaining_k, NUM_BINS=1024)
        prefix = prefix | win_bin2.to(tl.uint32)
        n_greater += ca2
        remaining_k -= ca2
        if wc2 == remaining_k:
            done = 1

    tie_budget = tl.where(done != 0, 0, top_k - n_greater)
    return prefix, tie_budget, done


@triton.jit
def _radix_select_tail_21bit(
    row_u,
    start_off,
    count_len,
    top_k,
    win_bin0,
    n_greater0,
    win_count0,
    BLOCK_N: tl.constexpr,
):
    """Resolve remaining 21 bits after an 11-bit top histogram via 3 passes of 7-bit radix."""
    prefix = win_bin0.to(tl.uint32) << 21
    prefix_mask = tl.full((), 0xFFE00000, dtype=tl.uint32)
    remaining_k = (top_k - n_greater0).to(tl.int32)
    n_gt_total = n_greater0.to(tl.int32)
    done = tl.where(win_count0 == remaining_k, 1, 0).to(tl.int32)

    for p in tl.static_range(3):
        shift = 14 - 7 * p
        if done == 0:
            shist = tl.zeros((128,), dtype=tl.int32)
            for off in range(0, count_len, BLOCK_N):
                idx = start_off + off + tl.arange(0, BLOCK_N)
                in_b = idx < (start_off + count_len)
                u = tl.load(row_u + idx, mask=in_b, other=0)
                active = in_b & ((u & prefix_mask) == prefix)
                digit = ((u >> shift) & 0x7F).to(tl.int32)
                shist += tl.histogram(digit, 128, mask=active)
            wb, ca, wc = _select_histogram_bin(shist, remaining_k, NUM_BINS=128)
            prefix = prefix | (wb.to(tl.uint32) << shift)
            prefix_mask = prefix_mask | (tl.full((), 0x7F, tl.uint32) << shift)
            n_gt_total += ca
            remaining_k -= ca
            if wc == remaining_k:
                done = 1

    tie_budget = tl.where(done != 0, 0, top_k - n_gt_total).to(tl.int32)
    return prefix, tie_budget, done


@triton.jit
def _radix_select_id_tiebreak(
    row_cu,
    row_ci,
    n_cands,
    threshold,
    tie_budget,
    BLOCK_N: tl.constexpr,
):
    """Select ``tie_budget``-th largest ``~cid`` among unordered ``u == threshold`` candidates."""
    id_prefix = tl.zeros((), dtype=tl.uint32)
    id_mask = tl.zeros((), dtype=tl.uint32)
    rem = tie_budget
    done = 0

    for p in tl.static_range(4):
        shift = 24 - 8 * p
        if done == 0:
            hist = tl.zeros((256,), dtype=tl.int32)
            for off in range(0, n_cands, BLOCK_N):
                idx = off + tl.arange(0, BLOCK_N)
                in_b = idx < n_cands
                u = tl.load(row_cu + idx, mask=in_b, other=0)
                is_eq = in_b & (u == threshold)
                cid = tl.load(row_ci + idx, mask=is_eq, other=0)
                inv_id = (~cid).to(tl.uint32)
                active = is_eq & ((inv_id & id_mask) == id_prefix)
                digit = ((inv_id >> shift) & 0xFF).to(tl.int32)
                hist += tl.histogram(digit, 256, mask=active)
            wb, ca, wc = _select_histogram_bin(hist, rem, NUM_BINS=256)
            id_prefix = id_prefix | (wb.to(tl.uint32) << shift)
            id_mask = id_mask | (tl.full((), 0xFF, tl.uint32) << shift)
            rem -= ca
            if wc == rem:
                done = 1

    return id_prefix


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

    p_q, avail, b_start_i64, _b_end, visible_i64, complete_blocks = _load_row_bounds(
        pid_b,
        q_i64,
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

    c_off = b_i64 * stride_cb + q_i64 * stride_cq
    clamped_count = tl.minimum(visible_i64, _as_i64(top_k))
    tl.store(out_counts_ptr + c_off, clamped_count.to(tl.int32))
    if STORE_OPEN_TAIL:
        t_start, t_len = _row_open_tail(
            p_q, avail, complete_blocks, k_group, window_left, eff_right
        )
        tl.store(out_tail_starts_ptr + c_off, t_start)
        tl.store(out_tail_lens_ptr + c_off, t_len)

    row_out = out_ids_ptr + b_i64 * stride_ob + q_i64 * stride_oq
    _emit_short_row(
        row_out, b_start_i64.to(tl.int32), clamped_count.to(tl.int32), top_k, BLOCK_N=BLOCK_N
    )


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
    USE_11BIT: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Single-CTA per-row deterministic radix top-k (3-pass 11-11-10 or 4-pass 8-bit)."""
    row = tl.program_id(0)
    pid_b = row // Q_chunk
    q_local = row % Q_chunk
    q_global = q_start + q_local

    b_i64 = _as_i64(pid_b)
    q_loc_i64 = _as_i64(q_local)
    q_glob_i64 = _as_i64(q_global)

    p_q, avail, b_start_i64, b_end_i64, visible_i64, complete_blocks = _load_row_bounds(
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

    c_off = b_i64 * stride_cb + q_glob_i64 * stride_cq
    if STORE_OPEN_TAIL:
        t_start, t_len = _row_open_tail(
            p_q, avail, complete_blocks, k_group, window_left, eff_right
        )
        tl.store(out_tail_starts_ptr + c_off, t_start)
        tl.store(out_tail_lens_ptr + c_off, t_len)

    row_out = out_ids_ptr + b_i64 * stride_ob + q_glob_i64 * stride_oq
    b_start = b_start_i64.to(tl.int32)
    b_end = b_end_i64.to(tl.int32)
    visible = visible_i64.to(tl.int32)

    if visible <= top_k:
        tl.store(out_counts_ptr + c_off, visible)
        _emit_short_row(row_out, b_start, visible, top_k, BLOCK_N=BLOCK_N)
        return

    tl.store(out_counts_ptr + c_off, top_k)
    row_u = u_ptr + b_i64 * stride_ub + q_loc_i64 * stride_uq

    if USE_11BIT:
        threshold, tie_budget, done = _radix_select_11bit(
            row_u, b_start, visible, top_k, BLOCK_N=BLOCK_N
        )
    else:
        threshold, tie_budget, done = _radix_select_8bit(
            row_u, b_start, visible, top_k, BLOCK_N=BLOCK_N
        )

    _emit_ordered_topk(
        row_u, row_out, b_start, b_end, visible, top_k, threshold, tie_budget, done, BLOCK_N=BLOCK_N
    )


@triton.jit
def _sparse_indexer_radix_hist_kernel(
    u_ptr,  # [B, Q_chunk, K_blocks] uint32
    q_offsets_ptr,  # [B] int32 or dummy
    num_key_blocks_ptr,  # [B] int32 or dummy
    hist_ptr,  # [B * Q_chunk, 2050] int32 (0..2047: 11-bit hist, 2048: zero_cnt, 2049: cursor)
    stride_ub,
    stride_uq,
    stride_hist_row,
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
    """Stage 1 of parallel 2-pass radix: 11-bit global histogram across ``num_splits`` CTAs."""
    split_id = tl.program_id(0)
    row = tl.program_id(1)
    pid_b = row // Q_chunk
    q_local = row % Q_chunk
    q_global = q_start + q_local

    b_i64 = _as_i64(pid_b)
    q_loc_i64 = _as_i64(q_local)
    q_glob_i64 = _as_i64(q_global)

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
    visible = visible_i64.to(tl.int32)
    if visible <= top_k:
        return

    b_start = b_start_i64.to(tl.int32)
    b_end = b_end_i64.to(tl.int32)
    chunk = tl.cdiv(visible, num_splits)
    s_start = tl.minimum(b_start + split_id * chunk, b_end)
    s_end = tl.minimum(s_start + chunk, b_end)
    s_len = tl.maximum(s_end - s_start, 0)
    if s_len <= 0:
        return

    row_u = u_ptr + b_i64 * stride_ub + q_loc_i64 * stride_uq
    hist = tl.zeros((2048,), dtype=tl.int32)
    zero_cnt = tl.zeros((), dtype=tl.int32)
    for off in range(0, s_len, BLOCK_N):
        idx = s_start + off + tl.arange(0, BLOCK_N)
        in_b = idx < s_end
        u = tl.load(row_u + idx, mask=in_b, other=0)
        digit = (u >> 21).to(tl.int32)
        hist += tl.histogram(digit, 2048, mask=in_b)
        zero_cnt += tl.sum((in_b & (u == _SORTABLE_ZERO_U32)).to(tl.int32), axis=0)

    row_h = hist_ptr + row.to(tl.int64) * stride_hist_row
    bins = tl.arange(0, 2048)
    tl.atomic_add(row_h + bins, hist, mask=hist != 0)
    if zero_cnt != 0:
        tl.atomic_add(row_h + 2048, zero_cnt)


@triton.jit
def _sparse_indexer_radix_filter_kernel(
    u_ptr,  # [B, Q_chunk, K_blocks] uint32
    q_offsets_ptr,  # [B] int32 or dummy
    num_key_blocks_ptr,  # [B] int32 or dummy
    hist_ptr,  # [B * Q_chunk, 2050] int32
    cand_u_ptr,  # [B * Q_chunk, cand_cap] uint32
    cand_ids_ptr,  # [B * Q_chunk, cand_cap] int32
    stride_ub,
    stride_uq,
    stride_hist_row,
    stride_cand_row,
    q_start,
    q_offset_scalar,
    Q_chunk,
    K_blocks,
    top_k,
    num_splits,
    cand_cap,
    k_group,
    window_left,
    eff_right,
    HAS_Q_OFFSETS: tl.constexpr,
    HAS_NUM_KEY_BLOCKS: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Stage 2 of parallel 2-pass radix: compact surviving ``(u >> 21) >= win_bin`` candidates."""
    split_id = tl.program_id(0)
    row = tl.program_id(1)
    pid_b = row // Q_chunk
    q_local = row % Q_chunk
    q_global = q_start + q_local

    b_i64 = _as_i64(pid_b)
    q_loc_i64 = _as_i64(q_local)
    q_glob_i64 = _as_i64(q_global)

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
    visible = visible_i64.to(tl.int32)
    if visible <= top_k:
        return

    row_h = hist_ptr + row.to(tl.int64) * stride_hist_row
    hist = tl.load(row_h + tl.arange(0, 2048))
    win_bin, n_greater, win_count = _select_histogram_bin(hist, top_k, NUM_BINS=2048)

    # Overflow guard: if surviving candidates exceed cand_cap, Stage 3 falls back directly to u_buf.
    if n_greater + win_count > cand_cap:
        return

    b_start = b_start_i64.to(tl.int32)
    b_end = b_end_i64.to(tl.int32)
    chunk = tl.cdiv(visible, num_splits)
    s_start = tl.minimum(b_start + split_id * chunk, b_end)
    s_end = tl.minimum(s_start + chunk, b_end)
    s_len = tl.maximum(s_end - s_start, 0)
    if s_len <= 0:
        return

    row_u = u_ptr + b_i64 * stride_ub + q_loc_i64 * stride_uq
    out_u = cand_u_ptr + row.to(tl.int64) * stride_cand_row
    out_ids = cand_ids_ptr + row.to(tl.int64) * stride_cand_row
    cursor_ptr = row_h + 2049
    win_u32 = win_bin.to(tl.uint32)

    for off in range(0, s_len, BLOCK_N):
        idx = s_start + off + tl.arange(0, BLOCK_N)
        in_b = idx < s_end
        u = tl.load(row_u + idx, mask=in_b, other=0)
        keep = in_b & ((u >> 21) >= win_u32)
        cnt = tl.sum(keep.to(tl.int32), axis=0)
        if cnt > 0:
            base = tl.atomic_add(cursor_ptr, cnt)
            slot = base + tl.cumsum(keep.to(tl.int32), axis=0) - 1
            tl.store(out_u + slot, u, mask=keep)
            tl.store(out_ids + slot, idx.to(tl.int32), mask=keep)


@triton.jit
def _sparse_indexer_radix_finalize_kernel(
    u_ptr,  # [B, Q_chunk, K_blocks] uint32 (used only on cand_cap overflow fallback)
    hist_ptr,  # [B * Q_chunk, 2050] int32 (cleared to 0 in place after reading)
    cand_u_ptr,  # [B * Q_chunk, cand_cap] uint32
    cand_ids_ptr,  # [B * Q_chunk, cand_cap] int32
    q_offsets_ptr,  # [B] int32 or dummy
    num_key_blocks_ptr,  # [B] int32 or dummy
    out_ids_ptr,  # [B, Q, top_k] int32
    out_counts_ptr,  # [B, Q] int32
    out_tail_starts_ptr,  # [B, Q] int32 or dummy
    out_tail_lens_ptr,  # [B, Q] int32 or dummy
    stride_ub,
    stride_uq,
    stride_hist_row,
    stride_cand_row,
    stride_ob,
    stride_oq,
    stride_cb,
    stride_cq,
    q_start,
    q_offset_scalar,
    Q_chunk,
    K_blocks,
    top_k,
    cand_cap,
    k_group,
    window_left,
    eff_right,
    HAS_Q_OFFSETS: tl.constexpr,
    HAS_NUM_KEY_BLOCKS: tl.constexpr,
    STORE_OPEN_TAIL: tl.constexpr,
    BLOCK_N: tl.constexpr,
    TOP_K_PAD: tl.constexpr,
):
    """Stage 3 of parallel 2-pass radix: resolve low 21 bits, deterministic ties, ascending IDs."""
    row = tl.program_id(0)
    pid_b = row // Q_chunk
    q_local = row % Q_chunk
    q_global = q_start + q_local

    b_i64 = _as_i64(pid_b)
    q_loc_i64 = _as_i64(q_local)
    q_glob_i64 = _as_i64(q_global)

    p_q, avail, b_start_i64, b_end_i64, visible_i64, complete_blocks = _load_row_bounds(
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

    c_off = b_i64 * stride_cb + q_glob_i64 * stride_cq
    if STORE_OPEN_TAIL:
        t_start, t_len = _row_open_tail(
            p_q, avail, complete_blocks, k_group, window_left, eff_right
        )
        tl.store(out_tail_starts_ptr + c_off, t_start)
        tl.store(out_tail_lens_ptr + c_off, t_len)

    row_out = out_ids_ptr + b_i64 * stride_ob + q_glob_i64 * stride_oq
    b_start = b_start_i64.to(tl.int32)
    b_end = b_end_i64.to(tl.int32)
    visible = visible_i64.to(tl.int32)

    if visible <= top_k:
        tl.store(out_counts_ptr + c_off, visible)
        _emit_short_row(row_out, b_start, visible, top_k, BLOCK_N=BLOCK_N)
        return

    tl.store(out_counts_ptr + c_off, top_k)

    row_h = hist_ptr + row.to(tl.int64) * stride_hist_row
    bins = tl.arange(0, 2048)
    hist = tl.load(row_h + bins)
    zero_cnt = tl.load(row_h + 2048)
    # Clear per-row histogram + metadata in place so subsequent Q chunks need no zero_() launch.
    tl.store(row_h + bins, tl.zeros((2048,), dtype=tl.int32))
    tl.store(row_h + 2048, tl.zeros((), dtype=tl.int32))
    tl.store(row_h + 2049, tl.zeros((), dtype=tl.int32))

    win_bin, n_greater, win_count = _select_histogram_bin(hist, top_k, NUM_BINS=2048)
    n_cands = n_greater + win_count

    if n_cands <= cand_cap:
        row_cu = cand_u_ptr + row.to(tl.int64) * stride_cand_row
        row_ci = cand_ids_ptr + row.to(tl.int64) * stride_cand_row
        threshold, tie_budget, done = _radix_select_tail_21bit(
            row_cu, 0, n_cands, top_k, win_bin, n_greater, win_count, BLOCK_N=BLOCK_N
        )
        inv_id_thresh = tl.zeros((), dtype=tl.uint32)
        if done == 0:
            inv_id_thresh = _radix_select_id_tiebreak(
                row_cu, row_ci, n_cands, threshold, tie_budget, BLOCK_N=BLOCK_N
            )

        write_pos = 0
        for off in range(0, n_cands, BLOCK_N):
            if write_pos < top_k:
                idx = off + tl.arange(0, BLOCK_N)
                in_b = idx < n_cands
                u = tl.load(row_cu + idx, mask=in_b, other=0)
                if done != 0:
                    take = in_b & (u >= threshold)
                    cid = tl.load(row_ci + idx, mask=take, other=0)
                else:
                    cid = tl.load(row_ci + idx, mask=in_b, other=0)
                    inv_id = (~cid).to(tl.uint32)
                    take = in_b & ((u > threshold) | ((u == threshold) & (inv_id >= inv_id_thresh)))
                out_slot = write_pos + tl.cumsum(take.to(tl.int32), axis=0) - 1
                tl.store(row_out + out_slot, cid, mask=take & (out_slot < top_k))
                write_pos += tl.sum(take.to(tl.int32), axis=0)

        # Synchronize CTA writes to row_out before reloading for ascending in-register sort.
        tl.debug_barrier()
        s_offs = tl.arange(0, TOP_K_PAD)
        s_mask = s_offs < top_k
        picked = tl.load(row_out + s_offs, mask=s_mask, other=0x7FFFFFFF)
        sorted_ids = tl.sort(picked)
        tl.store(row_out + s_offs, sorted_ids, mask=s_mask)
    else:
        # Overflow fallback: scan row_u directly in ascending k_idx order (handles massive ties).
        row_u = u_ptr + b_i64 * stride_ub + q_loc_i64 * stride_uq
        if (win_bin == _ZERO_BIN_11BIT) & (zero_cnt == win_count):
            threshold = tl.full((), 0x80000000, dtype=tl.uint32)
            tie_budget = (top_k - n_greater).to(tl.int32)
            done = tl.zeros((), dtype=tl.int32)
        else:
            threshold, tie_budget, done = _radix_select_tail_21bit(
                row_u, b_start, visible, top_k, win_bin, n_greater, win_count, BLOCK_N=BLOCK_N
            )
        _emit_ordered_topk(
            row_u,
            row_out,
            b_start,
            b_end,
            visible,
            top_k,
            threshold,
            tie_budget,
            done,
            BLOCK_N=BLOCK_N,
        )
