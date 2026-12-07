"""Deterministic radix top-k selection kernels (short-fill, 2-pass 1-CTA, and parallel)."""

# Triton JIT kernels use uppercase constexpr conventions and wide pointer signatures.
# ruff: noqa: N803, N806, PLR0912, PLR0915
# pyright: reportArgumentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false, reportOptionalMemberAccess=false, reportUnboundVariable=false

from __future__ import annotations

import triton
import triton.language as tl

from ._common import _as_i64, _load_row_bounds, _row_open_tail

_SORTABLE_ZERO_U32 = tl.constexpr(0x80000000)


def hist_workspace_stride(hist_bits: int) -> int:
    """Return int32 row stride ``(1 << hist_bits) + 2`` for parallel radix histogram workspace."""
    return (1 << hist_bits) + 2


@triton.jit
def _select_histogram_bin(hist, remaining_k, NUM_BINS: tl.constexpr, total=None):
    """Return ``(win_bin, count_above, win_count)`` for the bin containing ``remaining_k``.

    Packs the unique winning lane's ``(win_bin, suffix_excl, hist)`` into one ``uint64``
    reduction (12 + 26 + 26 bits, exact up to 67,108,863 elements per row) to cut CTA
    barriers from 5 to 2 (or 3 when ``total`` is omitted).
    """
    bins = tl.arange(0, NUM_BINS)
    csum = tl.cumsum(hist, axis=0)
    tot = tl.sum(hist, axis=0) if total is None else total
    suffix_excl = tot - csum
    suffix_incl = suffix_excl + hist
    is_win = (suffix_excl < remaining_k) & (suffix_incl >= remaining_k)
    packed = bins.to(tl.uint64) | (suffix_excl.to(tl.uint64) << 12) | (hist.to(tl.uint64) << 38)
    res = tl.sum(tl.where(is_win, packed, tl.zeros((), dtype=tl.uint64)), axis=0)
    win_bin = (res & 0xFFF).to(tl.int32)
    count_above = ((res >> 12) & 0x3FFFFFF).to(tl.int32)
    win_count = ((res >> 38) & 0x3FFFFFF).to(tl.int32)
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
    row_len,
    top_k,
    threshold,
    tie_budget,
    done,
    BLOCK_N: tl.constexpr,
):
    """Scan ``row_u[b_start:b_end]`` with 0-aligned loads and emit deterministic top-k IDs."""
    write_pos = 0
    ties_taken = 0
    aligned_start = (b_start // BLOCK_N) * BLOCK_N
    span = b_end - aligned_start
    for off in range(0, span, BLOCK_N):
        if write_pos < top_k:
            k_idx = tl.multiple_of(aligned_start + off + tl.arange(0, BLOCK_N), 4)
            u = tl.load(row_u + k_idx, mask=k_idx < row_len, other=0)
            in_b = (k_idx >= b_start) & (k_idx < b_end)
            if done != 0:
                take = in_b & (u >= threshold)
            else:
                is_gt = in_b & (u > threshold)
                is_eq = in_b & (u == threshold)
                n_eq = tl.sum(is_eq.to(tl.int32), axis=0)
                if n_eq > 0:
                    eq_rank = ties_taken + tl.cumsum(is_eq.to(tl.int32), axis=0)
                    take = is_gt | (is_eq & (eq_rank <= tie_budget))
                    ties_taken += n_eq
                else:
                    take = is_gt
            n_take = tl.sum(take.to(tl.int32), axis=0)
            if n_take > 0:
                out_slot = write_pos + tl.cumsum(take.to(tl.int32), axis=0) - 1
                tl.store(row_out + out_slot, k_idx.to(tl.int32), mask=take & (out_slot < top_k))
                write_pos += n_take


@triton.jit
def _inreg_select_tail_bits(
    u,
    in_b,
    top_k,
    win_bin0,
    n_greater0,
    win_count0,
    HIST_BITS: tl.constexpr,
):
    """Resolve remaining ``32 - HIST_BITS`` bits purely in registers (zero memory loads)."""
    TOP_SHIFT: tl.constexpr = 32 - HIST_BITS
    B0_BITS: tl.constexpr = TOP_SHIFT - 14  # 8 for HIST_BITS=10, 7 for HIST_BITS=11
    B0_BINS: tl.constexpr = 1 << B0_BITS
    B0_MASK: tl.constexpr = B0_BINS - 1

    prefix = win_bin0.to(tl.uint32) << TOP_SHIFT
    prefix_mask = tl.full((), (1 << HIST_BITS) - 1, dtype=tl.uint32) << TOP_SHIFT
    remaining_k = (top_k - n_greater0).to(tl.int32)
    n_gt_total = n_greater0.to(tl.int32)
    cur_total = win_count0.to(tl.int32)
    done = tl.where(cur_total == remaining_k, 1, 0).to(tl.int32)

    if done == 0:
        active = in_b & ((u & prefix_mask) == prefix)
        shist0 = tl.histogram(((u >> 14) & B0_MASK).to(tl.int32), B0_BINS, mask=active)
        wb0, ca0, wc0 = _select_histogram_bin(
            shist0, remaining_k, NUM_BINS=B0_BINS, total=cur_total
        )
        prefix = prefix | (wb0.to(tl.uint32) << 14)
        prefix_mask = prefix_mask | (tl.full((), B0_MASK, tl.uint32) << 14)
        n_gt_total += ca0
        remaining_k -= ca0
        cur_total = wc0
        if cur_total == remaining_k:
            done = 1

    for p in tl.static_range(2):
        shift = 7 - 7 * p
        if done == 0:
            active = in_b & ((u & prefix_mask) == prefix)
            shist = tl.histogram(((u >> shift) & 0x7F).to(tl.int32), 128, mask=active)
            wb, ca, wc = _select_histogram_bin(shist, remaining_k, NUM_BINS=128, total=cur_total)
            prefix = prefix | (wb.to(tl.uint32) << shift)
            prefix_mask = prefix_mask | (tl.full((), 0x7F, tl.uint32) << shift)
            n_gt_total += ca
            remaining_k -= ca
            cur_total = wc
            if cur_total == remaining_k:
                done = 1

    tie_budget = tl.where(done != 0, 0, top_k - n_gt_total).to(tl.int32)
    return prefix, tie_budget, done


@triton.jit
def _inreg_select_8bit_4pass(u, in_b, visible, top_k):
    """Resolve all 32 bits purely in registers via 4 x 8-bit (256-bin, 1 KiB LDS) passes."""
    prefix = tl.zeros((), dtype=tl.uint32)
    prefix_mask = tl.zeros((), dtype=tl.uint32)
    remaining_k = top_k.to(tl.int32)
    n_gt_total = tl.zeros((), dtype=tl.int32)
    cur_total = visible.to(tl.int32)
    done = tl.zeros((), dtype=tl.int32)

    for p in tl.static_range(4):
        shift = 24 - 8 * p
        if done == 0:
            active = in_b if p == 0 else (in_b & ((u & prefix_mask) == prefix))
            shist = tl.histogram(((u >> shift) & 0xFF).to(tl.int32), 256, mask=active)
            wb, ca, wc = _select_histogram_bin(shist, remaining_k, NUM_BINS=256, total=cur_total)
            prefix = prefix | (wb.to(tl.uint32) << shift)
            prefix_mask = prefix_mask | (tl.full((), 0xFF, tl.uint32) << shift)
            n_gt_total += ca
            remaining_k -= ca
            cur_total = wc
            if cur_total == remaining_k:
                done = 1

    tie_budget = tl.where(done != 0, 0, top_k - n_gt_total).to(tl.int32)
    return prefix, tie_budget, done


@triton.jit
def _inreg_select_id_tiebreak(cid, is_eq, tie_budget):
    """Select ``tie_budget``-th largest ``~cid`` purely in registers (zero memory loads)."""
    inv_id = (~cid).to(tl.uint32)
    id_prefix = tl.zeros((), dtype=tl.uint32)
    id_mask = tl.zeros((), dtype=tl.uint32)
    rem = tie_budget
    done = 0

    for p in tl.static_range(4):
        shift = 24 - 8 * p
        if done == 0:
            active = is_eq & ((inv_id & id_mask) == id_prefix)
            hist = tl.histogram(((inv_id >> shift) & 0xFF).to(tl.int32), 256, mask=active)
            wb, ca, wc = _select_histogram_bin(hist, rem, NUM_BINS=256)
            id_prefix = id_prefix | (wb.to(tl.uint32) << shift)
            id_mask = id_mask | (tl.full((), 0xFF, tl.uint32) << shift)
            rem -= ca
            if wc == rem:
                done = 1

    return id_prefix


@triton.jit
def _radix_select_tail_bits(
    row_u,
    b_start,
    b_end,
    row_len,
    top_k,
    win_bin0,
    n_greater0,
    win_count0,
    HIST_BITS: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Resolve remaining ``32 - HIST_BITS`` bits after top-histogram pass in 3 passes."""
    TOP_SHIFT: tl.constexpr = 32 - HIST_BITS
    B0_BITS: tl.constexpr = TOP_SHIFT - 14  # 8 for HIST_BITS=10, 7 for HIST_BITS=11
    B0_BINS: tl.constexpr = 1 << B0_BITS
    B0_MASK: tl.constexpr = B0_BINS - 1

    prefix = win_bin0.to(tl.uint32) << TOP_SHIFT
    prefix_mask = tl.full((), (1 << HIST_BITS) - 1, dtype=tl.uint32) << TOP_SHIFT
    remaining_k = (top_k - n_greater0).to(tl.int32)
    n_gt_total = n_greater0.to(tl.int32)
    cur_total = win_count0.to(tl.int32)
    done = tl.where(cur_total == remaining_k, 1, 0).to(tl.int32)

    aligned_start = (b_start // BLOCK_N) * BLOCK_N
    span = b_end - aligned_start

    if done == 0:
        shist0 = tl.zeros((B0_BINS,), dtype=tl.int32)
        for off in range(0, span, BLOCK_N):
            idx = tl.multiple_of(aligned_start + off + tl.arange(0, BLOCK_N), 4)
            u = tl.load(row_u + idx, mask=idx < row_len, other=0)
            in_b = (idx >= b_start) & (idx < b_end)
            active = in_b & ((u & prefix_mask) == prefix)
            digit = ((u >> 14) & B0_MASK).to(tl.int32)
            shist0 += tl.histogram(digit, B0_BINS, mask=active)
        wb0, ca0, wc0 = _select_histogram_bin(
            shist0, remaining_k, NUM_BINS=B0_BINS, total=cur_total
        )
        prefix = prefix | (wb0.to(tl.uint32) << 14)
        prefix_mask = prefix_mask | (tl.full((), B0_MASK, tl.uint32) << 14)
        n_gt_total += ca0
        remaining_k -= ca0
        cur_total = wc0
        if cur_total == remaining_k:
            done = 1

    for p in tl.static_range(2):
        shift = 7 - 7 * p
        if done == 0:
            shist = tl.zeros((128,), dtype=tl.int32)
            for off in range(0, span, BLOCK_N):
                idx = tl.multiple_of(aligned_start + off + tl.arange(0, BLOCK_N), 4)
                u = tl.load(row_u + idx, mask=idx < row_len, other=0)
                in_b = (idx >= b_start) & (idx < b_end)
                active = in_b & ((u & prefix_mask) == prefix)
                digit = ((u >> shift) & 0x7F).to(tl.int32)
                shist += tl.histogram(digit, 128, mask=active)
            wb, ca, wc = _select_histogram_bin(shist, remaining_k, NUM_BINS=128, total=cur_total)
            prefix = prefix | (wb.to(tl.uint32) << shift)
            prefix_mask = prefix_mask | (tl.full((), 0x7F, tl.uint32) << shift)
            n_gt_total += ca
            remaining_k -= ca
            cur_total = wc
            if cur_total == remaining_k:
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
def _radix_1cta_single_tile_8bit(
    row_u,
    row_out,
    aligned_start,
    b_start,
    b_end,
    visible,
    K_blocks,
    top_k,
    BLOCK_N: tl.constexpr,
):
    """Load one full row (``K_blocks <= BLOCK_N``) once and emit top-k via 4x8-bit passes."""
    idx = tl.multiple_of(aligned_start + tl.arange(0, BLOCK_N), 4)
    u = tl.load(row_u + idx, mask=idx < K_blocks, other=0)
    in_b = (idx >= b_start) & (idx < b_end)
    threshold, tie_budget, done = _inreg_select_8bit_4pass(u, in_b, visible, top_k)
    if done != 0:
        take = in_b & (u >= threshold)
    else:
        is_gt = in_b & (u > threshold)
        is_eq = in_b & (u == threshold)
        eq_rank = tl.cumsum(is_eq.to(tl.int32), axis=0)
        take = is_gt | (is_eq & (eq_rank <= tie_budget))
    out_slot = tl.cumsum(take.to(tl.int32), axis=0) - 1
    tl.store(row_out + out_slot, idx.to(tl.int32), mask=take & (out_slot < top_k))


@triton.jit
def _sparse_indexer_radix_1cta_kernel(
    u_ptr,  # [B, Q_chunk, K_blocks] uint32
    cand_u_ptr,  # [B * Q_chunk, cand_cap] uint32 (or dummy when cand_cap == 0)
    cand_ids_ptr,  # [B * Q_chunk, cand_cap] int32 (or dummy when cand_cap == 0)
    q_offsets_ptr,  # [B] int32 or dummy
    num_key_blocks_ptr,  # [B] int32 or dummy
    out_ids_ptr,  # [B, Q, top_k] int32
    out_counts_ptr,  # [B, Q] int32
    out_tail_starts_ptr,  # [B, Q] int32 or dummy
    out_tail_lens_ptr,  # [B, Q] int32 or dummy
    stride_ub,
    stride_uq,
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
    HIST_BITS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    REG_CAP: tl.constexpr,
    SINGLE_TILE_8BIT: tl.constexpr = False,
):
    """Single-CTA per-row deterministic radix top-k (single-tile 8-bit or 2-pass 10-bit).

    - When ``SINGLE_TILE_8BIT`` is true (``K_blocks <= BLOCK_N``), loads the entire row once
      into registers and resolves top-k via 4x8-bit (1 KiB LDS) passes with zero workspace.
    - Otherwise, Pass 0 builds a ``HIST_BITS``-bit histogram over ``row_u[b_start:b_end]``
      and Pass 1 compacts surviving ``(u >> TOP_SHIFT) >= win_bin`` entries in ascending
      ``k_idx`` order so tail-bit resolution and tie-breaking need no ID pass or ``tl.sort``.
    """
    NUM_BINS: tl.constexpr = 1 << HIST_BITS
    TOP_SHIFT: tl.constexpr = 32 - HIST_BITS
    ZERO_BIN: tl.constexpr = 1 << (HIST_BITS - 1)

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
    aligned_start = (b_start // BLOCK_N) * BLOCK_N

    if SINGLE_TILE_8BIT:
        _radix_1cta_single_tile_8bit(
            row_u, row_out, aligned_start, b_start, b_end, visible, K_blocks, top_k, BLOCK_N=BLOCK_N
        )
        return

    # Pass 0: top HIST_BITS histogram over [b_start, b_end) with 16-byte aligned loads.
    span = b_end - aligned_start
    hist0 = tl.zeros((NUM_BINS,), dtype=tl.int32)
    zero_cnt = tl.zeros((), dtype=tl.int32)
    for off in range(0, span, BLOCK_N):
        idx = tl.multiple_of(aligned_start + off + tl.arange(0, BLOCK_N), 4)
        u = tl.load(row_u + idx, mask=idx < K_blocks, other=0)
        in_b = (idx >= b_start) & (idx < b_end)
        digit = (u >> TOP_SHIFT).to(tl.int32)
        hist0 += tl.histogram(digit, NUM_BINS, mask=in_b)
        zero_cnt += tl.sum((in_b & (u == _SORTABLE_ZERO_U32)).to(tl.int32), axis=0)

    win_bin, n_greater, win_count = _select_histogram_bin(
        hist0, top_k, NUM_BINS=NUM_BINS, total=visible
    )
    n_cands = n_greater + win_count
    win_u32 = win_bin.to(tl.uint32)

    # Exact fast exits (2 total scans of row_u, zero candidate workspace traffic).
    if n_cands == top_k:
        threshold = win_u32 << TOP_SHIFT
        _emit_ordered_topk(
            row_u, row_out, b_start, b_end, K_blocks, top_k, threshold, 0, 1, BLOCK_N=BLOCK_N
        )
        return

    if (win_bin == ZERO_BIN) & (zero_cnt == win_count):
        threshold = tl.full((), 0x80000000, dtype=tl.uint32)
        tie_budget = (top_k - n_greater).to(tl.int32)
        _emit_ordered_topk(
            row_u,
            row_out,
            b_start,
            b_end,
            K_blocks,
            top_k,
            threshold,
            tie_budget,
            0,
            BLOCK_N=BLOCK_N,
        )
        return

    if n_cands <= cand_cap:
        row_cu = cand_u_ptr + row.to(tl.int64) * stride_cand_row
        row_ci = cand_ids_ptr + row.to(tl.int64) * stride_cand_row
        # Pass 1 (2nd and last full scan of row_u): compact >= win_bin in ascending k_idx order.
        cand_pos = 0
        for off in range(0, span, BLOCK_N):
            idx = tl.multiple_of(aligned_start + off + tl.arange(0, BLOCK_N), 4)
            u = tl.load(row_u + idx, mask=idx < K_blocks, other=0)
            in_b = (idx >= b_start) & (idx < b_end)
            keep = in_b & ((u >> TOP_SHIFT) >= win_u32)
            cnt = tl.sum(keep.to(tl.int32), axis=0)
            if cnt > 0:
                slot = cand_pos + tl.cumsum(keep.to(tl.int32), axis=0) - 1
                m_c = keep & (slot < cand_cap)
                tl.store(row_cu + slot, u, mask=m_c)
                tl.store(row_ci + slot, idx.to(tl.int32), mask=m_c)
                cand_pos += cnt

        tl.debug_barrier()
        if n_cands <= REG_CAP:
            c_offs = tl.arange(0, REG_CAP)
            c_mask = c_offs < n_cands
            u_c = tl.load(row_cu + c_offs, mask=c_mask, other=0)
            threshold, tie_budget, done = _inreg_select_tail_bits(
                u_c, c_mask, top_k, win_bin, n_greater, win_count, HIST_BITS=HIST_BITS
            )
            if done != 0:
                take = c_mask & (u_c >= threshold)
            else:
                is_gt = c_mask & (u_c > threshold)
                is_eq = c_mask & (u_c == threshold)
                eq_rank = tl.cumsum(is_eq.to(tl.int32), axis=0)
                take = is_gt | (is_eq & (eq_rank <= tie_budget))
            cid = tl.load(row_ci + c_offs, mask=take, other=0)
            out_slot = tl.cumsum(take.to(tl.int32), axis=0) - 1
            tl.store(row_out + out_slot, cid, mask=take & (out_slot < top_k))
            return

        threshold, tie_budget, done = _radix_select_tail_bits(
            row_cu,
            0,
            n_cands,
            n_cands,
            top_k,
            win_bin,
            n_greater,
            win_count,
            HIST_BITS=HIST_BITS,
            BLOCK_N=REG_CAP,
        )
        write_pos = 0
        ties_taken = 0
        for off in range(0, n_cands, REG_CAP):
            if write_pos < top_k:
                c_offs = off + tl.arange(0, REG_CAP)
                c_mask = c_offs < n_cands
                u_c = tl.load(row_cu + c_offs, mask=c_mask, other=0)
                if done != 0:
                    take = c_mask & (u_c >= threshold)
                else:
                    is_gt = c_mask & (u_c > threshold)
                    is_eq = c_mask & (u_c == threshold)
                    n_eq = tl.sum(is_eq.to(tl.int32), axis=0)
                    if n_eq > 0:
                        eq_rank = ties_taken + tl.cumsum(is_eq.to(tl.int32), axis=0)
                        take = is_gt | (is_eq & (eq_rank <= tie_budget))
                        ties_taken += n_eq
                    else:
                        take = is_gt
                n_take = tl.sum(take.to(tl.int32), axis=0)
                if n_take > 0:
                    cid = tl.load(row_ci + c_offs, mask=take, other=0)
                    out_slot = write_pos + tl.cumsum(take.to(tl.int32), axis=0) - 1
                    tl.store(row_out + out_slot, cid, mask=take & (out_slot < top_k))
                    write_pos += n_take
    else:
        # Overflow / zero-workspace fallback: resolve tail bits on row_u in ascending order.
        threshold, tie_budget, done = _radix_select_tail_bits(
            row_u,
            b_start,
            b_end,
            K_blocks,
            top_k,
            win_bin,
            n_greater,
            win_count,
            HIST_BITS=HIST_BITS,
            BLOCK_N=BLOCK_N,
        )
        _emit_ordered_topk(
            row_u,
            row_out,
            b_start,
            b_end,
            K_blocks,
            top_k,
            threshold,
            tie_budget,
            done,
            BLOCK_N=BLOCK_N,
        )


@triton.jit
def _sparse_indexer_radix_hist_kernel(
    u_ptr,  # [B, Q_chunk, K_blocks] uint32
    q_offsets_ptr,  # [B] int32 or dummy
    num_key_blocks_ptr,  # [B] int32 or dummy
    hist_ptr,  # [B * Q_chunk, 2^HIST_BITS + 2] int32 (bins + zero_cnt + cursor)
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
    HIST_BITS: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Stage 1 of parallel 2-pass radix: ``HIST_BITS``-bit global histogram across splits."""
    NUM_BINS: tl.constexpr = 1 << HIST_BITS
    TOP_SHIFT: tl.constexpr = 32 - HIST_BITS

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
    # Partition 0-aligned BLOCK_N tiles across splits so every load is 16-byte aligned.
    aligned_start = (b_start // BLOCK_N) * BLOCK_N
    num_tiles = tl.cdiv(b_end - aligned_start, BLOCK_N)
    tiles_per_split = tl.cdiv(num_tiles, num_splits)
    t_start = split_id * tiles_per_split
    t_end = tl.minimum(t_start + tiles_per_split, num_tiles)
    if t_start >= t_end:
        return

    row_u = u_ptr + b_i64 * stride_ub + q_loc_i64 * stride_uq
    hist = tl.zeros((NUM_BINS,), dtype=tl.int32)
    zero_cnt = tl.zeros((), dtype=tl.int32)
    for t in range(t_start, t_end):
        idx = tl.multiple_of(aligned_start + t * BLOCK_N + tl.arange(0, BLOCK_N), 4)
        u = tl.load(row_u + idx, mask=idx < K_blocks, other=0)
        in_b = (idx >= b_start) & (idx < b_end)
        digit = (u >> TOP_SHIFT).to(tl.int32)
        hist += tl.histogram(digit, NUM_BINS, mask=in_b)
        zero_cnt += tl.sum((in_b & (u == _SORTABLE_ZERO_U32)).to(tl.int32), axis=0)

    row_h = hist_ptr + row.to(tl.int64) * stride_hist_row
    bins = tl.arange(0, NUM_BINS)
    tl.atomic_add(row_h + bins, hist, mask=hist != 0)
    if zero_cnt != 0:
        tl.atomic_add(row_h + NUM_BINS, zero_cnt)


@triton.jit
def _sparse_indexer_radix_filter_kernel(
    u_ptr,  # [B, Q_chunk, K_blocks] uint32
    q_offsets_ptr,  # [B] int32 or dummy
    num_key_blocks_ptr,  # [B] int32 or dummy
    hist_ptr,  # [B * Q_chunk, 2^HIST_BITS + 2] int32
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
    HIST_BITS: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Stage 2 of parallel 2-pass radix: compact surviving ``(u >> TOP_SHIFT) >= win_bin``."""
    NUM_BINS: tl.constexpr = 1 << HIST_BITS
    TOP_SHIFT: tl.constexpr = 32 - HIST_BITS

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
    hist = tl.load(row_h + tl.arange(0, NUM_BINS))
    win_bin, n_greater, win_count = _select_histogram_bin(
        hist, top_k, NUM_BINS=NUM_BINS, total=visible
    )

    # Overflow guard: if surviving candidates exceed cand_cap, Stage 3 falls back directly to u_buf.
    if n_greater + win_count > cand_cap:
        return

    b_start = b_start_i64.to(tl.int32)
    b_end = b_end_i64.to(tl.int32)
    aligned_start = (b_start // BLOCK_N) * BLOCK_N
    num_tiles = tl.cdiv(b_end - aligned_start, BLOCK_N)
    tiles_per_split = tl.cdiv(num_tiles, num_splits)
    t_start = split_id * tiles_per_split
    t_end = tl.minimum(t_start + tiles_per_split, num_tiles)
    if t_start >= t_end:
        return

    row_u = u_ptr + b_i64 * stride_ub + q_loc_i64 * stride_uq
    out_u = cand_u_ptr + row.to(tl.int64) * stride_cand_row
    out_ids = cand_ids_ptr + row.to(tl.int64) * stride_cand_row
    cursor_ptr = row_h + NUM_BINS + 1
    win_u32 = win_bin.to(tl.uint32)

    for t in range(t_start, t_end):
        idx = tl.multiple_of(aligned_start + t * BLOCK_N + tl.arange(0, BLOCK_N), 4)
        u = tl.load(row_u + idx, mask=idx < K_blocks, other=0)
        in_b = (idx >= b_start) & (idx < b_end)
        keep = in_b & ((u >> TOP_SHIFT) >= win_u32)
        cnt = tl.sum(keep.to(tl.int32), axis=0)
        if cnt > 0:
            base = tl.atomic_add(cursor_ptr, cnt)
            slot = base + tl.cumsum(keep.to(tl.int32), axis=0) - 1
            tl.store(out_u + slot, u, mask=keep & (slot < cand_cap))
            tl.store(out_ids + slot, idx.to(tl.int32), mask=keep & (slot < cand_cap))


@triton.jit
def _sparse_indexer_radix_finalize_kernel(
    u_ptr,  # [B, Q_chunk, K_blocks] uint32 (used only on cand_cap overflow fallback)
    hist_ptr,  # [B * Q_chunk, 2^HIST_BITS + 2] int32 (cleared in place when CLEAR_HIST)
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
    HIST_BITS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    REG_CAP: tl.constexpr,
    TOP_K_PAD: tl.constexpr,
    CLEAR_HIST: tl.constexpr = True,
):
    """Stage 3 of parallel 2-pass radix: resolve low bits, deterministic ties, ascending IDs."""
    NUM_BINS: tl.constexpr = 1 << HIST_BITS
    ZERO_BIN: tl.constexpr = 1 << (HIST_BITS - 1)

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
    bins = tl.arange(0, NUM_BINS)
    hist = tl.load(row_h + bins)
    zero_cnt = tl.load(row_h + NUM_BINS)
    if CLEAR_HIST:
        # Clear per-row histogram + metadata in place so subsequent Q chunks need no zero_() launch.
        tl.store(row_h + bins, tl.zeros((NUM_BINS,), dtype=tl.int32))
        tl.store(row_h + NUM_BINS, tl.zeros((), dtype=tl.int32))
        tl.store(row_h + NUM_BINS + 1, tl.zeros((), dtype=tl.int32))

    win_bin, n_greater, win_count = _select_histogram_bin(
        hist, top_k, NUM_BINS=NUM_BINS, total=visible
    )
    n_cands = n_greater + win_count

    if n_cands <= cand_cap:
        row_cu = cand_u_ptr + row.to(tl.int64) * stride_cand_row
        row_ci = cand_ids_ptr + row.to(tl.int64) * stride_cand_row

        if n_cands == top_k:
            # Exact boundary on top HIST_BITS: sort all compacted IDs ascending directly.
            s_offs = tl.arange(0, TOP_K_PAD)
            s_mask = s_offs < top_k
            picked = tl.load(row_ci + s_offs, mask=s_mask, other=0x7FFFFFFF)
            tl.store(row_out + s_offs, tl.sort(picked), mask=s_mask)
            return

        if n_cands <= REG_CAP:
            # Fast single-load in-register path (0 memory loads during tail-bit / tie-break passes).
            c_offs = tl.arange(0, REG_CAP)
            c_mask = c_offs < n_cands
            u_c = tl.load(row_cu + c_offs, mask=c_mask, other=0)
            threshold, tie_budget, done = _inreg_select_tail_bits(
                u_c, c_mask, top_k, win_bin, n_greater, win_count, HIST_BITS=HIST_BITS
            )
            if done != 0:
                take = c_mask & (u_c >= threshold)
                cid = tl.load(row_ci + c_offs, mask=take, other=0)
            else:
                cid = tl.load(row_ci + c_offs, mask=c_mask, other=0)
                is_eq = c_mask & (u_c == threshold)
                inv_id_thresh = _inreg_select_id_tiebreak(cid, is_eq, tie_budget)
                inv_id = (~cid).to(tl.uint32)
                take = c_mask & ((u_c > threshold) | (is_eq & (inv_id >= inv_id_thresh)))
            out_slot = tl.cumsum(take.to(tl.int32), axis=0) - 1
            tl.store(row_out + out_slot, cid, mask=take & (out_slot < top_k))
        else:
            threshold, tie_budget, done = _radix_select_tail_bits(
                row_cu,
                0,
                n_cands,
                n_cands,
                top_k,
                win_bin,
                n_greater,
                win_count,
                HIST_BITS=HIST_BITS,
                BLOCK_N=BLOCK_N,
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
                        take = in_b & (
                            (u > threshold) | ((u == threshold) & (inv_id >= inv_id_thresh))
                        )
                    n_take = tl.sum(take.to(tl.int32), axis=0)
                    if n_take > 0:
                        out_slot = write_pos + tl.cumsum(take.to(tl.int32), axis=0) - 1
                        tl.store(row_out + out_slot, cid, mask=take & (out_slot < top_k))
                        write_pos += n_take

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
        if (win_bin == ZERO_BIN) & (zero_cnt == win_count):
            threshold = tl.full((), 0x80000000, dtype=tl.uint32)
            tie_budget = (top_k - n_greater).to(tl.int32)
            done = tl.zeros((), dtype=tl.int32)
        else:
            threshold, tie_budget, done = _radix_select_tail_bits(
                row_u,
                b_start,
                b_end,
                K_blocks,
                top_k,
                win_bin,
                n_greater,
                win_count,
                HIST_BITS=HIST_BITS,
                BLOCK_N=BLOCK_N,
            )
        _emit_ordered_topk(
            row_u,
            row_out,
            b_start,
            b_end,
            K_blocks,
            top_k,
            threshold,
            tie_budget,
            done,
            BLOCK_N=BLOCK_N,
        )
