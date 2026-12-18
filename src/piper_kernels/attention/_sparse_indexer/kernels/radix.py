"""Deterministic radix top-k selection kernels (short-fill, 2-pass 1-CTA, and parallel)."""

# Triton JIT kernels use untyped pointer and constexpr signatures not modeled by static type stubs.
# pyright: reportArgumentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false, reportOptionalMemberAccess=false, reportUnboundVariable=false

from __future__ import annotations

import triton
import triton.language as tl

from piper_kernels._triton.primitives import gdc_launch_dependents, gdc_wait

from ._bounds import _as_i64, _load_row_bounds, _row_open_tail

_SORTABLE_ZERO_U32 = tl.constexpr(0x80000000)


@triton.jit
def _zero_hist_row(row_h, num_bins: tl.constexpr):
    """Zero one per-row histogram + metadata slice (``NUM_BINS + 2`` int32s)."""
    bins = tl.arange(0, num_bins)
    tl.store(row_h + bins, tl.zeros((num_bins,), dtype=tl.int32))
    tl.store(row_h + num_bins, tl.zeros((), dtype=tl.int32))
    tl.store(row_h + num_bins + 1, tl.zeros((), dtype=tl.int32))


@triton.jit
def sparse_indexer_zero_hist_kernel(
    hist_ptr,  # [B * Q_chunk, 2^HIST_BITS + 2] int32
    stride_hist_row,
    hist_bits: tl.constexpr,
    use_pdl: tl.constexpr = False,
):
    """Zero one histogram row and trigger the dependent PDL scoring grid immediately."""
    gdc_launch_dependents(use_pdl)
    num_bins: tl.constexpr = 1 << hist_bits
    row = tl.program_id(0)
    _zero_hist_row(hist_ptr + row.to(tl.int64) * stride_hist_row, num_bins=num_bins)


@triton.jit
def _select_histogram_bin(hist, remaining_k, num_bins: tl.constexpr, total=None):
    """Return ``(win_bin, count_above, win_count)`` for the bin containing ``remaining_k``.

    Packs ``(win_bin, suffix_excl)`` into one ``uint64`` reduction (32 + 32 bits, exact for all
    ``int32`` counts) alongside a single ``int32`` reduction for ``win_count``.
    """
    bins = tl.arange(0, num_bins)
    csum = tl.cumsum(hist, axis=0)
    tot = tl.sum(hist, axis=0) if total is None else total
    suffix_excl = tot - csum
    suffix_incl = suffix_excl + hist
    is_win = (suffix_excl < remaining_k) & (suffix_incl >= remaining_k)
    packed = bins.to(tl.uint64) | (suffix_excl.to(tl.uint64) << 32)
    res = tl.sum(tl.where(is_win, packed, tl.zeros((), dtype=tl.uint64)), axis=0)
    win_bin = (res & 0xFFFFFFFF).to(tl.int32)
    count_above = (res >> 32).to(tl.int32)
    win_count = tl.sum(tl.where(is_win, hist, 0), axis=0)
    return win_bin, count_above, win_count


@triton.jit
def _ordered_take_mask(u, in_b, threshold, tie_budget, done, ties_taken):
    """Compute ascending-order top-k selection mask and updated tie counter."""
    ties_taken = ties_taken + tl.zeros((), dtype=tl.int32)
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
    return take, ties_taken


@triton.jit
def _emit_short_row(row_out, b_start, visible, top_k, block_n: tl.constexpr):
    """Emit ``[b_start, ..., b_start + visible - 1]`` padded with ``-1`` to ``top_k``."""
    for off in range(0, top_k, block_n):
        idx = off + tl.arange(0, block_n)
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
    block_n: tl.constexpr,
    row_ci=None,
    has_cand_ids: tl.constexpr = False,
):
    """Scan ordered ``row_u[b_start:b_end]`` (or compacted ``row_ci``) and emit top-k IDs."""
    write_pos = 0
    ties_taken = 0
    aligned_start = (b_start // block_n) * block_n
    span = b_end - aligned_start
    for off in range(0, span, block_n):
        if write_pos < top_k:
            k_idx = tl.multiple_of(aligned_start + off + tl.arange(0, block_n), 4)
            u = tl.load(row_u + k_idx, mask=k_idx < row_len, other=0)
            in_b = (k_idx >= b_start) & (k_idx < b_end)
            take, ties_taken = _ordered_take_mask(u, in_b, threshold, tie_budget, done, ties_taken)
            n_take = tl.sum(take.to(tl.int32), axis=0)
            if n_take > 0:
                ids = (
                    tl.load(row_ci + k_idx, mask=take, other=0)
                    if has_cand_ids
                    else k_idx.to(tl.int32)
                )
                out_slot = write_pos + tl.cumsum(take.to(tl.int32), axis=0) - 1
                tl.store(row_out + out_slot, ids, mask=take & (out_slot < top_k))
                write_pos += n_take


@triton.jit
def _inreg_radix_pass(
    u,
    in_b,
    prefix,
    prefix_mask,
    n_gt_total,
    remaining_k,
    cur_total,
    done,
    shift: tl.constexpr,
    num_bins: tl.constexpr,
    first_pass: tl.constexpr = False,
    use_total: tl.constexpr = True,
):
    """Run one in-register ``NUM_BINS``-bin radix pass at bit offset ``SHIFT``."""
    if done == 0:
        active = in_b if first_pass else (in_b & ((u & prefix_mask) == prefix))
        shist = tl.histogram(((u >> shift) & (num_bins - 1)).to(tl.int32), num_bins, mask=active)
        wb, ca, wc = _select_histogram_bin(
            shist, remaining_k, num_bins=num_bins, total=cur_total if use_total else None
        )
        prefix = prefix | (wb.to(tl.uint32) << shift)
        prefix_mask = prefix_mask | (tl.full((), num_bins - 1, dtype=tl.uint32) << shift)
        n_gt_total += ca
        remaining_k -= ca
        cur_total = wc
        if cur_total == remaining_k:
            done = 1
    return prefix, prefix_mask, n_gt_total, remaining_k, cur_total, done


@triton.jit
def _inreg_select_tail_bits(
    u,
    in_b,
    top_k,
    win_bin0,
    n_greater0,
    win_count0,
    hist_bits: tl.constexpr,
):
    """Resolve remaining ``32 - HIST_BITS`` bits purely in registers (zero memory loads)."""
    top_shift: tl.constexpr = 32 - hist_bits
    b0_bins: tl.constexpr = 1 << (top_shift - 14)  # 256 for 10-bit, 128 for 11-bit
    prefix = win_bin0.to(tl.uint32) << top_shift
    prefix_mask = tl.full((), (1 << hist_bits) - 1, dtype=tl.uint32) << top_shift
    rem = (top_k - n_greater0).to(tl.int32)
    n_gt = n_greater0.to(tl.int32)
    tot = win_count0.to(tl.int32)
    done = tl.where(tot == rem, 1, 0).to(tl.int32)

    prefix, prefix_mask, n_gt, rem, tot, done = _inreg_radix_pass(
        u, in_b, prefix, prefix_mask, n_gt, rem, tot, done, shift=14, num_bins=b0_bins
    )
    for p in tl.static_range(2):
        prefix, prefix_mask, n_gt, rem, tot, done = _inreg_radix_pass(
            u, in_b, prefix, prefix_mask, n_gt, rem, tot, done, shift=7 - 7 * p, num_bins=128
        )
    tie_budget = tl.where(done != 0, 0, top_k - n_gt).to(tl.int32)
    return prefix, tie_budget, done


@triton.jit
def _inreg_select_8bit(u, in_b, target_k, total=None):
    """Resolve all 32 bits purely in registers via 4 x 8-bit (256-bin, 1 KiB LDS) passes."""
    prefix = tl.zeros((), dtype=tl.uint32)
    prefix_mask = tl.zeros((), dtype=tl.uint32)
    rem = target_k.to(tl.int32)
    n_gt = tl.zeros((), dtype=tl.int32)
    tot = tl.zeros((), dtype=tl.int32) if total is None else total.to(tl.int32)
    done = tl.zeros((), dtype=tl.int32)

    for p in tl.static_range(4):
        prefix, prefix_mask, n_gt, rem, tot, done = _inreg_radix_pass(
            u,
            in_b,
            prefix,
            prefix_mask,
            n_gt,
            rem,
            tot,
            done,
            shift=24 - 8 * p,
            num_bins=256,
            first_pass=p == 0,
            use_total=(total is not None) or (p > 0),
        )
    tie_budget = tl.where(done != 0, 0, target_k - n_gt).to(tl.int32)
    return prefix, tie_budget, done


@triton.jit
def _scan_radix_pass(
    row_u,
    b_start,
    b_end,
    row_len,
    prefix,
    prefix_mask,
    n_gt_total,
    remaining_k,
    cur_total,
    done,
    shift: tl.constexpr,
    num_bins: tl.constexpr,
    block_n: tl.constexpr,
):
    """Run one streaming ``NUM_BINS``-bin radix pass over ``row_u[b_start:b_end]``."""
    if done == 0:
        aligned_start = (b_start // block_n) * block_n
        span = b_end - aligned_start
        shist = tl.zeros((num_bins,), dtype=tl.int32)
        for off in range(0, span, block_n):
            idx = tl.multiple_of(aligned_start + off + tl.arange(0, block_n), 4)
            u = tl.load(row_u + idx, mask=idx < row_len, other=0)
            in_b = (idx >= b_start) & (idx < b_end)
            active = in_b & ((u & prefix_mask) == prefix)
            digit = ((u >> shift) & (num_bins - 1)).to(tl.int32)
            shist += tl.histogram(digit, num_bins, mask=active)
        wb, ca, wc = _select_histogram_bin(shist, remaining_k, num_bins=num_bins, total=cur_total)
        prefix = prefix | (wb.to(tl.uint32) << shift)
        prefix_mask = prefix_mask | (tl.full((), num_bins - 1, dtype=tl.uint32) << shift)
        n_gt_total += ca
        remaining_k -= ca
        cur_total = wc
        if cur_total == remaining_k:
            done = 1
    return prefix, prefix_mask, n_gt_total, remaining_k, cur_total, done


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
    hist_bits: tl.constexpr,
    block_n: tl.constexpr,
):
    """Resolve remaining ``32 - HIST_BITS`` bits after top-histogram pass in 3 passes."""
    top_shift: tl.constexpr = 32 - hist_bits
    b0_bins: tl.constexpr = 1 << (top_shift - 14)  # 256 for 10-bit, 128 for 11-bit
    prefix = win_bin0.to(tl.uint32) << top_shift
    prefix_mask = tl.full((), (1 << hist_bits) - 1, dtype=tl.uint32) << top_shift
    rem = (top_k - n_greater0).to(tl.int32)
    n_gt = n_greater0.to(tl.int32)
    tot = win_count0.to(tl.int32)
    done = tl.where(tot == rem, 1, 0).to(tl.int32)

    prefix, prefix_mask, n_gt, rem, tot, done = _scan_radix_pass(
        row_u,
        b_start,
        b_end,
        row_len,
        prefix,
        prefix_mask,
        n_gt,
        rem,
        tot,
        done,
        shift=14,
        num_bins=b0_bins,
        block_n=block_n,
    )
    for p in tl.static_range(2):
        prefix, prefix_mask, n_gt, rem, tot, done = _scan_radix_pass(
            row_u,
            b_start,
            b_end,
            row_len,
            prefix,
            prefix_mask,
            n_gt,
            rem,
            tot,
            done,
            shift=7 - 7 * p,
            num_bins=128,
            block_n=block_n,
        )
    tie_budget = tl.where(done != 0, 0, top_k - n_gt).to(tl.int32)
    return prefix, tie_budget, done


@triton.jit
def _radix_select_id_tiebreak(
    row_cu,
    row_ci,
    n_cands,
    threshold,
    tie_budget,
    block_n: tl.constexpr,
):
    """Select ``tie_budget``-th largest ``~cid`` among unordered ``u == threshold`` candidates."""
    id_prefix = tl.zeros((), dtype=tl.uint32)
    id_mask = tl.zeros((), dtype=tl.uint32)
    rem = tie_budget.to(tl.int32)
    cur_total = tl.zeros((), dtype=tl.int32)
    done = tl.zeros((), dtype=tl.int32)

    for p in tl.static_range(4):
        shift = 24 - 8 * p
        if done == 0:
            hist = tl.zeros((256,), dtype=tl.int32)
            for off in range(0, n_cands, block_n):
                idx = off + tl.arange(0, block_n)
                in_b = idx < n_cands
                u = tl.load(row_cu + idx, mask=in_b, other=0)
                is_eq = in_b & (u == threshold)
                cid = tl.load(row_ci + idx, mask=is_eq, other=0)
                inv_id = (~cid).to(tl.uint32)
                active = is_eq & ((inv_id & id_mask) == id_prefix)
                hist += tl.histogram(((inv_id >> shift) & 0xFF).to(tl.int32), 256, mask=active)
            wb, ca, wc = _select_histogram_bin(
                hist, rem, num_bins=256, total=cur_total if p > 0 else None
            )
            id_prefix = id_prefix | (wb.to(tl.uint32) << shift)
            id_mask = id_mask | (tl.full((), 0xFF, dtype=tl.uint32) << shift)
            rem -= ca
            cur_total = wc
            if wc == rem:
                done = 1

    return id_prefix


@triton.jit
def sparse_indexer_short_fill_kernel(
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
    k_blocks,
    top_k,
    block_tokens,
    window_left,
    eff_right,
    has_q_offsets: tl.constexpr,
    has_num_key_blocks: tl.constexpr,
    store_open_tail: tl.constexpr,
    block_n: tl.constexpr,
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
        k_blocks,
        block_tokens,
        window_left,
        eff_right,
        has_q_offsets=has_q_offsets,
        has_num_key_blocks=has_num_key_blocks,
    )

    c_off = b_i64 * stride_cb + q_i64 * stride_cq
    clamped_count = tl.minimum(visible_i64, _as_i64(top_k))
    tl.store(out_counts_ptr + c_off, clamped_count.to(tl.int32))
    if store_open_tail:
        t_start, t_len = _row_open_tail(
            p_q, avail, complete_blocks, block_tokens, window_left, eff_right
        )
        tl.store(out_tail_starts_ptr + c_off, t_start)
        tl.store(out_tail_lens_ptr + c_off, t_len)

    row_out = out_ids_ptr + b_i64 * stride_ob + q_i64 * stride_oq
    _emit_short_row(
        row_out, b_start_i64.to(tl.int32), clamped_count.to(tl.int32), top_k, block_n=block_n
    )


@triton.jit
def _radix_1cta_single_tile_8bit(
    row_u,
    row_out,
    aligned_start,
    b_start,
    b_end,
    visible,
    k_blocks,
    top_k,
    block_n: tl.constexpr,
):
    """Load one full row (``K_blocks <= BLOCK_N``) once and emit top-k via 4x8-bit passes."""
    idx = tl.multiple_of(aligned_start + tl.arange(0, block_n), 4)
    u = tl.load(row_u + idx, mask=idx < k_blocks, other=0)
    in_b = (idx >= b_start) & (idx < b_end)
    threshold, tie_budget, done = _inreg_select_8bit(u, in_b, top_k, total=visible)
    take, _ = _ordered_take_mask(u, in_b, threshold, tie_budget, done, 0)
    out_slot = tl.cumsum(take.to(tl.int32), axis=0) - 1
    tl.store(row_out + out_slot, idx.to(tl.int32), mask=take & (out_slot < top_k))


@triton.jit
def sparse_indexer_radix_1cta_kernel(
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
    q_chunk,
    k_blocks,
    top_k,
    cand_cap,
    block_tokens,
    window_left,
    eff_right,
    has_q_offsets: tl.constexpr,
    has_num_key_blocks: tl.constexpr,
    store_open_tail: tl.constexpr,
    hist_bits: tl.constexpr,
    block_n: tl.constexpr,
    reg_cap: tl.constexpr,
    single_tile_8bit: tl.constexpr = False,
    use_pdl: tl.constexpr = False,
):
    """Single-CTA per-row deterministic radix top-k (single-tile 8-bit or 2-pass 10-bit).

    - When ``SINGLE_TILE_8BIT`` is true (``K_blocks <= BLOCK_N``), loads the entire row once
      into registers and resolves top-k via 4x8-bit (1 KiB LDS) passes with zero workspace.
    - Otherwise, Pass 0 builds a ``HIST_BITS``-bit histogram over ``row_u[b_start:b_end]``
      and Pass 1 compacts surviving ``(u >> TOP_SHIFT) >= win_bin`` entries in ascending
      ``k_idx`` order so tail-bit resolution and tie-breaking need no ID pass or ``tl.sort``.
    """
    num_bins: tl.constexpr = 1 << hist_bits
    top_shift: tl.constexpr = 32 - hist_bits
    zero_bin: tl.constexpr = 1 << (hist_bits - 1)

    row = tl.program_id(0)
    pid_b = row // q_chunk
    q_local = row % q_chunk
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
        k_blocks,
        block_tokens,
        window_left,
        eff_right,
        has_q_offsets=has_q_offsets,
        has_num_key_blocks=has_num_key_blocks,
    )

    c_off = b_i64 * stride_cb + q_glob_i64 * stride_cq
    if store_open_tail:
        t_start, t_len = _row_open_tail(
            p_q, avail, complete_blocks, block_tokens, window_left, eff_right
        )
        tl.store(out_tail_starts_ptr + c_off, t_start)
        tl.store(out_tail_lens_ptr + c_off, t_len)

    row_out = out_ids_ptr + b_i64 * stride_ob + q_glob_i64 * stride_oq
    b_start = b_start_i64.to(tl.int32)
    b_end = b_end_i64.to(tl.int32)
    visible = visible_i64.to(tl.int32)

    if visible <= top_k:
        tl.store(out_counts_ptr + c_off, visible)
        _emit_short_row(row_out, b_start, visible, top_k, block_n=block_n)
        return

    tl.store(out_counts_ptr + c_off, top_k)
    row_u = u_ptr + b_i64 * stride_ub + q_loc_i64 * stride_uq
    aligned_start = (b_start // block_n) * block_n

    gdc_wait(use_pdl)
    if single_tile_8bit:
        _radix_1cta_single_tile_8bit(
            row_u, row_out, aligned_start, b_start, b_end, visible, k_blocks, top_k, block_n=block_n
        )
        return

    # Pass 0: top HIST_BITS histogram over [b_start, b_end) with 16-byte aligned loads.
    span = b_end - aligned_start
    hist0 = tl.zeros((num_bins,), dtype=tl.int32)
    zero_cnt = tl.zeros((), dtype=tl.int32)
    for off in range(0, span, block_n):
        idx = tl.multiple_of(aligned_start + off + tl.arange(0, block_n), 4)
        u = tl.load(row_u + idx, mask=idx < k_blocks, other=0)
        in_b = (idx >= b_start) & (idx < b_end)
        digit = (u >> top_shift).to(tl.int32)
        hist0 += tl.histogram(digit, num_bins, mask=in_b)
        zero_cnt += tl.sum((in_b & (u == _SORTABLE_ZERO_U32)).to(tl.int32), axis=0)

    win_bin, n_greater, win_count = _select_histogram_bin(
        hist0, top_k, num_bins=num_bins, total=visible
    )
    n_cands = n_greater + win_count
    win_u32 = win_bin.to(tl.uint32)

    # Exact fast exits (2 total scans of row_u, zero candidate workspace traffic).
    if n_cands == top_k:
        threshold = win_u32 << top_shift
        _emit_ordered_topk(
            row_u, row_out, b_start, b_end, k_blocks, top_k, threshold, 0, 1, block_n=block_n
        )
        return

    if (win_bin == zero_bin) & (zero_cnt == win_count):
        threshold = tl.full((), 0x80000000, dtype=tl.uint32)
        tie_budget = (top_k - n_greater).to(tl.int32)
        _emit_ordered_topk(
            row_u,
            row_out,
            b_start,
            b_end,
            k_blocks,
            top_k,
            threshold,
            tie_budget,
            0,
            block_n=block_n,
        )
        return

    if n_cands <= cand_cap:
        row_cu = cand_u_ptr + row.to(tl.int64) * stride_cand_row
        row_ci = cand_ids_ptr + row.to(tl.int64) * stride_cand_row
        # Pass 1 (2nd and last full scan of row_u): compact >= win_bin in ascending k_idx order.
        cand_pos = 0
        for off in range(0, span, block_n):
            idx = tl.multiple_of(aligned_start + off + tl.arange(0, block_n), 4)
            u = tl.load(row_u + idx, mask=idx < k_blocks, other=0)
            in_b = (idx >= b_start) & (idx < b_end)
            keep = in_b & ((u >> top_shift) >= win_u32)
            cnt = tl.sum(keep.to(tl.int32), axis=0)
            if cnt > 0:
                slot = cand_pos + tl.cumsum(keep.to(tl.int32), axis=0) - 1
                m_c = keep & (slot < cand_cap)
                tl.store(row_cu + slot, u, mask=m_c)
                tl.store(row_ci + slot, idx.to(tl.int32), mask=m_c)
                cand_pos += cnt

        tl.debug_barrier()
        if n_cands <= reg_cap:
            c_offs = tl.arange(0, reg_cap)
            c_mask = c_offs < n_cands
            u_c = tl.load(row_cu + c_offs, mask=c_mask, other=0)
            threshold, tie_budget, done = _inreg_select_tail_bits(
                u_c, c_mask, top_k, win_bin, n_greater, win_count, hist_bits=hist_bits
            )
            take, _ = _ordered_take_mask(u_c, c_mask, threshold, tie_budget, done, 0)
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
            hist_bits=hist_bits,
            block_n=reg_cap,
        )
        _emit_ordered_topk(
            row_cu,
            row_out,
            0,
            n_cands,
            n_cands,
            top_k,
            threshold,
            tie_budget,
            done,
            block_n=reg_cap,
            row_ci=row_ci,
            has_cand_ids=True,
        )
    else:
        # Overflow / zero-workspace fallback: resolve tail bits on row_u in ascending order.
        threshold, tie_budget, done = _radix_select_tail_bits(
            row_u,
            b_start,
            b_end,
            k_blocks,
            top_k,
            win_bin,
            n_greater,
            win_count,
            hist_bits=hist_bits,
            block_n=block_n,
        )
        _emit_ordered_topk(
            row_u,
            row_out,
            b_start,
            b_end,
            k_blocks,
            top_k,
            threshold,
            tie_budget,
            done,
            block_n=block_n,
        )


@triton.jit
def sparse_indexer_radix_hist_kernel(
    u_ptr,  # [B, Q_chunk, K_blocks] uint32
    q_offsets_ptr,  # [B] int32 or dummy
    num_key_blocks_ptr,  # [B] int32 or dummy
    hist_ptr,  # [B * Q_chunk, 2^HIST_BITS + 2] int32 (bins + zero_cnt + cursor)
    stride_ub,
    stride_uq,
    stride_hist_row,
    q_start,
    q_offset_scalar,
    q_chunk,
    k_blocks,
    top_k,
    num_splits,
    block_tokens,
    window_left,
    eff_right,
    has_q_offsets: tl.constexpr,
    has_num_key_blocks: tl.constexpr,
    hist_bits: tl.constexpr,
    block_n: tl.constexpr,
    use_pdl: tl.constexpr = False,
):
    """Stage 1 of parallel 2-pass radix: ``HIST_BITS``-bit global histogram across splits."""
    num_bins: tl.constexpr = 1 << hist_bits
    top_shift: tl.constexpr = 32 - hist_bits

    split_id = tl.program_id(0)
    row = tl.program_id(1)
    pid_b = row // q_chunk
    q_local = row % q_chunk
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
        k_blocks,
        block_tokens,
        window_left,
        eff_right,
        has_q_offsets=has_q_offsets,
        has_num_key_blocks=has_num_key_blocks,
    )
    visible = visible_i64.to(tl.int32)
    if visible <= top_k:
        gdc_wait(use_pdl)
        gdc_launch_dependents(use_pdl)
        return

    b_start = b_start_i64.to(tl.int32)
    b_end = b_end_i64.to(tl.int32)
    # Partition 0-aligned BLOCK_N tiles across splits so every load is 16-byte aligned.
    aligned_start = (b_start // block_n) * block_n
    num_tiles = tl.cdiv(b_end - aligned_start, block_n)
    tiles_per_split = tl.cdiv(num_tiles, num_splits)
    t_start = split_id * tiles_per_split
    t_end = tl.minimum(t_start + tiles_per_split, num_tiles)
    if t_start >= t_end:
        gdc_wait(use_pdl)
        gdc_launch_dependents(use_pdl)
        return

    row_u = u_ptr + b_i64 * stride_ub + q_loc_i64 * stride_uq
    hist = tl.zeros((num_bins,), dtype=tl.int32)
    zero_cnt = tl.zeros((), dtype=tl.int32)
    gdc_wait(use_pdl)
    for t in range(t_start, t_end):
        idx = tl.multiple_of(aligned_start + t * block_n + tl.arange(0, block_n), 4)
        u = tl.load(row_u + idx, mask=idx < k_blocks, other=0)
        in_b = (idx >= b_start) & (idx < b_end)
        digit = (u >> top_shift).to(tl.int32)
        hist += tl.histogram(digit, num_bins, mask=in_b)
        zero_cnt += tl.sum((in_b & (u == _SORTABLE_ZERO_U32)).to(tl.int32), axis=0)

    row_h = hist_ptr + row.to(tl.int64) * stride_hist_row
    bins = tl.arange(0, num_bins)
    tl.atomic_add(row_h + bins, hist, mask=hist != 0)
    if zero_cnt != 0:
        tl.atomic_add(row_h + num_bins, zero_cnt)
    gdc_launch_dependents(use_pdl)


@triton.jit
def sparse_indexer_radix_filter_kernel(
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
    q_chunk,
    k_blocks,
    top_k,
    num_splits,
    cand_cap,
    block_tokens,
    window_left,
    eff_right,
    has_q_offsets: tl.constexpr,
    has_num_key_blocks: tl.constexpr,
    hist_bits: tl.constexpr,
    block_n: tl.constexpr,
    use_pdl: tl.constexpr = False,
):
    """Stage 2 of parallel 2-pass radix: compact surviving ``(u >> TOP_SHIFT) >= win_bin``."""
    num_bins: tl.constexpr = 1 << hist_bits
    top_shift: tl.constexpr = 32 - hist_bits

    split_id = tl.program_id(0)
    row = tl.program_id(1)
    pid_b = row // q_chunk
    q_local = row % q_chunk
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
        k_blocks,
        block_tokens,
        window_left,
        eff_right,
        has_q_offsets=has_q_offsets,
        has_num_key_blocks=has_num_key_blocks,
    )
    visible = visible_i64.to(tl.int32)
    b_start = b_start_i64.to(tl.int32)
    b_end = b_end_i64.to(tl.int32)
    aligned_start = (b_start // block_n) * block_n
    num_tiles = tl.cdiv(b_end - aligned_start, block_n)
    tiles_per_split = tl.cdiv(num_tiles, num_splits)
    t_start = split_id * tiles_per_split
    t_end = tl.minimum(t_start + tiles_per_split, num_tiles)

    # Wait for score_hist / radix_hist to retire, then immediately trigger finalize so it can
    # overlap reading hist_buf[0:NUM_BINS] (read-only during filter) and _select_histogram_bin.
    gdc_wait(use_pdl)
    gdc_launch_dependents(use_pdl)

    if (visible <= top_k) | (t_start >= t_end):
        return

    row_h = hist_ptr + row.to(tl.int64) * stride_hist_row
    hist = tl.load(row_h + tl.arange(0, num_bins))
    win_bin, n_greater, win_count = _select_histogram_bin(
        hist, top_k, num_bins=num_bins, total=visible
    )

    # Overflow guard: if surviving candidates exceed cand_cap, Stage 3 falls back directly to u_buf.
    if n_greater + win_count > cand_cap:
        return

    row_u = u_ptr + b_i64 * stride_ub + q_loc_i64 * stride_uq
    out_u = cand_u_ptr + row.to(tl.int64) * stride_cand_row
    out_ids = cand_ids_ptr + row.to(tl.int64) * stride_cand_row
    cursor_ptr = row_h + num_bins + 1
    win_u32 = win_bin.to(tl.uint32)

    for t in range(t_start, t_end):
        idx = tl.multiple_of(aligned_start + t * block_n + tl.arange(0, block_n), 4)
        u = tl.load(row_u + idx, mask=idx < k_blocks, other=0)
        in_b = (idx >= b_start) & (idx < b_end)
        keep = in_b & ((u >> top_shift) >= win_u32)
        cnt = tl.sum(keep.to(tl.int32), axis=0)
        if cnt > 0:
            base = tl.atomic_add(cursor_ptr, cnt)
            slot = base + tl.cumsum(keep.to(tl.int32), axis=0) - 1
            tl.store(out_u + slot, u, mask=keep & (slot < cand_cap))
            tl.store(out_ids + slot, idx.to(tl.int32), mask=keep & (slot < cand_cap))


@triton.jit
def sparse_indexer_radix_finalize_kernel(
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
    q_chunk,
    k_blocks,
    top_k,
    cand_cap,
    block_tokens,
    window_left,
    eff_right,
    has_q_offsets: tl.constexpr,
    has_num_key_blocks: tl.constexpr,
    store_open_tail: tl.constexpr,
    hist_bits: tl.constexpr,
    block_n: tl.constexpr,
    reg_cap: tl.constexpr,
    top_k_pad: tl.constexpr,
    clear_hist: tl.constexpr = True,
    use_pdl: tl.constexpr = False,
):
    """Stage 3 of parallel 2-pass radix: resolve low bits, deterministic ties, ascending IDs."""
    num_bins: tl.constexpr = 1 << hist_bits
    zero_bin: tl.constexpr = 1 << (hist_bits - 1)

    row = tl.program_id(0)
    pid_b = row // q_chunk
    q_local = row % q_chunk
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
        k_blocks,
        block_tokens,
        window_left,
        eff_right,
        has_q_offsets=has_q_offsets,
        has_num_key_blocks=has_num_key_blocks,
    )

    c_off = b_i64 * stride_cb + q_glob_i64 * stride_cq
    if store_open_tail:
        t_start, t_len = _row_open_tail(
            p_q, avail, complete_blocks, block_tokens, window_left, eff_right
        )
        tl.store(out_tail_starts_ptr + c_off, t_start)
        tl.store(out_tail_lens_ptr + c_off, t_len)

    row_out = out_ids_ptr + b_i64 * stride_ob + q_glob_i64 * stride_oq
    b_start = b_start_i64.to(tl.int32)
    b_end = b_end_i64.to(tl.int32)
    visible = visible_i64.to(tl.int32)

    if visible <= top_k:
        tl.store(out_counts_ptr + c_off, visible)
        _emit_short_row(row_out, b_start, visible, top_k, block_n=block_n)
        return

    tl.store(out_counts_ptr + c_off, top_k)

    row_h = hist_ptr + row.to(tl.int64) * stride_hist_row
    bins = tl.arange(0, num_bins)
    hist = tl.load(row_h + bins)
    zero_cnt = tl.load(row_h + num_bins)

    win_bin, n_greater, win_count = _select_histogram_bin(
        hist, top_k, num_bins=num_bins, total=visible
    )
    n_cands = n_greater + win_count

    # Wait for filter to finish writing cand_u / cand_ids (and stop reading hist_buf).
    gdc_wait(use_pdl)
    if clear_hist:
        # Clear per-row histogram + metadata in place so subsequent Q chunks need no zero_() launch.
        _zero_hist_row(row_h, num_bins=num_bins)

    if n_cands <= cand_cap:
        row_cu = cand_u_ptr + row.to(tl.int64) * stride_cand_row
        row_ci = cand_ids_ptr + row.to(tl.int64) * stride_cand_row

        if n_cands == top_k:
            # Exact boundary on top HIST_BITS: sort all compacted IDs ascending directly.
            s_offs = tl.arange(0, top_k_pad)
            s_mask = s_offs < top_k
            picked = tl.load(row_ci + s_offs, mask=s_mask, other=0x7FFFFFFF)
            tl.store(row_out + s_offs, tl.sort(picked), mask=s_mask)
            return

        if n_cands <= reg_cap:
            # Fast single-load in-register path (0 memory loads during tail-bit / tie-break passes).
            c_offs = tl.arange(0, reg_cap)
            c_mask = c_offs < n_cands
            u_c = tl.load(row_cu + c_offs, mask=c_mask, other=0)
            threshold, tie_budget, done = _inreg_select_tail_bits(
                u_c, c_mask, top_k, win_bin, n_greater, win_count, hist_bits=hist_bits
            )
            if done != 0:
                take = c_mask & (u_c >= threshold)
                cid = tl.load(row_ci + c_offs, mask=take, other=0)
            else:
                cid = tl.load(row_ci + c_offs, mask=c_mask, other=0)
                is_eq = c_mask & (u_c == threshold)
                inv_id = (~cid).to(tl.uint32)
                inv_id_thresh, _, _ = _inreg_select_8bit(inv_id, is_eq, tie_budget)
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
                hist_bits=hist_bits,
                block_n=block_n,
            )
            inv_id_thresh = tl.zeros((), dtype=tl.uint32)
            if done == 0:
                inv_id_thresh = _radix_select_id_tiebreak(
                    row_cu, row_ci, n_cands, threshold, tie_budget, block_n=block_n
                )

            write_pos = 0
            for off in range(0, n_cands, block_n):
                if write_pos < top_k:
                    idx = off + tl.arange(0, block_n)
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
        s_offs = tl.arange(0, top_k_pad)
        s_mask = s_offs < top_k
        picked = tl.load(row_out + s_offs, mask=s_mask, other=0x7FFFFFFF)
        sorted_ids = tl.sort(picked)
        tl.store(row_out + s_offs, sorted_ids, mask=s_mask)
    else:
        # Overflow fallback: scan row_u directly in ascending k_idx order (handles massive ties).
        row_u = u_ptr + b_i64 * stride_ub + q_loc_i64 * stride_uq
        if (win_bin == zero_bin) & (zero_cnt == win_count):
            threshold = tl.full((), 0x80000000, dtype=tl.uint32)
            tie_budget = (top_k - n_greater).to(tl.int32)
            done = tl.zeros((), dtype=tl.int32)
        else:
            threshold, tie_budget, done = _radix_select_tail_bits(
                row_u,
                b_start,
                b_end,
                k_blocks,
                top_k,
                win_bin,
                n_greater,
                win_count,
                hist_bits=hist_bits,
                block_n=block_n,
            )
        _emit_ordered_topk(
            row_u,
            row_out,
            b_start,
            b_end,
            k_blocks,
            top_k,
            threshold,
            tie_budget,
            done,
            block_n=block_n,
        )
