"""Pure Triton JIT host-less ``SlotDirectory`` fetch, wave-plan, and wave-map kernels."""

# Triton JIT kernels use untyped pointer and constexpr signatures not modeled by static type stubs.
# pyright: reportArgumentType=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportOperatorIssue=false

from __future__ import annotations

import triton
import triton.language as tl

from piper_kernels._triton.primitives import gdc_launch_dependents, gdc_wait

from ..contracts import EWMA_META_LEN, EWMA_RENORM_THRESH, EWMA_SAMPLE_K

_META_LEN = tl.constexpr(EWMA_META_LEN)
_RENORM_THRESH = tl.constexpr(EWMA_RENORM_THRESH)
_SAMPLE_K = tl.constexpr(EWMA_SAMPLE_K)


@triton.jit
def _pack_min_slot_key(ew_f32, occ_i32, slot_i32, avail_mask):
    """Pack ``(score, slot)`` into a sortable ``int64`` key (empty < 0.0 < +inf < sentinel)."""
    ew_bits = tl.where(ew_f32 == 0.0, 0, ew_f32.to(tl.int32, bitcast=True))
    key_hi = tl.where(occ_i32 < 0, 0, ew_bits + 1).to(tl.int64)
    valid_key = (key_hi << 32) | (slot_i32.to(tl.int64) & 0xFFFFFFFF)
    sentinel = (tl.cast(0x7FFFFFFF, tl.int64) << 32) | tl.cast(0x7FFFFFFF, tl.int64)
    return tl.where(avail_mask, valid_key, sentinel)


@triton.jit
def _unpack_min_key_score(packed_key):
    """Decode score from a key produced by ``_pack_min_slot_key``."""
    hi = (packed_key >> 32).to(tl.int32)
    is_empty = hi == 0
    f_bits = tl.where(is_empty, 0, hi - 1)
    return tl.where(is_empty, float("-inf"), f_bits.to(tl.float32, bitcast=True))


@triton.jit
def _pack_max_item_key(ew_f32, item_i32, valid_mask):
    """Pack ``(-ewma, item)`` into a sortable ``int64`` key (higher EWMA first, smaller ID tie)."""
    ew_bits = tl.where(ew_f32 == 0.0, 0, ew_f32.to(tl.int32, bitcast=True))
    inv_bits = (0x7FFFFFFF - ew_bits).to(tl.int64)
    sentinel = (tl.cast(0x7FFFFFFF, tl.int64) << 32) | tl.cast(0x7FFFFFFF, tl.int64)
    return tl.where(valid_mask, (inv_bits << 32) | (item_i32.to(tl.int64) & 0xFFFFFFFF), sentinel)


@triton.jit
def _find_min_unpinned_linear(
    slot_to_item_ptr,
    ewma_ptr,
    pin_ptr,
    pin_val,
    lo,
    hi,
    block: tl.constexpr,
    cm: tl.constexpr,
):
    """Exact linear min over unpinned slots in ``[lo, hi)`` (``pin[s] != pin_val``)."""
    sentinel = (tl.cast(0x7FFFFFFF, tl.int64) << 32) | tl.cast(0x7FFFFFFF, tl.int64)
    offs = tl.arange(0, block)
    best_k = sentinel
    s_base = lo
    while s_base < hi:
        s_idx = s_base + offs
        in_s = s_idx < hi
        ps = tl.load(pin_ptr + s_idx, mask=in_s, other=pin_val, cache_modifier=cm)
        avail = in_s & (ps != pin_val)
        occ = tl.load(slot_to_item_ptr + s_idx, mask=avail, other=-1, cache_modifier=cm)
        occ_valid = avail & (occ >= 0)
        ew = tl.load(
            ewma_ptr + tl.where(occ_valid, occ, 0), mask=occ_valid, other=0.0, cache_modifier=cm
        )
        best_k = tl.minimum(best_k, tl.min(_pack_min_slot_key(ew, occ, s_idx, avail), axis=0))
        s_base += block
    if best_k >= sentinel:
        return -1, float("inf")
    return (best_k & 0xFFFFFFFF).to(tl.int32), _unpack_min_key_score(best_k)


@triton.jit
def _find_victim_sampled(
    slot_to_item_ptr,
    ewma_ptr,
    pin_stamp_ptr,
    cur_step,
    res_lo,
    res_hi,
    empty_cursor,
    cand_ord,
    tier_id,
    block_scan: tl.constexpr,
    cm: tl.constexpr,
):
    """Select an unpinned resident victim in ``[res_lo, res_hi)`` in O(1) steady-state time."""
    best_v = -1
    best_v_score = float("inf")
    if res_lo >= res_hi:
        return best_v, best_v_score, empty_cursor

    # 1. Warmup empty-slot check (skipped in 1 compare once empty_cursor >= res_hi).
    if empty_cursor < res_hi:
        scan_offs = tl.arange(0, block_scan)
        s_base = tl.maximum(res_lo, empty_cursor)
        while (s_base < res_hi) & (best_v < 0):
            s_idx = s_base + scan_offs
            in_s = s_idx < res_hi
            occ = tl.load(slot_to_item_ptr + s_idx, mask=in_s, other=0, cache_modifier=cm)
            is_empty = in_s & (occ < 0)
            first_e = tl.min(tl.where(is_empty, s_idx, res_hi), axis=0)
            if first_e < res_hi:
                best_v = first_e
                best_v_score = float("-inf")
                if res_lo <= empty_cursor:
                    empty_cursor = first_e + 1
            s_base += block_scan
        if (best_v < 0) & (res_lo <= empty_cursor):
            empty_cursor = res_hi
        if best_v >= 0:
            return best_v, best_v_score, empty_cursor

    # 2. Steady-state O(1) power-of-32 deterministic sampling (exact when tier_len <= 32).
    tier_len = res_hi - res_lo
    lanes = tl.arange(0, _SAMPLE_K)
    if tier_len <= _SAMPLE_K:
        s_idx = res_lo + lanes
        in_s = lanes < tier_len
    else:
        c1 = tl.cast(0x9E3779B9, tl.int64).to(tl.uint32)
        c2 = tl.cast(0x85EBCA6B, tl.int64).to(tl.uint32)
        c3 = tl.cast(0xC2B2AE35, tl.int64).to(tl.uint32)
        seed_u = (
            (cur_step.to(tl.uint32) * c1)
            ^ (cand_ord.to(tl.uint32) * c2)
            ^ (tier_id.to(tl.uint32) * c3)
        )
        x = seed_u + lanes.to(tl.uint32) * c1
        x = x ^ (x >> 16)
        x = x * c2
        x = x ^ (x >> 13)
        x = x * c3
        x = x ^ (x >> 16)
        off = ((x.to(tl.uint64) * tier_len.to(tl.uint64)) >> 32).to(tl.int32)
        s_idx = res_lo + off
        in_s = lanes < _SAMPLE_K

    ps = tl.load(pin_stamp_ptr + s_idx, mask=in_s, other=cur_step, cache_modifier=cm)
    avail = in_s & (ps != cur_step)
    occ = tl.load(slot_to_item_ptr + s_idx, mask=avail, other=-1, cache_modifier=cm)
    occ_valid = avail & (occ >= 0)
    ew = tl.load(
        ewma_ptr + tl.where(occ_valid, occ, 0), mask=occ_valid, other=0.0, cache_modifier=cm
    )
    sentinel = (tl.cast(0x7FFFFFFF, tl.int64) << 32) | tl.cast(0x7FFFFFFF, tl.int64)
    best_k = tl.min(_pack_min_slot_key(ew, occ, s_idx, avail), axis=0)
    if best_k < sentinel:
        return (best_k & 0xFFFFFFFF).to(tl.int32), _unpack_min_key_score(best_k), empty_cursor

    # 3. Rare fallback when all 32 sampled slots were pinned in this step.
    if tier_len > _SAMPLE_K:
        fb_v, fb_sc = _find_min_unpinned_linear(
            slot_to_item_ptr, ewma_ptr, pin_stamp_ptr, cur_step, res_lo, res_hi, block_scan, cm
        )
        return fb_v, fb_sc, empty_cursor
    return -1, float("inf"), empty_cursor


@triton.jit
def _max_i32(a, b):
    return tl.maximum(a, b)


@triton.jit
def _advance_ewma_inv_scale(
    ewma_state_ptr,
    ewma_ptr,
    num_items,
    decay,
    do_decay: tl.constexpr,
    block_scan: tl.constexpr,
    cm: tl.constexpr,
):
    """Advance ``step`` (``ewma_state[0]``) and O(1) inverse-scale (``ewma_state[1]``)."""
    cur_step = tl.load(ewma_state_ptr, cache_modifier=cm) + 1
    tl.store(ewma_state_ptr, cur_step, cache_modifier=cm)
    raw_inv = tl.load(ewma_state_ptr + 1, cache_modifier=cm).to(tl.float64, bitcast=True)
    inv_prev = tl.where(raw_inv == 0.0, tl.cast(1.0, tl.float64), raw_inv)
    if do_decay:
        if inv_prev > _RENORM_THRESH * decay:
            scale_down = (decay / inv_prev).to(tl.float32)
            r_offs = tl.arange(0, block_scan)
            base = 0
            while base < num_items:
                idx = base + r_offs
                m = idx < num_items
                tl.store(
                    ewma_ptr + idx,
                    tl.load(ewma_ptr + idx, mask=m, other=0.0, cache_modifier=cm) * scale_down,
                    mask=m,
                    cache_modifier=cm,
                )
                base += block_scan
            inv_sc = tl.cast(1.0, tl.float64)
            tl.debug_barrier()
        else:
            inv_sc = inv_prev * (tl.cast(1.0, tl.float64) / decay)
    else:
        inv_sc = inv_prev
    tl.store(ewma_state_ptr + 1, inv_sc.to(tl.int64, bitcast=True), cache_modifier=cm)
    return cur_step, inv_sc.to(tl.float32)


@triton.jit
def _score_owned_tile(
    e,
    owned,
    q_offs,
    ewma_ptr,
    inv_sc_f32,
    block_q: tl.constexpr,
    cm: tl.constexpr,
):
    """Update inverse-scaled ``ewma`` for ``owned`` items in registers without races."""
    sent_e = tl.cast(0x7FFFFFFF, tl.int32)
    s_e = tl.sort(tl.where(owned, e, sent_e))
    prev_e = tl.gather(s_e, tl.maximum(q_offs - 1, 0), axis=0)
    next_e = tl.gather(s_e, tl.minimum(q_offs + 1, block_q - 1), axis=0)
    valid_s = s_e < sent_e
    is_start = valid_s & ((q_offs == 0) | (s_e != prev_e))
    is_end = valid_s & ((q_offs == (block_q - 1)) | (s_e != next_e))
    run_start = tl.associative_scan(tl.where(is_start, q_offs, -1), axis=0, combine_fn=_max_i32)
    run_cnt = q_offs - run_start + 1
    safe_e = tl.where(is_end, s_e, 0)
    old_ew = tl.load(ewma_ptr + safe_e, mask=is_end, other=0.0, cache_modifier=cm)
    tl.store(
        ewma_ptr + safe_e,
        old_ew + run_cnt.to(tl.float32) * inv_sc_f32,
        mask=is_end,
        cache_modifier=cm,
    )
    return s_e, is_end


@triton.jit
def _clear_scratch_range(
    item_to_slot_ptr,
    scratch_items_ptr,
    num_items,
    slot_base,
    num_resident,
    buf_offset,
    buf_size,
    block: tl.constexpr,
    cm: tl.constexpr,
):
    """Clear stale persistent scratch mappings in ``[buf_offset, buf_offset + buf_size)``."""
    offs = tl.arange(0, block)
    neg_one = tl.full((block,), -1, dtype=tl.int32)
    slot_base_i64 = tl.cast(slot_base, tl.int64)
    res_end_i64 = slot_base_i64 + num_resident
    j_base = 0
    while j_base < buf_size:
        j_idx = j_base + offs
        in_j = j_idx < buf_size
        scr_idx = buf_offset + j_idx
        prev = tl.load(scratch_items_ptr + scr_idx, mask=in_j, other=-1, cache_modifier=cm)
        valid_p = in_j & (prev >= 0) & (prev < num_items)
        safe_p = tl.where(valid_p, prev, 0)
        cur = tl.load(item_to_slot_ptr + safe_p, mask=valid_p, other=-1, cache_modifier=cm).to(
            tl.int64
        )
        clear_m = valid_p & (cur == (res_end_i64 + scr_idx.to(tl.int64)))
        tl.store(item_to_slot_ptr + safe_p, -1, mask=clear_m, cache_modifier=cm)
        tl.store(scratch_items_ptr + scr_idx, neg_one, mask=in_j & (prev != -1), cache_modifier=cm)
        j_base += block
    tl.debug_barrier()


@triton.jit
def _pad_neg_one(ptr, start, end, block: tl.constexpr):
    """Fill ``ptr[start:end]`` with ``-1`` (no-op when ``start >= end``)."""
    offs = tl.arange(0, block)
    neg_one = tl.full((block,), -1, dtype=tl.int32)
    p_base = start
    while p_base < end:
        p_idx = p_base + offs
        tl.store(ptr + p_idx, neg_one, mask=p_idx < end)
        p_base += block


@triton.jit
def _write_out_slots_subrange(
    ids_ptr,
    item_to_slot_ptr,
    out_slots_ptr,
    num_ids,
    item_offset,
    item_count,
    block: tl.constexpr,
    cm: tl.constexpr = "",
):
    """Map local ``ids_ptr[0..num_ids)`` within ``[0, item_count)`` to ``item_to_slot``."""
    offs = tl.arange(0, block)
    q_base = 0
    while q_base < num_ids:
        q_idx = q_base + offs
        in_q = q_idx < num_ids
        raw_e = tl.load(ids_ptr + q_idx, mask=in_q, other=-1).to(tl.int64)
        valid = in_q & (raw_e >= 0) & (raw_e < item_count)
        global_e = tl.where(valid, raw_e + item_offset, 0).to(tl.int32)
        slot = tl.load(item_to_slot_ptr + global_e, mask=valid, other=-1, cache_modifier=cm)
        tl.store(out_slots_ptr + q_idx, tl.where(valid, slot, -1), mask=in_q)
        q_base += block


@triton.jit
def slot_cache_directory_plan_fetch_kernel(  # noqa: C901 - fused host-less EWMA fetch planner kernel
    requested_ids_ptr,
    item_to_slot_ptr,
    slot_to_item_ptr,
    scratch_items_ptr,
    ewma_ptr,
    ewma_state_ptr,
    item_tier_ptr,
    tier_ranges_ptr,
    seen_miss_ptr,
    miss_buf_ptr,
    out_miss_items_ptr,
    out_dst_slots_ptr,
    out_evicted_items_ptr,
    out_num_misses_ptr,
    out_slots_ptr,
    num_requested,
    num_items,
    item_offset,
    item_count,
    num_resident,
    num_scratch,
    slot_base,
    max_promote,
    max_ops,
    max_plan,
    decay,
    hysteresis,
    num_tiers,
    do_decay: tl.constexpr,
    promote: tl.constexpr,
    has_item_tier: tl.constexpr,
    multi_tier: tl.constexpr,
    multi_tile: tl.constexpr,
    has_evict_out: tl.constexpr,
    block_q: tl.constexpr,
    block_scan: tl.constexpr,
    cm: tl.constexpr,
):
    """Fused O(K) host-less EWMA fetch planner writing VRAM plan tensors."""
    pin_stamp_ptr = ewma_state_ptr + _META_LEN

    # 1. Advance step and update O(1) global inverse-scale (rarely renormalizing when > 2^24).
    cur_step, inv_sc_f32 = _advance_ewma_inv_scale(
        ewma_state_ptr, ewma_ptr, num_items, decay, do_decay, block_scan, cm
    )

    if (num_requested <= 0) | (item_count <= 0):
        if num_requested > 0:
            _pad_neg_one(out_slots_ptr, 0, num_requested, block_q)
        _pad_neg_one(out_miss_items_ptr, 0, max_plan, block_q)
        _pad_neg_one(out_dst_slots_ptr, 0, max_plan, block_q)
        if has_evict_out:
            _pad_neg_one(out_evicted_items_ptr, 0, max_plan, block_q)
        tl.store(out_num_misses_ptr, 0)
        return

    can_promote = (
        1 if (promote and (num_resident > 0) and (max_promote > 0) and (max_ops > 0)) else 0
    )
    can_scratch = 1 if ((num_scratch > 0) and (max_ops > 0)) else 0
    q_offs = tl.arange(0, block_q)

    # 2. Vectorized scoring, speculative out_slots, active pinning, and unique miss compaction.
    # Scratch hits stay in-place and are pinned without being emitted into out_miss_items.
    num_misses = 0
    q_base = 0
    while q_base < num_requested:
        q_idx = q_base + q_offs
        in_q = q_idx < num_requested
        raw_e = tl.load(requested_ids_ptr + q_idx, mask=in_q, other=-1).to(tl.int64)
        valid = in_q & (raw_e >= 0) & (raw_e < item_count)
        e = tl.where(valid, raw_e + item_offset, 0).to(tl.int32)
        cur_s = tl.load(item_to_slot_ptr + e, mask=valid, other=-1, cache_modifier=cm).to(tl.int64)
        tl.store(out_slots_ptr + q_idx, tl.where(valid, cur_s.to(tl.int32), -1), mask=in_q)

        slot_base_i64 = tl.cast(slot_base, tl.int64)
        rel_s = cur_s - slot_base_i64
        is_dev = valid & (rel_s >= 0) & (rel_s < (num_resident + num_scratch))
        is_absent = valid & (cur_s < 0)

        if has_item_tier:
            t_val = tl.load(item_tier_ptr + e, mask=is_absent, other=-1)
            tier_ok = is_absent & (t_val >= 0) & (t_val < num_tiers)
        else:
            tier_ok = is_absent

        owned = is_dev | tier_ok
        _score_owned_tile(e, owned, q_offs, ewma_ptr, inv_sc_f32, block_q, cm)

        need_cand = tier_ok & ((can_promote != 0) | (can_scratch != 0))
        local_dev = tl.where(is_dev, rel_s.to(tl.int32), 0)

        if not multi_tile:
            if tl.max(need_cand.to(tl.int32), axis=0) != 0:
                tl.debug_barrier()
                tl.store(pin_stamp_ptr + local_dev, cur_step, mask=is_dev, cache_modifier=cm)
                ew_c = tl.load(ewma_ptr + e, mask=need_cand, other=0.0, cache_modifier=cm)
                sentinel_k = (tl.cast(0x7FFFFFFF, tl.int64) << 32) | tl.cast(0x7FFFFFFF, tl.int64)
                s_ck = tl.sort(_pack_max_item_key(ew_c, e, need_cand))
                sc_e = (s_ck & 0xFFFFFFFF).to(tl.int32)
                prev_ce = tl.gather(sc_e, tl.maximum(q_offs - 1, 0), axis=0)
                uniq_c = (s_ck < sentinel_k) & ((q_offs == 0) | (sc_e != prev_ce))
                u_rk = tl.cumsum(uniq_c.to(tl.int32), axis=0) - 1
                num_misses = tl.sum(uniq_c.to(tl.int32), axis=0)
                tl.store(miss_buf_ptr + u_rk, sc_e, mask=uniq_c, cache_modifier=cm)
                tl.debug_barrier()
            q_base = num_requested
        else:
            tl.store(pin_stamp_ptr + local_dev, cur_step, mask=is_dev, cache_modifier=cm)
            if tl.max(need_cand.to(tl.int32), axis=0) != 0:
                sent_e = tl.cast(0x7FFFFFFF, tl.int32)
                s_ce = tl.sort(tl.where(need_cand, e, sent_e))
                prev_ce = tl.gather(s_ce, tl.maximum(q_offs - 1, 0), axis=0)
                uniq_c = (s_ce < sent_e) & ((q_offs == 0) | (s_ce != prev_ce))
                seen_idx = tl.where(uniq_c, s_ce - item_offset, 0)
                if q_base > 0:
                    uniq_c = uniq_c & (
                        tl.load(seen_miss_ptr + seen_idx, mask=uniq_c, other=1, cache_modifier=cm)
                        == 0
                    )
                n_tc = tl.sum(uniq_c.to(tl.int32), axis=0)
                if n_tc > 0:
                    tl.store(
                        seen_miss_ptr + seen_idx,
                        tl.cast(1, tl.uint8),
                        mask=uniq_c,
                        cache_modifier=cm,
                    )
                    u_rk = tl.cumsum(uniq_c.to(tl.int32), axis=0) - 1
                    tl.store(miss_buf_ptr + num_misses + u_rk, s_ce, mask=uniq_c, cache_modifier=cm)
                    num_misses += n_tc
            tl.debug_barrier()
            q_base += block_q

    # Fast zero-miss exit: speculative out_slots is already final.
    if num_misses == 0:
        _pad_neg_one(out_miss_items_ptr, 0, max_plan, block_q)
        _pad_neg_one(out_dst_slots_ptr, 0, max_plan, block_q)
        if has_evict_out:
            _pad_neg_one(out_evicted_items_ptr, 0, max_plan, block_q)
        tl.store(out_num_misses_ptr, 0)
        return

    if multi_tile and (num_misses <= block_q):
        in_m = q_offs < num_misses
        m_e = tl.load(miss_buf_ptr + q_offs, mask=in_m, other=0, cache_modifier=cm)
        ew_m = tl.load(ewma_ptr + m_e, mask=in_m, other=0.0, cache_modifier=cm)
        s_mk = tl.sort(_pack_max_item_key(ew_m, m_e, in_m))
        tl.store(
            miss_buf_ptr + q_offs, (s_mk & 0xFFFFFFFF).to(tl.int32), mask=in_m, cache_modifier=cm
        )
        tl.debug_barrier()

    # 3. Promote highest-EWMA misses via O(1) sampled victims (free eviction) or spill to scratch.
    pre_sorted = (not multi_tile) or (num_misses <= block_q)
    empty_cursor_init = tl.load(ewma_state_ptr + 2, cache_modifier=cm).to(tl.int32)
    empty_cursor = empty_cursor_init
    total_copies = 0
    promotes_done = 0
    m_i = 0
    while (m_i < num_misses) & (total_copies < max_ops) & ((can_promote != 0) | (can_scratch != 0)):
        if pre_sorted:
            best_e = tl.load(miss_buf_ptr + m_i, cache_modifier=cm)
        else:
            best_ck = (tl.cast(0x7FFFFFFF, tl.int64) << 32) | tl.cast(0x7FFFFFFF, tl.int64)
            best_pos = -1
            m_base = 0
            while m_base < num_misses:
                m_idx = m_base + q_offs
                in_m = m_idx < num_misses
                ce = tl.load(miss_buf_ptr + m_idx, mask=in_m, other=-1, cache_modifier=cm)
                ce_ok = in_m & (ce >= 0)
                ew_ce = tl.load(
                    ewma_ptr + tl.where(ce_ok, ce, 0), mask=ce_ok, other=0.0, cache_modifier=cm
                )
                ck = _pack_max_item_key(ew_ce, ce, ce_ok)
                c_min = tl.min(ck, axis=0)
                if c_min < best_ck:
                    best_ck = c_min
                    best_pos = m_base + tl.min(tl.where(ck == c_min, q_offs, block_q), axis=0)
                m_base += block_q
            if best_pos >= 0:
                best_e = (best_ck & 0xFFFFFFFF).to(tl.int32)
                tl.store(miss_buf_ptr + best_pos, -1, cache_modifier=cm)
            else:
                best_e = -1

        if best_e < 0:
            m_i = num_misses
        else:
            best_e_score = tl.load(ewma_ptr + best_e, cache_modifier=cm)
            if multi_tier:
                t_id = tl.load(item_tier_ptr + best_e)
                res_lo = tl.load(tier_ranges_ptr + t_id)
                res_hi = tl.load(tier_ranges_ptr + num_tiers + t_id)
            else:
                t_id = 0
                res_lo = 0
                res_hi = num_resident
            promoted = 0

            if can_promote != 0:
                best_v, best_v_score, empty_cursor = _find_victim_sampled(
                    slot_to_item_ptr,
                    ewma_ptr,
                    pin_stamp_ptr,
                    cur_step,
                    res_lo,
                    res_hi,
                    empty_cursor,
                    m_i,
                    t_id,
                    block_scan,
                    cm,
                )
                if best_v >= 0:
                    occ_v = tl.load(slot_to_item_ptr + best_v, cache_modifier=cm)
                    if (occ_v < 0) | (best_e_score > (best_v_score * hysteresis)):
                        tl.store(pin_stamp_ptr + best_v, cur_step, cache_modifier=cm)
                        if occ_v >= 0:
                            tl.store(item_to_slot_ptr + occ_v, -1, cache_modifier=cm)
                        tl.store(slot_to_item_ptr + best_v, best_e, cache_modifier=cm)
                        tl.store(item_to_slot_ptr + best_e, slot_base + best_v, cache_modifier=cm)
                        tl.store(out_miss_items_ptr + total_copies, best_e)
                        tl.store(out_dst_slots_ptr + total_copies, best_v)
                        if has_evict_out:
                            tl.store(out_evicted_items_ptr + total_copies, occ_v)
                        total_copies += 1
                        promotes_done += 1
                        if promotes_done >= max_promote:
                            can_promote = 0
                        promoted = 1
                    elif not multi_tier:
                        can_promote = 0
                elif not multi_tier:
                    can_promote = 0

            if (promoted == 0) & (can_scratch != 0):
                best_scr, _ = _find_min_unpinned_linear(
                    scratch_items_ptr,
                    ewma_ptr,
                    pin_stamp_ptr + num_resident,
                    cur_step,
                    0,
                    num_scratch,
                    block_scan,
                    cm,
                )
                if best_scr >= 0:
                    occ_scr = tl.load(scratch_items_ptr + best_scr, cache_modifier=cm)
                    occ_valid = (occ_scr >= 0) & (occ_scr < num_items)
                    occ_cur = tl.load(
                        item_to_slot_ptr + tl.where(occ_valid, occ_scr, 0),
                        mask=occ_valid,
                        other=-1,
                        cache_modifier=cm,
                    )
                    if occ_valid & (
                        occ_cur.to(tl.int64)
                        == (tl.cast(slot_base, tl.int64) + num_resident + best_scr)
                    ):
                        tl.store(item_to_slot_ptr + occ_scr, -1, cache_modifier=cm)
                    local_s = num_resident + best_scr
                    tl.store(pin_stamp_ptr + local_s, cur_step, cache_modifier=cm)
                    tl.store(scratch_items_ptr + best_scr, best_e, cache_modifier=cm)
                    tl.store(item_to_slot_ptr + best_e, slot_base + local_s, cache_modifier=cm)
                    tl.store(out_miss_items_ptr + total_copies, best_e)
                    tl.store(out_dst_slots_ptr + total_copies, local_s)
                    if has_evict_out:
                        tl.store(out_evicted_items_ptr + total_copies, -1)
                    total_copies += 1
                else:
                    can_scratch = 0

            m_i += 1
        tl.debug_barrier()

    if empty_cursor != empty_cursor_init:
        tl.store(ewma_state_ptr + 2, empty_cursor.to(tl.int64), cache_modifier=cm)
    _pad_neg_one(out_miss_items_ptr, total_copies, max_plan, block_q)
    _pad_neg_one(out_dst_slots_ptr, total_copies, max_plan, block_q)
    if has_evict_out:
        _pad_neg_one(out_evicted_items_ptr, total_copies, max_plan, block_q)
    tl.store(out_num_misses_ptr, total_copies)
    tl.debug_barrier()

    # 4. Write final resolved global output slots.
    _write_out_slots_subrange(
        requested_ids_ptr,
        item_to_slot_ptr,
        out_slots_ptr,
        num_requested,
        item_offset,
        item_count,
        block_q,
        cm,
    )


@triton.jit
def slot_cache_directory_plan_waves_kernel(
    requested_ids_ptr,
    item_to_slot_ptr,
    scratch_items_ptr,
    ewma_ptr,
    ewma_state_ptr,
    item_tier_ptr,
    seen_miss_ptr,
    out_miss_items_ptr,
    out_num_misses_ptr,
    num_requested,
    num_items,
    item_offset,
    item_count,
    num_resident,
    num_scratch,
    slot_base,
    num_tiers,
    miss_cap,
    decay,
    update_stats: tl.constexpr,
    do_decay: tl.constexpr,
    has_item_tier: tl.constexpr,
    multi_tile: tl.constexpr,
    block_q: tl.constexpr,
    block_scan: tl.constexpr,
    cm: tl.constexpr,
    use_pdl: tl.constexpr = False,
):
    """Fused 1-launch O(K) host-less wave planner: scratch clear + optional stats + compaction."""
    if num_scratch > 0:
        _clear_scratch_range(
            item_to_slot_ptr,
            scratch_items_ptr,
            num_items,
            slot_base,
            num_resident,
            0,
            num_scratch,
            block_scan,
            cm,
        )

    inv_sc_f32 = tl.cast(1.0, tl.float32)
    if update_stats:
        _, inv_sc_f32 = _advance_ewma_inv_scale(
            ewma_state_ptr, ewma_ptr, num_items, decay, do_decay, block_scan, cm
        )

    if (num_requested <= 0) | (item_count <= 0):
        _pad_neg_one(out_miss_items_ptr, 0, miss_cap, block_q)
        tl.store(out_num_misses_ptr, 0)
        gdc_launch_dependents(use_pdl)
        return

    slot_base_i64 = tl.cast(slot_base, tl.int64)
    dev_end_i64 = slot_base_i64 + num_resident + num_scratch
    q_offs = tl.arange(0, block_q)
    seen_init = 0
    q_base = 0

    while q_base < num_requested:
        q_idx = q_base + q_offs
        in_q = q_idx < num_requested
        raw_e = tl.load(requested_ids_ptr + q_idx, mask=in_q, other=-1).to(tl.int64)
        valid = in_q & (raw_e >= 0) & (raw_e < item_count)
        e = tl.where(valid, raw_e + item_offset, 0).to(tl.int32)
        cur_s = tl.load(item_to_slot_ptr + e, mask=valid, other=-1, cache_modifier=cm).to(tl.int64)

        is_dev = valid & (cur_s >= slot_base_i64) & (cur_s < dev_end_i64)
        is_absent = valid & (cur_s < 0)
        if has_item_tier:
            t_val = tl.load(item_tier_ptr + e, mask=is_absent, other=-1)
            tier_ok = is_absent & (t_val >= 0) & (t_val < num_tiers)
        else:
            tier_ok = is_absent
        is_miss = tier_ok

        if not multi_tile:
            if update_stats:
                s_e, is_end = _score_owned_tile(
                    e, is_dev | tier_ok, q_offs, ewma_ptr, inv_sc_f32, block_q, cm
                )
                if tl.max(is_miss.to(tl.int32), axis=0) == 0:
                    _pad_neg_one(out_miss_items_ptr, 0, miss_cap, block_q)
                    tl.store(out_num_misses_ptr, 0)
                else:
                    safe_u = tl.where(is_end, s_e, 0)
                    u_slot = tl.load(
                        item_to_slot_ptr + safe_u, mask=is_end, other=0, cache_modifier=cm
                    )
                    uniq = is_end & (u_slot < 0)
                    u_rk = tl.cumsum(uniq.to(tl.int32), axis=0) - 1
                    n_misses = tl.sum(uniq.to(tl.int32), axis=0)
                    tl.store(out_miss_items_ptr + u_rk, s_e, mask=uniq)
                    _pad_neg_one(out_miss_items_ptr, n_misses, miss_cap, block_q)
                    tl.store(out_num_misses_ptr, n_misses)
            elif tl.max(is_miss.to(tl.int32), axis=0) == 0:
                _pad_neg_one(out_miss_items_ptr, 0, miss_cap, block_q)
                tl.store(out_num_misses_ptr, 0)
            else:
                sent_e = tl.cast(0x7FFFFFFF, tl.int32)
                s_e = tl.sort(tl.where(is_miss, e, sent_e))
                prev_e = tl.gather(s_e, tl.maximum(q_offs - 1, 0), axis=0)
                uniq = (s_e < sent_e) & ((q_offs == 0) | (s_e != prev_e))
                u_rk = tl.cumsum(uniq.to(tl.int32), axis=0) - 1
                n_misses = tl.sum(uniq.to(tl.int32), axis=0)
                tl.store(out_miss_items_ptr + u_rk, s_e, mask=uniq)
                _pad_neg_one(out_miss_items_ptr, n_misses, miss_cap, block_q)
                tl.store(out_num_misses_ptr, n_misses)
            q_base = num_requested
        else:
            if update_stats:
                _score_owned_tile(e, is_dev | tier_ok, q_offs, ewma_ptr, inv_sc_f32, block_q, cm)

            if tl.max(is_miss.to(tl.int32), axis=0) != 0:
                if seen_init == 0:
                    zero_u8 = tl.zeros((block_q,), dtype=tl.uint8)
                    z_base = 0
                    while z_base < item_count:
                        z_idx = z_base + q_offs
                        tl.store(
                            seen_miss_ptr + z_idx,
                            zero_u8,
                            mask=z_idx < item_count,
                            cache_modifier=cm,
                        )
                        z_base += block_q
                    tl.debug_barrier()
                    seen_init = 1
                local_e = tl.where(is_miss, raw_e, 0).to(tl.int32)
                tl.store(
                    seen_miss_ptr + local_e, tl.cast(1, tl.uint8), mask=is_miss, cache_modifier=cm
                )
            tl.debug_barrier()
            q_base += block_q

    if not multi_tile:
        gdc_launch_dependents(use_pdl)
        return

    n_misses = 0
    if seen_init != 0:
        base = 0
        while base < item_count:
            idx = base + q_offs
            in_i = idx < item_count
            flag = tl.load(seen_miss_ptr + idx, mask=in_i, other=0, cache_modifier=cm)
            hit = in_i & (flag != 0)
            n_hit = tl.sum(hit.to(tl.int32), axis=0)
            if n_hit > 0:
                rk = n_misses + tl.cumsum(hit.to(tl.int32), axis=0) - 1
                tl.store(out_miss_items_ptr + rk, (idx + item_offset).to(tl.int32), mask=hit)
                n_misses += n_hit
            base += block_q

    _pad_neg_one(out_miss_items_ptr, n_misses, miss_cap, block_q)
    tl.store(out_num_misses_ptr, n_misses)
    gdc_launch_dependents(use_pdl)


@triton.jit
def slot_cache_build_wave_map_kernel(
    miss_items_ptr,
    num_misses_ptr,
    wave_to_slot_ptr,
    num_items,
    miss_cap,
    num_resident,
    buf_offset,
    buf_size,
    slot_base,
    wave_idx,
    block: tl.constexpr,
    cm: tl.constexpr = "",
    use_pdl: tl.constexpr = False,
):
    """Build one transient wave-only ``wave_to_slot`` mapping without mutating ``item_to_slot``."""
    offs = tl.arange(0, block)
    neg_one = tl.full((block,), -1, dtype=tl.int32)

    base = 0
    while base < num_items:
        idx = base + offs
        tl.store(wave_to_slot_ptr + idx, neg_one, mask=idx < num_items, cache_modifier=cm)
        base += block

    gdc_wait(use_pdl)
    raw_total = tl.load(num_misses_ptr).to(tl.int64)
    max_misses_i64 = tl.minimum(tl.cast(miss_cap, tl.int64), tl.cast(num_items, tl.int64))
    total_i64 = tl.minimum(tl.maximum(raw_total, 0), max_misses_i64)
    safe_wave = tl.minimum(tl.maximum(tl.cast(wave_idx, tl.int64), 0), total_i64 + 1)
    start_i64 = safe_wave * tl.cast(buf_size, tl.int64)
    remaining = total_i64 - start_i64
    if remaining <= 0:
        return

    tl.debug_barrier()
    count = tl.minimum(remaining, tl.cast(buf_size, tl.int64)).to(tl.int32)
    wave_slot_base = slot_base + num_resident + buf_offset
    j = 0
    while j < count:
        e = tl.load(miss_items_ptr + start_i64 + j)
        if (e >= 0) & (e < num_items):
            tl.store(wave_to_slot_ptr + e, wave_slot_base + j, cache_modifier=cm)
        j += 1


__all__ = [
    "slot_cache_build_wave_map_kernel",
    "slot_cache_directory_plan_fetch_kernel",
    "slot_cache_directory_plan_waves_kernel",
]
