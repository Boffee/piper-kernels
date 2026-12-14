"""Pure Triton JIT kernels for O(K) wave planning and 1-way transient scratch staging."""

# Triton JIT kernels use untyped pointer and constexpr signatures not modeled by static type stubs.
# pyright: reportArgumentType=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportOperatorIssue=false

from __future__ import annotations

import triton
import triton.language as tl

from .ewma import (
    _advance_ewma_inv_scale,
    _lookup_tier_for_host,
    _score_owned_tile,
)


@triton.jit
def _store_sorted_misses(miss_items_ptr, num_misses_ptr, s_e, uniq, q_offs, neg_one, in_cap):
    """Write sorted unique misses to ``[0, n_misses)`` and ``-1`` to ``[n_misses, miss_cap)``."""
    u_rk = tl.cumsum(uniq.to(tl.int32), axis=0) - 1
    n_misses = tl.sum(uniq.to(tl.int32), axis=0)
    tl.store(miss_items_ptr + u_rk, s_e, mask=uniq)
    tl.store(miss_items_ptr + q_offs, neg_one, mask=in_cap & (q_offs >= n_misses))
    tl.store(num_misses_ptr, n_misses)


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
    """Clear stale persistent scratch mappings in ``[buf_offset, buf_offset + buf_size)``.

    Masked stores perform zero global writes when ``scratch_items`` is already ``-1``.
    """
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
def slot_cache_plan_waves_kernel(
    requested_ids_ptr,
    item_to_slot_ptr,
    item_to_host_ptr,
    scratch_items_ptr,
    ewma_ptr,
    hit_count_ptr,
    step_ptr,
    ewma_state_ptr,
    seen_miss_ptr,
    miss_items_ptr,
    num_misses_ptr,
    num_requested,
    num_items,
    num_resident,
    num_scratch,
    num_host_slots,
    slot_base,
    miss_cap,
    decay,
    update_stats: tl.constexpr,
    do_decay: tl.constexpr,
    multi_tile: tl.constexpr,
    block_q: tl.constexpr,
    block_scan: tl.constexpr,
    cm: tl.constexpr,
):
    """Fused 1-launch O(K) EWMA wave planner: scratch clear + optional stats + miss compaction."""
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
            step_ptr, ewma_state_ptr, ewma_ptr, num_items, decay, do_decay, block_scan, cm
        )

    if num_requested <= 0:
        tl.store(num_misses_ptr, 0)
        return

    slot_base_i64 = tl.cast(slot_base, tl.int64)
    dev_end_i64 = slot_base_i64 + num_resident + num_scratch
    q_offs = tl.arange(0, block_q)
    neg_one = tl.full((block_q,), -1, dtype=tl.int32)
    seen_init = 0
    q_base = 0

    while q_base < num_requested:
        q_idx = q_base + q_offs
        in_q = q_idx < num_requested
        raw_e = tl.load(requested_ids_ptr + q_idx, mask=in_q, other=-1).to(tl.int64)
        valid = in_q & (raw_e >= 0) & (raw_e < num_items)
        e = tl.where(valid, raw_e, 0).to(tl.int32)
        cur_s = tl.load(item_to_slot_ptr + e, mask=valid, other=-1, cache_modifier=cm).to(tl.int64)

        is_dev = valid & (cur_s >= slot_base_i64) & (cur_s < dev_end_i64)
        is_absent = valid & (cur_s < 0)
        need_h = is_absent | (valid & (~is_dev) & update_stats)
        h_idx = tl.full((block_q,), -1, dtype=tl.int32)
        if tl.max(need_h.to(tl.int32), axis=0) != 0:
            h_idx = tl.load(item_to_host_ptr + e, mask=need_h, other=-1)
        h_valid = need_h & (h_idx >= 0) & (h_idx < num_host_slots)
        is_miss = is_absent & h_valid

        if not multi_tile:
            in_cap = q_offs < miss_cap
            if update_stats:
                s_e, is_end = _score_owned_tile(
                    e, is_dev | h_valid, q_offs, hit_count_ptr, ewma_ptr, inv_sc_f32, block_q, cm
                )
                if tl.max(is_miss.to(tl.int32), axis=0) == 0:
                    tl.store(miss_items_ptr + q_offs, neg_one, mask=in_cap)
                    tl.store(num_misses_ptr, 0)
                else:
                    # Every unique owned item with item_to_slot[e] < 0 has is_dev=False =>
                    # h_valid=True, so reusing _score_owned_tile's sorted unique lanes avoids a
                    # second tl.sort.
                    safe_u = tl.where(is_end, s_e, 0)
                    u_slot = tl.load(
                        item_to_slot_ptr + safe_u, mask=is_end, other=0, cache_modifier=cm
                    )
                    uniq = is_end & (u_slot < 0)
                    _store_sorted_misses(
                        miss_items_ptr, num_misses_ptr, s_e, uniq, q_offs, neg_one, in_cap
                    )
            elif tl.max(is_miss.to(tl.int32), axis=0) == 0:
                tl.store(miss_items_ptr + q_offs, neg_one, mask=in_cap)
                tl.store(num_misses_ptr, 0)
            else:
                sent_e = tl.cast(0x7FFFFFFF, tl.int32)
                s_e = tl.sort(tl.where(is_miss, e, sent_e))
                prev_e = tl.gather(s_e, tl.maximum(q_offs - 1, 0), axis=0)
                uniq = (s_e < sent_e) & ((q_offs == 0) | (s_e != prev_e))
                _store_sorted_misses(
                    miss_items_ptr, num_misses_ptr, s_e, uniq, q_offs, neg_one, in_cap
                )
            q_base = num_requested
        else:
            if update_stats:
                _score_owned_tile(
                    e, is_dev | h_valid, q_offs, hit_count_ptr, ewma_ptr, inv_sc_f32, block_q, cm
                )

            if tl.max(is_miss.to(tl.int32), axis=0) != 0:
                if seen_init == 0:
                    zero_u8 = tl.zeros((block_q,), dtype=tl.uint8)
                    z_base = 0
                    while z_base < num_items:
                        z_idx = z_base + q_offs
                        tl.store(
                            seen_miss_ptr + z_idx,
                            zero_u8,
                            mask=z_idx < num_items,
                            cache_modifier=cm,
                        )
                        z_base += block_q
                    tl.debug_barrier()
                    seen_init = 1
                tl.store(seen_miss_ptr + e, tl.cast(1, tl.uint8), mask=is_miss, cache_modifier=cm)
            tl.debug_barrier()
            q_base += block_q

    if not multi_tile:
        return

    n_misses = 0
    if seen_init != 0:
        base = 0
        while base < num_items:
            idx = base + q_offs
            in_i = idx < num_items
            flag = tl.load(seen_miss_ptr + idx, mask=in_i, other=0, cache_modifier=cm)
            hit = in_i & (flag != 0)
            n_hit = tl.sum(hit.to(tl.int32), axis=0)
            if n_hit > 0:
                rk = n_misses + tl.cumsum(hit.to(tl.int32), axis=0) - 1
                tl.store(miss_items_ptr + rk, idx.to(tl.int32), mask=hit)
                n_misses += n_hit
            base += block_q

    p_base = n_misses
    while p_base < miss_cap:
        p_idx = p_base + q_offs
        tl.store(miss_items_ptr + p_idx, neg_one, mask=p_idx < miss_cap)
        p_base += block_q
    tl.store(num_misses_ptr, n_misses)


@triton.jit
def slot_cache_stage_wave_plan_kernel(
    miss_items_ptr,
    num_misses_ptr,
    item_to_slot_ptr,
    item_to_host_ptr,
    scratch_items_ptr,
    tier_table_ptr,
    wave_to_slot_ptr,
    copy_host_ids_ptr,
    copy_dev_slots_ptr,
    copy_tier_ids_ptr,
    num_copies_ptr,
    num_items,
    miss_cap,
    num_resident,
    buf_offset,
    buf_size,
    num_host_slots,
    slot_base,
    wave_idx,
    num_tiers,
    multi_tier: tl.constexpr,
    block: tl.constexpr,
    cm: tl.constexpr = "",
):
    """Plan one transient 1-way scratch wave and emit a wave-only ``wave_to_slot`` mapping."""
    offs = tl.arange(0, block)
    neg_one = tl.full((block,), -1, dtype=tl.int32)

    base = 0
    while base < num_items:
        idx = base + offs
        tl.store(wave_to_slot_ptr + idx, neg_one, mask=idx < num_items, cache_modifier=cm)
        base += block

    raw_total = tl.load(num_misses_ptr).to(tl.int64)
    max_misses_i64 = tl.minimum(tl.cast(miss_cap, tl.int64), tl.cast(num_items, tl.int64))
    total_i64 = tl.minimum(tl.maximum(raw_total, 0), max_misses_i64)
    safe_wave = tl.minimum(tl.maximum(tl.cast(wave_idx, tl.int64), 0), total_i64 + 1)
    start_i64 = safe_wave * tl.cast(buf_size, tl.int64)
    remaining = total_i64 - start_i64
    if remaining <= 0:
        tl.store(num_copies_ptr, 0)
        return

    # Defensive clear of any stale persistent scratch mappings in the active scratch slice
    # [buf_offset, buf_offset + buf_size) without touching the other ping-pong half.
    # When scratch_items is already -1, masked stores perform zero writes to item_to_slot/scratch.
    _clear_scratch_range(
        item_to_slot_ptr,
        scratch_items_ptr,
        num_items,
        slot_base,
        num_resident,
        buf_offset,
        buf_size,
        block,
        cm,
    )

    # Wave scratch is transient: staged items are exposed solely via wave_to_slot so
    # cache.item_to_slot stays read-only across waves (safe for Wave 0 || Stage 0 overlap).
    count = tl.minimum(remaining, tl.cast(buf_size, tl.int64)).to(tl.int32)
    total_copies = 0
    j = 0
    while j < count:
        e = tl.load(miss_items_ptr + start_i64 + j)
        if (e >= 0) & (e < num_items):
            h_idx = tl.load(item_to_host_ptr + e)
            cur_s = tl.load(item_to_slot_ptr + e, cache_modifier=cm)
            cur_w = tl.load(wave_to_slot_ptr + e, cache_modifier=cm)
            if (h_idx >= 0) & (h_idx < num_host_slots) & (cur_s < 0) & (cur_w < 0):
                local_s = num_resident + buf_offset + total_copies
                global_s = slot_base + local_s
                tl.store(wave_to_slot_ptr + e, global_s, cache_modifier=cm)
                tl.store(copy_host_ids_ptr + total_copies, h_idx)
                tl.store(copy_dev_slots_ptr + total_copies, local_s)
                if multi_tier:
                    t_id, _, _ = _lookup_tier_for_host(h_idx, tier_table_ptr, num_tiers)
                    tl.store(copy_tier_ids_ptr + total_copies, t_id)
                total_copies += 1
        tl.debug_barrier()
        j += 1

    tl.store(num_copies_ptr, total_copies)
