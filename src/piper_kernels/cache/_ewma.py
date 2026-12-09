"""Single-launch O(K) GPU Triton EWMA directory kernels for fetch and rebalance planning."""

# Triton JIT kernels use uppercase constexpr names and untyped pointer parameters.
# ruff: noqa: ANN001, ANN202, N803, PLR0912, PLR0913, PLR0915, PLR0917
# pyright: reportArgumentType=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportOperatorIssue=false

from __future__ import annotations

import torch
import triton
import triton.language as tl

from piper_kernels._triton.primitives import gdc_launch_dependents
from piper_kernels._triton.runtime import device_context
from piper_kernels._triton.targets import AcceleratorTarget

from ._validation import EWMA_META_LEN, EWMA_RENORM_THRESH, EWMA_SAMPLE_K

_META_LEN = tl.constexpr(EWMA_META_LEN)
_RENORM_THRESH = tl.constexpr(EWMA_RENORM_THRESH)
_SAMPLE_K = tl.constexpr(EWMA_SAMPLE_K)
_REBAL_BLOCK = 512
_REBAL_WARPS = 8


def _align16(n: int) -> int:
    return ((n + 15) // 16) * 16


def _device_ewma_caps(device: torch.device) -> tuple[bool, bool]:
    """Return ``(is_amd_hip, supports_pdl)`` for ``device``."""
    target = AcceleratorTarget.from_device(device)
    return target.is_amd_hip, target.supports_pdl


@triton.jit
def _write_out_slots(
    ids_ptr,
    item_to_slot_ptr,
    out_slots_ptr,
    num_ids,
    num_items,
    BLOCK: tl.constexpr,
    CM: tl.constexpr = "",
):
    """Map ``ids_ptr[0..num_ids)`` to ``item_to_slot`` (64-bit bounds check, ``-1`` if invalid)."""
    offs = tl.arange(0, BLOCK)
    q_base = 0
    while q_base < num_ids:
        q_idx = q_base + offs
        in_q = q_idx < num_ids
        raw_e = tl.load(ids_ptr + q_idx, mask=in_q, other=-1).to(tl.int64)
        valid = in_q & (raw_e >= 0) & (raw_e < num_items)
        e_i32 = tl.where(valid, raw_e, 0).to(tl.int32)
        slot = tl.load(item_to_slot_ptr + e_i32, mask=valid, other=-1, cache_modifier=CM)
        tl.store(out_slots_ptr + q_idx, tl.where(valid, slot, -1), mask=in_q)
        q_base += BLOCK


@triton.jit
def _lookup_tier_for_host(h_idx, tier_table_ptr, num_tiers):
    """Return ``(tier_id, res_lo, res_hi)`` for host slot ``h_idx`` from ``int32[4, T]`` table."""
    t = 0
    found = 0
    best_t = 0
    while (t < num_tiers) & (found == 0):
        if h_idx < tl.load(tier_table_ptr + num_tiers + t):
            best_t = t
            found = 1
        t += 1
    res_lo = tl.load(tier_table_ptr + 2 * num_tiers + best_t)
    res_hi = tl.load(tier_table_ptr + 3 * num_tiers + best_t)
    return best_t, res_lo, res_hi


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
    BLOCK: tl.constexpr,
    CM: tl.constexpr,
):
    """Exact linear min over unpinned slots in ``[lo, hi)`` (``pin[s] != pin_val``)."""
    sentinel = (tl.cast(0x7FFFFFFF, tl.int64) << 32) | tl.cast(0x7FFFFFFF, tl.int64)
    offs = tl.arange(0, BLOCK)
    best_k = sentinel
    s_base = lo
    while s_base < hi:
        s_idx = s_base + offs
        in_s = s_idx < hi
        ps = tl.load(pin_ptr + s_idx, mask=in_s, other=pin_val, cache_modifier=CM)
        avail = in_s & (ps != pin_val)
        occ = tl.load(slot_to_item_ptr + s_idx, mask=avail, other=-1, cache_modifier=CM)
        occ_valid = avail & (occ >= 0)
        ew = tl.load(
            ewma_ptr + tl.where(occ_valid, occ, 0), mask=occ_valid, other=0.0, cache_modifier=CM
        )
        best_k = tl.minimum(best_k, tl.min(_pack_min_slot_key(ew, occ, s_idx, avail), axis=0))
        s_base += BLOCK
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
    BLOCK_SCAN: tl.constexpr,
    CM: tl.constexpr,
):
    """Select an unpinned resident victim in ``[res_lo, res_hi)`` in O(1) steady-state time.

    Fills leftmost empty slots first while ``empty_cursor < res_hi``; once full, scans exact
    when ``res_hi - res_lo <= 32`` or draws 32 deterministic Murmur3-fmix32 candidates otherwise
    (falling back to a linear scan only if all 32 samples happen to be pinned in this step).
    """
    best_v = -1
    best_v_score = float("inf")
    if res_lo >= res_hi:
        return best_v, best_v_score, empty_cursor

    # 1. Warmup empty-slot check (skipped in 1 compare once empty_cursor >= res_hi).
    if empty_cursor < res_hi:
        scan_offs = tl.arange(0, BLOCK_SCAN)
        s_base = tl.maximum(res_lo, empty_cursor)
        while (s_base < res_hi) & (best_v < 0):
            s_idx = s_base + scan_offs
            in_s = s_idx < res_hi
            occ = tl.load(slot_to_item_ptr + s_idx, mask=in_s, other=0, cache_modifier=CM)
            is_empty = in_s & (occ < 0)
            first_e = tl.min(tl.where(is_empty, s_idx, res_hi), axis=0)
            if first_e < res_hi:
                best_v = first_e
                best_v_score = float("-inf")
                if res_lo <= empty_cursor:
                    empty_cursor = first_e + 1
            s_base += BLOCK_SCAN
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

    ps = tl.load(pin_stamp_ptr + s_idx, mask=in_s, other=cur_step, cache_modifier=CM)
    avail = in_s & (ps != cur_step)
    occ = tl.load(slot_to_item_ptr + s_idx, mask=avail, other=-1, cache_modifier=CM)
    occ_valid = avail & (occ >= 0)
    ew = tl.load(
        ewma_ptr + tl.where(occ_valid, occ, 0), mask=occ_valid, other=0.0, cache_modifier=CM
    )
    sentinel = (tl.cast(0x7FFFFFFF, tl.int64) << 32) | tl.cast(0x7FFFFFFF, tl.int64)
    best_k = tl.min(_pack_min_slot_key(ew, occ, s_idx, avail), axis=0)
    if best_k < sentinel:
        return (best_k & 0xFFFFFFFF).to(tl.int32), _unpack_min_key_score(best_k), empty_cursor

    # 3. Rare fallback when all 32 sampled slots were pinned in this step.
    if tier_len > _SAMPLE_K:
        fb_v, fb_sc = _find_min_unpinned_linear(
            slot_to_item_ptr, ewma_ptr, pin_stamp_ptr, cur_step, res_lo, res_hi, BLOCK_SCAN, CM
        )
        return fb_v, fb_sc, empty_cursor
    return -1, float("inf"), empty_cursor


@triton.jit
def _commit_promote_slot(
    best_e,
    h_idx,
    best_v,
    occ_v,
    total_copies,
    slot_base,
    pin_val,
    item_to_slot_ptr,
    item_to_host_ptr,
    slot_to_item_ptr,
    pin_slots_ptr,
    copy_host_ids_ptr,
    copy_dev_slots_ptr,
    copy_is_swap_ptr,
    IS_EXCLUSIVE: tl.constexpr,
    CM: tl.constexpr,
):
    """Update directory tables for promoting ``best_e`` into ``best_v`` and record copy op."""
    tl.store(pin_slots_ptr + best_v, pin_val, cache_modifier=CM)
    is_swap = 0
    if occ_v < 0:
        if IS_EXCLUSIVE:
            tl.store(item_to_host_ptr + best_e, -1)
    else:
        tl.store(item_to_slot_ptr + occ_v, -1, cache_modifier=CM)
        if IS_EXCLUSIVE:
            is_swap = 1
            tl.store(item_to_host_ptr + occ_v, h_idx)
            tl.store(item_to_host_ptr + best_e, -1)
    tl.store(slot_to_item_ptr + best_v, best_e, cache_modifier=CM)
    tl.store(item_to_slot_ptr + best_e, slot_base + best_v, cache_modifier=CM)
    tl.store(copy_host_ids_ptr + total_copies, h_idx)
    tl.store(copy_dev_slots_ptr + total_copies, best_v)
    if IS_EXCLUSIVE:
        tl.store(copy_is_swap_ptr + total_copies, is_swap)


@triton.jit
def _max_i32(a, b):
    return tl.maximum(a, b)


@triton.jit
def _advance_ewma_inv_scale(
    step_ptr,
    ewma_state_ptr,
    ewma_ptr,
    num_items,
    decay,
    DO_DECAY: tl.constexpr,
    BLOCK_SCAN: tl.constexpr,
    CM: tl.constexpr,
):
    """Advance ``step`` and O(1) inverse-scale in ``ewma_state[0]``; return ``(step, inv_f32)``."""
    cur_step = tl.load(step_ptr) + 1
    tl.store(step_ptr, cur_step)
    raw_inv = tl.load(ewma_state_ptr, cache_modifier=CM).to(tl.float64, bitcast=True)
    inv_prev = tl.where(raw_inv == 0.0, tl.cast(1.0, tl.float64), raw_inv)
    if DO_DECAY:
        if inv_prev > _RENORM_THRESH * decay:
            scale_down = (decay / inv_prev).to(tl.float32)
            r_offs = tl.arange(0, BLOCK_SCAN)
            base = 0
            while base < num_items:
                idx = base + r_offs
                m = idx < num_items
                tl.store(
                    ewma_ptr + idx,
                    tl.load(ewma_ptr + idx, mask=m, other=0.0, cache_modifier=CM) * scale_down,
                    mask=m,
                    cache_modifier=CM,
                )
                base += BLOCK_SCAN
            inv_sc = tl.cast(1.0, tl.float64)
            tl.debug_barrier()
        else:
            inv_sc = inv_prev * (tl.cast(1.0, tl.float64) / decay)
    else:
        inv_sc = inv_prev
    tl.store(ewma_state_ptr, inv_sc.to(tl.int64, bitcast=True), cache_modifier=CM)
    return cur_step, inv_sc.to(tl.float32)


@triton.jit
def _score_owned_tile(
    e,
    owned,
    q_offs,
    hit_count_ptr,
    ewma_ptr,
    inv_sc_f32,
    BLOCK_Q: tl.constexpr,
    CM: tl.constexpr,
):
    """Update ``hit_count`` and scaled ``ewma`` for ``owned`` items in registers without races."""
    sent_e = tl.cast(0x7FFFFFFF, tl.int32)
    s_e = tl.sort(tl.where(owned, e, sent_e))
    prev_e = tl.gather(s_e, tl.maximum(q_offs - 1, 0), axis=0)
    next_e = tl.gather(s_e, tl.minimum(q_offs + 1, BLOCK_Q - 1), axis=0)
    valid_s = s_e < sent_e
    is_start = valid_s & ((q_offs == 0) | (s_e != prev_e))
    is_end = valid_s & ((q_offs == (BLOCK_Q - 1)) | (s_e != next_e))
    run_start = tl.associative_scan(tl.where(is_start, q_offs, -1), axis=0, combine_fn=_max_i32)
    run_cnt = q_offs - run_start + 1
    safe_e = tl.where(is_end, s_e, 0)
    old_hc = tl.load(hit_count_ptr + safe_e, mask=is_end, other=0, cache_modifier=CM)
    tl.store(hit_count_ptr + safe_e, old_hc + run_cnt.to(tl.int64), mask=is_end, cache_modifier=CM)
    old_ew = tl.load(ewma_ptr + safe_e, mask=is_end, other=0.0, cache_modifier=CM)
    tl.store(
        ewma_ptr + safe_e,
        old_ew + run_cnt.to(tl.float32) * inv_sc_f32,
        mask=is_end,
        cache_modifier=CM,
    )
    return s_e, is_end


@triton.jit
def _ewma_fetch_kernel(  # noqa: C901 - fused EWMA slot-cache Triton kernel
    requested_ids_ptr,
    item_to_slot_ptr,
    item_to_host_ptr,
    slot_to_item_ptr,
    scratch_items_ptr,
    ewma_ptr,
    hit_count_ptr,
    step_ptr,
    ewma_state_ptr,
    tier_table_ptr,
    seen_miss_ptr,
    ws_ptr,
    copy_is_swap_ptr,
    out_slots_ptr,
    num_requested,
    num_items,
    num_resident,
    num_scratch,
    num_host_slots,
    slot_base,
    max_promote,
    decay,
    hysteresis,
    num_tiers,
    mc_stride,
    DO_DECAY: tl.constexpr,
    PROMOTE: tl.constexpr,
    IS_EXCLUSIVE: tl.constexpr,
    MULTI_TIER: tl.constexpr,
    MULTI_TILE: tl.constexpr,
    USE_PDL: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_SCAN: tl.constexpr,
    CM: tl.constexpr,
):
    """Fused O(K) EWMA fetch planner with global inverse-scale decay and power-of-32 sampling."""
    num_copies_ptr = ws_ptr
    copy_host_ids_ptr = ws_ptr + 16
    copy_dev_slots_ptr = copy_host_ids_ptr + mc_stride
    copy_tier_ids_ptr = copy_dev_slots_ptr + mc_stride
    miss_buf_ptr = copy_tier_ids_ptr + (mc_stride if MULTI_TIER else 0)
    pin_stamp_ptr = ewma_state_ptr + _META_LEN

    # 1. Advance step and update O(1) global inverse-scale (rarely renormalizing when > 2^24).
    cur_step, inv_sc_f32 = _advance_ewma_inv_scale(
        step_ptr, ewma_state_ptr, ewma_ptr, num_items, decay, DO_DECAY, BLOCK_SCAN, CM
    )

    can_promote = 1 if (PROMOTE and (num_resident > 0) and (max_promote > 0)) else 0
    can_scratch = 1 if num_scratch > 0 else 0
    slot_base_i64 = tl.cast(slot_base, tl.int64)
    res_end_i64 = slot_base_i64 + num_resident
    scr_end_i64 = res_end_i64 + num_scratch
    sentinel_k = (tl.cast(0x7FFFFFFF, tl.int64) << 32) | tl.cast(0x7FFFFFFF, tl.int64)
    q_offs = tl.arange(0, BLOCK_Q)

    # 2. Vectorized scoring, speculative out_slots, active pinning, and unique candidate compaction.
    num_misses = 0
    q_base = 0
    while q_base < num_requested:
        q_idx = q_base + q_offs
        in_q = q_idx < num_requested
        raw_e = tl.load(requested_ids_ptr + q_idx, mask=in_q, other=-1).to(tl.int64)
        valid = in_q & (raw_e >= 0) & (raw_e < num_items)
        e = tl.where(valid, raw_e, 0).to(tl.int32)
        cur_s = tl.load(item_to_slot_ptr + e, mask=valid, other=-1, cache_modifier=CM).to(tl.int64)
        tl.store(out_slots_ptr + q_idx, tl.where(valid, cur_s.to(tl.int32), -1), mask=in_q)

        is_res = valid & (cur_s >= slot_base_i64) & (cur_s < res_end_i64)
        is_scr = valid & (cur_s >= res_end_i64) & (cur_s < scr_end_i64)
        is_dev = is_res | is_scr

        need_h = valid & ((~is_dev) | (is_scr & PROMOTE))
        h_idx = tl.full((BLOCK_Q,), -1, dtype=tl.int32)
        if tl.max(need_h.to(tl.int32), axis=0) != 0:
            h_idx = tl.load(item_to_host_ptr + e, mask=need_h, other=-1)
        h_valid = need_h & (h_idx >= 0) & (h_idx < num_host_slots)
        owned = is_dev | h_valid

        _score_owned_tile(e, owned, q_offs, hit_count_ptr, ewma_ptr, inv_sc_f32, BLOCK_Q, CM)

        need_cand = h_valid & (
            ((~is_dev) & ((can_promote != 0) | (can_scratch != 0))) | (is_scr & (can_promote != 0))
        )
        local_dev = tl.where(is_dev, (cur_s - slot_base_i64).to(tl.int32), 0)

        if not MULTI_TILE:
            if tl.max(need_cand.to(tl.int32), axis=0) != 0:
                tl.debug_barrier()
                tl.store(pin_stamp_ptr + local_dev, cur_step, mask=is_dev, cache_modifier=CM)
                ew_c = tl.load(ewma_ptr + e, mask=need_cand, other=0.0, cache_modifier=CM)
                s_ck = tl.sort(_pack_max_item_key(ew_c, e, need_cand))
                sc_e = (s_ck & 0xFFFFFFFF).to(tl.int32)
                prev_ce = tl.gather(sc_e, tl.maximum(q_offs - 1, 0), axis=0)
                uniq_c = (s_ck < sentinel_k) & ((q_offs == 0) | (sc_e != prev_ce))
                u_rk = tl.cumsum(uniq_c.to(tl.int32), axis=0) - 1
                num_misses = tl.sum(uniq_c.to(tl.int32), axis=0)
                tl.store(miss_buf_ptr + u_rk, sc_e, mask=uniq_c, cache_modifier=CM)
                tl.debug_barrier()
            q_base = num_requested
        else:
            tl.store(pin_stamp_ptr + local_dev, cur_step, mask=is_dev, cache_modifier=CM)
            if tl.max(need_cand.to(tl.int32), axis=0) != 0:
                sent_e = tl.cast(0x7FFFFFFF, tl.int32)
                s_ce = tl.sort(tl.where(need_cand, e, sent_e))
                prev_ce = tl.gather(s_ce, tl.maximum(q_offs - 1, 0), axis=0)
                uniq_c = (s_ce < sent_e) & ((q_offs == 0) | (s_ce != prev_ce))
                if q_base > 0:
                    uniq_c = uniq_c & (
                        tl.load(seen_miss_ptr + s_ce, mask=uniq_c, other=1, cache_modifier=CM) == 0
                    )
                n_tc = tl.sum(uniq_c.to(tl.int32), axis=0)
                if n_tc > 0:
                    tl.store(
                        seen_miss_ptr + s_ce, tl.cast(1, tl.uint8), mask=uniq_c, cache_modifier=CM
                    )
                    u_rk = tl.cumsum(uniq_c.to(tl.int32), axis=0) - 1
                    tl.store(miss_buf_ptr + num_misses + u_rk, s_ce, mask=uniq_c, cache_modifier=CM)
                    num_misses += n_tc
            tl.debug_barrier()
            q_base += BLOCK_Q

    # Fast zero-miss exit: speculative out_slots is already final!
    if num_misses == 0:
        tl.store(num_copies_ptr, 0)
        gdc_launch_dependents(USE_PDL)
        return

    if MULTI_TILE and (num_misses <= BLOCK_Q):
        in_m = q_offs < num_misses
        m_e = tl.load(miss_buf_ptr + q_offs, mask=in_m, other=0, cache_modifier=CM)
        ew_m = tl.load(ewma_ptr + m_e, mask=in_m, other=0.0, cache_modifier=CM)
        s_mk = tl.sort(_pack_max_item_key(ew_m, m_e, in_m))
        tl.store(
            miss_buf_ptr + q_offs, (s_mk & 0xFFFFFFFF).to(tl.int32), mask=in_m, cache_modifier=CM
        )
        tl.debug_barrier()

    # 3. Promote highest-EWMA candidates via O(1) sampled victims or spill into persistent scratch.
    pre_sorted = (not MULTI_TILE) or (num_misses <= BLOCK_Q)
    empty_cursor_init = tl.load(ewma_state_ptr + 1, cache_modifier=CM).to(tl.int32)
    empty_cursor = empty_cursor_init
    total_copies = 0
    promotes_done = 0
    m_i = 0
    while (m_i < num_misses) & ((can_promote != 0) | (can_scratch != 0)):
        if pre_sorted:
            best_e = tl.load(miss_buf_ptr + m_i, cache_modifier=CM)
        else:
            # Rare huge batch with >512 unique misses: chunked vectorized argmax over miss_buf.
            best_ck = sentinel_k
            best_pos = -1
            m_base = 0
            while m_base < num_misses:
                m_idx = m_base + q_offs
                in_m = m_idx < num_misses
                ce = tl.load(miss_buf_ptr + m_idx, mask=in_m, other=-1, cache_modifier=CM)
                ce_ok = in_m & (ce >= 0)
                ew_ce = tl.load(
                    ewma_ptr + tl.where(ce_ok, ce, 0), mask=ce_ok, other=0.0, cache_modifier=CM
                )
                ck = _pack_max_item_key(ew_ce, ce, ce_ok)
                c_min = tl.min(ck, axis=0)
                if c_min < best_ck:
                    best_ck = c_min
                    best_pos = m_base + tl.min(tl.where(ck == c_min, q_offs, BLOCK_Q), axis=0)
                m_base += BLOCK_Q
            if best_pos >= 0:
                best_e = (best_ck & 0xFFFFFFFF).to(tl.int32)
                tl.store(miss_buf_ptr + best_pos, -1, cache_modifier=CM)
            else:
                best_e = -1

        if best_e < 0:
            m_i = num_misses
        else:
            best_e_score = tl.load(ewma_ptr + best_e, cache_modifier=CM)
            best_h = tl.load(item_to_host_ptr + best_e)
            cur_e_slot_i64 = tl.load(item_to_slot_ptr + best_e, cache_modifier=CM).to(tl.int64)
            in_scratch = (cur_e_slot_i64 >= res_end_i64) & (cur_e_slot_i64 < scr_end_i64)
            if MULTI_TIER:
                t_id, res_lo, res_hi = _lookup_tier_for_host(best_h, tier_table_ptr, num_tiers)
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
                    BLOCK_SCAN,
                    CM,
                )
                if best_v >= 0:
                    occ_v = tl.load(slot_to_item_ptr + best_v, cache_modifier=CM)
                    if (occ_v < 0) | (best_e_score > (best_v_score * hysteresis)):
                        if in_scratch:
                            old_scr_j = (cur_e_slot_i64 - res_end_i64).to(tl.int32)
                            tl.store(scratch_items_ptr + old_scr_j, -1, cache_modifier=CM)
                            tl.store(pin_stamp_ptr + num_resident + old_scr_j, 0, cache_modifier=CM)
                        _commit_promote_slot(
                            best_e,
                            best_h,
                            best_v,
                            occ_v,
                            total_copies,
                            slot_base,
                            cur_step,
                            item_to_slot_ptr,
                            item_to_host_ptr,
                            slot_to_item_ptr,
                            pin_stamp_ptr,
                            copy_host_ids_ptr,
                            copy_dev_slots_ptr,
                            copy_is_swap_ptr,
                            IS_EXCLUSIVE,
                            CM,
                        )
                        if MULTI_TIER:
                            tl.store(copy_tier_ids_ptr + total_copies, t_id)
                        total_copies += 1
                        promotes_done += 1
                        if promotes_done >= max_promote:
                            can_promote = 0
                        promoted = 1
                    elif not MULTI_TIER:
                        can_promote = 0
                elif not MULTI_TIER:
                    can_promote = 0

            if (promoted == 0) & (~in_scratch) & (can_scratch != 0):
                best_scr, _ = _find_min_unpinned_linear(
                    scratch_items_ptr,
                    ewma_ptr,
                    pin_stamp_ptr + num_resident,
                    cur_step,
                    0,
                    num_scratch,
                    BLOCK_SCAN,
                    CM,
                )
                if best_scr >= 0:
                    occ_scr = tl.load(scratch_items_ptr + best_scr, cache_modifier=CM)
                    occ_valid = (occ_scr >= 0) & (occ_scr < num_items)
                    occ_cur = tl.load(
                        item_to_slot_ptr + tl.where(occ_valid, occ_scr, 0),
                        mask=occ_valid,
                        other=-1,
                        cache_modifier=CM,
                    )
                    if occ_valid & (occ_cur.to(tl.int64) == (res_end_i64 + best_scr)):
                        tl.store(item_to_slot_ptr + occ_scr, -1, cache_modifier=CM)
                    local_s = num_resident + best_scr
                    tl.store(pin_stamp_ptr + local_s, cur_step, cache_modifier=CM)
                    tl.store(scratch_items_ptr + best_scr, best_e, cache_modifier=CM)
                    tl.store(item_to_slot_ptr + best_e, slot_base + local_s, cache_modifier=CM)
                    tl.store(copy_host_ids_ptr + total_copies, best_h)
                    tl.store(copy_dev_slots_ptr + total_copies, local_s)
                    if IS_EXCLUSIVE:
                        tl.store(copy_is_swap_ptr + total_copies, tl.cast(0, tl.uint8))
                    if MULTI_TIER:
                        tl.store(copy_tier_ids_ptr + total_copies, t_id)
                    total_copies += 1
                else:
                    can_scratch = 0

            m_i += 1
        tl.debug_barrier()

    if empty_cursor != empty_cursor_init:
        tl.store(ewma_state_ptr + 1, empty_cursor.to(tl.int64), cache_modifier=CM)
    tl.store(num_copies_ptr, total_copies)
    gdc_launch_dependents(USE_PDL)
    tl.debug_barrier()

    # 4. Write final resolved output slots.
    _write_out_slots(
        requested_ids_ptr, item_to_slot_ptr, out_slots_ptr, num_requested, num_items, BLOCK_Q, CM
    )


@triton.jit
def _find_max_offloaded_in_range(
    item_to_slot_ptr,
    item_to_host_ptr,
    ewma_ptr,
    touched_items_ptr,
    num_items,
    slot_base_i64,
    res_end_i64,
    h_lo,
    h_hi,
    BLOCK: tl.constexpr,
    CM: tl.constexpr,
):
    """Return ``(best_item, best_score)`` across untouched offloaded items in ``[h_lo, h_hi)``."""
    neg_inf = float("-inf")
    offs = tl.arange(0, BLOCK)
    best_e = -1
    best_e_score = neg_inf
    n_base = 0
    while n_base < num_items:
        n_idx = n_base + offs
        in_n = n_idx < num_items
        touched = tl.load(touched_items_ptr + n_idx, mask=in_n, other=1, cache_modifier=CM)
        cur_s_i64 = tl.load(item_to_slot_ptr + n_idx, mask=in_n, other=-1, cache_modifier=CM).to(
            tl.int64
        )
        is_res = (cur_s_i64 >= slot_base_i64) & (cur_s_i64 < res_end_i64)
        h_idx = tl.load(item_to_host_ptr + n_idx, mask=in_n, other=-1)
        elig = in_n & (touched == 0) & (~is_res) & (h_idx >= h_lo) & (h_idx < h_hi)
        ew = tl.load(ewma_ptr + n_idx, mask=elig, other=neg_inf, cache_modifier=CM)
        cand_sc = tl.where(elig, ew, neg_inf)
        chunk_max = tl.max(cand_sc, axis=0)
        chunk_arg = tl.argmax(cand_sc, axis=0, tie_break_left=True)
        if chunk_max > best_e_score:
            best_e_score = chunk_max
            best_e = n_base + chunk_arg
        n_base += BLOCK
    return best_e, best_e_score


@triton.jit
def _ewma_rebalance_kernel(
    item_to_slot_ptr,
    item_to_host_ptr,
    slot_to_item_ptr,
    scratch_items_ptr,
    ewma_ptr,
    tier_table_ptr,
    touched_u8_ptr,
    ws_ptr,
    copy_is_swap_ptr,
    num_items,
    num_resident,
    num_scratch,
    num_host_slots,
    slot_base,
    max_swaps,
    hysteresis,
    num_tiers,
    mc_stride,
    IS_EXCLUSIVE: tl.constexpr,
    MULTI_TIER: tl.constexpr,
    USE_PDL: tl.constexpr,
    BLOCK: tl.constexpr,
    CM: tl.constexpr,
):
    """Fused multi-warp EWMA rebalance: pair top offloaded vs. coldest victims per tier."""
    num_copies_ptr = ws_ptr
    copy_host_ids_ptr = ws_ptr + 16
    copy_dev_slots_ptr = copy_host_ids_ptr + mc_stride
    copy_tier_ids_ptr = copy_dev_slots_ptr + mc_stride
    touched_items_ptr = touched_u8_ptr
    touched_slots_ptr = touched_u8_ptr + num_items

    offs = tl.arange(0, BLOCK)
    zeros_u8 = tl.zeros((BLOCK,), dtype=tl.uint8)
    total_touched = num_items + num_resident
    base = 0
    while base < total_touched:
        idx = base + offs
        tl.store(touched_u8_ptr + idx, zeros_u8, mask=idx < total_touched, cache_modifier=CM)
        base += BLOCK
    tl.debug_barrier()

    slot_base_i64 = tl.cast(slot_base, tl.int64)
    res_end_i64 = slot_base_i64 + num_resident
    scr_end_i64 = res_end_i64 + num_scratch
    neg_inf = float("-inf")
    total_copies = 0
    k = 0
    done = 1 if ((num_resident <= 0) | (max_swaps <= 0)) else 0

    while (k < max_swaps) & (done == 0):
        best_e = -1
        best_e_score = neg_inf
        best_v = -1
        best_t = 0

        t = 0
        t_limit = num_tiers if MULTI_TIER else 1
        while t < t_limit:
            h_lo = tl.load(tier_table_ptr + t) if MULTI_TIER else 0
            h_hi = tl.load(tier_table_ptr + num_tiers + t) if MULTI_TIER else num_host_slots
            r_lo = tl.load(tier_table_ptr + 2 * num_tiers + t) if MULTI_TIER else 0
            r_hi = tl.load(tier_table_ptr + 3 * num_tiers + t) if MULTI_TIER else num_resident
            if (h_lo < h_hi) & (r_lo < r_hi):
                t_v, t_v_score = _find_min_unpinned_linear(
                    slot_to_item_ptr,
                    ewma_ptr,
                    touched_slots_ptr,
                    tl.cast(1, tl.uint8),
                    r_lo,
                    r_hi,
                    BLOCK,
                    CM,
                )
                if t_v >= 0:
                    t_e, t_e_score = _find_max_offloaded_in_range(
                        item_to_slot_ptr,
                        item_to_host_ptr,
                        ewma_ptr,
                        touched_items_ptr,
                        num_items,
                        slot_base_i64,
                        res_end_i64,
                        h_lo,
                        h_hi,
                        BLOCK,
                        CM,
                    )
                    if t_e >= 0:
                        occ_tv = tl.load(slot_to_item_ptr + t_v, cache_modifier=CM)
                        passes = (occ_tv < 0) | (t_e_score > (t_v_score * hysteresis))
                        better = (t_e_score > best_e_score) | (
                            (t_e_score == best_e_score) & ((best_e < 0) | (t_e < best_e))
                        )
                        if passes & better:
                            best_e = t_e
                            best_e_score = t_e_score
                            best_v = t_v
                            best_t = t
            t += 1

        if best_e < 0:
            done = 1
        else:
            occ_v = tl.load(slot_to_item_ptr + best_v, cache_modifier=CM)
            h_idx = tl.load(item_to_host_ptr + best_e)
            cur_e_slot_i64 = tl.load(item_to_slot_ptr + best_e, cache_modifier=CM).to(tl.int64)
            if (cur_e_slot_i64 >= res_end_i64) & (cur_e_slot_i64 < scr_end_i64):
                tl.store(
                    scratch_items_ptr + (cur_e_slot_i64 - res_end_i64).to(tl.int32),
                    -1,
                    cache_modifier=CM,
                )
            tl.store(touched_items_ptr + best_e, tl.cast(1, tl.uint8), cache_modifier=CM)
            if occ_v >= 0:
                tl.store(touched_items_ptr + occ_v, tl.cast(1, tl.uint8), cache_modifier=CM)
            _commit_promote_slot(
                best_e,
                h_idx,
                best_v,
                occ_v,
                total_copies,
                slot_base,
                tl.cast(1, tl.uint8),
                item_to_slot_ptr,
                item_to_host_ptr,
                slot_to_item_ptr,
                touched_slots_ptr,
                copy_host_ids_ptr,
                copy_dev_slots_ptr,
                copy_is_swap_ptr,
                IS_EXCLUSIVE,
                CM,
            )
            if MULTI_TIER:
                tl.store(copy_tier_ids_ptr + total_copies, best_t)
            total_copies += 1
            k += 1
        tl.debug_barrier()

    tl.store(num_copies_ptr, total_copies)
    gdc_launch_dependents(USE_PDL)


def _alloc_copy_workspace(
    dev: torch.device,
    *,
    max_copies: int,
    multi_tier: bool,
    is_exclusive: bool,
    extra_i32: int = 0,
) -> tuple[torch.Tensor, torch.Tensor | None, int]:
    """Allocate packed int32 copy-plan workspace and optional uint8 swap flags."""
    mc_len = _align16(max(1, max_copies))
    n_mc_vecs = 3 if multi_tier else 2
    ws = torch.empty((16 + n_mc_vecs * mc_len + extra_i32,), dtype=torch.int32, device=dev)
    copy_is_swap = (
        torch.empty((max(1, max_copies),), dtype=torch.uint8, device=dev) if is_exclusive else None
    )
    return ws, copy_is_swap, mc_len


def _slice_copy_plan(
    ws: torch.Tensor, *, max_copies: int, mc_len: int, multi_tier: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Slice ``(copy_host_ids, copy_dev_slots, copy_tier_ids, num_copies)`` from ``ws``."""
    n_mc = max(1, max_copies)
    copy_host_ids = ws[16 : 16 + n_mc]
    copy_dev_slots = ws[16 + mc_len : 16 + mc_len + n_mc]
    copy_tier_ids = ws[16 + 2 * mc_len : 16 + 2 * mc_len + n_mc] if multi_tier else None
    return copy_host_ids, copy_dev_slots, copy_tier_ids, ws[:1]


def launch_ewma_fetch_plan(
    *,
    requested_ids_flat: torch.Tensor,
    item_to_slot: torch.Tensor,
    item_to_host: torch.Tensor,
    slot_to_item: torch.Tensor,
    scratch_items: torch.Tensor,
    ewma: torch.Tensor,
    hit_count: torch.Tensor,
    step: torch.Tensor,
    ewma_state: torch.Tensor,
    num_host_slots: int,
    slot_base: int,
    promote: bool,
    max_promote: int,
    decay: float,
    hysteresis: float,
    is_exclusive: bool,
    tier_table: torch.Tensor | None = None,
    use_pdl: bool = False,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor,
    torch.Tensor,
    int,
]:
    """Run fused 1-launch O(K) GPU EWMA fetch planner and return copy plan + ``out_slots``."""
    dev = item_to_slot.device
    num_items = int(item_to_slot.shape[0])
    num_resident = int(slot_to_item.shape[0])
    num_scratch = int(scratch_items.shape[0])
    num_req = int(requested_ids_flat.shape[0])
    multi_tier = tier_table is not None
    num_tiers = int(tier_table.shape[1]) if tier_table is not None else 1

    eff_max_promote = min(num_req, max_promote) if (promote and num_resident > 0) else 0
    max_copies = min(num_req, eff_max_promote + num_scratch)

    if num_req <= 16:
        block_q, block_scan, multi_tile, num_warps = 16, 64, False, 1
    elif num_req <= 64:
        block_q, block_scan, multi_tile, num_warps = 64, 64, False, 1
    elif num_req <= 512:
        block_q, block_scan, multi_tile, num_warps = 512, 512, False, 4
    else:
        block_q, block_scan, multi_tile, num_warps = 512, 512, True, 4

    ws, copy_is_swap, mc_len = _alloc_copy_workspace(
        dev,
        max_copies=max_copies,
        multi_tier=multi_tier,
        is_exclusive=is_exclusive,
        extra_i32=max(1, num_req),
    )
    seen_miss = (
        torch.zeros((max(1, num_items),), dtype=torch.uint8, device=dev) if multi_tile else ws
    )
    out_slots = torch.empty((num_req,), dtype=torch.int32, device=dev)

    is_amd_hip, dev_pdl = _device_ewma_caps(dev)
    cm = ".cg" if (is_amd_hip and num_warps > 1) else ""
    eff_pdl = bool(use_pdl and dev_pdl and max_copies > 0)
    pdl_opts: dict[str, object] = {"launch_pdl": True} if eff_pdl else {}

    with device_context(dev):
        _ewma_fetch_kernel[(1,)](
            requested_ids_flat,
            item_to_slot,
            item_to_host,
            slot_to_item,
            scratch_items,
            ewma,
            hit_count,
            step,
            ewma_state,
            tier_table if tier_table is not None else ws,
            seen_miss,
            ws,
            copy_is_swap if copy_is_swap is not None else ws,
            out_slots,
            num_req,
            num_items,
            num_resident,
            num_scratch,
            num_host_slots,
            slot_base,
            eff_max_promote,
            float(decay),
            float(hysteresis),
            num_tiers,
            mc_len,
            DO_DECAY=decay != 1.0,
            PROMOTE=promote,
            IS_EXCLUSIVE=is_exclusive,
            MULTI_TIER=multi_tier,
            MULTI_TILE=multi_tile,
            USE_PDL=eff_pdl,
            BLOCK_Q=block_q,
            BLOCK_SCAN=block_scan,
            CM=cm,
            num_warps=num_warps,
            **pdl_opts,
        )

    copy_host_ids, copy_dev_slots, copy_tier_ids, num_copies = _slice_copy_plan(
        ws, max_copies=max_copies, mc_len=mc_len, multi_tier=multi_tier
    )
    return (
        copy_host_ids,
        copy_dev_slots,
        copy_is_swap,
        copy_tier_ids,
        num_copies,
        out_slots,
        max_copies,
    )


def launch_ewma_rebalance_plan(
    *,
    item_to_slot: torch.Tensor,
    item_to_host: torch.Tensor,
    slot_to_item: torch.Tensor,
    scratch_items: torch.Tensor,
    ewma: torch.Tensor,
    num_host_slots: int,
    slot_base: int,
    max_swaps: int,
    hysteresis: float,
    is_exclusive: bool,
    tier_table: torch.Tensor | None = None,
    use_pdl: bool = False,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor,
    int,
]:
    """Run fused 1-launch GPU EWMA rebalance planner and return copy plan + ``max_copies``."""
    dev = item_to_slot.device
    num_items = int(item_to_slot.shape[0])
    num_resident = int(slot_to_item.shape[0])
    num_scratch = int(scratch_items.shape[0])
    eff_max_swaps = min(num_resident, max_swaps)
    multi_tier = tier_table is not None
    num_tiers = int(tier_table.shape[1]) if tier_table is not None else 1

    ws, copy_is_swap, mc_len = _alloc_copy_workspace(
        dev, max_copies=eff_max_swaps, multi_tier=multi_tier, is_exclusive=is_exclusive
    )
    touched_u8 = torch.empty((max(1, num_items + num_resident),), dtype=torch.uint8, device=dev)

    is_amd_hip, dev_pdl = _device_ewma_caps(dev)
    cm = ".cg" if is_amd_hip else ""
    eff_pdl = bool(use_pdl and dev_pdl and eff_max_swaps > 0)
    pdl_opts: dict[str, object] = {"launch_pdl": True} if eff_pdl else {}

    with device_context(dev):
        _ewma_rebalance_kernel[(1,)](
            item_to_slot,
            item_to_host,
            slot_to_item,
            scratch_items,
            ewma,
            tier_table if tier_table is not None else ws,
            touched_u8,
            ws,
            copy_is_swap if copy_is_swap is not None else ws,
            num_items,
            num_resident,
            num_scratch,
            num_host_slots,
            slot_base,
            eff_max_swaps,
            float(hysteresis),
            num_tiers,
            mc_len,
            IS_EXCLUSIVE=is_exclusive,
            MULTI_TIER=multi_tier,
            USE_PDL=eff_pdl,
            BLOCK=_REBAL_BLOCK,
            CM=cm,
            num_warps=_REBAL_WARPS,
            **pdl_opts,
        )

    copy_host_ids, copy_dev_slots, copy_tier_ids, num_copies = _slice_copy_plan(
        ws, max_copies=eff_max_swaps, mc_len=mc_len, multi_tier=multi_tier
    )
    return copy_host_ids, copy_dev_slots, copy_is_swap, copy_tier_ids, num_copies, eff_max_swaps


__all__ = [
    "_lookup_tier_for_host",
    "_write_out_slots",
    "launch_ewma_fetch_plan",
    "launch_ewma_rebalance_plan",
]
