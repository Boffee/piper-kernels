"""Single-launch GPU Triton EWMA directory kernels for fetch and rebalance planning."""

# Triton JIT kernels use uppercase constexpr names and untyped pointer parameters.
# ruff: noqa: ANN001, ANN202, N803, PLR0912, PLR0913, PLR0915, PLR0917
# pyright: reportArgumentType=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportOperatorIssue=false

from __future__ import annotations

import torch
import triton
import triton.language as tl

from piper_kernels._triton.runtime import device_context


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
def _find_min_victim_slot(
    slot_to_item_ptr, ewma_ptr, pinned_slots_ptr, res_lo, res_hi, BLOCK: tl.constexpr
):
    """Return ``(best_slot, best_score)`` across unpinned slots in ``[res_lo, res_hi)``."""
    pos_inf = float("inf")
    neg_inf = float("-inf")
    offs = tl.arange(0, BLOCK)
    best_v = -1
    best_v_score = pos_inf
    s_base = res_lo
    while s_base < res_hi:
        s_idx = s_base + offs
        in_s = s_idx < res_hi
        avail = in_s & (tl.load(pinned_slots_ptr + s_idx, mask=in_s, other=1) == 0)
        occ = tl.load(slot_to_item_ptr + s_idx, mask=avail, other=-1)
        occ_valid = avail & (occ >= 0)
        occ_ew = tl.load(ewma_ptr + tl.where(occ_valid, occ, 0), mask=occ_valid, other=pos_inf)
        slot_sc = tl.where(avail & (occ < 0), neg_inf, tl.where(avail, occ_ew, pos_inf))
        chunk_min = tl.min(slot_sc, axis=0)
        chunk_arg = tl.argmin(slot_sc, axis=0, tie_break_left=True)
        if chunk_min < best_v_score:
            best_v_score = chunk_min
            best_v = s_base + chunk_arg
        s_base += BLOCK
    return best_v, best_v_score


@triton.jit
def _commit_promote_slot(
    best_e,
    h_idx,
    best_v,
    occ_v,
    total_copies,
    slot_base,
    item_to_slot_ptr,
    item_to_host_ptr,
    slot_to_item_ptr,
    pinned_slots_ptr,
    copy_host_ids_ptr,
    copy_dev_slots_ptr,
    copy_is_swap_ptr,
    IS_EXCLUSIVE: tl.constexpr,
):
    """Update directory tables for promoting ``best_e`` into ``best_v`` and record copy op."""
    tl.store(pinned_slots_ptr + best_v, 1)
    is_swap = 0
    if occ_v < 0:
        if IS_EXCLUSIVE:
            tl.store(item_to_host_ptr + best_e, -1)
    else:
        tl.store(item_to_slot_ptr + occ_v, -1)
        if IS_EXCLUSIVE:
            is_swap = 1
            tl.store(item_to_host_ptr + occ_v, h_idx)
            tl.store(item_to_host_ptr + best_e, -1)
    tl.store(slot_to_item_ptr + best_v, best_e)
    tl.store(item_to_slot_ptr + best_e, slot_base + best_v)
    tl.store(copy_host_ids_ptr + total_copies, h_idx)
    tl.store(copy_dev_slots_ptr + total_copies, best_v)
    tl.store(copy_is_swap_ptr + total_copies, is_swap)


@triton.jit
def _ewma_fetch_kernel(
    requested_ids_ptr,
    item_to_slot_ptr,
    item_to_host_ptr,
    slot_to_item_ptr,
    scratch_items_ptr,
    ewma_ptr,
    hit_count_ptr,
    step_ptr,
    tier_table_ptr,
    seen_miss_ptr,
    pinned_dev_ptr,
    miss_buf_ptr,
    copy_host_ids_ptr,
    copy_dev_slots_ptr,
    copy_is_swap_ptr,
    copy_tier_ids_ptr,
    num_copies_ptr,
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
    DO_DECAY: tl.constexpr,
    PROMOTE: tl.constexpr,
    IS_EXCLUSIVE: tl.constexpr,
    MULTI_TIER: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Fused single-warp EWMA fetch with persistent inclusive scratch and ``out_slots`` mapping."""
    offs = tl.arange(0, BLOCK)
    zeros_u8 = tl.zeros((BLOCK,), dtype=tl.uint8)
    num_dev = num_resident + num_scratch

    # 1. Advance step, decay EWMA, and zero per-step dedup/pinning scratchpads.
    tl.store(step_ptr, tl.load(step_ptr) + 1)
    base = 0
    while base < num_items:
        idx = base + offs
        m = idx < num_items
        tl.store(seen_miss_ptr + idx, zeros_u8, mask=m)
        if DO_DECAY:
            tl.store(ewma_ptr + idx, tl.load(ewma_ptr + idx, mask=m, other=0.0) * decay, mask=m)
        base += BLOCK
    d_base = 0
    while d_base < num_dev:
        d_idx = d_base + offs
        tl.store(pinned_dev_ptr + d_idx, zeros_u8, mask=d_idx < num_dev)
        d_base += BLOCK
    tl.debug_barrier()

    # 2. Score active items in this tier, pin resident/scratch hits, and collect unique candidates.
    can_promote = 1 if PROMOTE else 0
    if (num_resident <= 0) | (max_promote <= 0):
        can_promote = 0
    can_scratch = 1 if num_scratch > 0 else 0
    slot_base_i64 = tl.cast(slot_base, tl.int64)
    res_end_i64 = slot_base_i64 + num_resident
    scr_end_i64 = res_end_i64 + num_scratch
    num_misses = 0
    i = 0
    while i < num_requested:
        raw_e = tl.load(requested_ids_ptr + i).to(tl.int64)
        if (raw_e >= 0) & (raw_e < num_items):
            e = raw_e.to(tl.int32)
            cur_slot_i64 = tl.load(item_to_slot_ptr + e).to(tl.int64)
            is_dev = (cur_slot_i64 >= slot_base_i64) & (cur_slot_i64 < scr_end_i64)
            is_scr = (cur_slot_i64 >= res_end_i64) & (cur_slot_i64 < scr_end_i64)
            h_idx = tl.load(item_to_host_ptr + e)
            h_valid = (h_idx >= 0) & (h_idx < num_host_slots)
            if is_dev | h_valid:
                tl.store(hit_count_ptr + e, tl.load(hit_count_ptr + e) + 1)
                tl.store(ewma_ptr + e, tl.load(ewma_ptr + e) + 1.0)
                if is_dev:
                    tl.store(pinned_dev_ptr + (cur_slot_i64 - slot_base_i64).to(tl.int32), 1)
                need_cand = (
                    ((~is_dev) & ((can_promote != 0) | (can_scratch != 0)))
                    | (is_scr & (can_promote != 0))
                ) & h_valid
                if need_cand & (tl.load(seen_miss_ptr + e) == 0):
                    tl.store(seen_miss_ptr + e, 1)
                    tl.store(miss_buf_ptr + num_misses, e)
                    num_misses += 1
        tl.debug_barrier()
        i += 1

    # 3. Promote highest-EWMA candidates or place unpromoted host misses into inclusive scratch.
    total_copies = 0
    promotes_done = 0
    neg_inf = float("-inf")
    step_idx = 0
    while (step_idx < num_misses) & ((can_promote != 0) | (can_scratch != 0)):
        best_m_idx = -1
        best_e = -1
        best_e_score = neg_inf
        m = 0
        while m < num_misses:
            cand = tl.load(miss_buf_ptr + m)
            if cand >= 0:
                sc = tl.load(ewma_ptr + cand)
                if (sc > best_e_score) | ((sc == best_e_score) & ((best_e < 0) | (cand < best_e))):
                    best_e_score = sc
                    best_e = cand
                    best_m_idx = m
            m += 1

        if best_m_idx < 0:
            step_idx = num_misses
        else:
            tl.store(miss_buf_ptr + best_m_idx, -1)
            h_idx = tl.load(item_to_host_ptr + best_e)
            cur_e_slot_i64 = tl.load(item_to_slot_ptr + best_e).to(tl.int64)
            in_scratch = (cur_e_slot_i64 >= res_end_i64) & (cur_e_slot_i64 < scr_end_i64)
            if MULTI_TIER:
                t_id, res_lo, res_hi = _lookup_tier_for_host(h_idx, tier_table_ptr, num_tiers)
            else:
                t_id = 0
                res_lo = 0
                res_hi = num_resident
            promoted = 0

            if can_promote != 0:
                best_v, best_v_score = _find_min_victim_slot(
                    slot_to_item_ptr, ewma_ptr, pinned_dev_ptr, res_lo, res_hi, BLOCK
                )
                if best_v >= 0:
                    occ_v = tl.load(slot_to_item_ptr + best_v)
                    if (occ_v < 0) | (best_e_score > (best_v_score * hysteresis)):
                        if in_scratch:
                            old_scr_j = (cur_e_slot_i64 - res_end_i64).to(tl.int32)
                            tl.store(scratch_items_ptr + old_scr_j, -1)
                            tl.store(pinned_dev_ptr + num_resident + old_scr_j, 0)
                        _commit_promote_slot(
                            best_e,
                            h_idx,
                            best_v,
                            occ_v,
                            total_copies,
                            slot_base,
                            item_to_slot_ptr,
                            item_to_host_ptr,
                            slot_to_item_ptr,
                            pinned_dev_ptr,
                            copy_host_ids_ptr,
                            copy_dev_slots_ptr,
                            copy_is_swap_ptr,
                            IS_EXCLUSIVE,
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
                best_scr, _ = _find_min_victim_slot(
                    scratch_items_ptr,
                    ewma_ptr,
                    pinned_dev_ptr + num_resident,
                    0,
                    num_scratch,
                    BLOCK,
                )
                if best_scr >= 0:
                    occ_scr = tl.load(scratch_items_ptr + best_scr)
                    occ_valid = (occ_scr >= 0) & (occ_scr < num_items)
                    occ_cur = tl.load(
                        item_to_slot_ptr + tl.where(occ_valid, occ_scr, 0),
                        mask=occ_valid,
                        other=-1,
                    )
                    if occ_valid & (occ_cur.to(tl.int64) == (res_end_i64 + best_scr)):
                        tl.store(item_to_slot_ptr + occ_scr, -1)
                    local_s = num_resident + best_scr
                    tl.store(pinned_dev_ptr + local_s, 1)
                    tl.store(scratch_items_ptr + best_scr, best_e)
                    tl.store(item_to_slot_ptr + best_e, slot_base + local_s)
                    tl.store(copy_host_ids_ptr + total_copies, h_idx)
                    tl.store(copy_dev_slots_ptr + total_copies, local_s)
                    tl.store(copy_is_swap_ptr + total_copies, 0)
                    if MULTI_TIER:
                        tl.store(copy_tier_ids_ptr + total_copies, t_id)
                    total_copies += 1
                else:
                    can_scratch = 0

            step_idx += 1
        tl.debug_barrier()

    tl.store(num_copies_ptr, total_copies)
    tl.debug_barrier()

    # 4. Write resolved output slots.
    _write_out_slots(
        requested_ids_ptr, item_to_slot_ptr, out_slots_ptr, num_requested, num_items, BLOCK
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
        touched = tl.load(touched_items_ptr + n_idx, mask=in_n, other=1)
        cur_s_i64 = tl.load(item_to_slot_ptr + n_idx, mask=in_n, other=-1).to(tl.int64)
        is_res = (cur_s_i64 >= slot_base_i64) & (cur_s_i64 < res_end_i64)
        h_idx = tl.load(item_to_host_ptr + n_idx, mask=in_n, other=-1)
        elig = in_n & (touched == 0) & (~is_res) & (h_idx >= h_lo) & (h_idx < h_hi)
        ew = tl.load(ewma_ptr + n_idx, mask=elig, other=neg_inf)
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
    touched_items_ptr,
    touched_slots_ptr,
    copy_host_ids_ptr,
    copy_dev_slots_ptr,
    copy_is_swap_ptr,
    copy_tier_ids_ptr,
    num_copies_ptr,
    num_items,
    num_resident,
    num_scratch,
    num_host_slots,
    slot_base,
    max_swaps,
    hysteresis,
    num_tiers,
    IS_EXCLUSIVE: tl.constexpr,
    MULTI_TIER: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Fused single-warp EWMA rebalance: pair top offloaded vs. coldest victims per tier."""
    offs = tl.arange(0, BLOCK)
    zeros_u8 = tl.zeros((BLOCK,), dtype=tl.uint8)
    base = 0
    while base < num_items:
        idx = base + offs
        tl.store(touched_items_ptr + idx, zeros_u8, mask=idx < num_items)
        base += BLOCK
    s_base = 0
    while s_base < num_resident:
        s_idx = s_base + offs
        tl.store(touched_slots_ptr + s_idx, zeros_u8, mask=s_idx < num_resident)
        s_base += BLOCK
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
                t_v, t_v_score = _find_min_victim_slot(
                    slot_to_item_ptr, ewma_ptr, touched_slots_ptr, r_lo, r_hi, BLOCK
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
                    )
                    if t_e >= 0:
                        occ_tv = tl.load(slot_to_item_ptr + t_v)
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
            occ_v = tl.load(slot_to_item_ptr + best_v)
            h_idx = tl.load(item_to_host_ptr + best_e)
            cur_e_slot_i64 = tl.load(item_to_slot_ptr + best_e).to(tl.int64)
            if (cur_e_slot_i64 >= res_end_i64) & (cur_e_slot_i64 < scr_end_i64):
                tl.store(scratch_items_ptr + (cur_e_slot_i64 - res_end_i64).to(tl.int32), -1)
            tl.store(touched_items_ptr + best_e, 1)
            if occ_v >= 0:
                tl.store(touched_items_ptr + occ_v, 1)
            _commit_promote_slot(
                best_e,
                h_idx,
                best_v,
                occ_v,
                total_copies,
                slot_base,
                item_to_slot_ptr,
                item_to_host_ptr,
                slot_to_item_ptr,
                touched_slots_ptr,
                copy_host_ids_ptr,
                copy_dev_slots_ptr,
                copy_is_swap_ptr,
                IS_EXCLUSIVE,
            )
            if MULTI_TIER:
                tl.store(copy_tier_ids_ptr + total_copies, best_t)
            total_copies += 1
            k += 1
        tl.debug_barrier()

    tl.store(num_copies_ptr, total_copies)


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
    num_host_slots: int,
    slot_base: int,
    promote: bool,
    max_promote: int,
    decay: float,
    hysteresis: float,
    is_exclusive: bool,
    tier_table: torch.Tensor | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor,
    torch.Tensor,
    int,
]:
    """Run fused 1-launch GPU EWMA fetch planner and return copy plan + ``out_slots``."""
    dev = item_to_slot.device
    num_items = int(item_to_slot.shape[0])
    num_resident = int(slot_to_item.shape[0])
    num_scratch = int(scratch_items.shape[0])
    num_req = int(requested_ids_flat.shape[0])
    multi_tier = tier_table is not None
    num_tiers = int(tier_table.shape[1]) if tier_table is not None else 1

    eff_max_promote = min(num_req, max_promote) if (promote and num_resident > 0) else 0
    max_copies = min(num_req, eff_max_promote + num_scratch)

    seen_miss = torch.empty((max(1, num_items),), dtype=torch.uint8, device=dev)
    pinned_dev = torch.empty((max(1, num_resident + num_scratch),), dtype=torch.uint8, device=dev)
    miss_buf = torch.empty((max(1, num_req),), dtype=torch.int32, device=dev)
    copy_host_ids = torch.empty((max(1, max_copies),), dtype=torch.int32, device=dev)
    copy_dev_slots = torch.empty((max(1, max_copies),), dtype=torch.int32, device=dev)
    copy_is_swap = torch.empty((max(1, max_copies),), dtype=torch.uint8, device=dev)
    copy_tier_ids = (
        torch.empty((max(1, max_copies),), dtype=torch.int32, device=dev) if multi_tier else None
    )
    num_copies = torch.empty((1,), dtype=torch.int32, device=dev)
    out_slots = torch.empty((num_req,), dtype=torch.int32, device=dev)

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
            tier_table if tier_table is not None else num_copies,
            seen_miss,
            pinned_dev,
            miss_buf,
            copy_host_ids,
            copy_dev_slots,
            copy_is_swap,
            copy_tier_ids if copy_tier_ids is not None else num_copies,
            num_copies,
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
            DO_DECAY=decay != 1.0,
            PROMOTE=promote,
            IS_EXCLUSIVE=is_exclusive,
            MULTI_TIER=multi_tier,
            BLOCK=512,
            num_warps=1,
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor, int]:
    """Run fused 1-launch GPU EWMA rebalance planner and return copy plan + ``max_copies``."""
    dev = item_to_slot.device
    num_items = int(item_to_slot.shape[0])
    num_resident = int(slot_to_item.shape[0])
    num_scratch = int(scratch_items.shape[0])
    eff_max_swaps = min(num_resident, max_swaps)
    multi_tier = tier_table is not None
    num_tiers = int(tier_table.shape[1]) if tier_table is not None else 1

    touched_items = torch.empty((max(1, num_items),), dtype=torch.uint8, device=dev)
    touched_slots = torch.empty((max(1, num_resident),), dtype=torch.uint8, device=dev)
    copy_host_ids = torch.empty((max(1, eff_max_swaps),), dtype=torch.int32, device=dev)
    copy_dev_slots = torch.empty((max(1, eff_max_swaps),), dtype=torch.int32, device=dev)
    copy_is_swap = torch.empty((max(1, eff_max_swaps),), dtype=torch.uint8, device=dev)
    copy_tier_ids = (
        torch.empty((max(1, eff_max_swaps),), dtype=torch.int32, device=dev) if multi_tier else None
    )
    num_copies = torch.empty((1,), dtype=torch.int32, device=dev)

    with device_context(dev):
        _ewma_rebalance_kernel[(1,)](
            item_to_slot,
            item_to_host,
            slot_to_item,
            scratch_items,
            ewma,
            tier_table if tier_table is not None else num_copies,
            touched_items,
            touched_slots,
            copy_host_ids,
            copy_dev_slots,
            copy_is_swap,
            copy_tier_ids if copy_tier_ids is not None else num_copies,
            num_copies,
            num_items,
            num_resident,
            num_scratch,
            num_host_slots,
            slot_base,
            eff_max_swaps,
            float(hysteresis),
            num_tiers,
            IS_EXCLUSIVE=is_exclusive,
            MULTI_TIER=multi_tier,
            BLOCK=512,
            num_warps=1,
        )

    return copy_host_ids, copy_dev_slots, copy_is_swap, copy_tier_ids, num_copies, eff_max_swaps


__all__ = [
    "_lookup_tier_for_host",
    "_write_out_slots",
    "launch_ewma_fetch_plan",
    "launch_ewma_rebalance_plan",
]
