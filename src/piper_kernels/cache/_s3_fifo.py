"""Single-launch O(K) GPU Triton S3-FIFO (Small/Main/Ghost) kernels for fetch and put."""

# Triton JIT kernels use uppercase constexpr names and untyped pointer parameters.
# ruff: noqa: ANN001, ANN202, N803, PLR0912, PLR0913, PLR0915, PLR0917, SIM102
# pyright: reportArgumentType=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportOperatorIssue=false

from __future__ import annotations

import torch
import triton
import triton.language as tl

from piper_kernels._triton.runtime import device_context

from ._ewma import _clear_scratch_slots, _write_out_slots
from ._validation import S3_FIFO_META_LEN, s3_fifo_ring_layout

_META_LEN = tl.constexpr(S3_FIFO_META_LEN)


@triton.jit
def _ring_push(val, state_ptr, ring_off, cap, meta_base):
    tail = tl.load(state_ptr + meta_base + 1)
    length = tl.load(state_ptr + meta_base + 2)
    tl.store(state_ptr + ring_off + tail, val)
    tail += 1
    if tail == cap:
        tail = 0
    tl.store(state_ptr + meta_base + 1, tail)
    tl.store(state_ptr + meta_base + 2, length + 1)


@triton.jit
def _ring_pop(state_ptr, ring_off, cap, meta_base):
    head = tl.load(state_ptr + meta_base)
    length = tl.load(state_ptr + meta_base + 2)
    val = tl.load(state_ptr + ring_off + head)
    head += 1
    if head == cap:
        head = 0
    tl.store(state_ptr + meta_base, head)
    tl.store(state_ptr + meta_base + 2, length - 1)
    return val


@triton.jit
def _ghost_push(item_e, state_ptr, num_items, ghost_off, ghost_cap, gpos_off):
    """Push ``item_e`` into Ghost ring ``G`` (evicting head if full) with exact O(1) lookup."""
    if ghost_cap > 0:
        old_pos = tl.load(state_ptr + gpos_off + item_e)
        if (old_pos >= 0) & (old_pos < ghost_cap):
            tl.store(state_ptr + ghost_off + old_pos, -1)
        if tl.load(state_ptr + 8) >= ghost_cap:
            g_head = tl.load(state_ptr + 6)
            ev_g = _ring_pop(state_ptr, ghost_off, ghost_cap, 6)
            if (ev_g >= 0) & (ev_g < num_items):
                if tl.load(state_ptr + gpos_off + ev_g) == g_head:
                    tl.store(state_ptr + gpos_off + ev_g, -1)
        g_tail = tl.load(state_ptr + 7)
        _ring_push(item_e, state_ptr, ghost_off, ghost_cap, 6)
        tl.store(state_ptr + gpos_off + item_e, g_tail)


@triton.jit
def _evict_main(cur_step, state_ptr, flags_ptr, stamp_ptr, main_off, main_cap):
    """Evict one unpinned slot from Main ring ``M`` (2-bit CLOCK); returns ``-1`` if all pinned."""
    victim = -1
    if main_cap > 0:
        m_len0 = tl.load(state_ptr + 5)
        pinned_run = 0
        steps = 0
        max_steps = 4 * m_len0
        while (victim < 0) & (pinned_run < m_len0) & (steps < max_steps):
            v = _ring_pop(state_ptr, main_off, main_cap, 3)
            if tl.load(stamp_ptr + v) == cur_step:
                _ring_push(v, state_ptr, main_off, main_cap, 3)
                pinned_run += 1
            else:
                pinned_run = 0
                f = tl.load(flags_ptr + v).to(tl.int32)
                if f > 0:
                    tl.store(flags_ptr + v, (f - 1).to(tl.uint8))
                    _ring_push(v, state_ptr, main_off, main_cap, 3)
                else:
                    victim = v
            steps += 1
    return victim


@triton.jit
def _evict_small(
    cur_step,
    main_all_pinned,
    state_ptr,
    flags_ptr,
    stamp_ptr,
    small_off,
    small_cap,
    main_off,
    main_cap,
):
    """Evict from Small ring ``S`` (promoting warm slots to ``M``); return ``(v, rec_g, m_pin)``."""
    victim = -1
    rec_ghost = 0
    if small_cap > 0:
        s_len0 = tl.load(state_ptr + 2)
        tried = 0
        while (victim < 0) & (tried < s_len0):
            v = _ring_pop(state_ptr, small_off, small_cap, 0)
            if tl.load(stamp_ptr + v) == cur_step:
                _ring_push(v, state_ptr, small_off, small_cap, 0)
                tried += 1
            elif tl.load(flags_ptr + v).to(tl.int32) == 0:
                victim = v
                rec_ghost = 1
            elif main_all_pinned != 0:
                _ring_push(v, state_ptr, small_off, small_cap, 0)
                tried += 1
            else:
                # Layout guarantees small_cap > 0 => main_cap > 0.
                mv = _evict_main(cur_step, state_ptr, flags_ptr, stamp_ptr, main_off, main_cap)
                if mv >= 0:
                    tl.store(flags_ptr + v, tl.cast(0, tl.uint8))
                    _ring_push(v, state_ptr, main_off, main_cap, 3)
                    victim = mv
                    rec_ghost = 0
                else:
                    main_all_pinned = 1
                    _ring_push(v, state_ptr, small_off, small_cap, 0)
                    tried += 1
    return victim, rec_ghost, main_all_pinned


@triton.jit
def _s3_admit_slot(
    want_main,
    cur_step,
    main_all_pinned,
    small_exhausted,
    state_ptr,
    flags_ptr,
    stamp_ptr,
    free_off,
    small_off,
    small_cap,
    main_off,
    main_cap,
):
    """Acquire one resident slot (warmup or S3-FIFO); returns ``(v, rec_g, m_pin, s_exh)``."""
    v = -1
    rec_ghost = 0
    free_top = tl.load(state_ptr + 9)
    if free_top > 0:
        free_top -= 1
        tl.store(state_ptr + 9, free_top)
        v = tl.load(state_ptr + free_off + free_top)
        if (want_main != 0) & (main_cap > 0):
            if tl.load(state_ptr + 5) < main_cap:
                _ring_push(v, state_ptr, main_off, main_cap, 3)
            else:
                _ring_push(v, state_ptr, small_off, small_cap, 0)
        elif small_cap > 0:
            if tl.load(state_ptr + 2) < small_cap:
                _ring_push(v, state_ptr, small_off, small_cap, 0)
            else:
                old_s = _ring_pop(state_ptr, small_off, small_cap, 0)
                tl.store(flags_ptr + old_s, tl.cast(0, tl.uint8))
                _ring_push(old_s, state_ptr, main_off, main_cap, 3)
                _ring_push(v, state_ptr, small_off, small_cap, 0)
        else:
            _ring_push(v, state_ptr, main_off, main_cap, 3)
    elif (want_main != 0) & (main_cap > 0):
        if main_all_pinned == 0:
            v = _evict_main(cur_step, state_ptr, flags_ptr, stamp_ptr, main_off, main_cap)
            if v < 0:
                main_all_pinned = 1
        if v >= 0:
            _ring_push(v, state_ptr, main_off, main_cap, 3)
        elif (small_cap > 0) & (small_exhausted == 0):
            v, rec_ghost, main_all_pinned = _evict_small(
                cur_step,
                main_all_pinned,
                state_ptr,
                flags_ptr,
                stamp_ptr,
                small_off,
                small_cap,
                main_off,
                main_cap,
            )
            if v >= 0:
                _ring_push(v, state_ptr, small_off, small_cap, 0)
            else:
                small_exhausted = 1
    elif small_cap > 0:
        if small_exhausted == 0:
            v, rec_ghost, main_all_pinned = _evict_small(
                cur_step,
                main_all_pinned,
                state_ptr,
                flags_ptr,
                stamp_ptr,
                small_off,
                small_cap,
                main_off,
                main_cap,
            )
            if v >= 0:
                _ring_push(v, state_ptr, small_off, small_cap, 0)
            else:
                small_exhausted = 1
        if (v < 0) & (main_all_pinned == 0):
            v = _evict_main(cur_step, state_ptr, flags_ptr, stamp_ptr, main_off, main_cap)
            if v >= 0:
                _ring_push(v, state_ptr, main_off, main_cap, 3)
            else:
                main_all_pinned = 1
    elif (main_cap > 0) & (main_all_pinned == 0):
        v = _evict_main(cur_step, state_ptr, flags_ptr, stamp_ptr, main_off, main_cap)
        if v >= 0:
            _ring_push(v, state_ptr, main_off, main_cap, 3)
        else:
            main_all_pinned = 1
    return v, rec_ghost, main_all_pinned, small_exhausted


@triton.jit
def _s3_commit_admit(
    e,
    h_idx,
    cur_step,
    main_all_pinned,
    small_exhausted,
    slot_base,
    num_items,
    item_to_slot_ptr,
    item_to_host_ptr,
    slot_to_item_ptr,
    state_ptr,
    flags_ptr,
    stamp_ptr,
    free_off,
    small_off,
    small_cap,
    main_off,
    main_cap,
    ghost_off,
    ghost_cap,
    gpos_off,
    IS_EXCLUSIVE: tl.constexpr,
):
    """Admit ``e`` into a resident slot; returns ``(v, is_swap, m_pin, s_exh)``."""
    g_pos = tl.load(state_ptr + gpos_off + e)
    want_main = tl.where((g_pos >= 0) & (g_pos < ghost_cap), 1, 0)
    v, rec_ghost, main_all_pinned, small_exhausted = _s3_admit_slot(
        want_main,
        cur_step,
        main_all_pinned,
        small_exhausted,
        state_ptr,
        flags_ptr,
        stamp_ptr,
        free_off,
        small_off,
        small_cap,
        main_off,
        main_cap,
    )
    is_swap = 0
    if v >= 0:
        if want_main != 0:
            tl.store(state_ptr + ghost_off + g_pos, -1)
            tl.store(state_ptr + gpos_off + e, -1)
        occ_v = tl.load(slot_to_item_ptr + v)
        if occ_v < 0:
            if IS_EXCLUSIVE:
                tl.store(item_to_host_ptr + e, -1)
        else:
            if rec_ghost != 0:
                _ghost_push(occ_v, state_ptr, num_items, ghost_off, ghost_cap, gpos_off)
            tl.store(item_to_slot_ptr + occ_v, -1)
            if IS_EXCLUSIVE:
                is_swap = 1
                tl.store(item_to_host_ptr + occ_v, h_idx)
                tl.store(item_to_host_ptr + e, -1)
        tl.store(slot_to_item_ptr + v, e)
        tl.store(item_to_slot_ptr + e, slot_base + v)
        tl.store(flags_ptr + v, tl.cast(0, tl.uint8))
        tl.store(stamp_ptr + v, cur_step)
    return v, is_swap, main_all_pinned, small_exhausted


@triton.jit
def _s3_fifo_fetch_kernel(
    requested_ids_ptr,
    item_to_slot_ptr,
    item_to_host_ptr,
    slot_to_item_ptr,
    scratch_items_ptr,
    step_ptr,
    s3_state_ptr,
    s3_flags_ptr,
    s3_stamp_ptr,
    miss_buf_ptr,
    copy_host_ids_ptr,
    copy_dev_slots_ptr,
    copy_is_swap_ptr,
    num_copies_ptr,
    out_slots_ptr,
    num_requested,
    num_items,
    num_resident,
    num_scratch,
    num_host_slots,
    slot_base,
    max_promote,
    small_cap,
    main_cap,
    ghost_cap,
    rings_len,
    PROMOTE: tl.constexpr,
    IS_EXCLUSIVE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Fused O(num_requested + num_scratch) single-warp S3-FIFO fetch planner."""
    cur_step = tl.load(step_ptr) + 1
    tl.store(step_ptr, cur_step)
    _clear_scratch_slots(
        item_to_slot_ptr, scratch_items_ptr, num_items, num_resident, num_scratch, slot_base
    )

    slot_base_i64 = tl.cast(slot_base, tl.int64)
    res_end_i64 = slot_base_i64 + num_resident
    free_off = tl.cast(_META_LEN, tl.int64)
    small_off = free_off + num_resident
    main_off = small_off + small_cap
    ghost_off = small_off + num_resident
    gpos_off = free_off + rings_len
    seen_off = tl.cast(num_resident, tl.int64)

    # 1. Pin hits (deduplicated via s3_stamp == cur_step) and collect unique misses.
    num_misses = 0
    i = 0
    while i < num_requested:
        raw_e = tl.load(requested_ids_ptr + i).to(tl.int64)
        if (raw_e >= 0) & (raw_e < num_items):
            e = raw_e.to(tl.int32)
            cur_slot_i64 = tl.load(item_to_slot_ptr + e).to(tl.int64)
            if (cur_slot_i64 >= slot_base_i64) & (cur_slot_i64 < res_end_i64):
                local_v = (cur_slot_i64 - slot_base_i64).to(tl.int32)
                if tl.load(s3_stamp_ptr + local_v) != cur_step:
                    tl.store(s3_stamp_ptr + local_v, cur_step)
                    f = tl.load(s3_flags_ptr + local_v).to(tl.int32)
                    tl.store(s3_flags_ptr + local_v, tl.minimum(f + 1, 3).to(tl.uint8))
            else:
                h_idx = tl.load(item_to_host_ptr + e)
                if (h_idx >= 0) & (h_idx < num_host_slots):
                    if tl.load(s3_flags_ptr + seen_off + e).to(tl.int32) == 0:
                        tl.store(s3_flags_ptr + seen_off + e, tl.cast(1, tl.uint8))
                        tl.store(miss_buf_ptr + num_misses, e)
                        num_misses += 1
        i += 1

    # 2. Admit unique misses via S3-FIFO (or spill to scratch if unpromoted / all pinned).
    total_copies = 0
    promotes_done = 0
    scratch_used = 0
    main_all_pinned = 0
    small_exhausted = 0
    can_promote = 1 if PROMOTE else 0
    if (num_resident <= 0) | (max_promote <= 0):
        can_promote = 0

    m = 0
    while m < num_misses:
        e = tl.load(miss_buf_ptr + m)
        h_idx = tl.load(item_to_host_ptr + e)
        promoted = 0
        if (can_promote != 0) & (promotes_done < max_promote):
            v, is_swap, main_all_pinned, small_exhausted = _s3_commit_admit(
                e,
                h_idx,
                cur_step,
                main_all_pinned,
                small_exhausted,
                slot_base,
                num_items,
                item_to_slot_ptr,
                item_to_host_ptr,
                slot_to_item_ptr,
                s3_state_ptr,
                s3_flags_ptr,
                s3_stamp_ptr,
                free_off,
                small_off,
                small_cap,
                main_off,
                main_cap,
                ghost_off,
                ghost_cap,
                gpos_off,
                IS_EXCLUSIVE,
            )
            if v >= 0:
                tl.store(copy_host_ids_ptr + total_copies, h_idx)
                tl.store(copy_dev_slots_ptr + total_copies, v)
                tl.store(copy_is_swap_ptr + total_copies, is_swap)
                total_copies += 1
                promotes_done += 1
                promoted = 1
            else:
                # Pinning is monotonic within a step: once both queues fail, stop trying.
                can_promote = 0
        if (promoted == 0) & (scratch_used < num_scratch):
            local_s = num_resident + scratch_used
            tl.store(scratch_items_ptr + scratch_used, e)
            tl.store(item_to_slot_ptr + e, slot_base + local_s)
            tl.store(copy_host_ids_ptr + total_copies, h_idx)
            tl.store(copy_dev_slots_ptr + total_copies, local_s)
            tl.store(copy_is_swap_ptr + total_copies, 0)
            total_copies += 1
            scratch_used += 1
        m += 1

    # 3. Clear only touched dedup flags and write resolved output slots.
    m = 0
    while m < num_misses:
        tl.store(s3_flags_ptr + seen_off + tl.load(miss_buf_ptr + m), tl.cast(0, tl.uint8))
        m += 1
    tl.store(num_copies_ptr, total_copies)
    _write_out_slots(
        requested_ids_ptr, item_to_slot_ptr, out_slots_ptr, num_requested, num_items, BLOCK
    )


@triton.jit
def _s3_fifo_put_kernel(
    item_ids_ptr,
    item_to_slot_ptr,
    item_to_host_ptr,
    slot_to_item_ptr,
    scratch_items_ptr,
    step_ptr,
    s3_state_ptr,
    s3_flags_ptr,
    s3_stamp_ptr,
    dedup_item_ptr,
    dedup_src_ptr,
    copy_src_ids_ptr,
    copy_host_ids_ptr,
    copy_dev_slots_ptr,
    num_copies_ptr,
    out_slots_ptr,
    num_put,
    num_items,
    num_resident,
    num_scratch,
    num_host_slots,
    slot_base,
    small_cap,
    main_cap,
    ghost_cap,
    rings_len,
    ADMIT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Fused O(num_put + num_scratch) single-warp S3-FIFO inclusive write-through planner."""
    cur_step = tl.load(step_ptr) + 1
    tl.store(step_ptr, cur_step)
    _clear_scratch_slots(
        item_to_slot_ptr, scratch_items_ptr, num_items, num_resident, num_scratch, slot_base
    )

    slot_base_i64 = tl.cast(slot_base, tl.int64)
    res_end_i64 = slot_base_i64 + num_resident
    free_off = tl.cast(_META_LEN, tl.int64)
    small_off = free_off + num_resident
    main_off = small_off + small_cap
    ghost_off = small_off + num_resident
    gpos_off = free_off + rings_len
    seen_off = tl.cast(num_resident, tl.int64)

    # 1. Backward dedup (last-write-wins) & pin existing resident targets.
    num_unique = 0
    i = num_put - 1
    while i >= 0:
        raw_e = tl.load(item_ids_ptr + i).to(tl.int64)
        if (raw_e >= 0) & (raw_e < num_items):
            e = raw_e.to(tl.int32)
            if tl.load(s3_flags_ptr + seen_off + e).to(tl.int32) == 0:
                tl.store(s3_flags_ptr + seen_off + e, tl.cast(1, tl.uint8))
                tl.store(dedup_item_ptr + num_unique, e)
                tl.store(dedup_src_ptr + num_unique, i)
                num_unique += 1
                cur_slot_i64 = tl.load(item_to_slot_ptr + e).to(tl.int64)
                if (cur_slot_i64 >= slot_base_i64) & (cur_slot_i64 < res_end_i64):
                    tl.store(s3_stamp_ptr + (cur_slot_i64 - slot_base_i64).to(tl.int32), cur_step)
        i -= 1

    # 2. Process unique writes in original chronological order (newest stays freshest in Small).
    total_copies = 0
    main_all_pinned = 0
    small_exhausted = 0
    can_admit = 1 if ADMIT else 0
    if num_resident <= 0:
        can_admit = 0
    u = num_unique - 1
    while u >= 0:
        e = tl.load(dedup_item_ptr + u)
        src_i = tl.load(dedup_src_ptr + u)
        h_idx = tl.load(item_to_host_ptr + e)
        h_valid = (h_idx >= 0) & (h_idx < num_host_slots)
        cur_slot_i64 = tl.load(item_to_slot_ptr + e).to(tl.int64)
        target_v = -1
        if (cur_slot_i64 >= slot_base_i64) & (cur_slot_i64 < res_end_i64):
            target_v = (cur_slot_i64 - slot_base_i64).to(tl.int32)
            tl.store(s3_stamp_ptr + target_v, cur_step)
        elif (can_admit != 0) & h_valid:
            target_v, _, main_all_pinned, small_exhausted = _s3_commit_admit(
                e,
                h_idx,
                cur_step,
                main_all_pinned,
                small_exhausted,
                slot_base,
                num_items,
                item_to_slot_ptr,
                item_to_host_ptr,
                slot_to_item_ptr,
                s3_state_ptr,
                s3_flags_ptr,
                s3_stamp_ptr,
                free_off,
                small_off,
                small_cap,
                main_off,
                main_cap,
                ghost_off,
                ghost_cap,
                gpos_off,
                False,
            )
            if target_v < 0:
                can_admit = 0
        if (target_v >= 0) | h_valid:
            tl.store(copy_src_ids_ptr + total_copies, src_i)
            tl.store(copy_host_ids_ptr + total_copies, tl.where(h_valid, h_idx, -1))
            tl.store(copy_dev_slots_ptr + total_copies, target_v)
            total_copies += 1
        u -= 1

    # 3. Clear touched dedup flags and write resolved output slots.
    u = 0
    while u < num_unique:
        tl.store(s3_flags_ptr + seen_off + tl.load(dedup_item_ptr + u), tl.cast(0, tl.uint8))
        u += 1
    tl.store(num_copies_ptr, total_copies)
    _write_out_slots(item_ids_ptr, item_to_slot_ptr, out_slots_ptr, num_put, num_items, BLOCK)


def launch_s3_fifo_fetch_plan(
    *,
    requested_ids_flat: torch.Tensor,
    item_to_slot: torch.Tensor,
    item_to_host: torch.Tensor,
    slot_to_item: torch.Tensor,
    scratch_items: torch.Tensor,
    step: torch.Tensor,
    s3_state: torch.Tensor,
    s3_flags: torch.Tensor,
    s3_stamp: torch.Tensor,
    num_host_slots: int,
    slot_base: int,
    promote: bool,
    max_promote: int,
    is_exclusive: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Run fused 1-launch GPU S3-FIFO fetch planner and return copy plan + ``out_slots``."""
    dev = item_to_slot.device
    num_items = int(item_to_slot.shape[0])
    num_resident = int(slot_to_item.shape[0])
    num_scratch = int(scratch_items.shape[0])
    num_req = int(requested_ids_flat.shape[0])
    small_cap, main_cap, ghost_cap, rings_len = s3_fifo_ring_layout(num_resident)

    eff_max_promote = min(num_req, max_promote) if (promote and num_resident > 0) else 0
    max_copies = min(num_req, eff_max_promote + num_scratch)

    miss_buf = torch.empty((max(1, num_req),), dtype=torch.int32, device=dev)
    copy_host_ids = torch.empty((max(1, max_copies),), dtype=torch.int32, device=dev)
    copy_dev_slots = torch.empty((max(1, max_copies),), dtype=torch.int32, device=dev)
    copy_is_swap = torch.empty((max(1, max_copies),), dtype=torch.uint8, device=dev)
    num_copies = torch.empty((1,), dtype=torch.int32, device=dev)
    out_slots = torch.empty((num_req,), dtype=torch.int32, device=dev)

    with device_context(dev):
        _s3_fifo_fetch_kernel[(1,)](
            requested_ids_flat,
            item_to_slot,
            item_to_host,
            slot_to_item,
            scratch_items,
            step,
            s3_state,
            s3_flags,
            s3_stamp,
            miss_buf,
            copy_host_ids,
            copy_dev_slots,
            copy_is_swap,
            num_copies,
            out_slots,
            num_req,
            num_items,
            num_resident,
            num_scratch,
            num_host_slots,
            slot_base,
            eff_max_promote,
            small_cap,
            main_cap,
            ghost_cap,
            rings_len,
            PROMOTE=promote,
            IS_EXCLUSIVE=is_exclusive,
            BLOCK=512,
            num_warps=1,
        )

    return copy_host_ids, copy_dev_slots, copy_is_swap, num_copies, out_slots, max_copies


def launch_s3_fifo_put_plan(
    *,
    item_ids_flat: torch.Tensor,
    item_to_slot: torch.Tensor,
    item_to_host: torch.Tensor,
    slot_to_item: torch.Tensor,
    scratch_items: torch.Tensor,
    step: torch.Tensor,
    s3_state: torch.Tensor,
    s3_flags: torch.Tensor,
    s3_stamp: torch.Tensor,
    num_host_slots: int,
    slot_base: int,
    admit: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Run fused 1-launch GPU S3-FIFO put planner and return transfer plan + ``out_slots``."""
    dev = item_to_slot.device
    num_items = int(item_to_slot.shape[0])
    num_resident = int(slot_to_item.shape[0])
    num_scratch = int(scratch_items.shape[0])
    num_put = int(item_ids_flat.shape[0])
    small_cap, main_cap, ghost_cap, rings_len = s3_fifo_ring_layout(num_resident)

    dedup_item = torch.empty((max(1, num_put),), dtype=torch.int32, device=dev)
    dedup_src = torch.empty((max(1, num_put),), dtype=torch.int32, device=dev)
    copy_src_ids = torch.empty((max(1, num_put),), dtype=torch.int32, device=dev)
    copy_host_ids = torch.empty((max(1, num_put),), dtype=torch.int32, device=dev)
    copy_dev_slots = torch.empty((max(1, num_put),), dtype=torch.int32, device=dev)
    num_copies = torch.empty((1,), dtype=torch.int32, device=dev)
    out_slots = torch.empty((num_put,), dtype=torch.int32, device=dev)

    with device_context(dev):
        _s3_fifo_put_kernel[(1,)](
            item_ids_flat,
            item_to_slot,
            item_to_host,
            slot_to_item,
            scratch_items,
            step,
            s3_state,
            s3_flags,
            s3_stamp,
            dedup_item,
            dedup_src,
            copy_src_ids,
            copy_host_ids,
            copy_dev_slots,
            num_copies,
            out_slots,
            num_put,
            num_items,
            num_resident,
            num_scratch,
            num_host_slots,
            slot_base,
            small_cap,
            main_cap,
            ghost_cap,
            rings_len,
            ADMIT=admit,
            BLOCK=512,
            num_warps=1,
        )

    return copy_src_ids, copy_host_ids, copy_dev_slots, num_copies, out_slots, num_put


__all__ = ["launch_s3_fifo_fetch_plan", "launch_s3_fifo_put_plan"]
