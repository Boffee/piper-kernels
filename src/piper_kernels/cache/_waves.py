"""GPU Triton kernels for O(K) wave planning and 1-way transient scratch wave staging."""

# Triton JIT kernels use uppercase constexpr names and untyped pointer parameters.
# ruff: noqa: ANN001, ANN202, N803, PLR0912, PLR0913, PLR0915, PLR0917
# pyright: reportArgumentType=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportOperatorIssue=false

from __future__ import annotations

import torch
import triton
import triton.language as tl

from piper_kernels._triton.runtime import device_context

from ._ewma import (
    _advance_ewma_inv_scale,
    _device_ewma_caps,
    _lookup_tier_for_host,
    _score_owned_tile,
)

_SCAN_BLOCK = 512


@triton.jit
def _store_sorted_misses(miss_items_ptr, num_misses_ptr, s_e, uniq, q_offs, neg_one, in_cap):
    """Write sorted unique misses to ``[0, n_misses)`` and ``-1`` to ``[n_misses, miss_cap)``."""
    u_rk = tl.cumsum(uniq.to(tl.int32), axis=0) - 1
    n_misses = tl.sum(uniq.to(tl.int32), axis=0)
    tl.store(miss_items_ptr + u_rk, s_e, mask=uniq)
    tl.store(miss_items_ptr + q_offs, neg_one, mask=in_cap & (q_offs >= n_misses))
    tl.store(num_misses_ptr, n_misses)


@triton.jit
def _plan_waves_kernel(
    requested_ids_ptr,
    item_to_slot_ptr,
    item_to_host_ptr,
    ewma_ptr,
    hit_count_ptr,
    step_ptr,
    ewma_state_ptr,
    seen_miss_ptr,
    miss_items_ptr,
    num_misses_ptr,
    num_requested,
    num_items,
    num_dev_slots,
    num_host_slots,
    slot_base,
    miss_cap,
    decay,
    UPDATE_STATS: tl.constexpr,
    DO_DECAY: tl.constexpr,
    MULTI_TILE: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_SCAN: tl.constexpr,
    CM: tl.constexpr,
):
    """Fused 1-launch O(K) EWMA wave planner: optional stats update + sorted miss compaction."""
    inv_sc_f32 = tl.cast(1.0, tl.float32)
    if UPDATE_STATS:
        _, inv_sc_f32 = _advance_ewma_inv_scale(
            step_ptr, ewma_state_ptr, ewma_ptr, num_items, decay, DO_DECAY, BLOCK_SCAN, CM
        )

    if num_requested <= 0:
        tl.store(num_misses_ptr, 0)
        return

    slot_base_i64 = tl.cast(slot_base, tl.int64)
    dev_end_i64 = slot_base_i64 + num_dev_slots
    q_offs = tl.arange(0, BLOCK_Q)
    neg_one = tl.full((BLOCK_Q,), -1, dtype=tl.int32)
    seen_init = 0
    q_base = 0

    while q_base < num_requested:
        q_idx = q_base + q_offs
        in_q = q_idx < num_requested
        raw_e = tl.load(requested_ids_ptr + q_idx, mask=in_q, other=-1).to(tl.int64)
        valid = in_q & (raw_e >= 0) & (raw_e < num_items)
        e = tl.where(valid, raw_e, 0).to(tl.int32)
        cur_s = tl.load(item_to_slot_ptr + e, mask=valid, other=-1, cache_modifier=CM).to(tl.int64)

        is_dev = valid & (cur_s >= slot_base_i64) & (cur_s < dev_end_i64)
        is_absent = valid & (cur_s < 0)
        need_h = is_absent | (valid & (~is_dev) & UPDATE_STATS)
        h_idx = tl.full((BLOCK_Q,), -1, dtype=tl.int32)
        if tl.max(need_h.to(tl.int32), axis=0) != 0:
            h_idx = tl.load(item_to_host_ptr + e, mask=need_h, other=-1)
        h_valid = need_h & (h_idx >= 0) & (h_idx < num_host_slots)
        is_miss = is_absent & h_valid

        if not MULTI_TILE:
            in_cap = q_offs < miss_cap
            if UPDATE_STATS:
                s_e, is_end = _score_owned_tile(
                    e, is_dev | h_valid, q_offs, hit_count_ptr, ewma_ptr, inv_sc_f32, BLOCK_Q, CM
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
                        item_to_slot_ptr + safe_u, mask=is_end, other=0, cache_modifier=CM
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
            if UPDATE_STATS:
                _score_owned_tile(
                    e, is_dev | h_valid, q_offs, hit_count_ptr, ewma_ptr, inv_sc_f32, BLOCK_Q, CM
                )

            if tl.max(is_miss.to(tl.int32), axis=0) != 0:
                if seen_init == 0:
                    zero_u8 = tl.zeros((BLOCK_Q,), dtype=tl.uint8)
                    z_base = 0
                    while z_base < num_items:
                        z_idx = z_base + q_offs
                        tl.store(
                            seen_miss_ptr + z_idx,
                            zero_u8,
                            mask=z_idx < num_items,
                            cache_modifier=CM,
                        )
                        z_base += BLOCK_Q
                    tl.debug_barrier()
                    seen_init = 1
                tl.store(seen_miss_ptr + e, tl.cast(1, tl.uint8), mask=is_miss, cache_modifier=CM)
            tl.debug_barrier()
            q_base += BLOCK_Q

    if not MULTI_TILE:
        return

    n_misses = 0
    if seen_init != 0:
        base = 0
        while base < num_items:
            idx = base + q_offs
            in_i = idx < num_items
            flag = tl.load(seen_miss_ptr + idx, mask=in_i, other=0, cache_modifier=CM)
            hit = in_i & (flag != 0)
            n_hit = tl.sum(hit.to(tl.int32), axis=0)
            if n_hit > 0:
                rk = n_misses + tl.cumsum(hit.to(tl.int32), axis=0) - 1
                tl.store(miss_items_ptr + rk, idx.to(tl.int32), mask=hit)
                n_misses += n_hit
            base += BLOCK_Q

    p_base = n_misses
    while p_base < miss_cap:
        p_idx = p_base + q_offs
        tl.store(miss_items_ptr + p_idx, neg_one, mask=p_idx < miss_cap)
        p_base += BLOCK_Q
    tl.store(num_misses_ptr, n_misses)


def launch_plan_waves(
    *,
    requested_ids_flat: torch.Tensor,
    item_to_slot: torch.Tensor,
    item_to_host: torch.Tensor,
    ewma: torch.Tensor,
    hit_count: torch.Tensor,
    step: torch.Tensor,
    ewma_state: torch.Tensor,
    num_resident: int,
    num_scratch: int,
    num_host_slots: int,
    slot_base: int,
    update_stats: bool,
    decay: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run fused 1-launch O(K) GPU wave planner and return ``(miss_items, num_misses)``."""
    dev = item_to_slot.device
    num_items = int(item_to_slot.shape[0])
    num_req = int(requested_ids_flat.shape[0])
    miss_cap = min(num_req, num_items)

    if num_req <= 16:
        block_q, block_scan, multi_tile, num_warps = 16, 64, False, 1
    elif num_req <= 64:
        block_q, block_scan, multi_tile, num_warps = 64, 64, False, 1
    elif num_req <= 512:
        block_q, block_scan, multi_tile, num_warps = 512, 512, False, 4
    else:
        block_q, block_scan, multi_tile, num_warps = 512, 512, True, 4

    miss_items = torch.empty((miss_cap,), dtype=torch.int32, device=dev)
    num_misses = torch.empty((1,), dtype=torch.int32, device=dev)
    seen_miss = (
        torch.empty((max(1, num_items),), dtype=torch.uint8, device=dev)
        if multi_tile
        else num_misses
    )
    is_amd_hip, _ = _device_ewma_caps(dev)
    cm = ".cg" if (is_amd_hip and num_warps > 1) else ""

    with device_context(dev):
        _plan_waves_kernel[(1,)](
            requested_ids_flat,
            item_to_slot,
            item_to_host,
            ewma,
            hit_count,
            step,
            ewma_state,
            seen_miss,
            miss_items,
            num_misses,
            num_req,
            num_items,
            num_resident + num_scratch,
            num_host_slots,
            slot_base,
            miss_cap,
            float(decay),
            UPDATE_STATS=update_stats,
            DO_DECAY=decay != 1.0,
            MULTI_TILE=multi_tile,
            BLOCK_Q=block_q,
            BLOCK_SCAN=block_scan,
            CM=cm,
            num_warps=num_warps,
        )

    return miss_items, num_misses


@triton.jit
def _stage_wave_plan_kernel(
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
    MULTI_TIER: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Plan one transient 1-way scratch wave and emit a wave-only ``wave_to_slot`` mapping."""
    offs = tl.arange(0, BLOCK)
    neg_one = tl.full((BLOCK,), -1, dtype=tl.int32)

    base = 0
    while base < num_items:
        idx = base + offs
        tl.store(wave_to_slot_ptr + idx, neg_one, mask=idx < num_items)
        base += BLOCK

    raw_total = tl.load(num_misses_ptr).to(tl.int64)
    max_misses_i64 = tl.minimum(tl.cast(miss_cap, tl.int64), tl.cast(num_items, tl.int64))
    total_i64 = tl.minimum(tl.maximum(raw_total, 0), max_misses_i64)
    safe_wave = tl.minimum(tl.maximum(tl.cast(wave_idx, tl.int64), 0), total_i64 + 1)
    start_i64 = safe_wave * tl.cast(buf_size, tl.int64)
    remaining = total_i64 - start_i64
    if remaining <= 0:
        tl.store(num_copies_ptr, 0)
        return

    # Clear any stale persistent scratch mappings (e.g., left by cache_fetch_) in the active
    # scratch slice [buf_offset, buf_offset + buf_size) without touching the other ping-pong half.
    # When scratch_items is already -1, masked stores perform zero writes to item_to_slot/scratch.
    slot_base_i64 = tl.cast(slot_base, tl.int64)
    res_end_i64 = slot_base_i64 + num_resident
    j_base = 0
    while j_base < buf_size:
        j_idx = j_base + offs
        in_j = j_idx < buf_size
        scr_idx = buf_offset + j_idx
        prev = tl.load(scratch_items_ptr + scr_idx, mask=in_j, other=-1)
        valid_p = in_j & (prev >= 0) & (prev < num_items)
        safe_p = tl.where(valid_p, prev, 0)
        cur = tl.load(item_to_slot_ptr + safe_p, mask=valid_p, other=-1).to(tl.int64)
        clear_m = valid_p & (cur == (res_end_i64 + scr_idx.to(tl.int64)))
        tl.store(item_to_slot_ptr + safe_p, -1, mask=clear_m)
        tl.store(scratch_items_ptr + scr_idx, neg_one, mask=in_j & (prev != -1))
        j_base += BLOCK
    tl.debug_barrier()

    # Wave scratch is transient: staged items are exposed solely via wave_to_slot so
    # cache.item_to_slot stays read-only across waves (safe for Wave 0 || Stage 0 overlap).
    count = tl.minimum(remaining, tl.cast(buf_size, tl.int64)).to(tl.int32)
    total_copies = 0
    j = 0
    while j < count:
        e = tl.load(miss_items_ptr + start_i64 + j)
        if (e >= 0) & (e < num_items):
            h_idx = tl.load(item_to_host_ptr + e)
            cur_s = tl.load(item_to_slot_ptr + e)
            cur_w = tl.load(wave_to_slot_ptr + e)
            if (h_idx >= 0) & (h_idx < num_host_slots) & (cur_s < 0) & (cur_w < 0):
                local_s = num_resident + buf_offset + total_copies
                global_s = slot_base + local_s
                tl.store(wave_to_slot_ptr + e, global_s)
                tl.store(copy_host_ids_ptr + total_copies, h_idx)
                tl.store(copy_dev_slots_ptr + total_copies, local_s)
                if MULTI_TIER:
                    t_id, _, _ = _lookup_tier_for_host(h_idx, tier_table_ptr, num_tiers)
                    tl.store(copy_tier_ids_ptr + total_copies, t_id)
                total_copies += 1
        tl.debug_barrier()
        j += 1

    tl.store(num_copies_ptr, total_copies)


def launch_stage_wave_plan(
    *,
    miss_items: torch.Tensor,
    num_misses: torch.Tensor,
    item_to_slot: torch.Tensor,
    item_to_host: torch.Tensor,
    scratch_items: torch.Tensor,
    tier_table: torch.Tensor | None,
    wave_to_slot: torch.Tensor,
    num_resident: int,
    num_host_slots: int,
    slot_base: int,
    wave: int,
    double_buffer: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor, int]:
    """Plan one transient 1-way scratch wave and return copy plan tensors plus ``max_copies``."""
    dev = item_to_slot.device
    num_items = int(item_to_slot.shape[0])
    miss_cap = int(miss_items.shape[0])
    num_scratch = int(scratch_items.shape[0])
    buf_size = num_scratch // 2 if double_buffer else num_scratch
    buf_offset = (int(wave) & 1) * buf_size if double_buffer else 0
    multi_tier = tier_table is not None
    num_tiers = int(tier_table.shape[1]) if tier_table is not None else 1

    copy_host_ids = torch.empty((max(1, buf_size),), dtype=torch.int32, device=dev)
    copy_dev_slots = torch.empty((max(1, buf_size),), dtype=torch.int32, device=dev)
    copy_tier_ids = (
        torch.empty((max(1, buf_size),), dtype=torch.int32, device=dev) if multi_tier else None
    )
    num_copies = torch.empty((1,), dtype=torch.int32, device=dev)

    with device_context(dev):
        _stage_wave_plan_kernel[(1,)](
            miss_items,
            num_misses,
            item_to_slot,
            item_to_host,
            scratch_items,
            tier_table if tier_table is not None else num_copies,
            wave_to_slot,
            copy_host_ids,
            copy_dev_slots,
            copy_tier_ids if copy_tier_ids is not None else num_copies,
            num_copies,
            num_items,
            miss_cap,
            num_resident,
            buf_offset,
            buf_size,
            num_host_slots,
            slot_base,
            wave,
            num_tiers,
            MULTI_TIER=multi_tier,
            BLOCK=_SCAN_BLOCK,
            num_warps=1,
        )

    return copy_host_ids, copy_dev_slots, copy_tier_ids, num_copies, buf_size


__all__ = ["launch_plan_waves", "launch_stage_wave_plan"]
