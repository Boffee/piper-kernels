"""GPU Triton kernel for 1-way prefill scratch wave staging."""

# Triton JIT kernels use uppercase constexpr names and untyped pointer parameters.
# ruff: noqa: ANN001, ANN202, N803, PLR0913, PLR0915, PLR0917
# pyright: reportArgumentType=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportOperatorIssue=false

from __future__ import annotations

import torch
import triton
import triton.language as tl

from piper_kernels._triton.runtime import device_context

from ._ewma import _lookup_tier_for_host

_SCAN_BLOCK = 512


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
    num_resident,
    num_scratch,
    num_host_slots,
    slot_base,
    wave_idx,
    num_tiers,
    MULTI_TIER: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Plan one 1-way scratch staging wave and emit a wave-only ``wave_to_slot`` mapping."""
    offs = tl.arange(0, BLOCK)
    neg_one = tl.full((BLOCK,), -1, dtype=tl.int32)

    base = 0
    while base < num_items:
        idx = base + offs
        tl.store(wave_to_slot_ptr + idx, neg_one, mask=idx < num_items)
        base += BLOCK

    raw_total = tl.load(num_misses_ptr).to(tl.int64)
    total_i64 = tl.minimum(tl.maximum(raw_total, 0), tl.cast(num_items, tl.int64))
    safe_wave = tl.minimum(tl.maximum(tl.cast(wave_idx, tl.int64), 0), total_i64 + 1)
    start_i64 = safe_wave * tl.cast(num_scratch, tl.int64)
    remaining = total_i64 - start_i64
    if remaining <= 0:
        tl.store(num_copies_ptr, 0)
        return

    slot_base_i64 = tl.cast(slot_base, tl.int64)
    res_end_i64 = slot_base_i64 + num_resident
    j_base = 0
    while j_base < num_scratch:
        j_idx = j_base + offs
        in_j = j_idx < num_scratch
        prev = tl.load(scratch_items_ptr + j_idx, mask=in_j, other=-1)
        valid_p = in_j & (prev >= 0) & (prev < num_items)
        safe_p = tl.where(valid_p, prev, 0)
        cur = tl.load(item_to_slot_ptr + safe_p, mask=valid_p, other=-1).to(tl.int64)
        clear_m = valid_p & (cur == (res_end_i64 + j_idx.to(tl.int64)))
        tl.store(item_to_slot_ptr + safe_p, -1, mask=clear_m)
        tl.store(scratch_items_ptr + j_idx, neg_one, mask=in_j)
        j_base += BLOCK
    tl.debug_barrier()

    count = tl.minimum(remaining, tl.cast(num_scratch, tl.int64)).to(tl.int32)
    total_copies = 0
    j = 0
    while j < count:
        e = tl.load(miss_items_ptr + start_i64 + j)
        if (e >= 0) & (e < num_items):
            h_idx = tl.load(item_to_host_ptr + e)
            cur_s = tl.load(item_to_slot_ptr + e)
            if (h_idx >= 0) & (h_idx < num_host_slots) & (cur_s < 0):
                local_s = num_resident + total_copies
                global_s = slot_base + local_s
                tl.store(scratch_items_ptr + total_copies, e)
                tl.store(item_to_slot_ptr + e, global_s)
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor, int]:
    """Plan one 1-way scratch wave and return copy plan tensors plus static ``max_copies``."""
    dev = item_to_slot.device
    num_items = int(item_to_slot.shape[0])
    num_scratch = int(scratch_items.shape[0])
    multi_tier = tier_table is not None
    num_tiers = int(tier_table.shape[1]) if tier_table is not None else 1

    copy_host_ids = torch.empty((max(1, num_scratch),), dtype=torch.int32, device=dev)
    copy_dev_slots = torch.empty((max(1, num_scratch),), dtype=torch.int32, device=dev)
    copy_tier_ids = (
        torch.empty((max(1, num_scratch),), dtype=torch.int32, device=dev) if multi_tier else None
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
            num_resident,
            num_scratch,
            num_host_slots,
            slot_base,
            wave,
            num_tiers,
            MULTI_TIER=multi_tier,
            BLOCK=_SCAN_BLOCK,
            num_warps=1,
        )

    return copy_host_ids, copy_dev_slots, copy_tier_ids, num_copies, num_scratch


__all__ = ["launch_stage_wave_plan"]
