"""Authoritative pure-PyTorch reference oracles for ``piper_kernels.cache`` parity tests."""

from __future__ import annotations

import torch

from ._cache import SlotCache, TieredSlab


def _copy_slab_1way(slab: TieredSlab, host_idx: int, dev_slot: int) -> None:
    nbytes = slab.resolved_slot_bytes
    if slab.host_offsets is not None:
        h_off = int(slab.host_offsets[host_idx].item())
        src = slab.host[h_off : h_off + nbytes]
    else:
        src = slab.host[host_idx, :nbytes]
    if slab.device_offsets is not None:
        d_off = int(slab.device_offsets[dev_slot].item())
        slab.device[d_off : d_off + nbytes].copy_(src)
    else:
        slab.device[dev_slot, :nbytes].copy_(src)


def _swap_slab_exclusive(slab: TieredSlab, host_idx: int, dev_slot: int) -> None:
    nbytes = slab.resolved_slot_bytes
    if slab.host_offsets is not None:
        h_off = int(slab.host_offsets[host_idx].item())
        h_view = slab.host[h_off : h_off + nbytes]
    else:
        h_view = slab.host[host_idx, :nbytes]
    if slab.device_offsets is not None:
        d_off = int(slab.device_offsets[dev_slot].item())
        d_view = slab.device[d_off : d_off + nbytes]
    else:
        d_view = slab.device[dev_slot, :nbytes]
    old_dev = d_view.detach().cpu().clone()
    d_view.copy_(h_view)
    h_view.copy_(old_dev)


def _clear_scratch_list(
    i2s: list[int],
    scr: list[int],
    *,
    n_items: int,
    base_scratch_slot: int,
) -> None:
    for j, prev in enumerate(scr):
        if 0 <= prev < n_items and i2s[prev] == base_scratch_slot + j:
            i2s[prev] = -1
        scr[j] = -1


def _find_min_victim(
    s2i: list[int],
    ew_list: list[float],
    pinned: set[int],
) -> tuple[int, float]:
    best_slot = -1
    best_score = float("inf")
    for s, occ in enumerate(s2i):
        if s in pinned:
            continue
        sc = float("-inf") if occ < 0 else ew_list[occ]
        if sc < best_score:
            best_score = sc
            best_slot = s
    return best_slot, best_score


def _apply_promote_to_slot(
    cache: SlotCache,
    *,
    challenger: int,
    target_slot: int,
    i2s: list[int],
    i2h: list[int],
    s2i: list[int],
) -> None:
    h_idx = i2h[challenger]
    occ = s2i[target_slot]
    is_exclusive = cache.mode == "exclusive"
    if occ < 0:
        for slab in cache.slabs:
            _copy_slab_1way(slab, h_idx, target_slot)
        if is_exclusive:
            i2h[challenger] = -1
    else:
        i2s[occ] = -1
        if is_exclusive:
            for slab in cache.slabs:
                _swap_slab_exclusive(slab, h_idx, target_slot)
            i2h[occ] = h_idx
            i2h[challenger] = -1
        else:
            for slab in cache.slabs:
                _copy_slab_1way(slab, h_idx, target_slot)
    s2i[target_slot] = challenger
    i2s[challenger] = cache.slot_base + target_slot


def _score_active_requests(
    req_flat: list[int],
    *,
    cache: SlotCache,
    i2s: list[int],
    i2h: list[int],
    ew_list: list[float],
    hits: list[int],
) -> tuple[set[int], list[int]]:
    pinned: set[int] = set()
    seen_miss: set[int] = set()
    unique_misses: list[int] = []
    n_items = cache.num_items
    n_res = cache.num_resident
    n_host = cache.num_host_slots
    slot_base = cache.slot_base
    for raw_e in req_flat:
        e = int(raw_e)
        if not (0 <= e < n_items):
            continue
        cur_slot = i2s[e]
        is_res = slot_base <= cur_slot < slot_base + n_res
        is_host_miss = (not is_res) and (0 <= i2h[e] < n_host)
        if is_res:
            hits[e] += 1
            ew_list[e] = float(torch.tensor(ew_list[e], dtype=torch.float32).item() + 1.0)
            pinned.add(cur_slot - slot_base)
        elif is_host_miss:
            hits[e] += 1
            ew_list[e] = float(torch.tensor(ew_list[e], dtype=torch.float32).item() + 1.0)
            if e not in seen_miss:
                seen_miss.add(e)
                unique_misses.append(e)
    unique_misses.sort(key=lambda e: (-ew_list[e], e))
    return pinned, unique_misses


def cache_fetch_reference_(
    requested_ids: torch.Tensor,
    cache: SlotCache,
    *,
    promote: bool = True,
    max_promote: int | None = None,
    decay: float = 0.99,
    hysteresis: float = 1.05,
) -> torch.Tensor:
    """Reference implementation of ``cache_fetch_`` for ``policy='ewma'``."""
    item_to_slot, item_to_host, slot_to_item, scratch_items, ewma, hit_count, step = (
        cache.directory_tensors()
    )
    dev = cache.device
    i2s = item_to_slot.detach().cpu().tolist()
    i2h = item_to_host.detach().cpu().tolist()
    s2i = slot_to_item.detach().cpu().tolist()
    scr = scratch_items.detach().cpu().tolist()
    ew = ewma.detach().cpu().to(torch.float32)
    hits = hit_count.detach().cpu().tolist()
    req_flat = requested_ids.detach().cpu().reshape(-1).tolist()

    _clear_scratch_list(
        i2s, scr, n_items=cache.num_items, base_scratch_slot=cache.slot_base + cache.num_resident
    )
    step.add_(1)
    if decay != 1.0:
        ew = ew * float(decay)
    ew_list = ew.tolist()

    pinned, unique_misses = _score_active_requests(
        req_flat, cache=cache, i2s=i2s, i2h=i2h, ew_list=ew_list, hits=hits
    )
    eff_max = len(unique_misses) if max_promote is None else min(len(unique_misses), max_promote)
    promotes_done = 0
    scratch_used = 0
    can_promote_more = promote and cache.num_resident > 0 and eff_max > 0

    for e in unique_misses:
        promoted = False
        if can_promote_more and promotes_done < eff_max:
            best_slot, best_score = _find_min_victim(s2i, ew_list, pinned)
            if best_slot >= 0 and (
                s2i[best_slot] < 0 or ew_list[e] > best_score * float(hysteresis)
            ):
                pinned.add(best_slot)
                _apply_promote_to_slot(
                    cache, challenger=e, target_slot=best_slot, i2s=i2s, i2h=i2h, s2i=s2i
                )
                promotes_done += 1
                promoted = True
            else:
                can_promote_more = False

        if not promoted and scratch_used < cache.num_scratch:
            local_s = cache.num_resident + scratch_used
            for slab in cache.slabs:
                _copy_slab_1way(slab, i2h[e], local_s)
            scr[scratch_used] = e
            i2s[e] = cache.slot_base + local_s
            scratch_used += 1

    item_to_slot.copy_(torch.tensor(i2s, dtype=torch.int32, device=dev))
    item_to_host.copy_(torch.tensor(i2h, dtype=torch.int32, device=dev))
    slot_to_item.copy_(torch.tensor(s2i, dtype=torch.int32, device=dev))
    scratch_items.copy_(torch.tensor(scr, dtype=torch.int32, device=dev))
    ewma.copy_(torch.tensor(ew_list, dtype=torch.float32, device=dev))
    hit_count.copy_(torch.tensor(hits, dtype=torch.int64, device=dev))

    out_flat = [i2s[e] if 0 <= int(e) < cache.num_items else -1 for e in req_flat]
    return torch.tensor(out_flat, dtype=torch.int32, device=dev).view(requested_ids.shape)


def _find_max_offloaded(
    cache: SlotCache,
    *,
    i2s: list[int],
    i2h: list[int],
    ew_list: list[float],
    touched_items: set[int],
) -> tuple[int, float]:
    best_e = -1
    best_score = float("-inf")
    slot_lo = cache.slot_base
    slot_hi = slot_lo + cache.num_resident
    for e in range(cache.num_items):
        if e in touched_items or (slot_lo <= i2s[e] < slot_hi):
            continue
        if 0 <= i2h[e] < cache.num_host_slots and ew_list[e] > best_score:
            best_score = ew_list[e]
            best_e = e
    return best_e, best_score


def cache_rebalance_reference_(
    cache: SlotCache,
    *,
    max_swaps: int | None = None,
    hysteresis: float = 1.0,
) -> None:
    """Reference implementation of ``cache_rebalance_`` for ``policy='ewma'``."""
    item_to_slot, item_to_host, slot_to_item, scratch_items, ewma, _hit_count, _step = (
        cache.directory_tensors()
    )
    dev = cache.device
    i2s = item_to_slot.detach().cpu().tolist()
    i2h = item_to_host.detach().cpu().tolist()
    s2i = slot_to_item.detach().cpu().tolist()
    scr = scratch_items.detach().cpu().tolist()
    ew_list = ewma.detach().cpu().tolist()

    _clear_scratch_list(
        i2s, scr, n_items=cache.num_items, base_scratch_slot=cache.slot_base + cache.num_resident
    )

    touched_items: set[int] = set()
    touched_slots: set[int] = set()
    limit = cache.num_resident if max_swaps is None else min(cache.num_resident, max_swaps)
    for _ in range(limit):
        best_e, best_e_score = _find_max_offloaded(
            cache, i2s=i2s, i2h=i2h, ew_list=ew_list, touched_items=touched_items
        )
        if best_e < 0:
            break
        best_s, best_s_score = _find_min_victim(s2i, ew_list, touched_slots)
        if best_s < 0:
            break
        occ = s2i[best_s]
        if occ >= 0 and not (best_e_score > best_s_score * float(hysteresis)):
            break
        touched_slots.add(best_s)
        touched_items.add(best_e)
        if occ >= 0:
            touched_items.add(occ)
        _apply_promote_to_slot(
            cache, challenger=best_e, target_slot=best_s, i2s=i2s, i2h=i2h, s2i=s2i
        )

    item_to_slot.copy_(torch.tensor(i2s, dtype=torch.int32, device=dev))
    item_to_host.copy_(torch.tensor(i2h, dtype=torch.int32, device=dev))
    slot_to_item.copy_(torch.tensor(s2i, dtype=torch.int32, device=dev))
    scratch_items.copy_(torch.tensor(scr, dtype=torch.int32, device=dev))


__all__ = ["cache_fetch_reference_", "cache_rebalance_reference_"]
