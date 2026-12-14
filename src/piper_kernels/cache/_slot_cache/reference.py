"""Authoritative pure-PyTorch reference oracles for ``piper_kernels.cache`` parity tests."""

from __future__ import annotations

import struct
from collections.abc import Callable, Sequence

import torch

from .._cache import SlotCache, TieredSlab
from .ops import WavePlan
from .validation import (
    EWMA_META_LEN,
    EWMA_RENORM_THRESH,
    EWMA_SAMPLE_K,
    S3_FIFO_META_LEN,
    s3_fifo_ring_layout,
)


def _f32(value: float) -> float:
    return float(struct.unpack("<f", struct.pack("<f", float(value)))[0])


def _advance_ewma_inv_scale(
    ew: torch.Tensor, raw_inv_bits: int, decay: float
) -> tuple[torch.Tensor, float, int]:
    """Mirror global inverse-scale decay & rare renorm in ``slot_cache_ewma_fetch_kernel``."""
    raw_inv = float(struct.unpack("<d", struct.pack("<q", int(raw_inv_bits)))[0])
    inv_prev = 1.0 if raw_inv == 0.0 else raw_inv
    if decay != 1.0:
        decay_f32 = _f32(decay)
        if inv_prev > EWMA_RENORM_THRESH * decay_f32:
            scale_down = torch.tensor(decay_f32 / inv_prev, dtype=torch.float32)
            ew = ew * scale_down
            inv_sc = 1.0
        else:
            inv_sc = inv_prev * (1.0 / decay_f32)
    else:
        inv_sc = inv_prev
    return ew, inv_sc, int(struct.unpack("<q", struct.pack("<d", inv_sc))[0])


def _sample_tier_candidates_ref(
    *, cur_step: int, lo: int, tier_len: int, cand_ord: int, tier_id: int
) -> list[int]:
    if tier_len <= EWMA_SAMPLE_K:
        return list(range(lo, lo + tier_len))
    c1, c2, c3 = 0x9E3779B9, 0x85EBCA6B, 0xC2B2AE35
    seed_u = (
        (((cur_step & 0xFFFFFFFF) * c1) & 0xFFFFFFFF)
        ^ (((cand_ord & 0xFFFFFFFF) * c2) & 0xFFFFFFFF)
        ^ (((tier_id & 0xFFFFFFFF) * c3) & 0xFFFFFFFF)
    )
    candidates: list[int] = []
    for lane in range(EWMA_SAMPLE_K):
        x = (seed_u + lane * c1) & 0xFFFFFFFF
        x ^= x >> 16
        x = (x * c2) & 0xFFFFFFFF
        x ^= x >> 13
        x = (x * c3) & 0xFFFFFFFF
        x ^= x >> 16
        candidates.append(lo + ((x * tier_len) >> 32))
    return candidates


def _min_unpinned_slot(
    slots: Sequence[int],
    slot_items: list[int],
    ew_list: list[float],
    is_pinned: Callable[[int], bool],
) -> tuple[int, float]:
    best_slot = -1
    best_score = float("inf")
    for s in slots:
        if is_pinned(s):
            continue
        occ = slot_items[s]
        sc = float("-inf") if occ < 0 else ew_list[occ]
        if sc < best_score or (sc == best_score and (best_slot < 0 or s < best_slot)):
            best_score = sc
            best_slot = s
    return best_slot, best_score


def _find_victim_sampled_ref(
    s2i: list[int],
    ew_list: list[float],
    pin_stamp: list[int],
    *,
    cur_step: int,
    lo: int,
    hi: int,
    empty_cursor: int,
    cand_ord: int,
    tier_id: int,
) -> tuple[int, float, int]:
    """Exact Python mirror of ``_find_victim_sampled`` in ``kernels/ewma.py``."""
    if lo >= hi:
        return -1, float("inf"), empty_cursor

    if empty_cursor < hi:
        for s in range(max(lo, empty_cursor), hi):
            if s2i[s] < 0:
                new_cursor = (s + 1) if lo <= empty_cursor else empty_cursor
                return s, float("-inf"), new_cursor
        if lo <= empty_cursor:
            empty_cursor = hi

    tier_len = hi - lo
    candidates = _sample_tier_candidates_ref(
        cur_step=cur_step, lo=lo, tier_len=tier_len, cand_ord=cand_ord, tier_id=tier_id
    )

    def _is_pinned(s: int) -> bool:
        return pin_stamp[s] == cur_step

    best_slot, best_score = _min_unpinned_slot(candidates, s2i, ew_list, _is_pinned)
    if best_slot >= 0 or tier_len <= EWMA_SAMPLE_K:
        return best_slot, best_score, empty_cursor
    fb_slot, fb_score = _min_unpinned_slot(range(lo, hi), s2i, ew_list, _is_pinned)
    return fb_slot, fb_score, empty_cursor


def _tier_ranges(cache: SlotCache) -> list[tuple[int, int, int, int]]:
    """Return ``[(host_lo, host_hi, res_lo, res_hi), ...]`` for each tier in ``cache``."""
    ranges: list[tuple[int, int, int, int]] = []
    h_cur = 0
    r_cur = 0
    for rc, hc in zip(cache.tier_resident_counts, cache.tier_host_counts, strict=True):
        ranges.append((h_cur, h_cur + hc, r_cur, r_cur + rc))
        h_cur += hc
        r_cur += rc
    return ranges


def _tier_for_host(cache: SlotCache, host_idx: int) -> tuple[int, int, int]:
    """Return ``(tier_id, res_lo, res_hi)`` for host slot ``host_idx``."""
    h_cur = 0
    r_cur = 0
    for t, (rc, hc) in enumerate(
        zip(cache.tier_resident_counts, cache.tier_host_counts, strict=True)
    ):
        if host_idx < h_cur + hc:
            return t, r_cur, r_cur + rc
        h_cur += hc
        r_cur += rc
    return 0, 0, cache.num_resident


def _slab_copy_bytes(slab: TieredSlab, tier_id: int) -> int:
    if slab.tier_slot_bytes is not None:
        return slab.tier_slot_bytes[tier_id]
    return slab.resolved_slot_bytes


def _copy_slab_1way(slab: TieredSlab, host_idx: int, dev_slot: int, *, tier_id: int = 0) -> None:
    nbytes = _slab_copy_bytes(slab, tier_id)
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


def _swap_slab_exclusive(
    slab: TieredSlab, host_idx: int, dev_slot: int, *, tier_id: int = 0
) -> None:
    nbytes = _slab_copy_bytes(slab, tier_id)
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


def _put_slab_row(slab: TieredSlab, src_row: torch.Tensor, host_idx: int, dev_slot: int) -> None:
    nbytes = slab.resolved_slot_bytes
    row = src_row[:nbytes]
    if dev_slot >= 0:
        if slab.device_offsets is not None:
            d_off = int(slab.device_offsets[dev_slot].item())
            slab.device[d_off : d_off + nbytes].copy_(row)
        else:
            slab.device[dev_slot, :nbytes].copy_(row)
    if host_idx >= 0:
        row_cpu = row.detach().cpu()
        if slab.host_offsets is not None:
            h_off = int(slab.host_offsets[host_idx].item())
            slab.host[h_off : h_off + nbytes].copy_(row_cpu)
        else:
            slab.host[host_idx, :nbytes].copy_(row_cpu)


def _clear_scratch_list(
    i2s: list[int],
    scr: list[int],
    *,
    n_items: int,
    base_scratch_slot: int,
    start: int = 0,
    count: int | None = None,
) -> None:
    lo = min(max(start, 0), len(scr))
    hi = len(scr) if count is None else min(lo + max(count, 0), len(scr))
    for j in range(lo, hi):
        prev = scr[j]
        if 0 <= prev < n_items and i2s[prev] == base_scratch_slot + j:
            i2s[prev] = -1
        scr[j] = -1


def _apply_promote_to_slot(
    cache: SlotCache,
    *,
    challenger: int,
    target_slot: int,
    i2s: list[int],
    i2h: list[int],
    s2i: list[int],
    tier_id: int = 0,
) -> None:
    h_idx = i2h[challenger]
    occ = s2i[target_slot]
    is_exclusive = cache.mode == "exclusive"
    if occ < 0:
        for slab in cache.slabs:
            _copy_slab_1way(slab, h_idx, target_slot, tier_id=tier_id)
        if is_exclusive:
            i2h[challenger] = -1
    else:
        i2s[occ] = -1
        if is_exclusive:
            for slab in cache.slabs:
                _swap_slab_exclusive(slab, h_idx, target_slot, tier_id=tier_id)
            i2h[occ] = h_idx
            i2h[challenger] = -1
        else:
            for slab in cache.slabs:
                _copy_slab_1way(slab, h_idx, target_slot, tier_id=tier_id)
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
    inv_sc_f32: float,
    can_promote: bool,
    can_scratch: bool,
) -> tuple[set[int], list[int]]:
    active_dev_slots: set[int] = set()
    seen_miss: set[int] = set()
    unique_cands: list[int] = []
    slot_base = cache.slot_base
    res_end = slot_base + cache.num_resident
    scr_end = res_end + cache.num_scratch
    tile_w = 512
    for base in range(0, len(req_flat), tile_w):
        tile_counts: dict[int, int] = {}
        for raw_e in req_flat[base : base + tile_w]:
            e = int(raw_e)
            if not (0 <= e < cache.num_items):
                continue
            cur_slot = i2s[e]
            is_res = slot_base <= cur_slot < res_end
            is_scr = res_end <= cur_slot < scr_end
            is_dev = is_res or is_scr
            h_valid = 0 <= i2h[e] < cache.num_host_slots
            if not (is_dev or h_valid):
                continue
            tile_counts[e] = tile_counts.get(e, 0) + 1
            if is_dev:
                active_dev_slots.add(cur_slot - slot_base)
            need_cand = (
                ((not is_dev) and (can_promote or can_scratch)) or (is_scr and can_promote)
            ) and h_valid
            if need_cand and e not in seen_miss:
                seen_miss.add(e)
                unique_cands.append(e)
        for e, cnt in tile_counts.items():
            hits[e] += cnt
            ew_list[e] = _f32(_f32(ew_list[e]) + _f32(_f32(float(cnt)) * inv_sc_f32))
    unique_cands.sort(key=lambda e: (-ew_list[e], e))
    return active_dev_slots, unique_cands


def _place_in_scratch(
    cache: SlotCache,
    *,
    item: int,
    i2s: list[int],
    i2h: list[int],
    scr: list[int],
    ew_list: list[float],
    pin_stamp: list[int],
    cur_step: int,
    tier_id: int = 0,
) -> bool:
    best_scr, _ = _min_unpinned_slot(
        range(cache.num_scratch),
        scr,
        ew_list,
        lambda j: pin_stamp[cache.num_resident + j] == cur_step,
    )
    if best_scr < 0:
        return False
    res_end = cache.slot_base + cache.num_resident
    occ_scr = scr[best_scr]
    if 0 <= occ_scr < cache.num_items and i2s[occ_scr] == res_end + best_scr:
        i2s[occ_scr] = -1
    local_s = cache.num_resident + best_scr
    for slab in cache.slabs:
        _copy_slab_1way(slab, i2h[item], local_s, tier_id=tier_id)
    pin_stamp[local_s] = cur_step
    scr[best_scr] = item
    i2s[item] = res_end + best_scr
    return True


def _run_ewma_fetch_promotions(
    cache: SlotCache,
    *,
    unique_cands: list[int],
    tables: tuple[list[int], list[int], list[int], list[int]],
    ew_list: list[float],
    pin_stamp: list[int],
    cur_step: int,
    empty_cursor: int,
    eff_max_promote: int,
    hysteresis: float,
) -> int:
    i2s, i2h, s2i, scr = tables
    promotes_done = 0
    can_promote_more = eff_max_promote > 0
    can_scratch = cache.num_scratch > 0
    res_end = cache.slot_base + cache.num_resident
    scr_end = res_end + cache.num_scratch
    hyst_f32 = _f32(hysteresis)
    multi_tier = cache._tier_table is not None

    for cand_ord, e in enumerate(unique_cands):
        if not (can_promote_more or can_scratch):
            break
        cur_s = i2s[e]
        in_scr = res_end <= cur_s < scr_end
        t_id, res_lo, res_hi = (
            _tier_for_host(cache, i2h[e]) if multi_tier else (0, 0, cache.num_resident)
        )
        promoted = False
        if can_promote_more and promotes_done < eff_max_promote:
            best_slot, best_score, empty_cursor = _find_victim_sampled_ref(
                s2i,
                ew_list,
                pin_stamp,
                cur_step=cur_step,
                lo=res_lo,
                hi=res_hi,
                empty_cursor=empty_cursor,
                cand_ord=cand_ord,
                tier_id=t_id,
            )
            if best_slot >= 0 and (s2i[best_slot] < 0 or ew_list[e] > _f32(best_score * hyst_f32)):
                if in_scr:
                    old_j = cur_s - res_end
                    scr[old_j] = -1
                    pin_stamp[cache.num_resident + old_j] = 0
                pin_stamp[best_slot] = cur_step
                _apply_promote_to_slot(
                    cache,
                    challenger=e,
                    target_slot=best_slot,
                    i2s=i2s,
                    i2h=i2h,
                    s2i=s2i,
                    tier_id=t_id,
                )
                promotes_done += 1
                if promotes_done >= eff_max_promote:
                    can_promote_more = False
                promoted = True
            elif not multi_tier:
                can_promote_more = False

        if (
            not promoted
            and not in_scr
            and can_scratch
            and not _place_in_scratch(
                cache,
                item=e,
                i2s=i2s,
                i2h=i2h,
                scr=scr,
                ew_list=ew_list,
                pin_stamp=pin_stamp,
                cur_step=cur_step,
                tier_id=t_id,
            )
        ):
            can_scratch = False
    return empty_cursor


def cache_fetch_reference_(
    requested_ids: torch.Tensor,
    cache: SlotCache,
    *,
    promote: bool = True,
    max_promote: int | None = None,
    decay: float = 0.99,
    hysteresis: float = 1.05,
) -> torch.Tensor:
    """Reference implementation of ``cache_fetch_`` for ``ewma`` and ``s3_fifo``."""
    if cache.policy == "s3_fifo":
        return _s3_fifo_fetch_reference_(
            requested_ids, cache, promote=promote, max_promote=max_promote
        )
    (
        item_to_slot,
        item_to_host,
        slot_to_item,
        scratch_items,
        ewma,
        hit_count,
        step,
        ewma_state,
    ) = cache.directory_tensors()
    dev = cache.device
    i2s = item_to_slot.detach().cpu().tolist()
    i2h = item_to_host.detach().cpu().tolist()
    s2i = slot_to_item.detach().cpu().tolist()
    scr = scratch_items.detach().cpu().tolist()
    ew = ewma.detach().cpu().to(torch.float32)
    hits = hit_count.detach().cpu().tolist()
    state_list = ewma_state.detach().cpu().tolist()
    req_flat = requested_ids.detach().cpu().reshape(-1).tolist()

    step.add_(1)
    cur_step = int(step.detach().cpu().item())
    ew, inv_sc, inv_bits = _advance_ewma_inv_scale(ew, state_list[0], decay)
    state_list[0] = inv_bits
    ew_list = ew.tolist()
    pin_stamp = [int(v) for v in state_list[EWMA_META_LEN:]]

    can_promote_init = (
        promote and cache.num_resident > 0 and (max_promote is None or max_promote > 0)
    )
    active_dev_slots, unique_cands = _score_active_requests(
        req_flat,
        cache=cache,
        i2s=i2s,
        i2h=i2h,
        ew_list=ew_list,
        hits=hits,
        inv_sc_f32=_f32(inv_sc),
        can_promote=can_promote_init,
        can_scratch=cache.num_scratch > 0,
    )
    if unique_cands or len(req_flat) > 512:
        for local_dev in active_dev_slots:
            pin_stamp[local_dev] = cur_step

    eff_max_promote = (
        (len(unique_cands) if max_promote is None else min(len(unique_cands), max_promote))
        if can_promote_init
        else 0
    )
    state_list[1] = _run_ewma_fetch_promotions(
        cache,
        unique_cands=unique_cands,
        tables=(i2s, i2h, s2i, scr),
        ew_list=ew_list,
        pin_stamp=pin_stamp,
        cur_step=cur_step,
        empty_cursor=int(state_list[1]),
        eff_max_promote=eff_max_promote,
        hysteresis=hysteresis,
    )
    state_list[EWMA_META_LEN:] = pin_stamp
    item_to_slot.copy_(torch.tensor(i2s, dtype=torch.int32, device=dev))
    item_to_host.copy_(torch.tensor(i2h, dtype=torch.int32, device=dev))
    slot_to_item.copy_(torch.tensor(s2i, dtype=torch.int32, device=dev))
    scratch_items.copy_(torch.tensor(scr, dtype=torch.int32, device=dev))
    ewma.copy_(torch.tensor(ew_list, dtype=torch.float32, device=dev))
    hit_count.copy_(torch.tensor(hits, dtype=torch.int64, device=dev))
    ewma_state.copy_(torch.tensor(state_list, dtype=torch.int64, device=dev))

    out_flat = [i2s[e] if 0 <= int(e) < cache.num_items else -1 for e in req_flat]
    return torch.tensor(out_flat, dtype=torch.int32, device=dev).view(requested_ids.shape)


def _find_max_offloaded(
    cache: SlotCache,
    *,
    i2s: list[int],
    i2h: list[int],
    ew_list: list[float],
    touched_items: set[int],
    h_lo: int = 0,
    h_hi: int | None = None,
) -> tuple[int, float]:
    best_e = -1
    best_score = float("-inf")
    slot_lo = cache.slot_base
    slot_hi = slot_lo + cache.num_resident
    end_h = cache.num_host_slots if h_hi is None else h_hi
    for e in range(cache.num_items):
        if e in touched_items or (slot_lo <= i2s[e] < slot_hi):
            continue
        if h_lo <= i2h[e] < end_h and ew_list[e] > best_score:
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
    (
        item_to_slot,
        item_to_host,
        slot_to_item,
        scratch_items,
        ewma,
        _hit_count,
        _step,
        _ewma_state,
    ) = cache.directory_tensors()
    dev = cache.device
    i2s = item_to_slot.detach().cpu().tolist()
    i2h = item_to_host.detach().cpu().tolist()
    s2i = slot_to_item.detach().cpu().tolist()
    scr = scratch_items.detach().cpu().tolist()
    ew_list = ewma.detach().cpu().tolist()

    res_end = cache.slot_base + cache.num_resident
    scr_end = res_end + cache.num_scratch
    touched_items: set[int] = set()
    touched_slots: set[int] = set()
    limit = cache.num_resident if max_swaps is None else min(cache.num_resident, max_swaps)
    ranges = _tier_ranges(cache)
    for _ in range(limit):
        best_e = -1
        best_e_score = float("-inf")
        best_s = -1
        best_t = 0
        for t, (h_lo, h_hi, r_lo, r_hi) in enumerate(ranges):
            if h_lo >= h_hi or r_lo >= r_hi:
                continue
            cand_s, cand_s_score = _min_unpinned_slot(
                range(r_lo, r_hi), s2i, ew_list, touched_slots.__contains__
            )
            if cand_s < 0:
                continue
            cand_e, cand_e_score = _find_max_offloaded(
                cache,
                i2s=i2s,
                i2h=i2h,
                ew_list=ew_list,
                touched_items=touched_items,
                h_lo=h_lo,
                h_hi=h_hi,
            )
            if cand_e < 0:
                continue
            occ = s2i[cand_s]
            if occ >= 0 and not (cand_e_score > cand_s_score * float(hysteresis)):
                continue
            if cand_e_score > best_e_score or (
                cand_e_score == best_e_score and (best_e < 0 or cand_e < best_e)
            ):
                best_e = cand_e
                best_e_score = cand_e_score
                best_s = cand_s
                best_t = t
        if best_e < 0:
            break
        occ = s2i[best_s]
        if res_end <= i2s[best_e] < scr_end:
            scr[i2s[best_e] - res_end] = -1
        touched_slots.add(best_s)
        touched_items.add(best_e)
        if occ >= 0:
            touched_items.add(occ)
        _apply_promote_to_slot(
            cache,
            challenger=best_e,
            target_slot=best_s,
            i2s=i2s,
            i2h=i2h,
            s2i=s2i,
            tier_id=best_t,
        )

    item_to_slot.copy_(torch.tensor(i2s, dtype=torch.int32, device=dev))
    item_to_host.copy_(torch.tensor(i2h, dtype=torch.int32, device=dev))
    slot_to_item.copy_(torch.tensor(s2i, dtype=torch.int32, device=dev))
    scratch_items.copy_(torch.tensor(scr, dtype=torch.int32, device=dev))


class _S3RefState:
    """Mutable host mirror of packed S3-FIFO state for exact bit-for-bit oracle parity."""

    def __init__(self, cache: SlotCache) -> None:
        (
            self.item_to_slot_t,
            self.item_to_host_t,
            self.slot_to_item_t,
            self.scratch_items_t,
            self.step_t,
            self.state_t,
            self.flags_t,
            self.stamp_t,
        ) = cache.directory_tensors()
        self.cache = cache
        self.i2s: list[int] = self.item_to_slot_t.detach().cpu().tolist()
        self.i2h: list[int] = self.item_to_host_t.detach().cpu().tolist()
        self.s2i: list[int] = self.slot_to_item_t.detach().cpu().tolist()
        self.scr: list[int] = self.scratch_items_t.detach().cpu().tolist()
        self.state: list[int] = self.state_t.detach().cpu().tolist()
        self.flags: list[int] = self.flags_t.detach().cpu().tolist()
        self.stamp: list[int] = self.stamp_t.detach().cpu().tolist()
        self.small_cap, self.main_cap, self.ghost_cap, rings_len = s3_fifo_ring_layout(
            cache.num_resident
        )
        self.free_off = S3_FIFO_META_LEN
        self.small_off = self.free_off + cache.num_resident
        self.main_off = self.small_off + self.small_cap
        self.ghost_off = self.small_off + cache.num_resident
        self.gpos_off = self.free_off + rings_len
        self.main_all_pinned = False
        self.step_t.add_(1)
        self.cur_step = int(self.step_t.item())
        _clear_scratch_list(
            self.i2s,
            self.scr,
            n_items=cache.num_items,
            base_scratch_slot=cache.slot_base + cache.num_resident,
            count=self.state[10],
        )
        self.state[10] = 0

    def _ring_push(self, val: int, off: int, cap: int, mb: int) -> None:
        self.state[off + self.state[mb + 1]] = val
        self.state[mb + 1] = (self.state[mb + 1] + 1) % cap
        self.state[mb + 2] += 1

    def _ring_pop(self, off: int, cap: int, mb: int) -> int:
        val = self.state[off + self.state[mb]]
        self.state[mb] = (self.state[mb] + 1) % cap
        self.state[mb + 2] -= 1
        return val

    def ghost_push(self, item_e: int) -> None:
        if self.ghost_cap <= 0:
            return
        old_pos = self.state[self.gpos_off + item_e]
        if 0 <= old_pos < self.ghost_cap:
            self.state[self.ghost_off + old_pos] = -1
        if self.state[8] >= self.ghost_cap:
            g_head = self.state[6]
            ev_g = self._ring_pop(self.ghost_off, self.ghost_cap, 6)
            if 0 <= ev_g < self.cache.num_items and self.state[self.gpos_off + ev_g] == g_head:
                self.state[self.gpos_off + ev_g] = -1
        g_tail = self.state[7]
        self._ring_push(item_e, self.ghost_off, self.ghost_cap, 6)
        self.state[self.gpos_off + item_e] = g_tail

    def evict_main(self) -> int:
        if self.main_all_pinned or self.main_cap <= 0 or self.state[5] <= 0:
            return -1
        m_len0 = self.state[5]
        pinned_run = 0
        for _ in range(4 * m_len0):
            if pinned_run >= m_len0:
                break
            v = self._ring_pop(self.main_off, self.main_cap, 3)
            if (self.stamp[v] >> 2) == self.cur_step:
                self._ring_push(v, self.main_off, self.main_cap, 3)
                pinned_run += 1
            else:
                pinned_run = 0
                if (self.stamp[v] & 3) > 0:
                    self.stamp[v] -= 1
                    self._ring_push(v, self.main_off, self.main_cap, 3)
                else:
                    return v
        self.main_all_pinned = True
        return -1

    def evict_small(self) -> tuple[int, bool]:
        if self.small_cap <= 0:
            return -1, False
        for _ in range(self.state[2]):
            v = self._ring_pop(self.small_off, self.small_cap, 0)
            if (self.stamp[v] >> 2) == self.cur_step:
                self._ring_push(v, self.small_off, self.small_cap, 0)
            elif (self.stamp[v] & 3) == 0:
                return v, True
            else:
                mv = self.evict_main()
                if mv >= 0:
                    self.stamp[v] &= ~3
                    self._ring_push(v, self.main_off, self.main_cap, 3)
                    return mv, False
                self._ring_push(v, self.small_off, self.small_cap, 0)
        return -1, False

    def _admit_warmup(self, want_main: bool) -> int:
        self.state[9] -= 1
        v = self.state[self.free_off + self.state[9]]
        if want_main and self.main_cap > 0:
            if self.state[5] < self.main_cap:
                self._ring_push(v, self.main_off, self.main_cap, 3)
            else:
                self._ring_push(v, self.small_off, self.small_cap, 0)
        elif self.small_cap > 0:
            if self.state[2] < self.small_cap:
                self._ring_push(v, self.small_off, self.small_cap, 0)
            else:
                old_s = self._ring_pop(self.small_off, self.small_cap, 0)
                self.stamp[old_s] &= ~3
                self._ring_push(old_s, self.main_off, self.main_cap, 3)
                self._ring_push(v, self.small_off, self.small_cap, 0)
        else:
            self._ring_push(v, self.main_off, self.main_cap, 3)
        return v

    def _admit_evict(self, *, prefer_main: bool) -> tuple[int, bool]:
        order = (True, False) if prefer_main else (False, True)
        for use_main in order:
            if use_main and self.main_cap > 0:
                v = self.evict_main()
                if v >= 0:
                    self._ring_push(v, self.main_off, self.main_cap, 3)
                    return v, False
            elif not use_main and self.small_cap > 0:
                v, rec_g = self.evict_small()
                if v >= 0:
                    self._ring_push(v, self.small_off, self.small_cap, 0)
                    return v, rec_g
        return -1, False

    def admit_slot(self, want_main: bool) -> tuple[int, bool]:
        if self.state[9] > 0:
            return self._admit_warmup(want_main), False
        return self._admit_evict(prefer_main=want_main)

    def commit_admit(self, e: int, *, transfer_from_host: bool) -> int:
        g_pos = self.state[self.gpos_off + e]
        want_main = 0 <= g_pos < self.ghost_cap
        v, rec_g = self.admit_slot(want_main)
        if v < 0:
            return -1
        if want_main:
            self.state[self.ghost_off + g_pos] = -1
            self.state[self.gpos_off + e] = -1
        occ_v = self.s2i[v]
        if occ_v >= 0 and rec_g:
            self.ghost_push(occ_v)
        if transfer_from_host:
            _apply_promote_to_slot(
                self.cache,
                challenger=e,
                target_slot=v,
                i2s=self.i2s,
                i2h=self.i2h,
                s2i=self.s2i,
            )
        else:
            if occ_v >= 0:
                self.i2s[occ_v] = -1
            self.s2i[v] = e
            self.i2s[e] = self.cache.slot_base + v
        self.stamp[v] = self.cur_step << 2
        return v

    def flush(self) -> None:
        dev = self.cache.device
        self.item_to_slot_t.copy_(torch.tensor(self.i2s, dtype=torch.int32, device=dev))
        self.item_to_host_t.copy_(torch.tensor(self.i2h, dtype=torch.int32, device=dev))
        self.slot_to_item_t.copy_(torch.tensor(self.s2i, dtype=torch.int32, device=dev))
        self.scratch_items_t.copy_(torch.tensor(self.scr, dtype=torch.int32, device=dev))
        self.state_t.copy_(torch.tensor(self.state, dtype=torch.int32, device=dev))
        self.flags_t.copy_(torch.tensor(self.flags, dtype=torch.uint8, device=dev))
        self.stamp_t.copy_(torch.tensor(self.stamp, dtype=torch.int64, device=dev))


def _s3_fifo_fetch_reference_(
    requested_ids: torch.Tensor,
    cache: SlotCache,
    *,
    promote: bool = True,
    max_promote: int | None = None,
) -> torch.Tensor:
    st = _S3RefState(cache)
    req_flat = requested_ids.detach().cpu().reshape(-1).tolist()
    slot_lo = cache.slot_base
    slot_hi = slot_lo + cache.num_resident
    seen_miss: set[int] = set()
    misses: list[int] = []

    for raw_e in req_flat:
        e = int(raw_e)
        if not (0 <= e < cache.num_items):
            continue
        cur_slot = st.i2s[e]
        if slot_lo <= cur_slot < slot_hi:
            local_v = cur_slot - slot_lo
            if (st.stamp[local_v] >> 2) != st.cur_step:
                st.stamp[local_v] = (st.cur_step << 2) | min((st.stamp[local_v] & 3) + 1, 3)
        elif 0 <= st.i2h[e] < cache.num_host_slots and e not in seen_miss:
            seen_miss.add(e)
            misses.append(e)

    eff_max = len(misses) if max_promote is None else min(len(misses), max_promote)
    promotes_done = 0
    scratch_used = 0
    for e in misses:
        promoted = False
        if (
            promote
            and cache.num_resident > 0
            and promotes_done < eff_max
            and st.commit_admit(e, transfer_from_host=True) >= 0
        ):
            promotes_done += 1
            promoted = True
        if not promoted and scratch_used < cache.num_scratch:
            local_s = cache.num_resident + scratch_used
            for slab in cache.slabs:
                _copy_slab_1way(slab, st.i2h[e], local_s)
            st.scr[scratch_used] = e
            st.i2s[e] = cache.slot_base + local_s
            scratch_used += 1

    st.state[10] = scratch_used
    st.flush()
    out_flat = [st.i2s[int(e)] if 0 <= int(e) < cache.num_items else -1 for e in req_flat]
    return torch.tensor(out_flat, dtype=torch.int32, device=cache.device).view(requested_ids.shape)


def cache_put_reference_(
    item_ids: torch.Tensor,
    cache: SlotCache,
    sources: Sequence[torch.Tensor],
    *,
    admit: bool = True,
) -> torch.Tensor:
    """Reference implementation of ``cache_put_`` for ``s3_fifo`` + ``inclusive``."""
    st = _S3RefState(cache)
    ids_flat = item_ids.detach().cpu().reshape(-1).tolist()
    slot_lo = cache.slot_base
    slot_hi = slot_lo + cache.num_resident

    seen: set[int] = set()
    dedup: list[tuple[int, int]] = []
    for i in range(len(ids_flat) - 1, -1, -1):
        e = int(ids_flat[i])
        if 0 <= e < cache.num_items and e not in seen:
            seen.add(e)
            dedup.append((e, i))
            cur_slot = st.i2s[e]
            if slot_lo <= cur_slot < slot_hi:
                local_v = cur_slot - slot_lo
                st.stamp[local_v] = (st.cur_step << 2) | (st.stamp[local_v] & 3)

    for e, src_i in reversed(dedup):
        h_idx = st.i2h[e]
        h_valid = 0 <= h_idx < cache.num_host_slots
        cur_slot = st.i2s[e]
        target_v = -1
        if slot_lo <= cur_slot < slot_hi:
            target_v = cur_slot - slot_lo
            st.stamp[target_v] = (st.cur_step << 2) | (st.stamp[target_v] & 3)
        elif admit and cache.num_resident > 0 and h_valid:
            target_v = st.commit_admit(e, transfer_from_host=False)

        if target_v >= 0 or h_valid:
            for slab, src in zip(cache.slabs, sources, strict=True):
                _put_slab_row(slab, src[src_i], h_idx if h_valid else -1, target_v)

    st.flush()
    out_flat = [st.i2s[int(e)] if 0 <= int(e) < cache.num_items else -1 for e in ids_flat]
    return torch.tensor(out_flat, dtype=torch.int32, device=cache.device).view(item_ids.shape)


def cache_plan_waves_reference_(
    requested_ids: torch.Tensor,
    cache: SlotCache,
    *,
    update_stats: bool = True,
    decay: float = 0.99,
) -> WavePlan:
    """Reference implementation of ``cache_plan_waves_``."""
    dev = cache.device
    i2s = cache.item_to_slot.detach().cpu().tolist()
    i2h = cache.item_to_host.detach().cpu().tolist()
    if cache.num_scratch > 0:
        scr = cache._scratch_items.detach().cpu().tolist()
        _clear_scratch_list(
            i2s,
            scr,
            n_items=cache.num_items,
            base_scratch_slot=cache.slot_base + cache.num_resident,
            count=cache.num_scratch,
        )
        cache.item_to_slot.copy_(torch.tensor(i2s, dtype=torch.int32, device=dev))
        cache._scratch_items.copy_(torch.tensor(scr, dtype=torch.int32, device=dev))
    req_flat = requested_ids.detach().cpu().reshape(-1).tolist()

    counts = [0] * cache.num_items
    for raw_e in req_flat:
        e = int(raw_e)
        if 0 <= e < cache.num_items:
            counts[e] += 1

    slot_lo = cache.slot_base
    slot_hi = slot_lo + cache.num_resident + cache.num_scratch
    if update_stats:
        ewma_t, hit_count_t, ewma_state_t = cache._policy_tensors
        cache._step.add_(1)
        ew = ewma_t.detach().cpu().to(torch.float32)
        raw_inv_bits = int(ewma_state_t[0].detach().cpu().item())
        ew, inv_sc, inv_bits = _advance_ewma_inv_scale(ew, raw_inv_bits, decay)
        inv_sc_f32 = _f32(inv_sc)
        ew_list = ew.tolist()
        hits = hit_count_t.detach().cpu().tolist()
        for e in range(cache.num_items):
            is_dev = slot_lo <= i2s[e] < slot_hi
            h_valid = 0 <= i2h[e] < cache.num_host_slots
            if (is_dev or h_valid) and counts[e] > 0:
                hits[e] += counts[e]
                ew_list[e] = _f32(_f32(ew_list[e]) + _f32(_f32(float(counts[e])) * inv_sc_f32))
        ewma_t.copy_(torch.tensor(ew_list, dtype=torch.float32, device=dev))
        hit_count_t.copy_(torch.tensor(hits, dtype=torch.int64, device=dev))
        ewma_state_t[:1].fill_(inv_bits)

    misses = [
        e
        for e in range(cache.num_items)
        if counts[e] > 0 and i2s[e] < 0 and 0 <= i2h[e] < cache.num_host_slots
    ]
    miss_cap = min(len(req_flat), cache.num_items)
    padded = misses + [-1] * (miss_cap - len(misses))
    return WavePlan(
        miss_items=torch.tensor(padded, dtype=torch.int32, device=dev),
        num_misses=torch.tensor([len(misses)], dtype=torch.int32, device=dev),
    )


def cache_stage_wave_reference_(
    plan: WavePlan,
    cache: SlotCache,
    wave: int,
    *,
    out: torch.Tensor | None = None,
    double_buffer: bool = False,
) -> torch.Tensor:
    """Reference implementation of ``cache_stage_wave_``."""
    if double_buffer and (cache.num_scratch < 2 or cache.num_scratch % 2 != 0):
        raise ValueError(
            "cache_stage_wave_reference_ with double_buffer=True requires even num_scratch >= 2"
        )
    dev = cache.device
    buf_size = cache.num_scratch // 2 if double_buffer else cache.num_scratch
    buf_offset = (wave & 1) * buf_size if double_buffer else 0
    wave_list = [-1] * cache.num_items
    max_misses = min(int(plan.miss_items.shape[0]), cache.num_items)
    total = max(0, min(int(plan.num_misses.detach().cpu().item()), max_misses))
    start = wave * buf_size
    if start >= total:
        res_t = torch.tensor(wave_list, dtype=torch.int32, device=dev)
        if out is not None:
            out.copy_(res_t)
            return out
        return res_t

    i2s = cache.item_to_slot.detach().cpu().tolist()
    i2h = cache.item_to_host.detach().cpu().tolist()
    scr = cache._scratch_items.detach().cpu().tolist()
    miss_list = plan.miss_items.detach().cpu().tolist()
    _clear_scratch_list(
        i2s,
        scr,
        n_items=cache.num_items,
        base_scratch_slot=cache.slot_base + cache.num_resident,
        start=buf_offset,
        count=buf_size,
    )

    multi_tier = cache._tier_table is not None
    count = min(total - start, buf_size)
    staged = 0
    for j in range(count):
        e = int(miss_list[start + j])
        if not (0 <= e < cache.num_items):
            continue
        h_idx = i2h[e]
        if 0 <= h_idx < cache.num_host_slots and i2s[e] < 0 and wave_list[e] < 0:
            t_id = _tier_for_host(cache, h_idx)[0] if multi_tier else 0
            local_s = cache.num_resident + buf_offset + staged
            global_s = cache.slot_base + local_s
            for slab in cache.slabs:
                _copy_slab_1way(slab, h_idx, local_s, tier_id=t_id)
            wave_list[e] = global_s
            staged += 1

    cache.item_to_slot.copy_(torch.tensor(i2s, dtype=torch.int32, device=dev))
    cache._scratch_items.copy_(torch.tensor(scr, dtype=torch.int32, device=dev))
    res_t = torch.tensor(wave_list, dtype=torch.int32, device=dev)
    if out is not None:
        out.copy_(res_t)
        return out
    return res_t


__all__ = [
    "cache_fetch_reference_",
    "cache_plan_waves_reference_",
    "cache_put_reference_",
    "cache_rebalance_reference_",
    "cache_stage_wave_reference_",
]
