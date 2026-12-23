"""Authoritative pure-PyTorch reference oracles for ``piper_kernels.cache`` parity tests."""

from __future__ import annotations

import struct
from collections.abc import Callable, Sequence

import torch

from .._cache import SlotDirectory
from .ops import ExchangePlan
from .validation import (
    EWMA_META_LEN,
    EWMA_RENORM_THRESH,
    EWMA_SAMPLE_K,
    S3_FIFO_META_LEN,
    resolve_fetch_plan_limits,
    s3_fifo_ring_layout,
)


def _f32(value: float) -> float:
    return float(struct.unpack("<f", struct.pack("<f", float(value)))[0])


def _advance_ewma_inv_scale(
    ew: torch.Tensor, raw_inv_bits: int, decay: float
) -> tuple[torch.Tensor, float, int]:
    """Mirror global inverse-scale decay & rare renorm in ``kernels/directory.py``."""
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
    """Exact Python mirror of ``_find_victim_sampled`` in ``kernels/directory.py``."""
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


def _copy_or_return_plan_tensor(
    values: list[int], *, out: torch.Tensor | None, device: torch.device
) -> torch.Tensor:
    src = torch.tensor(values, dtype=torch.int32, device=device)
    if out is not None:
        out.copy_(src)
        return out
    return src


class _S3RefState:
    """Mutable host mirror of packed host-less S3-FIFO state for exact bit-for-bit parity."""

    def __init__(self, directory: SlotDirectory) -> None:
        (
            self.item_to_slot_t,
            self.slot_to_item_t,
            self.scratch_items_t,
            self.step_t,
            self.state_t,
            self.flags_t,
            self.stamp_t,
        ) = directory.directory_tensors()
        self.directory = directory
        self.i2s: list[int] = self.item_to_slot_t.detach().cpu().tolist()
        self.s2i: list[int] = self.slot_to_item_t.detach().cpu().tolist()
        self.scr: list[int] = self.scratch_items_t.detach().cpu().tolist()
        self.state: list[int] = self.state_t.detach().cpu().tolist()
        self.flags: list[int] = self.flags_t.detach().cpu().tolist()
        self.stamp: list[int] = self.stamp_t.detach().cpu().tolist()
        self.small_cap, self.main_cap, self.ghost_cap, rings_len = s3_fifo_ring_layout(
            directory.num_resident
        )
        self.free_off = S3_FIFO_META_LEN
        self.small_off = self.free_off + directory.num_resident
        self.main_off = self.small_off + self.small_cap
        self.ghost_off = self.small_off + directory.num_resident
        self.gpos_off = self.free_off + rings_len
        self.main_all_pinned = False
        self.step_t.add_(1)
        self.cur_step = int(self.step_t.item())
        _clear_scratch_list(
            self.i2s,
            self.scr,
            n_items=directory.num_items,
            base_scratch_slot=directory.slot_base + directory.num_resident,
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
            if 0 <= ev_g < self.directory.num_items and self.state[self.gpos_off + ev_g] == g_head:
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

    def commit_admit(self, e: int) -> tuple[int, int]:
        """Admit item ``e`` into a resident slot, returning ``(local_slot, evicted_occupant)``."""
        g_pos = self.state[self.gpos_off + e]
        want_main = 0 <= g_pos < self.ghost_cap
        v, rec_g = self.admit_slot(want_main)
        if v < 0:
            return -1, -1
        if want_main:
            self.state[self.ghost_off + g_pos] = -1
            self.state[self.gpos_off + e] = -1
        occ_v = self.s2i[v]
        if occ_v >= 0 and rec_g:
            self.ghost_push(occ_v)
        if occ_v >= 0:
            self.i2s[occ_v] = -1
        self.s2i[v] = e
        self.i2s[e] = self.directory.slot_base + v
        self.stamp[v] = self.cur_step << 2
        return v, occ_v

    def flush(self) -> None:
        dev = self.directory.device
        self.item_to_slot_t.copy_(torch.tensor(self.i2s, dtype=torch.int32, device=dev))
        self.slot_to_item_t.copy_(torch.tensor(self.s2i, dtype=torch.int32, device=dev))
        self.scratch_items_t.copy_(torch.tensor(self.scr, dtype=torch.int32, device=dev))
        self.state_t.copy_(torch.tensor(self.state, dtype=torch.int32, device=dev))
        self.flags_t.copy_(torch.tensor(self.flags, dtype=torch.uint8, device=dev))
        self.stamp_t.copy_(torch.tensor(self.stamp, dtype=torch.int64, device=dev))


def _pack_fetch_plan_outputs(
    plans: tuple[list[int], list[int], list[int]],
    *,
    i2s: list[int],
    req_flat: list[int],
    req_shape: torch.Size,
    subrange: tuple[int, int],
    max_plan: int,
    record_evictions: bool,
    out_bufs: tuple[
        torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None
    ],
    num_resident: int,
    device: torch.device,
) -> ExchangePlan:
    fetch_out, dst_out, evict_out = plans
    item_offset, cnt = subrange
    out_fetch_items, out_dst_slots, out_evict_items, out_num_ops = out_bufs
    n_m = len(fetch_out)
    pad = [-1] * (max_plan - n_m)
    m_pad = _copy_or_return_plan_tensor(fetch_out + pad, out=out_fetch_items, device=device)
    d_pad = _copy_or_return_plan_tensor(dst_out + pad, out=out_dst_slots, device=device)
    want_evict = record_evictions or out_evict_items is not None
    ev_pad = (
        _copy_or_return_plan_tensor(evict_out + pad, out=out_evict_items, device=device)
        if want_evict
        else None
    )
    n_t = _copy_or_return_plan_tensor([n_m], out=out_num_ops, device=device)
    out_flat = [i2s[int(r) + item_offset] if 0 <= int(r) < cnt else -1 for r in req_flat]
    slot_ids = torch.tensor(out_flat, dtype=torch.int32, device=device).view(req_shape)
    return ExchangePlan(
        num_ops=n_t,
        slot_ids=slot_ids,
        fetch_items=m_pad,
        evict_items=ev_pad,
        dst_slots=d_pad,
        num_resident=num_resident,
    )


def _resolve_ref_fetch_limits(
    req_len: int,
    cnt: int,
    directory: SlotDirectory,
    *,
    promote: bool,
    max_promote: int | None,
    max_ops: int | None,
    out_bufs: tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None],
) -> tuple[int, int, int]:
    """Return ``(eff_max_promote, default_cap, max_plan)`` for reference fetch oracles."""
    eff_max, default_cap = resolve_fetch_plan_limits(
        req_len,
        cnt,
        num_resident=directory.num_resident,
        num_scratch=directory.num_scratch,
        promote=promote,
        max_promote=-1 if max_promote is None else max_promote,
        max_ops=-1 if max_ops is None else max_ops,
    )
    cap_int = int(default_cap)
    max_plan = next((int(b.shape[0]) for b in out_bufs if b is not None), cap_int)
    return int(eff_max), cap_int, max_plan


def _s3_fifo_plan_fetch_reference_(  # noqa: PLR0913 - mirrors public cache_plan_fetch_ signature
    requested_ids: torch.Tensor,
    directory: SlotDirectory,
    *,
    item_offset: int,
    item_count: int | None,
    promote: bool,
    max_promote: int | None,
    max_ops: int | None,
    record_evictions: bool,
    out_fetch_items: torch.Tensor | None,
    out_dst_slots: torch.Tensor | None,
    out_evict_items: torch.Tensor | None,
    out_num_ops: torch.Tensor | None,
) -> ExchangePlan:
    dev = directory.device
    cnt = (directory.num_items - item_offset) if item_count is None else item_count
    st = _S3RefState(directory)
    req_flat = requested_ids.detach().cpu().reshape(-1).tolist()
    slot_lo = directory.slot_base
    slot_hi = slot_lo + directory.num_resident
    eff_max, default_cap, max_plan = _resolve_ref_fetch_limits(
        len(req_flat),
        cnt,
        directory,
        promote=promote,
        max_promote=max_promote,
        max_ops=max_ops,
        out_bufs=(out_fetch_items, out_dst_slots, out_evict_items),
    )

    seen_miss: set[int] = set()
    misses: list[int] = []
    for raw_e in req_flat:
        r = int(raw_e)
        if not (0 <= r < cnt):
            continue
        e = r + item_offset
        cur_slot = st.i2s[e]
        if slot_lo <= cur_slot < slot_hi:
            local_v = cur_slot - slot_lo
            if (st.stamp[local_v] >> 2) != st.cur_step:
                st.stamp[local_v] = (st.cur_step << 2) | min((st.stamp[local_v] & 3) + 1, 3)
        elif e not in seen_miss:
            seen_miss.add(e)
            misses.append(e)

    promotes_done = 0
    scratch_used = 0
    miss_out: list[int] = []
    dst_out: list[int] = []
    evict_out: list[int] = []
    for e in misses:
        if len(miss_out) >= default_cap:
            break
        promoted = False
        if promote and directory.num_resident > 0 and promotes_done < eff_max:
            v, occ = st.commit_admit(e)
            if v >= 0:
                miss_out.append(e)
                dst_out.append(v)
                evict_out.append(occ)
                promotes_done += 1
                promoted = True
        if not promoted and scratch_used < directory.num_scratch:
            local_s = directory.num_resident + scratch_used
            st.scr[scratch_used] = e
            st.i2s[e] = directory.slot_base + local_s
            miss_out.append(e)
            dst_out.append(local_s)
            evict_out.append(-1)
            scratch_used += 1

    st.state[10] = scratch_used
    st.flush()
    return _pack_fetch_plan_outputs(
        (miss_out, dst_out, evict_out),
        i2s=st.i2s,
        req_flat=req_flat,
        req_shape=requested_ids.shape,
        subrange=(item_offset, cnt),
        max_plan=max_plan,
        record_evictions=record_evictions,
        out_bufs=(out_fetch_items, out_dst_slots, out_evict_items, out_num_ops),
        num_resident=directory.num_resident,
        device=dev,
    )


def cache_plan_put_reference_(
    item_ids: torch.Tensor,
    directory: SlotDirectory,
    *,
    item_offset: int = 0,
    item_count: int | None = None,
    admit: bool = True,
    out_src_indices: torch.Tensor | None = None,
    out_dst_slots: torch.Tensor | None = None,
    out_evict_items: torch.Tensor | None = None,
    out_num_ops: torch.Tensor | None = None,
) -> ExchangePlan:
    """Reference implementation of ``cache_plan_put_`` for host-less S3-FIFO ``SlotDirectory``."""
    dev = directory.device
    cnt = (directory.num_items - item_offset) if item_count is None else item_count
    st = _S3RefState(directory)
    ids_flat = item_ids.detach().cpu().reshape(-1).tolist()
    slot_lo = directory.slot_base
    slot_hi = slot_lo + directory.num_resident

    default_cap = min(len(ids_flat), cnt)
    max_plan = (
        int(out_src_indices.shape[0])
        if out_src_indices is not None
        else (
            int(out_dst_slots.shape[0])
            if out_dst_slots is not None
            else (int(out_evict_items.shape[0]) if out_evict_items is not None else default_cap)
        )
    )

    seen: set[int] = set()
    dedup_rev: list[tuple[int, int]] = []
    for i in range(len(ids_flat) - 1, -1, -1):
        r = int(ids_flat[i])
        if not (0 <= r < cnt):
            continue
        e = r + item_offset
        if e not in seen:
            seen.add(e)
            dedup_rev.append((e, i))
            cur_slot = st.i2s[e]
            if slot_lo <= cur_slot < slot_hi:
                local_v = cur_slot - slot_lo
                st.stamp[local_v] = (st.cur_step << 2) | (st.stamp[local_v] & 3)

    src_out: list[int] = []
    dst_out: list[int] = []
    evict_out: list[int] = []
    for e, src_i in reversed(dedup_rev):
        cur_slot = st.i2s[e]
        if slot_lo <= cur_slot < slot_hi:
            target_v = cur_slot - slot_lo
            st.stamp[target_v] = (st.cur_step << 2) | (st.stamp[target_v] & 3)
            evict_id = -1
        elif admit and directory.num_resident > 0:
            target_v, occ = st.commit_admit(e)
            evict_id = occ if target_v >= 0 else e
        else:
            target_v = -1
            evict_id = e
        src_out.append(src_i)
        dst_out.append(target_v)
        evict_out.append(evict_id)

    st.flush()
    n_ops = len(src_out)
    s_pad = _copy_or_return_plan_tensor(
        src_out + [-1] * (max_plan - n_ops), out=out_src_indices, device=dev
    )
    d_pad = _copy_or_return_plan_tensor(
        dst_out + [-1] * (max_plan - n_ops), out=out_dst_slots, device=dev
    )
    e_pad = _copy_or_return_plan_tensor(
        evict_out + [-1] * (max_plan - n_ops), out=out_evict_items, device=dev
    )
    n_t = _copy_or_return_plan_tensor([n_ops], out=out_num_ops, device=dev)
    out_flat = [st.i2s[int(r) + item_offset] if 0 <= int(r) < cnt else -1 for r in ids_flat]
    slot_ids = torch.tensor(out_flat, dtype=torch.int32, device=dev).view(item_ids.shape)
    return ExchangePlan(
        num_ops=n_t,
        slot_ids=slot_ids,
        evict_items=e_pad,
        src_indices=s_pad,
        dst_slots=d_pad,
        num_resident=directory.num_resident,
    )


def _directory_tier_ranges(directory: SlotDirectory) -> list[tuple[int, int]]:
    ranges: list[tuple[int, int]] = []
    cur = 0
    for rc in directory.tier_resident_counts:
        ranges.append((cur, cur + rc))
        cur += rc
    return ranges


def _score_directory_fetch_tiles(  # noqa: PLR0913 - internal reference oracle helper
    req_flat: list[int],
    *,
    item_offset: int,
    cnt: int,
    i2s: list[int],
    ew_list: list[float],
    pin_stamp: list[int],
    item_tier: list[int] | None,
    num_tiers: int,
    slot_lo: int,
    scr_end: int,
    cur_step: int,
    inv_sc_f32: float,
    can_stage: bool,
) -> list[int]:
    """Score owned items in 512-element tiles and return sorted unique miss candidates."""
    seen_cand: set[int] = set()
    candidates: list[int] = []
    tile_step = 512
    multi_tile = len(req_flat) > tile_step
    pending_pins: list[int] = []
    for q_base in range(0, len(req_flat), tile_step):
        tile_counts: dict[int, int] = {}
        for raw_e in req_flat[q_base : q_base + tile_step]:
            r = int(raw_e)
            if 0 <= r < cnt:
                g = r + item_offset
                tile_counts[g] = tile_counts.get(g, 0) + 1
        for g, c in tile_counts.items():
            cur_s = i2s[g]
            is_dev = slot_lo <= cur_s < scr_end
            is_absent = cur_s < 0
            tier_ok = (
                is_absent
                if item_tier is None
                else (is_absent and 0 <= int(item_tier[g]) < num_tiers)
            )
            if is_dev or tier_ok:
                ew_list[g] = _f32(_f32(ew_list[g]) + _f32(_f32(float(c)) * inv_sc_f32))
            if is_dev:
                if multi_tile:
                    pin_stamp[cur_s - slot_lo] = cur_step
                else:
                    pending_pins.append(cur_s - slot_lo)
            if tier_ok and can_stage and g not in seen_cand:
                seen_cand.add(g)
                candidates.append(g)
    if not multi_tile and candidates:
        for local_dev in pending_pins:
            pin_stamp[local_dev] = cur_step
    candidates.sort(key=lambda g: (-ew_list[g], g))
    return candidates


def _spill_candidate_to_scratch(
    best_e: int,
    *,
    directory: SlotDirectory,
    i2s: list[int],
    scr: list[int],
    ew_list: list[float],
    pin_stamp: list[int],
    cur_step: int,
    miss_out: list[int],
    dst_out: list[int],
    evict_out: list[int],
) -> bool:
    """Assign ``best_e`` to the coldest unpinned scratch slot; return False if all are pinned."""
    best_scr, _ = _min_unpinned_slot(
        range(directory.num_scratch),
        scr,
        ew_list,
        lambda s: pin_stamp[directory.num_resident + s] == cur_step,
    )
    if best_scr < 0:
        return False
    slot_lo = directory.slot_base
    res_end = slot_lo + directory.num_resident
    occ_scr = scr[best_scr]
    if 0 <= occ_scr < directory.num_items and i2s[occ_scr] == res_end + best_scr:
        i2s[occ_scr] = -1
    local_s = directory.num_resident + best_scr
    pin_stamp[local_s] = cur_step
    scr[best_scr] = best_e
    i2s[best_e] = slot_lo + local_s
    miss_out.append(best_e)
    dst_out.append(local_s)
    evict_out.append(-1)
    return True


def _resolve_directory_fetch_candidates(  # noqa: PLR0913 - internal reference oracle helper
    candidates: list[int],
    *,
    directory: SlotDirectory,
    i2s: list[int],
    s2i: list[int],
    scr: list[int],
    ew_list: list[float],
    pin_stamp: list[int],
    item_tier: list[int] | None,
    tier_ranges: list[tuple[int, int]],
    cur_step: int,
    empty_cursor: int,
    eff_max: int,
    eff_max_ops: int,
    hysteresis: float,
) -> tuple[list[int], list[int], list[int], int]:
    """Promote hot misses or spill into scratch, returning ``(miss, dst, evict, cursor)``."""
    slot_lo = directory.slot_base
    multi_tier = len(tier_ranges) > 1
    can_promote = eff_max > 0 and eff_max_ops > 0
    can_scratch = directory.num_scratch > 0 and eff_max_ops > 0
    promotes_done = 0
    miss_out: list[int] = []
    dst_out: list[int] = []
    evict_out: list[int] = []
    hyst_f32 = _f32(hysteresis)

    for cand_ord, best_e in enumerate(candidates):
        if len(miss_out) >= eff_max_ops or (not can_promote and not can_scratch):
            break
        t_id = int(item_tier[best_e]) if (multi_tier and item_tier is not None) else 0
        res_lo, res_hi = tier_ranges[t_id] if multi_tier else (0, directory.num_resident)
        promoted = False
        if can_promote:
            best_v, best_v_score, empty_cursor = _find_victim_sampled_ref(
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
            occ_v = s2i[best_v] if best_v >= 0 else -1
            if best_v >= 0 and (
                occ_v < 0 or _f32(ew_list[best_e]) > _f32(_f32(best_v_score) * hyst_f32)
            ):
                pin_stamp[best_v] = cur_step
                if occ_v >= 0:
                    i2s[occ_v] = -1
                s2i[best_v] = best_e
                i2s[best_e] = slot_lo + best_v
                miss_out.append(best_e)
                dst_out.append(best_v)
                evict_out.append(occ_v)
                promotes_done += 1
                can_promote = promotes_done < eff_max
                promoted = True
            elif not multi_tier:
                can_promote = False

        if not promoted and can_scratch:
            can_scratch = _spill_candidate_to_scratch(
                best_e,
                directory=directory,
                i2s=i2s,
                scr=scr,
                ew_list=ew_list,
                pin_stamp=pin_stamp,
                cur_step=cur_step,
                miss_out=miss_out,
                dst_out=dst_out,
                evict_out=evict_out,
            )
    return miss_out, dst_out, evict_out, empty_cursor


def cache_plan_fetch_reference_(  # noqa: PLR0913 - mirrors public cache_plan_fetch_ signature
    requested_ids: torch.Tensor,
    directory: SlotDirectory,
    *,
    item_offset: int = 0,
    item_count: int | None = None,
    promote: bool = True,
    max_promote: int | None = None,
    max_ops: int | None = None,
    decay: float | None = None,
    hysteresis: float | None = None,
    record_evictions: bool = False,
    out_fetch_items: torch.Tensor | None = None,
    out_dst_slots: torch.Tensor | None = None,
    out_evict_items: torch.Tensor | None = None,
    out_num_ops: torch.Tensor | None = None,
) -> ExchangePlan:
    """Reference implementation of ``cache_plan_fetch_`` for EWMA and S3-FIFO ``SlotDirectory``."""
    if directory.policy == "s3_fifo":
        return _s3_fifo_plan_fetch_reference_(
            requested_ids,
            directory,
            item_offset=item_offset,
            item_count=item_count,
            promote=promote,
            max_promote=max_promote,
            max_ops=max_ops,
            record_evictions=record_evictions,
            out_fetch_items=out_fetch_items,
            out_dst_slots=out_dst_slots,
            out_evict_items=out_evict_items,
            out_num_ops=out_num_ops,
        )

    dev = directory.device
    resolved_decay = 0.99 if decay is None else decay
    resolved_hyst = 1.05 if hysteresis is None else hysteresis
    cnt = (directory.num_items - item_offset) if item_count is None else item_count
    req_flat = requested_ids.detach().cpu().reshape(-1).tolist()
    ewma_t, ewma_state_t = directory._policy_tensors
    ew = ewma_t.detach().cpu().to(torch.float32)
    state_list = ewma_state_t.detach().cpu().tolist()
    cur_step = int(state_list[0]) + 1
    state_list[0] = cur_step
    ew, inv_sc, state_list[1] = _advance_ewma_inv_scale(ew, state_list[1], resolved_decay)
    pin_stamp = [int(x) for x in state_list[EWMA_META_LEN:]]
    ew_list = ew.tolist()
    i2s = directory.item_to_slot.detach().cpu().tolist()
    s2i = directory._slot_to_item.detach().cpu().tolist()
    scr = directory._scratch_items.detach().cpu().tolist()
    item_tier = (
        directory.item_tier.detach().cpu().tolist() if directory.item_tier is not None else None
    )
    tier_ranges = _directory_tier_ranges(directory)

    slot_lo = directory.slot_base
    scr_end = slot_lo + directory.num_resident + directory.num_scratch
    eff_max, default_cap, max_plan = _resolve_ref_fetch_limits(
        len(req_flat),
        cnt,
        directory,
        promote=promote,
        max_promote=max_promote,
        max_ops=max_ops,
        out_bufs=(out_fetch_items, out_dst_slots, out_evict_items),
    )

    candidates = _score_directory_fetch_tiles(
        req_flat,
        item_offset=item_offset,
        cnt=cnt,
        i2s=i2s,
        ew_list=ew_list,
        pin_stamp=pin_stamp,
        item_tier=item_tier,
        num_tiers=len(tier_ranges),
        slot_lo=slot_lo,
        scr_end=scr_end,
        cur_step=cur_step,
        inv_sc_f32=_f32(inv_sc),
        can_stage=default_cap > 0,
    )
    miss_out, dst_out, evict_out, state_list[2] = _resolve_directory_fetch_candidates(
        candidates,
        directory=directory,
        i2s=i2s,
        s2i=s2i,
        scr=scr,
        ew_list=ew_list,
        pin_stamp=pin_stamp,
        item_tier=item_tier,
        tier_ranges=tier_ranges,
        cur_step=cur_step,
        empty_cursor=int(state_list[2]),
        eff_max=eff_max,
        eff_max_ops=default_cap,
        hysteresis=resolved_hyst,
    )

    state_list[EWMA_META_LEN:] = pin_stamp
    ewma_t.copy_(torch.tensor(ew_list, dtype=torch.float32, device=dev))
    ewma_state_t.copy_(torch.tensor(state_list, dtype=torch.int64, device=dev))
    directory.item_to_slot.copy_(torch.tensor(i2s, dtype=torch.int32, device=dev))
    directory._slot_to_item.copy_(torch.tensor(s2i, dtype=torch.int32, device=dev))
    directory._scratch_items.copy_(torch.tensor(scr, dtype=torch.int32, device=dev))

    return _pack_fetch_plan_outputs(
        (miss_out, dst_out, evict_out),
        i2s=i2s,
        req_flat=req_flat,
        req_shape=requested_ids.shape,
        subrange=(item_offset, cnt),
        max_plan=max_plan,
        record_evictions=record_evictions,
        out_bufs=(out_fetch_items, out_dst_slots, out_evict_items, out_num_ops),
        num_resident=directory.num_resident,
        device=dev,
    )


def cache_plan_waves_reference_(
    requested_ids: torch.Tensor,
    directory: SlotDirectory,
    *,
    item_offset: int = 0,
    item_count: int | None = None,
    update_stats: bool = True,
    decay: float = 0.99,
    out_fetch_items: torch.Tensor | None = None,
    out_num_ops: torch.Tensor | None = None,
) -> ExchangePlan:
    """Reference implementation of ``cache_plan_waves_`` for EWMA ``SlotDirectory``."""
    dev = directory.device
    cnt = (directory.num_items - item_offset) if item_count is None else item_count
    i2s = directory.item_to_slot.detach().cpu().tolist()
    item_tier = (
        directory.item_tier.detach().cpu().tolist() if directory.item_tier is not None else None
    )
    if directory.num_scratch > 0:
        scr = directory._scratch_items.detach().cpu().tolist()
        _clear_scratch_list(
            i2s,
            scr,
            n_items=directory.num_items,
            base_scratch_slot=directory.slot_base + directory.num_resident,
            count=directory.num_scratch,
        )
        directory.item_to_slot.copy_(torch.tensor(i2s, dtype=torch.int32, device=dev))
        directory._scratch_items.copy_(torch.tensor(scr, dtype=torch.int32, device=dev))
    req_flat = requested_ids.detach().cpu().reshape(-1).tolist()

    counts = [0] * directory.num_items
    for raw_e in req_flat:
        r = int(raw_e)
        if 0 <= r < cnt:
            counts[r + item_offset] += 1

    num_tiers = directory.num_tiers

    def _can_miss(e: int) -> bool:
        return item_tier is None or (0 <= int(item_tier[e]) < num_tiers)

    if update_stats:
        slot_lo = directory.slot_base
        slot_hi = slot_lo + directory.num_resident + directory.num_scratch
        ewma_t, ewma_state_t = directory._policy_tensors
        ewma_state_t[:1].add_(1)
        ew = ewma_t.detach().cpu().to(torch.float32)
        raw_inv_bits = int(ewma_state_t[1].detach().cpu().item())
        ew, inv_sc, inv_bits = _advance_ewma_inv_scale(ew, raw_inv_bits, decay)
        inv_sc_f32 = _f32(inv_sc)
        ew_list = ew.tolist()
        for e in range(directory.num_items):
            if counts[e] <= 0:
                continue
            if (slot_lo <= i2s[e] < slot_hi) or (i2s[e] < 0 and _can_miss(e)):
                ew_list[e] = _f32(_f32(ew_list[e]) + _f32(_f32(float(counts[e])) * inv_sc_f32))
        ewma_t.copy_(torch.tensor(ew_list, dtype=torch.float32, device=dev))
        ewma_state_t[1:2].fill_(inv_bits)

    misses = [
        e for e in range(directory.num_items) if counts[e] > 0 and i2s[e] < 0 and _can_miss(e)
    ]
    n_m = len(misses)
    max_cap = (
        int(out_fetch_items.shape[0]) if out_fetch_items is not None else min(len(req_flat), cnt)
    )
    m_pad = _copy_or_return_plan_tensor(
        misses + [-1] * (max_cap - n_m), out=out_fetch_items, device=dev
    )
    n_t = _copy_or_return_plan_tensor([n_m], out=out_num_ops, device=dev)
    return ExchangePlan(num_ops=n_t, fetch_items=m_pad, num_resident=directory.num_resident)


def cache_build_wave_map_reference_(
    plan: ExchangePlan,
    directory: SlotDirectory,
    wave: int,
    *,
    out: torch.Tensor | None = None,
    double_buffer: bool = False,
) -> torch.Tensor:
    """Reference implementation of ``cache_build_wave_map_``."""
    if plan.fetch_items is None:
        raise ValueError("cache_build_wave_map_reference_ requires plan.fetch_items")
    dev = directory.device
    buf_size = directory.num_scratch // 2 if double_buffer else directory.num_scratch
    buf_offset = (int(wave) & 1) * buf_size if double_buffer else 0
    miss_list = plan.fetch_items.detach().cpu().tolist()
    total = min(max(int(plan.num_ops[0].item()), 0), len(miss_list), directory.num_items)
    start = int(wave) * buf_size
    count = min(max(total - start, 0), buf_size)
    wave_map = [-1] * directory.num_items
    slot_origin = directory.slot_base + directory.num_resident + buf_offset
    for j in range(count):
        e = int(miss_list[start + j])
        if 0 <= e < directory.num_items:
            wave_map[e] = slot_origin + j
    return _copy_or_return_plan_tensor(wave_map, out=out, device=dev)


def _slab_slice(
    slab: torch.Tensor, offsets: torch.Tensor | None, slot: int, nbytes: int
) -> torch.Tensor:
    if offsets is not None:
        off = int(offsets[slot].item())
        return slab[off : off + nbytes]
    return slab[slot, :nbytes]


def _resolve_ref_bytes(item_id: int, item_bytes: torch.Tensor | None, slot_bytes: int) -> int:
    if item_bytes is None:
        return slot_bytes
    if not (0 <= item_id < int(item_bytes.shape[0])):
        return 0
    return min(max(int(item_bytes[item_id].item()), 0), slot_bytes)


def _apply_ref_exchange_slab(  # noqa: PLR0913 - internal reference oracle helper
    slab: torch.Tensor,
    host_slab: torch.Tensor,
    offset: torch.Tensor | None,
    ib: torch.Tensor | None,
    put_src: torch.Tensor | None,
    *,
    sb: int,
    v_id: int,
    v_ok: bool,
    f_id: int,
    e_id: int,
    p_row: int,
    p_ok: bool,
) -> None:
    if e_id >= 0:
        n_d2h = _resolve_ref_bytes(e_id, ib, sb)
        if n_d2h > 0:
            if v_ok:
                host_slab[e_id, :n_d2h].copy_(_slab_slice(slab, offset, v_id, n_d2h).detach().cpu())
            elif p_ok and put_src is not None:
                host_slab[e_id, :n_d2h].copy_(put_src[p_row, :n_d2h].detach().cpu())
    if not v_ok:
        return
    if f_id >= 0:
        n_h2d = _resolve_ref_bytes(f_id, ib, sb)
        if n_h2d > 0:
            _slab_slice(slab, offset, v_id, n_h2d).copy_(host_slab[f_id, :n_h2d].to(slab.device))
    elif p_ok and put_src is not None:
        _slab_slice(slab, offset, v_id, sb).copy_(put_src[p_row, :sb])


def cache_exchange_slabs_reference_(  # noqa: PLR0913 - mirrors cache_exchange_slabs_ semantics
    slabs: Sequence[torch.Tensor],
    host_store: Sequence[torch.Tensor],
    *,
    plan: ExchangePlan | None = None,
    num_ops: torch.Tensor | None = None,
    fetch_items: torch.Tensor | None = None,
    evict_items: torch.Tensor | None = None,
    put_sources: Sequence[torch.Tensor] | None = None,
    src_indices: torch.Tensor | None = None,
    slot_offsets: Sequence[torch.Tensor | None] | None = None,
    slot_bytes: Sequence[int] | None = None,
    item_bytes: Sequence[torch.Tensor | None] | None = None,
    slots: torch.Tensor | None = None,
    slot_start: int = 0,
    slice_start: int = 0,
    slice_len: int | None = None,
) -> None:
    """Reference oracle for bidirectional ``cache_exchange_slabs_`` over CPU ``host_store``."""
    if plan is not None:
        num_ops = plan.num_ops if num_ops is None else num_ops
        fetch_items = plan.fetch_items if fetch_items is None else fetch_items
        evict_items = plan.evict_items if evict_items is None else evict_items
        src_indices = plan.src_indices if src_indices is None else src_indices
        slots = plan.dst_slots if slots is None else slots
    if num_ops is None:
        raise ValueError("cache_exchange_slabs_reference_: plan or num_ops is required")
    n_slabs = len(slabs)
    offs_list = [None] * n_slabs if slot_offsets is None else list(slot_offsets)
    ib_list = [None] * n_slabs if item_bytes is None else list(item_bytes)
    sbytes = [
        int(slabs[i].shape[1]) if (slot_bytes is None or slot_bytes[i] == 0) else int(slot_bytes[i])
        for i in range(n_slabs)
    ]
    ref_caps = [
        int(t.shape[0]) for t in (fetch_items, evict_items, slots, src_indices) if t is not None
    ]
    plan_cap = min(ref_caps) if ref_caps else (int(put_sources[0].shape[0]) if put_sources else 0)
    total = min(max(int(num_ops[0].item()), 0), plan_cap)
    eff_len = plan_cap if slice_len is None else int(slice_len)
    count = min(max(total - int(slice_start), 0), eff_len)
    if count <= 0:
        return

    num_vram_slots = (
        int(offs_list[0].shape[0]) if offs_list[0] is not None else int(slabs[0].shape[0])
    )
    for j in range(count):
        idx = int(slice_start) + j
        v_id = int(slots[idx].item()) if slots is not None else int(slot_start) + j
        v_ok = 0 <= v_id < num_vram_slots
        f_id = int(fetch_items[idx].item()) if fetch_items is not None else -1
        e_id = int(evict_items[idx].item()) if evict_items is not None else -1
        p_row = (
            int(src_indices[idx].item())
            if (put_sources is not None and src_indices is not None)
            else idx
        )
        p_ok = put_sources is not None and 0 <= p_row < int(put_sources[0].shape[0])
        for s in range(n_slabs):
            _apply_ref_exchange_slab(
                slabs[s],
                host_store[s],
                offs_list[s],
                ib_list[s],
                put_sources[s] if put_sources is not None else None,
                sb=sbytes[s],
                v_id=v_id,
                v_ok=v_ok,
                f_id=f_id,
                e_id=e_id,
                p_row=p_row,
                p_ok=p_ok,
            )


__all__ = [
    "cache_build_wave_map_reference_",
    "cache_exchange_slabs_reference_",
    "cache_plan_fetch_reference_",
    "cache_plan_put_reference_",
    "cache_plan_waves_reference_",
]
