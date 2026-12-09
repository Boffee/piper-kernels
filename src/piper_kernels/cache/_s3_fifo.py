"""Batch-vectorized single-launch GPU Triton S3-FIFO (Small/Main/Ghost) kernels."""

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

from ._ewma import _write_out_slots
from ._validation import S3_FIFO_META_LEN

_META_LEN = tl.constexpr(S3_FIFO_META_LEN)
_BLOCK = 512
_BATCH_W = 512
_SCAN_W = 512
_NUM_WARPS = 8
_WORK_STRIDE = 4 * _BATCH_W  # [s_cand_v/g_push | s_cand_meta | m_vic_v | m_vic_pos]


def _align16(n: int) -> int:
    return ((n + 15) // 16) * 16


def _device_s3_caps(device: torch.device) -> tuple[str, bool]:
    """Return ``(cache_modifier, supports_pdl)`` for ``device``."""
    target = AcceleratorTarget.from_device(device)
    # AMD RDNA4 multi-warp WGPs span two CUs with separate L0 V$; .cg emits global_inv.
    return (".cg" if target.is_amd_hip else "", target.supports_pdl)


@triton.jit
def _wrap_add(a, b, cap):
    """Return ``(a + b) % cap`` for ``0 <= a < cap`` and ``0 <= b <= cap``."""
    s = a + b
    return tl.where(s >= cap, s - cap, s)


@triton.jit
def _s3_ring_caps(num_resident):
    """Mirror ``s3_fifo_ring_layout(num_resident)`` in device registers."""
    has_small = num_resident >= 2
    small_cap = tl.where(has_small, tl.maximum(1, num_resident // 10), 0)
    main_cap = tl.where(num_resident > 0, num_resident - small_cap, 0)
    ghost_cap = tl.where(has_small, main_cap, 0)
    rings_len = tl.where(num_resident > 0, 2 * num_resident + ghost_cap, 0)
    return small_cap, main_cap, ghost_cap, rings_len


@triton.jit
def _clear_s3_scratch(
    item_to_slot_ptr,
    scratch_items_ptr,
    s3_state_ptr,
    num_items,
    num_resident,
    num_scratch,
    slot_base,
    BLOCK: tl.constexpr,
    CM: tl.constexpr,
):
    """Clear only active ``scratch_items[0..scratch_used)`` tracked in ``s3_state[10]``."""
    if num_scratch <= 0:
        return
    prev_used = tl.load(s3_state_ptr + 10)
    if prev_used <= 0:
        return
    clear_n = tl.minimum(prev_used, num_scratch)
    res_end_i64 = tl.cast(slot_base, tl.int64) + num_resident
    offs = tl.arange(0, BLOCK)
    j_base = 0
    while j_base < clear_n:
        j_idx = j_base + offs
        in_j = j_idx < clear_n
        prev = tl.load(scratch_items_ptr + j_idx, mask=in_j, other=-1)
        valid = in_j & (prev >= 0) & (prev < num_items)
        safe_p = tl.where(valid, prev, 0)
        cur = tl.load(item_to_slot_ptr + safe_p, mask=valid, other=-1, cache_modifier=CM).to(
            tl.int64
        )
        clear_m = valid & (cur == (res_end_i64 + j_idx.to(tl.int64)))
        tl.store(item_to_slot_ptr + safe_p, -1, mask=clear_m, cache_modifier=CM)
        tl.store(scratch_items_ptr + j_idx, -1, mask=in_j)
        j_base += BLOCK
    tl.store(s3_state_ptr + 10, 0, cache_modifier=CM)
    tl.debug_barrier()


@triton.jit
def _dedup_tile_has_dups(e, cand, rank, n_cand, s3_flags_ptr, multi_tile, CM: tl.constexpr):
    """Exact O(1)-round-trip duplicate detector for ``cand`` using ``s3_flags[e]``."""
    has_dup = 0
    restore = tl.cast(1, tl.uint8) if multi_tile else tl.cast(0, tl.uint8)
    if n_cand > 1:
        lo8 = (rank & 255).to(tl.uint8)
        tl.store(s3_flags_ptr + e, lo8, mask=cand, cache_modifier=CM)
        tl.debug_barrier()
        mismatch = cand & (tl.load(s3_flags_ptr + e, mask=cand, other=0, cache_modifier=CM) != lo8)
        tl.debug_barrier()
        if n_cand > 256:
            hi8 = (rank >> 8).to(tl.uint8)
            tl.store(s3_flags_ptr + e, hi8, mask=cand, cache_modifier=CM)
            tl.debug_barrier()
            r_hi = tl.load(s3_flags_ptr + e, mask=cand, other=0, cache_modifier=CM)
            tl.debug_barrier()
            mismatch = mismatch | (cand & (r_hi != hi8))
        has_dup = tl.max(mismatch.to(tl.int32), axis=0)
        tl.store(s3_flags_ptr + e, restore, mask=cand, cache_modifier=CM)
    elif multi_tile:
        tl.store(s3_flags_ptr + e, tl.cast(1, tl.uint8), mask=cand, cache_modifier=CM)
    return has_dup


@triton.jit
def _sort_dedup_tile(e, cand, offs, KEEP_LAST: tl.constexpr, BLOCK: tl.constexpr):
    """Exact bitonic-sort tile dedup returning ``(u_e, u_pos, n_uniq)``."""
    sentinel = tl.cast(1, tl.int64) << 62
    tag = (BLOCK - 1 - offs).to(tl.int64) if KEEP_LAST else offs.to(tl.int64)
    s_key = tl.sort(tl.where(cand, (e.to(tl.int64) << 16) | tag, sentinel))
    s_e = (s_key >> 16).to(tl.int32)
    prev_e = tl.gather(s_e, tl.maximum(offs - 1, 0), axis=0)
    keep = (s_key < sentinel) & ((offs == 0) | (s_e != prev_e))
    n_uniq = tl.sum(keep.to(tl.int32), axis=0)
    ord_key = tl.sort(
        tl.where(keep, ((s_key & 0xFFFF) << 32) | (s_e.to(tl.int64) & 0xFFFFFFFF), sentinel)
    )
    return (ord_key & 0xFFFFFFFF).to(tl.int32), ((ord_key >> 32) & 0xFFFF).to(tl.int32), n_uniq


@triton.jit
def _s3_scan_small_batch(
    m_s,
    s_head,
    small_cap,
    main_all_pinned,
    cur_step,
    small_ptr,
    s3_stamp_ptr,
    s_cand_v_ptr,
    s_cand_meta_ptr,
    SCAN_W: tl.constexpr,
    CM: tl.constexpr,
):
    """Batch-scan Small for up to ``m_s`` evictable slots; packs ``(pos << 1) | warm``."""
    sc_offs = tl.arange(0, SCAN_W)
    got_s = 0
    s_scanned = 0
    while (got_s < m_s) & (s_scanned < small_cap):
        need_s = m_s - got_s
        cap_s = tl.minimum(SCAN_W, tl.maximum(need_s * 2, 64)) if s_scanned == 0 else SCAN_W
        chunk_s = tl.minimum(cap_s, small_cap - s_scanned)
        in_sc = sc_offs < chunk_s
        pos_s = _wrap_add(s_head, s_scanned + sc_offs, small_cap)
        v_s = tl.load(small_ptr + pos_s, mask=in_sc, other=0, cache_modifier=CM)
        pk_s = tl.load(s3_stamp_ptr + v_s, mask=in_sc, other=cur_step << 2, cache_modifier=CM)
        unpin = in_sc & ((pk_s >> 2) != cur_step)
        fl_s = (pk_s & 3).to(tl.int32)
        sat = unpin if main_all_pinned == 0 else (unpin & (fl_s == 0))
        warm = tl.where((main_all_pinned == 0) & unpin & (fl_s > 0), 1, 0)
        rk = tl.cumsum(sat.to(tl.int32), axis=0)
        take = sat & (rk <= need_s)
        got_c = tl.sum(take.to(tl.int32), axis=0)
        tl.store(s_cand_v_ptr + got_s + rk - 1, v_s, mask=take, cache_modifier=CM)
        tl.store(
            s_cand_meta_ptr + got_s + rk - 1, (pos_s << 1) | warm, mask=take, cache_modifier=CM
        )
        if got_s + got_c >= m_s:
            s_scanned += tl.max(tl.where(take, sc_offs, -1), axis=0) + 1
            got_s = m_s
        else:
            s_scanned += chunk_s
            got_s += got_c
    tl.debug_barrier()
    return got_s, tl.where(s_scanned == small_cap, 1, 0)


@triton.jit
def _s3_scan_main_revolution(
    n_main,
    rem_f,
    m_head,
    main_cap,
    cur_step,
    main_ptr,
    s3_stamp_ptr,
    m_vic_v_ptr,
    m_vic_pos_ptr,
    SCAN_W: tl.constexpr,
    CM: tl.constexpr,
):
    """Run one unified Main CLOCK revolution with fast-forward offset ``rem_f`` in ``{0, 1, 2}``."""
    sc_offs = tl.arange(0, SCAN_W)
    got_m = 0
    m_scanned = 0
    min_unpin_f = 999
    last_m_pos = m_head
    found_cut = 0
    cut_global = main_cap
    while m_scanned < main_cap:
        cap_m = (
            tl.minimum(SCAN_W, tl.maximum(n_main * 2, 64))
            if ((found_cut == 0) & (rem_f == 0) & (m_scanned == 0))
            else SCAN_W
        )
        chunk_m = tl.minimum(cap_m, main_cap - m_scanned)
        in_sc = sc_offs < chunk_m
        pos_m = _wrap_add(m_head, m_scanned + sc_offs, main_cap)
        v_m = tl.load(main_ptr + pos_m, mask=in_sc, other=0, cache_modifier=CM)
        pk_m = tl.load(s3_stamp_ptr + v_m, mask=in_sc, other=cur_step << 2, cache_modifier=CM)
        unpin = in_sc & ((pk_m >> 2) != cur_step)
        fl_m = (pk_m & 3).to(tl.int32)
        if found_cut == 0:
            if rem_f == 0:
                min_unpin_f = tl.minimum(min_unpin_f, tl.min(tl.where(unpin, fl_m, 999), axis=0))
            is_vic = unpin & (fl_m == rem_f)
            rk = tl.cumsum(is_vic.to(tl.int32), axis=0)
            take = is_vic & (rk <= (n_main - got_m))
            got_c = tl.sum(take.to(tl.int32), axis=0)
            tl.store(m_vic_v_ptr + got_m + rk - 1, v_m, mask=take, cache_modifier=CM)
            tl.store(m_vic_pos_ptr + got_m + rk - 1, pos_m, mask=take, cache_modifier=CM)
            hit_cut = (got_m + got_c) >= n_main
            max_take = tl.max(tl.where(take, sc_offs, -1), axis=0)
            cut_c = tl.where(hit_cut, max_take + 1, chunk_m)
            dec_m = unpin & (sc_offs < cut_c) & (fl_m > rem_f)
            tl.store(s3_stamp_ptr + v_m, pk_m - (rem_f + 1), mask=dec_m, cache_modifier=CM)
            if hit_cut:
                if rem_f > 0:
                    tail_m = unpin & (sc_offs >= cut_c)
                    tl.store(s3_stamp_ptr + v_m, pk_m - rem_f, mask=tail_m, cache_modifier=CM)
                cut_global = m_scanned + cut_c
                got_m = n_main
                found_cut = 1
                if rem_f == 0:
                    m_scanned = main_cap
            else:
                if got_c > 0:
                    last_m_pos = _wrap_add(m_head, m_scanned + max_take, main_cap)
                got_m += got_c
        else:
            tl.store(s3_stamp_ptr + v_m, pk_m - rem_f, mask=unpin, cache_modifier=CM)
        m_scanned += chunk_m
    tl.debug_barrier()
    return got_m, cut_global, last_m_pos, min_unpin_f


@triton.jit
def _s3_ghost_push_batch(
    k_g,
    g_head,
    g_tail,
    g_len,
    ghost_cap,
    num_items,
    ghost_ptr,
    gpos_ptr,
    g_push_ptr,
    BATCH_W: tl.constexpr,
    CM: tl.constexpr,
):
    """Push ``k_g <= ghost_cap`` unique cold-evicted items into Ghost ring in parallel."""
    b_offs = tl.arange(0, BATCH_W)
    in_g = b_offs < k_g
    gp_item = tl.load(g_push_ptr + b_offs, mask=in_g, other=0, cache_modifier=CM)

    old_gp = tl.load(gpos_ptr + gp_item, mask=in_g, other=-1, cache_modifier=CM)
    has_old = in_g & (old_gp >= 0) & (old_gp < ghost_cap)
    if tl.max(has_old.to(tl.int32), axis=0) != 0:
        tl.store(ghost_ptr + tl.where(has_old, old_gp, 0), -1, mask=has_old, cache_modifier=CM)
        tl.debug_barrier()

    n_ev = g_len + k_g - ghost_cap
    if n_ev > 0:
        ev_m = b_offs < n_ev
        ev_pos = _wrap_add(g_head, b_offs, ghost_cap)
        ev_item = tl.load(ghost_ptr + ev_pos, mask=ev_m, other=-1, cache_modifier=CM)
        ev_valid = ev_m & (ev_item >= 0) & (ev_item < num_items)
        safe_ev = tl.where(ev_valid, ev_item, 0)
        cur_gp = tl.load(gpos_ptr + safe_ev, mask=ev_valid, other=-1, cache_modifier=CM)
        tl.store(gpos_ptr + safe_ev, -1, mask=ev_valid & (cur_gp == ev_pos), cache_modifier=CM)
        g_head = _wrap_add(g_head, n_ev, ghost_cap)
        g_len -= n_ev
        tl.debug_barrier()

    dst_g = _wrap_add(g_tail, b_offs, ghost_cap)
    tl.store(ghost_ptr + dst_g, gp_item, mask=in_g, cache_modifier=CM)
    tl.store(gpos_ptr + gp_item, dst_g, mask=in_g, cache_modifier=CM)
    return g_head, _wrap_add(g_tail, k_g, ghost_cap), g_len + k_g


@triton.jit
def _s3_commit_slots_batch(
    e_b,
    v_b,
    occ_b,
    in_b,
    m_done,
    cur_step,
    slot_base,
    item_to_slot_ptr,
    item_to_host_ptr,
    slot_to_item_ptr,
    s3_stamp_ptr,
    copy_host_ids_ptr,
    copy_dev_slots_ptr,
    copy_is_swap_ptr,
    EMIT_FETCH_COPIES: tl.constexpr,
    IS_EXCLUSIVE: tl.constexpr,
    BATCH_W: tl.constexpr,
    CM: tl.constexpr,
):
    """Commit directory tables, packed stamps, and optional fetch copy ops for a batch."""
    b_offs = tl.arange(0, BATCH_W)
    occ_valid = in_b & (occ_b >= 0)
    safe_occ = tl.where(occ_valid, occ_b, 0)
    tl.store(item_to_slot_ptr + safe_occ, -1, mask=occ_valid, cache_modifier=CM)
    if EMIT_FETCH_COPIES:
        h_b = tl.load(item_to_host_ptr + e_b, mask=in_b, other=-1)
        if IS_EXCLUSIVE:
            tl.store(item_to_host_ptr + safe_occ, h_b, mask=occ_valid)
            tl.store(item_to_host_ptr + e_b, -1, mask=in_b)
            is_sw = tl.where(occ_valid, 1, 0).to(tl.uint8)
            tl.store(copy_is_swap_ptr + m_done + b_offs, is_sw, mask=in_b)
        tl.store(copy_host_ids_ptr + m_done + b_offs, h_b, mask=in_b)
        tl.store(copy_dev_slots_ptr + m_done + b_offs, v_b, mask=in_b)
    tl.store(slot_to_item_ptr + v_b, e_b, mask=in_b, cache_modifier=CM)
    tl.store(item_to_slot_ptr + e_b, slot_base + v_b, mask=in_b, cache_modifier=CM)
    tl.store(s3_stamp_ptr + v_b, cur_step << 2, mask=in_b, cache_modifier=CM)


@triton.jit
def _s3_admit_batch_engine(  # noqa: C901 - fused S3-FIFO admit engine kernel
    admit_buf_ptr,
    n_admit_lim,
    cur_step,
    slot_base,
    num_items,
    num_resident,
    item_to_slot_ptr,
    item_to_host_ptr,
    slot_to_item_ptr,
    s3_state_ptr,
    s3_stamp_ptr,
    work_buf_ptr,
    copy_host_ids_ptr,
    copy_dev_slots_ptr,
    copy_is_swap_ptr,
    EMIT_FETCH_COPIES: tl.constexpr,
    IS_EXCLUSIVE: tl.constexpr,
    BATCH_W: tl.constexpr,
    SCAN_W: tl.constexpr,
    CM: tl.constexpr,
):
    """Shared batch-vectorized S3-FIFO admission engine for ``fetch`` and ``put``."""
    small_cap, main_cap, ghost_cap, rings_len = _s3_ring_caps(num_resident)
    free_ptr = s3_state_ptr + tl.cast(_META_LEN, tl.int64)
    small_ptr = free_ptr + num_resident
    main_ptr = small_ptr + small_cap
    ghost_ptr = small_ptr + num_resident
    gpos_ptr = free_ptr + rings_len

    s_head = tl.load(s3_state_ptr + 0, cache_modifier=CM)
    s_tail = tl.load(s3_state_ptr + 1, cache_modifier=CM)
    s_len = tl.load(s3_state_ptr + 2, cache_modifier=CM)
    m_head = tl.load(s3_state_ptr + 3, cache_modifier=CM)
    m_tail = tl.load(s3_state_ptr + 4, cache_modifier=CM)
    m_len = tl.load(s3_state_ptr + 5, cache_modifier=CM)
    g_head = tl.load(s3_state_ptr + 6, cache_modifier=CM)
    g_tail = tl.load(s3_state_ptr + 7, cache_modifier=CM)
    g_len = tl.load(s3_state_ptr + 8, cache_modifier=CM)
    free_top = tl.load(s3_state_ptr + 9, cache_modifier=CM)

    # 4 * BATCH_W workspace: g_push aliases s_cand_v once Small candidates are in registers.
    s_cand_v_ptr = work_buf_ptr
    s_cand_meta_ptr = work_buf_ptr + BATCH_W
    m_vic_v_ptr = work_buf_ptr + 2 * BATCH_W
    m_vic_pos_ptr = work_buf_ptr + 3 * BATCH_W

    b_offs = tl.arange(0, BATCH_W)
    m_done = 0

    # --- Sub-phase A: Vectorized warmup while free_top > 0 (g_len == 0 invariant) ---
    while (m_done < n_admit_lim) & (free_top > 0):
        b_lim = tl.minimum(BATCH_W, tl.minimum(n_admit_lim - m_done, free_top))
        if small_cap > 0:
            b_lim = tl.minimum(b_lim, (small_cap - s_len) if (s_len < small_cap) else small_cap)
        in_b = b_offs < b_lim
        e_b = tl.load(admit_buf_ptr + m_done + b_offs, mask=in_b, other=0, cache_modifier=CM)
        v_b = tl.load(free_ptr + (free_top - 1 - b_offs), mask=in_b, other=0, cache_modifier=CM)
        free_top -= b_lim
        if small_cap == 0:
            dst_m = _wrap_add(m_tail, b_offs, main_cap)
            tl.store(main_ptr + dst_m, v_b, mask=in_b, cache_modifier=CM)
            m_tail = _wrap_add(m_tail, b_lim, main_cap)
            m_len += b_lim
        elif s_len < small_cap:
            dst_s = _wrap_add(s_tail, b_offs, small_cap)
            tl.store(small_ptr + dst_s, v_b, mask=in_b, cache_modifier=CM)
            s_tail = _wrap_add(s_tail, b_lim, small_cap)
            s_len += b_lim
        else:
            src_s = _wrap_add(s_head, b_offs, small_cap)
            old_s = tl.load(small_ptr + src_s, mask=in_b, other=0, cache_modifier=CM)
            old_pk = tl.load(s3_stamp_ptr + old_s, mask=in_b, other=0, cache_modifier=CM)
            tl.store(
                s3_stamp_ptr + old_s, old_pk & (~tl.cast(3, tl.int64)), mask=in_b, cache_modifier=CM
            )
            dst_m = _wrap_add(m_tail, b_offs, main_cap)
            tl.store(main_ptr + dst_m, old_s, mask=in_b, cache_modifier=CM)
            tl.store(small_ptr + src_s, v_b, mask=in_b, cache_modifier=CM)
            s_head = _wrap_add(s_head, b_lim, small_cap)
            s_tail = s_head
            m_tail = _wrap_add(m_tail, b_lim, main_cap)
            m_len += b_lim

        occ_b = tl.load(slot_to_item_ptr + v_b, mask=in_b, other=-1, cache_modifier=CM)
        _s3_commit_slots_batch(
            e_b,
            v_b,
            occ_b,
            in_b,
            m_done,
            cur_step,
            slot_base,
            item_to_slot_ptr,
            item_to_host_ptr,
            slot_to_item_ptr,
            s3_stamp_ptr,
            copy_host_ids_ptr,
            copy_dev_slots_ptr,
            copy_is_swap_ptr,
            EMIT_FETCH_COPIES,
            IS_EXCLUSIVE,
            BATCH_W,
            CM,
        )
        m_done += b_lim
        tl.debug_barrier()

    # --- Sub-phase B: Full-ring batch S3-FIFO eviction/admission (free_top == 0) ---
    main_all_pinned = 1 if main_cap == 0 else 0
    small_exhausted = 1 if small_cap == 0 else 0
    has_pending_m_restore = 0
    pending_m_restore = 0
    can_admit = 1 if (m_done < n_admit_lim) else 0

    while (m_done < n_admit_lim) & (can_admit != 0):
        if (main_all_pinned != 0) & (small_exhausted != 0):
            can_admit = 0
        else:
            b_lim = tl.minimum(BATCH_W, n_admit_lim - m_done)
            if (small_exhausted == 0) & (small_cap > 0):
                b_lim = tl.minimum(b_lim, small_cap)
            if (main_all_pinned == 0) & (main_cap > 0):
                b_lim = tl.minimum(b_lim, main_cap)
            if ghost_cap > 0:
                b_lim = tl.minimum(b_lim, ghost_cap)

            in_b = b_offs < b_lim
            e_b = tl.load(admit_buf_ptr + m_done + b_offs, mask=in_b, other=0, cache_modifier=CM)
            g_pos_b = tl.load(gpos_ptr + e_b, mask=in_b, other=-1, cache_modifier=CM)
            is_ghost_b = in_b & (g_pos_b >= 0) & (g_pos_b < ghost_cap)

            # Clip before the earliest Ghost eviction hazard so want_main is invariant in-batch.
            if ghost_cap > 0:
                g_dist = tl.where(g_pos_b >= g_head, g_pos_b - g_head, g_pos_b - g_head + ghost_cap)
                max_g_ev = g_len + b_offs - ghost_cap
                haz = is_ghost_b & (max_g_ev > 0) & (g_dist < max_g_ev)
                b_lim = tl.min(tl.where(haz, b_offs, b_lim), axis=0)
                in_b = b_offs < b_lim
                is_ghost_b = is_ghost_b & in_b

            go_main_b = in_b & ((small_exhausted != 0) | ((main_all_pinned == 0) & is_ghost_b))
            go_small_b = in_b & (~go_main_b)
            m_s = tl.sum(go_small_b.to(tl.int32), axis=0)

            got_s = 0
            small_scanned_all = 0
            if m_s > 0:
                got_s, small_scanned_all = _s3_scan_small_batch(
                    m_s,
                    s_head,
                    small_cap,
                    main_all_pinned,
                    cur_step,
                    small_ptr,
                    s3_stamp_ptr,
                    s_cand_v_ptr,
                    s_cand_meta_ptr,
                    SCAN_W,
                    CM,
                )

            retry = 0
            if (m_s > 0) & (got_s < m_s):
                if got_s == 0:
                    small_exhausted = 1
                    retry = 1
                else:
                    s_rk_all = tl.cumsum(go_small_b.to(tl.int32), axis=0)
                    b_lim = tl.min(tl.where(go_small_b & (s_rk_all > got_s), b_offs, b_lim), axis=0)
                    in_b = b_offs < b_lim
                    is_ghost_b = is_ghost_b & in_b
                    go_main_b = go_main_b & in_b
                    go_small_b = go_small_b & in_b
                    m_s = got_s

            if retry == 0:
                s_rank = tl.cumsum(go_small_b.to(tl.int32), axis=0) - 1
                safe_sr = tl.where(go_small_b, s_rank, 0)
                my_sv = tl.load(s_cand_v_ptr + safe_sr, mask=go_small_b, other=0, cache_modifier=CM)
                my_sm = tl.load(
                    s_cand_meta_ptr + safe_sr, mask=go_small_b, other=0, cache_modifier=CM
                )
                my_spos = my_sm >> 1
                my_swarm = (my_sm & 1) != 0

                need_main_b = go_main_b | (go_small_b & my_swarm)
                n_main = tl.sum(need_main_b.to(tl.int32), axis=0)

                main_clipped = 0
                if n_main > 0:
                    # Single inlined Main CLOCK loop: pass 0 (rem_f=0), optional fast-forward pass.
                    got_m = 0
                    cut_m = main_cap
                    last_m_pos = m_head
                    rem_f = 0
                    rev_pass = 0
                    while rev_pass < 2:
                        got_m, cut_m, last_m_pos, min_f = _s3_scan_main_revolution(
                            n_main,
                            rem_f,
                            m_head,
                            main_cap,
                            cur_step,
                            main_ptr,
                            s3_stamp_ptr,
                            m_vic_v_ptr,
                            m_vic_pos_ptr,
                            SCAN_W,
                            CM,
                        )
                        if (rev_pass == 0) & (got_m == 0) & (min_f < 999):
                            has_pending_m_restore = 0
                            rem_f = min_f - 1
                            rev_pass = 1
                        else:
                            rev_pass = 2

                    if got_m == n_main:
                        m_head = _wrap_add(m_head, cut_m, main_cap)
                        m_tail = m_head
                        has_pending_m_restore = 0
                    else:
                        main_clipped = 1
                        if got_m == 0:
                            main_all_pinned = 1
                            if has_pending_m_restore != 0:
                                m_head = pending_m_restore
                                m_tail = m_head
                                has_pending_m_restore = 0
                        else:
                            has_pending_m_restore = 1
                            pending_m_restore = _wrap_add(last_m_pos, 1, main_cap)
                        m_rk_all = tl.cumsum(need_main_b.to(tl.int32), axis=0)
                        b_lim = tl.min(
                            tl.where(need_main_b & (m_rk_all > got_m), b_offs, b_lim), axis=0
                        )
                        if b_lim == 0:
                            retry = 1
                        else:
                            in_b = b_offs < b_lim
                            is_ghost_b = is_ghost_b & in_b
                            go_main_b = go_main_b & in_b
                            go_small_b = go_small_b & in_b
                            need_main_b = need_main_b & in_b
                            m_s = tl.sum(go_small_b.to(tl.int32), axis=0)

                if retry == 0:
                    if m_s > 0:
                        last_sp = tl.load(s_cand_meta_ptr + m_s - 1, cache_modifier=CM) >> 1
                        s_head = _wrap_add(last_sp, 1, small_cap)
                        s_tail = s_head
                    if (small_scanned_all != 0) & (main_clipped == 0):
                        small_exhausted = 1

                    m_rank = tl.cumsum(need_main_b.to(tl.int32), axis=0) - 1
                    safe_mr = tl.where(need_main_b, m_rank, 0)
                    my_mv = tl.load(
                        m_vic_v_ptr + safe_mr, mask=need_main_b, other=0, cache_modifier=CM
                    )
                    my_mpos = tl.load(
                        m_vic_pos_ptr + safe_mr, mask=need_main_b, other=0, cache_modifier=CM
                    )

                    is_warm_promo = go_small_b & my_swarm
                    is_cold_evict = go_small_b & (~my_swarm)

                    # Warm Small promotion: swap Small[my_spos] <-> Main[my_mpos] and zero freq.
                    tl.store(main_ptr + my_mpos, my_sv, mask=is_warm_promo, cache_modifier=CM)
                    sv_pk = tl.load(
                        s3_stamp_ptr + my_sv, mask=is_warm_promo, other=0, cache_modifier=CM
                    )
                    tl.store(
                        s3_stamp_ptr + my_sv,
                        sv_pk & (~tl.cast(3, tl.int64)),
                        mask=is_warm_promo,
                        cache_modifier=CM,
                    )
                    tl.store(small_ptr + my_spos, my_mv, mask=is_warm_promo, cache_modifier=CM)

                    v_b = tl.where(need_main_b, my_mv, my_sv)
                    tl.store(
                        ghost_ptr + tl.where(is_ghost_b, g_pos_b, 0),
                        -1,
                        mask=is_ghost_b,
                        cache_modifier=CM,
                    )
                    tl.store(gpos_ptr + e_b, -1, mask=is_ghost_b, cache_modifier=CM)

                    occ_b = tl.load(slot_to_item_ptr + v_b, mask=in_b, other=-1, cache_modifier=CM)
                    do_gpush = is_cold_evict & (occ_b >= 0) & (ghost_cap > 0)
                    k_g = tl.sum(do_gpush.to(tl.int32), axis=0)
                    if k_g > 0:
                        gp_rk = tl.cumsum(do_gpush.to(tl.int32), axis=0) - 1
                        tl.store(s_cand_v_ptr + gp_rk, occ_b, mask=do_gpush, cache_modifier=CM)
                        tl.debug_barrier()
                        g_head, g_tail, g_len = _s3_ghost_push_batch(
                            k_g,
                            g_head,
                            g_tail,
                            g_len,
                            ghost_cap,
                            num_items,
                            ghost_ptr,
                            gpos_ptr,
                            s_cand_v_ptr,
                            BATCH_W,
                            CM,
                        )

                    _s3_commit_slots_batch(
                        e_b,
                        v_b,
                        occ_b,
                        in_b,
                        m_done,
                        cur_step,
                        slot_base,
                        item_to_slot_ptr,
                        item_to_host_ptr,
                        slot_to_item_ptr,
                        s3_stamp_ptr,
                        copy_host_ids_ptr,
                        copy_dev_slots_ptr,
                        copy_is_swap_ptr,
                        EMIT_FETCH_COPIES,
                        IS_EXCLUSIVE,
                        BATCH_W,
                        CM,
                    )
                    m_done += b_lim
                    tl.debug_barrier()

    tl.store(s3_state_ptr + 0, s_head, cache_modifier=CM)
    tl.store(s3_state_ptr + 1, s_tail, cache_modifier=CM)
    tl.store(s3_state_ptr + 2, s_len, cache_modifier=CM)
    tl.store(s3_state_ptr + 3, m_head, cache_modifier=CM)
    tl.store(s3_state_ptr + 4, m_tail, cache_modifier=CM)
    tl.store(s3_state_ptr + 5, m_len, cache_modifier=CM)
    tl.store(s3_state_ptr + 6, g_head, cache_modifier=CM)
    tl.store(s3_state_ptr + 7, g_tail, cache_modifier=CM)
    tl.store(s3_state_ptr + 8, g_len, cache_modifier=CM)
    tl.store(s3_state_ptr + 9, free_top, cache_modifier=CM)
    return m_done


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
    mc_stride,
    nr_stride,
    PROMOTE: tl.constexpr,
    IS_EXCLUSIVE: tl.constexpr,
    CM: tl.constexpr,
    USE_PDL: tl.constexpr,
    BLOCK: tl.constexpr,
    BATCH_W: tl.constexpr,
    SCAN_W: tl.constexpr,
):
    """Fused batch-vectorized S3-FIFO fetch planner with packed ``(stamp << 2) | freq``."""
    num_copies_ptr = ws_ptr
    copy_host_ids_ptr = ws_ptr + 16
    copy_dev_slots_ptr = copy_host_ids_ptr + mc_stride
    miss_buf_ptr = copy_dev_slots_ptr + mc_stride
    work_buf_ptr = miss_buf_ptr + nr_stride

    cur_step = tl.load(step_ptr) + 1
    tl.store(step_ptr, cur_step)
    _clear_s3_scratch(
        item_to_slot_ptr,
        scratch_items_ptr,
        s3_state_ptr,
        num_items,
        num_resident,
        num_scratch,
        slot_base,
        BLOCK,
        CM,
    )

    slot_base_i64 = tl.cast(slot_base, tl.int64)
    res_end_i64 = slot_base_i64 + num_resident
    offs = tl.arange(0, BLOCK)
    multi_tile = num_requested > BLOCK

    # 1. Vectorized hit pinning, speculative out_slots, and zero-sort miss compaction.
    num_misses = 0
    q_base = 0
    while q_base < num_requested:
        q_idx = q_base + offs
        in_q = q_idx < num_requested
        raw_e = tl.load(requested_ids_ptr + q_idx, mask=in_q, other=-1).to(tl.int64)
        valid = in_q & (raw_e >= 0) & (raw_e < num_items)
        e = tl.where(valid, raw_e, 0).to(tl.int32)
        cur_s = tl.load(item_to_slot_ptr + e, mask=valid, other=-1, cache_modifier=CM).to(tl.int64)
        is_hit = valid & (cur_s >= slot_base_i64) & (cur_s < res_end_i64)

        tl.store(out_slots_ptr + q_idx, tl.where(valid, cur_s.to(tl.int32), -1), mask=in_q)

        local_v = tl.where(is_hit, cur_s - slot_base_i64, 0).to(tl.int32)
        packed = tl.load(
            s3_stamp_ptr + local_v, mask=is_hit, other=cur_step << 2, cache_modifier=CM
        )
        need_pin = is_hit & ((packed >> 2) != cur_step)
        new_pk = (cur_step << 2) | tl.minimum((packed & 3).to(tl.int32) + 1, 3).to(tl.int64)
        tl.debug_barrier()
        tl.store(s3_stamp_ptr + local_v, new_pk, mask=need_pin, cache_modifier=CM)

        is_nonhit = valid & (~is_hit)
        if tl.max(is_nonhit.to(tl.int32), axis=0) != 0:
            h_idx = tl.load(item_to_host_ptr + e, mask=is_nonhit, other=-1)
            cand = is_nonhit & (h_idx >= 0) & (h_idx < num_host_slots)
            if q_base > 0:
                cand = cand & (
                    tl.load(s3_flags_ptr + e, mask=cand, other=1, cache_modifier=CM) == 0
                )
            n_cand = tl.sum(cand.to(tl.int32), axis=0)
            if n_cand > 0:
                rank = tl.cumsum(cand.to(tl.int32), axis=0) - 1
                if _dedup_tile_has_dups(e, cand, rank, n_cand, s3_flags_ptr, multi_tile, CM) == 0:
                    tl.store(miss_buf_ptr + num_misses + rank, e, mask=cand, cache_modifier=CM)
                    num_misses += n_cand
                else:
                    u_e, _, n_uniq = _sort_dedup_tile(e, cand, offs, False, BLOCK)
                    tl.store(
                        miss_buf_ptr + num_misses + offs,
                        u_e,
                        mask=offs < n_uniq,
                        cache_modifier=CM,
                    )
                    num_misses += n_uniq

        if multi_tile:
            tl.debug_barrier()
        q_base += BLOCK

    # Zero-miss fast exit: speculative out_slots is final and s3_state[10] == 0.
    if num_misses == 0:
        tl.store(num_copies_ptr, 0)
        gdc_launch_dependents(USE_PDL)
        return

    tl.debug_barrier()

    # 2. Batch-admit unique misses via S3-FIFO and spill remaining misses to scratch.
    m_promote_lim = tl.maximum(
        tl.minimum(num_misses, max_promote) if (PROMOTE and num_resident > 0) else 0, 0
    )
    m_done = 0
    if m_promote_lim > 0:
        m_done = _s3_admit_batch_engine(
            miss_buf_ptr,
            m_promote_lim,
            cur_step,
            slot_base,
            num_items,
            num_resident,
            item_to_slot_ptr,
            item_to_host_ptr,
            slot_to_item_ptr,
            s3_state_ptr,
            s3_stamp_ptr,
            work_buf_ptr,
            copy_host_ids_ptr,
            copy_dev_slots_ptr,
            copy_is_swap_ptr,
            True,
            IS_EXCLUSIVE,
            BATCH_W,
            SCAN_W,
            CM,
        )

    b_offs = tl.arange(0, BATCH_W)
    n_scr = tl.minimum(num_misses - m_done, num_scratch)
    s_off = 0
    while s_off < n_scr:
        s_idx = s_off + b_offs
        in_s = s_idx < n_scr
        e_s = tl.load(miss_buf_ptr + m_done + s_idx, mask=in_s, other=0, cache_modifier=CM)
        h_s = tl.load(item_to_host_ptr + e_s, mask=in_s, other=-1)
        local_s = num_resident + s_idx
        tl.store(scratch_items_ptr + s_idx, e_s, mask=in_s)
        tl.store(item_to_slot_ptr + e_s, slot_base + local_s, mask=in_s, cache_modifier=CM)
        tl.store(copy_host_ids_ptr + m_done + s_idx, h_s, mask=in_s)
        tl.store(copy_dev_slots_ptr + m_done + s_idx, local_s, mask=in_s)
        if IS_EXCLUSIVE:
            tl.store(copy_is_swap_ptr + m_done + s_idx, tl.cast(0, tl.uint8), mask=in_s)
        s_off += BATCH_W
    if n_scr > 0:
        tl.store(s3_state_ptr + 10, n_scr, cache_modifier=CM)

    tl.store(num_copies_ptr, m_done + n_scr)
    gdc_launch_dependents(USE_PDL)

    # 3. Clear multi-tile seen flags and write final resolved output slots.
    if multi_tile:
        m_clr = 0
        while m_clr < num_misses:
            m_idx = m_clr + b_offs
            in_m = m_idx < num_misses
            e_m = tl.load(miss_buf_ptr + m_idx, mask=in_m, other=0, cache_modifier=CM)
            tl.store(s3_flags_ptr + e_m, tl.cast(0, tl.uint8), mask=in_m, cache_modifier=CM)
            m_clr += BATCH_W
    tl.debug_barrier()
    _write_out_slots(
        requested_ids_ptr, item_to_slot_ptr, out_slots_ptr, num_requested, num_items, BLOCK, CM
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
    ws_ptr,
    out_slots_ptr,
    num_put,
    num_items,
    num_resident,
    num_scratch,
    num_host_slots,
    slot_base,
    np_stride,
    ADMIT: tl.constexpr,
    CM: tl.constexpr,
    USE_PDL: tl.constexpr,
    BLOCK: tl.constexpr,
    BATCH_W: tl.constexpr,
    SCAN_W: tl.constexpr,
):
    """Fused batch-vectorized S3-FIFO inclusive write-through planner."""
    num_copies_ptr = ws_ptr
    copy_src_ids_ptr = ws_ptr + 16
    copy_host_ids_ptr = copy_src_ids_ptr + np_stride
    copy_dev_slots_ptr = copy_host_ids_ptr + np_stride
    dedup_item_ptr = copy_dev_slots_ptr + np_stride
    dedup_src_ptr = dedup_item_ptr + np_stride
    admit_buf_ptr = dedup_src_ptr + np_stride
    work_buf_ptr = admit_buf_ptr + np_stride

    cur_step = tl.load(step_ptr) + 1
    tl.store(step_ptr, cur_step)
    _clear_s3_scratch(
        item_to_slot_ptr,
        scratch_items_ptr,
        s3_state_ptr,
        num_items,
        num_resident,
        num_scratch,
        slot_base,
        BLOCK,
        CM,
    )

    if num_put <= 0:
        tl.store(num_copies_ptr, 0)
        gdc_launch_dependents(USE_PDL)
        return

    slot_base_i64 = tl.cast(slot_base, tl.int64)
    res_end_i64 = slot_base_i64 + num_resident
    offs = tl.arange(0, BLOCK)
    multi_tile = num_put > BLOCK

    # 1. Backward tile dedup (last-write-wins) into descending dedup buffers & pin resident hits.
    num_unique = 0
    num_tiles = (num_put + BLOCK - 1) // BLOCK
    tile_idx = num_tiles - 1
    while tile_idx >= 0:
        q_base = tile_idx * BLOCK
        q_idx = q_base + offs
        in_q = q_idx < num_put
        raw_e = tl.load(item_ids_ptr + q_idx, mask=in_q, other=-1).to(tl.int64)
        valid = in_q & (raw_e >= 0) & (raw_e < num_items)
        e = tl.where(valid, raw_e, 0).to(tl.int32)
        cand = valid
        if tile_idx < (num_tiles - 1):
            cand = cand & (tl.load(s3_flags_ptr + e, mask=cand, other=1, cache_modifier=CM) == 0)
        n_cand = tl.sum(cand.to(tl.int32), axis=0)
        if n_cand > 0:
            rank = tl.cumsum(cand.to(tl.int32), axis=0) - 1
            if _dedup_tile_has_dups(e, cand, rank, n_cand, s3_flags_ptr, multi_tile, CM) == 0:
                rev_pos = num_unique + (n_cand - 1 - rank)
                tl.store(dedup_item_ptr + rev_pos, e, mask=cand, cache_modifier=CM)
                tl.store(dedup_src_ptr + rev_pos, q_idx, mask=cand, cache_modifier=CM)
                pin_e, pin_m = e, cand
                num_unique += n_cand
            else:
                u_e, u_inv, n_uniq = _sort_dedup_tile(e, cand, offs, True, BLOCK)
                u_mask = offs < n_uniq
                tl.store(dedup_item_ptr + num_unique + offs, u_e, mask=u_mask, cache_modifier=CM)
                tl.store(
                    dedup_src_ptr + num_unique + offs,
                    q_base + (BLOCK - 1 - u_inv),
                    mask=u_mask,
                    cache_modifier=CM,
                )
                pin_e, pin_m = u_e, u_mask
                num_unique += n_uniq

            # Pin unique already-resident targets while preserving packed 2-bit freq.
            cur_s = tl.load(item_to_slot_ptr + pin_e, mask=pin_m, other=-1, cache_modifier=CM).to(
                tl.int64
            )
            is_res = pin_m & (cur_s >= slot_base_i64) & (cur_s < res_end_i64)
            local_v = tl.where(is_res, cur_s - slot_base_i64, 0).to(tl.int32)
            old_pk = tl.load(s3_stamp_ptr + local_v, mask=is_res, other=0, cache_modifier=CM)
            tl.store(
                s3_stamp_ptr + local_v,
                (cur_step << 2) | (old_pk & 3),
                mask=is_res,
                cache_modifier=CM,
            )

        if multi_tile:
            tl.debug_barrier()
        tile_idx -= 1

    # Fast no-op exit (e.g. commit_ids = [-1] on non-commit decode steps inside CUDA Graphs).
    if num_unique == 0:
        tl.store(num_copies_ptr, 0)
        gdc_launch_dependents(USE_PDL)
        q_base = 0
        while q_base < num_put:
            q_idx = q_base + offs
            tl.store(out_slots_ptr + q_idx, -1, mask=q_idx < num_put)
            q_base += BLOCK
        return

    tl.debug_barrier()

    # 2. Compact chronological admission candidates & run shared batch S3-FIFO admission engine.
    b_offs = tl.arange(0, BATCH_W)
    if ADMIT and (num_resident > 0):
        n_admit = 0
        u_base = 0
        while u_base < num_unique:
            u_idx = u_base + b_offs
            in_u = u_idx < num_unique
            e_u = tl.load(
                dedup_item_ptr + (num_unique - 1 - u_idx), mask=in_u, other=0, cache_modifier=CM
            )
            cur_s = tl.load(item_to_slot_ptr + e_u, mask=in_u, other=-1, cache_modifier=CM).to(
                tl.int64
            )
            is_res = in_u & (cur_s >= slot_base_i64) & (cur_s < res_end_i64)
            h_u = tl.load(item_to_host_ptr + e_u, mask=in_u, other=-1)
            need_adm = in_u & (~is_res) & (h_u >= 0) & (h_u < num_host_slots)
            n_chunk = tl.sum(need_adm.to(tl.int32), axis=0)
            if n_chunk > 0:
                rk_a = tl.cumsum(need_adm.to(tl.int32), axis=0) - 1
                tl.store(admit_buf_ptr + n_admit + rk_a, e_u, mask=need_adm, cache_modifier=CM)
                n_admit += n_chunk
            u_base += BATCH_W

        if n_admit > 0:
            tl.debug_barrier()
            _s3_admit_batch_engine(
                admit_buf_ptr,
                n_admit,
                cur_step,
                slot_base,
                num_items,
                num_resident,
                item_to_slot_ptr,
                item_to_host_ptr,
                slot_to_item_ptr,
                s3_state_ptr,
                s3_stamp_ptr,
                work_buf_ptr,
                copy_host_ids_ptr,
                copy_dev_slots_ptr,
                s3_flags_ptr,  # unused when EMIT_FETCH_COPIES=False
                False,
                False,
                BATCH_W,
                SCAN_W,
                CM,
            )
            tl.debug_barrier()

    # 3. Emit chronological copy plan, clear multi-tile seen flags, and write out_slots.
    total_copies = 0
    u_base = 0
    while u_base < num_unique:
        u_idx = u_base + b_offs
        in_u = u_idx < num_unique
        rev_idx = num_unique - 1 - u_idx
        e_u = tl.load(dedup_item_ptr + rev_idx, mask=in_u, other=0, cache_modifier=CM)
        src_u = tl.load(dedup_src_ptr + rev_idx, mask=in_u, other=0, cache_modifier=CM)
        h_u = tl.load(item_to_host_ptr + e_u, mask=in_u, other=-1)
        h_valid = in_u & (h_u >= 0) & (h_u < num_host_slots)
        cur_s = tl.load(item_to_slot_ptr + e_u, mask=in_u, other=-1, cache_modifier=CM).to(tl.int64)
        is_res = in_u & (cur_s >= slot_base_i64) & (cur_s < res_end_i64)
        target_v = tl.where(is_res, (cur_s - slot_base_i64).to(tl.int32), -1)
        emit = in_u & (is_res | h_valid)
        n_emit = tl.sum(emit.to(tl.int32), axis=0)
        if n_emit > 0:
            rk_e = tl.cumsum(emit.to(tl.int32), axis=0) - 1
            tl.store(copy_src_ids_ptr + total_copies + rk_e, src_u, mask=emit)
            tl.store(copy_host_ids_ptr + total_copies + rk_e, tl.where(h_valid, h_u, -1), mask=emit)
            tl.store(copy_dev_slots_ptr + total_copies + rk_e, target_v, mask=emit)
            total_copies += n_emit
        if multi_tile:
            tl.store(s3_flags_ptr + e_u, tl.cast(0, tl.uint8), mask=in_u, cache_modifier=CM)
        u_base += BATCH_W

    tl.store(num_copies_ptr, total_copies)
    gdc_launch_dependents(USE_PDL)
    tl.debug_barrier()
    _write_out_slots(item_ids_ptr, item_to_slot_ptr, out_slots_ptr, num_put, num_items, BLOCK, CM)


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
    use_pdl: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Run fused 1-launch GPU S3-FIFO fetch planner and return copy plan + ``out_slots``."""
    dev = item_to_slot.device
    num_items, num_resident = int(item_to_slot.shape[0]), int(slot_to_item.shape[0])
    num_scratch, num_req = int(scratch_items.shape[0]), int(requested_ids_flat.shape[0])
    eff_max_promote = min(num_req, max_promote) if (promote and num_resident > 0) else 0
    max_copies = min(num_req, eff_max_promote + num_scratch)

    mc_len, nr_len = _align16(max(1, max_copies)), _align16(max(1, num_req))
    ws = torch.empty((16 + 2 * mc_len + nr_len + _WORK_STRIDE,), dtype=torch.int32, device=dev)
    copy_is_swap = (
        torch.empty((max(1, max_copies),), dtype=torch.uint8, device=dev)
        if is_exclusive
        else s3_flags
    )
    out_slots = torch.empty((num_req,), dtype=torch.int32, device=dev)

    cm, dev_pdl = _device_s3_caps(dev)
    eff_pdl = bool(use_pdl and dev_pdl and max_copies > 0)
    pdl_opts: dict[str, object] = {"launch_pdl": True} if eff_pdl else {}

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
            ws,
            copy_is_swap,
            out_slots,
            num_req,
            num_items,
            num_resident,
            num_scratch,
            num_host_slots,
            slot_base,
            eff_max_promote,
            mc_len,
            nr_len,
            PROMOTE=promote,
            IS_EXCLUSIVE=is_exclusive,
            CM=cm,
            USE_PDL=eff_pdl,
            BLOCK=_BLOCK,
            BATCH_W=_BATCH_W,
            SCAN_W=_SCAN_W,
            num_warps=_NUM_WARPS,
            **pdl_opts,
        )

    n_mc = max(1, max_copies)
    return (
        ws[16 : 16 + n_mc],
        ws[16 + mc_len : 16 + mc_len + n_mc],
        copy_is_swap,
        ws[:1],
        out_slots,
        max_copies,
    )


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
    use_pdl: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Run fused 1-launch GPU S3-FIFO put planner and return transfer plan + ``out_slots``."""
    dev = item_to_slot.device
    num_items, num_resident = int(item_to_slot.shape[0]), int(slot_to_item.shape[0])
    num_scratch, num_put = int(scratch_items.shape[0]), int(item_ids_flat.shape[0])

    np_len = _align16(max(1, num_put))
    ws = torch.empty((16 + 6 * np_len + _WORK_STRIDE,), dtype=torch.int32, device=dev)
    out_slots = torch.empty((num_put,), dtype=torch.int32, device=dev)

    cm, dev_pdl = _device_s3_caps(dev)
    eff_pdl = bool(use_pdl and dev_pdl and num_put > 0)
    pdl_opts: dict[str, object] = {"launch_pdl": True} if eff_pdl else {}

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
            ws,
            out_slots,
            num_put,
            num_items,
            num_resident,
            num_scratch,
            num_host_slots,
            slot_base,
            np_len,
            ADMIT=admit,
            CM=cm,
            USE_PDL=eff_pdl,
            BLOCK=_BLOCK,
            BATCH_W=_BATCH_W,
            SCAN_W=_SCAN_W,
            num_warps=_NUM_WARPS,
            **pdl_opts,
        )

    n_np = max(1, num_put)
    return (
        ws[16 : 16 + n_np],
        ws[16 + np_len : 16 + np_len + n_np],
        ws[16 + 2 * np_len : 16 + 2 * np_len + n_np],
        ws[:1],
        out_slots,
        num_put,
    )


__all__ = ["launch_s3_fifo_fetch_plan", "launch_s3_fifo_put_plan"]
