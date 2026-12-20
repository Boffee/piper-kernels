"""Pure Triton JIT bidirectional ``HostMailbox`` doorbell and slab-exchange kernels.

Uses a clean, deadlock-free 2-launch architecture (single-CTA doorbell -> multi-CTA
1..3-slab copy chunks, overlapped with hardware PDL on SM120+ and stream-ordered on
SM80-89 and AMD RDNA4):
- H2D-only scatter (read-only weights, non-evicting misses, wave staging)
- D2H-only gather (``put`` / ``unload`` directly into host-returned ``dst_ptrs``)
- 1-RTT Full-Duplex In-Place Swap (overlapping posted PCIe D2H victim writes and H2D reads)
- GPU-source ``put`` swap (VRAM-only with zero CPU wakeups when no evictions, in-place
  victim D2H + VRAM write on evictions, and direct D2H spill when not admitted to VRAM)
- Arbitrary ``N`` slabs (up to ``HOST_MAILBOX_MAX_SLABS``) resolved in 1 single doorbell RTT
  and executed in fused 3-slab chunks with 128-bit vectorized loads/stores when 16B-aligned.
"""

# Triton JIT kernels use untyped pointer and constexpr signatures not modeled by static type stubs.
# pyright: reportArgumentType=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportOperatorIssue=false

from __future__ import annotations

import triton
import triton.language as tl

from piper_kernels._triton.primitives import (
    gdc_launch_dependents,
    gdc_wait,
    wait_global_stores,
)

from ..contracts import (
    HOST_MAILBOX_OFF_ACK_SEQ,
    HOST_MAILBOX_OFF_DONE_SEQ,
    HOST_MAILBOX_OFF_FETCH_ITEMS,
    HOST_MAILBOX_OFF_FLAGS,
    HOST_MAILBOX_OFF_FREE_GEN,
    HOST_MAILBOX_OFF_NUM_EVICT,
    HOST_MAILBOX_OFF_NUM_FETCH,
    HOST_MAILBOX_OFF_NUM_SLABS,
    HOST_MAILBOX_OFF_PROMOTED_MASK,
    HOST_MAILBOX_OFF_REQ_SEQ,
    HOST_MAILBOX_OFF_STATUS,
    HOST_MAILBOX_OFF_TAG,
)

_OFF_REQ_SEQ = tl.constexpr(HOST_MAILBOX_OFF_REQ_SEQ)
_OFF_NUM_FETCH = tl.constexpr(HOST_MAILBOX_OFF_NUM_FETCH)
_OFF_NUM_EVICT = tl.constexpr(HOST_MAILBOX_OFF_NUM_EVICT)
_OFF_NUM_SLABS = tl.constexpr(HOST_MAILBOX_OFF_NUM_SLABS)
_OFF_TAG = tl.constexpr(HOST_MAILBOX_OFF_TAG)
_OFF_FLAGS = tl.constexpr(HOST_MAILBOX_OFF_FLAGS)
_OFF_PROMOTED_MASK = tl.constexpr(HOST_MAILBOX_OFF_PROMOTED_MASK)
_OFF_ACK_SEQ = tl.constexpr(HOST_MAILBOX_OFF_ACK_SEQ)
_OFF_STATUS = tl.constexpr(HOST_MAILBOX_OFF_STATUS)
_OFF_DONE_SEQ = tl.constexpr(HOST_MAILBOX_OFF_DONE_SEQ)
_OFF_FREE_GEN = tl.constexpr(HOST_MAILBOX_OFF_FREE_GEN)
_OFF_FETCH_ITEMS = tl.constexpr(HOST_MAILBOX_OFF_FETCH_ITEMS)

# HostMailbox.state layout: int64[4] = [seq, arrive, status, active_seq]
_ST_SEQ = tl.constexpr(0)
_ST_ARRIVE = tl.constexpr(1)
_ST_STATUS = tl.constexpr(2)
_ST_ACTIVE = tl.constexpr(3)


@triton.jit
def _resolve_slice_count(num_ops_ptr, plan_cap, slice_start, slice_len):
    """Clamp ``num_ops[0]`` against ``plan_cap`` and compute active op count in this slice."""
    raw_total = tl.load(num_ops_ptr).to(tl.int64)
    total = tl.minimum(tl.maximum(raw_total, 0), tl.cast(plan_cap, tl.int64))
    rem = total - tl.cast(slice_start, tl.int64)
    return tl.minimum(tl.maximum(rem, 0), tl.cast(slice_len, tl.int64)).to(tl.int32)


@triton.jit
def _resolve_item_len(
    item_ids_ptr,
    plan_idx,
    item_bytes_ptr,
    num_item_bytes,
    slot_bytes,
    has_item_bytes: tl.constexpr,
):
    """Return ``(clamped_bytes, floor_words, ceil_words)`` for one item on one slab."""
    if has_item_bytes:
        e_id = tl.load(item_ids_ptr + plan_idx).to(tl.int64)
        e_ok = (e_id >= 0) & (e_id < num_item_bytes)
        raw_bytes = tl.load(item_bytes_ptr + tl.where(e_ok, e_id, 0), mask=e_ok, other=0).to(
            tl.int64
        )
        clamped = tl.minimum(tl.maximum(raw_bytes, 0), tl.cast(slot_bytes, tl.int64))
        return clamped, clamped >> 2, (clamped + 3) >> 2
    sb_i64 = tl.cast(slot_bytes, tl.int64)
    words = sb_i64 >> 2
    return sb_i64, words, words


@triton.jit
def _copy_tail_bytes(src_u8_base, dst_u8_base, item_words, rem_bytes, pcie_cm: tl.constexpr):
    """Copy trailing 1..3 unaligned bytes when ``item_bytes`` is not 4-byte aligned."""
    tail_offs = tl.arange(0, 4).to(tl.int64)
    tail_mask = tail_offs < rem_bytes
    byte_off = (item_words << 2) + tail_offs
    val = tl.load(src_u8_base + byte_off, mask=tail_mask, other=0, cache_modifier=pcie_cm)
    tl.store(dst_u8_base + byte_off, val, mask=tail_mask, cache_modifier=pcie_cm)


@triton.jit
def _vec_u32_ptrs(base_u32, offs, is_vec16: tl.constexpr):
    """Attach 16-byte alignment and 4-word contiguity hints for native b128/v4 codegen."""
    ptrs = base_u32 + offs
    if is_vec16:
        return tl.max_contiguous(tl.multiple_of(ptrs, 16), 4)
    return ptrs


@triton.jit
def _copy_u32_tile(
    src_base_u32,
    src_u8_base,
    dst_base_u32,
    dst_u8_base,
    offs,
    tile,
    tile_base,
    n_bytes,
    n_words,
    has_tail: tl.constexpr,
    is_vec16: tl.constexpr,
    load_cm: tl.constexpr,
    store_cm: tl.constexpr,
    tail_cm: tl.constexpr,
    block_w: tl.constexpr,
):
    """Copy one ``block_w`` uint32 tile (b128 when 16B-aligned) plus optional 1..3 tail bytes."""
    src_p = _vec_u32_ptrs(src_base_u32, offs, is_vec16)
    dst_p = _vec_u32_ptrs(dst_base_u32, offs, is_vec16)
    if tile_base + block_w <= n_words:
        val = tl.load(src_p, cache_modifier=load_cm)
        tl.store(dst_p, val, cache_modifier=store_cm)
    else:
        m = offs < n_words
        val = tl.load(src_p, mask=m, other=0, cache_modifier=load_cm)
        tl.store(dst_p, val, mask=m, cache_modifier=store_cm)
        if has_tail:
            rem = n_bytes & 3
            if (rem != 0) & (tile.to(tl.int64) == (n_words // block_w)):
                _copy_tail_bytes(src_u8_base, dst_u8_base, n_words, rem, tail_cm)


@triton.jit
def _exchange_slab_tile(
    local_j,
    tile,
    global_slab_idx,
    slab_ptr,
    so_ptr,
    ib_ptr,
    put_ptr,
    slot_bytes,
    slab_stride_words,
    put_stride_words,
    scratch_ptrs_ptr,
    fetch_items_ptr,
    evict_items_ptr,
    slots_ptr,
    src_indices_ptr,
    slice_start,
    slot_start,
    num_vram_slots,
    num_item_bytes,
    num_put_rows,
    active_seq,
    max_items: tl.constexpr,
    max_slabs: tl.constexpr,
    has_offsets: tl.constexpr,
    has_item_bytes: tl.constexpr,
    is_vec16: tl.constexpr,
    has_fetch: tl.constexpr,
    has_evict: tl.constexpr,
    has_put: tl.constexpr,
    has_slots: tl.constexpr,
    has_src_indices: tl.constexpr,
    block_w: tl.constexpr,
):
    """Execute one ``block_w`` uint32 tile of H2D, D2H, Full-Duplex Swap, or GPU-put swap."""
    plan_idx = tl.cast(slice_start, tl.int64) + local_j.to(tl.int64)
    v_id = (
        tl.load(slots_ptr + plan_idx).to(tl.int64)
        if has_slots
        else tl.cast(slot_start, tl.int64) + local_j.to(tl.int64)
    )
    v_ok = (v_id >= 0) & (v_id < num_vram_slots)

    has_host = active_seq != 0
    s_u64 = (
        tl.load(scratch_ptrs_ptr + global_slab_idx * max_items + local_j).to(tl.uint64)
        if (has_fetch and has_host)
        else tl.cast(0, tl.uint64)
    )
    d_u64 = (
        tl.load(scratch_ptrs_ptr + (max_slabs + global_slab_idx) * max_items + local_j).to(
            tl.uint64
        )
        if (has_evict and has_host)
        else tl.cast(0, tl.uint64)
    )

    src_row = tl.cast(0, tl.int64)
    put_ok = False
    if has_put:
        src_row = tl.load(src_indices_ptr + plan_idx).to(tl.int64) if has_src_indices else plan_idx
        put_ok = (src_row >= 0) & (src_row < num_put_rows)

    tile_base = tile.to(tl.int64) * block_w
    raw_offs = tile_base + tl.arange(0, block_w).to(tl.int64)
    offs = tl.max_contiguous(tl.multiple_of(raw_offs, 4), 4) if is_vec16 else raw_offs
    slab_u32 = slab_ptr.to(tl.pointer_type(tl.uint32))
    put_u32 = put_ptr.to(tl.pointer_type(tl.uint32))

    v_byte_base = tl.cast(0, tl.int64)
    v_word_base = tl.cast(0, tl.int64)
    if v_ok:
        if has_offsets:
            v_byte_base = tl.load(so_ptr + v_id).to(tl.int64)
            v_word_base = v_byte_base >> 2
        else:
            v_word_base = v_id * slab_stride_words
            v_byte_base = v_word_base << 2

    # 1. D2H FIRST: read old VRAM (or non-admitted put_source) and emit posted PCIe D2H store.
    if d_u64 != 0:
        d2h_bytes, d2h_words, d2h_ceil = _resolve_item_len(
            evict_items_ptr,
            plan_idx,
            ib_ptr,
            num_item_bytes,
            slot_bytes,
            has_item_bytes and has_evict,
        )
        if tile_base < d2h_ceil:
            d_base_u32 = tl.cast(d_u64, tl.pointer_type(tl.uint32))
            d_u8 = tl.cast(d_u64, tl.pointer_type(tl.uint8))
            if v_ok:
                _copy_u32_tile(
                    slab_u32 + v_word_base,
                    slab_ptr + v_byte_base,
                    d_base_u32,
                    d_u8,
                    offs,
                    tile,
                    tile_base,
                    d2h_bytes,
                    d2h_words,
                    has_item_bytes and has_evict,
                    is_vec16,
                    "",
                    ".cs",
                    ".cs",
                    block_w,
                )
            elif has_put and put_ok:
                p_word_base = src_row * put_stride_words
                _copy_u32_tile(
                    put_u32 + p_word_base,
                    put_ptr + (p_word_base << 2),
                    d_base_u32,
                    d_u8,
                    offs,
                    tile,
                    tile_base,
                    d2h_bytes,
                    d2h_words,
                    has_item_bytes and has_evict,
                    is_vec16,
                    "",
                    ".cs",
                    ".cs",
                    block_w,
                )

    # 2. INCOMING -> VRAM SECOND: overlaps PCIe H2D read with posted D2H write above.
    if v_ok:
        v_base_u32 = slab_u32 + v_word_base
        if s_u64 != 0:
            h2d_bytes, h2d_words, h2d_ceil = _resolve_item_len(
                fetch_items_ptr,
                plan_idx,
                ib_ptr,
                num_item_bytes,
                slot_bytes,
                has_item_bytes and has_fetch,
            )
            if tile_base < h2d_ceil:
                _copy_u32_tile(
                    tl.cast(s_u64, tl.pointer_type(tl.uint32)),
                    tl.cast(s_u64, tl.pointer_type(tl.uint8)),
                    v_base_u32,
                    slab_ptr + v_byte_base,
                    offs,
                    tile,
                    tile_base,
                    h2d_bytes,
                    h2d_words,
                    has_item_bytes and has_fetch,
                    is_vec16,
                    ".cs",
                    "",
                    ".cs",
                    block_w,
                )
        elif has_put and put_ok:
            put_words = tl.cast(slot_bytes, tl.int64) >> 2
            if tile_base < put_words:
                _copy_u32_tile(
                    put_u32 + (src_row * put_stride_words),
                    put_ptr,
                    v_base_u32,
                    slab_ptr,
                    offs,
                    tile,
                    tile_base,
                    tl.cast(slot_bytes, tl.int64),
                    put_words,
                    False,
                    is_vec16,
                    "",
                    "",
                    "",
                    block_w,
                )


@triton.jit
def _store_promoted_mask(
    slot_u8,
    slots_ptr,
    fi,
    ioffs,
    in_slice,
    plan_idx,
    slot_start,
    prom_limit,
    any_fetch,
    max_items: tl.constexpr,
    has_fetch: tl.constexpr,
    has_slots: tl.constexpr,
):
    """Pack 256-bit promoted_mask (uint64[4]) into Cacheline 0 offsets 32..63."""
    is_prom = tl.zeros((max_items,), dtype=tl.int1)
    if has_fetch and ((any_fetch != 0) & (prom_limit > 0)):
        slot_v = (
            tl.load(slots_ptr + plan_idx, mask=in_slice, other=-1)
            if has_slots
            else (tl.cast(slot_start, tl.int32) + ioffs)
        )
        is_prom = in_slice & (fi >= 0) & (slot_v >= 0) & (slot_v < prom_limit)
    pm_ptr = (slot_u8 + _OFF_PROMOTED_MASK).to(tl.pointer_type(tl.uint64))
    word_idx = ioffs >> 6
    bit_val = tl.cast(1, tl.uint64) << (ioffs & 63).to(tl.uint64)
    for w in tl.static_range(4):
        if w * 64 < max_items:
            w_mask = tl.sum(
                tl.where(is_prom & (word_idx == w), bit_val, tl.cast(0, tl.uint64)),
                axis=0,
            )
        else:
            w_mask = tl.cast(0, tl.uint64)
        tl.store(pm_ptr + w, w_mask, cache_modifier=".cs")


@triton.jit
def slot_cache_mailbox_doorbell_kernel(
    ring_ptr_ptr,
    state_ptr,
    scratch_ptrs_ptr,
    fetch_items_ptr,
    evict_items_ptr,
    slots_ptr,
    num_ops_ptr,
    plan_cap,
    slice_start,
    slice_len,
    slot_start,
    prom_limit,
    tag,
    flags,
    timeout_ns,
    num_ring_slots,
    slot_stride_bytes,
    off_evict_items,
    off_src_ptrs,
    off_dst_ptrs,
    n_slabs: tl.constexpr,
    max_items: tl.constexpr,
    max_slabs: tl.constexpr,
    has_fetch: tl.constexpr,
    has_evict: tl.constexpr,
    has_slots: tl.constexpr,
    use_pdl: tl.constexpr,
    accelerator_backend: tl.constexpr,
):
    """Single-CTA GPU<->CPU ``HostMailbox`` doorbell caching indirect pointers into VRAM."""
    if tl.load(state_ptr + _ST_STATUS) != 0:
        gdc_launch_dependents(use_pdl)
        return

    count = _resolve_slice_count(num_ops_ptr, plan_cap, slice_start, slice_len)
    if count <= 0:
        tl.store(state_ptr + _ST_ACTIVE, tl.cast(0, tl.int64))
        gdc_launch_dependents(use_pdl)
        return

    ioffs = tl.arange(0, max_items)
    in_slice = ioffs < count
    plan_idx = tl.cast(slice_start, tl.int64) + ioffs.to(tl.int64)

    any_fetch = 0
    fi = tl.full((max_items,), -1, dtype=tl.int32)
    if has_fetch:
        fi = tl.load(fetch_items_ptr + plan_idx, mask=in_slice, other=-1)
        any_fetch = tl.max((in_slice & (fi >= 0)).to(tl.int32), axis=0)

    any_evict = 0
    ei = tl.full((max_items,), -1, dtype=tl.int32)
    if has_evict:
        ei = tl.load(evict_items_ptr + plan_idx, mask=in_slice, other=-1)
        any_evict = tl.max((in_slice & (ei >= 0)).to(tl.int32), axis=0)

    if (any_fetch == 0) & (any_evict == 0):
        tl.store(state_ptr + _ST_ACTIVE, tl.cast(0, tl.int64))
        gdc_launch_dependents(use_pdl)
        return

    seq = tl.load(state_ptr + _ST_SEQ) + 1
    s_idx = (seq - 1) % num_ring_slots
    gen = (seq - 1) // num_ring_slots
    ring_base = tl.load(ring_ptr_ptr).to(tl.uint64)
    slot_u8 = tl.cast(ring_base, tl.pointer_type(tl.uint8)) + s_idx * slot_stride_bytes

    # Exact-equality backpressure on ring slot reuse.
    if gen > 0:
        free_ptr = (slot_u8 + _OFF_FREE_GEN).to(tl.pointer_type(tl.int64))
        ok_free = tl.atomic_poll(free_ptr, gen, sem="acquire", scope="sys", timeout_ns=timeout_ns)
        if not ok_free:
            tl.atomic_store(state_ptr + _ST_STATUS, seq, sem="release", scope="gpu")
            tl.store(state_ptr + _ST_ACTIVE, tl.cast(0, tl.int64))
            gdc_launch_dependents(use_pdl)
            return

    nf_hdr = tl.where(any_fetch != 0, count, 0).to(tl.int32)
    ne_hdr = tl.where(any_evict != 0, count, 0).to(tl.int32)
    tl.store((slot_u8 + _OFF_NUM_FETCH).to(tl.pointer_type(tl.int32)), nf_hdr, cache_modifier=".cs")
    tl.store((slot_u8 + _OFF_NUM_EVICT).to(tl.pointer_type(tl.int32)), ne_hdr, cache_modifier=".cs")
    tl.store(
        (slot_u8 + _OFF_NUM_SLABS).to(tl.pointer_type(tl.int32)),
        tl.cast(n_slabs, tl.int32),
        cache_modifier=".cs",
    )
    tl.store((slot_u8 + _OFF_TAG).to(tl.pointer_type(tl.int32)), tag, cache_modifier=".cs")
    tl.store((slot_u8 + _OFF_FLAGS).to(tl.pointer_type(tl.int32)), flags, cache_modifier=".cs")
    _store_promoted_mask(
        slot_u8,
        slots_ptr,
        fi,
        ioffs,
        in_slice,
        plan_idx,
        slot_start,
        prom_limit,
        any_fetch,
        max_items,
        has_fetch,
        has_slots,
    )

    if has_fetch and (any_fetch != 0):
        tl.store(
            (slot_u8 + _OFF_FETCH_ITEMS).to(tl.pointer_type(tl.int32)) + ioffs,
            fi,
            mask=in_slice,
            cache_modifier=".cs",
        )
    if has_evict and (any_evict != 0):
        tl.store(
            (slot_u8 + off_evict_items).to(tl.pointer_type(tl.int32)) + ioffs,
            ei,
            mask=in_slice,
            cache_modifier=".cs",
        )

    wait_global_stores(accelerator_backend)
    tl.debug_barrier()
    req_ptr = (slot_u8 + _OFF_REQ_SEQ).to(tl.pointer_type(tl.int64))
    ack_ptr = (slot_u8 + _OFF_ACK_SEQ).to(tl.pointer_type(tl.int64))
    tl.atomic_store(req_ptr, seq, sem="release", scope="sys")

    ok_ack = tl.atomic_poll(ack_ptr, seq, sem="acquire", scope="sys", timeout_ns=timeout_ns)
    if not ok_ack:
        tl.atomic_store(state_ptr + _ST_STATUS, seq, sem="release", scope="gpu")
        tl.store(state_ptr + _ST_ACTIVE, tl.cast(0, tl.int64))
        gdc_launch_dependents(use_pdl)
        return

    status = tl.load((slot_u8 + _OFF_STATUS).to(tl.pointer_type(tl.int32)), cache_modifier=".cs")
    if status != 0:
        tl.atomic_store(state_ptr + _ST_STATUS, seq, sem="release", scope="gpu")
        tl.store(state_ptr + _ST_ACTIVE, tl.cast(0, tl.int64))
        gdc_launch_dependents(use_pdl)
        return

    # Cache returned per-slab GPU pointers from mapped host slot into local VRAM scratch.
    zero_i64 = tl.zeros((max_items,), dtype=tl.int64)
    src_hdr_i64 = (slot_u8 + off_src_ptrs).to(tl.pointer_type(tl.int64))
    dst_hdr_i64 = (slot_u8 + off_dst_ptrs).to(tl.pointer_type(tl.int64))
    for s in tl.static_range(n_slabs):
        slab_off = s * max_items
        if has_fetch:
            if any_fetch != 0:
                sp = tl.load(
                    src_hdr_i64 + slab_off + ioffs, mask=in_slice, other=0, cache_modifier=".cs"
                )
                tl.store(scratch_ptrs_ptr + slab_off + ioffs, sp, mask=in_slice)
            else:
                tl.store(scratch_ptrs_ptr + slab_off + ioffs, zero_i64, mask=in_slice)
        if has_evict:
            dst_row_off = (max_slabs + s) * max_items
            if any_evict != 0:
                dp = tl.load(
                    dst_hdr_i64 + slab_off + ioffs, mask=in_slice, other=0, cache_modifier=".cs"
                )
                tl.store(scratch_ptrs_ptr + dst_row_off + ioffs, dp, mask=in_slice)
            else:
                tl.store(scratch_ptrs_ptr + dst_row_off + ioffs, zero_i64, mask=in_slice)

    tl.store(state_ptr + _ST_SEQ, seq)
    tl.store(state_ptr + _ST_ACTIVE, seq)
    gdc_launch_dependents(use_pdl)


@triton.jit
def slot_cache_exchange_slabs_u32_kernel(
    slab0_ptr,
    so0_ptr,
    ib0_ptr,
    put0_ptr,
    bytes0,
    ss0,
    ps0,
    tiles0,
    slab1_ptr,
    so1_ptr,
    ib1_ptr,
    put1_ptr,
    bytes1,
    ss1,
    ps1,
    tiles1,
    slab2_ptr,
    so2_ptr,
    ib2_ptr,
    put2_ptr,
    bytes2,
    ss2,
    ps2,
    ring_ptr_ptr,
    state_ptr,
    scratch_ptrs_ptr,
    fetch_items_ptr,
    evict_items_ptr,
    slots_ptr,
    src_indices_ptr,
    num_ops_ptr,
    plan_cap,
    num_vram_slots,
    num_item_bytes,
    num_put_rows,
    slice_start,
    slice_len,
    slot_start,
    slab_offset,
    total_tiles,
    num_blocks,
    num_ring_slots,
    slot_stride_bytes,
    n_slabs: tl.constexpr,
    slab_flags: tl.constexpr,
    max_items: tl.constexpr,
    max_slabs: tl.constexpr,
    has_fetch: tl.constexpr,
    has_evict: tl.constexpr,
    has_put: tl.constexpr,
    has_slots: tl.constexpr,
    has_src_indices: tl.constexpr,
    signal_done: tl.constexpr,
    use_pdl: tl.constexpr,
    block_w: tl.constexpr,
    accelerator_backend: tl.constexpr,
):
    """Multi-CTA bidirectional 1..3-slab H2D / D2H / Full-Duplex Swap kernel with done_seq."""
    gdc_wait(use_pdl)
    if tl.load(state_ptr + _ST_STATUS) != 0:
        return
    count = _resolve_slice_count(num_ops_ptr, plan_cap, slice_start, slice_len)
    if count <= 0:
        return

    active_seq = (
        tl.load(state_ptr + _ST_ACTIVE) if (has_fetch or has_evict) else tl.cast(0, tl.int64)
    )
    if (not has_put) and (active_seq == 0):
        return

    total_work = count * total_tiles
    work_id = tl.program_id(0)
    num_progs = tl.num_programs(0)
    tiles01 = tiles0 + tiles1
    while work_id < total_work:
        local_j = work_id // total_tiles
        rem_t = work_id - local_j * total_tiles
        if (n_slabs == 1) or (rem_t < tiles0):
            _exchange_slab_tile(
                local_j,
                rem_t,
                slab_offset,
                slab0_ptr,
                so0_ptr,
                ib0_ptr,
                put0_ptr,
                bytes0,
                ss0,
                ps0,
                scratch_ptrs_ptr,
                fetch_items_ptr,
                evict_items_ptr,
                slots_ptr,
                src_indices_ptr,
                slice_start,
                slot_start,
                num_vram_slots,
                num_item_bytes,
                num_put_rows,
                active_seq,
                max_items,
                max_slabs,
                (slab_flags & 1) != 0,
                (slab_flags & 2) != 0,
                (slab_flags & 4) != 0,
                has_fetch,
                has_evict,
                has_put,
                has_slots,
                has_src_indices,
                block_w,
            )
        elif (n_slabs == 2) or (rem_t < tiles01):
            _exchange_slab_tile(
                local_j,
                rem_t - tiles0,
                slab_offset + 1,
                slab1_ptr,
                so1_ptr,
                ib1_ptr,
                put1_ptr,
                bytes1,
                ss1,
                ps1,
                scratch_ptrs_ptr,
                fetch_items_ptr,
                evict_items_ptr,
                slots_ptr,
                src_indices_ptr,
                slice_start,
                slot_start,
                num_vram_slots,
                num_item_bytes,
                num_put_rows,
                active_seq,
                max_items,
                max_slabs,
                (slab_flags & 8) != 0,
                (slab_flags & 16) != 0,
                (slab_flags & 32) != 0,
                has_fetch,
                has_evict,
                has_put,
                has_slots,
                has_src_indices,
                block_w,
            )
        else:
            _exchange_slab_tile(
                local_j,
                rem_t - tiles01,
                slab_offset + 2,
                slab2_ptr,
                so2_ptr,
                ib2_ptr,
                put2_ptr,
                bytes2,
                ss2,
                ps2,
                scratch_ptrs_ptr,
                fetch_items_ptr,
                evict_items_ptr,
                slots_ptr,
                src_indices_ptr,
                slice_start,
                slot_start,
                num_vram_slots,
                num_item_bytes,
                num_put_rows,
                active_seq,
                max_items,
                max_slabs,
                (slab_flags & 64) != 0,
                (slab_flags & 128) != 0,
                (slab_flags & 256) != 0,
                has_fetch,
                has_evict,
                has_put,
                has_slots,
                has_src_indices,
                block_w,
            )
        work_id += num_progs

    if signal_done and (active_seq != 0):
        wait_global_stores(accelerator_backend)
        tl.debug_barrier()
        if num_blocks == 1:
            s_idx = (active_seq - 1) % num_ring_slots
            ring_base = tl.load(ring_ptr_ptr).to(tl.uint64)
            slot_u8 = tl.cast(ring_base, tl.pointer_type(tl.uint8)) + s_idx * slot_stride_bytes
            done_ptr = (slot_u8 + _OFF_DONE_SEQ).to(tl.pointer_type(tl.int64))
            tl.atomic_store(done_ptr, active_seq, sem="release", scope="sys")
        else:
            # System-scope acq_rel on local GPU VRAM arrive counter guarantees every CTA's prior
            # PCIe D2H writes are flushed to host visibility before the last CTA rings done_seq.
            done = tl.atomic_add(
                state_ptr + _ST_ARRIVE, tl.cast(1, tl.int64), sem="acq_rel", scope="sys"
            )
            if done == num_blocks - 1:
                tl.atomic_xchg(
                    state_ptr + _ST_ARRIVE, tl.cast(0, tl.int64), sem="relaxed", scope="gpu"
                )
                s_idx = (active_seq - 1) % num_ring_slots
                ring_base = tl.load(ring_ptr_ptr).to(tl.uint64)
                slot_u8 = tl.cast(ring_base, tl.pointer_type(tl.uint8)) + s_idx * slot_stride_bytes
                done_ptr = (slot_u8 + _OFF_DONE_SEQ).to(tl.pointer_type(tl.int64))
                tl.atomic_store(done_ptr, active_seq, sem="release", scope="sys")


__all__ = [
    "slot_cache_exchange_slabs_u32_kernel",
    "slot_cache_mailbox_doorbell_kernel",
]
