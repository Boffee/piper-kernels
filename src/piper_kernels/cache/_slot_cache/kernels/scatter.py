"""Pure Triton JIT predicated pinned-host -> device slab scatter kernel."""

# Triton JIT kernels use untyped pointer and constexpr signatures not modeled by static type stubs.
# pyright: reportArgumentType=false, reportCallIssue=false, reportGeneralTypeIssues=false

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def _scatter_slab_tile(
    local_j,
    tile,
    src_ptr,
    dst_ptr,
    dst_offsets_ptr,
    item_bytes_ptr,
    item_ids_ptr,
    dst_slots_ptr,
    slice_start,
    dst_slot_start,
    num_dst_slots,
    num_item_bytes,
    slot_bytes,
    src_stride_words,
    dst_stride_words,
    has_dst_offsets: tl.constexpr,
    has_item_bytes: tl.constexpr,
    has_dst_slots: tl.constexpr,
    block_w: tl.constexpr,
):
    """Copy one ``block_w`` uint32 tile of staged row ``local_j`` into its GPU destination slot."""
    plan_idx = tl.cast(slice_start, tl.int64) + local_j.to(tl.int64)
    if has_item_bytes:
        e_id = tl.load(item_ids_ptr + plan_idx).to(tl.int64)
        e_ok = (e_id >= 0) & (e_id < num_item_bytes)
        raw_bytes = tl.load(item_bytes_ptr + tl.where(e_ok, e_id, 0), mask=e_ok, other=0).to(
            tl.int64
        )
        clamped_bytes = tl.minimum(tl.maximum(raw_bytes, 0), tl.cast(slot_bytes, tl.int64))
        item_words = clamped_bytes >> 2
        total_words_ceil = (clamped_bytes + 3) >> 2
    else:
        clamped_bytes = tl.cast(slot_bytes, tl.int64)
        item_words = clamped_bytes >> 2
        total_words_ceil = item_words

    tile_base = tile.to(tl.int64) * block_w
    if tile_base >= total_words_ceil:
        return

    if has_dst_slots:
        v_id = tl.load(dst_slots_ptr + plan_idx).to(tl.int64)
        if (v_id < 0) | (v_id >= num_dst_slots):
            return
    else:
        v_id = tl.cast(dst_slot_start, tl.int64) + local_j.to(tl.int64)

    h_word_base = local_j.to(tl.int64) * src_stride_words
    v_word_base = (
        (tl.load(dst_offsets_ptr + v_id) >> 2) if has_dst_offsets else (v_id * dst_stride_words)
    )
    offs = tile_base + tl.arange(0, block_w)
    h_addr = src_ptr.to(tl.pointer_type(tl.uint32)) + h_word_base + offs
    v_addr = dst_ptr.to(tl.pointer_type(tl.uint32)) + v_word_base + offs

    # Full interior tiles use unmasked loads/stores so Triton emits 128-bit ld.global.v4.b32
    # over PCIe even when item_bytes is loaded dynamically from GPU memory.
    if tile_base + block_w <= item_words:
        tl.store(v_addr, tl.load(h_addr))
        return

    mask = offs < item_words
    tl.store(v_addr, tl.load(h_addr, mask=mask, other=0), mask=mask)

    if has_item_bytes:
        rem_bytes = clamped_bytes & 3
        if (rem_bytes != 0) & (tile.to(tl.int64) == (item_words // block_w)):
            tail_offs = tl.arange(0, 4).to(tl.int64)
            tail_mask = tail_offs < rem_bytes
            byte_off = (item_words << 2) + tail_offs
            h_byte_base = local_j.to(tl.int64) * (tl.cast(src_stride_words, tl.int64) << 2)
            v_byte_base = (
                tl.load(dst_offsets_ptr + v_id)
                if has_dst_offsets
                else (v_id * (tl.cast(dst_stride_words, tl.int64) << 2))
            )
            tl.store(
                dst_ptr + v_byte_base + byte_off,
                tl.load(src_ptr + h_byte_base + byte_off, mask=tail_mask, other=0),
                mask=tail_mask,
            )


@triton.jit
def slot_cache_scatter_slabs_u32_kernel(
    src0_ptr,
    dst0_ptr,
    do0_ptr,
    ib0_ptr,
    bytes0,
    ss0,
    ds0,
    tiles0,
    src1_ptr,
    dst1_ptr,
    do1_ptr,
    ib1_ptr,
    bytes1,
    ss1,
    ds1,
    tiles1,
    src2_ptr,
    dst2_ptr,
    do2_ptr,
    ib2_ptr,
    bytes2,
    ss2,
    ds2,
    item_ids_ptr,
    dst_slots_ptr,
    num_items_ptr,
    plan_cap,
    num_dst_slots,
    num_item_bytes,
    slice_start,
    slice_len,
    dst_slot_start,
    total_tiles,
    n_slabs: tl.constexpr,
    slab_flags: tl.constexpr,
    has_dst_slots: tl.constexpr,
    block_w: tl.constexpr,
):
    """Predicated pinned-host -> VRAM scatter across 1..3 slabs with bounded CTA footprint."""
    raw_total = tl.load(num_items_ptr).to(tl.int64)
    total = tl.minimum(tl.maximum(raw_total, 0), tl.cast(plan_cap, tl.int64))
    rem = total - tl.cast(slice_start, tl.int64)
    count = tl.minimum(tl.maximum(rem, 0), tl.cast(slice_len, tl.int64)).to(tl.int32)
    if count <= 0:
        return

    total_work = count * total_tiles
    work_id = tl.program_id(0)
    num_progs = tl.num_programs(0)
    tiles01 = tiles0 + tiles1
    while work_id < total_work:
        local_j = work_id // total_tiles
        rem_t = work_id - local_j * total_tiles
        if (n_slabs == 1) or (rem_t < tiles0):
            _scatter_slab_tile(
                local_j,
                rem_t,
                src0_ptr,
                dst0_ptr,
                do0_ptr,
                ib0_ptr,
                item_ids_ptr,
                dst_slots_ptr,
                slice_start,
                dst_slot_start,
                num_dst_slots,
                num_item_bytes,
                bytes0,
                ss0,
                ds0,
                (slab_flags & 1) != 0,
                (slab_flags & 2) != 0,
                has_dst_slots,
                block_w,
            )
        elif (n_slabs == 2) or (rem_t < tiles01):
            _scatter_slab_tile(
                local_j,
                rem_t - tiles0,
                src1_ptr,
                dst1_ptr,
                do1_ptr,
                ib1_ptr,
                item_ids_ptr,
                dst_slots_ptr,
                slice_start,
                dst_slot_start,
                num_dst_slots,
                num_item_bytes,
                bytes1,
                ss1,
                ds1,
                (slab_flags & 8) != 0,
                (slab_flags & 16) != 0,
                has_dst_slots,
                block_w,
            )
        else:
            _scatter_slab_tile(
                local_j,
                rem_t - tiles01,
                src2_ptr,
                dst2_ptr,
                do2_ptr,
                ib2_ptr,
                item_ids_ptr,
                dst_slots_ptr,
                slice_start,
                dst_slot_start,
                num_dst_slots,
                num_item_bytes,
                bytes2,
                ss2,
                ds2,
                (slab_flags & 64) != 0,
                (slab_flags & 128) != 0,
                has_dst_slots,
                block_w,
            )
        work_id += num_progs


__all__ = ["slot_cache_scatter_slabs_u32_kernel"]
