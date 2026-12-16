"""Pure Triton JIT inclusive UVA byte-slab transport kernels (H2D gather and write-through put)."""

# Triton JIT kernels use untyped pointer and constexpr signatures not modeled by static type stubs.
# pyright: reportArgumentType=false, reportCallIssue=false, reportGeneralTypeIssues=false

from __future__ import annotations

import triton
import triton.language as tl

from piper_kernels._triton.primitives import gdc_wait


@triton.jit
def _copy_slab_tile(
    item,
    tile,
    host_ptr,
    dev_ptr,
    host_offsets_ptr,
    dev_offsets_ptr,
    copy_host_ids_ptr,
    copy_dev_slots_ptr,
    words_per_slot,
    host_stride_words,
    dev_stride_words,
    has_host_offsets: tl.constexpr,
    has_dev_offsets: tl.constexpr,
    block_w: tl.constexpr,
):
    """Copy one ``BLOCK_W`` uint32 tile of ``item`` from pinned host to VRAM on one slab."""
    item_words = tl.cast(words_per_slot, tl.int64)
    tile_base = tile.to(tl.int64) * block_w
    if tile_base >= item_words:
        return

    h_id = tl.load(copy_host_ids_ptr + item).to(tl.int64)
    v_id = tl.load(copy_dev_slots_ptr + item).to(tl.int64)
    h_word_base = (
        (tl.load(host_offsets_ptr + h_id) >> 2) if has_host_offsets else (h_id * host_stride_words)
    )
    v_word_base = (
        (tl.load(dev_offsets_ptr + v_id) >> 2) if has_dev_offsets else (v_id * dev_stride_words)
    )

    offs = tile_base + tl.arange(0, block_w).to(tl.int64)
    h_addr = host_ptr.to(tl.pointer_type(tl.uint32)) + h_word_base + offs
    v_addr = dev_ptr.to(tl.pointer_type(tl.uint32)) + v_word_base + offs
    # Full interior tiles use unmasked loads/stores so Triton emits 128-bit ld.global.v4.b32
    # over PCIe even when words_per_slot is not a multiple of block_w.
    if tile_base + block_w <= item_words:
        tl.store(v_addr, tl.load(h_addr))
        return
    mask = offs < item_words
    tl.store(v_addr, tl.load(h_addr, mask=mask, other=0), mask=mask)


@triton.jit
def slot_cache_uva_transfer_u32_kernel(
    host0_ptr,
    dev0_ptr,
    ho0_ptr,
    do0_ptr,
    words0,
    hs0,
    ds0,
    tiles0,
    host1_ptr,
    dev1_ptr,
    ho1_ptr,
    do1_ptr,
    words1,
    hs1,
    ds1,
    tiles1,
    host2_ptr,
    dev2_ptr,
    ho2_ptr,
    do2_ptr,
    words2,
    hs2,
    ds2,
    copy_host_ids_ptr,
    copy_dev_slots_ptr,
    num_copies_ptr,
    total_tiles,
    n_slabs: tl.constexpr,
    slab_flags: tl.constexpr,
    block_w: tl.constexpr,
    use_pdl: tl.constexpr = False,
):
    """Copy ``num_copies`` slots H2D across 1..3 slabs in one launch."""
    gdc_wait(use_pdl)
    n_copies = tl.load(num_copies_ptr)
    if n_copies <= 0:
        return

    total_work = n_copies * total_tiles
    work_id = tl.program_id(0)
    num_progs = tl.num_programs(0)
    tiles01 = tiles0 + tiles1
    while work_id < total_work:
        item = work_id // total_tiles
        rem = work_id - item * total_tiles
        if (n_slabs == 1) or (rem < tiles0):
            _copy_slab_tile(
                item,
                rem,
                host0_ptr,
                dev0_ptr,
                ho0_ptr,
                do0_ptr,
                copy_host_ids_ptr,
                copy_dev_slots_ptr,
                words0,
                hs0,
                ds0,
                (slab_flags & 1) != 0,
                (slab_flags & 2) != 0,
                block_w,
            )
        elif (n_slabs == 2) or (rem < tiles01):
            _copy_slab_tile(
                item,
                rem - tiles0,
                host1_ptr,
                dev1_ptr,
                ho1_ptr,
                do1_ptr,
                copy_host_ids_ptr,
                copy_dev_slots_ptr,
                words1,
                hs1,
                ds1,
                (slab_flags & 4) != 0,
                (slab_flags & 8) != 0,
                block_w,
            )
        else:
            _copy_slab_tile(
                item,
                rem - tiles01,
                host2_ptr,
                dev2_ptr,
                ho2_ptr,
                do2_ptr,
                copy_host_ids_ptr,
                copy_dev_slots_ptr,
                words2,
                hs2,
                ds2,
                (slab_flags & 16) != 0,
                (slab_flags & 32) != 0,
                block_w,
            )
        work_id += num_progs


@triton.jit
def _store_slot_u32_tile(
    dst_ptr,
    offsets_ptr,
    slot_id,
    stride_words,
    offs,
    val,
    mask,
    has_offsets: tl.constexpr,
    masked: tl.constexpr,
):
    """Store one uint32 tile to ``dst_ptr`` when ``slot_id >= 0`` (unmasked on interior tiles)."""
    if slot_id >= 0:
        word_base = (
            (tl.load(offsets_ptr + slot_id) >> 2) if has_offsets else (slot_id * stride_words)
        )
        addr = dst_ptr.to(tl.pointer_type(tl.uint32)) + word_base + offs
        if masked:
            tl.store(addr, val, mask=mask)
        else:
            tl.store(addr, val)


@triton.jit
def slot_cache_uva_put_u32_kernel(
    src_ptr,
    host_ptr,
    dev_ptr,
    host_offsets_ptr,
    dev_offsets_ptr,
    copy_src_ids_ptr,
    copy_host_ids_ptr,
    copy_dev_slots_ptr,
    num_copies_ptr,
    words_per_slot,
    src_stride_words,
    host_stride_words,
    dev_stride_words,
    tiles_per_item,
    has_host_offsets: tl.constexpr,
    has_dev_offsets: tl.constexpr,
    block_w: tl.constexpr,
    use_pdl: tl.constexpr = False,
):
    """Single-pass write-through: load ``src[src_id]`` once and tee to device and pinned host."""
    gdc_wait(use_pdl)
    n_copies = tl.load(num_copies_ptr)
    if n_copies <= 0:
        return

    total_work = n_copies * tiles_per_item
    work_id = tl.program_id(0)
    num_progs = tl.num_programs(0)
    while work_id < total_work:
        item = work_id // tiles_per_item
        tile = work_id - item * tiles_per_item
        s_id = tl.load(copy_src_ids_ptr + item).to(tl.int64)
        h_id = tl.load(copy_host_ids_ptr + item).to(tl.int64)
        v_id = tl.load(copy_dev_slots_ptr + item).to(tl.int64)

        tile_base = tile.to(tl.int64) * block_w
        item_words = tl.cast(words_per_slot, tl.int64)
        offs = tile_base + tl.arange(0, block_w).to(tl.int64)
        src_addr = src_ptr.to(tl.pointer_type(tl.uint32)) + (s_id * src_stride_words) + offs
        if tile_base + block_w <= item_words:
            val = tl.load(src_addr)
            _store_slot_u32_tile(
                dev_ptr, dev_offsets_ptr, v_id, dev_stride_words, offs, val, None,
                has_offsets=has_dev_offsets, masked=False,
            )  # fmt: skip
            _store_slot_u32_tile(
                host_ptr, host_offsets_ptr, h_id, host_stride_words, offs, val, None,
                has_offsets=has_host_offsets, masked=False,
            )  # fmt: skip
        else:
            mask = offs < item_words
            val = tl.load(src_addr, mask=mask, other=0)
            _store_slot_u32_tile(
                dev_ptr, dev_offsets_ptr, v_id, dev_stride_words, offs, val, mask,
                has_offsets=has_dev_offsets, masked=True,
            )  # fmt: skip
            _store_slot_u32_tile(
                host_ptr, host_offsets_ptr, h_id, host_stride_words, offs, val, mask,
                has_offsets=has_host_offsets, masked=True,
            )  # fmt: skip
        work_id += num_progs
