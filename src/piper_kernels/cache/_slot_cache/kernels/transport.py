"""Pure Triton JIT UVA byte-slab transport kernels (gather, multi-slab, swap, and put)."""

# Triton JIT kernels use uppercase constexpr names and untyped pointer parameters.
# ruff: noqa: N803
# pyright: reportArgumentType=false, reportCallIssue=false, reportGeneralTypeIssues=false

from __future__ import annotations

import triton
import triton.language as tl

from piper_kernels._triton.primitives import gdc_wait


@triton.jit
def _copy_or_swap_slab_tile(
    item,
    tile,
    host_ptr,
    dev_ptr,
    host_offsets_ptr,
    dev_offsets_ptr,
    copy_host_ids_ptr,
    copy_dev_slots_ptr,
    copy_is_swap_ptr,
    copy_tier_ids_ptr,
    tier_bytes_ptr,
    words_per_slot,
    host_stride_words,
    dev_stride_words,
    HAS_HOST_OFFSETS: tl.constexpr,
    HAS_DEV_OFFSETS: tl.constexpr,
    HAS_TIER_BYTES: tl.constexpr,
    ALLOW_SWAP: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    """Copy or full-duplex swap one ``BLOCK_W`` uint32 tile of ``item`` on one slab."""
    if HAS_TIER_BYTES:
        t_id = tl.load(copy_tier_ids_ptr + item).to(tl.int64)
        item_words = (tl.load(tier_bytes_ptr + t_id) >> 2).to(tl.int64)
    else:
        item_words = tl.cast(words_per_slot, tl.int64)
    tile_base = tile.to(tl.int64) * BLOCK_W
    if tile_base >= item_words:
        return

    h_id = tl.load(copy_host_ids_ptr + item).to(tl.int64)
    v_id = tl.load(copy_dev_slots_ptr + item).to(tl.int64)
    h_word_base = (
        (tl.load(host_offsets_ptr + h_id) >> 2) if HAS_HOST_OFFSETS else (h_id * host_stride_words)
    )
    v_word_base = (
        (tl.load(dev_offsets_ptr + v_id) >> 2) if HAS_DEV_OFFSETS else (v_id * dev_stride_words)
    )

    offs = tile_base + tl.arange(0, BLOCK_W).to(tl.int64)
    mask = offs < item_words
    h_addr = host_ptr.to(tl.pointer_type(tl.uint32)) + h_word_base + offs
    v_addr = dev_ptr.to(tl.pointer_type(tl.uint32)) + v_word_base + offs

    if ALLOW_SWAP and (tl.load(copy_is_swap_ptr + item) != 0):
        old_v = tl.load(v_addr, mask=mask, other=0)
        new_h = tl.load(h_addr, mask=mask, other=0)
        tl.store(h_addr, old_v, mask=mask)
        tl.store(v_addr, new_h, mask=mask)
        return

    tl.store(v_addr, tl.load(h_addr, mask=mask, other=0), mask=mask)


@triton.jit
def slot_cache_uva_transfer_u32_kernel(
    host0_ptr,
    dev0_ptr,
    ho0_ptr,
    do0_ptr,
    tb0_ptr,
    words0,
    hs0,
    ds0,
    tiles0,
    host1_ptr,
    dev1_ptr,
    ho1_ptr,
    do1_ptr,
    tb1_ptr,
    words1,
    hs1,
    ds1,
    tiles1,
    host2_ptr,
    dev2_ptr,
    ho2_ptr,
    do2_ptr,
    tb2_ptr,
    words2,
    hs2,
    ds2,
    copy_host_ids_ptr,
    copy_dev_slots_ptr,
    copy_is_swap_ptr,
    copy_tier_ids_ptr,
    num_copies_ptr,
    total_tiles,
    N_SLABS: tl.constexpr,
    SLAB_FLAGS: tl.constexpr,
    ALLOW_SWAP: tl.constexpr,
    BLOCK_W: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    """Copy or full-duplex swap ``num_copies`` slots across 1..3 slabs in one launch."""
    gdc_wait(USE_PDL)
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
        if (N_SLABS == 1) or (rem < tiles0):
            _copy_or_swap_slab_tile(
                item,
                rem,
                host0_ptr,
                dev0_ptr,
                ho0_ptr,
                do0_ptr,
                copy_host_ids_ptr,
                copy_dev_slots_ptr,
                copy_is_swap_ptr,
                copy_tier_ids_ptr,
                tb0_ptr,
                words0,
                hs0,
                ds0,
                (SLAB_FLAGS & 1) != 0,
                (SLAB_FLAGS & 2) != 0,
                (SLAB_FLAGS & 4) != 0,
                ALLOW_SWAP,
                BLOCK_W,
            )
        elif (N_SLABS == 2) or (rem < tiles01):
            _copy_or_swap_slab_tile(
                item,
                rem - tiles0,
                host1_ptr,
                dev1_ptr,
                ho1_ptr,
                do1_ptr,
                copy_host_ids_ptr,
                copy_dev_slots_ptr,
                copy_is_swap_ptr,
                copy_tier_ids_ptr,
                tb1_ptr,
                words1,
                hs1,
                ds1,
                (SLAB_FLAGS & 8) != 0,
                (SLAB_FLAGS & 16) != 0,
                (SLAB_FLAGS & 32) != 0,
                ALLOW_SWAP,
                BLOCK_W,
            )
        else:
            _copy_or_swap_slab_tile(
                item,
                rem - tiles01,
                host2_ptr,
                dev2_ptr,
                ho2_ptr,
                do2_ptr,
                copy_host_ids_ptr,
                copy_dev_slots_ptr,
                copy_is_swap_ptr,
                copy_tier_ids_ptr,
                tb2_ptr,
                words2,
                hs2,
                ds2,
                (SLAB_FLAGS & 64) != 0,
                (SLAB_FLAGS & 128) != 0,
                (SLAB_FLAGS & 256) != 0,
                ALLOW_SWAP,
                BLOCK_W,
            )
        work_id += num_progs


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
    HAS_HOST_OFFSETS: tl.constexpr,
    HAS_DEV_OFFSETS: tl.constexpr,
    BLOCK_W: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    """Single-pass write-through: load ``src[src_id]`` once and tee to device and pinned host."""
    gdc_wait(USE_PDL)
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

        offs = tile.to(tl.int64) * BLOCK_W + tl.arange(0, BLOCK_W).to(tl.int64)
        mask = offs < words_per_slot
        src_addr = src_ptr.to(tl.pointer_type(tl.uint32)) + (s_id * src_stride_words) + offs
        val = tl.load(src_addr, mask=mask, other=0)

        if v_id >= 0:
            v_word_base = (
                (tl.load(dev_offsets_ptr + v_id) >> 2)
                if HAS_DEV_OFFSETS
                else (v_id * dev_stride_words)
            )
            v_addr = dev_ptr.to(tl.pointer_type(tl.uint32)) + v_word_base + offs
            tl.store(v_addr, val, mask=mask)

        if h_id >= 0:
            h_word_base = (
                (tl.load(host_offsets_ptr + h_id) >> 2)
                if HAS_HOST_OFFSETS
                else (h_id * host_stride_words)
            )
            h_addr = host_ptr.to(tl.pointer_type(tl.uint32)) + h_word_base + offs
            tl.store(h_addr, val, mask=mask)
        work_id += num_progs
