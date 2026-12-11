"""Policy-agnostic GPU Triton UVA byte-slab transport (gather, multi-slab, & swap)."""

# Triton JIT kernels use uppercase constexpr names and untyped pointer parameters.
# ruff: noqa: ANN001, ANN202, N803, PLR0913, PLR0917
# pyright: reportArgumentType=false, reportCallIssue=false, reportGeneralTypeIssues=false

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from piper_kernels._triton.primitives import gdc_wait
from piper_kernels._triton.runtime import device_context
from piper_kernels._triton.targets import AcceleratorTarget

_MAX_TRANSFER_GRID = 512


@dataclass(frozen=True, slots=True)
class UvaSlabTransfer:
    """Per-slab metadata bundle for single- or fused multi-slab UVA transfers."""

    host: torch.Tensor
    device: torch.Tensor
    host_offsets: torch.Tensor | None
    device_offsets: torch.Tensor | None
    slot_bytes: int | torch.SymInt
    host_stride: int
    dev_stride: int
    tier_bytes: torch.Tensor | None = None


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
def _uva_transfer_u32_kernel(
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


def select_transfer_geometry(slot_bytes: int) -> tuple[int, int, int]:
    """Choose ``(block_words, tiles_per_item, num_warps)`` from ``slot_bytes``."""
    words = slot_bytes // 4
    if words <= 1024:
        return max(64, triton.next_power_of_2(words)), 1, 4
    block_w = 1024 if words <= 4096 else 4096
    return block_w, triton.cdiv(words, block_w), 8


def launch_uva_transfer_slabs(
    slabs: Sequence[UvaSlabTransfer],
    *,
    copy_host_ids: torch.Tensor,
    copy_dev_slots: torch.Tensor,
    copy_is_swap: torch.Tensor | None,
    num_copies: torch.Tensor,
    max_copies: int,
    allow_swap: bool,
    copy_tier_ids: torch.Tensor | None = None,
    use_pdl: bool = False,
) -> None:
    """Launch fused UVA transfers across ``slabs`` (up to 3 slabs per kernel launch)."""
    if max_copies <= 0 or not slabs:
        return
    dev = slabs[0].device.device
    eff_allow_swap = bool(allow_swap and copy_is_swap is not None)
    dev_pdl = AcceleratorTarget.from_device(dev).supports_pdl
    swap_arg = copy_is_swap if copy_is_swap is not None else num_copies
    tier_arg = copy_tier_ids if copy_tier_ids is not None else num_copies

    with device_context(dev):
        for start in range(0, len(slabs), 3):
            group = slabs[start : start + 3]
            n_slabs = len(group)
            block_w, _, num_warps = select_transfer_geometry(max(s.slot_bytes for s in group))
            slab_args: list[object] = []
            total_tiles = 0
            slab_flags = 0
            for i in range(3):
                active = i < n_slabs
                s = group[i] if active else group[0]
                tiles_i = triton.cdiv(s.slot_bytes // 4, block_w) if active else 0
                total_tiles += tiles_i
                if active:
                    if s.host_offsets is not None:
                        slab_flags |= 1 << (3 * i)
                    if s.device_offsets is not None:
                        slab_flags |= 1 << (3 * i + 1)
                    if copy_tier_ids is not None and s.tier_bytes is not None:
                        slab_flags |= 1 << (3 * i + 2)
                slab_args.extend(
                    (
                        s.host,
                        s.device,
                        s.host_offsets if s.host_offsets is not None else num_copies,
                        s.device_offsets if s.device_offsets is not None else num_copies,
                        s.tier_bytes if s.tier_bytes is not None else num_copies,
                        s.slot_bytes // 4,
                        s.host_stride // 4,
                        s.dev_stride // 4,
                    )
                )
                if i < 2:
                    slab_args.append(tiles_i)
            eff_pdl = bool(use_pdl and start == 0 and dev_pdl)
            pdl_opts: dict[str, object] = {"launch_pdl": True} if eff_pdl else {}
            grid_n = min(max_copies * total_tiles, _MAX_TRANSFER_GRID)
            _uva_transfer_u32_kernel[(grid_n,)](
                *slab_args,
                copy_host_ids,
                copy_dev_slots,
                swap_arg,
                tier_arg,
                num_copies,
                total_tiles,
                N_SLABS=n_slabs,
                SLAB_FLAGS=slab_flags,
                ALLOW_SWAP=eff_allow_swap,
                BLOCK_W=block_w,
                USE_PDL=eff_pdl,
                num_warps=num_warps,
                **pdl_opts,
            )


@triton.jit
def _uva_put_u32_kernel(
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


def launch_uva_put(
    *,
    src: torch.Tensor,
    host: torch.Tensor,
    device: torch.Tensor,
    host_offsets: torch.Tensor | None,
    device_offsets: torch.Tensor | None,
    slot_bytes: int | torch.SymInt,
    src_row_stride_bytes: int,
    host_row_stride_bytes: int,
    device_row_stride_bytes: int,
    copy_src_ids: torch.Tensor,
    copy_host_ids: torch.Tensor,
    copy_dev_slots: torch.Tensor,
    num_copies: torch.Tensor,
    max_copies: int,
    use_pdl: bool = False,
) -> None:
    """Launch ``_uva_put_u32_kernel`` over a static bounded ``max_copies`` grid."""
    if max_copies <= 0:
        return
    block_w, tiles_per_item, num_warps = select_transfer_geometry(slot_bytes)
    eff_pdl = bool(use_pdl and AcceleratorTarget.from_device(device.device).supports_pdl)
    pdl_opts: dict[str, object] = {"launch_pdl": True} if eff_pdl else {}
    grid_n = min(max_copies * tiles_per_item, _MAX_TRANSFER_GRID)
    with device_context(device.device):
        _uva_put_u32_kernel[(grid_n,)](
            src,
            host,
            device,
            host_offsets if host_offsets is not None else num_copies,
            device_offsets if device_offsets is not None else num_copies,
            copy_src_ids,
            copy_host_ids,
            copy_dev_slots,
            num_copies,
            slot_bytes // 4,
            src_row_stride_bytes // 4,
            host_row_stride_bytes // 4,
            device_row_stride_bytes // 4,
            tiles_per_item,
            HAS_HOST_OFFSETS=host_offsets is not None,
            HAS_DEV_OFFSETS=device_offsets is not None,
            BLOCK_W=block_w,
            USE_PDL=eff_pdl,
            num_warps=num_warps,
            **pdl_opts,
        )


__all__ = [
    "UvaSlabTransfer",
    "launch_uva_put",
    "launch_uva_transfer_slabs",
    "select_transfer_geometry",
]
