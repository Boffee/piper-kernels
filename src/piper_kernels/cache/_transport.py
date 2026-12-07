"""Policy-agnostic GPU Triton UVA byte-slab transport (1-way gather & full-duplex swap)."""

# Triton JIT kernels use uppercase constexpr names and untyped pointer parameters.
# ruff: noqa: ANN001, ANN202, N803, PLR0913, PLR0917
# pyright: reportArgumentType=false, reportCallIssue=false, reportGeneralTypeIssues=false

from __future__ import annotations

import torch
import triton
import triton.language as tl

from piper_kernels._triton.primitives import gdc_wait
from piper_kernels._triton.runtime import device_context
from piper_kernels._triton.targets import AcceleratorTarget


@triton.jit
def _uva_transfer_u32_kernel(
    host_ptr,
    dev_ptr,
    host_offsets_ptr,
    dev_offsets_ptr,
    copy_host_ids_ptr,
    copy_dev_slots_ptr,
    copy_is_swap_ptr,
    copy_tier_ids_ptr,
    tier_bytes_ptr,
    num_copies_ptr,
    words_per_slot,
    host_stride_words,
    dev_stride_words,
    tiles_per_item,
    HAS_HOST_OFFSETS: tl.constexpr,
    HAS_DEV_OFFSETS: tl.constexpr,
    HAS_TIER_BYTES: tl.constexpr,
    ALLOW_SWAP: tl.constexpr,
    BLOCK_W: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    """Copy or full-duplex swap ``num_copies`` slots between pinned host and device."""
    pid = tl.program_id(0)
    item = pid // tiles_per_item
    gdc_wait(USE_PDL)
    if item >= tl.load(num_copies_ptr):
        return

    tile = pid % tiles_per_item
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


def select_transfer_geometry(slot_bytes: int) -> tuple[int, int, int]:
    """Choose ``(block_words, tiles_per_item, num_warps)`` from ``slot_bytes``."""
    words = slot_bytes // 4
    if words <= 1024:
        return max(64, triton.next_power_of_2(words)), 1, 4
    block_w = 1024 if words <= 4096 else 4096
    return block_w, triton.cdiv(words, block_w), 8


def launch_uva_transfer(
    *,
    host: torch.Tensor,
    device: torch.Tensor,
    host_offsets: torch.Tensor | None,
    device_offsets: torch.Tensor | None,
    slot_bytes: int,
    host_row_stride_bytes: int,
    device_row_stride_bytes: int,
    copy_host_ids: torch.Tensor,
    copy_dev_slots: torch.Tensor,
    copy_is_swap: torch.Tensor | None,
    num_copies: torch.Tensor,
    max_copies: int,
    allow_swap: bool,
    copy_tier_ids: torch.Tensor | None = None,
    tier_bytes: torch.Tensor | None = None,
    use_pdl: bool = False,
) -> None:
    """Launch ``_uva_transfer_u32_kernel`` over a static ``max_copies`` grid."""
    if max_copies <= 0:
        return
    block_w, tiles_per_item, num_warps = select_transfer_geometry(slot_bytes)
    has_tier_bytes = copy_tier_ids is not None and tier_bytes is not None
    eff_allow_swap = bool(allow_swap and copy_is_swap is not None)
    eff_pdl = bool(use_pdl and AcceleratorTarget.from_device(device.device).supports_pdl)
    pdl_opts: dict[str, object] = {"launch_pdl": True} if eff_pdl else {}
    with device_context(device.device):
        _uva_transfer_u32_kernel[(max_copies * tiles_per_item,)](
            host,
            device,
            host_offsets if host_offsets is not None else num_copies,
            device_offsets if device_offsets is not None else num_copies,
            copy_host_ids,
            copy_dev_slots,
            copy_is_swap if copy_is_swap is not None else num_copies,
            copy_tier_ids if copy_tier_ids is not None else num_copies,
            tier_bytes if tier_bytes is not None else num_copies,
            num_copies,
            slot_bytes // 4,
            host_row_stride_bytes // 4,
            device_row_stride_bytes // 4,
            tiles_per_item,
            HAS_HOST_OFFSETS=host_offsets is not None,
            HAS_DEV_OFFSETS=device_offsets is not None,
            HAS_TIER_BYTES=has_tier_bytes,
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
    pid = tl.program_id(0)
    item = pid // tiles_per_item
    gdc_wait(USE_PDL)
    if item >= tl.load(num_copies_ptr):
        return

    tile = pid % tiles_per_item
    s_id = tl.load(copy_src_ids_ptr + item).to(tl.int64)
    h_id = tl.load(copy_host_ids_ptr + item).to(tl.int64)
    v_id = tl.load(copy_dev_slots_ptr + item).to(tl.int64)

    offs = tile.to(tl.int64) * BLOCK_W + tl.arange(0, BLOCK_W).to(tl.int64)
    mask = offs < words_per_slot
    src_addr = src_ptr.to(tl.pointer_type(tl.uint32)) + (s_id * src_stride_words) + offs
    val = tl.load(src_addr, mask=mask, other=0)

    if v_id >= 0:
        v_word_base = (
            (tl.load(dev_offsets_ptr + v_id) >> 2) if HAS_DEV_OFFSETS else (v_id * dev_stride_words)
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


def launch_uva_put(
    *,
    src: torch.Tensor,
    host: torch.Tensor,
    device: torch.Tensor,
    host_offsets: torch.Tensor | None,
    device_offsets: torch.Tensor | None,
    slot_bytes: int,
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
    """Launch ``_uva_put_u32_kernel`` over a static ``max_copies`` grid."""
    if max_copies <= 0:
        return
    block_w, tiles_per_item, num_warps = select_transfer_geometry(slot_bytes)
    eff_pdl = bool(use_pdl and AcceleratorTarget.from_device(device.device).supports_pdl)
    pdl_opts: dict[str, object] = {"launch_pdl": True} if eff_pdl else {}
    with device_context(device.device):
        _uva_put_u32_kernel[(max_copies * tiles_per_item,)](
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


__all__ = ["launch_uva_put", "launch_uva_transfer", "select_transfer_geometry"]
