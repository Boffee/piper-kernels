"""Shared host orchestration, lazy vendor backend routing, and Triton launches for ``cache``."""

# Triton JITFunction grid launches pass constexprs and compiler kwargs dynamically.
# pyright: reportArgumentType=false, reportCallIssue=false

from __future__ import annotations

from collections.abc import Sequence
from functools import cache

import torch

from piper_kernels._triton.runtime import device_context
from piper_kernels._triton.targets import AcceleratorTarget

from . import kernels
from .contracts import (
    ScatterSlabOperands,
    SlotCacheBackend,
    SlotCacheInputs,
    SlotCachePlan,
    UvaSlabOperands,
)


def _align16(n: int) -> int:
    return ((n + 15) // 16) * 16


@cache
def _get_nvidia_backend() -> SlotCacheBackend:
    from ._nvidia.backend import BACKEND  # noqa: PLC0415

    return BACKEND


@cache
def _get_amd_backend() -> SlotCacheBackend:
    from ._amd.backend import BACKEND  # noqa: PLC0415

    return BACKEND


def _select_backend(
    target: AcceleratorTarget,
    backend: SlotCacheBackend | None = None,
) -> SlotCacheBackend:
    if backend is not None:
        return backend
    if target.is_nvidia_cuda:
        return _get_nvidia_backend()
    if target.is_amd_hip:
        return _get_amd_backend()
    raise ValueError(f"SlotCache has no native backend for {target}")


def select_slot_cache_plan(
    target: AcceleratorTarget,
    inputs: SlotCacheInputs,
    *,
    backend: SlotCacheBackend | None = None,
) -> SlotCachePlan:
    """Resolve the vendor cache execution plan for ``target`` and ``inputs``."""
    return _select_backend(target, backend).plan(target, inputs)


def launch_s3_fifo_fetch_plan(  # noqa: PLR0913 - validated S3-FIFO fetch launcher ABI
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
    use_pdl: bool = False,
    target: AcceleratorTarget | None = None,
    backend: SlotCacheBackend | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Run fused 1-launch GPU S3-FIFO fetch planner and return copy plan + ``out_slots``."""
    dev = item_to_slot.device
    num_items, num_resident = int(item_to_slot.shape[0]), int(slot_to_item.shape[0])
    num_scratch, num_req = int(scratch_items.shape[0]), int(requested_ids_flat.shape[0])
    eff_max_promote = min(num_req, max_promote) if (promote and num_resident > 0) else 0
    max_copies = min(num_req, eff_max_promote + num_scratch)

    resolved_target = AcceleratorTarget.from_device(dev) if target is None else target
    s3_plan = _select_backend(resolved_target, backend).plan_s3_fifo(
        resolved_target,
        SlotCacheInputs(num_requested=num_req, max_copies=max_copies, use_pdl=use_pdl),
    )

    mc_len, nr_len = _align16(max(1, max_copies)), _align16(max(1, num_req))
    work_stride = 4 * s3_plan.block_w
    ws = torch.empty((16 + 2 * mc_len + nr_len + work_stride,), dtype=torch.int32, device=dev)
    out_slots = torch.empty((num_req,), dtype=torch.int32, device=dev)
    pdl_opts: dict[str, object] = {"launch_pdl": True} if s3_plan.use_pdl else {}

    with device_context(dev):
        kernels.slot_cache_s3_fifo_fetch_kernel[(1,)](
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
            promote=promote,
            cm=s3_plan.cache_modifier,
            use_pdl=s3_plan.use_pdl,
            block=s3_plan.block_w,
            batch_w=s3_plan.block_w,
            scan_w=s3_plan.block_w,
            num_warps=s3_plan.num_warps,
            **pdl_opts,
        )

    n_mc = max(1, max_copies)
    return (
        ws[16 : 16 + n_mc],
        ws[16 + mc_len : 16 + mc_len + n_mc],
        ws[:1],
        out_slots,
        max_copies,
    )


def launch_s3_fifo_put_plan(  # noqa: PLR0913 - validated S3-FIFO put launcher ABI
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
    target: AcceleratorTarget | None = None,
    backend: SlotCacheBackend | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Run fused 1-launch GPU S3-FIFO put planner and return transfer plan + ``out_slots``."""
    dev = item_to_slot.device
    num_items, num_resident = int(item_to_slot.shape[0]), int(slot_to_item.shape[0])
    num_scratch, num_put = int(scratch_items.shape[0]), int(item_ids_flat.shape[0])

    resolved_target = AcceleratorTarget.from_device(dev) if target is None else target
    s3_plan = _select_backend(resolved_target, backend).plan_s3_fifo(
        resolved_target,
        SlotCacheInputs(num_requested=num_put, max_copies=num_put, use_pdl=use_pdl),
    )

    np_len = _align16(max(1, num_put))
    work_stride = 4 * s3_plan.block_w
    ws = torch.empty((16 + 6 * np_len + work_stride,), dtype=torch.int32, device=dev)
    out_slots = torch.empty((num_put,), dtype=torch.int32, device=dev)
    pdl_opts: dict[str, object] = {"launch_pdl": True} if s3_plan.use_pdl else {}

    with device_context(dev):
        kernels.slot_cache_s3_fifo_put_kernel[(1,)](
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
            admit=admit,
            cm=s3_plan.cache_modifier,
            use_pdl=s3_plan.use_pdl,
            block=s3_plan.block_w,
            batch_w=s3_plan.block_w,
            scan_w=s3_plan.block_w,
            num_warps=s3_plan.num_warps,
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


def _pack_slab_group(
    group: Sequence[UvaSlabOperands] | Sequence[ScatterSlabOperands],
    *,
    block_w: int,
    fallback: torch.Tensor,
) -> tuple[list[object], int, int]:
    """Pack 1..3 slab descriptors into flat kernel args, ``total_tiles``, and ``slab_flags``."""
    n_slabs = len(group)
    slab_args: list[object] = []
    total_tiles = 0
    slab_flags = 0
    for i in range(3):
        active = i < n_slabs
        s = group[i] if active else group[0]
        s_bytes = int(s.slot_bytes)
        s_words = s_bytes // 4
        tiles_i = (s_words + block_w - 1) // block_w if active else 0
        total_tiles += tiles_i
        if isinstance(s, UvaSlabOperands):
            src_t, dst_t, aux0, aux1 = s.host, s.device, s.host_offsets, s.device_offsets
            width_arg, src_sw, dst_sw, bit_stride = (
                s_words,
                s.host_stride // 4,
                s.dev_stride // 4,
                2,
            )
        else:
            src_t, dst_t, aux0, aux1 = s.src, s.dst, s.dst_offsets, s.item_bytes
            width_arg, src_sw, dst_sw, bit_stride = (
                s_bytes,
                s.src_stride // 4,
                s.dst_stride // 4,
                3,
            )
        if active:
            if aux0 is not None:
                slab_flags |= 1 << (bit_stride * i)
            if aux1 is not None:
                slab_flags |= 1 << (bit_stride * i + 1)
        slab_args.extend(
            (
                src_t,
                dst_t,
                aux0 if aux0 is not None else fallback,
                aux1 if aux1 is not None else fallback,
                width_arg,
                src_sw,
                dst_sw,
            )
        )
        if i < 2:
            slab_args.append(tiles_i)
    return slab_args, total_tiles, slab_flags


def launch_uva_transfer_slabs(
    slabs: Sequence[UvaSlabOperands],
    *,
    copy_host_ids: torch.Tensor,
    copy_dev_slots: torch.Tensor,
    num_copies: torch.Tensor,
    max_copies: int,
    use_pdl: bool = False,
    target: AcceleratorTarget | None = None,
    backend: SlotCacheBackend | None = None,
) -> None:
    """Launch fused H2D UVA transfers across ``slabs`` (up to 3 slabs per kernel launch)."""
    if max_copies <= 0 or not slabs:
        return
    dev = slabs[0].device.device
    resolved_target = AcceleratorTarget.from_device(dev) if target is None else target
    be = _select_backend(resolved_target, backend)

    with device_context(dev):
        for start in range(0, len(slabs), 3):
            group = slabs[start : start + 3]
            transfer_plan = be.plan_transfer(
                resolved_target,
                SlotCacheInputs(
                    max_copies=max_copies,
                    max_slot_bytes=max(int(s.slot_bytes) for s in group),
                    use_pdl=bool(use_pdl and start == 0),
                ),
            )
            block_w = transfer_plan.block_words
            slab_args, total_tiles, slab_flags = _pack_slab_group(
                group, block_w=block_w, fallback=num_copies
            )
            pdl_opts: dict[str, object] = {"launch_pdl": True} if transfer_plan.use_pdl else {}
            grid_n = min(max_copies * total_tiles, transfer_plan.max_grid)
            kernels.slot_cache_uva_transfer_u32_kernel[(grid_n,)](
                *slab_args,
                copy_host_ids,
                copy_dev_slots,
                num_copies,
                total_tiles,
                n_slabs=len(group),
                slab_flags=slab_flags,
                block_w=block_w,
                use_pdl=transfer_plan.use_pdl,
                num_warps=transfer_plan.num_warps,
                **pdl_opts,
            )


def launch_uva_put(  # noqa: PLR0913 - validated UVA write-through launcher ABI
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
    target: AcceleratorTarget | None = None,
    backend: SlotCacheBackend | None = None,
) -> None:
    """Launch ``slot_cache_uva_put_u32_kernel`` over a static bounded ``max_copies`` grid."""
    if max_copies <= 0:
        return
    dev = device.device
    resolved_target = AcceleratorTarget.from_device(dev) if target is None else target
    slot_bytes_int = int(slot_bytes)
    transfer_plan = _select_backend(resolved_target, backend).plan_transfer(
        resolved_target,
        SlotCacheInputs(
            max_copies=max_copies,
            max_slot_bytes=slot_bytes_int,
            use_pdl=use_pdl,
        ),
    )
    pdl_opts: dict[str, object] = {"launch_pdl": True} if transfer_plan.use_pdl else {}
    grid_n = min(max_copies * transfer_plan.tiles_per_item, transfer_plan.max_grid)
    with device_context(dev):
        kernels.slot_cache_uva_put_u32_kernel[(grid_n,)](
            src,
            host,
            device,
            host_offsets if host_offsets is not None else num_copies,
            device_offsets if device_offsets is not None else num_copies,
            copy_src_ids,
            copy_host_ids,
            copy_dev_slots,
            num_copies,
            slot_bytes_int // 4,
            src_row_stride_bytes // 4,
            host_row_stride_bytes // 4,
            device_row_stride_bytes // 4,
            transfer_plan.tiles_per_item,
            has_host_offsets=host_offsets is not None,
            has_dev_offsets=device_offsets is not None,
            block_w=transfer_plan.block_words,
            use_pdl=transfer_plan.use_pdl,
            num_warps=transfer_plan.num_warps,
            **pdl_opts,
        )


def launch_directory_plan_fetch(  # noqa: PLR0913 - validated host-less EWMA fetch launcher ABI
    *,
    requested_ids_flat: torch.Tensor,
    item_to_slot: torch.Tensor,
    slot_to_item: torch.Tensor,
    scratch_items: torch.Tensor,
    ewma: torch.Tensor,
    ewma_state: torch.Tensor,
    item_tier: torch.Tensor | None,
    tier_ranges: torch.Tensor | None,
    out_miss_items: torch.Tensor,
    out_dst_slots: torch.Tensor,
    out_num_misses: torch.Tensor,
    slot_base: int,
    item_offset: int,
    item_count: int,
    promote: bool,
    max_promote: int,
    decay: float,
    hysteresis: float,
    target: AcceleratorTarget | None = None,
    backend: SlotCacheBackend | None = None,
) -> torch.Tensor:
    """Run fused 1-launch O(K) host-less EWMA fetch planner and return flat ``out_slots``."""
    dev = item_to_slot.device
    num_items = int(item_to_slot.shape[0])
    num_resident = int(slot_to_item.shape[0])
    num_scratch = int(scratch_items.shape[0])
    num_req = int(requested_ids_flat.shape[0])
    max_plan = int(out_miss_items.shape[0])
    has_item_tier = item_tier is not None
    multi_tier = tier_ranges is not None and int(tier_ranges.shape[1]) > 1
    num_tiers = int(tier_ranges.shape[1]) if tier_ranges is not None else 1

    eff_max_promote = min(num_req, max_promote) if (promote and num_resident > 0) else 0
    max_copies = min(num_req, eff_max_promote + num_scratch, item_count)

    resolved_target = AcceleratorTarget.from_device(dev) if target is None else target
    ewma_plan = _select_backend(resolved_target, backend).plan_ewma(
        resolved_target,
        SlotCacheInputs(num_requested=num_req, max_copies=max_copies),
    )

    miss_buf = torch.empty((max(1, min(num_req, item_count)),), dtype=torch.int32, device=dev)
    seen_miss = (
        torch.zeros((max(1, item_count),), dtype=torch.uint8, device=dev)
        if ewma_plan.fetch_multi_tile
        else miss_buf
    )
    out_slots = torch.empty((num_req,), dtype=torch.int32, device=dev)
    fetch_num_warps = (
        max(ewma_plan.fetch_num_warps, 8)
        if ewma_plan.fetch_multi_tile
        else ewma_plan.fetch_num_warps
    )

    with device_context(dev):
        kernels.slot_cache_directory_plan_fetch_kernel[(1,)](
            requested_ids_flat if num_req > 0 else out_num_misses,
            item_to_slot,
            slot_to_item if num_resident > 0 else out_num_misses,
            scratch_items if num_scratch > 0 else out_num_misses,
            ewma,
            ewma_state,
            item_tier if item_tier is not None else out_num_misses,
            tier_ranges if tier_ranges is not None else out_num_misses,
            seen_miss,
            miss_buf,
            out_miss_items if max_plan > 0 else out_num_misses,
            out_dst_slots if max_plan > 0 else out_num_misses,
            out_num_misses,
            out_slots if num_req > 0 else out_num_misses,
            num_req,
            num_items,
            item_offset,
            item_count,
            num_resident,
            num_scratch,
            slot_base,
            eff_max_promote,
            max_plan,
            float(decay),
            float(hysteresis),
            num_tiers,
            do_decay=decay != 1.0,
            promote=promote,
            has_item_tier=has_item_tier,
            multi_tier=multi_tier,
            multi_tile=ewma_plan.fetch_multi_tile,
            block_q=ewma_plan.fetch_block_q,
            block_scan=ewma_plan.fetch_block_scan,
            cm=ewma_plan.fetch_cache_modifier,
            num_warps=fetch_num_warps,
        )
    return out_slots


def launch_directory_plan_waves(  # noqa: PLR0913 - validated host-less wave planner launcher ABI
    *,
    requested_ids_flat: torch.Tensor,
    item_to_slot: torch.Tensor,
    scratch_items: torch.Tensor,
    ewma: torch.Tensor,
    ewma_state: torch.Tensor,
    item_tier: torch.Tensor | None,
    out_miss_items: torch.Tensor,
    out_num_misses: torch.Tensor,
    num_resident: int,
    slot_base: int,
    num_tiers: int,
    item_offset: int,
    item_count: int,
    update_stats: bool,
    decay: float,
    target: AcceleratorTarget | None = None,
    backend: SlotCacheBackend | None = None,
) -> None:
    """Run fused 1-launch O(K) host-less wave planner writing into caller-owned GPU buffers."""
    dev = item_to_slot.device
    num_items = int(item_to_slot.shape[0])
    num_scratch = int(scratch_items.shape[0])
    num_req = int(requested_ids_flat.shape[0])
    miss_cap = int(out_miss_items.shape[0])
    has_item_tier = item_tier is not None

    resolved_target = AcceleratorTarget.from_device(dev) if target is None else target
    ewma_plan = _select_backend(resolved_target, backend).plan_ewma(
        resolved_target,
        SlotCacheInputs(num_requested=num_req),
    )

    seen_miss = (
        torch.empty((max(1, item_count),), dtype=torch.uint8, device=dev)
        if ewma_plan.fetch_multi_tile
        else out_num_misses
    )

    with device_context(dev):
        kernels.slot_cache_directory_plan_waves_kernel[(1,)](
            requested_ids_flat if num_req > 0 else out_num_misses,
            item_to_slot,
            scratch_items if num_scratch > 0 else out_num_misses,
            ewma,
            ewma_state,
            item_tier if item_tier is not None else out_num_misses,
            seen_miss,
            out_miss_items if miss_cap > 0 else out_num_misses,
            out_num_misses,
            num_req,
            num_items,
            item_offset,
            item_count,
            num_resident,
            num_scratch,
            slot_base,
            num_tiers,
            miss_cap,
            float(decay),
            update_stats=update_stats,
            do_decay=decay != 1.0,
            has_item_tier=has_item_tier,
            multi_tile=ewma_plan.fetch_multi_tile,
            block_q=ewma_plan.fetch_block_q,
            block_scan=ewma_plan.fetch_block_scan,
            cm=ewma_plan.fetch_cache_modifier,
            use_pdl=ewma_plan.use_pdl,
            num_warps=ewma_plan.fetch_num_warps,
        )


def launch_build_wave_map(
    *,
    miss_items: torch.Tensor,
    num_misses: torch.Tensor,
    wave_to_slot: torch.Tensor,
    num_resident: int,
    num_scratch: int,
    slot_base: int,
    wave: int,
    double_buffer: bool = False,
    target: AcceleratorTarget | None = None,
    backend: SlotCacheBackend | None = None,
) -> None:
    """Build one transient wave-only ``wave_to_slot`` mapping in a single GPU CTA launch."""
    dev = wave_to_slot.device
    num_items = int(wave_to_slot.shape[0])
    miss_cap = int(miss_items.shape[0])
    buf_size = num_scratch // 2 if double_buffer else num_scratch
    buf_offset = (int(wave) & 1) * buf_size if double_buffer else 0

    resolved_target = AcceleratorTarget.from_device(dev) if target is None else target
    ewma_plan = _select_backend(resolved_target, backend).plan_ewma(
        resolved_target,
        SlotCacheInputs(max_copies=buf_size),
    )

    pdl_kw = {"launch_pdl": True} if ewma_plan.use_pdl else {}
    with device_context(dev):
        kernels.slot_cache_build_wave_map_kernel[(1,)](
            miss_items if miss_cap > 0 else num_misses,
            num_misses,
            wave_to_slot,
            num_items,
            miss_cap,
            num_resident,
            buf_offset,
            buf_size,
            slot_base,
            wave,
            block=ewma_plan.wave_map_block,
            cm=ewma_plan.wave_map_cache_modifier,
            use_pdl=ewma_plan.use_pdl,
            num_warps=ewma_plan.wave_map_num_warps,
            **pdl_kw,
        )


def launch_scatter_slabs(  # noqa: PLR0913 - validated multi-slab scatter launcher ABI
    slabs: Sequence[ScatterSlabOperands],
    *,
    item_ids: torch.Tensor | None,
    dst_slots: torch.Tensor | None,
    num_items: torch.Tensor,
    num_dst_slots: int,
    plan_cap: int,
    num_item_bytes: int,
    dst_slot_start: int,
    slice_start: int,
    slice_len: int,
    target: AcceleratorTarget | None = None,
    backend: SlotCacheBackend | None = None,
) -> None:
    """Launch predicated pinned-host -> VRAM scatters across ``slabs`` (up to 3 per launch)."""
    if slice_len <= 0 or not slabs:
        return
    dev = slabs[0].dst.device
    resolved_target = AcceleratorTarget.from_device(dev) if target is None else target
    be = _select_backend(resolved_target, backend)
    has_dst_slots = dst_slots is not None
    item_ids_arg = item_ids if (item_ids is not None and item_ids.numel() > 0) else num_items
    dst_slots_arg = dst_slots if (dst_slots is not None and dst_slots.numel() > 0) else num_items

    with device_context(dev):
        for start in range(0, len(slabs), 3):
            group = slabs[start : start + 3]
            transfer_plan = be.plan_transfer(
                resolved_target,
                SlotCacheInputs(
                    max_copies=slice_len,
                    max_slot_bytes=max(int(s.slot_bytes) for s in group),
                    use_pdl=False,
                ),
            )
            block_w = transfer_plan.block_words
            slab_args, total_tiles, slab_flags = _pack_slab_group(
                group, block_w=block_w, fallback=num_items
            )
            grid_n = min(slice_len * total_tiles, transfer_plan.scatter_max_grid)
            kernels.slot_cache_scatter_slabs_u32_kernel[(grid_n,)](
                *slab_args,
                item_ids_arg,
                dst_slots_arg,
                num_items,
                plan_cap,
                num_dst_slots,
                num_item_bytes,
                slice_start,
                slice_len,
                dst_slot_start,
                total_tiles,
                n_slabs=len(group),
                slab_flags=slab_flags,
                has_dst_slots=has_dst_slots,
                block_w=block_w,
                num_warps=transfer_plan.num_warps,
            )


__all__ = [
    "launch_build_wave_map",
    "launch_directory_plan_fetch",
    "launch_directory_plan_waves",
    "launch_s3_fifo_fetch_plan",
    "launch_s3_fifo_put_plan",
    "launch_scatter_slabs",
    "launch_uva_put",
    "launch_uva_transfer_slabs",
    "select_slot_cache_plan",
]
