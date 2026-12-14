"""Shared host orchestration, lazy vendor backend routing, and Triton launches for ``SlotCache``."""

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
    """Resolve the vendor ``SlotCache`` execution plan for ``target`` and ``inputs``."""
    return _select_backend(target, backend).plan(target, inputs)


def _alloc_copy_workspace(
    dev: torch.device,
    *,
    max_copies: int,
    multi_tier: bool,
    is_exclusive: bool,
    extra_i32: int = 0,
) -> tuple[torch.Tensor, torch.Tensor | None, int]:
    """Allocate packed int32 copy-plan workspace and optional uint8 swap flags."""
    mc_len = _align16(max(1, max_copies))
    n_mc_vecs = 3 if multi_tier else 2
    ws = torch.empty((16 + n_mc_vecs * mc_len + extra_i32,), dtype=torch.int32, device=dev)
    copy_is_swap = (
        torch.empty((max(1, max_copies),), dtype=torch.uint8, device=dev) if is_exclusive else None
    )
    return ws, copy_is_swap, mc_len


def _slice_copy_plan(
    ws: torch.Tensor, *, max_copies: int, mc_len: int, multi_tier: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Slice ``(copy_host_ids, copy_dev_slots, copy_tier_ids, num_copies)`` from ``ws``."""
    n_mc = max(1, max_copies)
    copy_host_ids = ws[16 : 16 + n_mc]
    copy_dev_slots = ws[16 + mc_len : 16 + mc_len + n_mc]
    copy_tier_ids = ws[16 + 2 * mc_len : 16 + 2 * mc_len + n_mc] if multi_tier else None
    return copy_host_ids, copy_dev_slots, copy_tier_ids, ws[:1]


def launch_ewma_fetch_plan(  # noqa: PLR0913 - validated EWMA fetch launcher ABI
    *,
    requested_ids_flat: torch.Tensor,
    item_to_slot: torch.Tensor,
    item_to_host: torch.Tensor,
    slot_to_item: torch.Tensor,
    scratch_items: torch.Tensor,
    ewma: torch.Tensor,
    hit_count: torch.Tensor,
    step: torch.Tensor,
    ewma_state: torch.Tensor,
    num_host_slots: int,
    slot_base: int,
    promote: bool,
    max_promote: int,
    decay: float,
    hysteresis: float,
    is_exclusive: bool,
    tier_table: torch.Tensor | None = None,
    use_pdl: bool = False,
    target: AcceleratorTarget | None = None,
    backend: SlotCacheBackend | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor,
    torch.Tensor,
    int,
]:
    """Run fused 1-launch O(K) GPU EWMA fetch planner and return copy plan + ``out_slots``."""
    dev = item_to_slot.device
    num_items = int(item_to_slot.shape[0])
    num_resident = int(slot_to_item.shape[0])
    num_scratch = int(scratch_items.shape[0])
    num_req = int(requested_ids_flat.shape[0])
    multi_tier = tier_table is not None
    num_tiers = int(tier_table.shape[1]) if tier_table is not None else 1

    eff_max_promote = min(num_req, max_promote) if (promote and num_resident > 0) else 0
    max_copies = min(num_req, eff_max_promote + num_scratch)

    resolved_target = AcceleratorTarget.from_device(dev) if target is None else target
    ewma_plan = _select_backend(resolved_target, backend).plan_ewma(
        resolved_target,
        SlotCacheInputs(num_requested=num_req, max_copies=max_copies, use_pdl=use_pdl),
    )

    ws, copy_is_swap, mc_len = _alloc_copy_workspace(
        dev,
        max_copies=max_copies,
        multi_tier=multi_tier,
        is_exclusive=is_exclusive,
        extra_i32=max(1, num_req),
    )
    seen_miss = (
        torch.zeros((max(1, num_items),), dtype=torch.uint8, device=dev)
        if ewma_plan.fetch_multi_tile
        else ws
    )
    out_slots = torch.empty((num_req,), dtype=torch.int32, device=dev)
    pdl_opts: dict[str, object] = {"launch_pdl": True} if ewma_plan.use_pdl else {}

    with device_context(dev):
        kernels.slot_cache_ewma_fetch_kernel[(1,)](
            requested_ids_flat,
            item_to_slot,
            item_to_host,
            slot_to_item,
            scratch_items,
            ewma,
            hit_count,
            step,
            ewma_state,
            tier_table if tier_table is not None else ws,
            seen_miss,
            ws,
            copy_is_swap if copy_is_swap is not None else ws,
            out_slots,
            num_req,
            num_items,
            num_resident,
            num_scratch,
            num_host_slots,
            slot_base,
            eff_max_promote,
            float(decay),
            float(hysteresis),
            num_tiers,
            mc_len,
            do_decay=decay != 1.0,
            promote=promote,
            is_exclusive=is_exclusive,
            multi_tier=multi_tier,
            multi_tile=ewma_plan.fetch_multi_tile,
            use_pdl=ewma_plan.use_pdl,
            block_q=ewma_plan.fetch_block_q,
            block_scan=ewma_plan.fetch_block_scan,
            cm=ewma_plan.fetch_cache_modifier,
            num_warps=ewma_plan.fetch_num_warps,
            **pdl_opts,
        )

    copy_host_ids, copy_dev_slots, copy_tier_ids, num_copies = _slice_copy_plan(
        ws, max_copies=max_copies, mc_len=mc_len, multi_tier=multi_tier
    )
    return (
        copy_host_ids,
        copy_dev_slots,
        copy_is_swap,
        copy_tier_ids,
        num_copies,
        out_slots,
        max_copies,
    )


def launch_ewma_rebalance_plan(  # noqa: PLR0913 - validated EWMA rebalance launcher ABI
    *,
    item_to_slot: torch.Tensor,
    item_to_host: torch.Tensor,
    slot_to_item: torch.Tensor,
    scratch_items: torch.Tensor,
    ewma: torch.Tensor,
    num_host_slots: int,
    slot_base: int,
    max_swaps: int,
    hysteresis: float,
    is_exclusive: bool,
    tier_table: torch.Tensor | None = None,
    use_pdl: bool = False,
    target: AcceleratorTarget | None = None,
    backend: SlotCacheBackend | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor,
    int,
]:
    """Run fused 1-launch GPU EWMA rebalance planner and return copy plan + ``max_copies``."""
    dev = item_to_slot.device
    num_items = int(item_to_slot.shape[0])
    num_resident = int(slot_to_item.shape[0])
    num_scratch = int(scratch_items.shape[0])
    eff_max_swaps = min(num_resident, max_swaps)
    multi_tier = tier_table is not None
    num_tiers = int(tier_table.shape[1]) if tier_table is not None else 1

    resolved_target = AcceleratorTarget.from_device(dev) if target is None else target
    ewma_plan = _select_backend(resolved_target, backend).plan_ewma(
        resolved_target,
        SlotCacheInputs(max_copies=eff_max_swaps, use_pdl=use_pdl),
    )

    ws, copy_is_swap, mc_len = _alloc_copy_workspace(
        dev, max_copies=eff_max_swaps, multi_tier=multi_tier, is_exclusive=is_exclusive
    )
    touched_u8 = torch.empty((max(1, num_items + num_resident),), dtype=torch.uint8, device=dev)
    pdl_opts: dict[str, object] = {"launch_pdl": True} if ewma_plan.use_pdl else {}

    with device_context(dev):
        kernels.slot_cache_ewma_rebalance_kernel[(1,)](
            item_to_slot,
            item_to_host,
            slot_to_item,
            scratch_items,
            ewma,
            tier_table if tier_table is not None else ws,
            touched_u8,
            ws,
            copy_is_swap if copy_is_swap is not None else ws,
            num_items,
            num_resident,
            num_scratch,
            num_host_slots,
            slot_base,
            eff_max_swaps,
            float(hysteresis),
            num_tiers,
            mc_len,
            is_exclusive=is_exclusive,
            multi_tier=multi_tier,
            use_pdl=ewma_plan.use_pdl,
            block=ewma_plan.rebalance_block,
            cm=ewma_plan.rebalance_cache_modifier,
            num_warps=ewma_plan.rebalance_num_warps,
            **pdl_opts,
        )

    copy_host_ids, copy_dev_slots, copy_tier_ids, num_copies = _slice_copy_plan(
        ws, max_copies=eff_max_swaps, mc_len=mc_len, multi_tier=multi_tier
    )
    return copy_host_ids, copy_dev_slots, copy_is_swap, copy_tier_ids, num_copies, eff_max_swaps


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
    is_exclusive: bool,
    use_pdl: bool = False,
    target: AcceleratorTarget | None = None,
    backend: SlotCacheBackend | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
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
    copy_is_swap = (
        torch.empty((max(1, max_copies),), dtype=torch.uint8, device=dev)
        if is_exclusive
        else s3_flags
    )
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
            promote=promote,
            is_exclusive=is_exclusive,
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
        copy_is_swap,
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


def launch_uva_transfer_slabs(  # noqa: PLR0913 - validated multi-slab UVA transfer ABI
    slabs: Sequence[UvaSlabOperands],
    *,
    copy_host_ids: torch.Tensor,
    copy_dev_slots: torch.Tensor,
    copy_is_swap: torch.Tensor | None,
    num_copies: torch.Tensor,
    max_copies: int,
    allow_swap: bool,
    copy_tier_ids: torch.Tensor | None = None,
    use_pdl: bool = False,
    target: AcceleratorTarget | None = None,
    backend: SlotCacheBackend | None = None,
) -> None:
    """Launch fused UVA transfers across ``slabs`` (up to 3 slabs per kernel launch)."""
    if max_copies <= 0 or not slabs:
        return
    dev = slabs[0].device.device
    resolved_target = AcceleratorTarget.from_device(dev) if target is None else target
    be = _select_backend(resolved_target, backend)
    eff_allow_swap = bool(allow_swap and copy_is_swap is not None)
    swap_arg = copy_is_swap if copy_is_swap is not None else num_copies
    tier_arg = copy_tier_ids if copy_tier_ids is not None else num_copies

    with device_context(dev):
        for start in range(0, len(slabs), 3):
            group = slabs[start : start + 3]
            n_slabs = len(group)
            group_max_bytes = max(int(s.slot_bytes) for s in group)
            transfer_plan = be.plan_transfer(
                resolved_target,
                SlotCacheInputs(
                    max_copies=max_copies,
                    max_slot_bytes=group_max_bytes,
                    use_pdl=bool(use_pdl and start == 0),
                ),
            )
            block_w = transfer_plan.block_words
            slab_args: list[object] = []
            total_tiles = 0
            slab_flags = 0
            for i in range(3):
                active = i < n_slabs
                s = group[i] if active else group[0]
                s_words = int(s.slot_bytes) // 4
                tiles_i = (s_words + block_w - 1) // block_w if active else 0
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
                        s_words,
                        s.host_stride // 4,
                        s.dev_stride // 4,
                    )
                )
                if i < 2:
                    slab_args.append(tiles_i)
            pdl_opts: dict[str, object] = {"launch_pdl": True} if transfer_plan.use_pdl else {}
            grid_n = min(max_copies * total_tiles, transfer_plan.max_grid)
            kernels.slot_cache_uva_transfer_u32_kernel[(grid_n,)](
                *slab_args,
                copy_host_ids,
                copy_dev_slots,
                swap_arg,
                tier_arg,
                num_copies,
                total_tiles,
                n_slabs=n_slabs,
                slab_flags=slab_flags,
                allow_swap=eff_allow_swap,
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


def launch_plan_waves(  # noqa: PLR0913 - validated wave planner launcher ABI
    *,
    requested_ids_flat: torch.Tensor,
    item_to_slot: torch.Tensor,
    item_to_host: torch.Tensor,
    scratch_items: torch.Tensor,
    ewma: torch.Tensor,
    hit_count: torch.Tensor,
    step: torch.Tensor,
    ewma_state: torch.Tensor,
    num_resident: int,
    num_host_slots: int,
    slot_base: int,
    update_stats: bool,
    decay: float,
    target: AcceleratorTarget | None = None,
    backend: SlotCacheBackend | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run fused 1-launch O(K) GPU wave planner and return ``(miss_items, num_misses)``."""
    dev = item_to_slot.device
    num_items = int(item_to_slot.shape[0])
    num_scratch = int(scratch_items.shape[0])
    num_req = int(requested_ids_flat.shape[0])
    miss_cap = min(num_req, num_items)

    resolved_target = AcceleratorTarget.from_device(dev) if target is None else target
    waves_plan = _select_backend(resolved_target, backend).plan_waves(
        resolved_target,
        SlotCacheInputs(num_requested=num_req),
    )

    miss_items = torch.empty((miss_cap,), dtype=torch.int32, device=dev)
    num_misses = torch.empty((1,), dtype=torch.int32, device=dev)
    seen_miss = (
        torch.empty((max(1, num_items),), dtype=torch.uint8, device=dev)
        if waves_plan.plan_multi_tile
        else num_misses
    )

    with device_context(dev):
        kernels.slot_cache_plan_waves_kernel[(1,)](
            requested_ids_flat,
            item_to_slot,
            item_to_host,
            scratch_items,
            ewma,
            hit_count,
            step,
            ewma_state,
            seen_miss,
            miss_items,
            num_misses,
            num_req,
            num_items,
            num_resident,
            num_scratch,
            num_host_slots,
            slot_base,
            miss_cap,
            float(decay),
            update_stats=update_stats,
            do_decay=decay != 1.0,
            multi_tile=waves_plan.plan_multi_tile,
            block_q=waves_plan.plan_block_q,
            block_scan=waves_plan.plan_block_scan,
            cm=waves_plan.plan_cache_modifier,
            num_warps=waves_plan.plan_num_warps,
        )

    return miss_items, num_misses


def launch_stage_wave_plan(  # noqa: PLR0913 - validated wave staging launcher ABI
    *,
    miss_items: torch.Tensor,
    num_misses: torch.Tensor,
    item_to_slot: torch.Tensor,
    item_to_host: torch.Tensor,
    scratch_items: torch.Tensor,
    tier_table: torch.Tensor | None,
    wave_to_slot: torch.Tensor,
    num_resident: int,
    num_host_slots: int,
    slot_base: int,
    wave: int,
    double_buffer: bool = False,
    target: AcceleratorTarget | None = None,
    backend: SlotCacheBackend | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor, int]:
    """Plan one transient 1-way scratch wave and return copy plan tensors plus ``max_copies``."""
    dev = item_to_slot.device
    num_items = int(item_to_slot.shape[0])
    miss_cap = int(miss_items.shape[0])
    num_scratch = int(scratch_items.shape[0])
    buf_size = num_scratch // 2 if double_buffer else num_scratch
    buf_offset = (int(wave) & 1) * buf_size if double_buffer else 0
    multi_tier = tier_table is not None
    num_tiers = int(tier_table.shape[1]) if tier_table is not None else 1

    resolved_target = AcceleratorTarget.from_device(dev) if target is None else target
    waves_plan = _select_backend(resolved_target, backend).plan_waves(
        resolved_target,
        SlotCacheInputs(max_copies=buf_size),
    )

    copy_host_ids = torch.empty((max(1, buf_size),), dtype=torch.int32, device=dev)
    copy_dev_slots = torch.empty((max(1, buf_size),), dtype=torch.int32, device=dev)
    copy_tier_ids = (
        torch.empty((max(1, buf_size),), dtype=torch.int32, device=dev) if multi_tier else None
    )
    num_copies = torch.empty((1,), dtype=torch.int32, device=dev)

    with device_context(dev):
        kernels.slot_cache_stage_wave_plan_kernel[(1,)](
            miss_items,
            num_misses,
            item_to_slot,
            item_to_host,
            scratch_items,
            tier_table if tier_table is not None else num_copies,
            wave_to_slot,
            copy_host_ids,
            copy_dev_slots,
            copy_tier_ids if copy_tier_ids is not None else num_copies,
            num_copies,
            num_items,
            miss_cap,
            num_resident,
            buf_offset,
            buf_size,
            num_host_slots,
            slot_base,
            wave,
            num_tiers,
            multi_tier=multi_tier,
            block=waves_plan.stage_block,
            cm=waves_plan.stage_cache_modifier,
            num_warps=waves_plan.stage_num_warps,
        )

    return copy_host_ids, copy_dev_slots, copy_tier_ids, num_copies, buf_size


__all__ = [
    "launch_ewma_fetch_plan",
    "launch_ewma_rebalance_plan",
    "launch_plan_waves",
    "launch_s3_fifo_fetch_plan",
    "launch_s3_fifo_put_plan",
    "launch_stage_wave_plan",
    "launch_uva_put",
    "launch_uva_transfer_slabs",
    "select_slot_cache_plan",
]
