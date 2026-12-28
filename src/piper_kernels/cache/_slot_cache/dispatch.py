"""Shared host orchestration, lazy vendor backend routing, and Triton launches for ``cache``."""

# Triton JITFunction grid launches pass constexprs and compiler kwargs dynamically.
# pyright: reportArgumentType=false, reportCallIssue=false

from __future__ import annotations

from collections.abc import Sequence

import torch
import triton.language as tl

from piper_kernels._triton.runtime import device_context
from piper_kernels._triton.targets import AcceleratorTarget, device_multiprocessor_count

from . import kernels
from .contracts import (
    EXCHANGE_PHASE_COMPLETE,
    EXCHANGE_PHASE_SUBMIT,
    EXCHANGE_PHASE_SYNC,
    ExchangeSlabOperands,
    SlotCacheBackend,
    SlotCacheInputs,
)
from .validation import host_mailbox_slot_layout, resolve_fetch_plan_limits


def _align16(n: int) -> int:
    return ((n + 15) // 16) * 16


def _planner_launch_opts(*, use_pdl: bool = False, maxnreg: int | None = None) -> dict[str, object]:
    opts: dict[str, object] = {}
    if use_pdl:
        opts["launch_pdl"] = True
    if maxnreg is not None:
        opts["maxnreg"] = maxnreg
    return opts


def _require_mailbox_primitives() -> None:
    if not (hasattr(tl, "atomic_poll") and hasattr(tl, "atomic_store")):
        raise RuntimeError(
            "HostMailbox requires Triton non-RMW system-scope primitives "
            "(triton.language.atomic_store / atomic_poll)"
        )


def _select_backend(
    target: AcceleratorTarget,
    backend: SlotCacheBackend | None = None,
) -> SlotCacheBackend:
    if backend is not None:
        return backend
    if target.is_nvidia_cuda:
        from ._nvidia.backend import BACKEND as NVIDIA_BACKEND  # noqa: PLC0415

        return NVIDIA_BACKEND
    if target.is_amd_hip:
        from ._amd.backend import BACKEND as AMD_BACKEND  # noqa: PLC0415

        return AMD_BACKEND
    raise ValueError(f"SlotDirectory has no native backend for {target}")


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
    out_evicted_items: torch.Tensor | None,
    out_num_misses: torch.Tensor,
    slot_base: int,
    item_offset: int,
    item_count: int,
    promote: bool,
    max_promote: int,
    decay: float,
    hysteresis: float,
    max_ops: int = -1,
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
    has_evict_out = out_evicted_items is not None

    eff_promote_val, eff_ops_val = resolve_fetch_plan_limits(
        num_req,
        item_count,
        num_resident=num_resident,
        num_scratch=num_scratch,
        promote=promote,
        max_promote=max_promote,
        max_ops=max_ops,
    )
    eff_max_promote, eff_max_ops = int(eff_promote_val), int(eff_ops_val)

    resolved_target = AcceleratorTarget.from_device(dev) if target is None else target
    ewma_plan = _select_backend(resolved_target, backend).plan_ewma(
        resolved_target,
        SlotCacheInputs(num_requested=num_req, max_copies=eff_max_ops),
    )

    miss_buf = torch.empty((max(1, min(num_req, item_count)),), dtype=torch.int32, device=dev)
    seen_miss = (
        torch.zeros((max(1, item_count),), dtype=torch.uint8, device=dev)
        if ewma_plan.multi_tile
        else miss_buf
    )
    out_slots = torch.empty((num_req,), dtype=torch.int32, device=dev)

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
            out_evicted_items
            if (out_evicted_items is not None and max_plan > 0)
            else out_num_misses,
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
            eff_max_ops,
            max_plan,
            float(decay),
            float(hysteresis),
            num_tiers,
            do_decay=decay != 1.0,
            promote=promote,
            has_item_tier=has_item_tier,
            multi_tier=multi_tier,
            multi_tile=ewma_plan.multi_tile,
            has_evict_out=has_evict_out,
            block_q=ewma_plan.block_q,
            block_scan=ewma_plan.block_scan,
            cm=ewma_plan.cache_modifier,
            num_warps=ewma_plan.num_warps,
            **_planner_launch_opts(maxnreg=ewma_plan.maxnreg),
        )
    return out_slots


def launch_s3_fifo_plan_fetch(  # noqa: PLR0913 - validated host-less S3-FIFO fetch launcher ABI
    *,
    requested_ids_flat: torch.Tensor,
    item_to_slot: torch.Tensor,
    slot_to_item: torch.Tensor,
    scratch_items: torch.Tensor,
    step: torch.Tensor,
    s3_state: torch.Tensor,
    s3_flags: torch.Tensor,
    s3_stamp: torch.Tensor,
    out_miss_items: torch.Tensor,
    out_dst_slots: torch.Tensor,
    out_evicted_items: torch.Tensor | None,
    out_num_misses: torch.Tensor,
    slot_base: int,
    item_offset: int,
    item_count: int,
    promote: bool,
    max_promote: int,
    max_ops: int = -1,
    use_pdl: bool = False,
    target: AcceleratorTarget | None = None,
    backend: SlotCacheBackend | None = None,
) -> torch.Tensor:
    """Run fused 1-launch host-less S3-FIFO fetch planner and return flat ``out_slots``."""
    dev = item_to_slot.device
    num_items = int(item_to_slot.shape[0])
    num_resident = int(slot_to_item.shape[0])
    num_scratch = int(scratch_items.shape[0])
    num_req = int(requested_ids_flat.shape[0])
    max_plan = int(out_miss_items.shape[0])
    has_evict_out = out_evicted_items is not None
    eff_promote_val, eff_ops_val = resolve_fetch_plan_limits(
        num_req,
        item_count,
        num_resident=num_resident,
        num_scratch=num_scratch,
        promote=promote,
        max_promote=max_promote,
        max_ops=max_ops,
    )
    eff_max_promote, eff_max_ops = int(eff_promote_val), int(eff_ops_val)

    resolved_target = AcceleratorTarget.from_device(dev) if target is None else target
    s3_plan = _select_backend(resolved_target, backend).plan_s3_fifo(
        resolved_target,
        SlotCacheInputs(num_requested=num_req, max_copies=eff_max_ops, use_pdl=use_pdl),
    )

    nr_len = _align16(max(1, num_req))
    work_stride = 4 * s3_plan.block_w
    ws = torch.empty((nr_len + work_stride,), dtype=torch.int32, device=dev)
    out_slots = torch.empty((num_req,), dtype=torch.int32, device=dev)
    launch_opts = _planner_launch_opts(maxnreg=s3_plan.maxnreg)

    with device_context(dev):
        kernels.slot_cache_s3_fifo_plan_fetch_kernel[(1,)](
            requested_ids_flat if num_req > 0 else out_num_misses,
            item_to_slot,
            slot_to_item if num_resident > 0 else out_num_misses,
            scratch_items if num_scratch > 0 else out_num_misses,
            step,
            s3_state,
            s3_flags,
            s3_stamp if num_resident > 0 else step,
            ws,
            out_miss_items if max_plan > 0 else out_num_misses,
            out_dst_slots if max_plan > 0 else out_num_misses,
            out_evicted_items
            if (out_evicted_items is not None and max_plan > 0)
            else out_num_misses,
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
            eff_max_ops,
            max_plan,
            nr_len,
            promote=promote,
            has_evict_out=has_evict_out,
            cm=s3_plan.cache_modifier,
            use_pdl=s3_plan.use_pdl,
            block=s3_plan.block_w,
            batch_w=s3_plan.block_w,
            scan_w=s3_plan.block_w,
            num_warps=s3_plan.num_warps,
            **launch_opts,
        )
    return out_slots


def launch_s3_fifo_plan_put(  # noqa: PLR0913 - validated host-less S3-FIFO put launcher ABI
    *,
    item_ids_flat: torch.Tensor,
    item_to_slot: torch.Tensor,
    slot_to_item: torch.Tensor,
    scratch_items: torch.Tensor,
    step: torch.Tensor,
    s3_state: torch.Tensor,
    s3_flags: torch.Tensor,
    s3_stamp: torch.Tensor,
    out_src_indices: torch.Tensor,
    out_dst_slots: torch.Tensor,
    out_evict_items: torch.Tensor,
    out_num_ops: torch.Tensor,
    slot_base: int,
    item_offset: int,
    item_count: int,
    admit: bool,
    use_pdl: bool = False,
    target: AcceleratorTarget | None = None,
    backend: SlotCacheBackend | None = None,
) -> torch.Tensor:
    """Run fused 1-launch host-less S3-FIFO put planner and return flat ``out_slots``."""
    dev = item_to_slot.device
    num_items = int(item_to_slot.shape[0])
    num_resident = int(slot_to_item.shape[0])
    num_scratch = int(scratch_items.shape[0])
    num_put = int(item_ids_flat.shape[0])
    max_plan = int(out_src_indices.shape[0])

    resolved_target = AcceleratorTarget.from_device(dev) if target is None else target
    s3_plan = _select_backend(resolved_target, backend).plan_s3_fifo(
        resolved_target,
        SlotCacheInputs(num_requested=num_put, max_copies=num_put, use_pdl=use_pdl),
    )

    np_len = _align16(max(1, num_put))
    work_stride = 4 * s3_plan.block_w
    ws = torch.empty((5 * np_len + work_stride,), dtype=torch.int32, device=dev)
    out_slots = torch.empty((num_put,), dtype=torch.int32, device=dev)
    launch_opts = _planner_launch_opts(maxnreg=s3_plan.maxnreg)

    with device_context(dev):
        kernels.slot_cache_s3_fifo_plan_put_kernel[(1,)](
            item_ids_flat if num_put > 0 else out_num_ops,
            item_to_slot,
            slot_to_item if num_resident > 0 else out_num_ops,
            scratch_items if num_scratch > 0 else out_num_ops,
            step,
            s3_state,
            s3_flags,
            s3_stamp if num_resident > 0 else step,
            ws,
            out_src_indices if max_plan > 0 else out_num_ops,
            out_dst_slots if max_plan > 0 else out_num_ops,
            out_evict_items if max_plan > 0 else out_num_ops,
            out_num_ops,
            out_slots if num_put > 0 else out_num_ops,
            num_put,
            num_items,
            item_offset,
            item_count,
            num_resident,
            num_scratch,
            slot_base,
            max_plan,
            np_len,
            admit=admit,
            cm=s3_plan.cache_modifier,
            use_pdl=s3_plan.use_pdl,
            block=s3_plan.block_w,
            batch_w=s3_plan.block_w,
            scan_w=s3_plan.block_w,
            num_warps=s3_plan.num_warps,
            **launch_opts,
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
        if ewma_plan.multi_tile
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
            multi_tile=ewma_plan.multi_tile,
            block_q=ewma_plan.block_q,
            block_scan=ewma_plan.block_scan,
            cm=ewma_plan.cache_modifier,
            use_pdl=ewma_plan.use_pdl,
            num_warps=ewma_plan.num_warps,
            **_planner_launch_opts(maxnreg=ewma_plan.maxnreg),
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

    launch_opts = _planner_launch_opts(use_pdl=ewma_plan.use_pdl, maxnreg=ewma_plan.maxnreg)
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
            block=ewma_plan.block_scan,
            cm=ewma_plan.cache_modifier,
            use_pdl=ewma_plan.use_pdl,
            num_warps=ewma_plan.num_warps,
            **launch_opts,
        )


def _slab_is_vec16(s: ExchangeSlabOperands) -> bool:
    if int(s.slot_bytes) % 16 != 0:
        return False
    if s.slot_offsets is None and int(s.slab_stride) % 16 != 0:
        return False
    if s.slab.numel() > 0 and s.slab.data_ptr() % 16 != 0:
        return False
    if s.put_source is not None:
        if int(s.put_stride) % 16 != 0:
            return False
        if s.put_source.numel() > 0 and s.put_source.data_ptr() % 16 != 0:
            return False
    return True


def _pack_exchange_slabs(
    slabs: Sequence[ExchangeSlabOperands],
    *,
    block_w: int,
    fallback: torch.Tensor,
) -> tuple[list[object], int, int]:
    """Pack 1..3 ``ExchangeSlabOperands`` into flat kernel args, ``total_tiles``, ``slab_flags``."""
    n_slabs = len(slabs)
    slab_args: list[object] = []
    total_tiles = 0
    slab_flags = 0
    for i in range(3):
        active = i < n_slabs
        s = slabs[i] if active else slabs[0]
        s_bytes = int(s.slot_bytes)
        s_words = s_bytes // 4
        tiles_i = (s_words + block_w - 1) // block_w if active else 0
        total_tiles += tiles_i
        if active:
            if s.slot_offsets is not None:
                slab_flags |= 1 << (3 * i)
            if s.item_bytes is not None:
                slab_flags |= 1 << (3 * i + 1)
            if _slab_is_vec16(s):
                slab_flags |= 1 << (3 * i + 2)
        slab_args.extend(
            (
                s.slab,
                s.slot_offsets if s.slot_offsets is not None else fallback,
                s.item_bytes if s.item_bytes is not None else fallback,
                s.put_source if s.put_source is not None else s.slab,
                s_bytes,
                s.slab_stride // 4,
                s.put_stride // 4,
            )
        )
        if i < 2:
            slab_args.append(tiles_i)
    return slab_args, total_tiles, slab_flags


def launch_exchange_slabs(  # noqa: PLR0913 - validated bidirectional mailbox exchange launcher ABI
    slabs: Sequence[ExchangeSlabOperands],
    *,
    ring_ptr: torch.Tensor,
    mailbox_state: torch.Tensor,
    scratch_ptrs: torch.Tensor,
    fetch_items: torch.Tensor | None,
    evict_items: torch.Tensor | None,
    slots: torch.Tensor | None,
    src_indices: torch.Tensor | None,
    num_ops: torch.Tensor,
    num_vram_slots: int,
    plan_cap: int,
    num_item_bytes: int,
    num_put_rows: int,
    num_ring_slots: int,
    max_items: int,
    max_slabs: int,
    slot_start: int,
    slice_start: int,
    slice_len: int,
    tag: int,
    flags: int,
    timeout_ns: int,
    num_resident: int = 0,
    phase: int = EXCHANGE_PHASE_SYNC,
    target: AcceleratorTarget | None = None,
    backend: SlotCacheBackend | None = None,
) -> None:
    """Launch ``HostMailbox`` doorbell + chunked exchange (sync, submit, or complete)."""
    active_len = min(slice_len, max(plan_cap - slice_start, 0))
    if active_len <= 0 or not slabs:
        return
    has_fetch = fetch_items is not None
    has_evict = evict_items is not None
    has_put = slabs[0].put_source is not None
    has_host = has_fetch or has_evict
    do_submit = phase != EXCHANGE_PHASE_COMPLETE
    do_wait = phase != EXCHANGE_PHASE_SUBMIT
    if (not do_wait) and (not has_host):
        return
    if has_host:
        _require_mailbox_primitives()

    dev = slabs[0].slab.device
    resolved_target = AcceleratorTarget.from_device(dev) if target is None else target
    max_chunk_items = min(active_len, max_items)
    off_evict, off_promoted, off_src, off_dst, slot_stride_bytes = host_mailbox_slot_layout(
        max_items, max_slabs
    )
    doorbell_tile = min(max_items, 256)

    fetch_arg = fetch_items if (fetch_items is not None and fetch_items.numel() > 0) else num_ops
    evict_arg = evict_items if (evict_items is not None and evict_items.numel() > 0) else num_ops
    slots_arg = slots if (slots is not None and slots.numel() > 0) else num_ops
    src_idx_arg = src_indices if (src_indices is not None and src_indices.numel() > 0) else num_ops
    has_slots = slots is not None
    has_src_indices = src_indices is not None

    n_total = len(slabs)
    slab_chunks = []
    if do_wait:
        be = _select_backend(resolved_target, backend)
        num_mps = device_multiprocessor_count(dev) if target is None else 0
        for chunk_start in range(0, n_total, 3):
            chunk = slabs[chunk_start : chunk_start + 3]
            chunk_plan = be.plan_transfer(
                resolved_target,
                SlotCacheInputs(
                    max_copies=max_chunk_items,
                    max_slot_bytes=max(int(s.slot_bytes) for s in chunk),
                    use_pdl=(chunk_start == 0) and has_host,
                    has_host=has_host,
                    num_multiprocessors=num_mps,
                ),
            )
            slab_args, total_tiles, slab_flags = _pack_exchange_slabs(
                chunk, block_w=chunk_plan.block_words, fallback=num_ops
            )
            slab_chunks.append(
                (
                    chunk_start,
                    len(chunk),
                    chunk_start + len(chunk) == n_total,
                    chunk_plan,
                    slab_args,
                    total_tiles,
                    slab_flags,
                )
            )

    pdl_first = bool(do_wait and slab_chunks[0][3].use_pdl)
    prom_limit = min(num_resident, num_vram_slots)

    with device_context(dev):
        for item_off in range(0, active_len, max_items):
            sub_len = min(max_items, active_len - item_off)
            sub_slice_start = slice_start + item_off
            sub_slot_start = 0 if has_slots else (slot_start + item_off)
            if has_host:
                kernels.slot_cache_mailbox_doorbell_kernel[(1,)](
                    ring_ptr,
                    mailbox_state,
                    scratch_ptrs,
                    fetch_arg,
                    evict_arg,
                    slots_arg,
                    num_ops,
                    plan_cap,
                    sub_slice_start,
                    sub_len,
                    sub_slot_start,
                    prom_limit,
                    tag,
                    flags,
                    timeout_ns,
                    num_ring_slots,
                    slot_stride_bytes,
                    off_evict,
                    off_promoted,
                    off_src,
                    off_dst,
                    n_total,
                    max_items,
                    max_slabs,
                    tile=doorbell_tile,
                    has_fetch=has_fetch,
                    has_evict=has_evict,
                    has_slots=has_slots and do_submit,
                    do_submit=do_submit,
                    do_wait=do_wait,
                    use_pdl=pdl_first,
                    accelerator_backend=resolved_target.backend,
                    num_warps=4,
                )

            for (
                chunk_start,
                n_chunk,
                is_last,
                chunk_plan,
                slab_args,
                total_tiles,
                slab_flags,
            ) in slab_chunks:
                grid_n = min(max(1, sub_len * total_tiles), chunk_plan.max_grid)
                chunk_pdl = chunk_plan.use_pdl
                chunk_pdl_opts: dict[str, object] = {"launch_pdl": True} if chunk_pdl else {}
                kernels.slot_cache_exchange_slabs_u32_kernel[(grid_n,)](
                    *slab_args,
                    ring_ptr,
                    mailbox_state,
                    scratch_ptrs,
                    fetch_arg,
                    evict_arg,
                    slots_arg,
                    src_idx_arg,
                    num_ops,
                    plan_cap,
                    num_vram_slots,
                    num_item_bytes,
                    num_put_rows,
                    sub_slice_start,
                    sub_len,
                    sub_slot_start,
                    chunk_start,
                    total_tiles,
                    grid_n,
                    num_ring_slots,
                    slot_stride_bytes,
                    max_items,
                    max_slabs,
                    n_slabs=n_chunk,
                    slab_flags=slab_flags,
                    has_fetch=has_fetch,
                    has_evict=has_evict,
                    has_put=has_put,
                    has_slots=has_slots,
                    has_src_indices=has_src_indices,
                    signal_done=is_last,
                    use_pdl=chunk_pdl,
                    block_w=chunk_plan.block_words,
                    accelerator_backend=resolved_target.backend,
                    num_warps=chunk_plan.num_warps,
                    **chunk_pdl_opts,
                )


__all__ = [
    "launch_build_wave_map",
    "launch_directory_plan_fetch",
    "launch_directory_plan_waves",
    "launch_exchange_slabs",
    "launch_s3_fifo_plan_fetch",
    "launch_s3_fifo_plan_put",
]
