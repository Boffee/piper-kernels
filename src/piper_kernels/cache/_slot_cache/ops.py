"""PyTorch custom operators and public API front doors for ``piper_kernels.cache``."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import NoReturn

import torch

from piper_kernels._validation import INT64_MAX

from .._cache import SlotCache, SlotDirectory
from . import dispatch
from .validation import (
    INT32_MAX,
    is_fake_or_compiling,
    reject_autograd,
    require_bool,
    require_int_in_range,
    require_positive_aligned_bytes,
    require_strided,
    validate_build_wave_map_inputs,
    validate_cache_inputs,
    validate_decay,
    validate_directory_plan_inputs,
    validate_directory_tensor,
    validate_hysteresis,
    validate_id_tensor,
    validate_int_in_range,
    validate_item_subrange,
    validate_scatter_slabs_inputs,
)


@dataclass(frozen=True, slots=True)
class FetchPlan:
    """GPU fetch plan produced by :func:`cache_plan_fetch_` for host-staged delivery.

    ``slot_ids`` holds resolved global slots (``slot_base + local_slot``, or ``-1`` for
    invalid/unmapped IDs). ``miss_items[0:num_misses]`` holds global item IDs to stage,
    and ``dst_slots[0:num_misses]`` holds directory-local destination slots in
    ``[0, num_resident + num_scratch)`` (padded with ``-1`` after ``num_misses``).
    """

    slot_ids: torch.Tensor
    miss_items: torch.Tensor
    dst_slots: torch.Tensor
    num_misses: torch.Tensor


@dataclass(frozen=True, slots=True)
class WavePlan:
    """GPU active-miss plan produced by :func:`cache_plan_waves_` for wave streaming."""

    miss_items: torch.Tensor
    num_misses: torch.Tensor


def _reject_neg_or_conj(*_args: object, **_kwargs: object) -> NoReturn:
    raise ValueError("piper_kernels.cache operators must not use negated or conjugated views")


def _make_autograd_guard(op_default: Callable[..., object], operator: str) -> Callable[..., object]:
    def _guard(*args: object) -> object:
        if torch.is_grad_enabled():
            for arg in args:
                items = arg if isinstance(arg, (list, tuple)) else (arg,)
                if any(isinstance(x, torch.Tensor) and x.requires_grad for x in items):
                    raise RuntimeError(
                        f"{operator} does not support autograd; wrap calls in inference_mode()"
                    )
        with torch._C._AutoDispatchBelowAutograd():
            return op_default(*args)

    return _guard


def _cache_s3_fifo_fetch_impl(  # noqa: PLR0913, PLR0917 - flat custom_op schema required by torch.library
    requested_ids: torch.Tensor,
    hosts: list[torch.Tensor],
    devices: list[torch.Tensor],
    host_offsets: list[torch.Tensor | None],
    dev_offsets: list[torch.Tensor | None],
    slot_bytes: list[int],
    item_to_slot: torch.Tensor,
    item_to_host: torch.Tensor,
    slot_to_item: torch.Tensor,
    scratch_items: torch.Tensor,
    step: torch.Tensor,
    s3_state: torch.Tensor,
    s3_flags: torch.Tensor,
    s3_stamp: torch.Tensor,
    slot_base: int,
    promote: bool,
    max_promote: int,
) -> torch.Tensor:
    validate_id_tensor(
        requested_ids, name="requested_ids", operator="cache_fetch_", device=item_to_slot.device
    )
    require_bool(promote, name="promote")
    validate_int_in_range(max_promote, name="max_promote", minimum=-1)
    n_host, slabs, _, fake = validate_cache_inputs(
        operator="cache_fetch_",
        hosts=hosts,
        devices=devices,
        host_offsets=host_offsets,
        dev_offsets=dev_offsets,
        slot_bytes=slot_bytes,
        item_to_slot=item_to_slot,
        item_to_host=item_to_host,
        slot_to_item=slot_to_item,
        scratch_items=scratch_items,
        step=step,
        s3_state=s3_state,
        s3_flags=s3_flags,
        s3_stamp=s3_stamp,
        slot_base=slot_base,
        host_mutable=False,
        extra_readonly=(("requested_ids", requested_ids),),
    )
    if fake:
        return torch.empty(requested_ids.shape, dtype=torch.int32, device=item_to_slot.device)

    req_contig = requested_ids.contiguous()
    eff_max = requested_ids.numel() if max_promote < 0 else max_promote
    copy_h, copy_v, num_copies, out_flat, max_copies = dispatch.launch_s3_fifo_fetch_plan(
        requested_ids_flat=req_contig.view(-1),
        item_to_slot=item_to_slot,
        item_to_host=item_to_host,
        slot_to_item=slot_to_item,
        scratch_items=scratch_items,
        step=step,
        s3_state=s3_state,
        s3_flags=s3_flags,
        s3_stamp=s3_stamp,
        num_host_slots=n_host,
        slot_base=slot_base,
        promote=promote,
        max_promote=eff_max,
        use_pdl=True,
    )
    dispatch.launch_uva_transfer_slabs(
        slabs,
        copy_host_ids=copy_h,
        copy_dev_slots=copy_v,
        num_copies=num_copies,
        max_copies=max_copies,
        use_pdl=True,
    )
    return out_flat.view(requested_ids.shape)


_cache_s3_fifo_fetch_op = torch.library.custom_op(
    "piper_kernels::cache_s3_fifo_fetch_",
    _cache_s3_fifo_fetch_impl,
    mutates_args=(
        "devices",
        "item_to_slot",
        "slot_to_item",
        "scratch_items",
        "step",
        "s3_state",
        "s3_flags",
        "s3_stamp",
    ),
)
_cache_s3_fifo_fetch_op.register_fake(_cache_s3_fifo_fetch_impl)


def _cache_s3_fifo_put_impl(  # noqa: PLR0913, PLR0917 - flat custom_op schema required by torch.library
    item_ids: torch.Tensor,
    sources: list[torch.Tensor],
    hosts: list[torch.Tensor],
    devices: list[torch.Tensor],
    host_offsets: list[torch.Tensor | None],
    dev_offsets: list[torch.Tensor | None],
    slot_bytes: list[int],
    item_to_slot: torch.Tensor,
    item_to_host: torch.Tensor,
    slot_to_item: torch.Tensor,
    scratch_items: torch.Tensor,
    step: torch.Tensor,
    s3_state: torch.Tensor,
    s3_flags: torch.Tensor,
    s3_stamp: torch.Tensor,
    slot_base: int,
    admit: bool,
) -> torch.Tensor:
    validate_id_tensor(item_ids, name="item_ids", operator="cache_put_", device=item_to_slot.device)
    require_bool(admit, name="admit")
    n_host, slabs, src_specs, fake = validate_cache_inputs(
        operator="cache_put_",
        hosts=hosts,
        devices=devices,
        host_offsets=host_offsets,
        dev_offsets=dev_offsets,
        slot_bytes=slot_bytes,
        item_to_slot=item_to_slot,
        item_to_host=item_to_host,
        slot_to_item=slot_to_item,
        scratch_items=scratch_items,
        step=step,
        s3_state=s3_state,
        s3_flags=s3_flags,
        s3_stamp=s3_stamp,
        slot_base=slot_base,
        host_mutable=True,
        extra_readonly=(("item_ids", item_ids),),
        sources=sources,
        num_put=item_ids.numel(),
    )
    if fake:
        return torch.empty(item_ids.shape, dtype=torch.int32, device=item_to_slot.device)

    ids_contig = item_ids.contiguous()
    copy_src, copy_h, copy_v, num_copies, out_flat, max_copies = dispatch.launch_s3_fifo_put_plan(
        item_ids_flat=ids_contig.view(-1),
        item_to_slot=item_to_slot,
        item_to_host=item_to_host,
        slot_to_item=slot_to_item,
        scratch_items=scratch_items,
        step=step,
        s3_state=s3_state,
        s3_flags=s3_flags,
        s3_stamp=s3_stamp,
        num_host_slots=n_host,
        slot_base=slot_base,
        admit=admit,
        use_pdl=True,
    )
    for idx, (s, (src_t, src_stride)) in enumerate(zip(slabs, src_specs, strict=True)):
        dispatch.launch_uva_put(
            src=src_t,
            host=s.host,
            device=s.device,
            host_offsets=s.host_offsets,
            device_offsets=s.device_offsets,
            slot_bytes=s.slot_bytes,
            src_row_stride_bytes=src_stride,
            host_row_stride_bytes=s.host_stride,
            device_row_stride_bytes=s.dev_stride,
            copy_src_ids=copy_src,
            copy_host_ids=copy_h,
            copy_dev_slots=copy_v,
            num_copies=num_copies,
            max_copies=max_copies,
            use_pdl=idx == 0,
        )
    return out_flat.view(item_ids.shape)


_cache_s3_fifo_put_op = torch.library.custom_op(
    "piper_kernels::cache_s3_fifo_put_",
    _cache_s3_fifo_put_impl,
    mutates_args=(
        "hosts",
        "devices",
        "item_to_slot",
        "slot_to_item",
        "scratch_items",
        "step",
        "s3_state",
        "s3_flags",
        "s3_stamp",
    ),
)
_cache_s3_fifo_put_op.register_fake(_cache_s3_fifo_put_impl)


def _cache_plan_fetch_impl(  # noqa: PLR0913, PLR0917 - flat custom_op schema required by torch.library
    requested_ids: torch.Tensor,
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
) -> torch.Tensor:
    req, off, cnt, resolved_decay, resolved_hyst, fake = validate_directory_plan_inputs(
        operator="cache_plan_fetch_",
        requested_ids=requested_ids,
        item_to_slot=item_to_slot,
        slot_to_item=slot_to_item,
        scratch_items=scratch_items,
        ewma=ewma,
        ewma_state=ewma_state,
        item_tier=item_tier,
        tier_ranges=tier_ranges,
        out_miss_items=out_miss_items,
        out_dst_slots=out_dst_slots,
        out_num_misses=out_num_misses,
        slot_base=slot_base,
        item_offset=item_offset,
        item_count=item_count,
        promote=promote,
        max_promote=max_promote,
        decay=decay,
        hysteresis=hysteresis,
    )
    if fake:
        return torch.empty(req.shape, dtype=torch.int32, device=item_to_slot.device)

    req_contig = req.contiguous()
    eff_max = req.numel() if max_promote < 0 else max_promote
    out_flat = dispatch.launch_directory_plan_fetch(
        requested_ids_flat=req_contig.view(-1),
        item_to_slot=item_to_slot,
        slot_to_item=slot_to_item,
        scratch_items=scratch_items,
        ewma=ewma,
        ewma_state=ewma_state,
        item_tier=item_tier,
        tier_ranges=tier_ranges,
        out_miss_items=out_miss_items,
        out_dst_slots=out_dst_slots,
        out_num_misses=out_num_misses,
        slot_base=slot_base,
        item_offset=int(off),
        item_count=int(cnt),
        promote=promote,
        max_promote=eff_max,
        decay=resolved_decay,
        hysteresis=resolved_hyst,
    )
    return out_flat.view(req.shape)


_cache_plan_fetch_op = torch.library.custom_op(
    "piper_kernels::cache_plan_fetch_",
    _cache_plan_fetch_impl,
    mutates_args=(
        "item_to_slot",
        "slot_to_item",
        "scratch_items",
        "ewma",
        "ewma_state",
        "out_miss_items",
        "out_dst_slots",
        "out_num_misses",
    ),
)
_cache_plan_fetch_op.register_fake(_cache_plan_fetch_impl)


def _cache_plan_waves_impl(  # noqa: PLR0913, PLR0917 - flat custom_op schema required by torch.library
    requested_ids: torch.Tensor,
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
) -> None:
    req, off, cnt, resolved_decay, _, fake = validate_directory_plan_inputs(
        operator="cache_plan_waves_",
        requested_ids=requested_ids,
        item_to_slot=item_to_slot,
        scratch_items=scratch_items,
        ewma=ewma,
        ewma_state=ewma_state,
        item_tier=item_tier,
        out_miss_items=out_miss_items,
        out_num_misses=out_num_misses,
        num_resident=num_resident,
        slot_base=slot_base,
        num_tiers=num_tiers,
        item_offset=item_offset,
        item_count=item_count,
        update_stats=update_stats,
        decay=decay,
    )
    if fake:
        return

    req_contig = req.contiguous()
    dispatch.launch_directory_plan_waves(
        requested_ids_flat=req_contig.view(-1),
        item_to_slot=item_to_slot,
        scratch_items=scratch_items,
        ewma=ewma,
        ewma_state=ewma_state,
        item_tier=item_tier,
        out_miss_items=out_miss_items,
        out_num_misses=out_num_misses,
        num_resident=num_resident,
        slot_base=slot_base,
        num_tiers=num_tiers,
        item_offset=int(off),
        item_count=int(cnt),
        update_stats=update_stats,
        decay=resolved_decay,
    )


_cache_plan_waves_op = torch.library.custom_op(
    "piper_kernels::cache_plan_waves_",
    _cache_plan_waves_impl,
    mutates_args=(
        "item_to_slot",
        "scratch_items",
        "ewma",
        "ewma_state",
        "out_miss_items",
        "out_num_misses",
    ),
)
_cache_plan_waves_op.register_fake(_cache_plan_waves_impl)


def _cache_build_wave_map_impl(
    miss_items: torch.Tensor,
    num_misses: torch.Tensor,
    wave_to_slot: torch.Tensor,
    num_resident: int,
    num_scratch: int,
    slot_base: int,
    wave: int,
    double_buffer: bool = False,
) -> None:
    fake = validate_build_wave_map_inputs(
        miss_items=miss_items,
        num_misses=num_misses,
        wave_to_slot=wave_to_slot,
        num_resident=num_resident,
        num_scratch=num_scratch,
        slot_base=slot_base,
        wave=wave,
        double_buffer=double_buffer,
    )
    if fake:
        return

    dispatch.launch_build_wave_map(
        miss_items=miss_items,
        num_misses=num_misses,
        wave_to_slot=wave_to_slot,
        num_resident=num_resident,
        num_scratch=num_scratch,
        slot_base=slot_base,
        wave=wave,
        double_buffer=double_buffer,
    )


_cache_build_wave_map_op = torch.library.custom_op(
    "piper_kernels::cache_build_wave_map_",
    _cache_build_wave_map_impl,
    mutates_args=("wave_to_slot",),
)
_cache_build_wave_map_op.register_fake(_cache_build_wave_map_impl)


def _cache_scatter_slabs_impl(  # noqa: PLR0913, PLR0917 - flat custom_op schema required by torch.library
    src_slabs: list[torch.Tensor],
    dst_slabs: list[torch.Tensor],
    dst_offsets: list[torch.Tensor | None],
    slot_bytes: list[int],
    item_bytes: list[torch.Tensor | None],
    item_ids: torch.Tensor | None,
    dst_slots: torch.Tensor | None,
    num_items: torch.Tensor,
    dst_slot_start: int,
    slice_start: int,
    slice_len: int,
) -> None:
    slabs, num_dst_slots, plan_cap, num_item_bytes, fake = validate_scatter_slabs_inputs(
        src_slabs=src_slabs,
        dst_slabs=dst_slabs,
        dst_offsets=dst_offsets,
        slot_bytes=slot_bytes,
        item_bytes=item_bytes,
        item_ids=item_ids,
        dst_slots=dst_slots,
        num_items=num_items,
        dst_slot_start=dst_slot_start,
        slice_start=slice_start,
        slice_len=slice_len,
    )
    if fake:
        return

    dispatch.launch_scatter_slabs(
        slabs,
        item_ids=item_ids,
        dst_slots=dst_slots,
        num_items=num_items,
        num_dst_slots=num_dst_slots,
        plan_cap=plan_cap,
        num_item_bytes=num_item_bytes,
        dst_slot_start=dst_slot_start,
        slice_start=slice_start,
        slice_len=slice_len,
    )


_cache_scatter_slabs_op = torch.library.custom_op(
    "piper_kernels::cache_scatter_slabs_",
    _cache_scatter_slabs_impl,
    mutates_args=("dst_slabs",),
)
_cache_scatter_slabs_op.register_fake(_cache_scatter_slabs_impl)


for _op_name, _op_default, _pub_name in (
    (
        "piper_kernels::cache_build_wave_map_",
        torch.ops.piper_kernels.cache_build_wave_map_.default,
        "cache_build_wave_map_",
    ),
    (
        "piper_kernels::cache_plan_fetch_",
        torch.ops.piper_kernels.cache_plan_fetch_.default,
        "cache_plan_fetch_",
    ),
    (
        "piper_kernels::cache_plan_waves_",
        torch.ops.piper_kernels.cache_plan_waves_.default,
        "cache_plan_waves_",
    ),
    (
        "piper_kernels::cache_s3_fifo_fetch_",
        torch.ops.piper_kernels.cache_s3_fifo_fetch_.default,
        "cache_fetch_",
    ),
    (
        "piper_kernels::cache_s3_fifo_put_",
        torch.ops.piper_kernels.cache_s3_fifo_put_.default,
        "cache_put_",
    ),
    (
        "piper_kernels::cache_scatter_slabs_",
        torch.ops.piper_kernels.cache_scatter_slabs_.default,
        "cache_scatter_slabs_",
    ),
):
    torch.library.impl(_op_name, "Autograd")(_make_autograd_guard(_op_default, _pub_name))
    for _view_key in ("Negative", "Conjugate"):
        torch.library.impl(_op_name, _view_key)(_reject_neg_or_conj)


def _slab_lists(
    cache: SlotCache,
) -> tuple[
    list[torch.Tensor],
    list[torch.Tensor],
    list[torch.Tensor | None],
    list[torch.Tensor | None],
    list[int],
]:
    return (
        [s.host for s in cache.slabs],
        [s.device for s in cache.slabs],
        [s.host_offsets for s in cache.slabs],
        [s.device_offsets for s in cache.slabs],
        [s.resolved_slot_bytes for s in cache.slabs],
    )


def _require_sequence_arg(value: object, *, name: str, operator: str) -> list[object]:
    if isinstance(value, (torch.Tensor, str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{operator} {name} must be a sequence")
    return list(value)


def cache_fetch_(
    requested_ids: torch.Tensor,
    cache: SlotCache,
    *,
    promote: bool = True,
    max_promote: int | None = None,
) -> torch.Tensor:
    """Resolve ``requested_ids`` into device slots, pulling misses H2D from pinned host RAM."""
    if not isinstance(cache, SlotCache):
        raise TypeError(f"cache_fetch_ cache must be a SlotCache, got {type(cache).__name__}")
    require_bool(promote, name="promote")
    resolved_max = (
        -1
        if max_promote is None
        else require_int_in_range(max_promote, name="max_promote", minimum=0, maximum=INT64_MAX)
    )
    hosts, devices, host_offs, dev_offs, sbytes = _slab_lists(cache)
    return torch.ops.piper_kernels.cache_s3_fifo_fetch_.default(
        requested_ids,
        hosts,
        devices,
        host_offs,
        dev_offs,
        sbytes,
        *cache.directory_tensors(),
        cache.slot_base,
        promote,
        resolved_max,
    )


def cache_put_(
    item_ids: torch.Tensor,
    cache: SlotCache,
    sources: Sequence[torch.Tensor],
    *,
    admit: bool = True,
) -> torch.Tensor:
    """Commit newly produced GPU slab rows into an inclusive ``SlotCache`` (S3-FIFO).

    In a single GPU pass per slab, copies ``sources[s][i]`` into pinned host RAM (backing store)
    and, when ``admit=True`` (or ``item_ids[i]`` is already resident), into its VRAM slot.
    Invalid/negative ``item_ids`` entries are GPU-side no-ops returning ``-1``.
    """
    if not isinstance(cache, SlotCache):
        raise TypeError(f"cache_put_ cache must be a SlotCache, got {type(cache).__name__}")
    require_bool(admit, name="admit")
    if isinstance(sources, (torch.Tensor, str, bytes)) or not isinstance(sources, Sequence):
        raise TypeError(
            "cache_put_ sources must be a sequence of GPU uint8 tensors matching cache.slabs"
        )
    hosts, devices, host_offs, dev_offs, sbytes = _slab_lists(cache)
    return torch.ops.piper_kernels.cache_s3_fifo_put_.default(
        item_ids,
        list(sources),
        hosts,
        devices,
        host_offs,
        dev_offs,
        sbytes,
        *cache.directory_tensors(),
        cache.slot_base,
        admit,
    )


def _prepare_directory_plan(
    *,
    operator: str,
    directory: object,
    requested_ids: torch.Tensor,
    item_offset: int,
    item_count: int | None,
    decay: float,
    caller_outputs: tuple[tuple[str, torch.Tensor | None], ...],
    out_num_misses: torch.Tensor | None,
) -> tuple[SlotDirectory, int | torch.SymInt, int | torch.SymInt, float, torch.Tensor, bool]:
    if not isinstance(directory, SlotDirectory):
        raise TypeError(
            f"{operator} directory must be a SlotDirectory, got {type(directory).__name__}"
        )
    req = require_strided(requested_ids, name="requested_ids")
    named_outputs = (*caller_outputs, ("out_num_misses", out_num_misses))
    for out_name, out_t in named_outputs:
        if out_t is not None:
            require_strided(out_t, name=out_name)
    reject_autograd(req, *(t for _, t in named_outputs), operator=operator)
    resolved_decay = validate_decay(decay)
    fake = is_fake_or_compiling((req, directory.item_to_slot, *(t for _, t in named_outputs)))
    off, cnt = validate_item_subrange(
        item_offset, item_count, num_items=directory.num_items, is_fake=fake
    )
    directory._check_disjoint_from(*named_outputs)
    num_misses = (
        torch.empty((1,), dtype=torch.int32, device=directory.device)
        if out_num_misses is None
        else out_num_misses
    )
    return directory, off, cnt, resolved_decay, num_misses, fake


def cache_plan_fetch_(  # noqa: PLR0913 - public front door with optional caller-owned output buffers
    requested_ids: torch.Tensor,
    directory: SlotDirectory,
    *,
    item_offset: int = 0,
    item_count: int | None = None,
    promote: bool = True,
    max_promote: int | None = None,
    decay: float = 0.99,
    hysteresis: float = 1.05,
    out_miss_items: torch.Tensor | None = None,
    out_dst_slots: torch.Tensor | None = None,
    out_num_misses: torch.Tensor | None = None,
) -> FetchPlan:
    """Plan GPU-only EWMA residency/scratch updates for host-staged delivery.

    Resolves ``requested_ids`` within ``[item_offset, item_offset + item_count)`` (out-of-range
    or negative IDs map to ``-1`` without aliasing neighboring partitions), updates EWMA
    scores, preserves active scratch hits in-place without re-staging, promotes up to
    ``max_promote`` hot misses per tier (O(1) victim eviction, zero D2H swap), and assigns
    remaining misses to persistent scratch slots.
    """
    resolved_dir, off, cnt, resolved_decay, num_misses, fake = _prepare_directory_plan(
        operator="cache_plan_fetch_",
        directory=directory,
        requested_ids=requested_ids,
        item_offset=item_offset,
        item_count=item_count,
        decay=decay,
        caller_outputs=(("out_miss_items", out_miss_items), ("out_dst_slots", out_dst_slots)),
        out_num_misses=out_num_misses,
    )
    require_bool(promote, name="promote")
    resolved_max = (
        -1
        if max_promote is None
        else require_int_in_range(max_promote, name="max_promote", minimum=0, maximum=INT64_MAX)
    )
    resolved_hyst = validate_hysteresis(hysteresis)
    dev = resolved_dir.device
    req_numel = requested_ids.numel()
    if not promote or resolved_dir.num_resident == 0:
        eff_max: int | torch.SymInt = 0
    elif resolved_max < 0:
        eff_max = req_numel
    else:
        eff_max = torch.sym_min(req_numel, resolved_max) if fake else min(req_numel, resolved_max)
    default_cap: int | torch.SymInt = (
        torch.sym_min(torch.sym_min(req_numel, eff_max + resolved_dir.num_scratch), cnt)
        if fake
        else min(int(req_numel), int(eff_max) + resolved_dir.num_scratch, int(cnt))
    )

    if out_miss_items is None and out_dst_slots is None:
        miss_items = torch.empty((default_cap,), dtype=torch.int32, device=dev)
        dst_slots = torch.empty((default_cap,), dtype=torch.int32, device=dev)
    elif out_miss_items is None:
        assert out_dst_slots is not None
        dst_slots = out_dst_slots
        if dst_slots.ndim != 1:
            raise ValueError(f"out_dst_slots must be 1-D int32, got shape {tuple(dst_slots.shape)}")
        miss_items = torch.empty((dst_slots.shape[0],), dtype=torch.int32, device=dev)
    elif out_dst_slots is None:
        miss_items = out_miss_items
        if miss_items.ndim != 1:
            raise ValueError(
                f"out_miss_items must be 1-D int32, got shape {tuple(miss_items.shape)}"
            )
        dst_slots = torch.empty((miss_items.shape[0],), dtype=torch.int32, device=dev)
    else:
        miss_items = out_miss_items
        dst_slots = out_dst_slots
    slot_ids = torch.ops.piper_kernels.cache_plan_fetch_.default(
        requested_ids,
        *resolved_dir.directory_tensors(),
        resolved_dir.item_tier,
        resolved_dir._tier_ranges,
        miss_items,
        dst_slots,
        num_misses,
        resolved_dir.slot_base,
        off,
        cnt,
        promote,
        resolved_max,
        resolved_decay,
        resolved_hyst,
    )
    return FetchPlan(
        slot_ids=slot_ids,
        miss_items=miss_items,
        dst_slots=dst_slots,
        num_misses=num_misses,
    )


def cache_plan_waves_(
    requested_ids: torch.Tensor,
    directory: SlotDirectory,
    *,
    item_offset: int = 0,
    item_count: int | None = None,
    update_stats: bool = True,
    decay: float = 0.99,
    out_miss_items: torch.Tensor | None = None,
    out_num_misses: torch.Tensor | None = None,
) -> WavePlan:
    """Plan active offloaded misses on a ``SlotDirectory`` in one O(K) GPU launch.

    Unconditionally clears any stale persistent scratch mappings in-kernel before scanning
    ``requested_ids``, keeping Wave 0 strictly resident-only and 2-stream overlap race-free.
    Compacts unique active offloaded items (ascending global IDs padded with ``-1``) into
    ``WavePlan.miss_items`` and writes the count to ``WavePlan.num_misses``.
    """
    resolved_dir, off, cnt, resolved_decay, num_misses, fake = _prepare_directory_plan(
        operator="cache_plan_waves_",
        directory=directory,
        requested_ids=requested_ids,
        item_offset=item_offset,
        item_count=item_count,
        decay=decay,
        caller_outputs=(("out_miss_items", out_miss_items),),
        out_num_misses=out_num_misses,
    )
    require_bool(update_stats, name="update_stats")
    min_cap = (
        torch.sym_min(requested_ids.numel(), cnt)
        if fake
        else min(int(requested_ids.numel()), int(cnt))
    )
    miss_items = (
        torch.empty((min_cap,), dtype=torch.int32, device=resolved_dir.device)
        if out_miss_items is None
        else out_miss_items
    )
    ewma, ewma_state = resolved_dir._policy_tensors
    torch.ops.piper_kernels.cache_plan_waves_.default(
        requested_ids,
        resolved_dir.item_to_slot,
        resolved_dir._scratch_items,
        ewma,
        ewma_state,
        resolved_dir.item_tier,
        miss_items,
        num_misses,
        resolved_dir.num_resident,
        resolved_dir.slot_base,
        resolved_dir.num_tiers,
        off,
        cnt,
        update_stats,
        resolved_decay,
    )
    return WavePlan(miss_items=miss_items, num_misses=num_misses)


def cache_build_wave_map_(
    plan: WavePlan,
    directory: SlotDirectory,
    wave: int,
    *,
    out: torch.Tensor | None = None,
    double_buffer: bool = False,
) -> torch.Tensor:
    """Build a wave-only ``int32[num_items]`` slot map for ``wave`` without touching slabs."""
    operator = "cache_build_wave_map_"
    if not isinstance(plan, WavePlan):
        raise TypeError(f"{operator} plan must be a WavePlan, got {type(plan).__name__}")
    if not isinstance(directory, SlotDirectory):
        raise TypeError(
            f"{operator} directory must be a SlotDirectory, got {type(directory).__name__}"
        )
    require_bool(double_buffer, name="double_buffer")
    resolved_wave = validate_int_in_range(wave, name="wave", minimum=0, maximum=INT64_MAX)
    if out is None:
        wave_to_slot = torch.empty(
            (directory.num_items,), dtype=torch.int32, device=directory.device
        )
    else:
        reject_autograd(out, operator=operator)
        fake = is_fake_or_compiling((out, directory.item_to_slot))
        wave_to_slot = validate_directory_tensor(
            out,
            name="out",
            device=directory.device,
            dtype=torch.int32,
            expected_shape=(directory.num_items,),
            check_mutable=not fake,
        )
        directory._check_disjoint_from(("out", wave_to_slot))
    torch.ops.piper_kernels.cache_build_wave_map_.default(
        plan.miss_items,
        plan.num_misses,
        wave_to_slot,
        directory.num_resident,
        directory.num_scratch,
        directory.slot_base,
        resolved_wave,
        double_buffer,
    )
    return wave_to_slot


def cache_scatter_slabs_(  # noqa: PLR0913 - public predicated multi-slab scatter front door
    src_slabs: Sequence[torch.Tensor],
    dst_slabs: Sequence[torch.Tensor],
    *,
    num_items: torch.Tensor,
    dst_offsets: Sequence[torch.Tensor | None] | None = None,
    slot_bytes: Sequence[int] | None = None,
    item_ids: torch.Tensor | None = None,
    item_bytes: Sequence[torch.Tensor | None] | None = None,
    dst_slots: torch.Tensor | None = None,
    dst_slot_start: int = 0,
    slice_start: int = 0,
    slice_len: int | None = None,
) -> None:
    """Scatter staged pinned-host rows into GPU slots over a slice of the miss plan.

    Pure byte transport with zero directory or wave-map side effects:
    - When ``dst_slots`` is provided, copies ``src_slabs[k][j]`` into ``dst_slabs[k]`` at
      slot ``dst_slots[slice_start + j]`` (invalid/negative slots are GPU-side no-ops).
    - When ``dst_slots`` is ``None``, copies into consecutive slots ``dst_slot_start + j``.
    - When ``slice_start >= num_items[0]``, returns immediately with zero PCIe reads and zero
      VRAM writes.
    - When ``item_bytes[k]`` is provided (alongside ``item_ids``), copies only
      ``item_bytes[k][item_ids[slice_start + j]]`` bytes per item (skipping padding over PCIe).
    """
    operator = "cache_scatter_slabs_"
    src_list = _require_sequence_arg(src_slabs, name="src_slabs", operator=operator)
    dst_list = _require_sequence_arg(dst_slabs, name="dst_slabs", operator=operator)
    n_slabs = len(src_list)
    do_list = (
        [None] * n_slabs
        if dst_offsets is None
        else _require_sequence_arg(dst_offsets, name="dst_offsets", operator=operator)
    )
    if slot_bytes is None:
        sb_list: list[object] = [0] * n_slabs
    else:
        raw_sb = _require_sequence_arg(slot_bytes, name="slot_bytes", operator=operator)
        sb_list = [
            require_positive_aligned_bytes(v, name=f"slot_bytes[{i}]") for i, v in enumerate(raw_sb)
        ]
    ib_list = (
        [None] * n_slabs
        if item_bytes is None
        else _require_sequence_arg(item_bytes, name="item_bytes", operator=operator)
    )
    resolved_dst_start = validate_int_in_range(
        dst_slot_start, name="dst_slot_start", minimum=0, maximum=INT32_MAX
    )
    resolved_slice_start = validate_int_in_range(
        slice_start, name="slice_start", minimum=0, maximum=INT32_MAX
    )
    if slice_len is None:
        eff_slice_len: object = (
            src_list[0].shape[0]
            if n_slabs > 0 and isinstance(src_list[0], torch.Tensor) and src_list[0].ndim >= 1
            else 0
        )
    else:
        eff_slice_len = validate_int_in_range(
            slice_len, name="slice_len", minimum=0, maximum=INT32_MAX
        )
    torch.ops.piper_kernels.cache_scatter_slabs_.default(
        src_list,
        dst_list,
        do_list,
        sb_list,
        ib_list,
        item_ids,
        dst_slots,
        num_items,
        resolved_dst_start,
        resolved_slice_start,
        eff_slice_len,
    )


__all__ = [
    "FetchPlan",
    "WavePlan",
    "cache_build_wave_map_",
    "cache_fetch_",
    "cache_plan_fetch_",
    "cache_plan_waves_",
    "cache_put_",
    "cache_scatter_slabs_",
]
