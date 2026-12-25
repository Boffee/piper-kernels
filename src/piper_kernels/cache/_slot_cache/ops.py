"""PyTorch custom operators and public API front doors for ``piper_kernels.cache``."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import NoReturn, cast

import torch

from piper_kernels._validation import INT64_MAX, PrevalidationSlot, is_fake_or_compiling

from .._cache import HostMailbox, SlotDirectory
from . import dispatch
from .contracts import EXCHANGE_PHASE_COMPLETE, EXCHANGE_PHASE_SUBMIT, EXCHANGE_PHASE_SYNC
from .validation import (
    INT32_MAX,
    INT32_MIN,
    is_symbolic_or_meta,
    reject_autograd,
    require_bool,
    require_positive_aligned_bytes,
    require_strided,
    resolve_fetch_plan_limits,
    validate_build_wave_map_inputs,
    validate_directory_plan_inputs,
    validate_directory_tensor,
    validate_exchange_slabs_inputs,
    validate_int_in_range,
    validate_item_subrange,
    validate_s3_fifo_plan_fetch_inputs,
    validate_s3_fifo_plan_put_inputs,
)

_DEFAULT_EWMA_DECAY = 0.99
_DEFAULT_EWMA_HYSTERESIS = 1.05


@dataclass(frozen=True, slots=True)
class ExchangePlan:
    """Unified GPU exchange plan returned by directory planners and accepted by exchange ops.

    All active plan arrays have identical leading length ``plan_cap`` with active entries in
    ``[0, num_ops[0])`` and ``-1`` padding beyond ``num_ops[0]``:
    - ``cache_plan_fetch_`` populates ``slot_ids``, ``fetch_items``, ``dst_slots``,
      optional 1-to-1 aligned ``evict_items`` (resident victim or ``-1``), and ``num_ops``.
    - ``cache_plan_put_`` populates ``slot_ids``, ``src_indices``, ``dst_slots``
      (local resident slot or ``-1`` for direct D2H spill), ``evict_items`` (victim or
      non-admitted item ID, else ``-1``), and ``num_ops``.
    - ``cache_plan_waves_`` populates ``fetch_items`` (unique offloaded misses) and ``num_ops``.
    """

    num_ops: torch.Tensor
    slot_ids: torch.Tensor | None = None
    fetch_items: torch.Tensor | None = None
    evict_items: torch.Tensor | None = None
    src_indices: torch.Tensor | None = None
    dst_slots: torch.Tensor | None = None
    num_resident: int | None = None


@dataclass(frozen=True, slots=True)
class PendingExchange:
    """In-flight single-chunk ``HostMailbox`` exchange handle.

    Returned by :func:`cache_exchange_submit_` and consumed by
    :func:`cache_exchange_complete_` on the same GPU stream. Holding this handle keeps the
    referenced ``mailbox``, ``slabs``, ``plan``, ``put_sources``, ``slot_offsets``, and
    ``item_bytes`` tensors alive until completion.
    """

    slabs: tuple[torch.Tensor, ...]
    mailbox: HostMailbox
    plan: ExchangePlan
    put_sources: tuple[torch.Tensor, ...] = ()
    slot_offsets: tuple[torch.Tensor | None, ...] | None = None
    slot_bytes: tuple[int, ...] | None = None
    item_bytes: tuple[torch.Tensor | None, ...] | None = None
    slot_start: int = 0
    slice_start: int = 0
    slice_len: int | None = None
    timeout_ns: int | None = None


def _reject_neg_or_conj(*_args: object, **_kwargs: object) -> NoReturn:
    raise ValueError("piper_kernels.cache operators must not use negated or conjugated views")


def _flatten_tensors(args: Sequence[object]) -> tuple[torch.Tensor, ...]:
    return tuple(
        x
        for arg in args
        for x in (arg if isinstance(arg, (list, tuple)) else (arg,))
        if isinstance(x, torch.Tensor)
    )


class _GuardedCacheOp[T, R]:
    """Prevalidate eager calls once above ``ADInplaceOrView`` so rejections keep ``._version``."""

    __slots__ = ("_extra", "_op_default", "_operator", "_param_names", "_validate", "slot")

    def __init__(
        self,
        op_name: str,
        op_default: Callable[..., object],
        impl: Callable[..., R],
        operator: str,
        validate: Callable[..., T],
        *,
        fixed_kwargs: dict[str, object] | None = None,
    ) -> None:
        self._op_default = op_default
        self._operator = operator
        self._param_names = tuple(inspect.signature(impl).parameters)
        self._validate = validate
        self._extra = fixed_kwargs or {}
        self.slot: PrevalidationSlot[T] = PrevalidationSlot(f"{op_name}_validated_state")
        torch.library.impl(op_name, "Autograd")(self._autograd_guard)
        for view_key in ("Negative", "Conjugate"):
            torch.library.impl(op_name, view_key)(_reject_neg_or_conj)

    def _prevalidate_eager(
        self, args: tuple[object, ...]
    ) -> tuple[tuple[torch.Tensor, ...], T | None]:
        tensors = _flatten_tensors(args)
        reject_autograd(*tensors, operator=self._operator)
        if is_fake_or_compiling(tensors):
            return tensors, None
        bound = dict(zip(self._param_names, args, strict=False))
        return tensors, self._validate(**self._extra, **bound)

    def _autograd_guard(self, *args: object) -> R:
        tensors, validated = self._prevalidate_eager(args)
        with self.slot.bind(tensors, validated), torch._C._AutoDispatchBelowAutograd():
            return cast(R, self._op_default(*args))

    def call(self, *args: object) -> R:
        # InferenceMode skips the Autograd key; prevalidate eager calls once above ADInplaceOrView.
        if not torch.compiler.is_compiling() and torch.is_inference_mode_enabled():
            tensors, validated = self._prevalidate_eager(args)
            with self.slot.bind(tensors, validated):
                return cast(R, self._op_default(*args))
        return cast(R, self._op_default(*args))


def _cache_plan_fetch_impl(  # noqa: PLR0913, PLR0917 - flat custom_op schema required by torch.library
    requested_ids: torch.Tensor,
    item_to_slot: torch.Tensor,
    slot_to_item: torch.Tensor,
    scratch_items: torch.Tensor,
    ewma: torch.Tensor,
    ewma_state: torch.Tensor,
    item_tier: torch.Tensor | None,
    tier_ranges: torch.Tensor | None,
    out_fetch_items: torch.Tensor,
    out_dst_slots: torch.Tensor,
    out_evict_items: torch.Tensor | None,
    out_num_ops: torch.Tensor,
    slot_base: int,
    item_offset: int,
    item_count: int,
    promote: bool,
    max_promote: int,
    decay: float,
    hysteresis: float,
    max_ops: int = -1,
) -> torch.Tensor:
    cached = _PLAN_FETCH_GUARD.slot.consume(
        (
            requested_ids,
            item_to_slot,
            slot_to_item,
            scratch_items,
            ewma,
            ewma_state,
            item_tier,
            tier_ranges,
            out_fetch_items,
            out_dst_slots,
            out_evict_items,
            out_num_ops,
        )
    )
    req, off, cnt, resolved_decay, resolved_hyst, fake = (
        validate_directory_plan_inputs(
            operator="cache_plan_fetch_",
            requested_ids=requested_ids,
            item_to_slot=item_to_slot,
            slot_to_item=slot_to_item,
            scratch_items=scratch_items,
            ewma=ewma,
            ewma_state=ewma_state,
            item_tier=item_tier,
            tier_ranges=tier_ranges,
            out_fetch_items=out_fetch_items,
            out_dst_slots=out_dst_slots,
            out_evict_items=out_evict_items,
            out_num_ops=out_num_ops,
            slot_base=slot_base,
            item_offset=item_offset,
            item_count=item_count,
            promote=promote,
            max_promote=max_promote,
            max_ops=max_ops,
            decay=decay,
            hysteresis=hysteresis,
        )
        if cached is None
        else cached
    )
    if fake:
        return torch.empty(req.shape, dtype=torch.int32, device=item_to_slot.device)

    out_flat = dispatch.launch_directory_plan_fetch(
        requested_ids_flat=req.contiguous().view(-1),
        item_to_slot=item_to_slot,
        slot_to_item=slot_to_item,
        scratch_items=scratch_items,
        ewma=ewma,
        ewma_state=ewma_state,
        item_tier=item_tier,
        tier_ranges=tier_ranges,
        out_miss_items=out_fetch_items,
        out_dst_slots=out_dst_slots,
        out_evicted_items=out_evict_items,
        out_num_misses=out_num_ops,
        slot_base=slot_base,
        item_offset=int(off),
        item_count=int(cnt),
        promote=promote,
        max_promote=max_promote,
        max_ops=max_ops,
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
        "out_fetch_items",
        "out_dst_slots",
        "out_evict_items",
        "out_num_ops",
    ),
)
_cache_plan_fetch_op.register_fake(_cache_plan_fetch_impl)


def _cache_plan_s3_fifo_fetch_impl(  # noqa: PLR0913, PLR0917 - flat custom_op schema required by torch.library
    requested_ids: torch.Tensor,
    item_to_slot: torch.Tensor,
    slot_to_item: torch.Tensor,
    scratch_items: torch.Tensor,
    step: torch.Tensor,
    s3_state: torch.Tensor,
    s3_flags: torch.Tensor,
    s3_stamp: torch.Tensor,
    out_fetch_items: torch.Tensor,
    out_dst_slots: torch.Tensor,
    out_evict_items: torch.Tensor | None,
    out_num_ops: torch.Tensor,
    slot_base: int,
    item_offset: int,
    item_count: int,
    promote: bool,
    max_promote: int,
    max_ops: int = -1,
) -> torch.Tensor:
    cached = _S3_FETCH_GUARD.slot.consume(
        (
            requested_ids,
            item_to_slot,
            slot_to_item,
            scratch_items,
            step,
            s3_state,
            s3_flags,
            s3_stamp,
            out_fetch_items,
            out_dst_slots,
            out_evict_items,
            out_num_ops,
        )
    )
    req, off, cnt, fake = (
        validate_s3_fifo_plan_fetch_inputs(
            requested_ids=requested_ids,
            item_to_slot=item_to_slot,
            slot_to_item=slot_to_item,
            scratch_items=scratch_items,
            step=step,
            s3_state=s3_state,
            s3_flags=s3_flags,
            s3_stamp=s3_stamp,
            out_fetch_items=out_fetch_items,
            out_dst_slots=out_dst_slots,
            out_evict_items=out_evict_items,
            out_num_ops=out_num_ops,
            slot_base=slot_base,
            item_offset=item_offset,
            item_count=item_count,
            promote=promote,
            max_promote=max_promote,
            max_ops=max_ops,
        )
        if cached is None
        else cached
    )
    if fake:
        return torch.empty(req.shape, dtype=torch.int32, device=item_to_slot.device)

    out_flat = dispatch.launch_s3_fifo_plan_fetch(
        requested_ids_flat=req.contiguous().view(-1),
        item_to_slot=item_to_slot,
        slot_to_item=slot_to_item,
        scratch_items=scratch_items,
        step=step,
        s3_state=s3_state,
        s3_flags=s3_flags,
        s3_stamp=s3_stamp,
        out_miss_items=out_fetch_items,
        out_dst_slots=out_dst_slots,
        out_evicted_items=out_evict_items,
        out_num_misses=out_num_ops,
        slot_base=slot_base,
        item_offset=int(off),
        item_count=int(cnt),
        promote=promote,
        max_promote=max_promote,
        max_ops=max_ops,
    )
    return out_flat.view(req.shape)


_cache_plan_s3_fifo_fetch_op = torch.library.custom_op(
    "piper_kernels::cache_plan_s3_fifo_fetch_",
    _cache_plan_s3_fifo_fetch_impl,
    mutates_args=(
        "item_to_slot",
        "slot_to_item",
        "scratch_items",
        "step",
        "s3_state",
        "s3_flags",
        "s3_stamp",
        "out_fetch_items",
        "out_dst_slots",
        "out_evict_items",
        "out_num_ops",
    ),
)
_cache_plan_s3_fifo_fetch_op.register_fake(_cache_plan_s3_fifo_fetch_impl)


def _cache_plan_s3_fifo_put_impl(  # noqa: PLR0913, PLR0917 - flat custom_op schema required by torch.library
    item_ids: torch.Tensor,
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
) -> torch.Tensor:
    cached = _S3_PUT_GUARD.slot.consume(
        (
            item_ids,
            item_to_slot,
            slot_to_item,
            scratch_items,
            step,
            s3_state,
            s3_flags,
            s3_stamp,
            out_src_indices,
            out_dst_slots,
            out_evict_items,
            out_num_ops,
        )
    )
    ids, off, cnt, fake = (
        validate_s3_fifo_plan_put_inputs(
            item_ids=item_ids,
            item_to_slot=item_to_slot,
            slot_to_item=slot_to_item,
            scratch_items=scratch_items,
            step=step,
            s3_state=s3_state,
            s3_flags=s3_flags,
            s3_stamp=s3_stamp,
            out_src_indices=out_src_indices,
            out_dst_slots=out_dst_slots,
            out_evict_items=out_evict_items,
            out_num_ops=out_num_ops,
            slot_base=slot_base,
            item_offset=item_offset,
            item_count=item_count,
            admit=admit,
        )
        if cached is None
        else cached
    )
    if fake:
        return torch.empty(ids.shape, dtype=torch.int32, device=item_to_slot.device)

    out_flat = dispatch.launch_s3_fifo_plan_put(
        item_ids_flat=ids.contiguous().view(-1),
        item_to_slot=item_to_slot,
        slot_to_item=slot_to_item,
        scratch_items=scratch_items,
        step=step,
        s3_state=s3_state,
        s3_flags=s3_flags,
        s3_stamp=s3_stamp,
        out_src_indices=out_src_indices,
        out_dst_slots=out_dst_slots,
        out_evict_items=out_evict_items,
        out_num_ops=out_num_ops,
        slot_base=slot_base,
        item_offset=int(off),
        item_count=int(cnt),
        admit=admit,
    )
    return out_flat.view(ids.shape)


_cache_plan_s3_fifo_put_op = torch.library.custom_op(
    "piper_kernels::cache_plan_s3_fifo_put_",
    _cache_plan_s3_fifo_put_impl,
    mutates_args=(
        "item_to_slot",
        "slot_to_item",
        "scratch_items",
        "step",
        "s3_state",
        "s3_flags",
        "s3_stamp",
        "out_src_indices",
        "out_dst_slots",
        "out_evict_items",
        "out_num_ops",
    ),
)
_cache_plan_s3_fifo_put_op.register_fake(_cache_plan_s3_fifo_put_impl)


def _cache_plan_waves_impl(  # noqa: PLR0913, PLR0917 - flat custom_op schema required by torch.library
    requested_ids: torch.Tensor,
    item_to_slot: torch.Tensor,
    scratch_items: torch.Tensor,
    ewma: torch.Tensor,
    ewma_state: torch.Tensor,
    item_tier: torch.Tensor | None,
    out_fetch_items: torch.Tensor,
    out_num_ops: torch.Tensor,
    num_resident: int,
    slot_base: int,
    num_tiers: int,
    item_offset: int,
    item_count: int,
    update_stats: bool,
    decay: float,
) -> None:
    cached = _PLAN_WAVES_GUARD.slot.consume(
        (
            requested_ids,
            item_to_slot,
            scratch_items,
            ewma,
            ewma_state,
            item_tier,
            out_fetch_items,
            out_num_ops,
        )
    )
    req, off, cnt, resolved_decay, _, fake = (
        validate_directory_plan_inputs(
            operator="cache_plan_waves_",
            requested_ids=requested_ids,
            item_to_slot=item_to_slot,
            scratch_items=scratch_items,
            ewma=ewma,
            ewma_state=ewma_state,
            item_tier=item_tier,
            out_fetch_items=out_fetch_items,
            out_num_ops=out_num_ops,
            num_resident=num_resident,
            slot_base=slot_base,
            num_tiers=num_tiers,
            item_offset=item_offset,
            item_count=item_count,
            update_stats=update_stats,
            decay=decay,
        )
        if cached is None
        else cached
    )
    if fake:
        return

    dispatch.launch_directory_plan_waves(
        requested_ids_flat=req.contiguous().view(-1),
        item_to_slot=item_to_slot,
        scratch_items=scratch_items,
        ewma=ewma,
        ewma_state=ewma_state,
        item_tier=item_tier,
        out_miss_items=out_fetch_items,
        out_num_misses=out_num_ops,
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
        "out_fetch_items",
        "out_num_ops",
    ),
)
_cache_plan_waves_op.register_fake(_cache_plan_waves_impl)


def _cache_build_wave_map_impl(
    fetch_items: torch.Tensor,
    num_ops: torch.Tensor,
    wave_to_slot: torch.Tensor,
    num_resident: int,
    num_scratch: int,
    slot_base: int,
    wave: int,
    double_buffer: bool = False,
) -> None:
    cached = _WAVE_MAP_GUARD.slot.consume((fetch_items, num_ops, wave_to_slot))
    fake = (
        validate_build_wave_map_inputs(
            fetch_items=fetch_items,
            num_ops=num_ops,
            wave_to_slot=wave_to_slot,
            num_resident=num_resident,
            num_scratch=num_scratch,
            slot_base=slot_base,
            wave=wave,
            double_buffer=double_buffer,
        )
        if cached is None
        else cached
    )
    if fake:
        return
    dispatch.launch_build_wave_map(
        miss_items=fetch_items,
        num_misses=num_ops,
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


def _cache_exchange_slabs_impl(  # noqa: PLR0913, PLR0917 - flat custom_op schema required by torch.library
    slabs: list[torch.Tensor],
    ring_ptr: torch.Tensor,
    mailbox_state: torch.Tensor,
    scratch_ptrs: torch.Tensor,
    put_sources: list[torch.Tensor],
    slot_offsets: list[torch.Tensor | None],
    slot_bytes: list[int],
    item_bytes: list[torch.Tensor | None],
    fetch_items: torch.Tensor | None,
    evict_items: torch.Tensor | None,
    slots: torch.Tensor | None,
    src_indices: torch.Tensor | None,
    num_ops: torch.Tensor,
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
) -> None:
    cached = _EXCHANGE_GUARD.slot.consume(
        _flatten_tensors(
            (
                slabs,
                ring_ptr,
                mailbox_state,
                scratch_ptrs,
                put_sources,
                slot_offsets,
                item_bytes,
                fetch_items,
                evict_items,
                slots,
                src_indices,
                num_ops,
            )
        )
    )
    operands, num_vram_slots, plan_cap, num_ib, num_put_rows, resolved_slice_len, fake = (
        validate_exchange_slabs_inputs(
            slabs=slabs,
            ring_ptr=ring_ptr,
            mailbox_state=mailbox_state,
            scratch_ptrs=scratch_ptrs,
            put_sources=put_sources,
            slot_offsets=slot_offsets,
            slot_bytes=slot_bytes,
            item_bytes=item_bytes,
            fetch_items=fetch_items,
            evict_items=evict_items,
            slots=slots,
            src_indices=src_indices,
            num_ops=num_ops,
            num_ring_slots=num_ring_slots,
            max_items=max_items,
            max_slabs=max_slabs,
            slot_start=slot_start,
            slice_start=slice_start,
            slice_len=slice_len,
            tag=tag,
            flags=flags,
            timeout_ns=timeout_ns,
            num_resident=num_resident,
            phase=phase,
        )
        if cached is None
        else cached
    )
    if fake:
        return

    dispatch.launch_exchange_slabs(
        operands,
        ring_ptr=ring_ptr,
        mailbox_state=mailbox_state,
        scratch_ptrs=scratch_ptrs,
        fetch_items=fetch_items,
        evict_items=evict_items,
        slots=slots,
        src_indices=src_indices,
        num_ops=num_ops,
        num_vram_slots=num_vram_slots,
        plan_cap=plan_cap,
        num_item_bytes=num_ib,
        num_put_rows=num_put_rows,
        num_ring_slots=num_ring_slots,
        max_items=max_items,
        max_slabs=max_slabs,
        slot_start=slot_start,
        slice_start=slice_start,
        slice_len=resolved_slice_len,
        tag=tag,
        flags=flags,
        timeout_ns=timeout_ns,
        num_resident=num_resident,
        phase=phase,
    )


_cache_exchange_slabs_op = torch.library.custom_op(
    "piper_kernels::cache_exchange_slabs_",
    _cache_exchange_slabs_impl,
    mutates_args=("slabs", "mailbox_state", "scratch_ptrs"),
)
_cache_exchange_slabs_op.register_fake(_cache_exchange_slabs_impl)


_WAVE_MAP_GUARD = _GuardedCacheOp(
    "piper_kernels::cache_build_wave_map_",
    torch.ops.piper_kernels.cache_build_wave_map_.default,
    _cache_build_wave_map_impl,
    "cache_build_wave_map_",
    validate_build_wave_map_inputs,
)
_EXCHANGE_GUARD = _GuardedCacheOp(
    "piper_kernels::cache_exchange_slabs_",
    torch.ops.piper_kernels.cache_exchange_slabs_.default,
    _cache_exchange_slabs_impl,
    "cache_exchange_slabs_",
    validate_exchange_slabs_inputs,
)
_PLAN_FETCH_GUARD = _GuardedCacheOp(
    "piper_kernels::cache_plan_fetch_",
    torch.ops.piper_kernels.cache_plan_fetch_.default,
    _cache_plan_fetch_impl,
    "cache_plan_fetch_",
    validate_directory_plan_inputs,
    fixed_kwargs={"operator": "cache_plan_fetch_"},
)
_S3_FETCH_GUARD = _GuardedCacheOp(
    "piper_kernels::cache_plan_s3_fifo_fetch_",
    torch.ops.piper_kernels.cache_plan_s3_fifo_fetch_.default,
    _cache_plan_s3_fifo_fetch_impl,
    "cache_plan_fetch_",
    validate_s3_fifo_plan_fetch_inputs,
)
_S3_PUT_GUARD = _GuardedCacheOp(
    "piper_kernels::cache_plan_s3_fifo_put_",
    torch.ops.piper_kernels.cache_plan_s3_fifo_put_.default,
    _cache_plan_s3_fifo_put_impl,
    "cache_plan_put_",
    validate_s3_fifo_plan_put_inputs,
)
_PLAN_WAVES_GUARD = _GuardedCacheOp(
    "piper_kernels::cache_plan_waves_",
    torch.ops.piper_kernels.cache_plan_waves_.default,
    _cache_plan_waves_impl,
    "cache_plan_waves_",
    validate_directory_plan_inputs,
    fixed_kwargs={"operator": "cache_plan_waves_"},
)


def _require_sequence_arg(value: object, *, name: str, operator: str) -> list[object]:
    if isinstance(value, (torch.Tensor, str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{operator} {name} must be a sequence")
    return list(value)


def _require_directory(directory: object, *, operator: str) -> SlotDirectory:
    if not isinstance(directory, SlotDirectory):
        raise TypeError(
            f"{operator} directory must be a SlotDirectory, got {type(directory).__name__}"
        )
    return directory


def _resolve_plan_buffers(
    *,
    default_cap: int | torch.SymInt,
    device: torch.device,
    named_bufs: tuple[tuple[str, torch.Tensor | None], ...],
    out_num_ops: torch.Tensor | None,
) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
    cap: int | torch.SymInt = default_cap
    for name, buf in named_bufs:
        if buf is not None:
            require_strided(buf, name=name)
            if buf.ndim != 1:
                raise ValueError(f"{name} must be 1-D int32, got shape {tuple(buf.shape)}")
            cap = buf.shape[0]
            break
    bufs = tuple(
        torch.empty((cap,), dtype=torch.int32, device=device) if buf is None else buf
        for _, buf in named_bufs
    )
    num_t = (
        torch.empty((1,), dtype=torch.int32, device=device) if out_num_ops is None else out_num_ops
    )
    return bufs, num_t


def cache_plan_fetch_(  # noqa: PLR0913 - public front door with optional caller-owned output buffers
    requested_ids: torch.Tensor,
    directory: SlotDirectory,
    *,
    item_offset: int = 0,
    item_count: int | None = None,
    promote: bool = True,
    max_promote: int | None = None,
    max_ops: int | None = None,
    decay: float | None = None,
    hysteresis: float | None = None,
    record_evictions: bool = False,
    out_fetch_items: torch.Tensor | None = None,
    out_dst_slots: torch.Tensor | None = None,
    out_evict_items: torch.Tensor | None = None,
    out_num_ops: torch.Tensor | None = None,
) -> ExchangePlan:
    """Plan GPU-only residency/scratch updates on a ``SlotDirectory`` (EWMA or S3-FIFO).

    Resolves ``requested_ids`` within ``[item_offset, item_offset + item_count)`` (out-of-range
    or negative IDs map to ``-1``) and returns an :class:`ExchangePlan` ready to pass directly
    to :func:`cache_exchange_slabs_`. When ``record_evictions=True`` or ``out_evict_items`` is
    supplied, ``plan.evict_items`` carries 1-to-1 aligned resident victims (or ``-1`` for
    empty/scratch slots) for 1-RTT exclusive full-duplex swaps. When ``max_ops`` is provided,
    total planned promotions plus scratch spills are capped at ``max_ops`` and excess misses
    remain unmapped (``-1`` in ``slot_ids``) without admitting them into resident or scratch slots.
    """
    resolved_dir = _require_directory(directory, operator="cache_plan_fetch_")
    require_bool(record_evictions, name="record_evictions")
    require_bool(promote, name="promote")
    resolved_max = (
        -1
        if max_promote is None
        else validate_int_in_range(max_promote, name="max_promote", minimum=0, maximum=INT64_MAX)
    )
    resolved_max_ops = (
        -1
        if max_ops is None
        else validate_int_in_range(max_ops, name="max_ops", minimum=0, maximum=INT64_MAX)
    )
    if resolved_dir.policy == "s3_fifo" and (decay is not None or hysteresis is not None):
        raise ValueError(
            "cache_plan_fetch_: decay and hysteresis are only supported for policy='ewma'"
        )

    checked_ids = require_strided(requested_ids, name="requested_ids")
    fake = is_symbolic_or_meta(
        (
            checked_ids,
            resolved_dir.item_to_slot,
            out_fetch_items,
            out_dst_slots,
            out_evict_items,
            out_num_ops,
        ),
        device=resolved_dir.device,
    )
    off, cnt = validate_item_subrange(
        item_offset, item_count, num_items=resolved_dir.num_items, is_fake=fake
    )
    _, default_cap = resolve_fetch_plan_limits(
        checked_ids.numel(),
        cnt,
        num_resident=resolved_dir.num_resident,
        num_scratch=resolved_dir.num_scratch,
        promote=promote,
        max_promote=resolved_max,
        max_ops=resolved_max_ops,
        is_fake=fake,
    )

    want_evict = record_evictions or out_evict_items is not None
    named: tuple[tuple[str, torch.Tensor | None], ...] = (
        ("out_fetch_items", out_fetch_items),
        ("out_dst_slots", out_dst_slots),
        *((("out_evict_items", out_evict_items),) if want_evict else ()),
    )
    bufs, num_ops = _resolve_plan_buffers(
        default_cap=default_cap,
        device=resolved_dir.device,
        named_bufs=named,
        out_num_ops=out_num_ops,
    )
    fetch_items, dst_slots = bufs[0], bufs[1]
    evict_items = bufs[2] if want_evict else None

    if resolved_dir.policy == "ewma":
        slot_ids = _PLAN_FETCH_GUARD.call(
            checked_ids,
            *resolved_dir.directory_tensors(),
            resolved_dir.item_tier,
            resolved_dir._tier_ranges,
            fetch_items,
            dst_slots,
            evict_items,
            num_ops,
            resolved_dir.slot_base,
            off,
            cnt,
            promote,
            resolved_max,
            _DEFAULT_EWMA_DECAY if decay is None else decay,
            _DEFAULT_EWMA_HYSTERESIS if hysteresis is None else hysteresis,
            resolved_max_ops,
        )
    else:
        slot_ids = _S3_FETCH_GUARD.call(
            checked_ids,
            *resolved_dir.directory_tensors(),
            fetch_items,
            dst_slots,
            evict_items,
            num_ops,
            resolved_dir.slot_base,
            off,
            cnt,
            promote,
            resolved_max,
            resolved_max_ops,
        )
    return ExchangePlan(
        num_ops=num_ops,
        slot_ids=slot_ids,
        fetch_items=fetch_items,
        evict_items=evict_items,
        dst_slots=dst_slots,
        num_resident=resolved_dir.num_resident,
    )


def cache_plan_put_(
    item_ids: torch.Tensor,
    directory: SlotDirectory,
    *,
    item_offset: int = 0,
    item_count: int | None = None,
    admit: bool = True,
    out_src_indices: torch.Tensor | None = None,
    out_dst_slots: torch.Tensor | None = None,
    out_evict_items: torch.Tensor | None = None,
    out_num_ops: torch.Tensor | None = None,
) -> ExchangePlan:
    """Plan GPU-only S3-FIFO admissions, victims, and direct-D2H spills for newly produced items.

    Deduplicates valid ``item_ids`` within ``[item_offset, item_offset + item_count)`` using
    last-write-wins semantics and returns an :class:`ExchangePlan` ready to pass directly into
    :func:`cache_exchange_slabs_` alongside ``put_sources``.
    """
    resolved_dir = _require_directory(directory, operator="cache_plan_put_")
    if resolved_dir.policy != "s3_fifo":
        raise ValueError(f"cache_plan_put_ requires policy='s3_fifo', got {resolved_dir.policy!r}")
    checked_ids = require_strided(item_ids, name="item_ids")
    fake = is_symbolic_or_meta(
        (
            checked_ids,
            resolved_dir.item_to_slot,
            out_src_indices,
            out_dst_slots,
            out_evict_items,
            out_num_ops,
        ),
        device=resolved_dir.device,
    )
    off, cnt = validate_item_subrange(
        item_offset, item_count, num_items=resolved_dir.num_items, is_fake=fake
    )
    default_cap: int | torch.SymInt = (
        torch.sym_min(checked_ids.numel(), cnt) if fake else min(int(checked_ids.numel()), int(cnt))
    )
    (src_indices, dst_slots, evict_items), num_ops = _resolve_plan_buffers(
        default_cap=default_cap,
        device=resolved_dir.device,
        named_bufs=(
            ("out_src_indices", out_src_indices),
            ("out_dst_slots", out_dst_slots),
            ("out_evict_items", out_evict_items),
        ),
        out_num_ops=out_num_ops,
    )
    slot_ids = _S3_PUT_GUARD.call(
        checked_ids,
        *resolved_dir.directory_tensors(),
        src_indices,
        dst_slots,
        evict_items,
        num_ops,
        resolved_dir.slot_base,
        off,
        cnt,
        admit,
    )
    return ExchangePlan(
        num_ops=num_ops,
        slot_ids=slot_ids,
        evict_items=evict_items,
        src_indices=src_indices,
        dst_slots=dst_slots,
        num_resident=resolved_dir.num_resident,
    )


def cache_plan_waves_(
    requested_ids: torch.Tensor,
    directory: SlotDirectory,
    *,
    item_offset: int = 0,
    item_count: int | None = None,
    update_stats: bool = True,
    decay: float = _DEFAULT_EWMA_DECAY,
    out_fetch_items: torch.Tensor | None = None,
    out_num_ops: torch.Tensor | None = None,
) -> ExchangePlan:
    """Plan active offloaded misses on an EWMA ``SlotDirectory`` in one O(K) GPU launch.

    Clears stale persistent scratch mappings in-kernel before scanning ``requested_ids``,
    compacts unique active offloaded global IDs into ``plan.fetch_items``, and writes the
    count to ``plan.num_ops``.
    """
    resolved_dir = _require_directory(directory, operator="cache_plan_waves_")
    if resolved_dir.policy != "ewma":
        raise ValueError(f"cache_plan_waves_ requires policy='ewma', got {resolved_dir.policy!r}")
    checked_ids = require_strided(requested_ids, name="requested_ids")
    fake = is_symbolic_or_meta(
        (checked_ids, resolved_dir.item_to_slot, out_fetch_items, out_num_ops),
        device=resolved_dir.device,
    )
    off, cnt = validate_item_subrange(
        item_offset, item_count, num_items=resolved_dir.num_items, is_fake=fake
    )
    # Reject overlap with hidden directory storage (slot_to_item) not forwarded to the custom_op.
    resolved_dir._check_disjoint_from(
        ("out_fetch_items", out_fetch_items), ("out_num_ops", out_num_ops)
    )
    default_cap: int | torch.SymInt = (
        torch.sym_min(checked_ids.numel(), cnt) if fake else min(int(checked_ids.numel()), int(cnt))
    )
    (fetch_items,), num_ops = _resolve_plan_buffers(
        default_cap=default_cap,
        device=resolved_dir.device,
        named_bufs=(("out_fetch_items", out_fetch_items),),
        out_num_ops=out_num_ops,
    )
    ewma, ewma_state = resolved_dir._policy_tensors
    _PLAN_WAVES_GUARD.call(
        checked_ids,
        resolved_dir.item_to_slot,
        resolved_dir._scratch_items,
        ewma,
        ewma_state,
        resolved_dir.item_tier,
        fetch_items,
        num_ops,
        resolved_dir.num_resident,
        resolved_dir.slot_base,
        resolved_dir.num_tiers,
        off,
        cnt,
        update_stats,
        decay,
    )
    return ExchangePlan(
        num_ops=num_ops, fetch_items=fetch_items, num_resident=resolved_dir.num_resident
    )


def cache_build_wave_map_(
    plan: ExchangePlan,
    directory: SlotDirectory,
    wave: int,
    *,
    out: torch.Tensor | None = None,
    double_buffer: bool = False,
) -> torch.Tensor:
    """Build a wave-only ``int32[num_items]`` slot map for ``wave`` without touching slabs."""
    operator = "cache_build_wave_map_"
    if not isinstance(plan, ExchangePlan):
        raise TypeError(f"{operator} plan must be an ExchangePlan, got {type(plan).__name__}")
    if plan.fetch_items is None:
        raise ValueError(f"{operator} requires a plan with fetch_items (from cache_plan_waves_)")
    resolved_dir = _require_directory(directory, operator=operator)
    require_bool(double_buffer, name="double_buffer")
    resolved_wave = validate_int_in_range(wave, name="wave", minimum=0, maximum=INT64_MAX)
    if out is None:
        wave_to_slot = torch.empty(
            (resolved_dir.num_items,), dtype=torch.int32, device=resolved_dir.device
        )
    else:
        reject_autograd(out, operator=operator)
        fake = is_symbolic_or_meta((out, resolved_dir.item_to_slot), device=resolved_dir.device)
        wave_to_slot = validate_directory_tensor(
            out,
            name="out",
            device=resolved_dir.device,
            dtype=torch.int32,
            expected_shape=(resolved_dir.num_items,),
            check_mutable=not fake,
        )
        resolved_dir._check_disjoint_from(("out", wave_to_slot))
    _WAVE_MAP_GUARD.call(
        plan.fetch_items,
        plan.num_ops,
        wave_to_slot,
        resolved_dir.num_resident,
        resolved_dir.num_scratch,
        resolved_dir.slot_base,
        resolved_wave,
        double_buffer,
    )
    return wave_to_slot


def _dispatch_exchange_slabs(  # noqa: PLR0913 - shared HostMailbox exchange front-door helper
    slabs: Sequence[torch.Tensor],
    mailbox: HostMailbox,
    plan: ExchangePlan,
    *,
    operator: str,
    phase: int,
    put_sources: Sequence[torch.Tensor] | None = None,
    slot_offsets: Sequence[torch.Tensor | None] | None = None,
    slot_bytes: Sequence[int] | None = None,
    item_bytes: Sequence[torch.Tensor | None] | None = None,
    slot_start: int = 0,
    slice_start: int = 0,
    slice_len: int | None = None,
    tag: int = 0,
    flags: int = 0,
    timeout_ns: int | None = None,
) -> PendingExchange | None:
    if not isinstance(mailbox, HostMailbox):
        raise TypeError(f"{operator} mailbox must be a HostMailbox, got {type(mailbox).__name__}")
    if not isinstance(plan, ExchangePlan):
        raise TypeError(f"{operator} plan must be an ExchangePlan, got {type(plan).__name__}")

    slab_list = _require_sequence_arg(slabs, name="slabs", operator=operator)
    n_slabs = len(slab_list)
    put_list = (
        []
        if put_sources is None
        else _require_sequence_arg(put_sources, name="put_sources", operator=operator)
    )
    so_list = (
        [None] * n_slabs
        if slot_offsets is None
        else _require_sequence_arg(slot_offsets, name="slot_offsets", operator=operator)
    )
    sb_list: list[object] = (
        [0] * n_slabs
        if slot_bytes is None
        else [
            require_positive_aligned_bytes(v, name=f"slot_bytes[{i}]")
            for i, v in enumerate(
                _require_sequence_arg(slot_bytes, name="slot_bytes", operator=operator)
            )
        ]
    )
    ib_list = (
        [None] * n_slabs
        if item_bytes is None
        else _require_sequence_arg(item_bytes, name="item_bytes", operator=operator)
    )
    resolved_timeout = (
        mailbox.timeout_ns
        if timeout_ns is None
        else validate_int_in_range(timeout_ns, name="timeout_ns", minimum=0, maximum=INT64_MAX)
    )
    resolved_slot_start = validate_int_in_range(
        slot_start, name="slot_start", minimum=0, maximum=INT32_MAX
    )
    resolved_slice_start = validate_int_in_range(
        slice_start, name="slice_start", minimum=0, maximum=INT32_MAX
    )
    resolved_slice_len = (
        -1
        if slice_len is None
        else validate_int_in_range(slice_len, name="slice_len", minimum=0, maximum=INT32_MAX)
    )
    resolved_num_resident = (
        0
        if plan.num_resident is None
        else validate_int_in_range(
            plan.num_resident, name="num_resident", minimum=0, maximum=INT32_MAX
        )
    )

    _EXCHANGE_GUARD.call(
        slab_list,
        mailbox.ring_ptr,
        mailbox.state,
        mailbox.scratch_ptrs,
        put_list,
        so_list,
        sb_list,
        ib_list,
        plan.fetch_items,
        plan.evict_items,
        plan.dst_slots,
        plan.src_indices,
        plan.num_ops,
        mailbox.specs.num_slots,
        mailbox.specs.max_items,
        mailbox.specs.max_slabs,
        resolved_slot_start,
        resolved_slice_start,
        resolved_slice_len,
        validate_int_in_range(tag, name="tag", minimum=INT32_MIN, maximum=INT32_MAX),
        validate_int_in_range(flags, name="flags", minimum=INT32_MIN, maximum=INT32_MAX),
        resolved_timeout,
        resolved_num_resident,
        phase,
    )
    if phase != EXCHANGE_PHASE_SUBMIT:
        return None
    return PendingExchange(
        slabs=tuple(cast(list[torch.Tensor], slab_list)),
        mailbox=mailbox,
        plan=plan,
        put_sources=tuple(cast(list[torch.Tensor], put_list)),
        slot_offsets=None
        if slot_offsets is None
        else tuple(cast(list[torch.Tensor | None], so_list)),
        slot_bytes=None if slot_bytes is None else tuple(cast(list[int], sb_list)),
        item_bytes=None if item_bytes is None else tuple(cast(list[torch.Tensor | None], ib_list)),
        slot_start=cast(int, resolved_slot_start),
        slice_start=cast(int, resolved_slice_start),
        slice_len=None if slice_len is None else cast(int, resolved_slice_len),
        timeout_ns=None if timeout_ns is None else cast(int, resolved_timeout),
    )


def cache_exchange_slabs_(  # noqa: PLR0913 - public bidirectional HostMailbox exchange front door
    slabs: Sequence[torch.Tensor],
    mailbox: HostMailbox,
    plan: ExchangePlan,
    *,
    put_sources: Sequence[torch.Tensor] | None = None,
    slot_offsets: Sequence[torch.Tensor | None] | None = None,
    slot_bytes: Sequence[int] | None = None,
    item_bytes: Sequence[torch.Tensor | None] | None = None,
    slot_start: int = 0,
    slice_start: int = 0,
    slice_len: int | None = None,
    tag: int = 0,
    flags: int = 0,
    timeout_ns: int | None = None,
) -> None:
    """Bidirectional GPU<->Host byte-slab exchange over a caller-owned ``HostMailbox``.

    Executes an :class:`ExchangePlan` (returned by :func:`cache_plan_fetch_`,
    :func:`cache_plan_put_`, or :func:`cache_plan_waves_`, or constructed directly). Fast-paths
    ``count <= 0`` and VRAM-only puts with zero evictions entirely on GPU without waking the
    host worker, and resolves up to ``mailbox.specs.max_slabs`` slabs in a single doorbell RTT.
    When ``plan.num_resident`` is set, sets byte ``i`` in ``promoted_flags``
    (``uint8[max_items]``) to ``1`` for each fetched item landing in a resident slot
    ``< plan.num_resident``. Calling ``cache_exchange_slabs_`` on a host-backed plan while a
    prior :func:`cache_exchange_submit_` is still pending latches ``mailbox.status`` instead of
    corrupting the ring.
    """
    _dispatch_exchange_slabs(
        slabs,
        mailbox,
        plan,
        operator="cache_exchange_slabs_",
        phase=EXCHANGE_PHASE_SYNC,
        put_sources=put_sources,
        slot_offsets=slot_offsets,
        slot_bytes=slot_bytes,
        item_bytes=item_bytes,
        slot_start=slot_start,
        slice_start=slice_start,
        slice_len=slice_len,
        tag=tag,
        flags=flags,
        timeout_ns=timeout_ns,
    )


def cache_exchange_submit_(  # noqa: PLR0913 - public non-blocking HostMailbox submit front door
    slabs: Sequence[torch.Tensor],
    mailbox: HostMailbox,
    plan: ExchangePlan,
    *,
    put_sources: Sequence[torch.Tensor] | None = None,
    slot_offsets: Sequence[torch.Tensor | None] | None = None,
    slot_bytes: Sequence[int] | None = None,
    item_bytes: Sequence[torch.Tensor | None] | None = None,
    slot_start: int = 0,
    slice_start: int = 0,
    slice_len: int | None = None,
    tag: int = 0,
    flags: int = 0,
    timeout_ns: int | None = None,
) -> PendingExchange:
    """Submit a non-blocking single-chunk ``HostMailbox`` request on the caller's stream.

    Writes request descriptors, ``promoted_flags`` (when ``plan.num_resident`` is set), and
    rings the host doorbell (``req_seq``), then returns a :class:`PendingExchange` immediately
    without waiting for host ``ack_seq`` so GPU compute can overlap host RAM/NVMe preparation
    on one GPU stream. Call :func:`cache_exchange_complete_` on the same stream to poll
    ``ack_seq``, execute D2H/H2D slab copies, and signal ``done_seq``.

    Preconditions:
    - Single-chunk only: effective slice length must be ``<= mailbox.specs.max_items``.
    - Single-in-flight per ``HostMailbox`` for host-backed plans (``fetch_items`` or
      ``evict_items`` present with a non-empty slice): calling ``cache_exchange_submit_`` or
      ``cache_exchange_slabs_`` while a prior submission is still pending latches
      ``mailbox.status`` (poisoning the mailbox instead of deadlocking). Host-less VRAM-only
      ``put_sources`` plans skip the doorbell on submit and run the copy in complete.
    - ``plan``, ``slabs``, ``put_sources``, ``slot_offsets``, and ``item_bytes`` tensors must
      remain unmodified until :func:`cache_exchange_complete_` completes on the GPU stream.
    """
    pending = _dispatch_exchange_slabs(
        slabs,
        mailbox,
        plan,
        operator="cache_exchange_submit_",
        phase=EXCHANGE_PHASE_SUBMIT,
        put_sources=put_sources,
        slot_offsets=slot_offsets,
        slot_bytes=slot_bytes,
        item_bytes=item_bytes,
        slot_start=slot_start,
        slice_start=slice_start,
        slice_len=slice_len,
        tag=tag,
        flags=flags,
        timeout_ns=timeout_ns,
    )
    assert pending is not None
    return pending


def cache_exchange_complete_(
    pending: PendingExchange,
    *,
    timeout_ns: int | None = None,
) -> None:
    """Complete a :class:`PendingExchange` submitted by :func:`cache_exchange_submit_`.

    Polls ``ack_seq`` on the submitted ring slot (preserving timeout and poison-latch safety),
    executes D2H evictions/spills and H2D/put copies into ``pending.slabs``, and signals
    ``done_seq`` on the caller's stream. For host-backed plans, calling
    ``cache_exchange_complete_`` without a live prior submission (or twice on the same
    submission) latches ``mailbox.status`` cleanly; host-less VRAM-only ``put_sources`` plans
    execute the VRAM copy directly.
    """
    if not isinstance(pending, PendingExchange):
        raise TypeError(
            f"cache_exchange_complete_ pending must be a PendingExchange, "
            f"got {type(pending).__name__}"
        )
    _dispatch_exchange_slabs(
        pending.slabs,
        pending.mailbox,
        pending.plan,
        operator="cache_exchange_complete_",
        phase=EXCHANGE_PHASE_COMPLETE,
        put_sources=pending.put_sources,
        slot_offsets=pending.slot_offsets,
        slot_bytes=pending.slot_bytes,
        item_bytes=pending.item_bytes,
        slot_start=pending.slot_start,
        slice_start=pending.slice_start,
        slice_len=pending.slice_len,
        timeout_ns=pending.timeout_ns if timeout_ns is None else timeout_ns,
    )


__all__ = [
    "ExchangePlan",
    "PendingExchange",
    "cache_build_wave_map_",
    "cache_exchange_complete_",
    "cache_exchange_slabs_",
    "cache_exchange_submit_",
    "cache_plan_fetch_",
    "cache_plan_put_",
    "cache_plan_waves_",
]
