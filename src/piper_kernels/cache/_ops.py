"""PyTorch custom operators and boundary validation for ``piper_kernels.cache``."""

# Explicit custom-op schemas take flat tensor arguments required by torch.library.
# ruff: noqa: PLR0913, PLR0917

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import NoReturn

import torch

from piper_kernels._validation import INT64_MAX

from ._cache import SlotCache
from ._ewma import launch_ewma_fetch_plan, launch_ewma_rebalance_plan
from ._s3_fifo import launch_s3_fifo_fetch_plan, launch_s3_fifo_put_plan
from ._transport import UvaSlabTransfer, launch_uva_put, launch_uva_transfer_slabs
from ._validation import (
    INT32_MAX,
    ewma_state_len,
    is_fake_or_compiling,
    reject_autograd,
    require_bool,
    require_int_in_range,
    require_strided,
    require_supported_device,
    s3_fifo_state_len,
    validate_cache_storage_disjoint,
    validate_decay,
    validate_directory_tensor,
    validate_even_scratch,
    validate_hysteresis,
    validate_int_in_range,
    validate_slab_side,
    validate_slot_range_int32,
)
from ._waves import launch_plan_waves, launch_stage_wave_plan

_SUPPORTED_ID_DTYPES = (torch.int32, torch.int64)


@dataclass(frozen=True, slots=True)
class WavePlan:
    """GPU active-miss plan produced by :func:`cache_plan_waves_` for wave streaming."""

    miss_items: torch.Tensor
    num_misses: torch.Tensor


def _validate_tier_metadata(
    tier_table: torch.Tensor | None,
    tier_bytes: list[torch.Tensor | None] | None,
    *,
    n_slabs: int,
    device: torch.device,
    operator: str,
) -> tuple[torch.Tensor | None, ...]:
    if tier_bytes is None:
        if tier_table is not None:
            raise ValueError(f"{operator}: tier_bytes list is required when tier_table is set")
        return (None,) * n_slabs
    if len(tier_bytes) != n_slabs:
        raise ValueError(
            f"{operator}: tier_bytes length ({len(tier_bytes)}) must match slabs ({n_slabs})"
        )
    if tier_table is None:
        if any(tb is not None for tb in tier_bytes):
            raise ValueError(f"{operator}: tier_bytes requires tier_table")
        return (None,) * n_slabs
    tt = require_strided(tier_table, name="tier_table")
    if (
        tt.device != device
        or tt.dtype is not torch.int32
        or tt.ndim != 2
        or tt.shape[0] != 4
        or tt.shape[1] < 1
        or not tt.is_contiguous()
    ):
        raise ValueError(
            f"{operator}: tier_table must be contiguous int32 [4, num_tiers] on {device}"
        )
    num_tiers = tt.shape[1]
    out: list[torch.Tensor | None] = []
    for i, tb in enumerate(tier_bytes):
        if tb is None:
            out.append(None)
            continue
        validate_directory_tensor(
            tb,
            name=f"tier_bytes[{i}]",
            device=device,
            dtype=torch.int32,
            expected_shape=(num_tiers,),
            check_mutable=False,
        )
        out.append(tb)
    return tuple(out)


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


def _validate_id_tensor(
    ids: torch.Tensor, *, name: str, operator: str, device: torch.device
) -> torch.Tensor:
    checked = require_strided(ids, name=name)
    reject_autograd(checked, operator=operator)
    if checked.dtype not in _SUPPORTED_ID_DTYPES:
        raise ValueError(f"{name} must have dtype int32 or int64, got {checked.dtype}")
    if checked.device != device:
        raise ValueError(f"{name} must be on {device}, got {checked.device}")
    return checked


def _validate_slabs(
    *,
    operator: str,
    hosts: list[torch.Tensor],
    devices: list[torch.Tensor],
    host_offsets: list[torch.Tensor | None],
    dev_offsets: list[torch.Tensor | None],
    slot_bytes: list[int],
    tier_bytes: list[torch.Tensor | None] | None,
    tier_table: torch.Tensor | None,
    device: torch.device,
    num_dev_slots: int,
    host_mutable: bool,
    fake: bool,
    dir_specs: Sequence[tuple[str, torch.Tensor, torch.dtype, tuple[int, ...], bool]],
    extra_readonly: Sequence[tuple[str, torch.Tensor | None]] = (),
    sources: list[torch.Tensor] | None = None,
    num_put: int = 0,
) -> tuple[int, tuple[UvaSlabTransfer, ...], tuple[tuple[torch.Tensor, int], ...]]:
    n_slabs = len(hosts)
    resolved_tier_bytes = _validate_tier_metadata(
        tier_table, tier_bytes, n_slabs=n_slabs, device=device, operator=operator
    )
    specs: list[UvaSlabTransfer] = []
    src_specs: list[tuple[torch.Tensor, int]] = []
    n_host: int | None = None
    for i in range(n_slabs):
        raw_sb = slot_bytes[i]
        sb = raw_sb if isinstance(raw_sb, torch.SymInt) else (None if raw_sb <= 0 else raw_sb)
        h_t, ho_t, nh, hb, hs = validate_slab_side(
            hosts[i],
            host_offsets[i],
            name=f"hosts[{i}]",
            expected_device_type="cpu",
            expected_device=None,
            slot_bytes=sb,
            expected_slots=n_host,
            require_pinned=True,
            check_mutable=host_mutable,
            is_fake=fake,
        )
        d_t, do_t, _, db, ds = validate_slab_side(
            devices[i],
            dev_offsets[i],
            name=f"devices[{i}]",
            expected_device_type=device.type,
            expected_device=device,
            slot_bytes=hb,
            expected_slots=num_dev_slots,
            require_pinned=False,
            check_mutable=True,
            is_fake=fake,
        )
        if fake:
            torch._check(db == hb, lambda: f"{operator} slab slot_bytes mismatch")
        elif db != hb:
            raise ValueError(f"{operator} slab[{i}] slot_bytes mismatch: {hb} vs {db}")
        if ho_t is not None and ho_t.device != device:
            raise ValueError(f"{operator} host_offsets[{i}] must be on {device}")
        if do_t is not None and do_t.device != device:
            raise ValueError(f"{operator} dev_offsets[{i}] must be on {device}")
        if sources is not None:
            s_t, _, _, _, ss = validate_slab_side(
                sources[i],
                None,
                name=f"sources[{i}]",
                expected_device_type=device.type,
                expected_device=device,
                slot_bytes=hb,
                expected_slots=num_put,
                require_pinned=False,
                check_mutable=False,
                is_fake=fake,
            )
            src_specs.append((s_t, ss))
        if n_host is None:
            n_host = nh
        specs.append(UvaSlabTransfer(h_t, d_t, ho_t, do_t, hb, hs, ds, resolved_tier_bytes[i]))
    assert n_host is not None
    readonly: list[tuple[str, torch.Tensor | None]] = [
        *((f"host_offsets[{i}]", s.host_offsets) for i, s in enumerate(specs)),
        *((f"dev_offsets[{i}]", s.device_offsets) for i, s in enumerate(specs)),
        *((f"tier_bytes[{i}]", s.tier_bytes) for i, s in enumerate(specs)),
        ("tier_table", tier_table),
        *extra_readonly,
        *((f"sources[{i}]", s_t) for i, (s_t, _) in enumerate(src_specs)),
    ]
    validate_cache_storage_disjoint(
        directories=tuple((n, t) for n, t, _, _, _ in dir_specs),
        device_slabs=tuple(
            (f"devices[{i}]", s.device, s.device_offsets is not None) for i, s in enumerate(specs)
        ),
        offsets=tuple(readonly),
        host_slabs=tuple(
            (f"hosts[{i}]", s.host, s.host_offsets is not None) for i, s in enumerate(specs)
        ),
        check_host_slabs=host_mutable,
        is_fake=fake,
    )
    return n_host, tuple(specs), tuple(src_specs)


def _validate_cache_inputs(
    *,
    operator: str,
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
    policy_specs_fn: Callable[
        [int, int], tuple[tuple[str, torch.Tensor, torch.dtype, tuple[int, ...], bool], ...]
    ],
    slot_base: int,
    is_exclusive: bool,
    host_mutable: bool,
    check_target: bool,
    check_mutable_step: bool = True,
    extra_readonly: tuple[tuple[str, torch.Tensor | None], ...] = (),
    sources: list[torch.Tensor] | None = None,
    num_put: int = 0,
    tier_bytes: list[torch.Tensor | None] | None = None,
    tier_table: torch.Tensor | None = None,
) -> tuple[int, tuple[UvaSlabTransfer, ...], tuple[tuple[torch.Tensor, int], ...]]:
    n_slabs = len(hosts)
    if n_slabs < 1 or not (
        len(devices) == len(host_offsets) == len(dev_offsets) == len(slot_bytes) == n_slabs
    ):
        raise ValueError(f"{operator}: slab argument lists must be non-empty with equal length")
    if sources is not None and len(sources) != n_slabs:
        raise ValueError(
            f"{operator}: sources length ({len(sources)}) must match slabs ({n_slabs})"
        )

    device = item_to_slot.device
    num_items = item_to_slot.shape[0]
    num_resident = slot_to_item.shape[0]
    num_scratch = scratch_items.shape[0]
    policy_specs = policy_specs_fn(num_items, num_resident)

    all_t: tuple[torch.Tensor | None, ...] = (
        *hosts,
        *devices,
        *host_offsets,
        *dev_offsets,
        *(sources or ()),
        item_to_slot,
        item_to_host,
        slot_to_item,
        scratch_items,
        step,
        *(t for _, t, _, _, _ in policy_specs),
        *(t for _, t in extra_readonly),
        *(tier_bytes or ()),
        tier_table,
    )
    fake = is_fake_or_compiling(all_t)
    reject_autograd(*all_t, operator=operator)
    require_bool(is_exclusive, name="is_exclusive")

    if device.type not in ("cuda", "meta"):
        raise ValueError(f"{operator} requires a CUDA or ROCm GPU, got {device}")
    if check_target and device.type == "cuda":
        require_supported_device(device, operator=operator)

    validate_int_in_range(num_items, name="num_items", minimum=1, maximum=INT32_MAX)
    num_dev_slots = num_resident + num_scratch
    validate_slot_range_int32(slot_base, num_dev_slots)

    dir_specs = (
        ("item_to_slot", item_to_slot, torch.int32, (num_items,), True),
        ("item_to_host", item_to_host, torch.int32, (num_items,), is_exclusive),
        ("slot_to_item", slot_to_item, torch.int32, (num_resident,), True),
        ("scratch_items", scratch_items, torch.int32, (num_scratch,), True),
        ("step", step, torch.int64, (1,), check_mutable_step),
        *policy_specs,
    )
    for name, tensor, dtype, shape, mut in dir_specs:
        validate_directory_tensor(
            tensor, name=name, device=device, dtype=dtype, expected_shape=shape, check_mutable=mut
        )

    return _validate_slabs(
        operator=operator,
        hosts=hosts,
        devices=devices,
        host_offsets=host_offsets,
        dev_offsets=dev_offsets,
        slot_bytes=slot_bytes,
        tier_bytes=tier_bytes,
        tier_table=tier_table,
        device=device,
        num_dev_slots=num_dev_slots,
        host_mutable=host_mutable,
        fake=fake,
        dir_specs=dir_specs,
        extra_readonly=extra_readonly,
        sources=sources,
        num_put=num_put,
    )


def _ewma_policy_specs(
    ewma: torch.Tensor,
    hit_count: torch.Tensor,
    ewma_state: torch.Tensor,
    *,
    num_scratch: int,
    mutable: bool,
) -> Callable[[int, int], tuple[tuple[str, torch.Tensor, torch.dtype, tuple[int, ...], bool], ...]]:
    return lambda n_items, n_res: (
        ("ewma", ewma, torch.float32, (n_items,), mutable),
        ("hit_count", hit_count, torch.int64, (n_items,), mutable),
        ("ewma_state", ewma_state, torch.int64, (ewma_state_len(n_res, num_scratch),), mutable),
    )


def _s3_policy_specs(
    s3_state: torch.Tensor, s3_flags: torch.Tensor, s3_stamp: torch.Tensor
) -> Callable[[int, int], tuple[tuple[str, torch.Tensor, torch.dtype, tuple[int, ...], bool], ...]]:
    return lambda n_items, n_res: (
        ("s3_state", s3_state, torch.int32, (s3_fifo_state_len(n_items, n_res),), True),
        ("s3_flags", s3_flags, torch.uint8, (n_items,), True),
        ("s3_stamp", s3_stamp, torch.int64, (n_res,), True),
    )


def _transfer_slabs(
    slabs: tuple[UvaSlabTransfer, ...],
    copy_h: torch.Tensor,
    copy_v: torch.Tensor,
    copy_swap: torch.Tensor | None,
    num_copies: torch.Tensor,
    max_copies: int,
    is_exclusive: bool,
    *,
    copy_tier_ids: torch.Tensor | None = None,
    use_pdl: bool = False,
) -> None:
    launch_uva_transfer_slabs(
        slabs,
        copy_host_ids=copy_h,
        copy_dev_slots=copy_v,
        copy_is_swap=copy_swap,
        num_copies=num_copies,
        max_copies=max_copies,
        allow_swap=is_exclusive,
        copy_tier_ids=copy_tier_ids,
        use_pdl=use_pdl,
    )


def _validate_ewma_fetch_args(
    requested_ids: torch.Tensor,
    device: torch.device,
    promote: bool,
    max_promote: int,
    decay: float,
    hysteresis: float,
) -> None:
    _validate_id_tensor(requested_ids, name="requested_ids", operator="cache_fetch_", device=device)
    require_bool(promote, name="promote")
    validate_int_in_range(max_promote, name="max_promote", minimum=-1)
    validate_decay(decay)
    validate_hysteresis(hysteresis)


@torch.library.custom_op(
    "piper_kernels::cache_ewma_fetch_",
    mutates_args=(
        "hosts",
        "devices",
        "item_to_slot",
        "item_to_host",
        "slot_to_item",
        "scratch_items",
        "ewma",
        "hit_count",
        "step",
        "ewma_state",
    ),
)
def _cache_ewma_fetch_op(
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
    ewma: torch.Tensor,
    hit_count: torch.Tensor,
    step: torch.Tensor,
    ewma_state: torch.Tensor,
    slot_base: int,
    promote: bool,
    max_promote: int,
    decay: float,
    hysteresis: float,
    is_exclusive: bool,
    tier_bytes: list[torch.Tensor | None] | None = None,
    tier_table: torch.Tensor | None = None,
) -> torch.Tensor:
    _validate_ewma_fetch_args(
        requested_ids, item_to_slot.device, promote, max_promote, decay, hysteresis
    )
    n_host, slabs, _ = _validate_cache_inputs(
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
        policy_specs_fn=_ewma_policy_specs(
            ewma, hit_count, ewma_state, num_scratch=scratch_items.shape[0], mutable=True
        ),
        slot_base=slot_base,
        is_exclusive=is_exclusive,
        host_mutable=is_exclusive,
        check_target=not is_fake_or_compiling((requested_ids, item_to_slot)),
        extra_readonly=(("requested_ids", requested_ids),),
        tier_bytes=tier_bytes,
        tier_table=tier_table,
    )
    if item_to_slot.device.type == "meta":
        return torch.empty(requested_ids.shape, dtype=torch.int32, device=item_to_slot.device)

    req_contig = requested_ids.contiguous()
    eff_max = requested_ids.numel() if max_promote < 0 else max_promote
    copy_h, copy_v, copy_swap, copy_tier, num_copies, out_flat, max_copies = launch_ewma_fetch_plan(
        requested_ids_flat=req_contig.view(-1),
        item_to_slot=item_to_slot,
        item_to_host=item_to_host,
        slot_to_item=slot_to_item,
        scratch_items=scratch_items,
        ewma=ewma,
        hit_count=hit_count,
        step=step,
        ewma_state=ewma_state,
        num_host_slots=n_host,
        slot_base=slot_base,
        promote=promote,
        max_promote=eff_max,
        decay=decay,
        hysteresis=hysteresis,
        is_exclusive=is_exclusive,
        tier_table=tier_table,
        use_pdl=True,
    )
    _transfer_slabs(
        slabs,
        copy_h,
        copy_v,
        copy_swap,
        num_copies,
        max_copies,
        is_exclusive,
        copy_tier_ids=copy_tier,
        use_pdl=True,
    )
    return out_flat.view(requested_ids.shape)


@_cache_ewma_fetch_op.register_fake
def _cache_ewma_fetch_fake(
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
    ewma: torch.Tensor,
    hit_count: torch.Tensor,
    step: torch.Tensor,
    ewma_state: torch.Tensor,
    slot_base: int,
    promote: bool,
    max_promote: int,
    decay: float,
    hysteresis: float,
    is_exclusive: bool,
    tier_bytes: list[torch.Tensor | None] | None = None,
    tier_table: torch.Tensor | None = None,
) -> torch.Tensor:
    _validate_ewma_fetch_args(
        requested_ids, item_to_slot.device, promote, max_promote, decay, hysteresis
    )
    _validate_cache_inputs(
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
        policy_specs_fn=_ewma_policy_specs(
            ewma, hit_count, ewma_state, num_scratch=scratch_items.shape[0], mutable=True
        ),
        slot_base=slot_base,
        is_exclusive=is_exclusive,
        host_mutable=is_exclusive,
        check_target=False,
        tier_bytes=tier_bytes,
        tier_table=tier_table,
    )
    return torch.empty(requested_ids.shape, dtype=torch.int32, device=item_to_slot.device)


@torch.library.custom_op(
    "piper_kernels::cache_ewma_rebalance_",
    mutates_args=(
        "hosts",
        "devices",
        "item_to_slot",
        "item_to_host",
        "slot_to_item",
        "scratch_items",
    ),
)
def _cache_ewma_rebalance_op(
    hosts: list[torch.Tensor],
    devices: list[torch.Tensor],
    host_offsets: list[torch.Tensor | None],
    dev_offsets: list[torch.Tensor | None],
    slot_bytes: list[int],
    item_to_slot: torch.Tensor,
    item_to_host: torch.Tensor,
    slot_to_item: torch.Tensor,
    scratch_items: torch.Tensor,
    ewma: torch.Tensor,
    hit_count: torch.Tensor,
    step: torch.Tensor,
    ewma_state: torch.Tensor,
    slot_base: int,
    max_swaps: int,
    hysteresis: float,
    is_exclusive: bool,
    tier_bytes: list[torch.Tensor | None] | None = None,
    tier_table: torch.Tensor | None = None,
) -> None:
    validate_int_in_range(max_swaps, name="max_swaps", minimum=-1)
    validate_hysteresis(hysteresis)
    n_host, slabs, _ = _validate_cache_inputs(
        operator="cache_rebalance_",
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
        policy_specs_fn=_ewma_policy_specs(
            ewma, hit_count, ewma_state, num_scratch=scratch_items.shape[0], mutable=False
        ),
        slot_base=slot_base,
        is_exclusive=is_exclusive,
        host_mutable=is_exclusive,
        check_target=not is_fake_or_compiling((item_to_slot,)),
        check_mutable_step=False,
        tier_bytes=tier_bytes,
        tier_table=tier_table,
    )
    if item_to_slot.device.type == "meta":
        return

    eff_max = int(slot_to_item.shape[0]) if max_swaps < 0 else max_swaps
    copy_h, copy_v, copy_swap, copy_tier, num_copies, max_copies = launch_ewma_rebalance_plan(
        item_to_slot=item_to_slot,
        item_to_host=item_to_host,
        slot_to_item=slot_to_item,
        scratch_items=scratch_items,
        ewma=ewma,
        num_host_slots=n_host,
        slot_base=slot_base,
        max_swaps=eff_max,
        hysteresis=hysteresis,
        is_exclusive=is_exclusive,
        tier_table=tier_table,
        use_pdl=True,
    )
    _transfer_slabs(
        slabs,
        copy_h,
        copy_v,
        copy_swap,
        num_copies,
        max_copies,
        is_exclusive,
        copy_tier_ids=copy_tier,
        use_pdl=True,
    )


@_cache_ewma_rebalance_op.register_fake
def _cache_ewma_rebalance_fake(
    hosts: list[torch.Tensor],
    devices: list[torch.Tensor],
    host_offsets: list[torch.Tensor | None],
    dev_offsets: list[torch.Tensor | None],
    slot_bytes: list[int],
    item_to_slot: torch.Tensor,
    item_to_host: torch.Tensor,
    slot_to_item: torch.Tensor,
    scratch_items: torch.Tensor,
    ewma: torch.Tensor,
    hit_count: torch.Tensor,
    step: torch.Tensor,
    ewma_state: torch.Tensor,
    slot_base: int,
    max_swaps: int,
    hysteresis: float,
    is_exclusive: bool,
    tier_bytes: list[torch.Tensor | None] | None = None,
    tier_table: torch.Tensor | None = None,
) -> None:
    validate_int_in_range(max_swaps, name="max_swaps", minimum=-1)
    validate_hysteresis(hysteresis)
    _validate_cache_inputs(
        operator="cache_rebalance_",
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
        policy_specs_fn=_ewma_policy_specs(
            ewma, hit_count, ewma_state, num_scratch=scratch_items.shape[0], mutable=False
        ),
        slot_base=slot_base,
        is_exclusive=is_exclusive,
        host_mutable=is_exclusive,
        check_target=False,
        check_mutable_step=False,
        tier_bytes=tier_bytes,
        tier_table=tier_table,
    )


@torch.library.custom_op(
    "piper_kernels::cache_s3_fifo_fetch_",
    mutates_args=(
        "hosts",
        "devices",
        "item_to_slot",
        "item_to_host",
        "slot_to_item",
        "scratch_items",
        "step",
        "s3_state",
        "s3_flags",
        "s3_stamp",
    ),
)
def _cache_s3_fifo_fetch_op(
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
    is_exclusive: bool,
) -> torch.Tensor:
    _validate_id_tensor(
        requested_ids, name="requested_ids", operator="cache_fetch_", device=item_to_slot.device
    )
    require_bool(promote, name="promote")
    validate_int_in_range(max_promote, name="max_promote", minimum=-1)
    n_host, slabs, _ = _validate_cache_inputs(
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
        policy_specs_fn=_s3_policy_specs(s3_state, s3_flags, s3_stamp),
        slot_base=slot_base,
        is_exclusive=is_exclusive,
        host_mutable=is_exclusive,
        check_target=not is_fake_or_compiling((requested_ids, item_to_slot)),
        extra_readonly=(("requested_ids", requested_ids),),
    )
    if item_to_slot.device.type == "meta":
        return torch.empty(requested_ids.shape, dtype=torch.int32, device=item_to_slot.device)

    req_contig = requested_ids.contiguous()
    eff_max = requested_ids.numel() if max_promote < 0 else max_promote
    copy_h, copy_v, copy_swap, num_copies, out_flat, max_copies = launch_s3_fifo_fetch_plan(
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
        is_exclusive=is_exclusive,
        use_pdl=True,
    )
    _transfer_slabs(
        slabs, copy_h, copy_v, copy_swap, num_copies, max_copies, is_exclusive, use_pdl=True
    )
    return out_flat.view(requested_ids.shape)


@_cache_s3_fifo_fetch_op.register_fake
def _cache_s3_fifo_fetch_fake(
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
    is_exclusive: bool,
) -> torch.Tensor:
    _validate_id_tensor(
        requested_ids, name="requested_ids", operator="cache_fetch_", device=item_to_slot.device
    )
    require_bool(promote, name="promote")
    validate_int_in_range(max_promote, name="max_promote", minimum=-1)
    _validate_cache_inputs(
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
        policy_specs_fn=_s3_policy_specs(s3_state, s3_flags, s3_stamp),
        slot_base=slot_base,
        is_exclusive=is_exclusive,
        host_mutable=is_exclusive,
        check_target=False,
    )
    return torch.empty(requested_ids.shape, dtype=torch.int32, device=item_to_slot.device)


@torch.library.custom_op(
    "piper_kernels::cache_s3_fifo_put_",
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
def _cache_s3_fifo_put_op(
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
    _validate_id_tensor(
        item_ids, name="item_ids", operator="cache_put_", device=item_to_slot.device
    )
    require_bool(admit, name="admit")
    n_host, slabs, src_specs = _validate_cache_inputs(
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
        policy_specs_fn=_s3_policy_specs(s3_state, s3_flags, s3_stamp),
        slot_base=slot_base,
        is_exclusive=False,
        host_mutable=True,
        check_target=not is_fake_or_compiling((item_ids, item_to_slot)),
        extra_readonly=(("item_ids", item_ids),),
        sources=sources,
        num_put=item_ids.numel(),
    )
    if item_to_slot.device.type == "meta":
        return torch.empty(item_ids.shape, dtype=torch.int32, device=item_to_slot.device)

    ids_contig = item_ids.contiguous()
    copy_src, copy_h, copy_v, num_copies, out_flat, max_copies = launch_s3_fifo_put_plan(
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
        launch_uva_put(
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


@_cache_s3_fifo_put_op.register_fake
def _cache_s3_fifo_put_fake(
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
    _validate_id_tensor(
        item_ids, name="item_ids", operator="cache_put_", device=item_to_slot.device
    )
    require_bool(admit, name="admit")
    _validate_cache_inputs(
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
        policy_specs_fn=_s3_policy_specs(s3_state, s3_flags, s3_stamp),
        slot_base=slot_base,
        is_exclusive=False,
        host_mutable=True,
        check_target=False,
        sources=sources,
        num_put=item_ids.numel(),
    )
    return torch.empty(item_ids.shape, dtype=torch.int32, device=item_to_slot.device)


def _validate_stage_wave_inputs(
    *,
    miss_items: torch.Tensor,
    num_misses: torch.Tensor,
    hosts: list[torch.Tensor],
    devices: list[torch.Tensor],
    host_offsets: list[torch.Tensor | None],
    dev_offsets: list[torch.Tensor | None],
    slot_bytes: list[int],
    tier_bytes: list[torch.Tensor | None] | None,
    item_to_slot: torch.Tensor,
    item_to_host: torch.Tensor,
    scratch_items: torch.Tensor,
    wave_to_slot: torch.Tensor,
    tier_table: torch.Tensor | None,
    num_resident: int,
    slot_base: int,
    wave: int,
    double_buffer: bool,
    check_target: bool,
) -> tuple[int, tuple[UvaSlabTransfer, ...]]:
    operator = "cache_stage_wave_"
    require_bool(double_buffer, name="double_buffer")
    n_slabs = len(hosts)
    if n_slabs < 1 or not (
        len(devices) == len(host_offsets) == len(dev_offsets) == len(slot_bytes) == n_slabs
    ):
        raise ValueError(f"{operator}: slab argument lists must be non-empty with equal length")

    device = item_to_slot.device
    all_t: tuple[torch.Tensor | None, ...] = (
        miss_items,
        num_misses,
        *hosts,
        *devices,
        *host_offsets,
        *dev_offsets,
        *(tier_bytes or ()),
        item_to_slot,
        item_to_host,
        scratch_items,
        wave_to_slot,
        tier_table,
    )
    fake = is_fake_or_compiling(all_t)
    reject_autograd(*all_t, operator=operator)
    if device.type not in ("cuda", "meta"):
        raise ValueError(f"{operator} requires a CUDA or ROCm GPU, got {device}")
    if check_target and device.type == "cuda":
        require_supported_device(device, operator=operator)

    num_items = item_to_slot.shape[0]
    num_scratch = scratch_items.shape[0]
    validate_int_in_range(num_items, name="num_items", minimum=1, maximum=INT32_MAX)
    validate_int_in_range(num_resident, name="num_resident", minimum=0, maximum=INT32_MAX)
    validate_int_in_range(num_scratch, name="num_scratch", minimum=1, maximum=INT32_MAX)
    if double_buffer:
        validate_even_scratch(num_scratch, operator=operator)
    validate_int_in_range(wave, name="wave", minimum=0, maximum=INT64_MAX)
    num_dev_slots = num_resident + num_scratch
    validate_slot_range_int32(slot_base, num_dev_slots)

    dir_specs = (
        ("item_to_slot", item_to_slot, torch.int32, (num_items,), True),
        ("item_to_host", item_to_host, torch.int32, (num_items,), False),
        ("scratch_items", scratch_items, torch.int32, (num_scratch,), True),
        ("wave_to_slot", wave_to_slot, torch.int32, (num_items,), True),
    )
    for name, tensor, dtype, shape, mut in dir_specs:
        validate_directory_tensor(
            tensor, name=name, device=device, dtype=dtype, expected_shape=shape, check_mutable=mut
        )
    if miss_items.ndim != 1:
        raise ValueError(f"miss_items must be 1-D int32, got shape {tuple(miss_items.shape)}")
    miss_cap = miss_items.shape[0]
    validate_int_in_range(miss_cap, name="miss_items.shape[0]", minimum=0, maximum=INT32_MAX)
    validate_directory_tensor(
        miss_items,
        name="miss_items",
        device=device,
        dtype=torch.int32,
        expected_shape=(miss_cap,),
        check_mutable=False,
    )
    validate_directory_tensor(
        num_misses,
        name="num_misses",
        device=device,
        dtype=torch.int32,
        expected_shape=(1,),
        check_mutable=False,
    )
    n_host, specs, _ = _validate_slabs(
        operator=operator,
        hosts=hosts,
        devices=devices,
        host_offsets=host_offsets,
        dev_offsets=dev_offsets,
        slot_bytes=slot_bytes,
        tier_bytes=tier_bytes,
        tier_table=tier_table,
        device=device,
        num_dev_slots=num_dev_slots,
        host_mutable=False,
        fake=fake,
        dir_specs=dir_specs,
        extra_readonly=(("miss_items", miss_items), ("num_misses", num_misses)),
    )
    return n_host, specs


@torch.library.custom_op(
    "piper_kernels::cache_stage_wave_",
    mutates_args=("devices", "item_to_slot", "scratch_items", "wave_to_slot"),
)
def _cache_stage_wave_op(
    miss_items: torch.Tensor,
    num_misses: torch.Tensor,
    hosts: list[torch.Tensor],
    devices: list[torch.Tensor],
    host_offsets: list[torch.Tensor | None],
    dev_offsets: list[torch.Tensor | None],
    slot_bytes: list[int],
    item_to_slot: torch.Tensor,
    item_to_host: torch.Tensor,
    scratch_items: torch.Tensor,
    wave_to_slot: torch.Tensor,
    num_resident: int,
    slot_base: int,
    wave: int,
    tier_bytes: list[torch.Tensor | None] | None = None,
    tier_table: torch.Tensor | None = None,
    double_buffer: bool = False,
) -> None:
    n_host, slabs = _validate_stage_wave_inputs(
        miss_items=miss_items,
        num_misses=num_misses,
        hosts=hosts,
        devices=devices,
        host_offsets=host_offsets,
        dev_offsets=dev_offsets,
        slot_bytes=slot_bytes,
        tier_bytes=tier_bytes,
        item_to_slot=item_to_slot,
        item_to_host=item_to_host,
        scratch_items=scratch_items,
        wave_to_slot=wave_to_slot,
        tier_table=tier_table,
        num_resident=num_resident,
        slot_base=slot_base,
        wave=wave,
        double_buffer=double_buffer,
        check_target=not is_fake_or_compiling((miss_items, item_to_slot, wave_to_slot)),
    )
    if item_to_slot.device.type == "meta":
        return

    copy_h, copy_v, copy_tier, num_copies, max_copies = launch_stage_wave_plan(
        miss_items=miss_items,
        num_misses=num_misses,
        item_to_slot=item_to_slot,
        item_to_host=item_to_host,
        scratch_items=scratch_items,
        tier_table=tier_table,
        wave_to_slot=wave_to_slot,
        num_resident=num_resident,
        num_host_slots=n_host,
        slot_base=slot_base,
        wave=wave,
        double_buffer=double_buffer,
    )
    _transfer_slabs(
        slabs,
        copy_h,
        copy_v,
        None,
        num_copies,
        max_copies,
        is_exclusive=False,
        copy_tier_ids=copy_tier,
    )


@_cache_stage_wave_op.register_fake
def _cache_stage_wave_fake(
    miss_items: torch.Tensor,
    num_misses: torch.Tensor,
    hosts: list[torch.Tensor],
    devices: list[torch.Tensor],
    host_offsets: list[torch.Tensor | None],
    dev_offsets: list[torch.Tensor | None],
    slot_bytes: list[int],
    item_to_slot: torch.Tensor,
    item_to_host: torch.Tensor,
    scratch_items: torch.Tensor,
    wave_to_slot: torch.Tensor,
    num_resident: int,
    slot_base: int,
    wave: int,
    tier_bytes: list[torch.Tensor | None] | None = None,
    tier_table: torch.Tensor | None = None,
    double_buffer: bool = False,
) -> None:
    _validate_stage_wave_inputs(
        miss_items=miss_items,
        num_misses=num_misses,
        hosts=hosts,
        devices=devices,
        host_offsets=host_offsets,
        dev_offsets=dev_offsets,
        slot_bytes=slot_bytes,
        tier_bytes=tier_bytes,
        item_to_slot=item_to_slot,
        item_to_host=item_to_host,
        scratch_items=scratch_items,
        wave_to_slot=wave_to_slot,
        tier_table=tier_table,
        num_resident=num_resident,
        slot_base=slot_base,
        wave=wave,
        double_buffer=double_buffer,
        check_target=False,
    )


def _validate_plan_waves_inputs(
    *,
    requested_ids: torch.Tensor,
    item_to_slot: torch.Tensor,
    item_to_host: torch.Tensor,
    ewma: torch.Tensor,
    hit_count: torch.Tensor,
    step: torch.Tensor,
    ewma_state: torch.Tensor,
    num_resident: int,
    num_scratch: int,
    num_host_slots: int,
    slot_base: int,
    update_stats: bool,
    decay: float,
    check_target: bool,
) -> tuple[torch.Tensor, float]:
    operator = "cache_plan_waves_"
    require_bool(update_stats, name="update_stats")
    resolved_decay = validate_decay(decay)
    device = item_to_slot.device
    all_t: tuple[torch.Tensor, ...] = (
        requested_ids,
        item_to_slot,
        item_to_host,
        ewma,
        hit_count,
        step,
        ewma_state,
    )
    fake = is_fake_or_compiling(all_t)
    reject_autograd(*all_t, operator=operator)
    if device.type not in ("cuda", "meta"):
        raise ValueError(f"{operator} requires a CUDA or ROCm GPU, got {device}")
    if check_target and device.type == "cuda":
        require_supported_device(device, operator=operator)
    req = _validate_id_tensor(requested_ids, name="requested_ids", operator=operator, device=device)

    num_items = item_to_slot.shape[0]
    validate_int_in_range(num_items, name="num_items", minimum=1, maximum=INT32_MAX)
    validate_int_in_range(num_resident, name="num_resident", minimum=0, maximum=INT32_MAX)
    validate_int_in_range(num_scratch, name="num_scratch", minimum=0, maximum=INT32_MAX)
    validate_int_in_range(num_host_slots, name="num_host_slots", minimum=0, maximum=INT32_MAX)
    validate_slot_range_int32(slot_base, num_resident + num_scratch)

    for name, tensor in (("item_to_slot", item_to_slot), ("item_to_host", item_to_host)):
        validate_directory_tensor(
            tensor,
            name=name,
            device=device,
            dtype=torch.int32,
            expected_shape=(num_items,),
            check_mutable=False,
        )
    state_len = ewma_state_len(num_resident, num_scratch)
    mut = update_stats and not fake
    for name, tensor, dtype, shape in (
        ("ewma", ewma, torch.float32, (num_items,)),
        ("hit_count", hit_count, torch.int64, (num_items,)),
        ("step", step, torch.int64, (1,)),
        ("ewma_state", ewma_state, torch.int64, (state_len,)),
    ):
        validate_directory_tensor(
            tensor,
            name=name,
            device=device,
            dtype=dtype,
            expected_shape=shape,
            check_mutable=mut,
        )
    if update_stats:
        validate_cache_storage_disjoint(
            directories=(
                ("ewma", ewma),
                ("hit_count", hit_count),
                ("step", step),
                ("ewma_state", ewma_state),
            ),
            device_slabs=(),
            offsets=(
                ("item_to_slot", item_to_slot),
                ("item_to_host", item_to_host),
                ("requested_ids", req),
            ),
            is_fake=fake,
        )
    return req, resolved_decay


@torch.library.custom_op(
    "piper_kernels::cache_plan_waves_",
    mutates_args=("ewma", "hit_count", "step", "ewma_state"),
)
def _cache_plan_waves_op(
    requested_ids: torch.Tensor,
    item_to_slot: torch.Tensor,
    item_to_host: torch.Tensor,
    ewma: torch.Tensor,
    hit_count: torch.Tensor,
    step: torch.Tensor,
    ewma_state: torch.Tensor,
    num_resident: int,
    num_scratch: int,
    num_host_slots: int,
    slot_base: int,
    update_stats: bool,
    decay: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    req, resolved_decay = _validate_plan_waves_inputs(
        requested_ids=requested_ids,
        item_to_slot=item_to_slot,
        item_to_host=item_to_host,
        ewma=ewma,
        hit_count=hit_count,
        step=step,
        ewma_state=ewma_state,
        num_resident=num_resident,
        num_scratch=num_scratch,
        num_host_slots=num_host_slots,
        slot_base=slot_base,
        update_stats=update_stats,
        decay=decay,
        check_target=not is_fake_or_compiling((requested_ids, item_to_slot)),
    )
    device = item_to_slot.device
    num_items = item_to_slot.shape[0]
    if device.type == "meta":
        miss_cap = torch.sym_min(req.numel(), num_items)
        return (
            torch.empty((miss_cap,), dtype=torch.int32, device=device),
            torch.empty((1,), dtype=torch.int32, device=device),
        )

    req_contig = req.contiguous()
    return launch_plan_waves(
        requested_ids_flat=req_contig.view(-1),
        item_to_slot=item_to_slot,
        item_to_host=item_to_host,
        ewma=ewma,
        hit_count=hit_count,
        step=step,
        ewma_state=ewma_state,
        num_resident=num_resident,
        num_scratch=num_scratch,
        num_host_slots=num_host_slots,
        slot_base=slot_base,
        update_stats=update_stats,
        decay=resolved_decay,
    )


@_cache_plan_waves_op.register_fake
def _cache_plan_waves_fake(
    requested_ids: torch.Tensor,
    item_to_slot: torch.Tensor,
    item_to_host: torch.Tensor,
    ewma: torch.Tensor,
    hit_count: torch.Tensor,
    step: torch.Tensor,
    ewma_state: torch.Tensor,
    num_resident: int,
    num_scratch: int,
    num_host_slots: int,
    slot_base: int,
    update_stats: bool,
    decay: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    req, _ = _validate_plan_waves_inputs(
        requested_ids=requested_ids,
        item_to_slot=item_to_slot,
        item_to_host=item_to_host,
        ewma=ewma,
        hit_count=hit_count,
        step=step,
        ewma_state=ewma_state,
        num_resident=num_resident,
        num_scratch=num_scratch,
        num_host_slots=num_host_slots,
        slot_base=slot_base,
        update_stats=update_stats,
        decay=decay,
        check_target=False,
    )
    device = item_to_slot.device
    miss_cap = torch.sym_min(req.numel(), item_to_slot.shape[0])
    return (
        torch.empty((miss_cap,), dtype=torch.int32, device=device),
        torch.empty((1,), dtype=torch.int32, device=device),
    )


for _op_name, _op_default, _pub_name in (
    (
        "piper_kernels::cache_ewma_fetch_",
        torch.ops.piper_kernels.cache_ewma_fetch_.default,
        "cache_fetch_",
    ),
    (
        "piper_kernels::cache_ewma_rebalance_",
        torch.ops.piper_kernels.cache_ewma_rebalance_.default,
        "cache_rebalance_",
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
        "piper_kernels::cache_stage_wave_",
        torch.ops.piper_kernels.cache_stage_wave_.default,
        "cache_stage_wave_",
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
    list[torch.Tensor | None] | None,
]:
    tier_bytes: list[torch.Tensor | None] | None = (
        [s._tier_bytes_gpu for s in cache.slabs] if cache._tier_table is not None else None
    )
    return (
        [s.host for s in cache.slabs],
        [s.device for s in cache.slabs],
        [s.host_offsets for s in cache.slabs],
        [s.device_offsets for s in cache.slabs],
        [s.resolved_slot_bytes for s in cache.slabs],
        tier_bytes,
    )


def cache_fetch_(
    requested_ids: torch.Tensor,
    cache: SlotCache,
    *,
    promote: bool = True,
    max_promote: int | None = None,
    decay: float = 0.99,
    hysteresis: float = 1.05,
) -> torch.Tensor:
    """Resolve ``requested_ids`` into device slots, pulling misses from pinned host RAM on GPU.

    ``decay`` and ``hysteresis`` apply when ``cache.policy == 'ewma'`` and are ignored for
    ``policy == 's3_fifo'``.
    """
    if not isinstance(cache, SlotCache):
        raise TypeError(f"cache_fetch_ cache must be a SlotCache, got {type(cache).__name__}")
    resolved_max = (
        -1
        if max_promote is None
        else require_int_in_range(max_promote, name="max_promote", minimum=0, maximum=INT64_MAX)
    )
    hosts, devices, host_offs, dev_offs, sbytes, tbytes = _slab_lists(cache)
    if cache.policy == "s3_fifo":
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
            cache.mode == "exclusive",
        )
    return torch.ops.piper_kernels.cache_ewma_fetch_.default(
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
        validate_decay(decay),
        validate_hysteresis(hysteresis),
        cache.mode == "exclusive",
        tbytes,
        cache._tier_table,
    )


def cache_put_(
    item_ids: torch.Tensor,
    cache: SlotCache,
    sources: Sequence[torch.Tensor],
    *,
    admit: bool = True,
) -> torch.Tensor:
    """Commit newly produced GPU slab rows into an ``inclusive`` ``s3_fifo`` cache.

    In a single GPU pass per slab, copies ``sources[s][i]`` into pinned host RAM (backing store)
    and, when ``admit=True`` (or ``item_ids[i]`` is already resident), into its VRAM slot.
    Invalid/negative ``item_ids`` entries are GPU-side no-ops returning ``-1``.
    """
    if not isinstance(cache, SlotCache):
        raise TypeError(f"cache_put_ cache must be a SlotCache, got {type(cache).__name__}")
    if cache.mode != "inclusive":
        raise ValueError(f"cache_put_ requires mode='inclusive', got {cache.mode!r}")
    if cache.policy != "s3_fifo":
        raise ValueError(f"cache_put_ requires policy='s3_fifo', got {cache.policy!r}")
    if isinstance(sources, (torch.Tensor, str, bytes)) or not isinstance(sources, Sequence):
        raise TypeError(
            "cache_put_ sources must be a sequence of GPU uint8 tensors matching cache.slabs"
        )
    hosts, devices, host_offs, dev_offs, sbytes, _ = _slab_lists(cache)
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


def cache_rebalance_(
    cache: SlotCache,
    *,
    max_swaps: int | None = None,
    hysteresis: float = 1.0,
) -> None:
    """Rebalance resident slots on GPU by swapping hot host items with coldest device victims."""
    if not isinstance(cache, SlotCache):
        raise TypeError(f"cache_rebalance_ cache must be a SlotCache, got {type(cache).__name__}")
    if cache.policy != "ewma":
        raise ValueError(f"cache_rebalance_ requires policy='ewma', got {cache.policy!r}")
    resolved_max = (
        -1
        if max_swaps is None
        else require_int_in_range(max_swaps, name="max_swaps", minimum=0, maximum=INT64_MAX)
    )
    hosts, devices, host_offs, dev_offs, sbytes, tbytes = _slab_lists(cache)
    torch.ops.piper_kernels.cache_ewma_rebalance_.default(
        hosts,
        devices,
        host_offs,
        dev_offs,
        sbytes,
        *cache.directory_tensors(),
        cache.slot_base,
        resolved_max,
        validate_hysteresis(hysteresis),
        cache.mode == "exclusive",
        tbytes,
        cache._tier_table,
    )


def cache_plan_waves_(
    requested_ids: torch.Tensor,
    cache: SlotCache,
    *,
    update_stats: bool = True,
    decay: float = 0.99,
) -> WavePlan:
    """Plan active offloaded misses in one O(K) GPU launch for wave streaming (``policy='ewma'``).

    Compacts unique active items with ``cache.item_to_slot[e] < 0`` and a valid host slot into
    ``WavePlan.miss_items`` (shape ``(min(requested_ids.numel(), cache.num_items),)``, ascending
    IDs padded with ``-1``), and when ``update_stats=True`` updates EWMA/hit counts once via
    O(1) inverse-scale decay.
    """
    operator = "cache_plan_waves_"
    if not isinstance(cache, SlotCache):
        raise TypeError(f"{operator} cache must be a SlotCache, got {type(cache).__name__}")
    if cache.policy != "ewma":
        raise ValueError(f"{operator} requires policy='ewma', got {cache.policy!r}")
    require_bool(update_stats, name="update_stats")
    resolved_decay = validate_decay(decay)
    ewma, hit_count, ewma_state = cache._policy_tensors
    miss_items, num_misses = torch.ops.piper_kernels.cache_plan_waves_.default(
        requested_ids,
        cache.item_to_slot,
        cache.item_to_host,
        ewma,
        hit_count,
        cache._step,
        ewma_state,
        cache.num_resident,
        cache.num_scratch,
        cache.num_host_slots,
        cache.slot_base,
        update_stats,
        resolved_decay,
    )
    return WavePlan(miss_items=miss_items, num_misses=num_misses)


def cache_stage_wave_(
    plan: WavePlan,
    cache: SlotCache,
    wave: int,
    *,
    out: torch.Tensor | None = None,
    double_buffer: bool = False,
) -> torch.Tensor:
    """Stage wave ``wave`` of ``plan`` into transient scratch and return ``wave_to_slot``.

    Requires ``cache.policy == 'ewma'`` and ``cache.num_scratch > 0``. When
    ``double_buffer=False``, copies up to ``cache.num_scratch`` misses 1-way from pinned host
    RAM into ``scratch[0..num_scratch)``. When ``double_buffer=True`` (requires even
    ``cache.num_scratch >= 2``), alternates ping-pong halves ``[base, base + half)`` with
    ``half = cache.num_scratch // 2`` and ``base = (wave & 1) * half`` so compute on wave
    ``w - 1`` can overlap with staging wave ``w`` on another stream.

    Wave scratch is fully transient: any stale persistent scratch mappings in the active slice
    are cleared from ``cache.item_to_slot``, staged items are written only to the returned
    wave-only ``int32[num_items]`` mapping (``-1`` outside the current wave) suitable for
    ``moe_ffn(..., accumulate=True)``, and ``cache.item_to_slot`` stays untouched once scratch
    is clear. Waves past ``plan.num_misses`` are zero-copy no-ops returning all ``-1``.
    """
    if not isinstance(plan, WavePlan):
        raise TypeError(f"cache_stage_wave_ plan must be a WavePlan, got {type(plan).__name__}")
    if not isinstance(cache, SlotCache):
        raise TypeError(f"cache_stage_wave_ cache must be a SlotCache, got {type(cache).__name__}")
    if cache.policy != "ewma":
        raise ValueError(f"cache_stage_wave_ requires policy='ewma', got {cache.policy!r}")
    require_bool(double_buffer, name="double_buffer")
    if cache.num_scratch < 1:
        raise ValueError("cache_stage_wave_ requires cache.num_scratch > 0")
    if double_buffer:
        validate_even_scratch(cache.num_scratch, operator="cache_stage_wave_")
    resolved_wave = validate_int_in_range(wave, name="wave", minimum=0, maximum=INT64_MAX)
    wave_to_slot = (
        torch.empty((cache.num_items,), dtype=torch.int32, device=cache.device)
        if out is None
        else out
    )
    hosts, devices, host_offs, dev_offs, sbytes, tbytes = _slab_lists(cache)
    torch.ops.piper_kernels.cache_stage_wave_.default(
        plan.miss_items,
        plan.num_misses,
        hosts,
        devices,
        host_offs,
        dev_offs,
        sbytes,
        cache.item_to_slot,
        cache.item_to_host,
        cache._scratch_items,
        wave_to_slot,
        cache.num_resident,
        cache.slot_base,
        resolved_wave,
        tbytes,
        cache._tier_table,
        double_buffer,
    )
    return wave_to_slot


__all__ = [
    "WavePlan",
    "cache_fetch_",
    "cache_plan_waves_",
    "cache_put_",
    "cache_rebalance_",
    "cache_stage_wave_",
]
