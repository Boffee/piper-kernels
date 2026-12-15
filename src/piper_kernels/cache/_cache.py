"""Caller-owned tiered slab descriptors, storage specs, ``SlotCache``, and ``SlotDirectory``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import MISSING, dataclass
from dataclasses import fields as dataclass_fields
from typing import Literal

import torch

from ._slot_cache.validation import (
    EWMA_META_LEN,
    INT32_MAX,
    S3_FIFO_META_LEN,
    SLOT_BYTES_ALIGNMENT,
    ewma_state_len,
    is_fake_or_compiling,
    reject_autograd,
    require_int_in_range,
    require_strided,
    require_supported_device,
    s3_fifo_ring_layout,
    s3_fifo_state_len,
    validate_cache_storage_disjoint,
    validate_directory_tensor,
    validate_directory_tier_counts,
    validate_slab_side,
    validate_slot_range_int32,
)

CachePolicy = Literal["ewma", "s3_fifo"]

_SUPPORTED_POLICIES: tuple[CachePolicy, ...] = ("ewma", "s3_fifo")
_SUPPORTED_SLOT_CACHE_POLICIES: tuple[CachePolicy, ...] = ("s3_fifo",)
_SUPPORTED_DIRECTORY_POLICIES: tuple[CachePolicy, ...] = ("ewma",)

S3_FIFO_DIRECTORY_FIELDS: tuple[str, ...] = (
    "item_to_slot",
    "item_to_host",
    "slot_to_item",
    "scratch_items",
    "step",
    "s3_state",
    "s3_flags",
    "s3_stamp",
)
EWMA_SLOT_DIRECTORY_FIELDS: tuple[str, ...] = (
    "item_to_slot",
    "slot_to_item",
    "scratch_items",
    "ewma",
    "ewma_state",
)


def _construct_frozen[T](
    cls: type[T],
    field_defaults: tuple[tuple[str, object], ...],
    kwargs: dict[str, object],
) -> T:
    inst = object.__new__(cls)
    for name, default in field_defaults:
        if name in kwargs:
            val = kwargs.pop(name)
        elif default is not MISSING:
            val = default
        else:
            raise TypeError(f"{cls.__name__}._create missing required field {name!r}")
        object.__setattr__(inst, name, val)
    if kwargs:
        raise TypeError(f"{cls.__name__}._create got unexpected fields {sorted(kwargs)}")
    return inst


def _validate_wrapped_directory_tensors(
    tensors: Mapping[str, torch.Tensor],
    *,
    fields: tuple[str, ...],
    specs: SlotCacheSpecs | SlotDirectorySpecs,
    slot_base: int,
    owner: str,
    extra_tensors: tuple[torch.Tensor | None, ...] = (),
) -> tuple[int, torch.device, bool]:
    resolved_base = require_int_in_range(slot_base, name="slot_base", minimum=0, maximum=INT32_MAX)
    validate_slot_range_int32(resolved_base, specs.num_resident + specs.num_scratch)
    missing = [k for k in fields if k not in tensors]
    extra = [k for k in tensors if k not in fields]
    if missing or extra:
        raise ValueError(f"{owner} tensor mismatch: missing={missing}, extra={extra}")
    device = require_strided(tensors["item_to_slot"], name="item_to_slot").device
    if device.type not in ("cuda", "meta"):
        raise ValueError(f"{owner} tensors must be on a CUDA/ROCm GPU or meta device, got {device}")
    all_t: tuple[torch.Tensor | None, ...] = (*tensors.values(), *extra_tensors)
    fake = is_fake_or_compiling(all_t)
    reject_autograd(*all_t, operator=owner)
    for name, (shape, dtype) in specs.tensors.items():
        validate_directory_tensor(
            tensors[name],
            name=name,
            device=device,
            dtype=dtype,
            expected_shape=shape,
            check_mutable=False,
        )
    return resolved_base, device, fake


def _validate_policy(
    policy: object, *, supported: tuple[CachePolicy, ...], owner: str
) -> CachePolicy:
    if policy not in _SUPPORTED_POLICIES:
        raise ValueError(f"policy must be one of {_SUPPORTED_POLICIES}, got {policy!r}")
    if policy not in supported:
        raise ValueError(f"{owner} currently supports policy in {supported}, got {policy!r}")
    return policy


def _validate_slot_specs_dims(
    *, num_items: int, num_resident: int, num_scratch: int
) -> tuple[int, int, int]:
    n_items = require_int_in_range(num_items, name="num_items", minimum=1, maximum=INT32_MAX)
    n_res = require_int_in_range(num_resident, name="num_resident", minimum=0, maximum=INT32_MAX)
    n_scr = require_int_in_range(num_scratch, name="num_scratch", minimum=0, maximum=INT32_MAX)
    if n_res + n_scr == 0:
        raise ValueError("num_resident + num_scratch must be >= 1")
    if n_res + n_scr > INT32_MAX:
        raise ValueError(f"num_resident + num_scratch ({n_res + n_scr}) must fit in signed int32")
    return n_items, n_res, n_scr


def _validate_initial_ids(
    raw_items: Sequence[int] | torch.Tensor,
    *,
    name: str,
    max_len: int,
    num_items: int,
) -> tuple[list[int], set[int]]:
    if isinstance(raw_items, torch.Tensor):
        reject_autograd(raw_items, operator="SlotCache.empty")
        if raw_items.dtype not in (
            torch.int8,
            torch.uint8,
            torch.int16,
            torch.int32,
            torch.int64,
        ):
            raise ValueError(f"{name} tensor must have integer dtype, got {raw_items.dtype}")
        if is_fake_or_compiling((raw_items,)):
            raise ValueError(
                f"{name} must be a concrete tensor or Python sequence, not a FakeTensor/meta tensor"
            )
        values: list[object] = raw_items.to(device="cpu", dtype=torch.int64).view(-1).tolist()
    else:
        values = list(raw_items)
    if len(values) > max_len:
        raise ValueError(f"{name} length ({len(values)}) exceeds capacity ({max_len})")
    seen: set[int] = set()
    normalized: list[int] = []
    for slot, raw in enumerate(values):
        if isinstance(raw, bool) or not isinstance(raw, int):
            raise TypeError(f"{name}[{slot}] must be an integer, got {type(raw).__name__}")
        if raw < 0:
            normalized.append(-1)
            continue
        if raw >= num_items:
            raise ValueError(f"{name}[{slot}]={raw} out of [0, {num_items})")
        if raw in seen:
            raise ValueError(f"duplicate item {raw} in {name}")
        seen.add(raw)
        normalized.append(raw)
    return normalized, seen


def _clear_slot_owners(
    item_to_slot: torch.Tensor, owners: torch.Tensor, *, num_items: int, base_slot: int
) -> None:
    if owners.numel() == 0:
        return
    valid = (owners >= 0) & (owners < num_items)
    safe = torch.where(valid, owners, 0).to(torch.int64)
    expected = (
        torch.arange(owners.numel(), dtype=torch.int32, device=item_to_slot.device) + base_slot
    )
    cur = item_to_slot.index_select(0, safe)
    # Atomic min reduction prevents empty slots (mapped to index 0) from overwriting item 0's clear.
    vals = torch.where(valid & (cur == expected), torch.full_like(cur, -1), cur)
    item_to_slot.scatter_reduce_(0, safe, vals, reduce="amin", include_self=True)
    owners.fill_(-1)


def _apply_initial_resident_list(
    *,
    item_to_slot: torch.Tensor,
    slot_to_item: torch.Tensor,
    slot_base: int,
    res_list: list[int],
    device: torch.device,
) -> list[int]:
    if res_list:
        slot_to_item[: len(res_list)].copy_(
            torch.tensor(res_list, dtype=torch.int32, device=device)
        )
    used_slots = [idx for idx, item in enumerate(res_list) if item >= 0]
    if used_slots:
        res_items = torch.tensor(
            [res_list[s] for s in used_slots], dtype=torch.int64, device=device
        )
        slots = torch.tensor(used_slots, dtype=torch.int32, device=device)
        item_to_slot.index_copy_(0, res_items, slots + slot_base)
    return used_slots


@dataclass(frozen=True, slots=True)
class TieredSlab:
    """Paired ``(pinned host, device)`` ``uint8`` byte slab for inclusive UVA slot transport."""

    host: torch.Tensor
    device: torch.Tensor
    host_offsets: torch.Tensor | None = None
    device_offsets: torch.Tensor | None = None
    slot_bytes: int | None = None

    def __post_init__(self) -> None:
        tensors = (self.host, self.device, self.host_offsets, self.device_offsets)
        fake = is_fake_or_compiling(tensors)
        reject_autograd(*tensors, operator="TieredSlab")
        _, _, _, host_bytes, _ = validate_slab_side(
            self.host,
            self.host_offsets,
            name="TieredSlab.host",
            expected_device_type="cpu",
            expected_device=None,
            slot_bytes=self.slot_bytes,
            expected_slots=None,
            require_pinned=True,
            check_mutable=False,
            is_fake=fake,
        )
        dev = self.device.device
        if dev.type not in ("cuda", "meta"):
            raise ValueError(f"TieredSlab.device must be a CUDA/ROCm GPU or meta tensor, got {dev}")
        _, _, _, dev_bytes, _ = validate_slab_side(
            self.device,
            self.device_offsets,
            name="TieredSlab.device",
            expected_device_type=dev.type,
            expected_device=dev,
            slot_bytes=host_bytes if self.slot_bytes is None else self.slot_bytes,
            expected_slots=None,
            require_pinned=False,
            check_mutable=False,
            is_fake=fake,
        )
        if host_bytes != dev_bytes:
            raise ValueError(
                f"TieredSlab host slot_bytes ({host_bytes}) must match device ({dev_bytes})"
            )
        if self.host_offsets is not None and self.host_offsets.device != dev:
            raise ValueError(
                f"TieredSlab.host_offsets must reside on {dev}, got {self.host_offsets.device}"
            )
        if self.device_offsets is not None and self.device_offsets.device != dev:
            raise ValueError(
                f"TieredSlab.device_offsets must reside on {dev}, got {self.device_offsets.device}"
            )

    @property
    def resolved_slot_bytes(self) -> int:
        if self.slot_bytes is not None:
            return self.slot_bytes
        return int(self.device.shape[1])

    @property
    def num_host_slots(self) -> int:
        return int(
            self.host_offsets.shape[0] if self.host_offsets is not None else self.host.shape[0]
        )

    @property
    def num_device_slots(self) -> int:
        return int(
            self.device_offsets.shape[0]
            if self.device_offsets is not None
            else self.device.shape[0]
        )


@dataclass(frozen=True, slots=True)
class SlotCacheSpecs:
    """Exact shapes and dtypes for caller-owned ``SlotCache`` directory tensors."""

    num_items: int
    num_resident: int
    num_scratch: int
    policy: CachePolicy
    tensors: dict[str, tuple[tuple[int, ...], torch.dtype]]


def slot_cache_storage_specs(
    *,
    num_items: int,
    num_resident: int,
    num_scratch: int = 0,
    policy: CachePolicy = "s3_fifo",
) -> SlotCacheSpecs:
    """Return exact tensor shapes and dtypes for caller-allocated ``SlotCache`` directory state."""
    resolved_policy = _validate_policy(
        policy, supported=_SUPPORTED_SLOT_CACHE_POLICIES, owner="SlotCache"
    )
    n_items, n_res, n_scr = _validate_slot_specs_dims(
        num_items=num_items, num_resident=num_resident, num_scratch=num_scratch
    )
    spec_tensors: dict[str, tuple[tuple[int, ...], torch.dtype]] = {
        "item_to_slot": ((n_items,), torch.int32),
        "item_to_host": ((n_items,), torch.int32),
        "slot_to_item": ((n_res,), torch.int32),
        "scratch_items": ((n_scr,), torch.int32),
        "step": ((1,), torch.int64),
        "s3_state": ((s3_fifo_state_len(n_items, n_res),), torch.int32),
        "s3_flags": ((n_items,), torch.uint8),
        "s3_stamp": ((n_res,), torch.int64),
    }
    return SlotCacheSpecs(
        num_items=n_items,
        num_resident=n_res,
        num_scratch=n_scr,
        policy=resolved_policy,
        tensors=spec_tensors,
    )


def _reset_s3_fifo_state_empty(s3_state: torch.Tensor, *, num_resident: int) -> None:
    """Reset packed S3-FIFO state to an all-free stack using traceable device ops."""
    s3_state.fill_(-1)
    s3_state[:S3_FIFO_META_LEN].zero_()
    if num_resident > 0:
        free_off = S3_FIFO_META_LEN
        # Push free slots in descending order so stack pops yield ascending slots 0, 1, 2, ...
        s3_state[free_off : free_off + num_resident].copy_(
            torch.arange(num_resident - 1, -1, -1, dtype=torch.int32, device=s3_state.device)
        )
        s3_state[9:10].fill_(num_resident)


def _init_s3_fifo_state(
    s3_state: torch.Tensor, *, num_resident: int, used_slots: list[int]
) -> None:
    """Populate packed S3-FIFO meta, free stack, Main/Small rings, and ghost_pos."""
    if not used_slots:
        _reset_s3_fifo_state_empty(s3_state, num_resident=num_resident)
        return
    small_cap, main_cap, _, _ = s3_fifo_ring_layout(num_resident)
    dev = s3_state.device
    s3_state.fill_(-1)
    s3_state[:S3_FIFO_META_LEN].zero_()
    if num_resident <= 0:
        return
    used_set = set(used_slots)
    free_slots = [s for s in range(num_resident) if s not in used_set]
    free_off = S3_FIFO_META_LEN
    if free_slots:
        s3_state[free_off : free_off + len(free_slots)].copy_(
            torch.tensor(free_slots[::-1], dtype=torch.int32, device=dev)
        )
    n_main = min(len(used_slots), main_cap)
    if n_main > 0:
        main_off = free_off + num_resident + small_cap
        s3_state[main_off : main_off + n_main].copy_(
            torch.tensor(used_slots[:n_main], dtype=torch.int32, device=dev)
        )
    n_small = len(used_slots) - n_main
    if n_small > 0:
        small_off = free_off + num_resident
        s3_state[small_off : small_off + n_small].copy_(
            torch.tensor(used_slots[n_main:], dtype=torch.int32, device=dev)
        )
    meta = [
        0,
        (n_small % small_cap) if small_cap > 0 else 0,
        n_small,
        0,
        (n_main % main_cap) if main_cap > 0 else 0,
        n_main,
        0,
        0,
        0,
        len(free_slots),
        0,
    ]
    s3_state[:S3_FIFO_META_LEN].copy_(torch.tensor(meta, dtype=torch.int32, device=dev))


def _populate_initial_mappings(
    cache: SlotCache,
    initial_resident_items: Sequence[int] | torch.Tensor | None,
    initial_host_items: Sequence[int] | torch.Tensor | None,
) -> None:
    dev = cache.device
    if initial_resident_items is None and initial_host_items is None:
        mapped = min(cache.num_items, cache.num_host_slots)
        if mapped > 0:
            cache.item_to_host[:mapped].copy_(torch.arange(mapped, dtype=torch.int32, device=dev))
        _reset_s3_fifo_state_empty(cache._policy_tensors[0], num_resident=cache.num_resident)
        return

    res_list: list[int] | None = None
    if initial_resident_items is not None:
        res_list, _ = _validate_initial_ids(
            initial_resident_items,
            name="initial_resident_items",
            max_len=cache.num_resident,
            num_items=cache.num_items,
        )
    host_list: list[int] | None = None
    if initial_host_items is not None:
        host_list, _ = _validate_initial_ids(
            initial_host_items,
            name="initial_host_items",
            max_len=cache.num_host_slots,
            num_items=cache.num_items,
        )

    used_slots = (
        _apply_initial_resident_list(
            item_to_slot=cache.item_to_slot,
            slot_to_item=cache._slot_to_item,
            slot_base=cache.slot_base,
            res_list=res_list,
            device=dev,
        )
        if res_list is not None
        else []
    )
    if host_list is not None:
        valid_h_slots = [idx for idx, item in enumerate(host_list) if item >= 0]
        if valid_h_slots:
            h_items = torch.tensor(
                [host_list[s] for s in valid_h_slots], dtype=torch.int64, device=dev
            )
            h_slots = torch.tensor(valid_h_slots, dtype=torch.int32, device=dev)
            cache.item_to_host.index_copy_(0, h_items, h_slots)
    _init_s3_fifo_state(
        cache._policy_tensors[0], num_resident=cache.num_resident, used_slots=used_slots
    )


@dataclass(frozen=True, slots=True, init=False)
class SlotCache:
    """Caller-owned inclusive pinned-host <-> device UVA slot cache handle (S3-FIFO).

    Construct via :meth:`empty` or :meth:`from_tensors`. Callers rely on ``item_to_slot``
    and ``item_to_host`` as the stable seam; remaining directory state is opaque.
    """

    slabs: tuple[TieredSlab, ...]
    num_items: int
    num_resident: int
    num_scratch: int
    num_host_slots: int
    policy: CachePolicy
    slot_base: int
    item_to_slot: torch.Tensor
    item_to_host: torch.Tensor
    _slot_to_item: torch.Tensor
    _scratch_items: torch.Tensor
    _step: torch.Tensor
    _policy_tensors: tuple[torch.Tensor, ...]

    def __init__(self) -> None:
        raise TypeError("Construct SlotCache via SlotCache.empty() or SlotCache.from_tensors()")

    @classmethod
    def _create(cls, **kwargs: object) -> SlotCache:
        return _construct_frozen(cls, _SLOT_CACHE_FIELD_DEFAULTS, kwargs)

    @property
    def device(self) -> torch.device:
        return self.item_to_slot.device

    @classmethod
    def storage_specs(
        cls,
        *,
        num_items: int,
        num_resident: int,
        num_scratch: int = 0,
        policy: CachePolicy = "s3_fifo",
    ) -> SlotCacheSpecs:
        return slot_cache_storage_specs(
            num_items=num_items,
            num_resident=num_resident,
            num_scratch=num_scratch,
            policy=policy,
        )

    @classmethod
    def from_tensors(
        cls,
        *,
        slabs: Sequence[TieredSlab],
        tensors: Mapping[str, torch.Tensor],
        num_items: int,
        num_resident: int,
        num_scratch: int = 0,
        policy: CachePolicy = "s3_fifo",
        slot_base: int = 0,
    ) -> SlotCache:
        """Validate and wrap caller-owned directory tensors zero-copy around ``slabs``."""
        specs = slot_cache_storage_specs(
            num_items=num_items,
            num_resident=num_resident,
            num_scratch=num_scratch,
            policy=policy,
        )
        num_dev_slots = specs.num_resident + specs.num_scratch
        if not isinstance(slabs, Sequence) or isinstance(slabs, (str, bytes)) or not slabs:
            raise ValueError("slabs must be a non-empty sequence of TieredSlab instances")
        slab_tuple = tuple(slabs)
        for idx, slab in enumerate(slab_tuple):
            if not isinstance(slab, TieredSlab):
                raise TypeError(f"slabs[{idx}] must be a TieredSlab")
        fields = S3_FIFO_DIRECTORY_FIELDS
        resolved_base, device, fake = _validate_wrapped_directory_tensors(
            tensors,
            fields=fields,
            specs=specs,
            slot_base=slot_base,
            owner="SlotCache",
            extra_tensors=tuple(
                t for s in slab_tuple for t in (s.host, s.device, s.host_offsets, s.device_offsets)
            ),
        )
        n_host = slab_tuple[0].num_host_slots
        for idx, slab in enumerate(slab_tuple):
            if slab.device.device != device:
                raise ValueError(f"slabs[{idx}].device must be on {device}")
            if slab.num_device_slots != num_dev_slots:
                raise ValueError(f"slabs[{idx}] device slot count must equal {num_dev_slots}")
            if slab.num_host_slots != n_host:
                raise ValueError(f"slabs[{idx}] host slot count must match slabs[0] ({n_host})")
        validate_cache_storage_disjoint(
            directories=tuple((k, tensors[k]) for k in fields),
            device_slabs=tuple(
                (f"slabs[{i}].device", s.device, s.device_offsets is not None)
                for i, s in enumerate(slab_tuple)
            ),
            offsets=(
                *((f"slabs[{i}].host_offsets", s.host_offsets) for i, s in enumerate(slab_tuple)),
                *(
                    (f"slabs[{i}].device_offsets", s.device_offsets)
                    for i, s in enumerate(slab_tuple)
                ),
            ),
            host_slabs=tuple(
                (f"slabs[{i}].host", s.host, s.host_offsets is not None)
                for i, s in enumerate(slab_tuple)
            ),
            check_host_slabs=False,
            is_fake=fake,
        )
        return cls._create(
            slabs=slab_tuple,
            num_items=specs.num_items,
            num_resident=specs.num_resident,
            num_scratch=specs.num_scratch,
            num_host_slots=n_host,
            policy=specs.policy,
            slot_base=resolved_base,
            item_to_slot=tensors["item_to_slot"],
            item_to_host=tensors["item_to_host"],
            _slot_to_item=tensors["slot_to_item"],
            _scratch_items=tensors["scratch_items"],
            _step=tensors["step"],
            _policy_tensors=(tensors["s3_state"], tensors["s3_flags"], tensors["s3_stamp"]),
        )

    @classmethod
    def empty(
        cls,
        *,
        slabs: Sequence[TieredSlab],
        num_items: int,
        num_resident: int,
        num_scratch: int = 0,
        policy: CachePolicy = "s3_fifo",
        slot_base: int = 0,
        item_to_slot: torch.Tensor | None = None,
        initial_resident_items: Sequence[int] | torch.Tensor | None = None,
        initial_host_items: Sequence[int] | torch.Tensor | None = None,
    ) -> SlotCache:
        """Allocate and initialize GPU directory state for ``slabs``."""
        specs = slot_cache_storage_specs(
            num_items=num_items,
            num_resident=num_resident,
            num_scratch=num_scratch,
            policy=policy,
        )
        slab_tuple = tuple(slabs)
        if not slab_tuple:
            raise ValueError("slabs must contain at least 1 TieredSlab")
        if item_to_slot is not None:
            require_strided(item_to_slot, name="item_to_slot")
        dev = slab_tuple[0].device.device
        fake_init = is_fake_or_compiling(
            (
                item_to_slot,
                *(
                    t
                    for s in slab_tuple
                    for t in (s.host, s.device, s.host_offsets, s.device_offsets)
                ),
            )
        )
        if not fake_init and dev.type == "cuda":
            require_supported_device(dev, operator="SlotCache.empty")
        s_len = s3_fifo_state_len(specs.num_items, specs.num_resident)
        tensors: dict[str, torch.Tensor] = {
            "item_to_slot": (
                torch.full((specs.num_items,), -1, dtype=torch.int32, device=dev)
                if item_to_slot is None
                else item_to_slot
            ),
            "item_to_host": torch.full((specs.num_items,), -1, dtype=torch.int32, device=dev),
            "slot_to_item": torch.full((specs.num_resident,), -1, dtype=torch.int32, device=dev),
            "scratch_items": torch.full((specs.num_scratch,), -1, dtype=torch.int32, device=dev),
            "step": torch.zeros((1,), dtype=torch.int64, device=dev),
            "s3_state": torch.full((s_len,), -1, dtype=torch.int32, device=dev),
            "s3_flags": torch.zeros((specs.num_items,), dtype=torch.uint8, device=dev),
            "s3_stamp": torch.zeros((specs.num_resident,), dtype=torch.int64, device=dev),
        }
        cache = cls.from_tensors(
            slabs=slab_tuple,
            tensors=tensors,
            num_items=specs.num_items,
            num_resident=specs.num_resident,
            num_scratch=specs.num_scratch,
            policy=specs.policy,
            slot_base=slot_base,
        )
        if dev.type == "meta":
            return cache
        _populate_initial_mappings(cache, initial_resident_items, initial_host_items)
        return cache

    def clear_scratch_(self) -> None:
        """Clear transient scratch slot mappings while keeping resident slots and state intact."""
        _clear_slot_owners(
            self.item_to_slot,
            self._scratch_items,
            num_items=self.num_items,
            base_slot=self.slot_base + self.num_resident,
        )
        self._policy_tensors[0][10:11].zero_()

    def reset_scores_(self) -> None:
        """Reset S3-FIFO frequencies and ghost ring while keeping resident slots intact."""
        self._step.zero_()
        s3_state, s3_flags, s3_stamp = self._policy_tensors
        s3_flags.zero_()
        s3_stamp.zero_()
        s3_state[6:9].zero_()
        ghost_start = S3_FIFO_META_LEN + 2 * self.num_resident
        if ghost_start < s3_state.numel():
            s3_state[ghost_start:].fill_(-1)

    def reset_(self) -> None:
        """Reset S3-FIFO state and clear both transient scratch and resident slot mappings."""
        self.reset_scores_()
        self.clear_scratch_()
        _clear_slot_owners(
            self.item_to_slot,
            self._slot_to_item,
            num_items=self.num_items,
            base_slot=self.slot_base,
        )
        _reset_s3_fifo_state_empty(self._policy_tensors[0], num_resident=self.num_resident)

    def directory_tensors(self) -> tuple[torch.Tensor, ...]:
        """Return internal directory tensors in canonical op-argument order."""
        return (
            self.item_to_slot,
            self.item_to_host,
            self._slot_to_item,
            self._scratch_items,
            self._step,
            *self._policy_tensors,
        )


_SLOT_CACHE_FIELD_DEFAULTS: tuple[tuple[str, object], ...] = tuple(
    (f.name, f.default) for f in dataclass_fields(SlotCache)
)


@dataclass(frozen=True, slots=True)
class SlotDirectorySpecs:
    """Exact shapes and dtypes for caller-owned ``SlotDirectory`` metadata tensors."""

    num_items: int
    num_resident: int
    num_scratch: int
    policy: CachePolicy
    tensors: dict[str, tuple[tuple[int, ...], torch.dtype]]


def slot_directory_storage_specs(
    *,
    num_items: int,
    num_resident: int,
    num_scratch: int = 0,
    policy: CachePolicy = "ewma",
) -> SlotDirectorySpecs:
    """Return exact tensor shapes and dtypes for caller-allocated ``SlotDirectory`` state."""
    resolved_policy = _validate_policy(
        policy, supported=_SUPPORTED_DIRECTORY_POLICIES, owner="SlotDirectory"
    )
    n_items, n_res, n_scr = _validate_slot_specs_dims(
        num_items=num_items, num_resident=num_resident, num_scratch=num_scratch
    )
    spec_tensors: dict[str, tuple[tuple[int, ...], torch.dtype]] = {
        "item_to_slot": ((n_items,), torch.int32),
        "slot_to_item": ((n_res,), torch.int32),
        "scratch_items": ((n_scr,), torch.int32),
        "ewma": ((n_items,), torch.float32),
        "ewma_state": ((ewma_state_len(n_res, n_scr),), torch.int64),
    }
    return SlotDirectorySpecs(
        num_items=n_items,
        num_resident=n_res,
        num_scratch=n_scr,
        policy=resolved_policy,
        tensors=spec_tensors,
    )


def _init_ewma_empty_cursor(ewma_state: torch.Tensor, res_list: list[int]) -> None:
    first_empty = 0
    while first_empty < len(res_list) and res_list[first_empty] >= 0:
        first_empty += 1
    if first_empty > 0:
        ewma_state[2:3].fill_(first_empty)


def _build_directory_tier_ranges(
    res_counts: tuple[int, ...], *, device: torch.device
) -> torch.Tensor | None:
    """Build static ``int32 [2, T]`` tier lookup ``[res_lo, res_hi]`` for multi-tier directories."""
    if len(res_counts) <= 1:
        return None
    r_lo: list[int] = []
    r_hi: list[int] = []
    cur = 0
    for rc in res_counts:
        r_lo.append(cur)
        cur += rc
        r_hi.append(cur)
    return torch.tensor([r_lo, r_hi], dtype=torch.int32, device=device)


def _normalize_item_tier(
    item_tier: Sequence[int] | torch.Tensor | None,
    *,
    num_items: int,
    num_tiers: int,
    device: torch.device,
) -> torch.Tensor | None:
    if item_tier is None:
        return None
    if isinstance(item_tier, torch.Tensor):
        reject_autograd(item_tier, operator="SlotDirectory")
        return validate_directory_tensor(
            item_tier,
            name="item_tier",
            device=device,
            dtype=torch.int32,
            expected_shape=(num_items,),
            check_mutable=False,
        )
    if isinstance(item_tier, (str, bytes)) or not isinstance(item_tier, Sequence):
        raise TypeError(
            "item_tier must be an int32 tensor or a sequence of integers, "
            f"got {type(item_tier).__name__}"
        )
    if len(item_tier) != num_items:
        raise ValueError(f"item_tier length ({len(item_tier)}) must equal num_items ({num_items})")
    vals: list[int] = []
    for idx, raw in enumerate(item_tier):
        if isinstance(raw, bool) or not isinstance(raw, int):
            raise TypeError(f"item_tier[{idx}] must be an integer, got {type(raw).__name__}")
        if raw < -1 or raw >= num_tiers:
            raise ValueError(f"item_tier[{idx}]={raw} must be in [-1, {num_tiers})")
        vals.append(raw)
    return torch.tensor(vals, dtype=torch.int32, device=device)


def _resolve_directory_device(
    device: torch.device | str | None,
    item_to_slot: torch.Tensor | None,
    item_tier: Sequence[int] | torch.Tensor | None,
    *,
    is_fake: bool,
) -> torch.device:
    if device is not None:
        dev = torch.device(device)
    elif item_to_slot is not None:
        dev = item_to_slot.device
    elif isinstance(item_tier, torch.Tensor):
        dev = item_tier.device
    else:
        raise ValueError(
            "SlotDirectory.empty requires device when neither item_to_slot nor tensor item_tier "
            "is provided"
        )
    if dev.type not in ("cuda", "meta"):
        raise ValueError(f"SlotDirectory requires a CUDA/ROCm GPU or meta device, got {dev}")
    if not is_fake and dev.type == "cuda":
        require_supported_device(dev, operator="SlotDirectory.empty")
    if dev.type == "cuda" and dev.index is None:
        dev = (
            torch.empty((0,), device=dev).device
            if is_fake
            else torch.device("cuda", torch.cuda.current_device())
        )
    return dev


def _validate_commit_indices(
    raw: Sequence[int] | torch.Tensor,
    *,
    name: str,
    upper: int,
    device: torch.device,
) -> torch.Tensor:
    if isinstance(raw, torch.Tensor):
        checked = require_strided(raw, name=name)
        reject_autograd(checked, operator="SlotDirectory.commit_resident_")
        if checked.ndim != 1:
            raise ValueError(f"{name} must be 1-D, got shape {tuple(checked.shape)}")
        if checked.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"{name} must have dtype int32 or int64, got {checked.dtype}")
        if checked.device != device:
            raise ValueError(f"{name} must be on {device}, got {checked.device}")
        return checked.contiguous()
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        raise TypeError(f"{name} must be a 1-D int tensor or sequence of ints")
    seen: set[int] = set()
    vals: list[int] = []
    for idx, elem in enumerate(raw):
        if isinstance(elem, bool) or not isinstance(elem, int):
            raise TypeError(f"{name}[{idx}] must be an integer, got {type(elem).__name__}")
        if elem < 0 or elem >= upper:
            raise ValueError(f"{name}[{idx}]={elem} out of [0, {upper})")
        if elem in seen:
            raise ValueError(f"duplicate entry {elem} in {name}")
        seen.add(elem)
        vals.append(elem)
    return torch.tensor(vals, dtype=torch.int64, device=device)


@dataclass(frozen=True, slots=True, init=False)
class SlotDirectory:
    """Host-less GPU slot-residency directory handle (pure metadata, zero byte slabs).

    Construct via :meth:`empty` or :meth:`from_tensors`. Callers rely on
    ``item_to_slot`` (global indices ``slot_base + local_slot``) as the stable seam,
    plus read-only ``ewma`` / ``slot_to_item`` accessors and :meth:`commit_resident_`
    for step-boundary rebalancing. Internal policy tensors stay opaque to callers.
    """

    num_items: int
    num_resident: int
    num_scratch: int
    policy: CachePolicy
    slot_base: int
    item_to_slot: torch.Tensor
    _slot_to_item: torch.Tensor
    _scratch_items: torch.Tensor
    _policy_tensors: tuple[torch.Tensor, ...]
    tier_resident_counts: tuple[int, ...] = ()
    item_tier: torch.Tensor | None = None
    _tier_ranges: torch.Tensor | None = None

    def __init__(self) -> None:
        raise TypeError(
            "Construct SlotDirectory via SlotDirectory.empty() or SlotDirectory.from_tensors()"
        )

    @classmethod
    def _create(cls, **kwargs: object) -> SlotDirectory:
        return _construct_frozen(cls, _SLOT_DIRECTORY_FIELD_DEFAULTS, kwargs)

    @property
    def device(self) -> torch.device:
        return self.item_to_slot.device

    @property
    def num_tiers(self) -> int:
        return len(self.tier_resident_counts)

    @property
    def slot_to_item(self) -> torch.Tensor:
        """Read-only view of resident slot occupants ``int32[num_resident]``."""
        return self._slot_to_item

    @property
    def ewma(self) -> torch.Tensor:
        """Read-only inverse-scaled relative EWMA scores ``float32[num_items]``.

        Values share a step-local global inverse scale factor and are valid for
        relative ratio / hysteresis comparisons, not absolute magnitude thresholds.
        """
        return self._policy_tensors[0]

    @classmethod
    def storage_specs(
        cls,
        *,
        num_items: int,
        num_resident: int,
        num_scratch: int = 0,
        policy: CachePolicy = "ewma",
    ) -> SlotDirectorySpecs:
        return slot_directory_storage_specs(
            num_items=num_items,
            num_resident=num_resident,
            num_scratch=num_scratch,
            policy=policy,
        )

    @classmethod
    def from_tensors(
        cls,
        *,
        tensors: Mapping[str, torch.Tensor],
        num_items: int,
        num_resident: int,
        num_scratch: int = 0,
        policy: CachePolicy = "ewma",
        slot_base: int = 0,
        tier_resident_counts: Sequence[int] | None = None,
        item_tier: torch.Tensor | None = None,
    ) -> SlotDirectory:
        """Validate and wrap caller-owned GPU directory metadata tensors zero-copy."""
        specs = slot_directory_storage_specs(
            num_items=num_items,
            num_resident=num_resident,
            num_scratch=num_scratch,
            policy=policy,
        )
        res_counts = validate_directory_tier_counts(
            tier_resident_counts, num_resident=specs.num_resident, policy=specs.policy
        )
        if len(res_counts) > 1 and item_tier is None:
            raise ValueError("multi-tier SlotDirectory requires item_tier")
        if item_tier is not None and not isinstance(item_tier, torch.Tensor):
            raise TypeError(
                "SlotDirectory.from_tensors item_tier must be an int32 tensor, "
                f"got {type(item_tier).__name__}"
            )
        fields = EWMA_SLOT_DIRECTORY_FIELDS
        resolved_base, device, fake = _validate_wrapped_directory_tensors(
            tensors,
            fields=fields,
            specs=specs,
            slot_base=slot_base,
            owner="SlotDirectory",
            extra_tensors=(item_tier,),
        )
        resolved_tier: torch.Tensor | None = None
        if item_tier is not None:
            resolved_tier = validate_directory_tensor(
                item_tier,
                name="item_tier",
                device=device,
                dtype=torch.int32,
                expected_shape=(specs.num_items,),
                check_mutable=False,
            )
        validate_cache_storage_disjoint(
            directories=tuple((k, tensors[k]) for k in fields),
            device_slabs=(),
            offsets=(("item_tier", resolved_tier),),
            is_fake=fake,
        )
        return cls._create(
            num_items=specs.num_items,
            num_resident=specs.num_resident,
            num_scratch=specs.num_scratch,
            policy=specs.policy,
            slot_base=resolved_base,
            item_to_slot=tensors["item_to_slot"],
            _slot_to_item=tensors["slot_to_item"],
            _scratch_items=tensors["scratch_items"],
            _policy_tensors=(tensors["ewma"], tensors["ewma_state"]),
            tier_resident_counts=res_counts,
            item_tier=resolved_tier,
            _tier_ranges=_build_directory_tier_ranges(res_counts, device=device),
        )

    @classmethod
    def empty(
        cls,
        *,
        num_items: int,
        num_resident: int,
        num_scratch: int = 0,
        policy: CachePolicy = "ewma",
        device: torch.device | str | None = None,
        slot_base: int = 0,
        item_to_slot: torch.Tensor | None = None,
        initial_resident_items: Sequence[int] | torch.Tensor | None = None,
        tier_resident_counts: Sequence[int] | None = None,
        item_tier: Sequence[int] | torch.Tensor | None = None,
    ) -> SlotDirectory:
        """Allocate and initialize GPU metadata state for a host-less ``SlotDirectory``."""
        specs = slot_directory_storage_specs(
            num_items=num_items,
            num_resident=num_resident,
            num_scratch=num_scratch,
            policy=policy,
        )
        if item_to_slot is not None:
            require_strided(item_to_slot, name="item_to_slot")
        fake_init = is_fake_or_compiling(
            (item_to_slot, item_tier if isinstance(item_tier, torch.Tensor) else None)
        )
        dev = _resolve_directory_device(device, item_to_slot, item_tier, is_fake=fake_init)
        res_counts = validate_directory_tier_counts(
            tier_resident_counts, num_resident=specs.num_resident, policy=specs.policy
        )
        num_tiers = len(res_counts)
        if num_tiers > 1 and item_tier is None:
            raise ValueError("multi-tier SlotDirectory requires item_tier")
        resolved_tier = _normalize_item_tier(
            item_tier, num_items=specs.num_items, num_tiers=num_tiers, device=dev
        )
        res_list: list[int] | None = None
        if initial_resident_items is not None:
            res_list, _ = _validate_initial_ids(
                initial_resident_items,
                name="initial_resident_items",
                max_len=specs.num_resident,
                num_items=specs.num_items,
            )

        tensors: dict[str, torch.Tensor] = {
            "item_to_slot": (
                torch.full((specs.num_items,), -1, dtype=torch.int32, device=dev)
                if item_to_slot is None
                else item_to_slot
            ),
            "slot_to_item": torch.full((specs.num_resident,), -1, dtype=torch.int32, device=dev),
            "scratch_items": torch.full((specs.num_scratch,), -1, dtype=torch.int32, device=dev),
            "ewma": torch.zeros((specs.num_items,), dtype=torch.float32, device=dev),
            "ewma_state": torch.zeros(
                (ewma_state_len(specs.num_resident, specs.num_scratch),),
                dtype=torch.int64,
                device=dev,
            ),
        }
        directory = cls.from_tensors(
            tensors=tensors,
            num_items=specs.num_items,
            num_resident=specs.num_resident,
            num_scratch=specs.num_scratch,
            policy=specs.policy,
            slot_base=slot_base,
            tier_resident_counts=tier_resident_counts,
            item_tier=resolved_tier,
        )
        if dev.type == "meta" or res_list is None:
            return directory
        _apply_initial_resident_list(
            item_to_slot=directory.item_to_slot,
            slot_to_item=directory._slot_to_item,
            slot_base=directory.slot_base,
            res_list=res_list,
            device=dev,
        )
        _init_ewma_empty_cursor(directory._policy_tensors[1], res_list)
        return directory

    def clear_scratch_(self) -> None:
        """Clear scratch slot mappings while keeping resident slots and policy scores intact."""
        _clear_slot_owners(
            self.item_to_slot,
            self._scratch_items,
            num_items=self.num_items,
            base_slot=self.slot_base + self.num_resident,
        )

    def reset_scores_(self) -> None:
        """Reset policy metadata (EWMA scores/step/pin stamps) while keeping residency intact."""
        ewma, ewma_state = self._policy_tensors
        ewma.zero_()
        ewma_state[:2].zero_()
        if ewma_state.numel() > EWMA_META_LEN:
            ewma_state[EWMA_META_LEN:].zero_()

    def reset_(self) -> None:
        """Reset scores and clear both scratch and resident slot mappings."""
        self.reset_scores_()
        self.clear_scratch_()
        _clear_slot_owners(
            self.item_to_slot,
            self._slot_to_item,
            num_items=self.num_items,
            base_slot=self.slot_base,
        )
        self._policy_tensors[1][2:3].zero_()

    def _check_disjoint_from(self, *named_tensors: tuple[str, torch.Tensor | None]) -> None:
        """Reject storage overlap between caller tensors and any directory-owned storage."""
        owned: tuple[tuple[str, torch.Tensor], ...] = (
            *zip(EWMA_SLOT_DIRECTORY_FIELDS, self.directory_tensors(), strict=True),
            *(
                (name, t)
                for name, t in (("item_tier", self.item_tier), ("tier_ranges", self._tier_ranges))
                if t is not None
            ),
        )
        fake = is_fake_or_compiling((*(t for _, t in owned), *(t for _, t in named_tensors)))
        validate_cache_storage_disjoint(
            directories=owned,
            device_slabs=(),
            offsets=named_tensors,
            is_fake=fake,
        )

    def commit_resident_(
        self,
        items: Sequence[int] | torch.Tensor,
        resident_slots: Sequence[int] | torch.Tensor,
    ) -> None:
        """Atomically record caller-transferred resident placements without host readbacks."""
        dev = self.device
        items_t = _validate_commit_indices(items, name="items", upper=self.num_items, device=dev)
        slots_t = _validate_commit_indices(
            resident_slots, name="resident_slots", upper=self.num_resident, device=dev
        )
        if items_t.shape[0] != slots_t.shape[0]:
            raise ValueError(
                f"SlotDirectory.commit_resident_: items length ({items_t.shape[0]}) must match "
                f"resident_slots length ({slots_t.shape[0]})"
            )
        if items_t.shape[0] == 0:
            return
        if self.num_resident == 0:
            raise ValueError(
                "SlotDirectory.commit_resident_ requires num_resident > 0 when placing items"
            )
        ewma_state = self._policy_tensors[1]
        self._check_disjoint_from(("items", items_t), ("resident_slots", slots_t))

        items_i64 = items_t.to(torch.int64)
        items_i32 = items_t.to(torch.int32)
        slots_i64 = slots_t.to(torch.int64)
        slots_i32 = slots_t.to(torch.int32)

        pair_valid = (
            (items_i64 >= 0)
            & (items_i64 < self.num_items)
            & (slots_i64 >= 0)
            & (slots_i64 < self.num_resident)
        )
        safe_items = torch.where(pair_valid, items_i64, 0)
        safe_slots = torch.where(pair_valid, slots_i64, 0)

        old_occ = self._slot_to_item.index_select(0, safe_slots)
        old_e_slot = self.item_to_slot.index_select(0, safe_items).to(torch.int64)

        occ_valid = pair_valid & (old_occ >= 0) & (old_occ < self.num_items)
        safe_occ = torch.where(occ_valid, old_occ, 0).to(torch.int64)
        cur_occ_slot = self.item_to_slot.index_select(0, safe_occ)
        evict_vals = torch.where(
            occ_valid & (cur_occ_slot == (slots_i32 + self.slot_base)),
            torch.full_like(cur_occ_slot, -1),
            cur_occ_slot,
        )
        self.item_to_slot.scatter_reduce_(0, safe_occ, evict_vals, reduce="amin", include_self=True)

        res_end = self.slot_base + self.num_resident
        if self.num_scratch > 0:
            scr_end = res_end + self.num_scratch
            was_scr = pair_valid & (old_e_slot >= res_end) & (old_e_slot < scr_end)
            safe_scr = torch.where(was_scr, old_e_slot - res_end, 0)
            cur_scr = self._scratch_items.index_select(0, safe_scr)
            scr_vals = torch.where(
                was_scr & (cur_scr == items_i32), torch.full_like(cur_scr, -1), cur_scr
            )
            self._scratch_items.scatter_reduce_(
                0, safe_scr, scr_vals, reduce="amin", include_self=True
            )

        was_res = pair_valid & (old_e_slot >= self.slot_base) & (old_e_slot < res_end)
        old_res_local = old_e_slot - self.slot_base
        safe_res = torch.where(was_res, old_res_local, 0)
        cur_res = self._slot_to_item.index_select(0, safe_res)
        res_vals = torch.where(
            was_res & (cur_res == items_i32), torch.full_like(cur_res, -1), cur_res
        )
        self._slot_to_item.scatter_reduce_(0, safe_res, res_vals, reduce="amin", include_self=True)
        min_vacated = torch.where(was_res, old_res_local, self.num_resident).amin().view(1)
        ewma_state[2:3].copy_(torch.minimum(ewma_state[2:3], min_vacated))

        # Clear valid targets to -1 before amax-writing so invalid GPU sentinels stay exact no-ops.
        cur_target_slots = self._slot_to_item.index_select(0, safe_slots)
        self._slot_to_item.scatter_reduce_(
            0,
            safe_slots,
            torch.where(pair_valid, torch.full_like(cur_target_slots, -1), cur_target_slots),
            reduce="amin",
            include_self=True,
        )
        cur_target_items = self.item_to_slot.index_select(0, safe_items)
        self.item_to_slot.scatter_reduce_(
            0,
            safe_items,
            torch.where(pair_valid, torch.full_like(cur_target_items, -1), cur_target_items),
            reduce="amin",
            include_self=True,
        )
        self._slot_to_item.scatter_reduce_(
            0,
            safe_slots,
            torch.where(pair_valid, items_i32, torch.full_like(items_i32, -1)),
            reduce="amax",
            include_self=True,
        )
        self.item_to_slot.scatter_reduce_(
            0,
            safe_items,
            torch.where(pair_valid, slots_i32 + self.slot_base, torch.full_like(slots_i32, -1)),
            reduce="amax",
            include_self=True,
        )

    def directory_tensors(self) -> tuple[torch.Tensor, ...]:
        """Return internal directory tensors in canonical op-argument order."""
        ewma, ewma_state = self._policy_tensors
        return (
            self.item_to_slot,
            self._slot_to_item,
            self._scratch_items,
            ewma,
            ewma_state,
        )


_SLOT_DIRECTORY_FIELD_DEFAULTS: tuple[tuple[str, object], ...] = tuple(
    (f.name, f.default) for f in dataclass_fields(SlotDirectory)
)


__all__ = [
    "EWMA_SLOT_DIRECTORY_FIELDS",
    "S3_FIFO_DIRECTORY_FIELDS",
    "S3_FIFO_META_LEN",
    "SLOT_BYTES_ALIGNMENT",
    "CachePolicy",
    "SlotCache",
    "SlotCacheSpecs",
    "SlotDirectory",
    "SlotDirectorySpecs",
    "TieredSlab",
    "slot_cache_storage_specs",
    "slot_directory_storage_specs",
]
