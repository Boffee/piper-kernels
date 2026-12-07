"""Caller-owned tiered slab descriptors, directory storage specs, and ``SlotCache`` handle."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, cast

import torch

from ._validation import (
    INT32_MAX,
    SLOT_BYTES_ALIGNMENT,
    is_fake_or_compiling,
    reject_autograd,
    require_int_in_range,
    require_supported_device,
    validate_cache_storage_disjoint,
    validate_directory_tensor,
    validate_slab_side,
    validate_slot_range_int32,
)

CacheMode = Literal["exclusive", "inclusive"]
CachePolicy = Literal["ewma"]

_SUPPORTED_MODES: tuple[CacheMode, ...] = ("exclusive", "inclusive")
_SUPPORTED_POLICIES: tuple[CachePolicy, ...] = ("ewma",)

EWMA_DIRECTORY_FIELDS: tuple[str, ...] = (
    "item_to_slot",
    "item_to_host",
    "slot_to_item",
    "scratch_items",
    "ewma",
    "hit_count",
    "step",
)


@dataclass(frozen=True, slots=True)
class TieredSlab:
    """One paired ``(pinned host, device)`` byte slab for fixed-size slot transport."""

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
        if not fake and dev.type not in ("cuda", "meta"):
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
        return self.slot_bytes if self.slot_bytes is not None else int(self.device.shape[1])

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
    mode: CacheMode
    policy: CachePolicy
    tensors: dict[str, tuple[tuple[int, ...], torch.dtype]]


def _validate_mode_policy(mode: object, policy: object) -> tuple[CacheMode, CachePolicy]:
    if mode not in _SUPPORTED_MODES:
        raise ValueError(f"mode must be one of {_SUPPORTED_MODES}, got {mode!r}")
    if policy not in _SUPPORTED_POLICIES:
        raise ValueError(f"policy must be one of {_SUPPORTED_POLICIES}, got {policy!r}")
    return cast(CacheMode, mode), cast(CachePolicy, policy)


def slot_cache_storage_specs(
    *,
    num_items: int,
    num_resident: int,
    num_scratch: int = 0,
    mode: CacheMode = "exclusive",
    policy: CachePolicy = "ewma",
) -> SlotCacheSpecs:
    """Return exact tensor shapes and dtypes for caller-allocated ``SlotCache`` directory state."""
    resolved_mode, resolved_policy = _validate_mode_policy(mode, policy)
    n_items = require_int_in_range(num_items, name="num_items", minimum=1, maximum=INT32_MAX)
    n_res = require_int_in_range(num_resident, name="num_resident", minimum=0, maximum=INT32_MAX)
    n_scr = require_int_in_range(num_scratch, name="num_scratch", minimum=0, maximum=INT32_MAX)
    if n_res + n_scr == 0:
        raise ValueError("num_resident + num_scratch must be >= 1")
    if n_res + n_scr > INT32_MAX:
        raise ValueError(f"num_resident + num_scratch ({n_res + n_scr}) must fit in signed int32")
    return SlotCacheSpecs(
        num_items=n_items,
        num_resident=n_res,
        num_scratch=n_scr,
        mode=resolved_mode,
        policy=resolved_policy,
        tensors={
            "item_to_slot": ((n_items,), torch.int32),
            "item_to_host": ((n_items,), torch.int32),
            "slot_to_item": ((n_res,), torch.int32),
            "scratch_items": ((n_scr,), torch.int32),
            "ewma": ((n_items,), torch.float32),
            "hit_count": ((n_items,), torch.int64),
            "step": ((1,), torch.int64),
        },
    )


def _validate_initial_ids(
    raw_items: Sequence[int] | torch.Tensor,
    *,
    name: str,
    max_len: int,
    num_items: int,
    forbidden: set[int] | None = None,
) -> tuple[torch.Tensor, set[int]]:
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
        if forbidden is not None and raw in forbidden:
            raise ValueError(
                f"exclusive mode forbids item {raw} in both resident and host initial sets"
            )
        seen.add(raw)
        normalized.append(raw)
    return torch.tensor(normalized, dtype=torch.int32, device="cpu"), seen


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
    # Use atomic min reduction so empty slots (mapped to safe index 0 with value cur[0])
    # cannot race with and overwrite a valid clear (-1) for item 0.
    vals = torch.where(valid & (cur == expected), torch.full_like(cur, -1), cur)
    item_to_slot.scatter_reduce_(0, safe, vals, reduce="amin", include_self=True)
    owners.fill_(-1)


@dataclass(frozen=True, slots=True)
class SlotCache:
    """Caller-owned pinned-host <-> device slot cache handle.

    Callers rely on ``item_to_slot`` (and ``item_to_host`` in ``exclusive`` mode) as the
    stable seam; remaining directory state is opaque and managed by ``piper_kernels.cache``.
    """

    slabs: tuple[TieredSlab, ...]
    num_items: int
    num_resident: int
    num_scratch: int
    num_host_slots: int
    mode: CacheMode
    policy: CachePolicy
    slot_base: int
    item_to_slot: torch.Tensor
    item_to_host: torch.Tensor
    _slot_to_item: torch.Tensor
    _scratch_items: torch.Tensor
    _ewma: torch.Tensor
    _hit_count: torch.Tensor
    _step: torch.Tensor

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
        mode: CacheMode = "exclusive",
        policy: CachePolicy = "ewma",
    ) -> SlotCacheSpecs:
        return slot_cache_storage_specs(
            num_items=num_items,
            num_resident=num_resident,
            num_scratch=num_scratch,
            mode=mode,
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
        mode: CacheMode = "exclusive",
        policy: CachePolicy = "ewma",
        slot_base: int = 0,
    ) -> SlotCache:
        """Validate and wrap caller-owned directory tensors zero-copy around ``slabs``."""
        specs = slot_cache_storage_specs(
            num_items=num_items,
            num_resident=num_resident,
            num_scratch=num_scratch,
            mode=mode,
            policy=policy,
        )
        num_dev_slots = specs.num_resident + specs.num_scratch
        resolved_base = require_int_in_range(
            slot_base, name="slot_base", minimum=0, maximum=INT32_MAX
        )
        validate_slot_range_int32(resolved_base, num_dev_slots)
        missing = [k for k in EWMA_DIRECTORY_FIELDS if k not in tensors]
        extra = [k for k in tensors if k not in EWMA_DIRECTORY_FIELDS]
        if missing or extra:
            raise ValueError(f"SlotCache directory mismatch: missing={missing}, extra={extra}")
        if not isinstance(slabs, Sequence) or isinstance(slabs, (str, bytes)) or not slabs:
            raise ValueError("slabs must be a non-empty sequence of TieredSlab instances")
        slab_tuple = tuple(slabs)
        device = tensors["item_to_slot"].device
        n_host = slab_tuple[0].num_host_slots
        for idx, slab in enumerate(slab_tuple):
            if not isinstance(slab, TieredSlab):
                raise TypeError(f"slabs[{idx}] must be a TieredSlab")
            if slab.device.device != device:
                raise ValueError(f"slabs[{idx}].device must be on {device}")
            if slab.num_device_slots != num_dev_slots:
                raise ValueError(f"slabs[{idx}] device slot count must equal {num_dev_slots}")
            if slab.num_host_slots != n_host:
                raise ValueError(f"slabs[{idx}] host slot count must match slabs[0] ({n_host})")

        all_t = (
            *tensors.values(),
            *(t for s in slab_tuple for t in (s.host, s.device, s.host_offsets, s.device_offsets)),
        )
        fake = is_fake_or_compiling(all_t)
        reject_autograd(*all_t, operator="SlotCache")
        for name, (shape, dtype) in specs.tensors.items():
            validate_directory_tensor(
                tensors[name],
                name=name,
                device=device,
                dtype=dtype,
                expected_shape=shape,
                check_mutable=False,
            )
        validate_cache_storage_disjoint(
            directories=tuple((k, tensors[k]) for k in EWMA_DIRECTORY_FIELDS),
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
            check_host_slabs=specs.mode == "exclusive",
            is_fake=fake,
        )
        return cls(
            slabs=slab_tuple,
            num_items=specs.num_items,
            num_resident=specs.num_resident,
            num_scratch=specs.num_scratch,
            num_host_slots=n_host,
            mode=specs.mode,
            policy=specs.policy,
            slot_base=resolved_base,
            item_to_slot=tensors["item_to_slot"],
            item_to_host=tensors["item_to_host"],
            _slot_to_item=tensors["slot_to_item"],
            _scratch_items=tensors["scratch_items"],
            _ewma=tensors["ewma"],
            _hit_count=tensors["hit_count"],
            _step=tensors["step"],
        )

    @classmethod
    def empty(
        cls,
        *,
        slabs: Sequence[TieredSlab],
        num_items: int,
        num_resident: int,
        num_scratch: int = 0,
        mode: CacheMode = "exclusive",
        policy: CachePolicy = "ewma",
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
            mode=mode,
            policy=policy,
        )
        slab_tuple = tuple(slabs)
        if not slab_tuple:
            raise ValueError("slabs must contain at least 1 TieredSlab")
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
        tensors = {
            "item_to_slot": (
                torch.full((specs.num_items,), -1, dtype=torch.int32, device=dev)
                if item_to_slot is None
                else item_to_slot
            ),
            "item_to_host": torch.full((specs.num_items,), -1, dtype=torch.int32, device=dev),
            "slot_to_item": torch.full((specs.num_resident,), -1, dtype=torch.int32, device=dev),
            "scratch_items": torch.full((specs.num_scratch,), -1, dtype=torch.int32, device=dev),
            "ewma": torch.zeros((specs.num_items,), dtype=torch.float32, device=dev),
            "hit_count": torch.zeros((specs.num_items,), dtype=torch.int64, device=dev),
            "step": torch.zeros((1,), dtype=torch.int64, device=dev),
        }
        cache = cls.from_tensors(
            slabs=slab_tuple,
            tensors=tensors,
            num_items=specs.num_items,
            num_resident=specs.num_resident,
            num_scratch=specs.num_scratch,
            mode=specs.mode,
            policy=specs.policy,
            slot_base=slot_base,
        )
        if dev.type == "meta":
            return cache
        if initial_resident_items is None and initial_host_items is None:
            mapped = min(cache.num_items, cache.num_host_slots)
            if mapped > 0:
                cache.item_to_host[:mapped].copy_(
                    torch.arange(mapped, dtype=torch.int32, device=dev)
                )
            return cache

        # Validate both initial lists before mutating caller-owned shared mappings.
        res_cpu: torch.Tensor | None = None
        seen_res: set[int] = set()
        if initial_resident_items is not None:
            res_cpu, seen_res = _validate_initial_ids(
                initial_resident_items,
                name="initial_resident_items",
                max_len=cache.num_resident,
                num_items=cache.num_items,
            )
        host_cpu: torch.Tensor | None = None
        if initial_host_items is not None:
            host_cpu, _ = _validate_initial_ids(
                initial_host_items,
                name="initial_host_items",
                max_len=cache.num_host_slots,
                num_items=cache.num_items,
                forbidden=seen_res if cache.mode == "exclusive" else None,
            )

        if res_cpu is not None:
            res_dev = res_cpu.to(device=dev)
            cache._slot_to_item[: res_dev.numel()].copy_(res_dev)
            valid = res_dev >= 0
            if bool(valid.any().item()):
                slots = torch.arange(res_dev.numel(), dtype=torch.int32, device=dev)[valid]
                cache.item_to_slot.index_copy_(
                    0, res_dev[valid].to(torch.int64), slots + cache.slot_base
                )
        if host_cpu is not None:
            host_dev = host_cpu.to(device=dev)
            valid_h = host_dev >= 0
            if bool(valid_h.any().item()):
                h_slots = torch.arange(host_dev.numel(), dtype=torch.int32, device=dev)[valid_h]
                cache.item_to_host.index_copy_(0, host_dev[valid_h].to(torch.int64), h_slots)
        return cache

    def reset_scores_(self) -> None:
        """Reset EWMA scores, hit counts, and step counter on GPU (keeps current residency)."""
        self._ewma.zero_()
        self._hit_count.zero_()
        self._step.zero_()

    def reset_(self) -> None:
        """Reset scores and clear transient scratch (plus resident slots in ``inclusive`` mode)."""
        self.reset_scores_()
        _clear_slot_owners(
            self.item_to_slot,
            self._scratch_items,
            num_items=self.num_items,
            base_slot=self.slot_base + self.num_resident,
        )
        if self.mode == "inclusive":
            _clear_slot_owners(
                self.item_to_slot,
                self._slot_to_item,
                num_items=self.num_items,
                base_slot=self.slot_base,
            )

    def directory_tensors(self) -> tuple[torch.Tensor, ...]:
        """Return internal directory tensors in canonical op-argument order."""
        return (
            self.item_to_slot,
            self.item_to_host,
            self._slot_to_item,
            self._scratch_items,
            self._ewma,
            self._hit_count,
            self._step,
        )


__all__ = [
    "EWMA_DIRECTORY_FIELDS",
    "SLOT_BYTES_ALIGNMENT",
    "CacheMode",
    "CachePolicy",
    "SlotCache",
    "SlotCacheSpecs",
    "TieredSlab",
    "slot_cache_storage_specs",
]
