"""Caller-owned tiered slab descriptors, directory storage specs, and ``SlotCache`` handle."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal, cast

import torch

from ._validation import (
    EWMA_META_LEN,
    INT32_MAX,
    S3_FIFO_META_LEN,
    SLOT_BYTES_ALIGNMENT,
    ewma_state_len,
    is_fake_or_compiling,
    reject_autograd,
    require_int_in_range,
    require_supported_device,
    s3_fifo_ring_layout,
    s3_fifo_state_len,
    validate_cache_storage_disjoint,
    validate_directory_tensor,
    validate_slab_side,
    validate_slot_range_int32,
    validate_tier_counts,
    validate_tier_slot_bytes,
)

CacheMode = Literal["exclusive", "inclusive"]
CachePolicy = Literal["ewma", "s3_fifo"]

_SUPPORTED_MODES: tuple[CacheMode, ...] = ("exclusive", "inclusive")
_SUPPORTED_POLICIES: tuple[CachePolicy, ...] = ("ewma", "s3_fifo")

EWMA_DIRECTORY_FIELDS: tuple[str, ...] = (
    "item_to_slot",
    "item_to_host",
    "slot_to_item",
    "scratch_items",
    "ewma",
    "hit_count",
    "step",
    "ewma_state",
)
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


@dataclass(frozen=True, slots=True)
class TieredSlab:
    """Paired ``(pinned host, device)`` byte slab for uniform or multi-tier slot transport."""

    host: torch.Tensor
    device: torch.Tensor
    host_offsets: torch.Tensor | None = None
    device_offsets: torch.Tensor | None = None
    slot_bytes: int | None = None
    tier_slot_bytes: tuple[int, ...] | None = None
    _tier_bytes_gpu: torch.Tensor | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        tensors = (self.host, self.device, self.host_offsets, self.device_offsets)
        fake = is_fake_or_compiling(tensors)
        reject_autograd(*tensors, operator="TieredSlab")
        resolved_tiers: tuple[int, ...] | None = None
        inferred_slot_bytes = self.slot_bytes
        if self.tier_slot_bytes is not None:
            resolved_tiers = validate_tier_slot_bytes(
                self.tier_slot_bytes, name="TieredSlab.tier_slot_bytes"
            )
            object.__setattr__(self, "tier_slot_bytes", resolved_tiers)
            max_tier_bytes = max(resolved_tiers)
            if inferred_slot_bytes is None:
                if self.host_offsets is not None or self.device_offsets is not None:
                    inferred_slot_bytes = max_tier_bytes
            elif max_tier_bytes > inferred_slot_bytes:
                raise ValueError(
                    f"TieredSlab max(tier_slot_bytes) ({max_tier_bytes}) exceeds "
                    f"slot_bytes ({inferred_slot_bytes})"
                )
        _, _, _, host_bytes, _ = validate_slab_side(
            self.host,
            self.host_offsets,
            name="TieredSlab.host",
            expected_device_type="cpu",
            expected_device=None,
            slot_bytes=inferred_slot_bytes,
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
            slot_bytes=host_bytes if inferred_slot_bytes is None else inferred_slot_bytes,
            expected_slots=None,
            require_pinned=False,
            check_mutable=False,
            is_fake=fake,
        )
        if host_bytes != dev_bytes:
            raise ValueError(
                f"TieredSlab host slot_bytes ({host_bytes}) must match device ({dev_bytes})"
            )
        if resolved_tiers is not None and max(resolved_tiers) > dev_bytes:
            raise ValueError(
                f"TieredSlab max(tier_slot_bytes) ({max(resolved_tiers)}) exceeds "
                f"resolved slot_bytes ({dev_bytes})"
            )
        if self.host_offsets is not None and self.host_offsets.device != dev:
            raise ValueError(
                f"TieredSlab.host_offsets must reside on {dev}, got {self.host_offsets.device}"
            )
        if self.device_offsets is not None and self.device_offsets.device != dev:
            raise ValueError(
                f"TieredSlab.device_offsets must reside on {dev}, got {self.device_offsets.device}"
            )
        if resolved_tiers is not None:
            tier_t = torch.tensor(resolved_tiers, dtype=torch.int32, device=dev)
            object.__setattr__(self, "_tier_bytes_gpu", tier_t)

    @property
    def resolved_slot_bytes(self) -> int:
        if self.slot_bytes is not None:
            return self.slot_bytes
        if self.host_offsets is not None or self.device_offsets is not None:
            assert self.tier_slot_bytes is not None
            return max(self.tier_slot_bytes)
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
    if resolved_policy == "ewma":
        spec_tensors: dict[str, tuple[tuple[int, ...], torch.dtype]] = {
            "item_to_slot": ((n_items,), torch.int32),
            "item_to_host": ((n_items,), torch.int32),
            "slot_to_item": ((n_res,), torch.int32),
            "scratch_items": ((n_scr,), torch.int32),
            "ewma": ((n_items,), torch.float32),
            "hit_count": ((n_items,), torch.int64),
            "step": ((1,), torch.int64),
            "ewma_state": ((ewma_state_len(n_res, n_scr),), torch.int64),
        }
    else:
        spec_tensors = {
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
        mode=resolved_mode,
        policy=resolved_policy,
        tensors=spec_tensors,
    )


def _validate_initial_ids(
    raw_items: Sequence[int] | torch.Tensor,
    *,
    name: str,
    max_len: int,
    num_items: int,
    forbidden: set[int] | None = None,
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
        if forbidden is not None and raw in forbidden:
            raise ValueError(
                f"exclusive mode forbids item {raw} in both resident and host initial sets"
            )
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
    # Use atomic min reduction so empty slots (mapped to safe index 0 with value cur[0])
    # cannot race with and overwrite a valid clear (-1) for item 0.
    vals = torch.where(valid & (cur == expected), torch.full_like(cur, -1), cur)
    item_to_slot.scatter_reduce_(0, safe, vals, reduce="amin", include_self=True)
    owners.fill_(-1)


def _policy_fields(policy: CachePolicy) -> tuple[str, ...]:
    return EWMA_DIRECTORY_FIELDS if policy == "ewma" else S3_FIFO_DIRECTORY_FIELDS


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
    s3_state: torch.Tensor,
    *,
    num_resident: int,
    used_slots: list[int],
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


def _allocate_directory_tensors(
    specs: SlotCacheSpecs, dev: torch.device, item_to_slot: torch.Tensor | None
) -> dict[str, torch.Tensor]:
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
    }
    if specs.policy == "ewma":
        tensors["ewma"] = torch.zeros((specs.num_items,), dtype=torch.float32, device=dev)
        tensors["hit_count"] = torch.zeros((specs.num_items,), dtype=torch.int64, device=dev)
        tensors["ewma_state"] = torch.zeros(
            (ewma_state_len(specs.num_resident, specs.num_scratch),), dtype=torch.int64, device=dev
        )
    else:
        s_len = s3_fifo_state_len(specs.num_items, specs.num_resident)
        tensors["s3_state"] = torch.full((s_len,), -1, dtype=torch.int32, device=dev)
        tensors["s3_flags"] = torch.zeros((specs.num_items,), dtype=torch.uint8, device=dev)
        tensors["s3_stamp"] = torch.zeros((specs.num_resident,), dtype=torch.int64, device=dev)
    return tensors


def _init_ewma_empty_cursor(ewma_state: torch.Tensor, res_list: list[int] | None) -> None:
    if res_list is None:
        return
    first_empty = 0
    while first_empty < len(res_list) and res_list[first_empty] >= 0:
        first_empty += 1
    if first_empty > 0:
        ewma_state[1:2].fill_(first_empty)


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
        if cache.policy == "s3_fifo":
            _reset_s3_fifo_state_empty(cache._policy_tensors[0], num_resident=cache.num_resident)
        return

    # Validate both initial lists before mutating caller-owned shared mappings.
    res_list: list[int] | None = None
    seen_res: set[int] = set()
    if initial_resident_items is not None:
        res_list, seen_res = _validate_initial_ids(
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
            forbidden=seen_res if cache.mode == "exclusive" else None,
        )

    used_slots: list[int] = []
    if res_list is not None:
        if res_list:
            cache._slot_to_item[: len(res_list)].copy_(
                torch.tensor(res_list, dtype=torch.int32, device=dev)
            )
        used_slots = [idx for idx, item in enumerate(res_list) if item >= 0]
        if used_slots:
            res_items = torch.tensor(
                [res_list[s] for s in used_slots], dtype=torch.int64, device=dev
            )
            slots = torch.tensor(used_slots, dtype=torch.int32, device=dev)
            cache.item_to_slot.index_copy_(0, res_items, slots + cache.slot_base)
    if host_list is not None:
        valid_h_slots = [idx for idx, item in enumerate(host_list) if item >= 0]
        if valid_h_slots:
            h_items = torch.tensor(
                [host_list[s] for s in valid_h_slots], dtype=torch.int64, device=dev
            )
            h_slots = torch.tensor(valid_h_slots, dtype=torch.int32, device=dev)
            cache.item_to_host.index_copy_(0, h_items, h_slots)
    if cache.policy == "s3_fifo":
        _init_s3_fifo_state(
            cache._policy_tensors[0],
            num_resident=cache.num_resident,
            used_slots=used_slots,
        )
    else:
        _init_ewma_empty_cursor(cache._policy_tensors[2], res_list)


def _build_tier_table(
    res_counts: tuple[int, ...],
    host_counts: tuple[int, ...],
    *,
    device: torch.device,
    force: bool = False,
) -> torch.Tensor | None:
    """Build static ``int32 [4, T]`` tier lookup ``[host_lo, host_hi, res_lo, res_hi]``."""
    num_tiers = len(res_counts)
    if num_tiers <= 1 and not force:
        return None
    h_lo: list[int] = []
    h_hi: list[int] = []
    r_lo: list[int] = []
    r_hi: list[int] = []
    h_cur = 0
    r_cur = 0
    for rc, hc in zip(res_counts, host_counts, strict=True):
        h_lo.append(h_cur)
        h_cur += hc
        h_hi.append(h_cur)
        r_lo.append(r_cur)
        r_cur += rc
        r_hi.append(r_cur)
    return torch.tensor([h_lo, h_hi, r_lo, r_hi], dtype=torch.int32, device=device)


@dataclass(frozen=True, slots=True, init=False)
class SlotCache:
    """Caller-owned pinned-host <-> device slot cache handle.

    Construct via :meth:`empty` or :meth:`from_tensors`. Callers rely on
    ``item_to_slot`` (and ``item_to_host`` in ``exclusive`` mode) as the stable seam;
    remaining directory state is opaque and managed by ``piper_kernels.cache``.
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
    _step: torch.Tensor
    _policy_tensors: tuple[torch.Tensor, ...]
    tier_resident_counts: tuple[int, ...] = ()
    tier_host_counts: tuple[int, ...] = ()
    _tier_table: torch.Tensor | None = None

    def __init__(self) -> None:
        raise TypeError("Construct SlotCache via SlotCache.empty() or SlotCache.from_tensors()")

    @classmethod
    def _create(  # noqa: PLR0913 - internal frozen-slot constructor mirroring dataclass fields
        cls,
        *,
        slabs: tuple[TieredSlab, ...],
        num_items: int,
        num_resident: int,
        num_scratch: int,
        num_host_slots: int,
        mode: CacheMode,
        policy: CachePolicy,
        slot_base: int,
        item_to_slot: torch.Tensor,
        item_to_host: torch.Tensor,
        slot_to_item: torch.Tensor,
        scratch_items: torch.Tensor,
        step: torch.Tensor,
        policy_tensors: tuple[torch.Tensor, ...],
        tier_resident_counts: tuple[int, ...] = (),
        tier_host_counts: tuple[int, ...] = (),
        tier_table: torch.Tensor | None = None,
    ) -> SlotCache:
        inst = object.__new__(cls)
        object.__setattr__(inst, "slabs", slabs)
        object.__setattr__(inst, "num_items", num_items)
        object.__setattr__(inst, "num_resident", num_resident)
        object.__setattr__(inst, "num_scratch", num_scratch)
        object.__setattr__(inst, "num_host_slots", num_host_slots)
        object.__setattr__(inst, "mode", mode)
        object.__setattr__(inst, "policy", policy)
        object.__setattr__(inst, "slot_base", slot_base)
        object.__setattr__(inst, "item_to_slot", item_to_slot)
        object.__setattr__(inst, "item_to_host", item_to_host)
        object.__setattr__(inst, "_slot_to_item", slot_to_item)
        object.__setattr__(inst, "_scratch_items", scratch_items)
        object.__setattr__(inst, "_step", step)
        object.__setattr__(inst, "_policy_tensors", policy_tensors)
        object.__setattr__(inst, "tier_resident_counts", tier_resident_counts)
        object.__setattr__(inst, "tier_host_counts", tier_host_counts)
        object.__setattr__(inst, "_tier_table", tier_table)
        return inst

    @property
    def device(self) -> torch.device:
        return self.item_to_slot.device

    @property
    def num_tiers(self) -> int:
        return len(self.tier_resident_counts)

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
        tier_resident_counts: Sequence[int] | None = None,
        tier_host_counts: Sequence[int] | None = None,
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
        fields = _policy_fields(specs.policy)
        missing = [k for k in fields if k not in tensors]
        extra = [k for k in tensors if k not in fields]
        if missing or extra:
            raise ValueError(f"SlotCache directory mismatch: missing={missing}, extra={extra}")
        if not isinstance(slabs, Sequence) or isinstance(slabs, (str, bytes)) or not slabs:
            raise ValueError("slabs must be a non-empty sequence of TieredSlab instances")
        slab_tuple = tuple(slabs)
        device = tensors["item_to_slot"].device
        n_host = slab_tuple[0].num_host_slots
        res_counts, host_counts = validate_tier_counts(
            tier_resident_counts,
            tier_host_counts,
            num_resident=specs.num_resident,
            num_host_slots=n_host,
            policy=specs.policy,
        )
        num_tiers = len(res_counts)
        for idx, slab in enumerate(slab_tuple):
            if not isinstance(slab, TieredSlab):
                raise TypeError(f"slabs[{idx}] must be a TieredSlab")
            if slab.device.device != device:
                raise ValueError(f"slabs[{idx}].device must be on {device}")
            if slab.num_device_slots != num_dev_slots:
                raise ValueError(f"slabs[{idx}] device slot count must equal {num_dev_slots}")
            if slab.num_host_slots != n_host:
                raise ValueError(f"slabs[{idx}] host slot count must match slabs[0] ({n_host})")
            if slab.tier_slot_bytes is not None:
                if specs.policy != "ewma":
                    raise ValueError(
                        f"slabs[{idx}].tier_slot_bytes requires policy='ewma', got {specs.policy!r}"
                    )
                if len(slab.tier_slot_bytes) != num_tiers:
                    raise ValueError(
                        f"slabs[{idx}].tier_slot_bytes length ({len(slab.tier_slot_bytes)}) "
                        f"must match tier count ({num_tiers})"
                    )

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
            check_host_slabs=specs.mode == "exclusive",
            is_fake=fake,
        )
        policy_tensors = (
            (tensors["ewma"], tensors["hit_count"], tensors["ewma_state"])
            if specs.policy == "ewma"
            else (tensors["s3_state"], tensors["s3_flags"], tensors["s3_stamp"])
        )
        tier_table = _build_tier_table(
            res_counts,
            host_counts,
            device=device,
            force=any(s.tier_slot_bytes is not None for s in slab_tuple),
        )
        return cls._create(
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
            slot_to_item=tensors["slot_to_item"],
            scratch_items=tensors["scratch_items"],
            step=tensors["step"],
            policy_tensors=policy_tensors,
            tier_resident_counts=res_counts,
            tier_host_counts=host_counts,
            tier_table=tier_table,
        )

    @classmethod
    def empty(  # noqa: PLR0913 - mirrors SlotCache constructor and initial-placement kwargs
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
        tier_resident_counts: Sequence[int] | None = None,
        tier_host_counts: Sequence[int] | None = None,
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
        tensors = _allocate_directory_tensors(specs, dev, item_to_slot)
        cache = cls.from_tensors(
            slabs=slab_tuple,
            tensors=tensors,
            num_items=specs.num_items,
            num_resident=specs.num_resident,
            num_scratch=specs.num_scratch,
            mode=specs.mode,
            policy=specs.policy,
            slot_base=slot_base,
            tier_resident_counts=tier_resident_counts,
            tier_host_counts=tier_host_counts,
        )
        if dev.type == "meta":
            return cache
        _populate_initial_mappings(cache, initial_resident_items, initial_host_items)
        return cache

    def clear_scratch_(self) -> None:
        """Clear scratch slot mappings while keeping resident slots and policy scores intact."""
        _clear_slot_owners(
            self.item_to_slot,
            self._scratch_items,
            num_items=self.num_items,
            base_slot=self.slot_base + self.num_resident,
        )
        if self.policy == "s3_fifo":
            self._policy_tensors[0][10:11].zero_()

    def reset_scores_(self) -> None:
        """Reset policy metadata (EWMA scores or S3-FIFO freqs/ghost) while keeping residency."""
        self._step.zero_()
        if self.policy == "ewma":
            ewma, hit_count, ewma_state = self._policy_tensors
            ewma.zero_()
            hit_count.zero_()
            ewma_state[:1].zero_()
            if ewma_state.numel() > EWMA_META_LEN:
                ewma_state[EWMA_META_LEN:].zero_()
        else:
            s3_state, s3_flags, s3_stamp = self._policy_tensors
            s3_flags.zero_()
            s3_stamp.zero_()
            s3_state[6:9].zero_()
            ghost_start = S3_FIFO_META_LEN + 2 * self.num_resident
            if ghost_start < s3_state.numel():
                s3_state[ghost_start:].fill_(-1)

    def reset_(self) -> None:
        """Reset scores and clear transient scratch (plus resident slots in ``inclusive`` mode)."""
        self.reset_scores_()
        self.clear_scratch_()
        if self.mode == "inclusive":
            _clear_slot_owners(
                self.item_to_slot,
                self._slot_to_item,
                num_items=self.num_items,
                base_slot=self.slot_base,
            )
            if self.policy == "s3_fifo":
                _reset_s3_fifo_state_empty(self._policy_tensors[0], num_resident=self.num_resident)
            else:
                self._policy_tensors[2][1:2].zero_()

    def directory_tensors(self) -> tuple[torch.Tensor, ...]:
        """Return internal directory tensors in canonical op-argument order."""
        if self.policy == "ewma":
            ewma, hit_count, ewma_state = self._policy_tensors
            return (
                self.item_to_slot,
                self.item_to_host,
                self._slot_to_item,
                self._scratch_items,
                ewma,
                hit_count,
                self._step,
                ewma_state,
            )
        return (
            self.item_to_slot,
            self.item_to_host,
            self._slot_to_item,
            self._scratch_items,
            self._step,
            *self._policy_tensors,
        )


__all__ = [
    "EWMA_DIRECTORY_FIELDS",
    "S3_FIFO_DIRECTORY_FIELDS",
    "S3_FIFO_META_LEN",
    "SLOT_BYTES_ALIGNMENT",
    "CacheMode",
    "CachePolicy",
    "SlotCache",
    "SlotCacheSpecs",
    "TieredSlab",
    "slot_cache_storage_specs",
]
