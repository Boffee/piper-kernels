"""Caller-owned ``SlotDirectory`` (EWMA & S3-FIFO) and ``HostMailbox`` handles."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import MISSING, dataclass
from dataclasses import fields as dataclass_fields
from typing import Literal

import torch

from piper_kernels._validation import INT64_MAX, check_tensor_mutability

from ._slot_cache.contracts import (
    HOST_MAILBOX_ALIGNMENT,
    HOST_MAILBOX_OFF_ACK_SEQ,
    HOST_MAILBOX_OFF_DONE_SEQ,
    HOST_MAILBOX_OFF_FETCH_ITEMS,
    HOST_MAILBOX_OFF_FLAGS,
    HOST_MAILBOX_OFF_FREE_GEN,
    HOST_MAILBOX_OFF_NUM_EVICT,
    HOST_MAILBOX_OFF_NUM_FETCH,
    HOST_MAILBOX_OFF_NUM_SLABS,
    HOST_MAILBOX_OFF_PROMOTED_MASK,
    HOST_MAILBOX_OFF_REQ_SEQ,
    HOST_MAILBOX_OFF_STATUS,
    HOST_MAILBOX_OFF_TAG,
    HOST_MAILBOX_STATE_ELEMENTS,
)
from ._slot_cache.validation import (
    EWMA_META_LEN,
    INT32_MAX,
    S3_FIFO_META_LEN,
    SLOT_BYTES_ALIGNMENT,
    default_mailbox_timeout_ns,
    ewma_state_len,
    host_mailbox_slot_layout,
    is_fake_or_compiling,
    reject_autograd,
    require_int_in_range,
    require_strided,
    require_supported_device,
    resolve_device_arg,
    s3_fifo_ring_layout,
    s3_fifo_state_len,
    validate_cache_storage_disjoint,
    validate_directory_tensor,
    validate_directory_tier_counts,
    validate_host_mailbox_specs_args,
    validate_slot_range_int32,
)

CachePolicy = Literal["ewma", "s3_fifo"]

_BASE_FIELDS: tuple[str, ...] = ("item_to_slot", "slot_to_item", "scratch_items")
EWMA_SLOT_DIRECTORY_FIELDS: tuple[str, ...] = (*_BASE_FIELDS, "ewma", "ewma_state")
S3_FIFO_SLOT_DIRECTORY_FIELDS: tuple[str, ...] = (
    *_BASE_FIELDS,
    "step",
    "s3_state",
    "s3_flags",
    "s3_stamp",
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


def _validate_initial_ids(
    raw_items: Sequence[int] | torch.Tensor,
    *,
    name: str,
    max_len: int,
    num_items: int,
) -> tuple[list[int], set[int]]:
    if isinstance(raw_items, torch.Tensor):
        reject_autograd(raw_items, operator="SlotDirectory.empty")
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


def _reset_s3_fifo_state_empty(s3_state: torch.Tensor, *, num_resident: int) -> None:
    """Reset packed S3-FIFO state to an all-free stack using traceable device ops."""
    s3_state.fill_(-1)
    s3_state[:S3_FIFO_META_LEN].zero_()
    if num_resident > 0:
        free_off = S3_FIFO_META_LEN
        s3_state[free_off : free_off + num_resident].copy_(
            torch.arange(num_resident - 1, -1, -1, dtype=torch.int32, device=s3_state.device)
        )
        s3_state[9:10].fill_(num_resident)


def _init_s3_fifo_state(
    policy_tensors: tuple[torch.Tensor, ...],
    *,
    num_resident: int,
    res_list: list[int] | None,
    used_slots: list[int],
) -> None:
    del res_list
    s3_state = policy_tensors[1]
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


def _init_ewma_state(
    policy_tensors: tuple[torch.Tensor, ...],
    *,
    num_resident: int,
    res_list: list[int] | None,
    used_slots: list[int],
) -> None:
    del num_resident, used_slots
    if res_list is None:
        return
    first_empty = 0
    while first_empty < len(res_list) and res_list[first_empty] >= 0:
        first_empty += 1
    if first_empty > 0:
        policy_tensors[1][2:3].fill_(first_empty)


def _reset_ewma_scores(policy_tensors: tuple[torch.Tensor, ...], *, num_resident: int) -> None:
    del num_resident
    ewma, ewma_state = policy_tensors
    ewma.zero_()
    ewma_state[:2].zero_()
    if ewma_state.numel() > EWMA_META_LEN:
        ewma_state[EWMA_META_LEN:].zero_()


def _reset_s3_scores(policy_tensors: tuple[torch.Tensor, ...], *, num_resident: int) -> None:
    step, s3_state, s3_flags, s3_stamp = policy_tensors
    step.zero_()
    s3_flags.zero_()
    s3_stamp.zero_()
    s3_state[6:9].zero_()
    ghost_start = S3_FIFO_META_LEN + 2 * num_resident
    if ghost_start < s3_state.numel():
        s3_state[ghost_start:].fill_(-1)


def _scatter_amin_clear_(
    dst: torch.Tensor,
    safe_idx: torch.Tensor,
    cur: torch.Tensor,
    mask: torch.Tensor,
    fill_value: int | float,
) -> None:
    """Clear masked entries to ``fill_value`` via atomic min without clobbering index 0."""
    dst.scatter_reduce_(
        0, safe_idx, torch.where(mask, fill_value, cur), reduce="amin", include_self=True
    )


def _pack_kept_i32(vals: torch.Tensor, keep: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Stable-pack ``vals[keep]`` to the front (padded with ``-1``) using fixed-shape ops."""
    order = torch.argsort((~keep).to(torch.int32), stable=True)
    packed = vals.index_select(0, order)
    new_len = keep.sum(dtype=torch.int32)
    pos = torch.arange(vals.numel(), dtype=torch.int64, device=vals.device)
    return torch.where(pos < new_len.to(torch.int64), packed, -1), new_len


def _invalidate_ewma(
    ewma: torch.Tensor,
    ewma_state: torch.Tensor,
    *,
    num_resident: int,
    valid: torch.Tensor,
    safe_items: torch.Tensor,
    clear_res: torch.Tensor,
    res_local: torch.Tensor,
) -> None:
    # EWMA scores obey the non-negative invariant (ewma >= 0.0), so amin-clearing to 0.0 is exact.
    _scatter_amin_clear_(ewma, safe_items, ewma.index_select(0, safe_items), valid, 0.0)
    if num_resident > 0:
        min_vacated = torch.where(clear_res, res_local, num_resident).amin().view(1)
        ewma_state[2:3].copy_(torch.minimum(ewma_state[2:3], min_vacated))


def _compact_s3_ring(
    ring: torch.Tensor,
    meta_slice: torch.Tensor,
    slot_to_item: torch.Tensor,
    any_res: torch.Tensor,
) -> None:
    cap = ring.numel()
    if cap == 0:
        return
    dev = ring.device
    pos = torch.arange(cap, dtype=torch.int64, device=dev)
    head = meta_slice[0].to(torch.int64)
    length = meta_slice[2].to(torch.int64)
    vals = ring.index_select(0, (head + pos) % cap)
    safe_vals = vals.clamp(min=0, max=slot_to_item.numel() - 1).to(torch.int64)
    keep = (pos < length) & (vals >= 0) & (slot_to_item.index_select(0, safe_vals) >= 0)
    new_ring, new_len = _pack_kept_i32(vals, keep)
    ring.copy_(torch.where(any_res, new_ring, ring))
    zero_i32 = torch.zeros((), dtype=torch.int32, device=dev)
    new_meta = torch.stack((zero_i32, torch.remainder(new_len, cap).to(torch.int32), new_len))
    meta_slice.copy_(torch.where(any_res, new_meta, meta_slice))


def _invalidate_s3_fifo(
    s3_state: torch.Tensor,
    s3_stamp: torch.Tensor,
    *,
    num_items: int,
    num_resident: int,
    slot_to_item: torch.Tensor,
    items_i32: torch.Tensor,
    valid: torch.Tensor,
    safe_items: torch.Tensor,
    clear_res: torch.Tensor,
) -> None:
    if num_resident <= 0:
        return
    small_cap, main_cap, ghost_cap, rings_len = s3_fifo_ring_layout(num_resident)
    free_off = S3_FIFO_META_LEN
    small_off = free_off + num_resident
    main_off = small_off + small_cap
    ghost_off = small_off + num_resident
    gpos_off = free_off + rings_len

    s3_stamp.masked_fill_(slot_to_item < 0, 0)

    if ghost_cap > 0:
        ghost_ring = s3_state[ghost_off : ghost_off + ghost_cap]
        gpos = s3_state[gpos_off : gpos_off + num_items]
        cur_gp = gpos.index_select(0, safe_items)
        in_ghost = valid & (cur_gp >= 0) & (cur_gp < ghost_cap)
        safe_gp = torch.where(in_ghost, cur_gp, 0).to(torch.int64)
        cur_g_item = ghost_ring.index_select(0, safe_gp)
        _scatter_amin_clear_(
            ghost_ring, safe_gp, cur_g_item, in_ghost & (cur_g_item == items_i32), -1
        )
        _scatter_amin_clear_(gpos, safe_items, cur_gp, in_ghost, -1)

    any_res = clear_res.any()
    _compact_s3_ring(
        s3_state[small_off : small_off + small_cap], s3_state[0:3], slot_to_item, any_res
    )
    _compact_s3_ring(s3_state[main_off : main_off + main_cap], s3_state[3:6], slot_to_item, any_res)

    free_stack = s3_state[free_off : free_off + num_resident]
    slots_desc = torch.arange(num_resident - 1, -1, -1, dtype=torch.int32, device=s3_state.device)
    new_free, new_free_top = _pack_kept_i32(slots_desc, (slot_to_item < 0).flip(0))
    free_stack.copy_(torch.where(any_res, new_free, free_stack))
    s3_state[9:10].copy_(torch.where(any_res, new_free_top.view(1), s3_state[9:10]))


@dataclass(frozen=True, slots=True)
class _PolicySpec:
    fields: tuple[str, ...]
    policy_specs: Callable[[int, int, int], dict[str, tuple[tuple[int, ...], torch.dtype]]]
    init_state: Callable[..., None]
    clear_scratch_hook: Callable[[tuple[torch.Tensor, ...]], object]
    reset_scores: Callable[..., None]
    reset_empty: Callable[[tuple[torch.Tensor, ...], int], object]


_POLICY_SPECS: dict[CachePolicy, _PolicySpec] = {
    "ewma": _PolicySpec(
        fields=EWMA_SLOT_DIRECTORY_FIELDS,
        policy_specs=lambda n_items, n_res, n_scr: {
            "ewma": ((n_items,), torch.float32),
            "ewma_state": ((ewma_state_len(n_res, n_scr),), torch.int64),
        },
        init_state=_init_ewma_state,
        clear_scratch_hook=lambda _pt: None,
        reset_scores=_reset_ewma_scores,
        reset_empty=lambda pt, _n_res: pt[1][2:3].zero_(),
    ),
    "s3_fifo": _PolicySpec(
        fields=S3_FIFO_SLOT_DIRECTORY_FIELDS,
        policy_specs=lambda n_items, n_res, _n_scr: {
            "step": ((1,), torch.int64),
            "s3_state": ((s3_fifo_state_len(n_items, n_res),), torch.int32),
            "s3_flags": ((n_items,), torch.uint8),
            "s3_stamp": ((n_res,), torch.int64),
        },
        init_state=_init_s3_fifo_state,
        clear_scratch_hook=lambda pt: pt[1][10:11].zero_(),
        reset_scores=_reset_s3_scores,
        reset_empty=lambda pt, n_res: _reset_s3_fifo_state_empty(pt[1], num_resident=n_res),
    ),
}


def _policy_spec(policy: object) -> tuple[CachePolicy, _PolicySpec]:
    if policy not in _POLICY_SPECS:
        raise ValueError(f"policy must be one of {tuple(_POLICY_SPECS)}, got {policy!r}")
    return policy, _POLICY_SPECS[policy]


def _build_directory_tier_ranges(
    res_counts: tuple[int, ...], *, device: torch.device
) -> torch.Tensor | None:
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


def _validate_index_input(
    raw: Sequence[int] | torch.Tensor,
    *,
    name: str,
    upper: int,
    device: torch.device,
    operator: str,
    allow_duplicates: bool = False,
) -> torch.Tensor:
    if isinstance(raw, torch.Tensor):
        checked = require_strided(raw, name=name)
        reject_autograd(checked, operator=operator)
        if checked.ndim != 1:
            raise ValueError(f"{name} must be 1-D, got shape {tuple(checked.shape)}")
        if checked.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"{name} must have dtype int32 or int64, got {checked.dtype}")
        if checked.device != device:
            raise ValueError(f"{name} must be on {device}, got {checked.device}")
        return checked
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        raise TypeError(f"{name} must be a 1-D int tensor or sequence of ints")
    seen: set[int] = set()
    vals: list[int] = []
    for idx, elem in enumerate(raw):
        if isinstance(elem, bool) or not isinstance(elem, int):
            raise TypeError(f"{name}[{idx}] must be an integer, got {type(elem).__name__}")
        if elem < 0 or elem >= upper:
            raise ValueError(f"{name}[{idx}]={elem} out of [0, {upper})")
        if not allow_duplicates:
            if elem in seen:
                raise ValueError(f"duplicate entry {elem} in {name}")
            seen.add(elem)
        vals.append(elem)
    return torch.tensor(vals, dtype=torch.int64, device=device)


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
    resolved_policy, pspec = _policy_spec(policy)
    n_items = require_int_in_range(num_items, name="num_items", minimum=1, maximum=INT32_MAX)
    n_res = require_int_in_range(num_resident, name="num_resident", minimum=0, maximum=INT32_MAX)
    n_scr = require_int_in_range(num_scratch, name="num_scratch", minimum=0, maximum=INT32_MAX)
    if n_res + n_scr == 0:
        raise ValueError("num_resident + num_scratch must be >= 1")
    if n_res + n_scr > INT32_MAX:
        raise ValueError(f"num_resident + num_scratch ({n_res + n_scr}) must fit in signed int32")
    spec_tensors: dict[str, tuple[tuple[int, ...], torch.dtype]] = {
        "item_to_slot": ((n_items,), torch.int32),
        "slot_to_item": ((n_res,), torch.int32),
        "scratch_items": ((n_scr,), torch.int32),
        **pspec.policy_specs(n_items, n_res, n_scr),
    }
    return SlotDirectorySpecs(
        num_items=n_items,
        num_resident=n_res,
        num_scratch=n_scr,
        policy=resolved_policy,
        tensors=spec_tensors,
    )


def _resolve_empty_device(
    device: torch.device | str | None,
    item_to_slot: torch.Tensor | None,
    item_tier: Sequence[int] | torch.Tensor | None,
    *,
    is_fake: bool,
) -> torch.device:
    raw_dev = (
        device
        if device is not None
        else (
            item_to_slot.device
            if item_to_slot is not None
            else (item_tier.device if isinstance(item_tier, torch.Tensor) else None)
        )
    )
    if raw_dev is None:
        raise ValueError(
            "SlotDirectory.empty requires device when neither item_to_slot nor tensor "
            "item_tier is provided"
        )
    dev = resolve_device_arg(raw_dev, operator="SlotDirectory", is_fake=is_fake)
    if not is_fake and dev.type == "cuda":
        require_supported_device(dev, operator="SlotDirectory.empty")
    return dev


@dataclass(frozen=True, slots=True, init=False)
class SlotDirectory:
    """Host-less GPU slot-residency directory handle supporting ``'ewma'`` and ``'s3_fifo'``.

    Construct via :meth:`empty` or :meth:`from_tensors`. Callers rely on ``item_to_slot``
    (global indices ``slot_base + local_slot``) and read-only ``slot_to_item`` as the stable
    seam; internal policy state stays opaque.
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
        """Read-only inverse-scaled relative EWMA scores ``float32[num_items]`` (EWMA only)."""
        if self.policy != "ewma":
            raise ValueError(
                f"SlotDirectory.ewma is only available for policy='ewma', got {self.policy!r}"
            )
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
        pspec = _POLICY_SPECS[specs.policy]
        res_counts = validate_directory_tier_counts(
            tier_resident_counts, num_resident=specs.num_resident, policy=specs.policy
        )
        if specs.policy != "ewma" and item_tier is not None:
            raise ValueError("SlotDirectory item_tier is only supported for policy='ewma'")
        if len(res_counts) > 1 and item_tier is None:
            raise ValueError("multi-tier SlotDirectory requires item_tier")
        if item_tier is not None and not isinstance(item_tier, torch.Tensor):
            raise TypeError(
                "SlotDirectory.from_tensors item_tier must be an int32 tensor, "
                f"got {type(item_tier).__name__}"
            )

        resolved_base = require_int_in_range(
            slot_base, name="slot_base", minimum=0, maximum=INT32_MAX
        )
        validate_slot_range_int32(resolved_base, specs.num_resident + specs.num_scratch)
        missing = [k for k in pspec.fields if k not in tensors]
        extra = [k for k in tensors if k not in pspec.fields]
        if missing or extra:
            raise ValueError(f"SlotDirectory tensor mismatch: missing={missing}, extra={extra}")
        device = require_strided(tensors["item_to_slot"], name="item_to_slot").device
        if device.type not in ("cuda", "meta"):
            raise ValueError(
                f"SlotDirectory tensors must be on a CUDA/ROCm GPU or meta device, got {device}"
            )
        all_t: tuple[torch.Tensor | None, ...] = (*tensors.values(), item_tier)
        fake = is_fake_or_compiling(all_t)
        reject_autograd(*all_t, operator="SlotDirectory")
        for name, (shape, dtype) in specs.tensors.items():
            validate_directory_tensor(
                tensors[name],
                name=name,
                device=device,
                dtype=dtype,
                expected_shape=shape,
                check_mutable=False,
            )
        resolved_tier = (
            None
            if item_tier is None
            else validate_directory_tensor(
                item_tier,
                name="item_tier",
                device=device,
                dtype=torch.int32,
                expected_shape=(specs.num_items,),
                check_mutable=False,
            )
        )
        validate_cache_storage_disjoint(
            directories=tuple((k, tensors[k]) for k in pspec.fields),
            device_slabs=(),
            offsets=(("item_tier", resolved_tier),),
            is_fake=fake,
        )
        policy_fields = pspec.fields[len(_BASE_FIELDS) :]
        return cls._create(
            num_items=specs.num_items,
            num_resident=specs.num_resident,
            num_scratch=specs.num_scratch,
            policy=specs.policy,
            slot_base=resolved_base,
            item_to_slot=tensors["item_to_slot"],
            _slot_to_item=tensors["slot_to_item"],
            _scratch_items=tensors["scratch_items"],
            _policy_tensors=tuple(tensors[k] for k in policy_fields),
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
        pspec = _POLICY_SPECS[specs.policy]
        if specs.policy != "ewma" and item_tier is not None:
            raise ValueError("SlotDirectory item_tier is only supported for policy='ewma'")
        if item_to_slot is not None:
            require_strided(item_to_slot, name="item_to_slot")
        fake_init = is_fake_or_compiling(
            (item_to_slot, item_tier if isinstance(item_tier, torch.Tensor) else None)
        )
        dev = _resolve_empty_device(device, item_to_slot, item_tier, is_fake=fake_init)
        res_counts = validate_directory_tier_counts(
            tier_resident_counts, num_resident=specs.num_resident, policy=specs.policy
        )
        if len(res_counts) > 1 and item_tier is None:
            raise ValueError("multi-tier SlotDirectory requires item_tier")
        resolved_tier = _normalize_item_tier(
            item_tier, num_items=specs.num_items, num_tiers=len(res_counts), device=dev
        )
        res_list: list[int] | None = None
        if initial_resident_items is not None:
            res_list, _ = _validate_initial_ids(
                initial_resident_items,
                name="initial_resident_items",
                max_len=specs.num_resident,
                num_items=specs.num_items,
            )

        neg_one_fields = frozenset({"item_to_slot", "slot_to_item", "scratch_items", "s3_state"})
        tensors: dict[str, torch.Tensor] = {}
        for name, (shape, dtype) in specs.tensors.items():
            if name == "item_to_slot" and item_to_slot is not None:
                tensors[name] = item_to_slot
            elif name in neg_one_fields:
                tensors[name] = torch.full(shape, -1, dtype=dtype, device=dev)
            else:
                tensors[name] = torch.zeros(shape, dtype=dtype, device=dev)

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
        if dev.type == "meta":
            return directory
        used_slots: list[int] = []
        if res_list is not None:
            if res_list:
                directory._slot_to_item[: len(res_list)].copy_(
                    torch.tensor(res_list, dtype=torch.int32, device=dev)
                )
            used_slots = [idx for idx, item in enumerate(res_list) if item >= 0]
            if used_slots:
                res_items = torch.tensor(
                    [res_list[s] for s in used_slots], dtype=torch.int64, device=dev
                )
                slots_t = torch.tensor(used_slots, dtype=torch.int32, device=dev)
                directory.item_to_slot.index_copy_(0, res_items, slots_t + directory.slot_base)
        pspec.init_state(
            directory._policy_tensors,
            num_resident=directory.num_resident,
            res_list=res_list,
            used_slots=used_slots,
        )
        return directory

    def clear_scratch_(self) -> None:
        """Clear scratch slot mappings while keeping resident slots and policy state intact."""
        _clear_slot_owners(
            self.item_to_slot,
            self._scratch_items,
            num_items=self.num_items,
            base_slot=self.slot_base + self.num_resident,
        )
        _POLICY_SPECS[self.policy].clear_scratch_hook(self._policy_tensors)

    def reset_scores_(self) -> None:
        """Reset policy metadata (EWMA scores/stamps or S3-FIFO freqs/ghost) keeping residency."""
        _POLICY_SPECS[self.policy].reset_scores(
            self._policy_tensors, num_resident=self.num_resident
        )

    def copy_scores_from_(self, other: SlotDirectory) -> None:
        """Copy inverse-scaled EWMA scores and scale state from another ``SlotDirectory``.

        Preserves relative EWMA continuity across rebuilt directories (for example, after
        shifting multi-tier ``tier_resident_counts`` or ``num_resident``) without disturbing
        this directory's residency, empty-slot cursor, or step/pin metadata. Supported for
        ``policy='ewma'`` only; performs zero host readbacks or syncs.
        """
        if not isinstance(other, SlotDirectory):
            raise TypeError(
                "SlotDirectory.copy_scores_from_ requires a SlotDirectory, "
                f"got {type(other).__name__}"
            )
        if self.policy != "ewma" or other.policy != "ewma":
            raise ValueError(
                "SlotDirectory.copy_scores_from_ is only supported for policy='ewma', "
                f"got dst={self.policy!r}, src={other.policy!r}"
            )
        if self.num_items != other.num_items:
            raise ValueError(
                "SlotDirectory.copy_scores_from_: num_items mismatch "
                f"({self.num_items} != {other.num_items})"
            )
        if self.device != other.device:
            raise ValueError(
                "SlotDirectory.copy_scores_from_: device mismatch "
                f"({self.device} != {other.device})"
            )
        dst_ewma, dst_state = self._policy_tensors
        src_ewma, src_state = other._policy_tensors
        reject_autograd(dst_ewma, src_ewma, operator="SlotDirectory.copy_scores_from_")
        if not is_fake_or_compiling((dst_ewma, dst_state)):
            check_tensor_mutability(dst_ewma, name="ewma")
            check_tensor_mutability(dst_state, name="ewma_state")
        if self is other:
            return
        other._check_disjoint_from(("dst.ewma", dst_ewma), ("dst.ewma_state", dst_state))
        dst_ewma.copy_(src_ewma)
        dst_state[1:2].copy_(src_state[1:2])

    def reset_(self) -> None:
        """Reset policy state and clear both scratch and resident slot mappings."""
        self.reset_scores_()
        self.clear_scratch_()
        _clear_slot_owners(
            self.item_to_slot,
            self._slot_to_item,
            num_items=self.num_items,
            base_slot=self.slot_base,
        )
        _POLICY_SPECS[self.policy].reset_empty(self._policy_tensors, self.num_resident)

    def _check_disjoint_from(self, *named_tensors: tuple[str, torch.Tensor | None]) -> None:
        fields = _POLICY_SPECS[self.policy].fields
        owned: tuple[tuple[str, torch.Tensor], ...] = (
            *zip(fields, self.directory_tensors(), strict=True),
            *(
                (name, t)
                for name, t in (("item_tier", self.item_tier), ("tier_ranges", self._tier_ranges))
                if t is not None
            ),
        )
        fake = is_fake_or_compiling((*(t for _, t in owned), *(t for _, t in named_tensors)))
        validate_cache_storage_disjoint(
            directories=owned, device_slabs=(), offsets=named_tensors, is_fake=fake
        )

    def invalidate_(self, items: Sequence[int] | torch.Tensor) -> None:
        """Invalidate individual logical item IDs and reclaim vacated resident slots in-place.

        Step-boundary operation supported for both ``policy='s3_fifo'`` and ``policy='ewma'``
        with zero host readbacks. Clears matching resident and scratch mappings owned by this
        directory, reclaims vacated S3-FIFO slots onto the free stack (compacting Small/Main
        rings and clearing matching Ghost entries) or lowers the EWMA empty-slot cursor and
        zeros EWMA scores so recycled IDs start cold. Empty inputs, duplicates, and IDs not
        currently tracked are safe no-ops; matching :meth:`commit_resident_`, Python sequences
        validate bounds ``[0, num_items)`` while GPU tensors treat out-of-range sentinels
        (such as ``-1`` padding) as GPU-side no-ops.
        """
        dev = self.device
        pspec = _POLICY_SPECS[self.policy]
        items_t = _validate_index_input(
            items,
            name="items",
            upper=self.num_items,
            device=dev,
            operator="SlotDirectory.invalidate_",
            allow_duplicates=True,
        )
        dir_tensors = self.directory_tensors()
        reject_autograd(*dir_tensors, operator="SlotDirectory.invalidate_")
        if not is_fake_or_compiling((*dir_tensors, items_t)):
            for name, tensor in zip(pspec.fields, dir_tensors, strict=True):
                check_tensor_mutability(tensor, name=name)
        self._check_disjoint_from(("items", items_t))
        if items_t.shape[0] == 0:
            return

        items_i64 = items_t.to(torch.int64)
        items_i32 = items_t.to(torch.int32)
        valid = (items_i64 >= 0) & (items_i64 < self.num_items)
        safe_items = torch.where(valid, items_i64, 0)
        cur_slot = self.item_to_slot.index_select(0, safe_items).to(torch.int64)

        res_end = self.slot_base + self.num_resident
        in_res = valid & (cur_slot >= self.slot_base) & (cur_slot < res_end)
        if self.num_resident > 0:
            res_local = cur_slot - self.slot_base
            safe_res = torch.where(in_res, res_local, 0)
            cur_occ = self._slot_to_item.index_select(0, safe_res)
            clear_res = in_res & (cur_occ == items_i32)
            _scatter_amin_clear_(self._slot_to_item, safe_res, cur_occ, clear_res, -1)
        else:
            res_local = torch.zeros_like(cur_slot)
            clear_res = torch.zeros_like(valid)

        in_scr = valid & (cur_slot >= res_end) & (cur_slot < res_end + self.num_scratch)
        if self.num_scratch > 0:
            safe_scr = torch.where(in_scr, cur_slot - res_end, 0)
            cur_scr = self._scratch_items.index_select(0, safe_scr)
            clear_scr = in_scr & (cur_scr == items_i32)
            _scatter_amin_clear_(self._scratch_items, safe_scr, cur_scr, clear_scr, -1)
        else:
            clear_scr = torch.zeros_like(valid)

        _scatter_amin_clear_(
            self.item_to_slot, safe_items, cur_slot.to(torch.int32), clear_res | clear_scr, -1
        )

        if self.policy == "ewma":
            ewma, ewma_state = self._policy_tensors
            _invalidate_ewma(
                ewma,
                ewma_state,
                num_resident=self.num_resident,
                valid=valid,
                safe_items=safe_items,
                clear_res=clear_res,
                res_local=res_local,
            )
        else:
            _, s3_state, _, s3_stamp = self._policy_tensors
            _invalidate_s3_fifo(
                s3_state,
                s3_stamp,
                num_items=self.num_items,
                num_resident=self.num_resident,
                slot_to_item=self._slot_to_item,
                items_i32=items_i32,
                valid=valid,
                safe_items=safe_items,
                clear_res=clear_res,
            )

    def commit_resident_(
        self,
        items: Sequence[int] | torch.Tensor,
        resident_slots: Sequence[int] | torch.Tensor,
    ) -> None:
        """Atomically record caller-transferred resident placements (``policy='ewma'`` only)."""
        if self.policy != "ewma":
            raise ValueError(
                "SlotDirectory.commit_resident_ is only supported for policy='ewma'; "
                "use initial_resident_items or cache_plan_put_ for policy='s3_fifo'"
            )
        dev = self.device
        items_t = _validate_index_input(
            items,
            name="items",
            upper=self.num_items,
            device=dev,
            operator="SlotDirectory.commit_resident_",
        )
        slots_t = _validate_index_input(
            resident_slots,
            name="resident_slots",
            upper=self.num_resident,
            device=dev,
            operator="SlotDirectory.commit_resident_",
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

        items_i64, items_i32 = items_t.to(torch.int64), items_t.to(torch.int32)
        slots_i64, slots_i32 = slots_t.to(torch.int64), slots_t.to(torch.int32)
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
        self.item_to_slot.scatter_reduce_(
            0,
            safe_occ,
            torch.where(
                occ_valid & (cur_occ_slot == (slots_i32 + self.slot_base)),
                torch.full_like(cur_occ_slot, -1),
                cur_occ_slot,
            ),
            reduce="amin",
            include_self=True,
        )

        res_end = self.slot_base + self.num_resident
        if self.num_scratch > 0:
            was_scr = (
                pair_valid & (old_e_slot >= res_end) & (old_e_slot < res_end + self.num_scratch)
            )
            safe_scr = torch.where(was_scr, old_e_slot - res_end, 0)
            cur_scr = self._scratch_items.index_select(0, safe_scr)
            self._scratch_items.scatter_reduce_(
                0,
                safe_scr,
                torch.where(
                    was_scr & (cur_scr == items_i32), torch.full_like(cur_scr, -1), cur_scr
                ),
                reduce="amin",
                include_self=True,
            )

        was_res = pair_valid & (old_e_slot >= self.slot_base) & (old_e_slot < res_end)
        old_res_local = old_e_slot - self.slot_base
        safe_res = torch.where(was_res, old_res_local, 0)
        cur_res = self._slot_to_item.index_select(0, safe_res)
        self._slot_to_item.scatter_reduce_(
            0,
            safe_res,
            torch.where(was_res & (cur_res == items_i32), torch.full_like(cur_res, -1), cur_res),
            reduce="amin",
            include_self=True,
        )
        min_vacated = torch.where(was_res, old_res_local, self.num_resident).amin().view(1)
        ewma_state[2:3].copy_(torch.minimum(ewma_state[2:3], min_vacated))

        # Clear valid targets to -1 before amax-writing so invalid GPU sentinels stay exact no-ops.
        for dst_t, safe_idx, new_vals in (
            (self._slot_to_item, safe_slots, items_i32),
            (self.item_to_slot, safe_items, slots_i32 + self.slot_base),
        ):
            cur_t = dst_t.index_select(0, safe_idx)
            neg_one = torch.full_like(cur_t, -1)
            dst_t.scatter_reduce_(
                0,
                safe_idx,
                torch.where(pair_valid, neg_one, cur_t),
                reduce="amin",
                include_self=True,
            )
            dst_t.scatter_reduce_(
                0,
                safe_idx,
                torch.where(pair_valid, new_vals, neg_one),
                reduce="amax",
                include_self=True,
            )

    def directory_tensors(self) -> tuple[torch.Tensor, ...]:
        """Return internal directory tensors in canonical op-argument order."""
        return (
            self.item_to_slot,
            self._slot_to_item,
            self._scratch_items,
            *self._policy_tensors,
        )


_SLOT_DIRECTORY_FIELD_DEFAULTS: tuple[tuple[str, object], ...] = tuple(
    (f.name, f.default) for f in dataclass_fields(SlotDirectory)
)


@dataclass(frozen=True, slots=True)
class HostMailboxSpecs:
    """Exact byte layout, alignment, and tensor shapes for a caller-owned ``HostMailbox`` ring.

    Each ring slot starts with 4 isolated 64-byte cachelines (GPU->CPU ``req_seq`` + header,
    CPU->GPU ``ack_seq`` + ``status``, GPU->CPU ``done_seq``, CPU->GPU ``free_gen``), followed
    by 64-byte-aligned ``fetch_items``, ``evict_items``, ``src_ptrs[max_slabs, max_items]``,
    and ``dst_ptrs[max_slabs, max_items]`` arrays.
    """

    num_slots: int
    max_items: int
    max_slabs: int
    alignment_bytes: int
    slot_bytes: int
    ring_bytes: int
    state_shape: tuple[int]
    state_dtype: torch.dtype
    scratch_ptrs_shape: tuple[int, int]
    scratch_ptrs_dtype: torch.dtype
    off_req_seq: int
    off_num_fetch: int
    off_num_evict: int
    off_num_slabs: int
    off_tag: int
    off_flags: int
    off_promoted_mask: int
    off_ack_seq: int
    off_status: int
    off_done_seq: int
    off_free_gen: int
    off_fetch_items: int
    off_evict_items: int
    off_src_ptrs: int
    off_dst_ptrs: int


def host_mailbox_specs(
    *,
    num_slots: int = 2,
    max_items: int = 64,
    max_slabs: int = 3,
) -> HostMailboxSpecs:
    """Return exact mapped host ring byte layout and GPU control shapes for ``HostMailbox``."""
    n_slots, m_items, m_slabs = validate_host_mailbox_specs_args(
        num_slots=num_slots, max_items=max_items, max_slabs=max_slabs
    )
    off_evict, off_src, off_dst, slot_bytes = host_mailbox_slot_layout(m_items, m_slabs)
    return HostMailboxSpecs(
        num_slots=n_slots,
        max_items=m_items,
        max_slabs=m_slabs,
        alignment_bytes=HOST_MAILBOX_ALIGNMENT,
        slot_bytes=slot_bytes,
        ring_bytes=n_slots * slot_bytes,
        state_shape=(HOST_MAILBOX_STATE_ELEMENTS,),
        state_dtype=torch.int64,
        scratch_ptrs_shape=(2 * m_slabs, m_items),
        scratch_ptrs_dtype=torch.int64,
        off_req_seq=HOST_MAILBOX_OFF_REQ_SEQ,
        off_num_fetch=HOST_MAILBOX_OFF_NUM_FETCH,
        off_num_evict=HOST_MAILBOX_OFF_NUM_EVICT,
        off_num_slabs=HOST_MAILBOX_OFF_NUM_SLABS,
        off_tag=HOST_MAILBOX_OFF_TAG,
        off_flags=HOST_MAILBOX_OFF_FLAGS,
        off_promoted_mask=HOST_MAILBOX_OFF_PROMOTED_MASK,
        off_ack_seq=HOST_MAILBOX_OFF_ACK_SEQ,
        off_status=HOST_MAILBOX_OFF_STATUS,
        off_done_seq=HOST_MAILBOX_OFF_DONE_SEQ,
        off_free_gen=HOST_MAILBOX_OFF_FREE_GEN,
        off_fetch_items=HOST_MAILBOX_OFF_FETCH_ITEMS,
        off_evict_items=off_evict,
        off_src_ptrs=off_src,
        off_dst_ptrs=off_dst,
    )


class HostMailbox:
    """Validated GPU-side handle over a caller-owned mapped host mailbox ring.

    The caller owns the mapped host ring allocation (sized ``specs.ring_bytes``, 64-byte aligned,
    zero-initialized; allocated with ``cudaHostAllocMapped`` on CUDA or ``hipHostMallocCoherent``
    on ROCm/HIP) and runs a host polling worker over it.

    Single-stream ownership: a ``HostMailbox`` owns one GPU ``state[4]`` and one ``scratch_ptrs``
    buffer, so concurrent GPU streams must each own a separate ``HostMailbox``. Setting
    ``specs.num_slots >= 2`` pipelines back-to-back exchanges on that single stream against CPU
    post-``done_seq`` cleanup (bounce drain / pin release) on earlier ring slots.

    Once ``status`` latches nonzero (timeout or host error sentinel), the mailbox is permanently
    poisoned and subsequent launches short-circuit immediately so captured CUDA/HIP Graphs never
    hang or trip Windows WDDM TDR.
    """

    __slots__ = ("_device", "_ring_ptr", "_scratch_ptrs", "_specs", "_state", "_timeout_ns")

    def __init__(
        self,
        *,
        device: torch.device | str | int,
        ring_ptr: torch.Tensor,
        specs: HostMailboxSpecs,
        state: torch.Tensor | None = None,
        scratch_ptrs: torch.Tensor | None = None,
        timeout_ns: int | None = None,
    ) -> None:
        if not isinstance(specs, HostMailboxSpecs):
            raise TypeError(f"specs must be a HostMailboxSpecs, got {type(specs).__name__}")
        all_t: tuple[torch.Tensor | None, ...] = (ring_ptr, state, scratch_ptrs)
        fake = is_fake_or_compiling(all_t)
        resolved_device = resolve_device_arg(device, operator="HostMailbox", is_fake=fake)
        reject_autograd(*all_t, operator="HostMailbox")
        if not fake and resolved_device.type == "cuda":
            require_supported_device(resolved_device, operator="HostMailbox")

        validated_ring = validate_directory_tensor(
            ring_ptr,
            name="ring_ptr",
            device=resolved_device,
            dtype=torch.int64,
            expected_shape=(1,),
            check_mutable=False,
        )
        validated_state = (
            torch.zeros(specs.state_shape, dtype=specs.state_dtype, device=resolved_device)
            if state is None
            else validate_directory_tensor(
                state,
                name="state",
                device=resolved_device,
                dtype=specs.state_dtype,
                expected_shape=specs.state_shape,
                check_mutable=not fake,
            )
        )
        validated_scratch = (
            torch.zeros(
                specs.scratch_ptrs_shape, dtype=specs.scratch_ptrs_dtype, device=resolved_device
            )
            if scratch_ptrs is None
            else validate_directory_tensor(
                scratch_ptrs,
                name="scratch_ptrs",
                device=resolved_device,
                dtype=specs.scratch_ptrs_dtype,
                expected_shape=specs.scratch_ptrs_shape,
                check_mutable=not fake,
            )
        )
        validate_cache_storage_disjoint(
            directories=(("state", validated_state), ("scratch_ptrs", validated_scratch)),
            device_slabs=(),
            offsets=(("ring_ptr", validated_ring),),
            is_fake=fake,
        )
        resolved_timeout = (
            default_mailbox_timeout_ns()
            if timeout_ns is None
            else require_int_in_range(timeout_ns, name="timeout_ns", minimum=0, maximum=INT64_MAX)
        )

        self._device = resolved_device
        self._specs = specs
        self._ring_ptr = validated_ring
        self._state = validated_state
        self._scratch_ptrs = validated_scratch
        self._timeout_ns = resolved_timeout

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def specs(self) -> HostMailboxSpecs:
        return self._specs

    @property
    def ring_ptr(self) -> torch.Tensor:
        """Return the ``int64[1]`` GPU tensor holding the mapped host ring device pointer."""
        return self._ring_ptr

    @property
    def state(self) -> torch.Tensor:
        """Return local ``[seq, arrive, status, active_seq]`` GPU state."""
        return self._state

    @property
    def status(self) -> torch.Tensor:
        """Return a zero-copy ``int64[1]`` device view of the fault/timeout poison latch slot."""
        return self._state[2:3]

    @property
    def scratch_ptrs(self) -> torch.Tensor:
        """Return the GPU-cached ``int64[2 * max_slabs, max_items]`` indirect pointer scratch."""
        return self._scratch_ptrs

    @property
    def timeout_ns(self) -> int:
        return self._timeout_ns


__all__ = [
    "EWMA_SLOT_DIRECTORY_FIELDS",
    "S3_FIFO_META_LEN",
    "S3_FIFO_SLOT_DIRECTORY_FIELDS",
    "SLOT_BYTES_ALIGNMENT",
    "CachePolicy",
    "HostMailbox",
    "HostMailboxSpecs",
    "SlotDirectory",
    "SlotDirectorySpecs",
    "host_mailbox_specs",
    "slot_directory_storage_specs",
]
