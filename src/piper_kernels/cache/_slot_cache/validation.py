"""Compile-safe metadata, alignment, mailbox, and target validation for ``cache``.

Kept Triton-, ``@jit``-, ``device_context``-, and ``dispatch``-free so portable CPU and offline
checks work without importing Triton or GPU backends.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterable, Sequence, Sized

import torch

from piper_kernels._triton.targets import (
    SUPPORTED_AMD_ARCHITECTURES,
    SUPPORTED_NVIDIA_ARCHITECTURES,
    AcceleratorTarget,
)
from piper_kernels._validation import (
    INT64_MAX,
    check_tensor_mutability,
    is_fake_or_compiling,
    reject_autograd,
    require_int_in_range,
    require_strided,
    tensors_may_overlap,
    validate_finite_float,
)

from .contracts import (
    EWMA_META_LEN,
    EWMA_RENORM_THRESH,
    EWMA_SAMPLE_K,
    EXCHANGE_PHASE_COMPLETE,
    EXCHANGE_PHASE_SUBMIT,
    EXCHANGE_PHASE_SYNC,
    HOST_MAILBOX_ALIGNMENT,
    HOST_MAILBOX_LINUX_DEFAULT_TIMEOUT_NS,
    HOST_MAILBOX_MAX_ITEMS,
    HOST_MAILBOX_MAX_SLABS,
    HOST_MAILBOX_MAX_SLOTS,
    HOST_MAILBOX_MIN_ITEMS,
    HOST_MAILBOX_MIN_SLOTS,
    HOST_MAILBOX_OFF_FETCH_ITEMS,
    HOST_MAILBOX_STATE_ELEMENTS,
    HOST_MAILBOX_WINDOWS_DEFAULT_TIMEOUT_NS,
    S3_FIFO_META_LEN,
    ExchangeSlabOperands,
)

INT32_MIN = -(1 << 31)
INT32_MAX = (1 << 31) - 1
SLOT_BYTES_ALIGNMENT = 4
_SUPPORTED_ID_DTYPES = (torch.int32, torch.int64)


def align_up(value: int, alignment: int) -> int:
    """Round ``value`` up to the next multiple of ``alignment``."""
    return ((value + alignment - 1) // alignment) * alignment


def default_mailbox_timeout_ns() -> int:
    """Return the platform-safe default ``HostMailbox`` poll timeout in nanoseconds."""
    if sys.platform == "win32":
        return HOST_MAILBOX_WINDOWS_DEFAULT_TIMEOUT_NS
    return HOST_MAILBOX_LINUX_DEFAULT_TIMEOUT_NS


def is_symbolic_or_meta(
    tensors: Sequence[torch.Tensor | None],
    *,
    device: torch.device | None = None,
) -> bool:
    """Return True when tracing under Dynamo, ``FakeTensorMode``, or ``meta`` tensors."""
    return (
        is_fake_or_compiling(tensors)
        or (device is not None and device.type == "meta")
        or any(isinstance(t, torch.Tensor) and t.device.type == "meta" for t in tensors)
    )


def _check(cond: bool | torch.SymBool, msg: str, *, is_fake: bool) -> None:
    if is_fake and isinstance(cond, torch.SymBool):
        torch._check(cond, lambda: msg)
    elif not cond:
        raise ValueError(msg)


def require_bool(value: object, *, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def validate_int_in_range(
    value: object, *, name: str, minimum: int, maximum: int = INT64_MAX
) -> int | torch.SymInt:
    """Validate an integer or ``SymInt`` within ``[minimum, maximum]``."""
    return require_int_in_range(
        value, name=name, minimum=minimum, maximum=maximum, allow_symint=True
    )


def require_positive_aligned_bytes(
    value: object, *, name: str, maximum: int = INT64_MAX
) -> int | torch.SymInt:
    resolved = validate_int_in_range(
        value, name=name, minimum=SLOT_BYTES_ALIGNMENT, maximum=maximum
    )
    sym = isinstance(resolved, torch.SymInt) or torch.compiler.is_compiling()
    _check(
        resolved % SLOT_BYTES_ALIGNMENT == 0,
        f"{name} must be a multiple of {SLOT_BYTES_ALIGNMENT} bytes",
        is_fake=sym,
    )
    return resolved


def _require_nonempty_sequence(value: object, *, name: str) -> tuple[object, ...]:
    if (
        isinstance(value, (str, bytes, torch.Tensor))
        or not isinstance(value, Iterable)
        or not isinstance(value, Sized)
    ):
        raise TypeError(f"{name} must be a non-empty sequence of integers")
    seq = tuple(value)
    if not seq:
        raise ValueError(f"{name} must be non-empty")
    return seq


def require_supported_device(device: torch.device, *, operator: str) -> None:
    if sys.platform not in ("linux", "win32"):
        raise ValueError(f"{operator}: unsupported platform {sys.platform!r}")
    if device.type != "cuda":
        raise ValueError(f"{operator}: requires a CUDA or ROCm GPU, got {device}")
    try:
        target = AcceleratorTarget.from_device(device)
    except (AssertionError, RuntimeError) as error:
        raise ValueError(f"{operator}: unable to query target for {device}: {error}") from error
    if not target.is_supported:
        nv = "/".join(SUPPORTED_NVIDIA_ARCHITECTURES)
        amd = "/".join(SUPPORTED_AMD_ARCHITECTURES)
        raise ValueError(
            f"{operator}: unsupported accelerator {target.architecture!r} "
            f"(requires NVIDIA {nv} or AMD {amd})"
        )


def resolve_device_arg(
    device: torch.device | str | int, *, operator: str, is_fake: bool = False
) -> torch.device:
    """Normalize a GPU or meta device argument without triggering host syncs."""
    if isinstance(device, bool):
        raise TypeError(f"{operator}: device must be torch.device, str, or int, got bool")
    if isinstance(device, int):
        if device < 0:
            raise ValueError(f"{operator}: device index must be >= 0, got {device}")
        dev = torch.device("cuda", device)
    elif isinstance(device, (str, torch.device)):
        dev = torch.device(device)
    else:
        raise TypeError(
            f"{operator}: device must be torch.device, str, or int, got {type(device).__name__}"
        )
    if dev.type not in ("cuda", "meta"):
        raise ValueError(f"{operator}: requires a CUDA/ROCm GPU or meta device, got {dev}")
    if dev.type == "cuda" and dev.index is None:
        dev = (
            torch.empty((0,), device=dev).device
            if (is_fake or torch.compiler.is_compiling())
            else torch.device("cuda", torch.cuda.current_device())
        )
    return dev


def _validate_op_preamble(
    tensors: tuple[torch.Tensor | None, ...],
    *,
    device: torch.device,
    operator: str,
) -> bool:
    fake = is_symbolic_or_meta(tensors, device=device)
    reject_autograd(*tensors, operator=operator)
    if device.type not in ("cuda", "meta"):
        raise ValueError(f"{operator} requires a CUDA or ROCm GPU, got {device}")
    if not fake and device.type == "cuda":
        require_supported_device(device, operator=operator)
    return fake


def _validate_slab_layout(
    checked: torch.Tensor,
    offsets: object,
    *,
    name: str,
    slot_bytes: int | torch.SymInt | None,
    expected_slots: int | None,
    is_fake: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, int, int | torch.SymInt, int]:
    if offsets is None:
        if checked.ndim != 2:
            raise ValueError(
                f"{name} without offsets must be 2-D uint8 [num_slots, slot_bytes], "
                f"got {tuple(checked.shape)}"
            )
        num_slots = checked.shape[0]
        inferred = require_positive_aligned_bytes(checked.shape[1], name=f"{name}.shape[1]")
        if slot_bytes is not None:
            _check(inferred == slot_bytes, f"{name} slot width mismatch", is_fake=is_fake)
        _check(checked.stride(1) == 1, f"{name} last dimension must be contiguous", is_fake=is_fake)
        row_stride = (
            checked.stride(0)
            if is_fake
            else (int(checked.stride(0)) if int(num_slots) > 1 else int(inferred))
        )
        if (
            not is_fake
            and int(num_slots) > 1
            and (row_stride < int(inferred) or row_stride % SLOT_BYTES_ALIGNMENT != 0)
        ):
            raise ValueError(
                f"{name} stride(0)={row_stride} must be >= {inferred} and "
                f"{SLOT_BYTES_ALIGNMENT}-byte aligned"
            )
        if expected_slots is not None:
            _check(num_slots == expected_slots, f"{name} slot count mismatch", is_fake=is_fake)
        return checked, None, num_slots, inferred, row_stride

    if slot_bytes is None:
        raise ValueError(f"{name} with 1-D offsets requires explicit slot_bytes")
    resolved_bytes = require_positive_aligned_bytes(slot_bytes, name=f"{name}.slot_bytes")
    if checked.ndim != 1 or not checked.is_contiguous():
        raise ValueError(f"{name} with offsets must be a contiguous 1-D uint8 arena")
    off = require_strided(offsets, name=f"{name}_offsets")
    if off.dtype is not torch.int64 or off.ndim != 1 or not off.is_contiguous():
        raise ValueError(f"{name}_offsets must be contiguous 1-D int64")
    if expected_slots is not None:
        _check(off.shape[0] == expected_slots, f"{name}_offsets length mismatch", is_fake=is_fake)
    return checked, off, off.shape[0], resolved_bytes, 0


def validate_slab_side(
    tensor: object,
    offsets: object,
    *,
    name: str,
    expected_device: torch.device,
    slot_bytes: int | torch.SymInt | None,
    expected_slots: int | None,
    check_mutable: bool,
    is_fake: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, int, int | torch.SymInt, int]:
    """Validate one GPU ``uint8`` slab or put-source staging tensor."""
    checked = require_strided(tensor, name=name)
    if checked.dtype is not torch.uint8:
        raise ValueError(f"{name} must have dtype uint8, got {checked.dtype}")
    if checked.device != expected_device:
        raise ValueError(f"{name} must be on {expected_device}, got {checked.device}")
    if check_mutable:
        check_tensor_mutability(checked, name=name)
    if not is_fake:
        if checked.storage_offset() % SLOT_BYTES_ALIGNMENT != 0:
            raise ValueError(f"{name} storage offset must be {SLOT_BYTES_ALIGNMENT}-byte aligned")
        if checked.numel() > 0 and checked.data_ptr() % SLOT_BYTES_ALIGNMENT != 0:
            raise ValueError(f"{name} data pointer must be {SLOT_BYTES_ALIGNMENT}-byte aligned")
    return _validate_slab_layout(
        checked,
        offsets,
        name=name,
        slot_bytes=slot_bytes,
        expected_slots=expected_slots,
        is_fake=is_fake,
    )


def validate_directory_tensor(
    tensor: object,
    *,
    name: str,
    device: torch.device,
    dtype: torch.dtype,
    expected_shape: tuple[int | torch.SymInt, ...],
    check_mutable: bool = True,
) -> torch.Tensor:
    checked = require_strided(tensor, name=name)
    if checked.device != device:
        raise ValueError(f"{name} must be on {device}, got {checked.device}")
    if checked.dtype is not dtype:
        raise ValueError(f"{name} must have dtype {dtype}, got {checked.dtype}")
    if tuple(checked.shape) != expected_shape:
        raise ValueError(f"{name} must have shape {expected_shape}, got {tuple(checked.shape)}")
    if not checked.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    if check_mutable:
        check_tensor_mutability(checked, name=name)
    return checked


def ewma_state_len(num_resident: int, num_scratch: int) -> int:
    """Return packed ``ewma_state`` ``int64`` length for ``(num_resident, num_scratch)``."""
    return EWMA_META_LEN + num_resident + num_scratch


def s3_fifo_ring_layout(num_resident: int) -> tuple[int, int, int, int]:
    """Return ``(small_cap, main_cap, ghost_cap, rings_len)`` for ``policy='s3_fifo'``."""
    if num_resident <= 0:
        return 0, 0, 0, 0
    if num_resident == 1:
        return 0, 1, 0, 2
    small_cap = max(1, num_resident // 10)
    main_cap = num_resident - small_cap
    return small_cap, main_cap, main_cap, 2 * num_resident + main_cap


def s3_fifo_state_len(num_items: int, num_resident: int) -> int:
    """Return packed ``s3_state`` ``int32`` length for ``(num_items, num_resident)``."""
    _, _, _, rings_len = s3_fifo_ring_layout(num_resident)
    return S3_FIFO_META_LEN + rings_len + num_items


def host_mailbox_slot_layout(max_items: int, max_slabs: int) -> tuple[int, int, int, int, int]:
    """Return ``(off_evict, off_promoted, off_src, off_dst, slot_bytes)`` (all 64B-aligned)."""
    items_bytes = align_up(4 * max_items, HOST_MAILBOX_ALIGNMENT)
    promoted_bytes = align_up(max_items, HOST_MAILBOX_ALIGNMENT)
    ptrs_bytes = align_up(8 * max_slabs * max_items, HOST_MAILBOX_ALIGNMENT)
    off_evict = HOST_MAILBOX_OFF_FETCH_ITEMS + items_bytes
    off_promoted = off_evict + items_bytes
    off_src = off_promoted + promoted_bytes
    off_dst = off_src + ptrs_bytes
    return off_evict, off_promoted, off_src, off_dst, off_dst + ptrs_bytes


def validate_host_mailbox_specs_args(
    *, num_slots: int, max_items: int, max_slabs: int, allow_symint: bool = False
) -> tuple[int, int, int]:
    """Validate ``host_mailbox_specs`` parameters (concrete or symbolic)."""
    n_slots = require_int_in_range(
        num_slots,
        name="num_slots",
        minimum=HOST_MAILBOX_MIN_SLOTS,
        maximum=HOST_MAILBOX_MAX_SLOTS,
        allow_symint=allow_symint,
    )
    m_items = require_int_in_range(
        max_items,
        name="max_items",
        minimum=HOST_MAILBOX_MIN_ITEMS,
        maximum=HOST_MAILBOX_MAX_ITEMS,
        allow_symint=allow_symint,
    )
    if not isinstance(m_items, torch.SymInt) and (m_items & (m_items - 1)) != 0:
        raise ValueError(f"max_items must be a power of two, got {m_items}")
    m_slabs = require_int_in_range(
        max_slabs,
        name="max_slabs",
        minimum=1,
        maximum=HOST_MAILBOX_MAX_SLABS,
        allow_symint=allow_symint,
    )
    return n_slots, m_items, m_slabs


def validate_slot_range_int32(slot_base: int, num_dev_slots: int) -> None:
    """Ensure ``slot_base + num_dev_slots - 1`` fits in signed 32-bit slot indices."""
    validate_int_in_range(slot_base, name="slot_base", minimum=0, maximum=INT32_MAX)
    validate_int_in_range(
        num_dev_slots, name="num_resident + num_scratch", minimum=1, maximum=INT32_MAX
    )
    sym = (
        isinstance(slot_base, torch.SymInt)
        or isinstance(num_dev_slots, torch.SymInt)
        or torch.compiler.is_compiling()
    )
    _check(
        slot_base + num_dev_slots - 1 <= INT32_MAX,
        "slot_base + num_resident + num_scratch - 1 must fit in signed int32",
        is_fake=sym,
    )


def _check_disjoint_from_group(
    name: str, tensor: torch.Tensor, group: Sequence[tuple[str, torch.Tensor]]
) -> None:
    for other_name, other_t in group:
        if tensors_may_overlap(tensor, other_t):
            raise ValueError(f"{name} must not alias {other_name} in storage")


def validate_cache_storage_disjoint(
    *,
    directories: tuple[tuple[str, torch.Tensor], ...],
    device_slabs: tuple[tuple[str, torch.Tensor, bool], ...],
    offsets: tuple[tuple[str, torch.Tensor | None], ...] = (),
    is_fake: bool,
) -> None:
    """Validate non-aliasing across mutable state tensors, read-only metadata, and slabs."""
    if is_fake:
        return
    ro = tuple((n, t) for n, t in offsets if t is not None)
    for i, (name_a, ten_a) in enumerate(directories):
        for name_b, ten_b in directories[i + 1 :]:
            if tensors_may_overlap(ten_a, ten_b):
                raise ValueError(f"{name_b} must not alias {name_a} in storage")
        for name_r, ten_r in ro:
            if tensors_may_overlap(ten_r, ten_a):
                raise ValueError(f"{name_r} must not alias {name_a} in storage")
    for i, (name_s, ten_s, idx_s) in enumerate(device_slabs):
        _check_disjoint_from_group(name_s, ten_s, directories)
        _check_disjoint_from_group(name_s, ten_s, ro)
        for name_o, ten_o, idx_o in device_slabs[:i]:
            if not (idx_s and idx_o) and tensors_may_overlap(ten_s, ten_o):
                raise ValueError(f"{name_s} must not alias {name_o} in storage")


def validate_decay(decay: float) -> float:
    resolved = validate_finite_float(
        decay, "decay must be finite", type_message="decay must be a real number"
    )
    sym = torch.compiler.is_compiling() or isinstance(resolved, torch.SymFloat)
    _check(resolved > 0.0, "decay must be in (0.0, 1.0]", is_fake=sym)
    _check(resolved <= 1.0, "decay must be in (0.0, 1.0]", is_fake=sym)
    return resolved


def validate_hysteresis(hysteresis: float) -> float:
    resolved = validate_finite_float(
        hysteresis, "hysteresis must be finite", type_message="hysteresis must be a real number"
    )
    sym = torch.compiler.is_compiling() or isinstance(resolved, torch.SymFloat)
    _check(resolved >= 0.0, "hysteresis must be >= 0.0", is_fake=sym)
    return resolved


def validate_id_tensor(
    ids: torch.Tensor, *, name: str, operator: str, device: torch.device
) -> torch.Tensor:
    """Validate an int32/int64 request or put item-ID tensor."""
    checked = require_strided(ids, name=name)
    reject_autograd(checked, operator=operator)
    if checked.dtype not in _SUPPORTED_ID_DTYPES:
        raise ValueError(f"{name} must have dtype int32 or int64, got {checked.dtype}")
    if checked.device != device:
        raise ValueError(f"{name} must be on {device}, got {checked.device}")
    return checked


def validate_directory_tier_counts(
    tier_resident_counts: object, *, num_resident: int, policy: str
) -> tuple[int, ...]:
    """Validate optional per-tier resident slot counts for a host-less ``SlotDirectory``."""
    if tier_resident_counts is None:
        return (num_resident,)
    res_raw = _require_nonempty_sequence(tier_resident_counts, name="tier_resident_counts")
    res_counts = tuple(
        require_int_in_range(v, name=f"tier_resident_counts[{i}]", minimum=0, maximum=INT32_MAX)
        for i, v in enumerate(res_raw)
    )
    if sum(res_counts) != num_resident:
        raise ValueError(
            f"sum(tier_resident_counts) ({sum(res_counts)}) must equal "
            f"num_resident ({num_resident})"
        )
    if len(res_counts) > 1 and policy != "ewma":
        raise ValueError(f"multi-tier SlotDirectory requires policy='ewma', got {policy!r}")
    return res_counts


def validate_item_subrange(
    item_offset: object,
    item_count: object,
    *,
    num_items: int | torch.SymInt,
    is_fake: bool,
) -> tuple[int | torch.SymInt, int | torch.SymInt]:
    """Validate local-to-global ID window ``[item_offset, item_offset + item_count)``."""
    off = validate_int_in_range(item_offset, name="item_offset", minimum=0, maximum=INT32_MAX)
    sym = (
        is_fake
        or isinstance(off, torch.SymInt)
        or isinstance(num_items, torch.SymInt)
        or torch.compiler.is_compiling()
    )
    _check(off <= num_items, "item_offset must be <= num_items", is_fake=sym)
    if item_count is None:
        return off, num_items - off
    cnt = validate_int_in_range(item_count, name="item_count", minimum=0, maximum=INT32_MAX)
    sym = sym or isinstance(cnt, torch.SymInt)
    _check(off + cnt <= num_items, "item_offset + item_count must be <= num_items", is_fake=sym)
    return off, cnt


def _sym_or_int_min(
    a: int | torch.SymInt, b: int | torch.SymInt, *, is_fake: bool
) -> int | torch.SymInt:
    return (
        torch.sym_min(a, b)
        if (is_fake or isinstance(a, torch.SymInt) or isinstance(b, torch.SymInt))
        else min(a, b)
    )


def _validate_1d_i32_tensor(
    tensor: torch.Tensor,
    *,
    name: str,
    device: torch.device,
    minimum: int = 0,
    check_mutable: bool = False,
) -> int | torch.SymInt:
    checked = require_strided(tensor, name=name)
    if checked.ndim != 1:
        raise ValueError(f"{name} must be 1-D int32, got shape {tuple(checked.shape)}")
    length = checked.shape[0]
    validate_int_in_range(length, name=f"{name}.shape[0]", minimum=minimum, maximum=INT32_MAX)
    validate_directory_tensor(
        checked,
        name=name,
        device=device,
        dtype=torch.int32,
        expected_shape=(length,),
        check_mutable=check_mutable,
    )
    return length


def _validate_tensor_specs(
    specs: tuple[tuple[str, torch.Tensor, torch.dtype, tuple[int | torch.SymInt, ...], bool], ...],
    *,
    device: torch.device,
) -> tuple[tuple[str, torch.Tensor], ...]:
    for name, tensor, dtype, shape, check_mut in specs:
        validate_directory_tensor(
            tensor,
            name=name,
            device=device,
            dtype=dtype,
            expected_shape=shape,
            check_mutable=check_mut,
        )
    return tuple((name, tensor) for name, tensor, _, _, _ in specs)


def _validate_plan_common(
    *,
    operator: str,
    ids: tuple[str, torch.Tensor],
    dir_specs: tuple[
        tuple[str, torch.Tensor, torch.dtype, tuple[int | torch.SymInt, ...], bool], ...
    ],
    outputs: tuple[
        tuple[str, torch.Tensor],
        tuple[tuple[str, torch.Tensor | None], ...],
        tuple[str, torch.Tensor],
    ],
    readonly_extras: tuple[tuple[str, torch.Tensor | None], ...],
    range_dims: tuple[int, int, int, int, int],
    min_cap_fn: Callable[
        [int | torch.SymInt, int | torch.SymInt, bool], tuple[int | torch.SymInt, str]
    ],
) -> tuple[torch.Tensor, int | torch.SymInt, int | torch.SymInt, bool]:
    """Shared validation core for EWMA fetch, EWMA waves, S3-FIFO fetch, and S3-FIFO put."""
    ids_name, ids_tensor = ids
    out_primary, out_siblings, out_count = outputs
    slot_base, num_resident, num_scratch, item_offset, item_count = range_dims
    item_to_slot = dir_specs[0][1]
    device = item_to_slot.device
    all_t: tuple[torch.Tensor | None, ...] = (
        ids_tensor,
        *(t for _, t, _, _, _ in dir_specs),
        out_primary[1],
        *(t for _, t in out_siblings),
        out_count[1],
        *(t for _, t in readonly_extras),
    )
    fake = _validate_op_preamble(all_t, device=device, operator=operator)
    checked_ids = validate_id_tensor(ids_tensor, name=ids_name, operator=operator, device=device)

    num_items = item_to_slot.shape[0]
    validate_int_in_range(num_items, name="num_items", minimum=1, maximum=INT32_MAX)
    validate_int_in_range(num_resident, name="num_resident", minimum=0, maximum=INT32_MAX)
    validate_int_in_range(num_scratch, name="num_scratch", minimum=0, maximum=INT32_MAX)
    validate_slot_range_int32(slot_base, num_resident + num_scratch)
    off, cnt = validate_item_subrange(item_offset, item_count, num_items=num_items, is_fake=fake)

    mut_dir = not fake
    checked_dir = _validate_tensor_specs(
        tuple((n, t, dt, sh, cm and mut_dir) for n, t, dt, sh, cm in dir_specs),
        device=device,
    )
    op_cap = _validate_1d_i32_tensor(
        out_primary[1], name=out_primary[0], device=device, check_mutable=mut_dir
    )
    active_outs: list[tuple[str, torch.Tensor]] = [out_primary]
    for sib_name, sib_t in out_siblings:
        if sib_t is None:
            continue
        validate_directory_tensor(
            sib_t,
            name=sib_name,
            device=device,
            dtype=torch.int32,
            expected_shape=(op_cap,),
            check_mutable=mut_dir,
        )
        active_outs.append((sib_name, sib_t))
    validate_directory_tensor(
        out_count[1],
        name=out_count[0],
        device=device,
        dtype=torch.int32,
        expected_shape=(1,),
        check_mutable=mut_dir,
    )
    active_outs.append(out_count)

    min_cap, cap_label = min_cap_fn(checked_ids.numel(), cnt, fake)
    _check(
        op_cap >= min_cap,
        f"{operator}: {out_primary[0]} length ({op_cap}) must be >= {cap_label} ({min_cap})",
        is_fake=fake,
    )
    validate_cache_storage_disjoint(
        directories=(*checked_dir, *active_outs),
        device_slabs=(),
        offsets=((ids_name, checked_ids), *readonly_extras),
        is_fake=fake,
    )
    return checked_ids, off, cnt, fake


def resolve_fetch_plan_limits(
    req_numel: int | torch.SymInt,
    item_count: int | torch.SymInt,
    *,
    num_resident: int | torch.SymInt,
    num_scratch: int | torch.SymInt,
    promote: bool,
    max_promote: int | torch.SymInt,
    max_ops: int | torch.SymInt = -1,
    is_fake: bool = False,
) -> tuple[int | torch.SymInt, int | torch.SymInt]:
    """Return ``(eff_max_promote, max_possible_ops)`` for ``cache_plan_fetch_``."""
    if not promote:
        eff_promote: int | torch.SymInt = 0
    else:
        eff_promote = _sym_or_int_min(req_numel, num_resident, is_fake=is_fake)
        if max_promote >= 0:
            eff_promote = _sym_or_int_min(eff_promote, max_promote, is_fake=is_fake)
    cap = _sym_or_int_min(
        _sym_or_int_min(req_numel, eff_promote + num_scratch, is_fake=is_fake),
        item_count,
        is_fake=is_fake,
    )
    if max_ops >= 0:
        cap = _sym_or_int_min(cap, max_ops, is_fake=is_fake)
    return eff_promote, cap


def _validate_directory_tier_metadata(
    item_tier: torch.Tensor | None,
    tier_ranges: torch.Tensor | None,
    *,
    num_items: int | torch.SymInt,
    device: torch.device,
    operator: str,
) -> None:
    if tier_ranges is not None:
        tr = require_strided(tier_ranges, name="tier_ranges")
        if (
            tr.device != device
            or tr.dtype is not torch.int32
            or tr.ndim != 2
            or tr.shape[0] != 2
            or tr.shape[1] < 1
            or not tr.is_contiguous()
        ):
            raise ValueError(
                f"{operator}: tier_ranges must be contiguous int32 [2, num_tiers] on {device}"
            )
        if int(tr.shape[1]) > 1 and item_tier is None:
            raise ValueError(f"{operator}: multi-tier tier_ranges requires item_tier")
    if item_tier is not None:
        validate_directory_tensor(
            item_tier,
            name="item_tier",
            device=device,
            dtype=torch.int32,
            expected_shape=(num_items,),
            check_mutable=False,
        )


def validate_directory_plan_inputs(  # noqa: PLR0913 - unified EWMA directory planner validator
    *,
    operator: str,
    requested_ids: torch.Tensor,
    item_to_slot: torch.Tensor,
    scratch_items: torch.Tensor,
    ewma: torch.Tensor,
    ewma_state: torch.Tensor,
    item_tier: torch.Tensor | None,
    out_fetch_items: torch.Tensor,
    out_num_ops: torch.Tensor,
    slot_base: int,
    item_offset: int,
    item_count: int,
    decay: float,
    slot_to_item: torch.Tensor | None = None,
    tier_ranges: torch.Tensor | None = None,
    out_dst_slots: torch.Tensor | None = None,
    out_evict_items: torch.Tensor | None = None,
    promote: bool = True,
    max_promote: int = -1,
    max_ops: int = -1,
    hysteresis: float = 0.0,
    num_resident: int = 0,
    num_tiers: int = 1,
    update_stats: bool = True,
) -> tuple[torch.Tensor, int | torch.SymInt, int | torch.SymInt, float, float, bool]:
    """Validate inputs for EWMA ``cache_plan_fetch_`` or ``cache_plan_waves_``."""
    resolved_decay = validate_decay(decay)
    is_fetch = out_dst_slots is not None
    if is_fetch:
        assert slot_to_item is not None
        require_bool(promote, name="promote")
        validate_int_in_range(max_promote, name="max_promote", minimum=-1)
        validate_int_in_range(max_ops, name="max_ops", minimum=-1)
        resolved_hyst = validate_hysteresis(hysteresis)
        n_res = slot_to_item.shape[0]
        mut_stats = True
    else:
        require_bool(update_stats, name="update_stats")
        validate_int_in_range(num_tiers, name="num_tiers", minimum=1, maximum=INT32_MAX)
        resolved_hyst = 0.0
        n_res = num_resident
        mut_stats = update_stats

    num_items = item_to_slot.shape[0]
    num_scratch = scratch_items.shape[0]
    _validate_directory_tier_metadata(
        item_tier, tier_ranges, num_items=num_items, device=item_to_slot.device, operator=operator
    )
    ewma_specs: list[
        tuple[str, torch.Tensor, torch.dtype, tuple[int | torch.SymInt, ...], bool]
    ] = [
        ("item_to_slot", item_to_slot, torch.int32, (num_items,), True),
    ]
    if slot_to_item is not None:
        ewma_specs.append(("slot_to_item", slot_to_item, torch.int32, (n_res,), True))
    ewma_specs.extend(
        (
            ("scratch_items", scratch_items, torch.int32, (num_scratch,), True),
            ("ewma", ewma, torch.float32, (num_items,), mut_stats),
            (
                "ewma_state",
                ewma_state,
                torch.int64,
                (ewma_state_len(n_res, num_scratch),),
                mut_stats,
            ),
        )
    )
    req, off, cnt, fake = _validate_plan_common(
        operator=operator,
        ids=("requested_ids", requested_ids),
        dir_specs=tuple(ewma_specs),
        outputs=(
            ("out_fetch_items", out_fetch_items),
            (
                (("out_dst_slots", out_dst_slots), ("out_evict_items", out_evict_items))
                if is_fetch
                else ()
            ),
            ("out_num_ops", out_num_ops),
        ),
        readonly_extras=(("item_tier", item_tier), ("tier_ranges", tier_ranges)),
        range_dims=(slot_base, n_res, num_scratch, item_offset, item_count),
        min_cap_fn=(
            (
                lambda n, c, f: (
                    resolve_fetch_plan_limits(
                        n,
                        c,
                        num_resident=n_res,
                        num_scratch=num_scratch,
                        promote=promote,
                        max_promote=max_promote,
                        max_ops=max_ops,
                        is_fake=f,
                    )[1],
                    "max possible ops",
                )
            )
            if is_fetch
            else (
                lambda n, c, f: (_sym_or_int_min(n, c, is_fake=f), "min(requested_ids, item_count)")
            )
        ),
    )
    return req, off, cnt, resolved_decay, resolved_hyst, fake


def _s3_dir_specs(
    item_to_slot: torch.Tensor,
    slot_to_item: torch.Tensor,
    scratch_items: torch.Tensor,
    step: torch.Tensor,
    s3_state: torch.Tensor,
    s3_flags: torch.Tensor,
    s3_stamp: torch.Tensor,
) -> tuple[tuple[str, torch.Tensor, torch.dtype, tuple[int | torch.SymInt, ...], bool], ...]:
    num_items = item_to_slot.shape[0]
    num_resident = slot_to_item.shape[0]
    num_scratch = scratch_items.shape[0]
    return (
        ("item_to_slot", item_to_slot, torch.int32, (num_items,), True),
        ("slot_to_item", slot_to_item, torch.int32, (num_resident,), True),
        ("scratch_items", scratch_items, torch.int32, (num_scratch,), True),
        ("step", step, torch.int64, (1,), True),
        ("s3_state", s3_state, torch.int32, (s3_fifo_state_len(num_items, num_resident),), True),
        ("s3_flags", s3_flags, torch.uint8, (num_items,), True),
        ("s3_stamp", s3_stamp, torch.int64, (num_resident,), True),
    )


def validate_s3_fifo_plan_fetch_inputs(  # noqa: PLR0913 - S3-FIFO fetch planner validator
    *,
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
) -> tuple[torch.Tensor, int | torch.SymInt, int | torch.SymInt, bool]:
    """Validate inputs for host-less S3-FIFO ``cache_plan_fetch_``."""
    require_bool(promote, name="promote")
    validate_int_in_range(max_promote, name="max_promote", minimum=-1)
    validate_int_in_range(max_ops, name="max_ops", minimum=-1)
    n_res = slot_to_item.shape[0]
    n_scr = scratch_items.shape[0]
    return _validate_plan_common(
        operator="cache_plan_fetch_",
        ids=("requested_ids", requested_ids),
        dir_specs=_s3_dir_specs(
            item_to_slot, slot_to_item, scratch_items, step, s3_state, s3_flags, s3_stamp
        ),
        outputs=(
            ("out_fetch_items", out_fetch_items),
            (("out_dst_slots", out_dst_slots), ("out_evict_items", out_evict_items)),
            ("out_num_ops", out_num_ops),
        ),
        readonly_extras=(),
        range_dims=(slot_base, n_res, n_scr, item_offset, item_count),
        min_cap_fn=lambda n, c, f: (
            resolve_fetch_plan_limits(
                n,
                c,
                num_resident=n_res,
                num_scratch=n_scr,
                promote=promote,
                max_promote=max_promote,
                max_ops=max_ops,
                is_fake=f,
            )[1],
            "max possible ops",
        ),
    )


def validate_s3_fifo_plan_put_inputs(  # noqa: PLR0913 - S3-FIFO put planner validator
    *,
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
) -> tuple[torch.Tensor, int | torch.SymInt, int | torch.SymInt, bool]:
    """Validate inputs for host-less S3-FIFO ``cache_plan_put_``."""
    require_bool(admit, name="admit")
    return _validate_plan_common(
        operator="cache_plan_put_",
        ids=("item_ids", item_ids),
        dir_specs=_s3_dir_specs(
            item_to_slot, slot_to_item, scratch_items, step, s3_state, s3_flags, s3_stamp
        ),
        outputs=(
            ("out_src_indices", out_src_indices),
            (("out_dst_slots", out_dst_slots), ("out_evict_items", out_evict_items)),
            ("out_num_ops", out_num_ops),
        ),
        readonly_extras=(),
        range_dims=(
            slot_base,
            slot_to_item.shape[0],
            scratch_items.shape[0],
            item_offset,
            item_count,
        ),
        min_cap_fn=lambda n, c, f: (_sym_or_int_min(n, c, is_fake=f), "max unique puts"),
    )


def validate_build_wave_map_inputs(
    *,
    fetch_items: torch.Tensor,
    num_ops: torch.Tensor,
    wave_to_slot: torch.Tensor,
    num_resident: int,
    num_scratch: int,
    slot_base: int,
    wave: int,
    double_buffer: bool = False,
) -> bool:
    """Validate all inputs for ``piper_kernels::cache_build_wave_map_``."""
    operator = "cache_build_wave_map_"
    require_bool(double_buffer, name="double_buffer")
    device = wave_to_slot.device
    fake = _validate_op_preamble(
        (fetch_items, num_ops, wave_to_slot),
        device=device,
        operator=operator,
    )
    _validate_1d_i32_tensor(
        wave_to_slot, name="wave_to_slot", device=device, minimum=1, check_mutable=not fake
    )
    validate_int_in_range(num_resident, name="num_resident", minimum=0, maximum=INT32_MAX)
    validate_int_in_range(num_scratch, name="num_scratch", minimum=0, maximum=INT32_MAX)
    _check(num_scratch > 0, f"{operator} requires num_scratch > 0", is_fake=fake)
    if double_buffer:
        sym = isinstance(num_scratch, torch.SymInt) or torch.compiler.is_compiling()
        msg = f"{operator} with double_buffer=True requires even num_scratch >= 2"
        _check(num_scratch >= 2, msg, is_fake=sym)
        _check(num_scratch % 2 == 0, msg, is_fake=sym)
    validate_int_in_range(wave, name="wave", minimum=0, maximum=INT64_MAX)
    validate_slot_range_int32(slot_base, num_resident + num_scratch)
    _validate_1d_i32_tensor(fetch_items, name="fetch_items", device=device)
    validate_directory_tensor(
        num_ops,
        name="num_ops",
        device=device,
        dtype=torch.int32,
        expected_shape=(1,),
        check_mutable=False,
    )
    validate_cache_storage_disjoint(
        directories=(("wave_to_slot", wave_to_slot),),
        device_slabs=(),
        offsets=(("fetch_items", fetch_items), ("num_ops", num_ops)),
        is_fake=fake,
    )
    return fake


def _validate_uniform_1d_i32_group(
    named_tensors: tuple[tuple[str, torch.Tensor | None], ...],
    *,
    operator: str,
    device: torch.device,
    minimum: int,
    fake: bool,
) -> int | torch.SymInt | None:
    expected: int | torch.SymInt | None = None
    for name, tensor in named_tensors:
        if tensor is None:
            continue
        length = _validate_1d_i32_tensor(tensor, name=name, device=device, minimum=minimum)
        if expected is None:
            expected = length
        else:
            _check(
                length == expected,
                f"{operator}: {name} length ({length}) must match ({expected})",
                is_fake=fake,
            )
    return expected


def _validate_exchange_plan_tensors(
    *,
    operator: str,
    device: torch.device,
    fetch_items: torch.Tensor | None,
    evict_items: torch.Tensor | None,
    slots: torch.Tensor | None,
    src_indices: torch.Tensor | None,
    item_bytes: list[torch.Tensor | None],
    has_put_sources: bool,
    slot_start: int,
    fake: bool,
) -> tuple[int | torch.SymInt | None, int | torch.SymInt | None]:
    if has_put_sources and fetch_items is not None:
        raise ValueError(f"{operator}: fetch_items and put_sources are mutually exclusive")
    if fetch_items is None and evict_items is None and not has_put_sources:
        raise ValueError(
            f"{operator}: at least one of fetch_items, evict_items, or put_sources is required"
        )
    if src_indices is not None and not has_put_sources:
        raise ValueError(f"{operator}: src_indices requires put_sources")
    if any(ib is not None for ib in item_bytes) and fetch_items is None and evict_items is None:
        raise ValueError(f"{operator}: item_bytes requires fetch_items or evict_items")

    plan_cap = _validate_uniform_1d_i32_group(
        (
            ("fetch_items", fetch_items),
            ("evict_items", evict_items),
            ("slots", slots),
            ("src_indices", src_indices),
        ),
        operator=operator,
        device=device,
        minimum=0,
        fake=fake,
    )
    if slots is not None:
        _check(
            slot_start == 0,
            f"{operator}: slot_start must be 0 when slots is provided",
            is_fake=fake,
        )
    num_item_bytes = _validate_uniform_1d_i32_group(
        tuple((f"item_bytes[{i}]", ib) for i, ib in enumerate(item_bytes)),
        operator=operator,
        device=device,
        minimum=1,
        fake=fake,
    )
    return plan_cap, num_item_bytes


def _validate_exchange_slab_operands(
    *,
    operator: str,
    device: torch.device,
    slabs: list[torch.Tensor],
    put_sources: list[torch.Tensor],
    slot_offsets: list[torch.Tensor | None],
    slot_bytes: list[int],
    item_bytes: list[torch.Tensor | None],
    slabs_mutable: bool,
    fake: bool,
) -> tuple[tuple[ExchangeSlabOperands, ...], int | torch.SymInt, int | torch.SymInt | None]:
    has_put = len(put_sources) > 0
    specs: list[ExchangeSlabOperands] = []
    num_vram_slots: int | torch.SymInt | None = None
    num_put_rows: int | torch.SymInt | None = None
    for i, slab_t in enumerate(slabs):
        raw_sb = slot_bytes[i]
        if isinstance(raw_sb, torch.SymInt):
            sb: int | torch.SymInt | None = raw_sb
        else:
            validate_int_in_range(raw_sb, name=f"slot_bytes[{i}]", minimum=0, maximum=INT64_MAX)
            sb = None if raw_sb == 0 else raw_sb
        d_t, do_t, n_dst, d_bytes, d_stride = validate_slab_side(
            slab_t,
            slot_offsets[i],
            name=f"slabs[{i}]",
            expected_device=device,
            slot_bytes=sb,
            expected_slots=num_vram_slots,
            check_mutable=slabs_mutable,
            is_fake=fake,
        )
        if num_vram_slots is None:
            num_vram_slots = n_dst
            validate_int_in_range(
                num_vram_slots, name="num_vram_slots", minimum=1, maximum=INT32_MAX
            )
        if do_t is not None and do_t.device != device:
            raise ValueError(f"{operator}: slot_offsets[{i}] must be on {device}")
        p_t: torch.Tensor | None = None
        p_stride = 0
        if has_put:
            p_t, _, n_put, p_bytes, p_stride = validate_slab_side(
                put_sources[i],
                None,
                name=f"put_sources[{i}]",
                expected_device=device,
                slot_bytes=d_bytes,
                expected_slots=num_put_rows,
                check_mutable=False,
                is_fake=fake,
            )
            _check(p_bytes == d_bytes, f"{operator}: put_sources[{i}] width mismatch", is_fake=fake)
            if num_put_rows is None:
                num_put_rows = n_put
        specs.append(
            ExchangeSlabOperands(
                slab=d_t,
                slot_offsets=do_t,
                slot_bytes=d_bytes,
                slab_stride=d_stride,
                item_bytes=item_bytes[i],
                put_source=p_t,
                put_stride=p_stride,
            )
        )
    assert num_vram_slots is not None
    return tuple(specs), num_vram_slots, num_put_rows


def validate_exchange_slabs_inputs(  # noqa: PLR0913 - flat custom_op bidirectional exchange validator
    *,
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
) -> tuple[tuple[ExchangeSlabOperands, ...], int, int, int, int, int, bool]:
    """Validate all inputs for ``piper_kernels::cache_exchange_slabs_``."""
    resolved_phase = validate_int_in_range(
        phase, name="phase", minimum=EXCHANGE_PHASE_SYNC, maximum=EXCHANGE_PHASE_COMPLETE
    )
    operator = (
        "cache_exchange_slabs_"
        if isinstance(resolved_phase, torch.SymInt) or resolved_phase == EXCHANGE_PHASE_SYNC
        else (
            "cache_exchange_submit_"
            if resolved_phase == EXCHANGE_PHASE_SUBMIT
            else "cache_exchange_complete_"
        )
    )
    n_slabs = len(slabs)
    if n_slabs < 1:
        raise ValueError(f"{operator}: number of slabs ({n_slabs}) must be in [1, {max_slabs}]")
    if not (len(slot_offsets) == len(slot_bytes) == len(item_bytes) == n_slabs):
        raise ValueError(f"{operator}: slab metadata lists must match len(slabs) ({n_slabs})")
    has_put = len(put_sources) > 0
    if has_put and len(put_sources) != n_slabs:
        raise ValueError(
            f"{operator}: put_sources length ({len(put_sources)}) must match len(slabs) ({n_slabs})"
        )

    device = require_strided(slabs[0], name="slabs[0]").device
    all_t: tuple[torch.Tensor | None, ...] = (
        *slabs,
        *put_sources,
        *slot_offsets,
        *item_bytes,
        ring_ptr,
        mailbox_state,
        scratch_ptrs,
        fetch_items,
        evict_items,
        slots,
        src_indices,
        num_ops,
    )
    fake = _validate_op_preamble(all_t, device=device, operator=operator)
    validate_host_mailbox_specs_args(
        num_slots=num_ring_slots, max_items=max_items, max_slabs=max_slabs, allow_symint=fake
    )
    _check(
        n_slabs <= max_slabs,
        f"{operator}: number of slabs ({n_slabs}) must be in [1, {max_slabs}]",
        is_fake=fake,
    )
    for name, val, lo, hi in (
        ("tag", tag, INT32_MIN, INT32_MAX),
        ("flags", flags, INT32_MIN, INT32_MAX),
        ("timeout_ns", timeout_ns, 0, INT64_MAX),
        ("slot_start", slot_start, 0, INT32_MAX),
        ("slice_start", slice_start, 0, INT32_MAX),
        ("slice_len", slice_len, -1, INT32_MAX),
        ("num_resident", num_resident, 0, INT32_MAX),
    ):
        validate_int_in_range(val, name=name, minimum=lo, maximum=hi)

    _validate_tensor_specs(
        (
            ("ring_ptr", ring_ptr, torch.int64, (1,), False),
            ("mailbox_state", mailbox_state, torch.int64, (HOST_MAILBOX_STATE_ELEMENTS,), not fake),
            ("scratch_ptrs", scratch_ptrs, torch.int64, (2 * max_slabs, max_items), not fake),
            ("num_ops", num_ops, torch.int32, (1,), False),
        ),
        device=device,
    )
    plan_cap, num_item_bytes = _validate_exchange_plan_tensors(
        operator=operator,
        device=device,
        fetch_items=fetch_items,
        evict_items=evict_items,
        slots=slots,
        src_indices=src_indices,
        item_bytes=item_bytes,
        has_put_sources=has_put,
        slot_start=slot_start,
        fake=fake,
    )
    specs, num_vram_slots, num_put_rows = _validate_exchange_slab_operands(
        operator=operator,
        device=device,
        slabs=slabs,
        put_sources=put_sources,
        slot_offsets=slot_offsets,
        slot_bytes=slot_bytes,
        item_bytes=item_bytes,
        slabs_mutable=(fetch_items is not None or has_put) and (not fake),
        fake=fake,
    )
    eff_cap = plan_cap if plan_cap is not None else num_put_rows
    assert eff_cap is not None
    if not isinstance(slice_len, torch.SymInt) and slice_len < 0:
        rem = eff_cap - slice_start
        eff_slice_len: int | torch.SymInt = (
            torch.sym_max(rem, 0) if (fake or isinstance(rem, torch.SymInt)) else max(int(rem), 0)
        )
    else:
        eff_slice_len = slice_len
    if not isinstance(resolved_phase, torch.SymInt) and resolved_phase != EXCHANGE_PHASE_SYNC:
        _check(
            eff_slice_len <= max_items,
            f"{operator}: split exchange requires slice length ({eff_slice_len}) "
            f"<= mailbox max_items ({max_items})",
            is_fake=fake,
        )
    if slots is None:
        _check(
            slot_start + eff_slice_len <= num_vram_slots,
            f"{operator}: slot_start + slice_len ({slot_start + eff_slice_len}) exceeds "
            f"slabs slot capacity ({num_vram_slots})",
            is_fake=fake,
        )

    readonly: tuple[tuple[str, torch.Tensor | None], ...] = (
        ("ring_ptr", ring_ptr),
        *((f"slot_offsets[{i}]", s.slot_offsets) for i, s in enumerate(specs)),
        *((f"item_bytes[{i}]", s.item_bytes) for i, s in enumerate(specs)),
        *((f"put_sources[{i}]", s.put_source) for i, s in enumerate(specs)),
        ("fetch_items", fetch_items),
        ("evict_items", evict_items),
        ("slots", slots),
        ("src_indices", src_indices),
        ("num_ops", num_ops),
    )
    validate_cache_storage_disjoint(
        directories=(("mailbox_state", mailbox_state), ("scratch_ptrs", scratch_ptrs)),
        device_slabs=tuple(
            (f"slabs[{i}]", s.slab, s.slot_offsets is not None) for i, s in enumerate(specs)
        ),
        offsets=readonly,
        is_fake=fake,
    )
    resolved_vram_slots = 0 if fake else int(num_vram_slots)
    resolved_plan_cap = 0 if fake else int(eff_cap)
    resolved_ib_len = 0 if (num_item_bytes is None or fake) else int(num_item_bytes)
    resolved_put_rows = 0 if (num_put_rows is None or fake) else int(num_put_rows)
    resolved_slice_len = 0 if fake else int(eff_slice_len)
    return (
        specs,
        resolved_vram_slots,
        resolved_plan_cap,
        resolved_ib_len,
        resolved_put_rows,
        resolved_slice_len,
        fake,
    )


__all__ = [
    "EWMA_META_LEN",
    "EWMA_RENORM_THRESH",
    "EWMA_SAMPLE_K",
    "HOST_MAILBOX_ALIGNMENT",
    "HOST_MAILBOX_LINUX_DEFAULT_TIMEOUT_NS",
    "HOST_MAILBOX_MAX_ITEMS",
    "HOST_MAILBOX_MAX_SLABS",
    "HOST_MAILBOX_MAX_SLOTS",
    "HOST_MAILBOX_MIN_ITEMS",
    "HOST_MAILBOX_MIN_SLOTS",
    "HOST_MAILBOX_OFF_FETCH_ITEMS",
    "HOST_MAILBOX_STATE_ELEMENTS",
    "HOST_MAILBOX_WINDOWS_DEFAULT_TIMEOUT_NS",
    "INT32_MAX",
    "INT32_MIN",
    "S3_FIFO_META_LEN",
    "SLOT_BYTES_ALIGNMENT",
    "align_up",
    "default_mailbox_timeout_ns",
    "ewma_state_len",
    "host_mailbox_slot_layout",
    "is_symbolic_or_meta",
    "reject_autograd",
    "require_bool",
    "require_int_in_range",
    "require_positive_aligned_bytes",
    "require_strided",
    "require_supported_device",
    "resolve_device_arg",
    "resolve_fetch_plan_limits",
    "s3_fifo_ring_layout",
    "s3_fifo_state_len",
    "validate_build_wave_map_inputs",
    "validate_cache_storage_disjoint",
    "validate_decay",
    "validate_directory_plan_inputs",
    "validate_directory_tensor",
    "validate_directory_tier_counts",
    "validate_exchange_slabs_inputs",
    "validate_host_mailbox_specs_args",
    "validate_hysteresis",
    "validate_id_tensor",
    "validate_int_in_range",
    "validate_item_subrange",
    "validate_s3_fifo_plan_fetch_inputs",
    "validate_s3_fifo_plan_put_inputs",
    "validate_slab_side",
    "validate_slot_range_int32",
]
