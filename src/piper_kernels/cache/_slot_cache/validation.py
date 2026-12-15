"""Compile-safe metadata, alignment, pinning, and target validation for ``cache``.

Kept Triton-, ``@jit``-, ``device_context``-, and ``dispatch``-free so portable CPU and offline
checks work without importing Triton or GPU backends.
"""

from __future__ import annotations

import sys
from collections.abc import Iterable, Sequence, Sized

import torch
from torch._guards import detect_fake_mode
from torch._subclasses.fake_tensor import FakeTensor

from piper_kernels._triton.targets import (
    SUPPORTED_AMD_ARCHITECTURES,
    SUPPORTED_NVIDIA_ARCHITECTURES,
    AcceleratorTarget,
)
from piper_kernels._validation import (
    INT64_MAX,
    check_tensor_mutability,
    reject_autograd,
    require_int_in_range,
    require_strided,
    spans_overlap,
    strided_byte_span,
    validate_finite_float,
)

from .contracts import (
    EWMA_META_LEN,
    EWMA_RENORM_THRESH,
    EWMA_SAMPLE_K,
    S3_FIFO_META_LEN,
    ScatterSlabOperands,
    UvaSlabOperands,
)

INT32_MAX = (1 << 31) - 1
SLOT_BYTES_ALIGNMENT = 4
_SUPPORTED_ID_DTYPES = (torch.int32, torch.int64)


def is_fake_or_compiling(tensors: tuple[torch.Tensor | None, ...]) -> bool:
    """Return True when tracing under Dynamo, FakeTensorMode, or meta tensors."""
    real = tuple(t for t in tensors if t is not None)
    if torch.compiler.is_compiling() or detect_fake_mode(real) is not None:
        return True
    return any(isinstance(t, FakeTensor) or t.device.type == "meta" for t in real)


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
    if isinstance(value, bool) or not isinstance(value, (int, torch.SymInt)):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    sym = isinstance(value, torch.SymInt) or torch.compiler.is_compiling()
    _check(value >= minimum, f"{name} must be >= {minimum}", is_fake=sym)
    _check(value <= maximum, f"{name} must be <= {maximum}", is_fake=sym)
    return value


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


def _validate_op_preamble(
    tensors: tuple[torch.Tensor | None, ...],
    *,
    device: torch.device,
    operator: str,
    check_target: bool,
) -> bool:
    fake = is_fake_or_compiling(tensors)
    reject_autograd(*tensors, operator=operator)
    if device.type not in ("cuda", "meta"):
        raise ValueError(f"{operator} requires a CUDA or ROCm GPU, got {device}")
    if check_target and not fake and device.type == "cuda":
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
    expected_device_type: str,
    expected_device: torch.device | None,
    slot_bytes: int | torch.SymInt | None,
    expected_slots: int | None,
    require_pinned: bool,
    check_mutable: bool,
    is_fake: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, int, int | torch.SymInt, int]:
    """Validate one side (host or device) of a ``TieredSlab`` or scatter slab."""
    checked = require_strided(tensor, name=name)
    if checked.dtype is not torch.uint8:
        raise ValueError(f"{name} must have dtype uint8, got {checked.dtype}")
    if expected_device is not None:
        if checked.device != expected_device:
            raise ValueError(f"{name} must be on {expected_device}, got {checked.device}")
    elif checked.device.type != expected_device_type and not (
        is_fake and checked.device.type == "meta"
    ):
        raise ValueError(f"{name} must be on {expected_device_type}, got {checked.device}")
    if require_pinned and not is_fake and checked.device.type == "cpu" and not checked.is_pinned():
        raise ValueError(f"{name} must be pinned CPU memory (allocate with pin_memory=True)")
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
    ghost_cap = main_cap
    return small_cap, main_cap, ghost_cap, 2 * num_resident + ghost_cap


def s3_fifo_state_len(num_items: int, num_resident: int) -> int:
    """Return packed ``s3_state`` ``int32`` length for ``(num_items, num_resident)``."""
    _, _, _, rings_len = s3_fifo_ring_layout(num_resident)
    return S3_FIFO_META_LEN + rings_len + num_items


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


def _collect_spans(
    items: tuple[tuple[str, torch.Tensor | None], ...],
) -> list[tuple[str, tuple[int, int, int]]]:
    spans: list[tuple[str, tuple[int, int, int]]] = []
    for name, tensor in items:
        if tensor is None:
            continue
        span = strided_byte_span(tensor)
        if span is not None:
            spans.append((name, span))
    return spans


def _reject_cross_overlap(
    left: list[tuple[str, tuple[int, int, int]]],
    right: list[tuple[str, tuple[int, int, int]]],
) -> None:
    for name_a, span_a in left:
        for name_b, span_b in right:
            if spans_overlap(span_a, span_b):
                raise ValueError(f"{name_a} must not alias {name_b} in storage")


def _reject_pairwise_slab_overlap(slabs: tuple[tuple[str, torch.Tensor, bool], ...]) -> None:
    seen: list[tuple[str, tuple[int, int, int], bool]] = []
    for name, tensor, is_indexed in slabs:
        span = strided_byte_span(tensor)
        if span is None:
            continue
        for other_name, other_span, other_indexed in seen:
            if not (is_indexed and other_indexed) and spans_overlap(span, other_span):
                raise ValueError(f"{name} must not alias {other_name} in storage")
        seen.append((name, span, is_indexed))


def validate_cache_storage_disjoint(
    *,
    directories: tuple[tuple[str, torch.Tensor], ...],
    device_slabs: tuple[tuple[str, torch.Tensor, bool], ...],
    offsets: tuple[tuple[str, torch.Tensor | None], ...] = (),
    host_slabs: tuple[tuple[str, torch.Tensor, bool], ...] = (),
    check_host_slabs: bool = False,
    is_fake: bool,
) -> None:
    """Validate storage non-aliasing across directory tensors, offsets, and slabs."""
    if is_fake:
        return
    dir_spans = _collect_spans(directories)
    for i, (name_a, span_a) in enumerate(dir_spans):
        for name_b, span_b in dir_spans[i + 1 :]:
            if spans_overlap(span_a, span_b):
                raise ValueError(f"{name_b} must not alias {name_a} in storage")
    off_spans = _collect_spans(offsets)
    _reject_cross_overlap(off_spans, dir_spans)
    dev_spans = _collect_spans(tuple((n, t) for n, t, _ in device_slabs))
    _reject_cross_overlap(dev_spans, dir_spans)
    _reject_cross_overlap(dev_spans, off_spans)
    _reject_pairwise_slab_overlap(device_slabs)
    if check_host_slabs:
        _reject_pairwise_slab_overlap(host_slabs)


def validate_decay(decay: float) -> float:
    resolved = validate_finite_float(
        decay, "decay must be finite", type_message="decay must be a real number"
    )
    sym = torch.compiler.is_compiling() or isinstance(resolved, torch.SymFloat)
    _check(resolved > 0.0, "decay must be in (0.0, 1.0]", is_fake=sym)
    _check(resolved <= 1.0, "decay must be in (0.0, 1.0]", is_fake=sym)
    return resolved


def validate_even_scratch(num_scratch: int, *, operator: str) -> None:
    """Validate ``num_scratch >= 2`` and even for ping-pong double-buffered wave staging."""
    sym = isinstance(num_scratch, torch.SymInt) or torch.compiler.is_compiling()
    msg = f"{operator} with double_buffer=True requires even num_scratch >= 2"
    _check(num_scratch >= 2, msg, is_fake=sym)
    _check(num_scratch % 2 == 0, msg, is_fake=sym)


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


def validate_slabs(  # noqa: PLR0913 - flat custom_op slab-bundle validation
    *,
    operator: str,
    hosts: list[torch.Tensor],
    devices: list[torch.Tensor],
    host_offsets: list[torch.Tensor | None],
    dev_offsets: list[torch.Tensor | None],
    slot_bytes: list[int],
    device: torch.device,
    num_dev_slots: int,
    host_mutable: bool,
    fake: bool,
    dir_specs: Sequence[tuple[str, torch.Tensor, torch.dtype, tuple[int, ...], bool]],
    extra_readonly: Sequence[tuple[str, torch.Tensor | None]] = (),
    sources: list[torch.Tensor] | None = None,
    num_put: int = 0,
) -> tuple[int, tuple[UvaSlabOperands, ...], tuple[tuple[torch.Tensor, int], ...]]:
    """Validate paired host/device slabs, optional put sources, and storage non-aliasing."""
    n_slabs = len(hosts)
    specs: list[UvaSlabOperands] = []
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
        _check(db == hb, f"{operator} slab[{i}] slot_bytes mismatch: {hb} vs {db}", is_fake=fake)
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
        specs.append(UvaSlabOperands(h_t, d_t, ho_t, do_t, hb, hs, ds))
    assert n_host is not None
    readonly: list[tuple[str, torch.Tensor | None]] = [
        *((f"host_offsets[{i}]", s.host_offsets) for i, s in enumerate(specs)),
        *((f"dev_offsets[{i}]", s.device_offsets) for i, s in enumerate(specs)),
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


def validate_cache_inputs(  # noqa: PLR0913 - flat custom_op boundary validator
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
    s3_state: torch.Tensor,
    s3_flags: torch.Tensor,
    s3_stamp: torch.Tensor,
    slot_base: int,
    host_mutable: bool,
    check_target: bool = True,
    extra_readonly: tuple[tuple[str, torch.Tensor | None], ...] = (),
    sources: list[torch.Tensor] | None = None,
    num_put: int = 0,
) -> tuple[int, tuple[UvaSlabOperands, ...], tuple[tuple[torch.Tensor, int], ...], bool]:
    """Validate all directory, target, scalar, and slab operands for an S3-FIFO ``SlotCache`` op."""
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
        s3_state,
        s3_flags,
        s3_stamp,
        *(t for _, t in extra_readonly),
    )
    fake = _validate_op_preamble(all_t, device=device, operator=operator, check_target=check_target)

    validate_int_in_range(num_items, name="num_items", minimum=1, maximum=INT32_MAX)
    num_dev_slots = num_resident + num_scratch
    validate_slot_range_int32(slot_base, num_dev_slots)

    dir_specs = (
        ("item_to_slot", item_to_slot, torch.int32, (num_items,), True),
        ("item_to_host", item_to_host, torch.int32, (num_items,), False),
        ("slot_to_item", slot_to_item, torch.int32, (num_resident,), True),
        ("scratch_items", scratch_items, torch.int32, (num_scratch,), True),
        ("step", step, torch.int64, (1,), True),
        ("s3_state", s3_state, torch.int32, (s3_fifo_state_len(num_items, num_resident),), True),
        ("s3_flags", s3_flags, torch.uint8, (num_items,), True),
        ("s3_stamp", s3_stamp, torch.int64, (num_resident,), True),
    )
    for name, tensor, dtype, shape, mut in dir_specs:
        validate_directory_tensor(
            tensor, name=name, device=device, dtype=dtype, expected_shape=shape, check_mutable=mut
        )

    n_host, specs, src_specs = validate_slabs(
        operator=operator,
        hosts=hosts,
        devices=devices,
        host_offsets=host_offsets,
        dev_offsets=dev_offsets,
        slot_bytes=slot_bytes,
        device=device,
        num_dev_slots=num_dev_slots,
        host_mutable=host_mutable,
        fake=fake,
        dir_specs=dir_specs,
        extra_readonly=extra_readonly,
        sources=sources,
        num_put=num_put,
    )
    return n_host, specs, src_specs, fake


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


def validate_directory_tier_metadata(
    item_tier: torch.Tensor | None,
    tier_ranges: torch.Tensor | None,
    *,
    num_items: int | torch.SymInt,
    device: torch.device,
    operator: str,
) -> int:
    """Validate optional ``SlotDirectory`` per-item tier map and ``int32[2, T]`` tier ranges."""
    num_tiers = 1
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
        num_tiers = int(tr.shape[1])
        if num_tiers > 1 and item_tier is None:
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
    return num_tiers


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
        cnt: int | torch.SymInt = num_items - off
    else:
        cnt = validate_int_in_range(item_count, name="item_count", minimum=0, maximum=INT32_MAX)
        sym = sym or isinstance(cnt, torch.SymInt)
        _check(
            off + cnt <= num_items,
            "item_offset + item_count must be <= num_items",
            is_fake=sym,
        )
    return off, cnt


def _sym_or_int_min(
    a: int | torch.SymInt, b: int | torch.SymInt, *, is_fake: bool
) -> int | torch.SymInt:
    if is_fake or isinstance(a, torch.SymInt) or isinstance(b, torch.SymInt):
        return torch.sym_min(a, b)
    return min(a, b)


def _validate_1d_i32_tensor(
    tensor: torch.Tensor,
    *,
    name: str,
    device: torch.device,
    minimum: int = 0,
    check_mutable: bool = False,
) -> int | torch.SymInt:
    if tensor.ndim != 1:
        raise ValueError(f"{name} must be 1-D int32, got shape {tuple(tensor.shape)}")
    length = tensor.shape[0]
    validate_int_in_range(length, name=f"{name}.shape[0]", minimum=minimum, maximum=INT32_MAX)
    validate_directory_tensor(
        tensor,
        name=name,
        device=device,
        dtype=torch.int32,
        expected_shape=(length,),
        check_mutable=check_mutable,
    )
    return length


def _validate_directory_ewma_tensors(
    *,
    item_to_slot: torch.Tensor,
    scratch_items: torch.Tensor,
    ewma: torch.Tensor,
    ewma_state: torch.Tensor,
    num_resident: int,
    mut_dir: bool,
    mut_stats: bool,
    slot_to_item: torch.Tensor | None = None,
) -> tuple[tuple[str, torch.Tensor, torch.dtype, tuple[int | torch.SymInt, ...], bool], ...]:
    device = item_to_slot.device
    num_items = item_to_slot.shape[0]
    num_scratch = scratch_items.shape[0]
    state_len = ewma_state_len(num_resident, num_scratch)
    specs: list[tuple[str, torch.Tensor, torch.dtype, tuple[int | torch.SymInt, ...], bool]] = [
        ("item_to_slot", item_to_slot, torch.int32, (num_items,), mut_dir),
    ]
    if slot_to_item is not None:
        specs.append(("slot_to_item", slot_to_item, torch.int32, (num_resident,), mut_dir))
    specs.extend(
        (
            ("scratch_items", scratch_items, torch.int32, (num_scratch,), mut_dir),
            ("ewma", ewma, torch.float32, (num_items,), mut_stats),
            ("ewma_state", ewma_state, torch.int64, (state_len,), mut_stats),
        )
    )
    for name, tensor, dtype, shape, check_mut in specs:
        validate_directory_tensor(
            tensor,
            name=name,
            device=device,
            dtype=dtype,
            expected_shape=shape,
            check_mutable=check_mut,
        )
    return tuple(specs)


def validate_directory_plan_inputs(  # noqa: PLR0913 - unified host-less directory planner validator
    *,
    operator: str,
    requested_ids: torch.Tensor,
    item_to_slot: torch.Tensor,
    scratch_items: torch.Tensor,
    ewma: torch.Tensor,
    ewma_state: torch.Tensor,
    item_tier: torch.Tensor | None,
    out_miss_items: torch.Tensor,
    out_num_misses: torch.Tensor,
    slot_base: int,
    item_offset: int,
    item_count: int,
    decay: float,
    slot_to_item: torch.Tensor | None = None,
    tier_ranges: torch.Tensor | None = None,
    out_dst_slots: torch.Tensor | None = None,
    promote: bool = True,
    max_promote: int = -1,
    hysteresis: float = 0.0,
    num_resident: int = 0,
    num_tiers: int = 1,
    update_stats: bool = True,
    check_target: bool = True,
) -> tuple[torch.Tensor, int | torch.SymInt, int | torch.SymInt, float, float, bool]:
    """Validate inputs for ``cache_plan_fetch_`` or ``cache_plan_waves_``."""
    resolved_decay = validate_decay(decay)
    is_fetch = out_dst_slots is not None
    if is_fetch:
        assert slot_to_item is not None
        require_bool(promote, name="promote")
        validate_int_in_range(max_promote, name="max_promote", minimum=-1)
        resolved_hyst = validate_hysteresis(hysteresis)
        n_res = slot_to_item.shape[0]
        mut_stats = True
    else:
        require_bool(update_stats, name="update_stats")
        validate_int_in_range(num_tiers, name="num_tiers", minimum=1, maximum=INT32_MAX)
        resolved_hyst = 0.0
        n_res = num_resident
        mut_stats = update_stats

    device = item_to_slot.device
    all_t: tuple[torch.Tensor | None, ...] = (
        requested_ids,
        item_to_slot,
        slot_to_item,
        scratch_items,
        ewma,
        ewma_state,
        item_tier,
        tier_ranges,
        out_miss_items,
        out_dst_slots,
        out_num_misses,
    )
    fake = _validate_op_preamble(all_t, device=device, operator=operator, check_target=check_target)
    req = validate_id_tensor(requested_ids, name="requested_ids", operator=operator, device=device)

    num_items = item_to_slot.shape[0]
    num_scratch = scratch_items.shape[0]
    validate_int_in_range(num_items, name="num_items", minimum=1, maximum=INT32_MAX)
    validate_int_in_range(n_res, name="num_resident", minimum=0, maximum=INT32_MAX)
    validate_int_in_range(num_scratch, name="num_scratch", minimum=0, maximum=INT32_MAX)
    validate_slot_range_int32(slot_base, n_res + num_scratch)
    off, cnt = validate_item_subrange(item_offset, item_count, num_items=num_items, is_fake=fake)
    validate_directory_tier_metadata(
        item_tier, tier_ranges, num_items=num_items, device=device, operator=operator
    )

    mut_dir = not fake
    dir_specs = _validate_directory_ewma_tensors(
        item_to_slot=item_to_slot,
        slot_to_item=slot_to_item,
        scratch_items=scratch_items,
        ewma=ewma,
        ewma_state=ewma_state,
        num_resident=n_res,
        mut_dir=mut_dir,
        mut_stats=mut_stats and mut_dir,
    )
    miss_cap = _validate_1d_i32_tensor(
        out_miss_items, name="out_miss_items", device=device, check_mutable=mut_dir
    )
    validate_directory_tensor(
        out_num_misses,
        name="out_num_misses",
        device=device,
        dtype=torch.int32,
        expected_shape=(1,),
        check_mutable=mut_dir,
    )

    req_numel = req.numel()
    if is_fetch:
        assert out_dst_slots is not None
        if not promote or n_res == 0:
            eff_max_promote: int | torch.SymInt = 0
        elif max_promote < 0:
            eff_max_promote = req_numel
        else:
            eff_max_promote = _sym_or_int_min(req_numel, max_promote, is_fake=fake)
        min_cap = _sym_or_int_min(
            _sym_or_int_min(req_numel, eff_max_promote + num_scratch, is_fake=fake),
            cnt,
            is_fake=fake,
        )
        _check(
            miss_cap >= min_cap,
            f"{operator}: out_miss_items length ({miss_cap}) must be >= "
            f"max possible misses ({min_cap})",
            is_fake=fake,
        )
        validate_directory_tensor(
            out_dst_slots,
            name="out_dst_slots",
            device=device,
            dtype=torch.int32,
            expected_shape=(miss_cap,),
            check_mutable=mut_dir,
        )
        mut_dirs: tuple[tuple[str, torch.Tensor], ...] = (
            *((n, t) for n, t, _, _, _ in dir_specs),
            ("out_miss_items", out_miss_items),
            ("out_dst_slots", out_dst_slots),
            ("out_num_misses", out_num_misses),
        )
    else:
        min_cap = _sym_or_int_min(req_numel, cnt, is_fake=fake)
        _check(
            miss_cap >= min_cap,
            f"{operator}: out_miss_items length ({miss_cap}) must be >= "
            f"min(requested_ids.numel(), item_count) ({min_cap})",
            is_fake=fake,
        )
        mut_dirs = (
            *((n, t) for n, t, _, _, mut in dir_specs if mut),
            ("out_miss_items", out_miss_items),
            ("out_num_misses", out_num_misses),
        )
    validate_cache_storage_disjoint(
        directories=mut_dirs,
        device_slabs=(),
        offsets=(
            ("requested_ids", req),
            ("item_tier", item_tier),
            ("tier_ranges", tier_ranges),
        ),
        is_fake=fake,
    )
    return req, off, cnt, resolved_decay, resolved_hyst, fake


def validate_build_wave_map_inputs(
    *,
    miss_items: torch.Tensor,
    num_misses: torch.Tensor,
    wave_to_slot: torch.Tensor,
    num_resident: int,
    num_scratch: int,
    slot_base: int,
    wave: int,
    double_buffer: bool,
    check_target: bool = True,
) -> bool:
    """Validate all inputs for ``piper_kernels::cache_build_wave_map_``."""
    operator = "cache_build_wave_map_"
    require_bool(double_buffer, name="double_buffer")
    device = wave_to_slot.device
    all_t: tuple[torch.Tensor, ...] = (miss_items, num_misses, wave_to_slot)
    fake = _validate_op_preamble(all_t, device=device, operator=operator, check_target=check_target)

    _validate_1d_i32_tensor(
        wave_to_slot, name="wave_to_slot", device=device, minimum=1, check_mutable=not fake
    )
    validate_int_in_range(num_resident, name="num_resident", minimum=0, maximum=INT32_MAX)
    validate_int_in_range(num_scratch, name="num_scratch", minimum=0, maximum=INT32_MAX)
    _check(num_scratch > 0, f"{operator} requires num_scratch > 0", is_fake=fake)
    if double_buffer:
        validate_even_scratch(num_scratch, operator=operator)
    validate_int_in_range(wave, name="wave", minimum=0, maximum=INT64_MAX)
    validate_slot_range_int32(slot_base, num_resident + num_scratch)

    _validate_1d_i32_tensor(miss_items, name="miss_items", device=device)
    validate_directory_tensor(
        num_misses,
        name="num_misses",
        device=device,
        dtype=torch.int32,
        expected_shape=(1,),
        check_mutable=False,
    )
    validate_cache_storage_disjoint(
        directories=(("wave_to_slot", wave_to_slot),),
        device_slabs=(),
        offsets=(("miss_items", miss_items), ("num_misses", num_misses)),
        is_fake=fake,
    )
    return fake


def _validate_scatter_plan_tensors(
    *,
    operator: str,
    device: torch.device,
    item_ids: torch.Tensor | None,
    dst_slots: torch.Tensor | None,
    item_bytes: list[torch.Tensor | None],
    dst_slot_start: int,
    fake: bool,
) -> tuple[int | torch.SymInt | None, int | torch.SymInt | None]:
    """Validate optional scatter index and per-item byte-length metadata tensors."""
    if any(ib is not None for ib in item_bytes) and item_ids is None:
        raise ValueError(f"{operator}: item_ids is required when item_bytes is provided")

    plan_cap: int | torch.SymInt | None = None
    if item_ids is not None:
        plan_cap = _validate_1d_i32_tensor(item_ids, name="item_ids", device=device)
    if dst_slots is not None:
        _check(
            dst_slot_start == 0,
            f"{operator}: dst_slot_start must be 0 when dst_slots is provided",
            is_fake=fake,
        )
        ds_cap = _validate_1d_i32_tensor(dst_slots, name="dst_slots", device=device)
        if plan_cap is not None:
            _check(
                ds_cap == plan_cap,
                f"{operator}: dst_slots length ({ds_cap}) must match item_ids length ({plan_cap})",
                is_fake=fake,
            )
        plan_cap = ds_cap

    num_item_bytes: int | torch.SymInt | None = None
    for i, ib in enumerate(item_bytes):
        if ib is None:
            continue
        ib_len = _validate_1d_i32_tensor(ib, name=f"item_bytes[{i}]", device=device, minimum=1)
        if num_item_bytes is None:
            num_item_bytes = ib_len
        else:
            _check(
                ib_len == num_item_bytes,
                f"{operator}: item_bytes[{i}] length ({ib_len}) must match ({num_item_bytes})",
                is_fake=fake,
            )
    return plan_cap, num_item_bytes


def validate_scatter_slabs_inputs(  # noqa: PLR0913 - flat custom_op slab-scatter validator
    *,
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
    check_target: bool = True,
) -> tuple[tuple[ScatterSlabOperands, ...], int, int, int, bool]:
    """Validate all inputs for ``piper_kernels::cache_scatter_slabs_``."""
    operator = "cache_scatter_slabs_"
    n_slabs = len(src_slabs)
    if n_slabs < 1 or not (
        len(dst_slabs) == len(dst_offsets) == len(slot_bytes) == len(item_bytes) == n_slabs
    ):
        raise ValueError(f"{operator}: slab argument lists must be non-empty with equal length")

    device = dst_slabs[0].device
    all_t: tuple[torch.Tensor | None, ...] = (
        *src_slabs,
        *dst_slabs,
        *dst_offsets,
        *item_bytes,
        item_ids,
        dst_slots,
        num_items,
    )
    fake = _validate_op_preamble(all_t, device=device, operator=operator, check_target=check_target)

    validate_directory_tensor(
        num_items,
        name="num_items",
        device=device,
        dtype=torch.int32,
        expected_shape=(1,),
        check_mutable=False,
    )
    validate_int_in_range(slice_start, name="slice_start", minimum=0, maximum=INT32_MAX)
    validate_int_in_range(slice_len, name="slice_len", minimum=0, maximum=INT32_MAX)
    validate_int_in_range(dst_slot_start, name="dst_slot_start", minimum=0, maximum=INT32_MAX)
    plan_cap, num_item_bytes = _validate_scatter_plan_tensors(
        operator=operator,
        device=device,
        item_ids=item_ids,
        dst_slots=dst_slots,
        item_bytes=item_bytes,
        dst_slot_start=dst_slot_start,
        fake=fake,
    )

    specs: list[ScatterSlabOperands] = []
    chunk_slots: int | torch.SymInt | None = None
    num_dst_slots: int | torch.SymInt | None = None
    for i in range(n_slabs):
        raw_sb = slot_bytes[i]
        sb = raw_sb if isinstance(raw_sb, torch.SymInt) else (None if raw_sb <= 0 else raw_sb)
        s_t, _, n_src, s_bytes, s_stride = validate_slab_side(
            src_slabs[i],
            None,
            name=f"src_slabs[{i}]",
            expected_device_type="cpu",
            expected_device=None,
            slot_bytes=sb,
            expected_slots=chunk_slots,
            require_pinned=True,
            check_mutable=False,
            is_fake=fake,
        )
        if chunk_slots is None:
            chunk_slots = n_src
            validate_int_in_range(
                chunk_slots, name="src_slabs[0].shape[0]", minimum=1, maximum=INT32_MAX
            )
        d_t, do_t, n_dst, d_bytes, d_stride = validate_slab_side(
            dst_slabs[i],
            dst_offsets[i],
            name=f"dst_slabs[{i}]",
            expected_device_type=device.type,
            expected_device=device,
            slot_bytes=s_bytes,
            expected_slots=num_dst_slots,
            require_pinned=False,
            check_mutable=not fake,
            is_fake=fake,
        )
        if num_dst_slots is None:
            num_dst_slots = n_dst
            validate_int_in_range(num_dst_slots, name="num_dst_slots", minimum=1, maximum=INT32_MAX)
        _check(d_bytes == s_bytes, f"{operator} slab[{i}] slot_bytes mismatch", is_fake=fake)
        if do_t is not None and do_t.device != device:
            raise ValueError(f"{operator} dst_offsets[{i}] must be on {device}")
        specs.append(
            ScatterSlabOperands(
                src=s_t,
                dst=d_t,
                dst_offsets=do_t,
                slot_bytes=s_bytes,
                src_stride=s_stride,
                dst_stride=d_stride,
                item_bytes=item_bytes[i],
            )
        )

    assert chunk_slots is not None
    assert num_dst_slots is not None
    _check(
        slice_len <= chunk_slots,
        f"{operator}: slice_len ({slice_len}) exceeds src_slabs capacity ({chunk_slots})",
        is_fake=fake,
    )
    if dst_slots is None:
        _check(
            dst_slot_start + slice_len <= num_dst_slots,
            f"{operator}: dst_slot_start + slice_len ({dst_slot_start + slice_len}) exceeds "
            f"dst_slabs slot capacity ({num_dst_slots})",
            is_fake=fake,
        )

    readonly: list[tuple[str, torch.Tensor | None]] = [
        *((f"dst_offsets[{i}]", s.dst_offsets) for i, s in enumerate(specs)),
        *((f"item_bytes[{i}]", s.item_bytes) for i, s in enumerate(specs)),
        ("item_ids", item_ids),
        ("dst_slots", dst_slots),
        ("num_items", num_items),
    ]
    validate_cache_storage_disjoint(
        directories=(),
        device_slabs=tuple(
            (f"dst_slabs[{i}]", s.dst, s.dst_offsets is not None) for i, s in enumerate(specs)
        ),
        offsets=tuple(readonly),
        is_fake=fake,
    )
    resolved_plan_cap = INT32_MAX if plan_cap is None else int(plan_cap) if not fake else 0
    resolved_ib_len = 0 if num_item_bytes is None else int(num_item_bytes) if not fake else 0
    resolved_dst_slots = 0 if fake else int(num_dst_slots)
    return tuple(specs), resolved_dst_slots, resolved_plan_cap, resolved_ib_len, fake


__all__ = [
    "EWMA_META_LEN",
    "EWMA_RENORM_THRESH",
    "EWMA_SAMPLE_K",
    "INT32_MAX",
    "S3_FIFO_META_LEN",
    "SLOT_BYTES_ALIGNMENT",
    "ewma_state_len",
    "is_fake_or_compiling",
    "reject_autograd",
    "require_bool",
    "require_int_in_range",
    "require_positive_aligned_bytes",
    "require_strided",
    "require_supported_device",
    "s3_fifo_ring_layout",
    "s3_fifo_state_len",
    "validate_build_wave_map_inputs",
    "validate_cache_inputs",
    "validate_cache_storage_disjoint",
    "validate_decay",
    "validate_directory_plan_inputs",
    "validate_directory_tensor",
    "validate_directory_tier_counts",
    "validate_directory_tier_metadata",
    "validate_even_scratch",
    "validate_hysteresis",
    "validate_id_tensor",
    "validate_int_in_range",
    "validate_item_subrange",
    "validate_scatter_slabs_inputs",
    "validate_slab_side",
    "validate_slabs",
    "validate_slot_range_int32",
]
