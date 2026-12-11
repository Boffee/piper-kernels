"""Compile-safe metadata, alignment, pinning, and target validation for ``piper_kernels.cache``.

Kept Triton-free so portable CPU and offline checks work without importing Triton.
"""

from __future__ import annotations

import sys
from collections.abc import Iterable, Sized

import torch
from torch._guards import detect_fake_mode
from torch._subclasses.fake_tensor import FakeTensor

from piper_kernels._triton.targets import GFX120X_ARCHITECTURES, AcceleratorTarget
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

INT32_MAX = (1 << 31) - 1
SLOT_BYTES_ALIGNMENT = 4
EWMA_META_LEN = 2
EWMA_RENORM_THRESH = float(1 << 24)
EWMA_SAMPLE_K = 32
S3_FIFO_META_LEN = 11
_SUPPORTED_AMD_ARCHITECTURES: tuple[str, ...] = GFX120X_ARCHITECTURES


def is_fake_or_compiling(tensors: tuple[torch.Tensor | None, ...]) -> bool:
    """Return True when tracing under Dynamo, FakeTensorMode, or meta tensors."""
    real = tuple(t for t in tensors if t is not None)
    if torch.compiler.is_compiling():
        return True
    if real and detect_fake_mode(real) is not None:
        return True
    return any(isinstance(t, FakeTensor) or t.device.type == "meta" for t in real)


def _check(cond: bool | torch.SymBool, msg: str, *, is_fake: bool) -> None:
    if is_fake:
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


def validate_tier_slot_bytes(
    tier_slot_bytes: object, *, name: str = "tier_slot_bytes"
) -> tuple[int, ...]:
    """Validate optional per-tier byte sizes (non-empty sequence of aligned int32 values)."""
    resolved: list[int] = []
    for idx, raw in enumerate(_require_nonempty_sequence(tier_slot_bytes, name=name)):
        val = require_positive_aligned_bytes(raw, name=f"{name}[{idx}]", maximum=INT32_MAX)
        if isinstance(val, torch.SymInt):
            raise TypeError(f"{name}[{idx}] must be a concrete integer")
        resolved.append(int(val))
    return tuple(resolved)


def validate_tier_counts(
    tier_resident_counts: object,
    tier_host_counts: object,
    *,
    num_resident: int,
    num_host_slots: int,
    policy: str,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Validate optional per-tier resident and host slot counts."""
    if tier_resident_counts is None and tier_host_counts is None:
        return (num_resident,), (num_host_slots,)
    if tier_resident_counts is None or tier_host_counts is None:
        raise ValueError("tier_resident_counts and tier_host_counts must be provided together")
    res_raw = _require_nonempty_sequence(tier_resident_counts, name="tier_resident_counts")
    host_raw = _require_nonempty_sequence(tier_host_counts, name="tier_host_counts")
    if len(res_raw) != len(host_raw):
        raise ValueError(
            "tier_resident_counts and tier_host_counts must be non-empty with equal length"
        )
    res_counts = tuple(
        require_int_in_range(v, name=f"tier_resident_counts[{i}]", minimum=0, maximum=INT32_MAX)
        for i, v in enumerate(res_raw)
    )
    host_counts = tuple(
        require_int_in_range(v, name=f"tier_host_counts[{i}]", minimum=0, maximum=INT32_MAX)
        for i, v in enumerate(host_raw)
    )
    if sum(res_counts) != num_resident:
        raise ValueError(
            f"sum(tier_resident_counts) ({sum(res_counts)}) must equal "
            f"num_resident ({num_resident})"
        )
    if sum(host_counts) != num_host_slots:
        raise ValueError(
            f"sum(tier_host_counts) ({sum(host_counts)}) must equal "
            f"num_host_slots ({num_host_slots})"
        )
    if len(res_counts) > 1 and policy != "ewma":
        raise ValueError(f"multi-tier SlotCache requires policy='ewma', got {policy!r}")
    return res_counts, host_counts


def require_supported_device(device: torch.device, *, operator: str) -> None:
    if sys.platform not in ("linux", "win32"):
        raise ValueError(f"{operator}: unsupported platform {sys.platform!r}")
    if device.type != "cuda":
        raise ValueError(f"{operator}: requires a CUDA or ROCm GPU, got {device}")
    try:
        target = AcceleratorTarget.from_device(device)
    except (AssertionError, RuntimeError) as error:
        raise ValueError(f"{operator}: unable to query target for {device}: {error}") from error
    ok = (target.is_nvidia_cuda and target.cuda_capability_at_least(8, 0)) or (
        target.is_amd_hip and target.is_hip_architecture(*_SUPPORTED_AMD_ARCHITECTURES)
    )
    if not ok:
        raise ValueError(
            f"{operator}: unsupported accelerator {target.architecture!r} "
            f"(requires NVIDIA SM80+ or AMD RDNA4)"
        )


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
    """Validate one side (host or device) of a ``TieredSlab``.

    Returns ``(tensor, offsets, num_slots, slot_bytes, row_stride_bytes)``.
    """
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
    expected_shape: tuple[int, ...],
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
    """Return packed ``ewma_state`` ``int64`` length for ``(num_resident, num_scratch)``.

    Layout: ``[inv_scale_f64_bits | empty_cursor | pin_stamp(num_resident + num_scratch)]``.
    All-zeros is a valid initial state (``inv_scale=1.0``, ``empty_cursor=0``, unpinned).
    """
    return EWMA_META_LEN + num_resident + num_scratch


def s3_fifo_ring_layout(num_resident: int) -> tuple[int, int, int, int]:
    """Return ``(small_cap, main_cap, ghost_cap, rings_len)`` for ``policy='s3_fifo'``.

    ``s3_state`` packs ``[meta(11) | Free(R) | Small(S) | Main(M) | Ghost(G) | ghost_pos(N)]``
    into one flat ``int32`` buffer so ``free_top + s_len + m_len == num_resident`` holds and
    ``meta[10]`` tracks active ``scratch_used`` for O(1) empty-scratch skips.
    """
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
    """Validate storage non-aliasing across directory tensors, offsets, and slabs.

    Each slab entry is ``(name, tensor, is_indexed)``. Indexed 1-D byte arenas
    (``is_indexed=True``) may share one backing arena with other indexed slabs via
    disjoint offsets, but must never alias directory tensors, offset tables, or
    unindexed 2-D slabs.
    """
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
    "validate_cache_storage_disjoint",
    "validate_decay",
    "validate_directory_tensor",
    "validate_even_scratch",
    "validate_hysteresis",
    "validate_int_in_range",
    "validate_slab_side",
    "validate_slot_range_int32",
    "validate_tier_counts",
    "validate_tier_slot_bytes",
]
