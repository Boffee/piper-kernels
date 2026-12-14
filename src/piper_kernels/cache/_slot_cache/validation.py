"""Compile-safe metadata, alignment, pinning, and target validation for ``SlotCache``.

Kept Triton-, ``@jit``-, ``device_context``-, and ``dispatch``-free so portable CPU and offline
checks work without importing Triton or GPU backends.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterable, Sequence, Sized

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
    UvaSlabOperands,
)

INT32_MAX = (1 << 31) - 1
SLOT_BYTES_ALIGNMENT = 4
_SUPPORTED_ID_DTYPES = (torch.int32, torch.int64)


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
    if not target.is_supported:
        nv = "/".join(SUPPORTED_NVIDIA_ARCHITECTURES)
        amd = "/".join(SUPPORTED_AMD_ARCHITECTURES)
        raise ValueError(
            f"{operator}: unsupported accelerator {target.architecture!r} "
            f"(requires NVIDIA {nv} or AMD {amd})"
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


def validate_tier_metadata(
    tier_table: torch.Tensor | None,
    tier_bytes: list[torch.Tensor | None] | None,
    *,
    n_slabs: int,
    device: torch.device,
    operator: str,
) -> tuple[torch.Tensor | None, ...]:
    """Validate optional multi-tier table and per-slab byte-size tables."""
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
) -> tuple[int, tuple[UvaSlabOperands, ...], tuple[tuple[torch.Tensor, int], ...]]:
    """Validate paired host/device slabs, optional put sources, and storage non-aliasing."""
    n_slabs = len(hosts)
    resolved_tier_bytes = validate_tier_metadata(
        tier_table, tier_bytes, n_slabs=n_slabs, device=device, operator=operator
    )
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
        specs.append(UvaSlabOperands(h_t, d_t, ho_t, do_t, hb, hs, ds, resolved_tier_bytes[i]))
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
    policy_specs_fn: Callable[
        [int, int], tuple[tuple[str, torch.Tensor, torch.dtype, tuple[int, ...], bool], ...]
    ],
    slot_base: int,
    is_exclusive: bool,
    host_mutable: bool,
    check_target: bool = True,
    check_mutable_step: bool = True,
    extra_readonly: tuple[tuple[str, torch.Tensor | None], ...] = (),
    sources: list[torch.Tensor] | None = None,
    num_put: int = 0,
    tier_bytes: list[torch.Tensor | None] | None = None,
    tier_table: torch.Tensor | None = None,
) -> tuple[int, tuple[UvaSlabOperands, ...], tuple[tuple[torch.Tensor, int], ...], bool]:
    """Validate all directory, target, scalar, and slab operands for a ``SlotCache`` op."""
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
    if check_target and not fake and device.type == "cuda":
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

    n_host, specs, src_specs = validate_slabs(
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
    return n_host, specs, src_specs, fake


def ewma_policy_specs(
    ewma: torch.Tensor,
    hit_count: torch.Tensor,
    ewma_state: torch.Tensor,
    *,
    num_scratch: int,
    mutable: bool,
) -> Callable[[int, int], tuple[tuple[str, torch.Tensor, torch.dtype, tuple[int, ...], bool], ...]]:
    """Build directory tensor validation specs for ``policy='ewma'``."""
    return lambda n_items, n_res: (
        ("ewma", ewma, torch.float32, (n_items,), mutable),
        ("hit_count", hit_count, torch.int64, (n_items,), mutable),
        ("ewma_state", ewma_state, torch.int64, (ewma_state_len(n_res, num_scratch),), mutable),
    )


def s3_policy_specs(
    s3_state: torch.Tensor, s3_flags: torch.Tensor, s3_stamp: torch.Tensor
) -> Callable[[int, int], tuple[tuple[str, torch.Tensor, torch.dtype, tuple[int, ...], bool], ...]]:
    """Build directory tensor validation specs for ``policy='s3_fifo'``."""
    return lambda n_items, n_res: (
        ("s3_state", s3_state, torch.int32, (s3_fifo_state_len(n_items, n_res),), True),
        ("s3_flags", s3_flags, torch.uint8, (n_items,), True),
        ("s3_stamp", s3_stamp, torch.int64, (n_res,), True),
    )


def validate_ewma_fetch_args(
    requested_ids: torch.Tensor,
    device: torch.device,
    promote: bool,
    max_promote: int,
    decay: float,
    hysteresis: float,
) -> None:
    """Validate request IDs and EWMA fetch scalar knobs."""
    validate_id_tensor(requested_ids, name="requested_ids", operator="cache_fetch_", device=device)
    require_bool(promote, name="promote")
    validate_int_in_range(max_promote, name="max_promote", minimum=-1)
    validate_decay(decay)
    validate_hysteresis(hysteresis)


def validate_stage_wave_inputs(  # noqa: PLR0913 - flat custom_op wave-stage validator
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
    check_target: bool = True,
) -> tuple[int, tuple[UvaSlabOperands, ...], bool]:
    """Validate all inputs for ``piper_kernels::cache_stage_wave_``."""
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
    if check_target and not fake and device.type == "cuda":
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
    n_host, specs, _ = validate_slabs(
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
    return n_host, specs, fake


def validate_plan_waves_inputs(  # noqa: PLR0913 - flat custom_op wave-plan validator
    *,
    requested_ids: torch.Tensor,
    item_to_slot: torch.Tensor,
    item_to_host: torch.Tensor,
    scratch_items: torch.Tensor,
    ewma: torch.Tensor,
    hit_count: torch.Tensor,
    step: torch.Tensor,
    ewma_state: torch.Tensor,
    num_resident: int,
    num_host_slots: int,
    slot_base: int,
    update_stats: bool,
    decay: float,
    check_target: bool = True,
) -> tuple[torch.Tensor, float, bool]:
    """Validate all inputs for ``piper_kernels::cache_plan_waves_``."""
    operator = "cache_plan_waves_"
    require_bool(update_stats, name="update_stats")
    resolved_decay = validate_decay(decay)
    device = item_to_slot.device
    all_t: tuple[torch.Tensor, ...] = (
        requested_ids,
        item_to_slot,
        item_to_host,
        scratch_items,
        ewma,
        hit_count,
        step,
        ewma_state,
    )
    fake = is_fake_or_compiling(all_t)
    reject_autograd(*all_t, operator=operator)
    if device.type not in ("cuda", "meta"):
        raise ValueError(f"{operator} requires a CUDA or ROCm GPU, got {device}")
    if check_target and not fake and device.type == "cuda":
        require_supported_device(device, operator=operator)
    req = validate_id_tensor(requested_ids, name="requested_ids", operator=operator, device=device)

    num_items = item_to_slot.shape[0]
    num_scratch = scratch_items.shape[0]
    validate_int_in_range(num_items, name="num_items", minimum=1, maximum=INT32_MAX)
    validate_int_in_range(num_resident, name="num_resident", minimum=0, maximum=INT32_MAX)
    validate_int_in_range(num_scratch, name="num_scratch", minimum=0, maximum=INT32_MAX)
    validate_int_in_range(num_host_slots, name="num_host_slots", minimum=0, maximum=INT32_MAX)
    validate_slot_range_int32(slot_base, num_resident + num_scratch)

    validate_directory_tensor(
        item_to_slot,
        name="item_to_slot",
        device=device,
        dtype=torch.int32,
        expected_shape=(num_items,),
        check_mutable=not fake,
    )
    validate_directory_tensor(
        item_to_host,
        name="item_to_host",
        device=device,
        dtype=torch.int32,
        expected_shape=(num_items,),
        check_mutable=False,
    )
    validate_directory_tensor(
        scratch_items,
        name="scratch_items",
        device=device,
        dtype=torch.int32,
        expected_shape=(num_scratch,),
        check_mutable=not fake,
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
    mutable_dirs: tuple[tuple[str, torch.Tensor], ...] = (
        (
            ("item_to_slot", item_to_slot),
            ("scratch_items", scratch_items),
            ("ewma", ewma),
            ("hit_count", hit_count),
            ("step", step),
            ("ewma_state", ewma_state),
        )
        if update_stats
        else (
            ("item_to_slot", item_to_slot),
            ("scratch_items", scratch_items),
        )
    )
    validate_cache_storage_disjoint(
        directories=mutable_dirs,
        device_slabs=(),
        offsets=(
            ("item_to_host", item_to_host),
            ("requested_ids", req),
        ),
        is_fake=fake,
    )
    return req, resolved_decay, fake


__all__ = [
    "EWMA_META_LEN",
    "EWMA_RENORM_THRESH",
    "EWMA_SAMPLE_K",
    "INT32_MAX",
    "S3_FIFO_META_LEN",
    "SLOT_BYTES_ALIGNMENT",
    "ewma_policy_specs",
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
    "s3_policy_specs",
    "validate_cache_inputs",
    "validate_cache_storage_disjoint",
    "validate_decay",
    "validate_directory_tensor",
    "validate_even_scratch",
    "validate_ewma_fetch_args",
    "validate_hysteresis",
    "validate_id_tensor",
    "validate_int_in_range",
    "validate_plan_waves_inputs",
    "validate_slab_side",
    "validate_slabs",
    "validate_slot_range_int32",
    "validate_stage_wave_inputs",
    "validate_tier_counts",
    "validate_tier_metadata",
    "validate_tier_slot_bytes",
]
