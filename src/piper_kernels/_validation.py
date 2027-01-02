"""Compile-safe scalar validation helpers shared across Piper Kernels.

Keep this module strictly free of Triton imports so portable CPU
and optional-dependency suites can import it anywhere.
"""

from __future__ import annotations

import contextlib
import decimal
import math
import numbers
from collections.abc import Generator, Sequence
from contextvars import ContextVar
from typing import TypeGuard, cast

import torch
from torch._guards import detect_fake_mode  # noqa: TID251 - canonical FakeTensor boundary
from torch._subclasses.fake_tensor import FakeTensor  # noqa: TID251 - canonical FakeTensor boundary
from torch._subclasses.functional_tensor import FunctionalTensor
from torch.autograd import forward_ad
from torch.fx.experimental.symbolic_shapes import has_static_value

_CONCRETE_ADDRESS_SPACE = object()
_UNFUSED_LINEAR_INPUTS: ContextVar[bool] = ContextVar("piper_unfused_linear_inputs", default=False)
_MAX_FINITE_FLOAT_INT = (1 << 1024) - (1 << 970) - 1
_INT64_MIN = -(1 << 63)
INT64_MAX = (1 << 63) - 1
_UINT64_MAX = (1 << 64) - 1
DEFAULT_WORKSPACE_BYTES: int = 512 * 1024 * 1024
SUPPORTED_LOGICAL_DTYPES: tuple[torch.dtype, ...] = (
    torch.float16,
    torch.bfloat16,
    torch.float32,
)


def all_finite(tensor: torch.Tensor) -> bool:
    """Zero-allocation finiteness check via single-pass NaN-propagating aminmax."""
    if tensor.numel() == 0:
        return True
    lo, hi = torch.aminmax(tensor)
    return bool(torch.isfinite(lo) & torch.isfinite(hi))


def _require_real_scalar(
    value: object,
    message: str,
    *,
    type_message: str | None = None,
) -> None:
    if isinstance(value, bool) or not isinstance(
        value, (int, float, numbers.Real, decimal.Decimal, torch.SymInt, torch.SymFloat)
    ):
        error_prefix = message if type_message is None else type_message
        got = (
            f"Tensor(shape={tuple(value.shape)}, dtype={value.dtype})"
            if isinstance(value, torch.Tensor)
            else type(value).__name__
        )
        raise TypeError(f"{error_prefix}, got {got}")


def _to_compile_float(value: object, message: str) -> float:
    # Check integer bounds before torch.sym_float so huge int literals fail with
    # ValueError rather than OverflowError during Dynamo FX fake evaluation.
    if isinstance(value, int):
        torch._check(value >= -_MAX_FINITE_FLOAT_INT, lambda: message)
        torch._check(value <= _MAX_FINITE_FLOAT_INT, lambda: message)
        return cast(float, torch.sym_float(value))
    if isinstance(value, (float, torch.SymInt, torch.SymFloat)):
        return cast(float, torch.sym_float(value))
    return _to_eager_float(value, message)


def _to_eager_float(value: object, message: str) -> float:
    try:
        return float(cast(float, value))
    except OverflowError as exc:
        raise ValueError(f"{message}, got overflowing {type(value).__name__}") from exc


def validate_finite_float(
    value: float,
    message: str,
    *,
    type_message: str | None = None,
) -> float:
    """Validate and normalize a finite real scalar across eager and compiled runs.

    ``message`` must remain a static Python string (without interpolating
    ``value``) so Dynamo keeps ``SymFloat`` inputs symbolic instead of
    specializing on a formatted message string.
    """
    _require_real_scalar(value, message, type_message=type_message)
    if torch.compiler.is_compiling() or isinstance(value, (torch.SymFloat, torch.SymInt)):
        converted = _to_compile_float(value, message)
        torch._check(converted > -math.inf, lambda: message)
        torch._check(converted < math.inf, lambda: message)
        return converted
    converted = _to_eager_float(value, message)
    if not math.isfinite(converted):  # noqa: TID251 - canonical SymFloat-safe owner
        raise ValueError(f"{message}, got {converted}")
    return converted


def validate_positive_finite_float(
    value: float,
    message: str,
    *,
    type_message: str | None = None,
) -> float:
    """Validate and normalize a finite positive real scalar across eager and compiled runs.

    ``message`` must remain a static Python string (without interpolating
    ``value``) so Dynamo keeps ``SymFloat`` inputs symbolic instead of
    specializing on a formatted message string.
    """
    _require_real_scalar(value, message, type_message=type_message)
    if torch.compiler.is_compiling() or isinstance(value, (torch.SymFloat, torch.SymInt)):
        converted = _to_compile_float(value, message)
        torch._check(converted > 0.0, lambda: message)
        torch._check(converted < math.inf, lambda: message)
        return converted
    converted = _to_eager_float(value, message)
    if not math.isfinite(converted) or converted <= 0.0:  # noqa: TID251 - canonical SymFloat-safe owner
        raise ValueError(f"{message}, got {converted}")
    return converted


def validate_nonnegative_finite_float(
    value: float,
    message: str,
    *,
    type_message: str | None = None,
) -> float:
    """Validate and normalize a finite non-negative real scalar across eager and compiled runs.

    ``message`` must remain a static Python string (without interpolating
    ``value``) so Dynamo keeps ``SymFloat`` inputs symbolic instead of
    specializing on a formatted message string.
    """
    _require_real_scalar(value, message, type_message=type_message)
    if torch.compiler.is_compiling() or isinstance(value, (torch.SymFloat, torch.SymInt)):
        converted = _to_compile_float(value, message)
        torch._check(converted >= 0.0, lambda: message)
        torch._check(converted < math.inf, lambda: message)
        return converted
    converted = _to_eager_float(value, message)
    if not math.isfinite(converted) or converted < 0.0:  # noqa: TID251 - canonical SymFloat-safe owner
        raise ValueError(f"{message}, got {converted}")
    return converted


def validate_nonnegative_int(
    value: int,
    message: str,
    *,
    type_message: str | None = None,
) -> int:
    """Validate a nonnegative integer or SymInt across eager and compiled runs."""
    if isinstance(value, bool) or not isinstance(value, (int, torch.SymInt)):
        error_prefix = message if type_message is None else type_message
        got = (
            f"Tensor(shape={tuple(value.shape)}, dtype={value.dtype})"
            if isinstance(value, torch.Tensor)
            else type(value).__name__
        )
        raise TypeError(f"{error_prefix}, got {got}")
    if torch.compiler.is_compiling() or isinstance(value, torch.SymInt):
        torch._check(value >= 0, lambda: message)
        torch._check(value <= INT64_MAX, lambda: message)
        return cast(int, value)
    if value < 0 or value > INT64_MAX:
        raise ValueError(f"{message}, got {value}")
    return value


def validate_seed_int64(value: int, *, name: str = "seed") -> int:
    """Validate a 64-bit signed/unsigned integer seed and normalize uint64 bits to signed int64."""
    if isinstance(value, bool) or not isinstance(value, (int, torch.SymInt)):
        raise TypeError(f"{name} must be an integer or Tensor, got {type(value).__name__}")
    if isinstance(value, torch.SymInt):
        torch._check(value >= _INT64_MIN, lambda: f"{name} must fit in 64 bits")
        torch._check(value <= INT64_MAX, lambda: f"{name} must fit in signed int64 when symbolic")
        return cast(int, value)
    if value < _INT64_MIN or value > _UINT64_MAX:
        raise ValueError(f"{name} must fit in 64-bit signed or unsigned integer, got {value}")
    return value - (1 << 64) if value > INT64_MAX else int(value)


def encode_compile_float(value: float | None) -> str | float | None:
    """Encode concrete floats as lossless hex strings so Dynamo constant-folds captured configs.

    Under ``torch.compile(dynamic=True)``, PyTorch lifts raw ``float`` attributes of captured
    objects into 0-D CPU tensors + ``.item()`` ``SymFloat``s, triggering a full Inductor retrace
    at ``custom_op`` / Triton launch boundaries. Storing ``float.hex()`` when constructed outside
    ``torch.compile`` keeps captured configs at 1 compiled frame with zero tensor lifts, while
    leaving values constructed inside ``torch.compile`` untouched so both literals and dynamic
    ``SymFloat``s trace cleanly.
    """
    if (
        value is None
        or torch.compiler.is_compiling()
        or isinstance(value, (torch.SymFloat, torch.SymInt))
    ):
        return value
    return float(value).hex()


def decode_compile_float(value: str | float | None) -> float | None:
    """Decode a float previously stored via :func:`encode_compile_float`."""
    if isinstance(value, str):
        return float.fromhex(value)
    return value


def require_int_in_range(
    value: object,
    *,
    name: str,
    minimum: int = 0,
    maximum: int | None = None,
    allow_symint: bool = False,
) -> int:
    """Validate an integer (or optional SymInt) within ``[minimum, maximum]``."""
    allowed = (int, torch.SymInt) if allow_symint else (int,)
    if isinstance(value, bool) or not isinstance(value, allowed):
        got = (
            f"Tensor(shape={tuple(value.shape)}, dtype={value.dtype})"
            if isinstance(value, torch.Tensor)
            else type(value).__name__
        )
        raise TypeError(f"{name} must be an integer, got {got}")
    if isinstance(value, torch.SymInt) or (allow_symint and torch.compiler.is_compiling()):
        torch._check(value >= minimum, lambda: f"{name} must be >= {minimum}")
        if maximum is not None:
            torch._check(value <= maximum, lambda: f"{name} must be <= {maximum}")
        return cast(int, value)
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be <= {maximum}, got {value}")
    return value


def validate_workspace_bytes(
    value: int | None,
    *,
    operator: str,
) -> int | None:
    """Validate optional positive ``workspace_bytes`` scratch budget (``int`` or ``None``)."""
    if value is None:
        return None
    return require_int_in_range(
        value,
        name=f"{operator} workspace_bytes",
        minimum=1,
        maximum=INT64_MAX,
        allow_symint=True,
    )


def balance_chunk_size(total: int, max_chunk: int, *, alignment: int = 1) -> int:
    """Return a balanced chunk size across ``ceil(total / max_chunk)`` aligned chunks.

    When ``alignment > 1``, rounds up to multiples of ``alignment`` (at least one
    aligned block, even if ``max_chunk < alignment``). Returns ``max(1, alignment)``
    when ``total <= 0``.
    """
    align = max(1, alignment)
    if total <= 0:
        return align
    cap = max(align, max_chunk)
    if total <= cap:
        return total
    if align == 1:
        num_chunks = (total + cap - 1) // cap
        return (total + num_chunks - 1) // num_chunks
    total_blocks = (total + align - 1) // align
    max_blocks = max(1, cap // align)
    num_chunks = (total_blocks + max_blocks - 1) // max_blocks
    return ((total_blocks + num_chunks - 1) // num_chunks) * align


def reject_autograd(*tensors: torch.Tensor | None, operator: str) -> None:
    """Raise RuntimeError when reverse-mode or forward-mode autograd tracks any tensor."""
    has_reverse_grad = torch.is_grad_enabled() and any(
        isinstance(t, torch.Tensor) and t.requires_grad for t in tensors
    )
    has_forward_grad = any(
        isinstance(t, torch.Tensor) and forward_ad.unpack_dual(t).tangent is not None
        for t in tensors
    )
    if has_reverse_grad or has_forward_grad:
        raise RuntimeError(
            f"{operator} is inference-only and does not support autograd; "
            "wrap calls in inference_mode()"
        )


def is_fake_tensor(tensor: torch.Tensor) -> bool:
    """Return whether ``tensor`` is a PyTorch ``FakeTensor``."""
    return isinstance(tensor, FakeTensor)


def in_fake_mode(tensors: Sequence[torch.Tensor | None] = ()) -> bool:
    """Return whether ``tensors`` include a ``FakeTensor`` or ``FakeTensorMode`` is active."""
    non_null = [t for t in tensors if isinstance(t, torch.Tensor)]
    return any(isinstance(t, FakeTensor) for t in non_null) or (
        detect_fake_mode(non_null) is not None
    )


def unwrap_functional(tensor: torch.Tensor) -> torch.Tensor:
    """Unwrap PyTorch ``FunctionalTensor`` wrappers down to their underlying tensor."""
    if torch.compiler.is_dynamo_compiling():
        return tensor
    while isinstance(tensor, FunctionalTensor):
        tensor = tensor.elem
    while torch._is_functional_tensor(tensor):
        tensor = torch._from_functional_tensor(tensor)
    return tensor


def is_unfused_linear_inputs() -> bool:
    """Return whether eager unfused linear-input execution is active."""
    if not _UNFUSED_LINEAR_INPUTS.get():
        return False
    if torch.compiler.is_compiling():
        raise RuntimeError(
            "unfused_linear_inputs() is an eager-only execution mode and does not support "
            "torch.compile"
        )
    return True


@contextlib.contextmanager
def unfused_linear_inputs(enabled: bool = True) -> Generator[None]:
    """Run linear-bearing ops with materialized FP inputs routed through ``F.linear``.

    When ``enabled=True`` during eager execution, disables cross-op and pre-linear
    ConvRot INT8 input-preparation fusion while keeping native weight execution
    (unquantized, ``ConvRotInt8Tensor``, and ``ConvRotTrellisTensor`` without
    dequantizing weights):

    - :func:`~piper_kernels.ops.prepare_input` and ``prepare_for=`` producers
      (:func:`~piper_kernels.ops.moe_router`,
      :func:`~piper_kernels.attention.ring_kv_attention`,
      :func:`~piper_kernels.attention.trellis_attention`,
      :func:`~piper_kernels.ops.grouped_dynamic_conv1d`) emit unquantized
      floating-point :class:`~piper_kernels.ops.PreparedActivation` snapshots, and
      consumers (:func:`~piper_kernels.ops.linear`,
      :func:`~piper_kernels.ops.linear_projections`,
      :func:`~piper_kernels.ops.ffn`, :func:`~piper_kernels.ops.moe_ffn`,
      :func:`~piper_kernels.ops.projected_gated_delta_net`,
      :func:`~piper_kernels.attention.projected_attention`,
      :func:`~piper_kernels.attention.joint_projected_attention`) accept them natively.
    - Composite 2-D projection ops (:func:`~piper_kernels.ops.linear`,
      :func:`~piper_kernels.ops.linear_projections`,
      :func:`~piper_kernels.ops.projected_gated_delta_net`,
      :func:`~piper_kernels.attention.projected_attention`,
      :func:`~piper_kernels.attention.joint_projected_attention`,
      :func:`~piper_kernels.ops.ffn`) materialize pre-linear transforms
      (``norm``, ``input_gate``, ``activation``, ``residual`` / ``mailbox``) in
      floating point and invoke :func:`torch.nn.functional.linear` with the
      transformed tensor and weight object (sharing one FP tensor across siblings
      in a call), while preserving bounded streaming and row chunking.
      FP32-output routing/gate micro-ops (:func:`~piper_kernels.ops.moe_router`
      logits, :func:`~piper_kernels.ops.hc_prepare`,
      :func:`~piper_kernels.ops.mhc_prepare`) remain fused to preserve FP32
      projection precision.

    Pass ``enabled=False`` to temporarily re-enable fused execution inside an outer
    ``unfused_linear_inputs()`` block. Eager-only: inside ``torch.compile``,
    entering with ``enabled=True``, toggling an active outer block with
    ``enabled=False``, or executing ops while active raises ``RuntimeError``
    (entering with ``enabled=False`` when already disabled is a compile-safe no-op).
    """
    if type(enabled) is not bool:
        raise TypeError(f"unfused_linear_inputs enabled must be bool, got {type(enabled).__name__}")
    if not enabled and not _UNFUSED_LINEAR_INPUTS.get():
        yield
        return
    if torch.compiler.is_compiling():
        raise RuntimeError(
            "unfused_linear_inputs() is an eager-only execution mode and does not support "
            "torch.compile"
        )
    token = _UNFUSED_LINEAR_INPUTS.set(enabled)
    try:
        yield
    finally:
        _UNFUSED_LINEAR_INPUTS.reset(token)


def is_fake_or_compiling(tensors: Sequence[torch.Tensor | None] = ()) -> bool:
    """Return whether execution is under Dynamo compilation or ``FakeTensorMode``."""
    return torch.compiler.is_compiling() or in_fake_mode(tensors)


def _tensor_id_key(tensors: Sequence[torch.Tensor | None]) -> tuple[int, ...]:
    return tuple(id(t) for t in tensors if t is not None)


class PrevalidationSlot[T]:
    """One-shot thread/task-local handoff from a public wrapper into a ``custom_op`` body."""

    __slots__ = ("_var",)

    def __init__(self, name: str) -> None:
        self._var: ContextVar[tuple[tuple[int, ...], T] | None] = ContextVar(name, default=None)

    @contextlib.contextmanager
    def bind(self, tensors: Sequence[torch.Tensor | None], value: T | None) -> Generator[None]:
        """Bind ``value`` to ``tensors``' object IDs for one eager ``custom_op`` call."""
        if value is None or torch.compiler.is_compiling():
            yield
            return
        token = self._var.set((_tensor_id_key(tensors), value))
        try:
            yield
        finally:
            self._var.reset(token)

    def matches(self, tensors: Sequence[torch.Tensor | None]) -> bool:
        """Return whether a bound value is active for ``tensors`` without consuming it."""
        cached = self._var.get()
        return cached is not None and cached[0] == _tensor_id_key(tensors)

    def consume(self, tensors: Sequence[torch.Tensor | None]) -> T | None:
        """Pop any active bound value and return it when ``tensors`` match, else ``None``."""
        cached = self._var.get()
        if cached is None:
            return None
        self._var.set(None)
        return cached[1] if cached[0] == _tensor_id_key(tensors) else None


def require_strided(tensor: object, *, name: str, allow_neg_conj: bool = False) -> torch.Tensor:
    """Validate that ``tensor`` is a strided ``torch.Tensor`` (and optionally not neg/conj)."""
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if tensor.layout is not torch.strided:
        raise ValueError(f"{name} must use strided layout")
    if (
        not allow_neg_conj
        and not torch.compiler.is_compiling()
        and (tensor.is_neg() or tensor.is_conj())
    ):
        raise ValueError(f"{name} must not use negated or conjugated views")
    return tensor


def autocast_disabled(device: torch.device) -> contextlib.AbstractContextManager[object]:
    """Return a context manager disabling PyTorch autocast on ``device`` when supported."""
    if torch.amp.is_autocast_available(device.type):
        return torch.amp.autocast(device_type=device.type, enabled=False)
    return contextlib.nullcontext()


def check_tensor_mutability(
    tensor: torch.Tensor, *, name: str, allow_non_inference_view: bool = False
) -> None:
    """Validate that ``tensor`` may be mutated in the current inference-mode context."""
    if is_fake_or_compiling((tensor,)):
        return
    if tensor.is_inference() and not torch.is_inference_mode_enabled():
        raise RuntimeError(f"Cannot mutate inference {name} outside InferenceMode")
    if (
        not allow_non_inference_view
        and tensor._is_view()
        and torch.is_inference_mode_enabled()
        and not tensor.is_inference()
    ):
        raise RuntimeError(f"Cannot mutate a non-inference {name} view in inference_mode")


def _has_symbolic_geometry(tensor: torch.Tensor) -> bool:
    return (
        isinstance(tensor.storage_offset(), torch.SymInt)
        or any(isinstance(s, torch.SymInt) for s in tensor.shape)
        or any(isinstance(st, torch.SymInt) for st in tensor.stride())
    )


def tensor_storage_key(tensor: torch.Tensor) -> int | None:
    """Return a storage identity key (``data_ptr`` for real tensors, ``_cdata`` for FakeTensors)."""
    if torch.compiler.is_compiling() or tensor.device.type == "meta":
        return None
    if isinstance(tensor, FakeTensor):
        if _has_symbolic_geometry(tensor):
            return None
        return int(tensor.untyped_storage()._cdata)
    ptr = tensor.untyped_storage().data_ptr()
    return None if ptr == 0 else int(ptr)


def _byte_span_for_key(tensor: torch.Tensor, key: int) -> tuple[int, int, int]:
    elem_bytes = tensor.element_size()
    start = int(tensor.storage_offset()) * elem_bytes
    span = sum((s - 1) * st for s, st in zip(tensor.shape, tensor.stride(), strict=True) if s > 0)
    return key, start, start + (span + 1) * elem_bytes


def storage_byte_span(tensor: torch.Tensor) -> tuple[int, int, int] | None:
    """Return contiguous ``(storage_key, start_byte, end_byte)`` or ``None`` if empty/symbolic."""
    key = tensor_storage_key(tensor)
    if key is None or tensor.numel() == 0:
        return None
    start = int(tensor.storage_offset()) * tensor.element_size()
    end = start + int(tensor.numel()) * tensor.element_size()
    return key, start, end


def strided_byte_span(tensor: torch.Tensor) -> tuple[int, int, int] | None:
    """Return conservative ``(storage_key, start_byte, end_byte)`` for any strided tensor."""
    key = tensor_storage_key(tensor)
    if key is None or tensor.numel() == 0:
        return None
    return _byte_span_for_key(tensor, key)


def spans_overlap(a: tuple[int, int, int] | None, b: tuple[int, int, int] | None) -> bool:
    """Return whether two ``(storage_key, start_byte, end_byte)`` spans overlap."""
    if a is None or b is None or a[0] != b[0]:
        return False
    return bool(a[1] < b[2] and b[1] < a[2])


def _overlap_storage_identity(tensor: torch.Tensor) -> tuple[object, int] | None:
    storage = tensor.untyped_storage()
    if isinstance(tensor, FakeTensor) or tensor.device.type == "meta":
        return storage._cdata, 0
    ptr = storage.data_ptr()
    if ptr == 0:
        return None
    return _CONCRETE_ADDRESS_SPACE, ptr


def _tensor_byte_geometry(
    tensor: torch.Tensor, base_ptr: int
) -> tuple[int, int, tuple[tuple[int, int], ...]] | None:
    """Return ``(start_byte, end_byte, periodic_reps)`` or ``None`` if symbolic."""
    if _has_symbolic_geometry(tensor):
        return None
    shape = tensor.shape
    strides = tensor.stride()
    offset = tensor.storage_offset()
    elem_size = tensor.element_size()
    start = base_ptr + int(offset) * elem_size
    if tensor.is_contiguous():
        length = int(tensor.numel()) * elem_size
        return start, start + length, ((length, 0),)

    active: list[tuple[int, int]] = []
    for size, stride in zip(shape, strides, strict=True):
        if size <= 1:
            continue
        st = int(stride)
        if st < 0:
            return start, start, ()
        if st > 0:
            active.append((st, int(size)))
    active.sort()

    block_elems = 1
    split_idx = 0
    for stride, size in active:
        if stride != block_elems:
            break
        block_elems *= size
        split_idx += 1
    block_bytes = block_elems * elem_size
    outer = active[split_idx:]
    end = start + (sum((size - 1) * stride for stride, size in active) + 1) * elem_size
    if not outer:
        return start, end, ((block_bytes, 0),)
    fine_mod = math.gcd(*(stride * elem_size for stride, _ in outer))
    if len(outer) == 1:
        return start, end, ((block_bytes, fine_mod),)
    outer_step = outer[-1][0] * elem_size
    coarse_len = (end - start) - (outer[-1][1] - 1) * outer_step
    return start, end, ((block_bytes, fine_mod), (coarse_len, outer_step))


def _periodic_mod_disjoint(
    a_start: int,
    a_len: int,
    a_mod: int,
    b_start: int,
    b_len: int,
    b_mod: int,
) -> bool:
    period = math.gcd(a_mod, b_mod)
    if period <= 0:
        return False
    rem = (b_start - a_start) % period
    return rem >= a_len and (period - rem) >= b_len


def tensors_may_overlap(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    conservative_under_compile: bool = False,
) -> bool:
    """Check whether two strided tensors may share overlapping storage bytes.

    Exits in O(1) when allocations or bounding boxes are disjoint, and proves
    disjointness for periodic interleaved layouts (such as AoS ``PageCache`` slabs
    and inner-dimension strided arenas) whose bounding boxes overlap.

    When ``conservative_under_compile=True``, falls back to ``_base`` identity under
    Dynamo tracing and conservatively returns ``True`` when two tensors share storage
    with symbolic ``SymInt`` geometry.
    """
    if (
        a.device != b.device
        or any(isinstance(dim, int) and dim == 0 for dim in a.shape)
        or any(isinstance(dim, int) and dim == 0 for dim in b.shape)
    ):
        return False
    if torch.compiler.is_dynamo_compiling():
        if not conservative_under_compile:
            return False
        base_a = a._base if a._base is not None else a
        base_b = b._base if b._base is not None else b
        return base_a is base_b
    a, b = unwrap_functional(a), unwrap_functional(b)
    a_id = _overlap_storage_identity(a)
    b_id = _overlap_storage_identity(b)
    if a_id is None or b_id is None or a_id[0] != b_id[0]:
        return False
    a_geom = _tensor_byte_geometry(a, a_id[1])
    b_geom = _tensor_byte_geometry(b, b_id[1])
    if a_geom is None or b_geom is None:
        return conservative_under_compile
    a_start, a_end, a_reps = a_geom
    b_start, b_end, b_reps = b_geom
    return (
        not a_reps
        or not b_reps
        or (
            a_end > b_start
            and b_end > a_start
            and not any(
                _periodic_mod_disjoint(a_start, a_len, a_mod, b_start, b_len, b_mod)
                for a_len, a_mod in a_reps
                for b_len, b_mod in b_reps
            )
        )
    )


def is_aligned_inplace_pair(
    out: torch.Tensor,
    inp: torch.Tensor,
    *,
    flatten_groups: bool = False,
    require_contiguous: bool = True,
) -> bool:
    """Return whether ``out`` and ``inp`` address identical storage in matching order.

    When ``require_contiguous=True`` (default), both tensors must be contiguous
    in row order (optionally flattening ``inp``'s last two dimensions when
    ``flatten_groups=True``). When ``require_contiguous=False``, arbitrary
    matching strided views with concrete geometry are accepted.
    """
    if flatten_groups and not require_contiguous:
        raise ValueError("flatten_groups requires require_contiguous=True")
    if not flatten_groups and out is inp:
        return bool(
            (not require_contiguous or out.is_contiguous())
            and (torch.compiler.is_dynamo_compiling() or not (out.is_neg() or out.is_conj()))
        )
    if torch.compiler.is_dynamo_compiling():
        return False
    out_u, inp_u = unwrap_functional(out), unwrap_functional(inp)
    out_id = _overlap_storage_identity(out_u)
    inp_id = _overlap_storage_identity(inp_u)
    if (
        out_u.device != inp_u.device
        or out_u.dtype is not inp_u.dtype
        or out_u.is_neg()
        or out_u.is_conj()
        or inp_u.is_neg()
        or inp_u.is_conj()
        or out_id is None
        or inp_id is None
        or out_id[0] != inp_id[0]
        or _has_symbolic_geometry(out_u)
        or _has_symbolic_geometry(inp_u)
        or out_id[1] + int(out_u.storage_offset()) * out_u.element_size()
        != inp_id[1] + int(inp_u.storage_offset()) * inp_u.element_size()
    ):
        return False
    out_shape, inp_shape = out_u.shape, inp_u.shape
    if require_contiguous:
        return (
            out_u.is_contiguous()
            and inp_u.is_contiguous()
            and (
                out_shape == inp_shape
                if not flatten_groups
                else (
                    inp_u.ndim >= 2
                    and tuple(out_shape[:-1]) == tuple(inp_shape[:-2])
                    and out_shape[-1] == inp_shape[-2] * inp_shape[-1]
                )
            )
        )
    return out_shape == inp_shape and all(
        out_st == inp_st
        for size, out_st, inp_st in zip(out_shape, out_u.stride(), inp_u.stride(), strict=True)
        if size > 1
    )


def is_static_int(value: object) -> TypeGuard[int]:
    """Return whether ``value`` is a concrete Python ``int`` (not a ``bool`` or ``SymInt``)."""
    return isinstance(value, int) and not isinstance(value, bool) and has_static_value(value)


def resolve_neg_conj(tensor: torch.Tensor) -> torch.Tensor:
    """Materialize lazy neg/conj views (unconditionally while compiling so proxies stay clean)."""
    if torch.compiler.is_compiling() or tensor.is_neg() or tensor.is_conj():
        return torch.resolve_neg(torch.resolve_conj(tensor))
    return tensor


def check_nonoverlapping_strides(tensor: torch.Tensor, *, name: str) -> None:
    """Reject broadcast, negative, or self-overlapping strides on concrete non-empty tensors."""
    if torch.compiler.is_compiling() or tensor.numel() == 0:
        return
    if any(isinstance(v, torch.SymInt) for v in (*tensor.shape, *tensor.stride())):
        return
    active: list[tuple[int, int]] = []
    for dim_idx, (dim_size, stride) in enumerate(zip(tensor.shape, tensor.stride(), strict=True)):
        if dim_size > 1:
            if stride == 0:
                raise ValueError(f"{name} must not use broadcast or self-overlapping strides")
            if stride < 0:
                raise ValueError(
                    f"{name} must have positive strides (got {stride} on dim {dim_idx})"
                )
            active.append((stride, dim_size))
    active.sort()
    max_span = 0
    for stride, dim_size in active:
        if stride <= max_span:
            raise ValueError(f"{name} must not use broadcast or self-overlapping strides")
        max_span += (dim_size - 1) * stride


def slice_seq_broadcast(
    tensor: torch.Tensor, start: int, stop: int, *, contiguous: bool = False
) -> torch.Tensor:
    """Slice ``[start:stop]`` along the sequence axis of a 1-D/2-D/3-D broadcastable tensor."""
    if tensor.ndim <= 1:
        return tensor
    sliced = (
        (tensor if tensor.shape[0] == 1 else tensor[start:stop])
        if tensor.ndim == 2
        else (tensor if tensor.shape[1] == 1 else tensor[:, start:stop])
    )
    return sliced.contiguous() if contiguous else sliced


def slice_seq_indices(
    indices: torch.Tensor, batch: int, seq_len: int, start: int, stop: int
) -> torch.Tensor:
    """Slice ``[start:stop]`` from flattened ``[batch * seq_len]`` per-row indices."""
    return indices.view(batch, seq_len)[:, start:stop].reshape(-1).contiguous()


__all__ = [
    "DEFAULT_WORKSPACE_BYTES",
    "INT64_MAX",
    "SUPPORTED_LOGICAL_DTYPES",
    "PrevalidationSlot",
    "all_finite",
    "autocast_disabled",
    "balance_chunk_size",
    "check_nonoverlapping_strides",
    "check_tensor_mutability",
    "decode_compile_float",
    "encode_compile_float",
    "in_fake_mode",
    "is_aligned_inplace_pair",
    "is_fake_or_compiling",
    "is_fake_tensor",
    "is_static_int",
    "is_unfused_linear_inputs",
    "reject_autograd",
    "require_int_in_range",
    "require_strided",
    "resolve_neg_conj",
    "slice_seq_broadcast",
    "slice_seq_indices",
    "spans_overlap",
    "storage_byte_span",
    "strided_byte_span",
    "tensor_storage_key",
    "tensors_may_overlap",
    "unfused_linear_inputs",
    "unwrap_functional",
    "validate_finite_float",
    "validate_nonnegative_finite_float",
    "validate_nonnegative_int",
    "validate_positive_finite_float",
    "validate_seed_int64",
    "validate_workspace_bytes",
]
