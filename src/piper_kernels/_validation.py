"""Compile-safe scalar validation helpers shared across Piper Kernels.

Keep this module strictly free of Triton imports so portable CPU
and optional-dependency suites can import it anywhere.
"""

from __future__ import annotations

import contextlib
import decimal
import math
import numbers
from collections.abc import Iterator, Sequence
from contextvars import ContextVar
from typing import cast

import torch
from torch._guards import detect_fake_mode
from torch._subclasses.fake_tensor import FakeTensor
from torch.autograd import forward_ad

_MAX_FINITE_FLOAT_INT = (1 << 1024) - (1 << 970) - 1
INT64_MAX = (1 << 63) - 1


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


def static_positive_finite_float(value: object) -> float | None:
    """Return a finite positive static Python float, or None for non-static/invalid values."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        converted = float(value)
    except OverflowError:
        return None
    return (
        converted
        if math.isfinite(converted) and converted > 0.0  # noqa: TID251 - canonical SymFloat-safe owner
        else None
    )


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


def is_fake_or_compiling(tensors: Sequence[torch.Tensor | None]) -> bool:
    """Return whether execution is under Dynamo compilation or FakeTensor tracing."""
    if torch.compiler.is_compiling():
        return True
    non_null = [t for t in tensors if isinstance(t, torch.Tensor)]
    return bool(non_null) and (
        any(isinstance(t, FakeTensor) for t in non_null) or detect_fake_mode(non_null) is not None
    )


def _tensor_id_key(tensors: Sequence[torch.Tensor | None]) -> tuple[int, ...]:
    return tuple(id(t) for t in tensors if t is not None)


class PrevalidationSlot[T]:
    """One-shot thread/task-local handoff from a public wrapper into a ``custom_op`` body."""

    __slots__ = ("_var",)

    def __init__(self, name: str) -> None:
        self._var: ContextVar[tuple[tuple[int, ...], T] | None] = ContextVar(name, default=None)

    @contextlib.contextmanager
    def bind(self, tensors: Sequence[torch.Tensor | None], value: T | None) -> Iterator[None]:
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


def check_tensor_mutability(tensor: torch.Tensor, *, name: str) -> None:
    """Validate that ``tensor`` may be mutated in the current inference-mode context."""
    if tensor.is_inference() and not torch.is_inference_mode_enabled():
        raise RuntimeError(f"Cannot mutate inference {name} outside InferenceMode")
    if tensor._is_view() and torch.is_inference_mode_enabled() and not tensor.is_inference():
        raise RuntimeError(f"Cannot mutate a non-inference {name} view in inference_mode")


def tensor_storage_key(tensor: torch.Tensor) -> int | None:
    """Return a storage identity key (``data_ptr`` for real tensors, ``_cdata`` for FakeTensors)."""
    if torch.compiler.is_compiling() or tensor.device.type == "meta":
        return None
    if isinstance(tensor, FakeTensor):
        if (
            isinstance(tensor.storage_offset(), torch.SymInt)
            or any(isinstance(d, torch.SymInt) for d in tensor.shape)
            or any(isinstance(s, torch.SymInt) for s in tensor.stride())
        ):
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


def tensors_may_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Conservatively check whether two concrete strided tensors share overlapping storage."""
    if (
        torch.compiler.is_compiling()
        or isinstance(a, FakeTensor)
        or isinstance(b, FakeTensor)
        or a.device != b.device
        or a.device.type == "meta"
        or a.numel() == 0
        or b.numel() == 0
    ):
        return False
    pa = int(a.untyped_storage().data_ptr())
    pb = int(b.untyped_storage().data_ptr())
    if pa == 0 or pa != pb:
        return False
    return spans_overlap(_byte_span_for_key(a, pa), _byte_span_for_key(b, pb))


__all__ = [
    "INT64_MAX",
    "PrevalidationSlot",
    "check_tensor_mutability",
    "is_fake_or_compiling",
    "reject_autograd",
    "require_int_in_range",
    "require_strided",
    "spans_overlap",
    "static_positive_finite_float",
    "storage_byte_span",
    "strided_byte_span",
    "tensor_storage_key",
    "tensors_may_overlap",
    "validate_finite_float",
    "validate_nonnegative_int",
    "validate_positive_finite_float",
]
