"""Boundary validation, custom_op registration, and dispatch for recurrent operators."""

from __future__ import annotations

import contextlib
import math
from collections.abc import Iterator
from contextvars import ContextVar

import torch
from torch._guards import detect_fake_mode
from torch._subclasses.fake_tensor import FakeTensor

from piper_kernels._triton import runtime
from piper_kernels._validation import validate_finite_float, validate_nonnegative_int

from .reference import (
    ConvActivation,
    NormGateType,
    causal_conv1d_reference,
    rms_norm_reference,
)

_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_VALID_CONV_ACTIVATIONS = frozenset({"none", "silu"})
_VALID_NORM_GATE_TYPES = frozenset({"silu", "sigmoid"})

_VALIDATED_CONV1D: ContextVar[tuple[int, ...] | None] = ContextVar(
    "piper_causal_conv1d_validated_state", default=None
)


@contextlib.contextmanager
def _prevalidated_conv1d(tensors: tuple[torch.Tensor | None, ...]) -> Iterator[None]:
    token = _VALIDATED_CONV1D.set(tuple(id(t) for t in tensors))
    try:
        yield
    finally:
        _VALIDATED_CONV1D.reset(token)


def _is_fake_or_compiling(tensors: tuple[torch.Tensor | None, ...]) -> bool:
    if torch.compiler.is_compiling():
        return True
    non_null = tuple(t for t in tensors if t is not None)
    return any(isinstance(t, FakeTensor) or t.device.type == "meta" for t in non_null) or (
        detect_fake_mode(non_null) is not None
    )


def _reject_autograd(*tensors: torch.Tensor | None, operator: str) -> None:
    if torch.is_grad_enabled() and any(
        isinstance(t, torch.Tensor) and t.requires_grad for t in tensors
    ):
        raise RuntimeError(f"{operator} does not support autograd; wrap calls in inference_mode()")


def _require_strided(tensor: torch.Tensor, *, name: str, allow_neg_conj: bool = False) -> None:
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


def _tensors_may_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Conservatively check whether two concrete strided tensors share overlapping storage."""
    if a.numel() == 0 or b.numel() == 0 or a.device != b.device:
        return False
    if isinstance(a, FakeTensor) or isinstance(b, FakeTensor) or a.device.type == "meta":
        return False
    pa = a.untyped_storage().data_ptr()
    pb = b.untyped_storage().data_ptr()
    if pa == 0 or pb == 0 or pa != pb:
        return False
    ea = a.element_size()
    eb = b.element_size()
    a_start = a.storage_offset() * ea
    b_start = b.storage_offset() * eb
    a_span = sum((s - 1) * st for s, st in zip(a.shape, a.stride(), strict=True) if s > 0) * ea + ea
    b_span = sum((s - 1) * st for s, st in zip(b.shape, b.stride(), strict=True) if s > 0) * eb + eb
    return bool(a_start < b_start + b_span and b_start < a_start + a_span)


def _validate_conv_weight_bias(
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    channels: int | torch.SymInt,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[torch.Tensor, int | torch.SymInt]:
    _require_strided(weight, name="weight")
    if weight.device != device:
        raise ValueError(f"weight must be on {device}, got {weight.device}")
    if weight.dtype not in (dtype, torch.float32):
        raise ValueError(f"weight dtype must match x ({dtype}) or float32, got {weight.dtype}")
    if weight.ndim == 2:
        weight_2d = weight
    elif weight.ndim == 3 and weight.shape[1] == 1:
        weight_2d = weight.squeeze(1)
    else:
        raise ValueError(
            "weight must have shape [channels, kernel_size] or [channels, 1, kernel_size], "
            f"got {tuple(weight.shape)}"
        )
    if weight_2d.shape[0] != channels:
        raise ValueError(f"weight channels ({weight_2d.shape[0]}) must match x ({channels})")
    kernel_size = weight_2d.shape[1]
    if kernel_size < 1:
        raise ValueError(f"weight kernel_size must be >= 1, got {kernel_size}")

    if bias is not None:
        _require_strided(bias, name="bias")
        if bias.device != device:
            raise ValueError(f"bias must be on {device}, got {bias.device}")
        if bias.dtype not in (dtype, torch.float32):
            raise ValueError(f"bias dtype must match x ({dtype}) or float32, got {bias.dtype}")
        if bias.ndim != 1 or bias.shape[0] != channels:
            raise ValueError(f"bias must have shape [{channels}], got {tuple(bias.shape)}")
    return weight_2d, kernel_size


def _validate_int32_1d(
    tensor: torch.Tensor,
    *,
    name: str,
    batch: int | torch.SymInt,
    device: torch.device,
) -> None:
    _require_strided(tensor, name=name)
    if tensor.device != device:
        raise ValueError(f"{name} must be on {device}, got {tensor.device}")
    if tensor.dtype is not torch.int32:
        raise ValueError(f"{name} must have dtype int32, got {tensor.dtype}")
    if tensor.ndim != 1 or tensor.shape[0] != batch:
        raise ValueError(f"{name} must have shape [{batch}], got {tuple(tensor.shape)}")


def _validate_conv_pending_and_indices(
    pending_x: torch.Tensor | None,
    pending_len: torch.Tensor | None,
    state_indices: torch.Tensor | None,
    *,
    has_state: bool,
    batch: int | torch.SymInt,
    channels: int | torch.SymInt,
    dtype: torch.dtype,
    device: torch.device,
) -> None:
    if (pending_x is None) != (pending_len is None):
        raise ValueError("pending_x and pending_len must be provided together")
    if pending_x is not None:
        assert pending_len is not None
        _require_strided(pending_x, name="pending_x")
        if pending_x.device != device:
            raise ValueError(f"pending_x must be on {device}, got {pending_x.device}")
        if pending_x.dtype is not dtype:
            raise ValueError(f"pending_x dtype ({pending_x.dtype}) must match x ({dtype})")
        if pending_x.ndim != 3 or pending_x.shape[0] != batch or pending_x.shape[2] != channels:
            raise ValueError(
                f"pending_x must have shape [{batch}, pending_cap, {channels}], "
                f"got {tuple(pending_x.shape)}"
            )
        _validate_int32_1d(pending_len, name="pending_len", batch=batch, device=device)

    if state_indices is not None:
        if not has_state:
            raise ValueError("state_indices requires conv_state to be provided")
        _validate_int32_1d(state_indices, name="state_indices", batch=batch, device=device)


def _validate_conv_state(
    conv_state: torch.Tensor,
    *,
    batch: int | torch.SymInt,
    state_len: int | torch.SymInt,
    channels: int | torch.SymInt,
    dtype: torch.dtype,
    device: torch.device,
    state_indices: torch.Tensor | None,
    will_mutate: bool,
) -> None:
    _require_strided(conv_state, name="conv_state")
    if conv_state.device != device:
        raise ValueError(f"conv_state must be on {device}, got {conv_state.device}")
    if conv_state.dtype is not dtype:
        raise ValueError(f"conv_state dtype {conv_state.dtype} must match x dtype {dtype}")
    if conv_state.ndim != 3:
        raise ValueError(
            f"conv_state must have shape [num_slots, state_len, channels], "
            f"got {tuple(conv_state.shape)}"
        )
    if conv_state.shape[1] != state_len or conv_state.shape[2] != channels:
        raise ValueError(
            f"conv_state must have shape [num_slots, {state_len}, {channels}], "
            f"got {tuple(conv_state.shape)}"
        )
    if state_indices is None and conv_state.shape[0] != batch:
        raise ValueError(
            f"conv_state must have batch size {batch} when state_indices is None, "
            f"got {conv_state.shape[0]}"
        )
    if conv_state.numel() > 0:
        s0, s1, s2 = conv_state.stride()
        if channels > 1 and s2 != 1:
            raise ValueError(f"conv_state must have contiguous channels (stride(2) == 1), got {s2}")
        if state_len > 1 and s1 < channels:
            raise ValueError(f"conv_state stride(1) ({s1}) must be >= channels ({channels})")
        min_slot_stride = state_len * s1 if state_len > 1 else channels
        if conv_state.shape[0] > 1 and s0 < min_slot_stride:
            raise ValueError(
                f"conv_state slots must not overlap: stride(0)={s0} < {min_slot_stride}"
            )
    if (
        will_mutate
        and not torch.compiler.is_compiling()
        and conv_state.is_inference()
        and not torch.is_inference_mode_enabled()
    ):
        raise RuntimeError(
            "Inplace update to inference tensor conv_state outside InferenceMode is not allowed."
        )


def _validate_causal_conv1d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    dilation: int,
    activation: str,
    conv_state: torch.Tensor | None,
    state_indices: torch.Tensor | None,
    pending_x: torch.Tensor | None,
    pending_len: torch.Tensor | None,
    commit: bool,
) -> tuple[torch.Tensor, int | torch.SymInt]:
    """Validate all ``causal_conv1d`` metadata before mutating any state."""
    if not isinstance(commit, bool):
        raise TypeError(f"commit must be a bool, got {type(commit).__name__}")
    validate_nonnegative_int(dilation, "causal_conv1d dilation must be a positive integer")
    if isinstance(dilation, torch.SymInt):
        torch._check(dilation >= 1, lambda: "causal_conv1d dilation must be >= 1")
    elif dilation < 1:
        raise ValueError(f"causal_conv1d dilation must be >= 1, got {dilation}")
    if activation not in _VALID_CONV_ACTIVATIONS:
        raise ValueError(
            f"causal_conv1d activation must be one of {sorted(_VALID_CONV_ACTIVATIONS)}, "
            f"got {activation!r}"
        )

    _require_strided(x, name="x")
    if x.ndim != 3:
        raise ValueError(f"x must have shape [batch, seq_len, channels], got {tuple(x.shape)}")
    if x.dtype not in _SUPPORTED_DTYPES:
        raise ValueError(f"x dtype must be float16, bfloat16, or float32, got {x.dtype}")

    batch, _seq_len, channels = x.shape
    device = x.device
    dtype = x.dtype

    weight_2d, kernel_size = _validate_conv_weight_bias(
        weight, bias, channels=channels, dtype=dtype, device=device
    )
    _validate_conv_pending_and_indices(
        pending_x,
        pending_len,
        state_indices,
        has_state=conv_state is not None,
        batch=batch,
        channels=channels,
        dtype=dtype,
        device=device,
    )

    state_len = (kernel_size - 1) * dilation
    if conv_state is not None:
        has_state_len = True if isinstance(state_len, torch.SymInt) else state_len > 0
        will_mutate = has_state_len and (commit or pending_x is not None)
        _validate_conv_state(
            conv_state,
            batch=batch,
            state_len=state_len,
            channels=channels,
            dtype=dtype,
            device=device,
            state_indices=state_indices,
            will_mutate=will_mutate,
        )
        if will_mutate and not torch.compiler.is_compiling():
            for name, read_tensor in (
                ("x", x),
                ("weight", weight),
                ("bias", bias),
                ("pending_x", pending_x),
                ("pending_len", pending_len),
                ("state_indices", state_indices),
            ):
                if read_tensor is not None and _tensors_may_overlap(read_tensor, conv_state):
                    raise ValueError(f"{name} must not overlap conv_state in storage")

    return weight_2d, state_len


@torch.library.custom_op("piper_kernels::causal_conv1d", mutates_args=("conv_state",))
def _causal_conv1d_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    dilation: int,
    activation: str,
    conv_state: torch.Tensor | None,
    state_indices: torch.Tensor | None,
    pending_x: torch.Tensor | None,
    pending_len: torch.Tensor | None,
    commit: bool,
) -> torch.Tensor:
    tensors = (x, weight, bias, conv_state, state_indices, pending_x, pending_len)
    cached = _VALIDATED_CONV1D.get()
    if cached is not None:
        _VALIDATED_CONV1D.set(None)
    if cached is None or cached != tuple(id(t) for t in tensors):
        _reject_autograd(*tensors, operator="causal_conv1d")
        weight_2d, _ = _validate_causal_conv1d(
            x,
            weight,
            bias,
            dilation,
            activation,
            conv_state,
            state_indices,
            pending_x,
            pending_len,
            commit,
        )
    else:
        weight_2d = weight.squeeze(1) if weight.ndim == 3 else weight

    if x.device.type == "meta":
        return torch.empty(x.shape, dtype=x.dtype, device=x.device)

    act: ConvActivation = "silu" if activation == "silu" else "none"
    if runtime.supports_device(x.device):
        from . import triton_conv1d  # noqa: PLC0415 - lazy GPU Triton dependency

        return triton_conv1d.causal_conv1d_triton(
            x,
            weight_2d,
            bias,
            dilation=dilation,
            activation=act,
            conv_state=conv_state,
            state_indices=state_indices,
            pending_x=pending_x,
            pending_len=pending_len,
            commit=commit,
        )

    return causal_conv1d_reference(
        x,
        weight_2d,
        bias,
        dilation=dilation,
        activation=act,
        conv_state=conv_state,
        state_indices=state_indices,
        pending_x=pending_x,
        pending_len=pending_len,
        commit=commit,
    )


@_causal_conv1d_op.register_fake
def _causal_conv1d_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    dilation: int,
    activation: str,
    conv_state: torch.Tensor | None,
    state_indices: torch.Tensor | None,
    pending_x: torch.Tensor | None,
    pending_len: torch.Tensor | None,
    commit: bool,
) -> torch.Tensor:
    tensors = (x, weight, bias, conv_state, state_indices, pending_x, pending_len)
    _reject_autograd(*tensors, operator="causal_conv1d")
    _validate_causal_conv1d(
        x,
        weight,
        bias,
        dilation,
        activation,
        conv_state,
        state_indices,
        pending_x,
        pending_len,
        commit,
    )
    return torch.empty(x.shape, dtype=x.dtype, device=x.device)


def causal_conv1d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    dilation: int = 1,
    activation: ConvActivation = "none",
    conv_state: torch.Tensor | None = None,
    state_indices: torch.Tensor | None = None,
    pending_x: torch.Tensor | None = None,
    pending_len: torch.Tensor | None = None,
    commit: bool = True,
) -> torch.Tensor:
    """Apply parameterized causal depthwise 1-D convolution with optional state caching.

    Args:
        x: Input activations of shape ``[batch, seq_len, channels]`` in ``float16``,
            ``bfloat16``, or ``float32`` (arbitrary strides supported; fastest when
            ``x.stride(-1) == 1``).
        weight: Depthwise convolution weights of shape ``[channels, kernel_size]`` or
            ``[channels, 1, kernel_size]`` (``nn.Conv1d`` layout) on ``x.device`` with
            dtype matching ``x`` or ``float32``.
        bias: Optional bias of shape ``[channels]`` on ``x.device`` with dtype matching
            ``x`` or ``float32``.
        dilation: Positive integer tap spacing (``1`` for GDN/Mamba, ``3`` for Qwen4 PLE).
        activation: Optional fused elementwise activation (``"none"`` or ``"silu"``).
        conv_state: Optional caller-owned shift buffer of shape
            ``[num_slots, (kernel_size - 1) * dilation, channels]`` in ``x.dtype`` with
            contiguous channels and non-overlapping slots. Mutated in place when
            ``commit=True`` or ``pending_x`` is provided.
        state_indices: Optional 1-D ``int32`` slot mapping of shape ``[batch]`` into
            ``conv_state``; indices ``< 0`` or ``>= num_slots`` are treated as zero
            initial history and skipped on writeback. For mutating calls (``commit=True``
            or ``pending_x`` provided), valid in-range slot indices within a batch must
            be distinct (an unchecked caller precondition to avoid inference-time content
            scans or host readbacks; duplicate out-of-range guard slots are allowed).
            When ``None``, row ``b`` maps to ``conv_state[b]``.
        pending_x: Optional uncommitted draft tokens ``[batch, pending_cap, channels]``
            from a prior speculative verify pass (must be paired with ``pending_len``).
        pending_len: Optional 1-D ``int32`` accepted prefix counts ``[batch]`` clamped
            to ``[0, pending_cap]``; replayed into ``conv_state`` before evaluating ``x``.
        commit: When ``True`` (default), advance ``conv_state`` through ``pending_x``
            (if provided) and ``x``. When ``False``, evaluate ``x`` read-only while
            committing only ``pending_x[:pending_len]`` (leaving ``conv_state`` untouched
            when ``pending_x`` is ``None``).

    Returns:
        Convolved activations of shape ``[batch, seq_len, channels]`` in ``x.dtype``.
        Accumulates in FP32 and never issues host readbacks or synchronizations.
    """
    tensors = (x, weight, bias, conv_state, state_indices, pending_x, pending_len)
    _reject_autograd(*tensors, operator="causal_conv1d")
    _validate_causal_conv1d(
        x,
        weight,
        bias,
        dilation,
        activation,
        conv_state,
        state_indices,
        pending_x,
        pending_len,
        commit,
    )
    if _is_fake_or_compiling(tensors):
        return torch.ops.piper_kernels.causal_conv1d.default(
            x,
            weight,
            bias,
            dilation,
            activation,
            conv_state,
            state_indices,
            pending_x,
            pending_len,
            commit,
        )
    with _prevalidated_conv1d(tensors):
        return torch.ops.piper_kernels.causal_conv1d.default(
            x,
            weight,
            bias,
            dilation,
            activation,
            conv_state,
            state_indices,
            pending_x,
            pending_len,
            commit,
        )


_MAX_EXACT_OVERLAP_SPAN = 1 << 20


def _bitset_union_disjoint(base: int, count: int, stride: int) -> int | None:
    """Return ``union_{k=0}^{count-1} (base << (k * stride))``, or ``None`` on collision."""
    acc = 0
    acc_elems = 0
    cur = base
    cur_elems = 1
    rem = count
    while rem > 0:
        if rem & 1:
            shifted = cur << (acc_elems * stride)
            if acc & shifted:
                return None
            acc |= shifted
            acc_elems += cur_elems
        rem >>= 1
        if rem > 0:
            shifted_cur = cur << (cur_elems * stride)
            if cur & shifted_cur:
                return None
            cur |= shifted_cur
            cur_elems <<= 1
    return acc


def _reduce_stride_axes(pairs: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Peel decoupled outer/inner axes and divide by common stride GCD until fixed point."""
    reduced = sorted(pairs)
    while len(reduced) > 1:
        prefix_span = sum((n - 1) * s for s, n in reduced[:-1])
        if reduced[-1][0] > prefix_span:
            reduced.pop()
            continue
        suffix_gcd = math.gcd(*(s for s, _ in reduced[1:]))
        if (reduced[0][1] - 1) * reduced[0][0] < suffix_gcd:
            reduced.pop(0)
            continue
        common_gcd = math.gcd(*(s for s, _ in reduced))
        if common_gcd > 1:
            reduced = [(s // common_gcd, n) for s, n in reduced]
            continue
        break
    return reduced


def _has_pairwise_stride_collision(pairs: list[tuple[int, int]]) -> bool:
    for idx, (s_i, n_i) in enumerate(pairs):
        for s_j, n_j in pairs[idx + 1 :]:
            g = math.gcd(s_i, s_j)
            if (s_j // g) < n_i and (s_i // g) < n_j:
                return True
    return False


def _coupled_axes_overlap(reduced: list[tuple[int, int]]) -> bool:
    if len(reduced) <= 1:
        return False
    total_span = sum((n - 1) * s for s, n in reduced) + 1
    if (
        total_span < math.prod(n for _, n in reduced)
        or _has_pairwise_stride_collision(reduced)
        or total_span > _MAX_EXACT_OVERLAP_SPAN
    ):
        return True
    seen = 1
    for stride, size in reduced:
        merged = _bitset_union_disjoint(seen, size, stride)
        if merged is None:
            return True
        seen = merged
    return False


def _has_internal_overlap(tensor: torch.Tensor) -> bool:
    """Soundly check whether a concrete strided tensor maps multiple indices to one offset.

    Returns ``False`` only when all element offsets are proven distinct (via O(ndim)
    axis peeling and GCD reduction for standard views, or an exact binary-doubling
    bitset check for coupled multi-axis ``as_strided`` layouts within the bounded span).
    Fails closed (returns ``True``) if an adversarial coupled layout exceeds the exact
    span budget.
    """
    if tensor.is_contiguous():
        return False
    shape = tensor.shape
    strides = tensor.stride()
    if (
        any(isinstance(d, torch.SymInt) for d in shape)
        or any(isinstance(s, torch.SymInt) for s in strides)
        or any(size == 0 for size in shape)
    ):
        return False
    pairs: list[tuple[int, int]] = []
    for size, stride in zip(shape, strides, strict=True):
        if size > 1:
            if stride <= 0:
                return True
            pairs.append((int(stride), int(size)))
    return _coupled_axes_overlap(_reduce_stride_axes(pairs))


def _is_identical_element_layout(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a is b:
        return True
    if isinstance(a, FakeTensor) or isinstance(b, FakeTensor) or a.device.type == "meta":
        return False
    return bool(
        a.dtype is b.dtype
        and tuple(a.shape) == tuple(b.shape)
        and tuple(a.stride()) == tuple(b.stride())
        and a.storage_offset() == b.storage_offset()
        and a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()
    )


def _validate_rms_norm_residual(
    residual: torch.Tensor,
    *,
    x: torch.Tensor,
    weight: torch.Tensor | None,
    gate: torch.Tensor | None,
) -> None:
    _require_strided(residual, name="residual", allow_neg_conj=False)
    if residual.device != x.device:
        raise ValueError(f"residual must be on {x.device}, got {residual.device}")
    if residual.dtype is not x.dtype:
        raise ValueError(f"residual dtype must match x ({x.dtype}), got {residual.dtype}")
    if tuple(residual.shape) != tuple(x.shape):
        raise ValueError(
            f"residual shape {tuple(residual.shape)} must match x shape {tuple(x.shape)}"
        )
    if (
        not torch.compiler.is_compiling()
        and residual.is_inference()
        and not torch.is_inference_mode_enabled()
    ):
        raise RuntimeError(
            "Inplace update to inference tensor outside InferenceMode is not allowed."
        )
    if not torch.compiler.is_compiling():
        if _has_internal_overlap(residual):
            raise ValueError("residual must not have overlapping storage")
        if weight is not None and _tensors_may_overlap(residual, weight):
            raise ValueError("weight must not overlap residual in storage")
        if gate is not None and _tensors_may_overlap(residual, gate):
            raise ValueError("gate must not overlap residual in storage")
        if _tensors_may_overlap(residual, x) and not _is_identical_element_layout(residual, x):
            raise ValueError("x must not partially overlap residual in storage")


def _validate_rms_norm_tensors(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    gate: torch.Tensor | None,
    residual: torch.Tensor | None,
    resolved_offset: float,
) -> None:
    hidden_dim = x.shape[-1]
    device = x.device
    dtype = x.dtype

    if weight is not None:
        _require_strided(weight, name="weight", allow_neg_conj=True)
        if weight.device != device:
            raise ValueError(f"weight must be on {device}, got {weight.device}")
        if weight.dtype not in (dtype, torch.float32):
            raise ValueError(f"weight dtype must match x ({dtype}) or float32, got {weight.dtype}")
        if weight.ndim != 1 or weight.shape[0] != hidden_dim:
            raise ValueError(f"weight must have shape [{hidden_dim}], got {tuple(weight.shape)}")
    elif isinstance(resolved_offset, torch.SymFloat):
        torch._check(resolved_offset == 0.0, lambda: "weight_offset requires weight to be provided")
    elif resolved_offset != 0.0:
        raise ValueError("weight_offset requires weight to be provided")

    if gate is not None:
        _require_strided(gate, name="gate", allow_neg_conj=True)
        if gate.device != device:
            raise ValueError(f"gate must be on {device}, got {gate.device}")
        if gate.dtype not in (dtype, torch.float32):
            raise ValueError(f"gate dtype must match x ({dtype}) or float32, got {gate.dtype}")
        if tuple(gate.shape) != tuple(x.shape):
            raise ValueError(f"gate shape {tuple(gate.shape)} must match x shape {tuple(x.shape)}")

    if residual is not None:
        _validate_rms_norm_residual(residual, x=x, weight=weight, gate=gate)


def _validate_rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    gate: torch.Tensor | None,
    gate_type: str,
    eps: float | None,
    weight_offset: float | None,
    residual: torch.Tensor | None = None,
) -> tuple[float, float]:
    _require_strided(x, name="x", allow_neg_conj=True)
    if x.ndim < 1:
        raise ValueError(f"x must have at least 1 dimension, got shape {tuple(x.shape)}")
    if x.dtype not in _SUPPORTED_DTYPES:
        raise ValueError(f"x dtype must be float16, bfloat16, or float32, got {x.dtype}")
    if gate_type not in _VALID_NORM_GATE_TYPES:
        raise ValueError(
            f"gate_type must be one of {sorted(_VALID_NORM_GATE_TYPES)}, got {gate_type!r}"
        )
    if eps is None:
        resolved_eps = 1e-6
    else:
        resolved_eps = validate_finite_float(eps, "rms_norm eps must be finite and non-negative")
        if torch.compiler.is_compiling() or isinstance(resolved_eps, torch.SymFloat):
            torch._check(resolved_eps >= 0.0, lambda: "rms_norm eps must be non-negative")
        elif resolved_eps < 0.0:
            raise ValueError(f"rms_norm eps must be non-negative, got {resolved_eps}")
    resolved_offset = (
        0.0
        if weight_offset is None
        else validate_finite_float(weight_offset, "rms_norm weight_offset must be a finite float")
    )
    _validate_rms_norm_tensors(x, weight, gate, residual, resolved_offset)
    if residual is not None:
        _reject_autograd(x, weight, gate, residual, operator="rms_norm with residual")
    return resolved_eps, resolved_offset


def rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor | None = None,
    *,
    gate: torch.Tensor | None = None,
    gate_type: NormGateType = "silu",
    eps: float | None = None,
    weight_offset: float | None = None,
    residual: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply FP32-accumulated RMSNorm with optional in-place residual add, scale, and gate.

    Supports plain RMSNorm (``gate=None``), zero-centered ``(weight_offset + weight)``
    scaling (e.g. ``weight_offset=1.0``; defaults to ``0.0``), gated RMSNorm
    (``gate_type="silu"`` or ``"sigmoid"``), and fused in-place residual addition
    (``residual`` updated in place to ``(residual + x).to(residual.dtype)`` before
    normalization; inference-only) across arbitrary ``[..., hidden_dim]`` shapes
    (``eps`` defaults to ``1e-6``). Runs a single fused Triton kernel on supported GPUs
    (eager, CUDA Graph, and ``torch.compile``) and a portable PyTorch reference on CPU,
    ``meta``, or autograd paths (when ``residual=None``).
    """
    resolved_eps, resolved_offset = _validate_rms_norm(
        x, weight, gate, gate_type, eps, weight_offset, residual
    )
    all_tensors = tuple(t for t in (x, weight, gate, residual) if t is not None)
    needs_grad = torch.is_grad_enabled() and any(t.requires_grad for t in all_tensors)
    if (x.device.type == "meta" or x.numel() == 0) and not needs_grad:
        return torch.empty(x.shape, dtype=x.dtype, device=x.device)
    is_compiling = torch.compiler.is_compiling()
    is_standalone_fake = (not is_compiling) and (detect_fake_mode(all_tensors) is not None)
    hidden_dim = x.shape[-1]
    triton_ok = (
        (x.device.type == "cuda")
        and (not needs_grad)
        and (not is_standalone_fake)
        and (not isinstance(hidden_dim, torch.SymInt))
        and (x.stride(-1) == 1)
        and (gate is None or gate.stride(-1) == 1)
        and (residual is None or residual.stride(-1) == 1)
    )
    if triton_ok and not is_compiling:
        triton_ok = not any(t.is_neg() or t.is_conj() for t in all_tensors)
    if triton_ok and (is_compiling or runtime.supports_device(x.device)):
        if is_compiling:
            x = torch.resolve_neg(torch.resolve_conj(x))
            if weight is not None:
                weight = torch.resolve_neg(torch.resolve_conj(weight))
            if gate is not None:
                gate = torch.resolve_neg(torch.resolve_conj(gate))
        try:
            from . import triton_norm  # noqa: PLC0415 - lazy GPU Triton dependency
        except ModuleNotFoundError as error:
            if error.name != "triton":
                raise
        else:
            if triton_norm.can_launch_rms_norm(x, gate, residual):
                return triton_norm.rms_norm_triton(
                    x,
                    weight,
                    gate=gate,
                    gate_type=gate_type,
                    eps=resolved_eps,
                    weight_offset=resolved_offset,
                    residual=residual,
                )

    return rms_norm_reference(
        x,
        weight,
        gate=gate,
        gate_type=gate_type,
        eps=resolved_eps,
        weight_offset=resolved_offset,
        residual=residual,
    )


__all__ = [
    "ConvActivation",
    "NormGateType",
    "causal_conv1d",
    "rms_norm",
]
