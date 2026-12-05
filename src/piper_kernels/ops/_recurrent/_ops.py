"""Boundary validation, custom_op registration, and dispatch for recurrent operators."""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from contextvars import ContextVar

import torch
from torch._guards import detect_fake_mode
from torch._subclasses.fake_tensor import FakeTensor

from piper_kernels._rms_norm import NormGateType, ResidualScaleMode, rms_norm
from piper_kernels._triton import runtime
from piper_kernels._validation import (
    reject_autograd as _reject_autograd,
)
from piper_kernels._validation import (
    require_strided as _require_strided,
)
from piper_kernels._validation import (
    tensors_may_overlap as _tensors_may_overlap,
)
from piper_kernels._validation import (
    validate_nonnegative_int,
)

from . import triton_conv1d, triton_norm
from .reference import (
    ConvActivation,
    hc_gate_mix_reference,
)

_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_VALID_CONV_ACTIVATIONS = frozenset({"none", "silu"})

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

    if not runtime.supports_device(x.device):
        raise ValueError(f"causal_conv1d requires a supported CUDA or ROCm GPU, got {x.device}")

    act: ConvActivation = "silu" if activation == "silu" else "none"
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
    if x.device.type not in ("cuda", "meta"):
        raise ValueError(f"causal_conv1d requires a supported CUDA or ROCm GPU, got {x.device}")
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


def _validate_hc_gate_mix(gate: torch.Tensor, x: torch.Tensor) -> None:
    _require_strided(x, name="x", allow_neg_conj=True)
    _require_strided(gate, name="gate", allow_neg_conj=True)
    if x.ndim < 2:
        raise ValueError(
            f"x must have shape [..., num_groups, hidden_dim] with ndim >= 2, got {tuple(x.shape)}"
        )
    if x.dtype not in _SUPPORTED_DTYPES:
        raise ValueError(f"x dtype must be float16, bfloat16, or float32, got {x.dtype}")
    num_groups, hidden_dim = x.shape[-2], x.shape[-1]
    if isinstance(num_groups, torch.SymInt):
        torch._check(num_groups >= 1, lambda: "hc_gate_mix requires num_groups >= 1")
    elif num_groups < 1:
        raise ValueError(f"hc_gate_mix requires num_groups >= 1, got {num_groups}")
    if gate.device != x.device:
        raise ValueError(f"gate must be on {x.device}, got {gate.device}")
    if gate.dtype not in (x.dtype, torch.float32):
        raise ValueError(f"gate dtype must match x ({x.dtype}) or float32, got {gate.dtype}")
    flat_shape = (*x.shape[:-2], num_groups * hidden_dim)
    if tuple(gate.shape) not in (tuple(x.shape), flat_shape):
        raise ValueError(
            f"gate shape {tuple(gate.shape)} must match x shape {tuple(x.shape)} "
            f"or flattened shape {flat_shape}"
        )


def hc_gate_mix(gate: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Compute FP32-accumulated ``(sigmoid(gate) * x).mean(dim=-2)`` over Hyper-Connection streams.

    Args:
        gate: Gate logits of shape ``[..., num_groups, hidden_dim]`` or flattened
            ``[..., num_groups * hidden_dim]`` on ``x.device`` with dtype matching ``x``
            or ``float32``.
        x: Stream activations (typically grouped-normed hidden states) of shape
            ``[..., num_groups, hidden_dim]`` in ``float16``, ``bfloat16``, or ``float32``
            with ``num_groups >= 1``.

    Returns:
        Mixed activations of shape ``[..., hidden_dim]`` in ``x.dtype``. Runs a single
        fused Triton kernel on supported GPUs (eager, CUDA Graph, and ``torch.compile``),
        with GPU PyTorch fallback for autograd and non-Triton layouts.
    """
    _validate_hc_gate_mix(gate, x)
    if x.device.type not in ("cuda", "meta"):
        raise ValueError(f"hc_gate_mix requires a supported CUDA or ROCm GPU, got {x.device}")
    out_shape = (*x.shape[:-2], x.shape[-1])
    needs_grad = torch.is_grad_enabled() and (x.requires_grad or gate.requires_grad)
    if (x.device.type == "meta" or x.numel() == 0) and not needs_grad:
        return torch.empty(out_shape, dtype=x.dtype, device=x.device)
    is_compiling = torch.compiler.is_compiling()
    is_standalone_fake = (not is_compiling) and (detect_fake_mode((gate, x)) is not None)
    if (
        x.device.type == "cuda"
        and not is_compiling
        and not is_standalone_fake
        and not needs_grad
        and not runtime.supports_device(x.device)
    ):
        raise ValueError(f"hc_gate_mix requires a supported CUDA or ROCm GPU, got {x.device}")
    hidden_dim = x.shape[-1]
    triton_ok = (
        (x.device.type == "cuda")
        and (not needs_grad)
        and (not is_standalone_fake)
        and (not isinstance(hidden_dim, torch.SymInt))
        and (x.stride(-1) == 1)
        and (gate.stride(-1) == 1)
    )
    if triton_ok and not is_compiling:
        triton_ok = not (x.is_neg() or x.is_conj() or gate.is_neg() or gate.is_conj())
    if triton_ok:
        if is_compiling:
            x = torch.resolve_neg(torch.resolve_conj(x))
            gate = torch.resolve_neg(torch.resolve_conj(gate))
        if triton_norm.can_launch_hc_gate_mix(gate, x):
            return triton_norm.hc_gate_mix_triton(gate, x)
    return hc_gate_mix_reference(gate, x)


__all__ = [
    "ConvActivation",
    "NormGateType",
    "ResidualScaleMode",
    "causal_conv1d",
    "hc_gate_mix",
    "rms_norm",
]
