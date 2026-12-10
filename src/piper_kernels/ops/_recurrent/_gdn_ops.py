"""Boundary validation, custom_op registration, and dispatch for Gated DeltaNet and gates."""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from contextvars import ContextVar

import torch
from torch._guards import detect_fake_mode

from piper_kernels._rms_norm import NormGateType, validate_rms_norm
from piper_kernels._triton import runtime
from piper_kernels._validation import validate_finite_float, validate_nonnegative_int

from . import triton_gdn
from ._ops import (
    _SUPPORTED_DTYPES,
    _VALID_CONV_ACTIVATIONS,
    _is_fake_or_compiling,
    _reject_autograd,
    _require_strided,
    _tensors_may_overlap,
    _validate_conv_state,
    _validate_conv_weight_bias,
    _validate_int32_1d,
)
from .reference import ConvActivation, softplus_decay_gates_reference

_VALIDATED_GDN: ContextVar[tuple[int, ...] | None] = ContextVar(
    "piper_gated_delta_net_validated_state", default=None
)


@contextlib.contextmanager
def _prevalidated_gdn(tensors: tuple[torch.Tensor | None, ...]) -> Iterator[None]:
    token = _VALIDATED_GDN.set(tuple(id(t) for t in tensors))
    try:
        yield
    finally:
        _VALIDATED_GDN.reset(token)


def _check_positive_dim(dim: int | torch.SymInt, name: str) -> None:
    if isinstance(dim, torch.SymInt):
        torch._check(dim >= 1, lambda: f"{name} must be >= 1")
    elif dim < 1:
        raise ValueError(f"{name} must be >= 1, got {dim}")


def _validate_gdn_gate_3d(
    tensor: torch.Tensor,
    *,
    name: str,
    shape: tuple[int | torch.SymInt, int | torch.SymInt, int | torch.SymInt],
    dtype: torch.dtype,
    device: torch.device,
) -> None:
    _require_strided(tensor, name=name)
    if tensor.device != device:
        raise ValueError(f"{name} must be on {device}, got {tensor.device}")
    if tensor.dtype not in (dtype, torch.float32):
        raise ValueError(f"{name} dtype must match query ({dtype}) or float32, got {tensor.dtype}")
    if tensor.ndim != 3 or tuple(tensor.shape) != shape:
        raise ValueError(f"{name} must have shape {list(shape)}, got {tuple(tensor.shape)}")


def _validate_gdn_qkv_and_gates(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor | None,
    beta: torch.Tensor,
) -> tuple[
    int | torch.SymInt,
    int | torch.SymInt,
    int | torch.SymInt,
    int | torch.SymInt,
    int | torch.SymInt,
    int | torch.SymInt,
]:
    _require_strided(query, name="query")
    if query.ndim != 4:
        raise ValueError(
            f"query must have shape [batch, seq_len, h_k, d_k], got {tuple(query.shape)}"
        )
    if query.dtype not in _SUPPORTED_DTYPES:
        raise ValueError(f"query dtype must be float16, bfloat16, or float32, got {query.dtype}")
    batch, seq_len, h_k, d_k = query.shape
    device = query.device
    dtype = query.dtype
    _check_positive_dim(h_k, "query h_k")
    _check_positive_dim(d_k, "query d_k")

    _require_strided(key, name="key")
    if key.device != device or key.dtype is not dtype or tuple(key.shape) != tuple(query.shape):
        raise ValueError(
            f"key must match query device ({device}), dtype ({dtype}), and shape "
            f"{tuple(query.shape)}, got {key.device}, {key.dtype}, {tuple(key.shape)}"
        )

    _require_strided(value, name="value")
    if value.device != device or value.dtype is not dtype:
        raise ValueError(
            f"value must match query device ({device}) and dtype ({dtype}), "
            f"got {value.device}, {value.dtype}"
        )
    if value.ndim != 4 or value.shape[0] != batch or value.shape[1] != seq_len:
        raise ValueError(
            f"value must have shape [{batch}, {seq_len}, h_v, d_v], got {tuple(value.shape)}"
        )
    h_v = value.shape[2]
    d_v = value.shape[3]
    _check_positive_dim(h_v, "value h_v")
    _check_positive_dim(d_v, "value d_v")
    if isinstance(h_v, torch.SymInt) or isinstance(h_k, torch.SymInt):
        torch._check(h_v % h_k == 0, lambda: "value h_v must be divisible by query h_k")
    elif h_v % h_k != 0:
        raise ValueError(f"value h_v ({h_v}) must be divisible by query h_k ({h_k})")

    gate_shape = (batch, seq_len, h_v)
    _validate_gdn_gate_3d(beta, name="beta", shape=gate_shape, dtype=dtype, device=device)
    if g is not None:
        _validate_gdn_gate_3d(g, name="g", shape=gate_shape, dtype=dtype, device=device)

    return batch, seq_len, h_k, d_k, h_v, d_v


def _validate_gdn_pending(
    pending_key: torch.Tensor | None,
    pending_value: torch.Tensor | None,
    pending_g: torch.Tensor | None,
    pending_beta: torch.Tensor | None,
    pending_len: torch.Tensor | None,
    *,
    has_g: bool,
    dims: tuple[
        int | torch.SymInt,
        int | torch.SymInt,
        int | torch.SymInt,
        int | torch.SymInt,
        int | torch.SymInt,
    ],
    dtype: torch.dtype,
    device: torch.device,
) -> None:
    batch, h_k, d_k, h_v, d_v = dims
    core = (pending_key, pending_value, pending_beta, pending_len)
    provided = sum(t is not None for t in core)
    if provided == 0:
        if pending_g is not None:
            raise ValueError(
                "pending_g requires pending_key, pending_value, pending_beta, and pending_len"
            )
        return
    if provided != len(core):
        raise ValueError(
            "pending_key, pending_value, pending_beta, and pending_len must be provided together"
        )
    if (pending_g is not None) != has_g:
        raise ValueError("pending_g must be provided if and only if g is provided")

    assert pending_key is not None
    assert pending_value is not None
    assert pending_beta is not None
    assert pending_len is not None

    _require_strided(pending_key, name="pending_key")
    if (
        pending_key.device != device
        or pending_key.dtype is not dtype
        or pending_key.ndim != 4
        or pending_key.shape[0] != batch
        or pending_key.shape[2] != h_k
        or pending_key.shape[3] != d_k
    ):
        raise ValueError(
            f"pending_key must match device ({device}), dtype ({dtype}), and shape "
            f"[{batch}, pending_cap, {h_k}, {d_k}], got {tuple(pending_key.shape)}"
        )
    p_cap = pending_key.shape[1]

    _require_strided(pending_value, name="pending_value")
    if (
        pending_value.device != device
        or pending_value.dtype is not dtype
        or tuple(pending_value.shape) != (batch, p_cap, h_v, d_v)
    ):
        raise ValueError(
            f"pending_value must match device ({device}), dtype ({dtype}), and shape "
            f"[{batch}, {p_cap}, {h_v}, {d_v}], got {tuple(pending_value.shape)}"
        )

    p_gate_shape = (batch, p_cap, h_v)
    _validate_gdn_gate_3d(
        pending_beta, name="pending_beta", shape=p_gate_shape, dtype=dtype, device=device
    )
    if pending_g is not None:
        _validate_gdn_gate_3d(
            pending_g, name="pending_g", shape=p_gate_shape, dtype=dtype, device=device
        )
    _validate_int32_1d(pending_len, name="pending_len", batch=batch, device=device)


def _validate_gdn_state(
    state: torch.Tensor,
    *,
    batch: int | torch.SymInt,
    h_v: int | torch.SymInt,
    d_k: int | torch.SymInt,
    d_v: int | torch.SymInt,
    device: torch.device,
    state_indices: torch.Tensor | None,
    will_mutate: bool,
) -> None:
    _require_strided(state, name="state")
    if state.device != device:
        raise ValueError(f"state must be on {device}, got {state.device}")
    if state.dtype not in _SUPPORTED_DTYPES:
        raise ValueError(f"state dtype must be float16, bfloat16, or float32, got {state.dtype}")
    if state.ndim != 4 or state.shape[1] != h_v or state.shape[2] != d_k or state.shape[3] != d_v:
        raise ValueError(
            f"state must have shape [num_slots, {h_v}, {d_k}, {d_v}], got {tuple(state.shape)}"
        )
    if state_indices is None and state.shape[0] != batch:
        raise ValueError(
            f"state must have batch size {batch} when state_indices is None, got {state.shape[0]}"
        )
    if state.numel() > 0:
        s0, s1, s2, s3 = state.stride()
        if d_v > 1 and s3 != 1:
            raise ValueError(f"state must have contiguous d_v (stride(3) == 1), got {s3}")
        if d_k > 1 and s2 < d_v:
            raise ValueError(f"state stride(2) ({s2}) must be >= d_v ({d_v})")
        min_head_stride = d_k * s2 if d_k > 1 else d_v
        if h_v > 1 and s1 < min_head_stride:
            raise ValueError(f"state stride(1) ({s1}) must be >= {min_head_stride}")
        min_slot_stride = h_v * s1 if h_v > 1 else min_head_stride
        if state.shape[0] > 1 and s0 < min_slot_stride:
            raise ValueError(f"state slots must not overlap: stride(0)={s0} < {min_slot_stride}")
    if (
        will_mutate
        and not torch.compiler.is_compiling()
        and state.is_inference()
        and not torch.is_inference_mode_enabled()
    ):
        raise RuntimeError(
            "Inplace update to inference tensor state outside InferenceMode is not allowed."
        )


def _validate_head_vector_1d(
    tensor: torch.Tensor,
    *,
    name: str,
    num_heads: int | torch.SymInt,
    device: torch.device,
    allow_neg_conj: bool = False,
) -> None:
    _require_strided(tensor, name=name, allow_neg_conj=allow_neg_conj)
    if tensor.device != device:
        raise ValueError(f"{name} must be on {device}, got {tensor.device}")
    if tensor.dtype not in _SUPPORTED_DTYPES:
        raise ValueError(f"{name} dtype must be float16, bfloat16, or float32, got {tensor.dtype}")
    if tensor.ndim != 1 or tensor.shape[0] != num_heads:
        raise ValueError(f"{name} must have shape [{num_heads}], got {tuple(tensor.shape)}")


def _validate_gdn_softplus_params(
    a_log: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    *,
    has_g: bool,
    h_v: int | torch.SymInt,
    device: torch.device,
) -> None:
    if a_log is None:
        if dt_bias is not None:
            raise ValueError("dt_bias requires a_log to be provided")
        return
    if not has_g:
        raise ValueError("a_log requires g to be provided")
    _validate_head_vector_1d(a_log, name="a_log", num_heads=h_v, device=device)
    if dt_bias is not None:
        _validate_head_vector_1d(dt_bias, name="dt_bias", num_heads=h_v, device=device)


def _validate_gdn_out_norm(
    value: torch.Tensor,
    norm_weight: torch.Tensor | None,
    norm_eps: float | None,
    norm_weight_offset: float | None,
    norm_gate: torch.Tensor | None,
    norm_gate_type: str,
) -> tuple[float | None, float | None]:
    has_rms_norm = any(
        arg is not None for arg in (norm_weight, norm_eps, norm_weight_offset, norm_gate)
    )
    if not has_rms_norm:
        validate_rms_norm(value, None, None, norm_gate_type, None, None)
        return None, None
    resolved_norm_eps, resolved_offset = validate_rms_norm(
        value, norm_weight, norm_gate, norm_gate_type, norm_eps, norm_weight_offset
    )
    if norm_weight is not None:
        _require_strided(norm_weight, name="norm_weight")
    if norm_gate is not None:
        _require_strided(norm_gate, name="norm_gate")
    return resolved_norm_eps, resolved_offset


def _validate_gdn_conv(  # noqa: PLR0913 - groups fused conv metadata validation in one helper
    conv_weight: torch.Tensor | None,
    conv_bias: torch.Tensor | None,
    conv_state: torch.Tensor | None,
    conv_state_pos: torch.Tensor | None,
    conv_dilation: int,
    conv_activation: str,
    *,
    has_pending: bool,
    dims: tuple[
        int | torch.SymInt,
        int | torch.SymInt,
        int | torch.SymInt,
        int | torch.SymInt,
        int | torch.SymInt,
    ],
    dtype: torch.dtype,
    device: torch.device,
    state_indices: torch.Tensor | None,
    commit: bool,
) -> tuple[torch.Tensor | None, bool]:
    validate_nonnegative_int(conv_dilation, "gated_delta_net conv_dilation must be a positive int")
    if isinstance(conv_dilation, torch.SymInt):
        torch._check(conv_dilation >= 1, lambda: "gated_delta_net conv_dilation must be >= 1")
    elif conv_dilation < 1:
        raise ValueError(f"gated_delta_net conv_dilation must be >= 1, got {conv_dilation}")
    if conv_activation not in _VALID_CONV_ACTIVATIONS:
        raise ValueError(
            f"gated_delta_net conv_activation must be one of {sorted(_VALID_CONV_ACTIVATIONS)}, "
            f"got {conv_activation!r}"
        )
    if conv_weight is None:
        if any(t is not None for t in (conv_bias, conv_state, conv_state_pos)):
            raise ValueError(
                "conv_bias, conv_state, and conv_state_pos require conv_weight to be provided"
            )
        return None, False
    if has_pending:
        raise ValueError("conv_weight cannot be combined with pending_* replay")

    batch, h_k, d_k, h_v, d_v = dims
    conv_channels = 2 * h_k * d_k + h_v * d_v
    weight_2d, kernel_size = _validate_conv_weight_bias(
        conv_weight, conv_bias, channels=conv_channels, dtype=dtype, device=device
    )
    state_len = (kernel_size - 1) * conv_dilation
    has_state_len = True if isinstance(state_len, torch.SymInt) else state_len > 0
    will_mutate_conv = conv_state is not None and has_state_len and commit
    if conv_state is not None:
        if conv_state_pos is None:
            raise ValueError(
                "gated_delta_net conv_state requires conv_state_pos (ring-buffered conv state)"
            )
        _validate_int32_1d(conv_state_pos, name="conv_state_pos", batch=batch, device=device)
        _validate_conv_state(
            conv_state,
            batch=batch,
            state_len=state_len,
            channels=conv_channels,
            dtype=dtype,
            device=device,
            state_indices=state_indices,
            will_mutate=will_mutate_conv,
            is_ring=True,
        )
    elif conv_state_pos is not None:
        raise ValueError("conv_state_pos requires conv_state to be provided")
    return weight_2d, will_mutate_conv


def _check_no_storage_overlap(
    target: torch.Tensor,
    target_name: str,
    read_tensors: tuple[tuple[str, torch.Tensor | None], ...],
) -> None:
    if torch.compiler.is_compiling():
        return
    for name, read_tensor in read_tensors:
        if read_tensor is not None and _tensors_may_overlap(read_tensor, target):
            raise ValueError(f"{name} must not overlap {target_name} in storage")


def _validate_gated_delta_net(  # noqa: PLR0913, PLR0917 - mirrors custom_op schema
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor | None,
    beta: torch.Tensor,
    scale: float | None,
    use_qk_l2norm: bool,
    l2norm_eps: float | None,
    state: torch.Tensor | None,
    state_indices: torch.Tensor | None,
    pending_key: torch.Tensor | None,
    pending_value: torch.Tensor | None,
    pending_g: torch.Tensor | None,
    pending_beta: torch.Tensor | None,
    pending_len: torch.Tensor | None,
    commit: bool,
    a_log: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    norm_weight: torch.Tensor | None,
    norm_eps: float | None,
    norm_weight_offset: float | None,
    norm_gate: torch.Tensor | None,
    norm_gate_type: str,
    conv_weight: torch.Tensor | None = None,
    conv_bias: torch.Tensor | None = None,
    conv_state: torch.Tensor | None = None,
    conv_state_pos: torch.Tensor | None = None,
    conv_dilation: int = 1,
    conv_activation: str = "silu",
) -> tuple[float | None, float, float | None, float | None, torch.Tensor | None]:
    """Validate all ``gated_delta_net`` metadata before mutating any state."""
    if not isinstance(use_qk_l2norm, bool):
        raise TypeError(f"use_qk_l2norm must be a bool, got {type(use_qk_l2norm).__name__}")
    if not isinstance(commit, bool):
        raise TypeError(f"commit must be a bool, got {type(commit).__name__}")
    resolved_scale = (
        None
        if scale is None
        else validate_finite_float(scale, "gated_delta_net scale must be a finite float")
    )
    if l2norm_eps is None:
        resolved_eps = 1e-6
    else:
        resolved_eps = validate_finite_float(
            l2norm_eps, "gated_delta_net l2norm_eps must be finite and non-negative"
        )
        if torch.compiler.is_compiling() or isinstance(resolved_eps, torch.SymFloat):
            torch._check(resolved_eps >= 0.0, lambda: "gated_delta_net l2norm_eps must be >= 0")
        elif resolved_eps < 0.0:
            raise ValueError(f"gated_delta_net l2norm_eps must be >= 0, got {resolved_eps}")

    batch, _seq_len, h_k, d_k, h_v, d_v = _validate_gdn_qkv_and_gates(query, key, value, g, beta)
    device = query.device
    dtype = query.dtype

    _validate_gdn_softplus_params(a_log, dt_bias, has_g=g is not None, h_v=h_v, device=device)
    resolved_norm_eps, resolved_norm_offset = _validate_gdn_out_norm(
        value,
        norm_weight,
        norm_eps,
        norm_weight_offset,
        norm_gate,
        norm_gate_type,
    )

    _validate_gdn_pending(
        pending_key,
        pending_value,
        pending_g,
        pending_beta,
        pending_len,
        has_g=g is not None,
        dims=(batch, h_k, d_k, h_v, d_v),
        dtype=dtype,
        device=device,
    )

    if state_indices is not None:
        if state is None and conv_state is None:
            raise ValueError("state_indices requires state or conv_state to be provided")
        _validate_int32_1d(state_indices, name="state_indices", batch=batch, device=device)

    conv_weight_2d, will_mutate_conv = _validate_gdn_conv(
        conv_weight,
        conv_bias,
        conv_state,
        conv_state_pos,
        conv_dilation,
        conv_activation,
        has_pending=pending_key is not None,
        dims=(batch, h_k, d_k, h_v, d_v),
        dtype=dtype,
        device=device,
        state_indices=state_indices,
        commit=commit,
    )

    read_tensors: tuple[tuple[str, torch.Tensor | None], ...] = (
        ("query", query),
        ("key", key),
        ("value", value),
        ("g", g),
        ("beta", beta),
        ("a_log", a_log),
        ("dt_bias", dt_bias),
        ("norm_weight", norm_weight),
        ("norm_gate", norm_gate),
        ("state_indices", state_indices),
        ("pending_key", pending_key),
        ("pending_value", pending_value),
        ("pending_g", pending_g),
        ("pending_beta", pending_beta),
        ("pending_len", pending_len),
        ("conv_weight", conv_weight),
        ("conv_bias", conv_bias),
        ("conv_state_pos", conv_state_pos),
    )

    if state is not None:
        will_mutate = commit or pending_key is not None
        _validate_gdn_state(
            state,
            batch=batch,
            h_v=h_v,
            d_k=d_k,
            d_v=d_v,
            device=device,
            state_indices=state_indices,
            will_mutate=will_mutate,
        )
        if will_mutate:
            _check_no_storage_overlap(state, "state", (*read_tensors, ("conv_state", conv_state)))

    if conv_state is not None and will_mutate_conv:
        _check_no_storage_overlap(conv_state, "conv_state", (*read_tensors, ("state", state)))

    return resolved_scale, resolved_eps, resolved_norm_eps, resolved_norm_offset, conv_weight_2d


@torch.library.custom_op("piper_kernels::gated_delta_net", mutates_args=("state", "conv_state"))
def _gated_delta_net_op(  # noqa: PLR0913, PLR0917 - PyTorch custom_op schema requires flat positional args
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor | None,
    beta: torch.Tensor,
    scale: float | None,
    use_qk_l2norm: bool,
    l2norm_eps: float,
    state: torch.Tensor | None,
    state_indices: torch.Tensor | None,
    pending_key: torch.Tensor | None,
    pending_value: torch.Tensor | None,
    pending_g: torch.Tensor | None,
    pending_beta: torch.Tensor | None,
    pending_len: torch.Tensor | None,
    commit: bool,
    a_log: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    norm_weight: torch.Tensor | None,
    norm_eps: float | None,
    norm_weight_offset: float | None,
    norm_gate: torch.Tensor | None,
    norm_gate_type: str,
    conv_weight: torch.Tensor | None = None,
    conv_bias: torch.Tensor | None = None,
    conv_state: torch.Tensor | None = None,
    conv_state_pos: torch.Tensor | None = None,
    conv_dilation: int = 1,
    conv_activation: str = "silu",
) -> torch.Tensor:
    tensors = (
        query,
        key,
        value,
        g,
        beta,
        state,
        state_indices,
        pending_key,
        pending_value,
        pending_g,
        pending_beta,
        pending_len,
        a_log,
        dt_bias,
        norm_weight,
        norm_gate,
        conv_weight,
        conv_bias,
        conv_state,
        conv_state_pos,
    )
    cached = _VALIDATED_GDN.get()
    if cached is not None:
        _VALIDATED_GDN.set(None)
    if cached is None or cached != tuple(id(t) for t in tensors):
        _reject_autograd(*tensors, operator="gated_delta_net")
        scale, l2norm_eps, norm_eps, norm_weight_offset, conv_weight_2d = _validate_gated_delta_net(
            query,
            key,
            value,
            g,
            beta,
            scale,
            use_qk_l2norm,
            l2norm_eps,
            state,
            state_indices,
            pending_key,
            pending_value,
            pending_g,
            pending_beta,
            pending_len,
            commit,
            a_log,
            dt_bias,
            norm_weight,
            norm_eps,
            norm_weight_offset,
            norm_gate,
            norm_gate_type,
            conv_weight,
            conv_bias,
            conv_state,
            conv_state_pos,
            conv_dilation,
            conv_activation,
        )
    else:
        conv_weight_2d = (
            conv_weight.squeeze(1)
            if conv_weight is not None and conv_weight.ndim == 3
            else conv_weight
        )

    batch, seq_len, _h_k, d_k = query.shape
    h_v = value.shape[2]
    d_v = value.shape[3]
    if query.device.type == "meta":
        return torch.empty((batch, seq_len, h_v, d_v), dtype=query.dtype, device=query.device)

    if not runtime.supports_device(query.device):
        raise ValueError(
            f"gated_delta_net requires a supported CUDA or ROCm GPU, got {query.device}"
        )

    resolved_scale = (d_k**-0.5) if scale is None else scale
    if not triton_gdn.can_launch_gdn_triton(d_k):
        raise ValueError(
            f"gated_delta_net requires 1 <= d_k <= 256 for Triton execution, got d_k={d_k}"
        )
    gate_type: NormGateType = "silu" if norm_gate_type == "silu" else "sigmoid"
    conv_act: ConvActivation = "silu" if conv_activation == "silu" else "none"
    return triton_gdn.gated_delta_net_triton(
        query,
        key,
        value,
        g,
        beta,
        a_log=a_log,
        dt_bias=dt_bias,
        scale=resolved_scale,
        use_qk_l2norm=use_qk_l2norm,
        l2norm_eps=l2norm_eps,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
        norm_weight_offset=0.0 if norm_weight_offset is None else norm_weight_offset,
        norm_gate=norm_gate,
        norm_gate_type=gate_type,
        state=state,
        state_indices=state_indices,
        pending_key=pending_key,
        pending_value=pending_value,
        pending_g=pending_g,
        pending_beta=pending_beta,
        pending_len=pending_len,
        commit=commit,
        conv_weight=conv_weight_2d,
        conv_bias=conv_bias,
        conv_state=conv_state,
        conv_state_pos=conv_state_pos,
        conv_dilation=conv_dilation,
        conv_activation=conv_act,
    )


@_gated_delta_net_op.register_fake
def _gated_delta_net_fake(  # noqa: PLR0913, PLR0917 - mirrors custom_op schema
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor | None,
    beta: torch.Tensor,
    scale: float | None,
    use_qk_l2norm: bool,
    l2norm_eps: float,
    state: torch.Tensor | None,
    state_indices: torch.Tensor | None,
    pending_key: torch.Tensor | None,
    pending_value: torch.Tensor | None,
    pending_g: torch.Tensor | None,
    pending_beta: torch.Tensor | None,
    pending_len: torch.Tensor | None,
    commit: bool,
    a_log: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    norm_weight: torch.Tensor | None,
    norm_eps: float | None,
    norm_weight_offset: float | None,
    norm_gate: torch.Tensor | None,
    norm_gate_type: str,
    conv_weight: torch.Tensor | None = None,
    conv_bias: torch.Tensor | None = None,
    conv_state: torch.Tensor | None = None,
    conv_state_pos: torch.Tensor | None = None,
    conv_dilation: int = 1,
    conv_activation: str = "silu",
) -> torch.Tensor:
    tensors = (
        query,
        key,
        value,
        g,
        beta,
        state,
        state_indices,
        pending_key,
        pending_value,
        pending_g,
        pending_beta,
        pending_len,
        a_log,
        dt_bias,
        norm_weight,
        norm_gate,
        conv_weight,
        conv_bias,
        conv_state,
        conv_state_pos,
    )
    _reject_autograd(*tensors, operator="gated_delta_net")
    _validate_gated_delta_net(
        query,
        key,
        value,
        g,
        beta,
        scale,
        use_qk_l2norm,
        l2norm_eps,
        state,
        state_indices,
        pending_key,
        pending_value,
        pending_g,
        pending_beta,
        pending_len,
        commit,
        a_log,
        dt_bias,
        norm_weight,
        norm_eps,
        norm_weight_offset,
        norm_gate,
        norm_gate_type,
        conv_weight,
        conv_bias,
        conv_state,
        conv_state_pos,
        conv_dilation,
        conv_activation,
    )
    return torch.empty(
        (query.shape[0], query.shape[1], value.shape[2], value.shape[3]),
        dtype=query.dtype,
        device=query.device,
    )


def gated_delta_net(  # noqa: PLR0913 - unified decode/prefill/MTP operator signature
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor | None,
    beta: torch.Tensor,
    *,
    a_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    scale: float | None = None,
    use_qk_l2norm: bool = True,
    l2norm_eps: float | None = None,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float | None = None,
    norm_weight_offset: float | None = None,
    norm_gate: torch.Tensor | None = None,
    norm_gate_type: NormGateType = "silu",
    state: torch.Tensor | None = None,
    state_indices: torch.Tensor | None = None,
    pending_key: torch.Tensor | None = None,
    pending_value: torch.Tensor | None = None,
    pending_g: torch.Tensor | None = None,
    pending_beta: torch.Tensor | None = None,
    pending_len: torch.Tensor | None = None,
    commit: bool = True,
    conv_weight: torch.Tensor | None = None,
    conv_bias: torch.Tensor | None = None,
    conv_state: torch.Tensor | None = None,
    conv_state_pos: torch.Tensor | None = None,
    conv_dilation: int = 1,
    conv_activation: ConvActivation = "silu",
) -> torch.Tensor:
    """Apply Gated DeltaNet recurrence across decode, MTP verify, and chunked prefill.

    Args:
        query: Query tensor ``[batch, seq_len, h_k, d_k]`` in ``float16``, ``bfloat16``,
            or ``float32`` (arbitrary strides supported; zero-copy packed-QKV views work).
        key: Key tensor matching ``query`` shape, dtype, and device.
        value: Value tensor ``[batch, seq_len, h_v, d_v]`` with ``h_v % h_k == 0``
            (native GQA head sharing) matching ``query`` dtype and device.
        g: Optional decay tensor ``[batch, seq_len, h_v]`` in ``query.dtype`` or
            ``float32``. When ``a_log`` is ``None``, ``g`` is a precomputed non-positive
            log-decay (caller precondition: ``g <= 0``; pass ``None`` for plain DeltaNet).
            When ``a_log`` is provided, ``g`` is the raw decay projection ``a`` transformed
            in FP32 via ``-exp(a_log) * softplus(a + dt_bias)``.
        beta: Update gate tensor ``[batch, seq_len, h_v]`` in ``query.dtype`` or
            ``float32``. When ``a_log`` is provided, ``beta`` is the raw update projection
            ``b`` transformed in FP32 via ``sigmoid(b)``.
        a_log: Optional 1-D per-head log-decay multiplier ``[h_v]`` in ``float16``,
            ``bfloat16``, or ``float32``. Enables fused ``softplus_decay_gates`` inside
            ``gated_delta_net`` (also applied to ``pending_g``/``pending_beta``).
        dt_bias: Optional 1-D per-head softplus bias ``[h_v]`` in ``float16``,
            ``bfloat16``, or ``float32`` (requires ``a_log``).
        scale: Optional query scaling factor; defaults to ``d_k ** -0.5``.
        use_qk_l2norm: Whether to apply FP32 L2 normalization to ``query`` and ``key``
            (and ``pending_key``) prior to recurrence. When ``False``, callers must pass
            well-conditioned keys (e.g., pre-normalized with ``beta * ||k||_2^2 < 2``) so
            the chunked WY triangular inverse remains stable.
        l2norm_eps: Non-negative epsilon for L2 normalization; defaults to ``1e-6``.
        norm_weight: Optional output per-head RMSNorm weight of shape ``[d_v]`` (shared
            across heads) or ``[h_v, d_v]`` (per-head) in ``query.dtype`` or ``float32``.
            Passing any of ``norm_weight``, ``norm_eps``, ``norm_weight_offset``, or
            ``norm_gate`` fuses per-head output RMSNorm (matching ``rms_norm`` semantics)
            before the final cast to ``query.dtype``.
        norm_eps: Optional non-negative epsilon for output RMSNorm; defaults to ``1e-6``.
        norm_weight_offset: Optional additive offset for ``norm_weight`` (requires
            ``norm_weight``); defaults to ``0.0``.
        norm_gate: Optional output gate tensor ``[batch, seq_len, h_v, d_v]`` in
            ``query.dtype`` or ``float32`` (arbitrary strides supported; zero-copy views
            of packed ``in_proj_z`` work).
        norm_gate_type: Activation applied to ``norm_gate`` (``"silu"`` or ``"sigmoid"``;
            defaults to ``"silu"``).
        state: Optional caller-owned recurrent state ``[num_slots, h_v, d_k, d_v]`` in
            ``float32`` (recommended), ``bfloat16``, or ``float16`` with contiguous ``d_v``
            and non-overlapping slots. Mutated in place when ``commit=True`` or pending
            replay tensors are provided.
        state_indices: Optional 1-D ``int32`` slot mapping ``[batch]`` into ``state``
            and/or ``conv_state``; indices ``< 0`` or ``>= num_slots`` start from zero
            state and skip writeback. For mutating calls (``commit=True`` or ``pending_*``
            provided), valid in-range slot indices within a batch must be distinct (an
            unchecked caller precondition to avoid inference-time content scans or host
            readbacks; duplicate out-of-range guard slots are allowed). When ``None``,
            row ``b`` maps to slot ``b``.
        pending_key: Optional uncommitted draft keys ``[batch, pending_cap, h_k, d_k]``.
        pending_value: Optional uncommitted draft values ``[batch, pending_cap, h_v, d_v]``.
        pending_g: Optional uncommitted draft decay ``[batch, pending_cap, h_v]``
            (precomputed ``<= 0`` when ``a_log is None``, raw ``a`` when ``a_log`` is set;
            required iff ``g`` is not ``None`` when pending replay is provided).
        pending_beta: Optional uncommitted draft update gates ``[batch, pending_cap, h_v]``
            (precomputed when ``a_log is None``, raw ``b`` when ``a_log`` is set).
        pending_len: Optional 1-D ``int32`` accepted prefix counts ``[batch]`` clamped to
            ``[0, pending_cap]``, replayed into ``state`` before evaluating ``query/key/value``.
        commit: When ``True`` (default), commit ``state`` (and ``conv_state``) through
            ``pending_*`` (if provided) and the current inputs. When ``False``, evaluate
            the current inputs read-only while committing only ``pending_*[:pending_len]``
            (leaving state untouched when ``pending_*`` is ``None``).
        conv_weight: Optional causal depthwise 1-D convolution weights of shape
            ``[channels, kernel_size]`` or ``[channels, 1, kernel_size]`` where
            ``channels = 2 * h_k * d_k + h_v * d_v`` ordered ``[Q, K, V]``. Enables
            fused ``causal_conv1d`` directly inside ``M=1`` (and race-free short-seq)
            recurrent decode, and seamless ring-mode ``causal_conv1d`` + chunked prefill
            for longer sequences. Cannot be combined with ``pending_*``.
        conv_bias: Optional 1-D bias ``[channels]`` for fused ``causal_conv1d``
            (requires ``conv_weight``).
        conv_state: Optional caller-owned circular ring buffer of shape
            ``[num_slots, ring_size, channels]`` in ``query.dtype`` with
            ``ring_size >= (kernel_size - 1) * conv_dilation + 1`` (e.g., ``ring_size=4``
            for ``kernel_size=4, conv_dilation=1``). Requires ``conv_weight`` and
            ``conv_state_pos``; mutated in place when ``commit=True`` and ``state_len > 0``.
        conv_state_pos: Optional read-only 1-D ``int32`` ring cursor ``[batch]`` (token
            position modulo ``ring_size`` before this step; requires ``conv_state``). When
            ``commit=True`` and ``ring_size >= state_len + seq_len``, all ``seq_len`` raw
            tokens are written into disjoint free ring slots ``(pos .. pos + seq_len - 1)``
            without overwriting prior history. Never mutated by ``gated_delta_net``,
            enabling single-graph CUDA/HIP Graph decode replay with zero cross-CTA races.
        conv_dilation: Positive integer tap spacing for fused ``causal_conv1d``;
            defaults to ``1``.
        conv_activation: Activation applied after fused ``causal_conv1d`` (``"silu"``
            or ``"none"``; defaults to ``"silu"``).

    Returns:
        Output activations of shape ``[batch, seq_len, h_v, d_v]`` in ``query.dtype``.
        Accumulates state transitions in FP32 and never issues host readbacks. On GPU
        chunked prefill (``seq_len >= 16``, ``d_k <= 128``), intermediate chunk states
        cast to ``query.dtype`` for tensor-core matmuls; use ``bfloat16`` or ``float32``
        inputs when FP32 state entries may exceed ``float16`` range.
    """
    tensors = (
        query,
        key,
        value,
        g,
        beta,
        state,
        state_indices,
        pending_key,
        pending_value,
        pending_g,
        pending_beta,
        pending_len,
        a_log,
        dt_bias,
        norm_weight,
        norm_gate,
        conv_weight,
        conv_bias,
        conv_state,
        conv_state_pos,
    )
    _reject_autograd(*tensors, operator="gated_delta_net")
    resolved_scale, resolved_eps, resolved_norm_eps, resolved_norm_offset, _ = (
        _validate_gated_delta_net(
            query,
            key,
            value,
            g,
            beta,
            scale,
            use_qk_l2norm,
            l2norm_eps,
            state,
            state_indices,
            pending_key,
            pending_value,
            pending_g,
            pending_beta,
            pending_len,
            commit,
            a_log,
            dt_bias,
            norm_weight,
            norm_eps,
            norm_weight_offset,
            norm_gate,
            norm_gate_type,
            conv_weight,
            conv_bias,
            conv_state,
            conv_state_pos,
            conv_dilation,
            conv_activation,
        )
    )
    if query.device.type not in ("cuda", "meta"):
        raise ValueError(
            f"gated_delta_net requires a supported CUDA or ROCm GPU, got {query.device}"
        )
    op_args = (
        query,
        key,
        value,
        g,
        beta,
        resolved_scale,
        use_qk_l2norm,
        resolved_eps,
        state,
        state_indices,
        pending_key,
        pending_value,
        pending_g,
        pending_beta,
        pending_len,
        commit,
        a_log,
        dt_bias,
        norm_weight,
        resolved_norm_eps,
        resolved_norm_offset,
        norm_gate,
        norm_gate_type,
        conv_weight,
        conv_bias,
        conv_state,
        conv_state_pos,
        conv_dilation,
        conv_activation,
    )
    if _is_fake_or_compiling(tensors):
        return torch.ops.piper_kernels.gated_delta_net.default(*op_args)
    with _prevalidated_gdn(tensors):
        return torch.ops.piper_kernels.gated_delta_net.default(*op_args)


def _validate_softplus_decay_gates(
    a: torch.Tensor,
    b: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor | None,
) -> None:
    _require_strided(a, name="a", allow_neg_conj=True)
    if a.ndim < 1:
        raise ValueError(f"a must have at least 1 dimension, got shape {tuple(a.shape)}")
    if a.dtype not in _SUPPORTED_DTYPES:
        raise ValueError(f"a dtype must be float16, bfloat16, or float32, got {a.dtype}")
    device = a.device
    num_heads = a.shape[-1]

    _require_strided(b, name="b", allow_neg_conj=True)
    if b.device != device:
        raise ValueError(f"b must be on {device}, got {b.device}")
    if b.dtype not in _SUPPORTED_DTYPES:
        raise ValueError(f"b dtype must be float16, bfloat16, or float32, got {b.dtype}")
    if tuple(b.shape) != tuple(a.shape):
        raise ValueError(f"b shape {tuple(b.shape)} must match a shape {tuple(a.shape)}")

    _validate_head_vector_1d(
        a_log, name="a_log", num_heads=num_heads, device=device, allow_neg_conj=True
    )
    if dt_bias is not None:
        _validate_head_vector_1d(
            dt_bias, name="dt_bias", num_heads=num_heads, device=device, allow_neg_conj=True
        )


def softplus_decay_gates(
    a: torch.Tensor,
    b: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute FP32 Gated DeltaNet / Mamba decay and update gates in a single fused launch.

    Computes ``g = -exp(a_log) * softplus(a + dt_bias)`` (overflow-safe threshold ``20.0``)
    and ``beta = sigmoid(b)`` in ``float32`` across arbitrary ``[..., num_heads]`` shapes
    and strided slices (including zero-copy views of packed ``in_proj_ab`` projections).
    Runs a single Triton kernel on supported GPUs (eager, CUDA Graph, and ``torch.compile``),
    with GPU PyTorch fallback for autograd and non-Triton layouts.
    """
    _validate_softplus_decay_gates(a, b, a_log, dt_bias)
    if a.device.type not in ("cuda", "meta"):
        raise ValueError(
            f"softplus_decay_gates requires a supported CUDA or ROCm GPU, got {a.device}"
        )
    all_tensors = tuple(t for t in (a, b, a_log, dt_bias) if t is not None)
    needs_grad = torch.is_grad_enabled() and any(t.requires_grad for t in all_tensors)
    if (a.device.type == "meta" or a.numel() == 0) and not needs_grad:
        return (
            torch.empty(a.shape, dtype=torch.float32, device=a.device),
            torch.empty(b.shape, dtype=torch.float32, device=b.device),
        )

    is_compiling = torch.compiler.is_compiling()
    is_standalone_fake = (not is_compiling) and (detect_fake_mode(all_tensors) is not None)
    if (
        a.device.type == "cuda"
        and not is_compiling
        and not is_standalone_fake
        and not needs_grad
        and not runtime.supports_device(a.device)
    ):
        raise ValueError(
            f"softplus_decay_gates requires a supported CUDA or ROCm GPU, got {a.device}"
        )
    num_heads = a.shape[-1]
    triton_ok = (
        (a.device.type == "cuda")
        and (not needs_grad)
        and (not is_standalone_fake)
        and (not isinstance(num_heads, torch.SymInt))
    )
    if triton_ok and not is_compiling:
        triton_ok = not any(t.is_neg() or t.is_conj() for t in all_tensors)
    if triton_ok:
        if is_compiling:
            a = torch.resolve_neg(torch.resolve_conj(a))
            b = torch.resolve_neg(torch.resolve_conj(b))
            a_log = torch.resolve_neg(torch.resolve_conj(a_log))
            if dt_bias is not None:
                dt_bias = torch.resolve_neg(torch.resolve_conj(dt_bias))
        if triton_gdn.can_launch_softplus_decay_gates(a, b):
            return triton_gdn.softplus_decay_gates_triton(a, b, a_log, dt_bias)

    return softplus_decay_gates_reference(a, b, a_log, dt_bias)


__all__ = [
    "gated_delta_net",
    "softplus_decay_gates",
]
