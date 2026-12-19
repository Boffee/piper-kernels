"""Pure-Python compile-safe metadata validation for recurrent operators."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch

from piper_kernels._rms_norm import validate_rms_norm
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._validation import (
    require_strided,
    tensors_may_overlap,
    validate_finite_float,
    validate_nonnegative_int,
)

SUPPORTED_DTYPES: tuple[torch.dtype, ...] = (torch.float16, torch.bfloat16, torch.float32)


@dataclass(frozen=True, slots=True)
class ValidatedGdnArgs:
    """Validated normalized scalars and 2-D conv weight for ``gated_delta_net``."""

    scale: float | None
    l2norm_eps: float
    norm_eps: float | None
    norm_weight_offset: float | None
    conv_weight_2d: torch.Tensor | None
    decay_lower_bound: float | None = None


def _check_ge_sym(
    value: int | torch.SymInt,
    minimum: int | torch.SymInt,
    *,
    sym_msg: str,
    concrete_msg: Callable[[], str] | None = None,
) -> None:
    if (
        torch.compiler.is_compiling()
        or isinstance(value, torch.SymInt)
        or isinstance(minimum, torch.SymInt)
    ):
        torch._check(value >= minimum, lambda: sym_msg)
    elif value < minimum:
        raise ValueError(concrete_msg() if concrete_msg is not None else f"{sym_msg}, got {value}")


def _check_positive_dim(dim: int | torch.SymInt, name: str) -> None:
    _check_ge_sym(dim, 1, sym_msg=f"{name} must be >= 1")


def _validate_int32_1d(
    tensor: torch.Tensor,
    *,
    name: str,
    batch: int | torch.SymInt,
    device: torch.device,
) -> None:
    require_strided(tensor, name=name)
    if tensor.device != device:
        raise ValueError(f"{name} must be on {device}, got {tensor.device}")
    if tensor.dtype is not torch.int32:
        raise ValueError(f"{name} must have dtype int32, got {tensor.dtype}")
    if tensor.ndim != 1 or tensor.shape[0] != batch:
        raise ValueError(f"{name} must have shape [{batch}], got {tuple(tensor.shape)}")


def _validate_conv_weight_bias(
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    channels: int | torch.SymInt,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[torch.Tensor, int | torch.SymInt]:
    require_strided(weight, name="weight")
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
        require_strided(bias, name="bias")
        if bias.device != device:
            raise ValueError(f"bias must be on {device}, got {bias.device}")
        if bias.dtype not in (dtype, torch.float32):
            raise ValueError(f"bias dtype must match x ({dtype}) or float32, got {bias.dtype}")
        if bias.ndim != 1 or bias.shape[0] != channels:
            raise ValueError(f"bias must have shape [{channels}], got {tuple(bias.shape)}")
    return weight_2d, kernel_size


def _validate_conv_state_shape(
    conv_state: torch.Tensor,
    *,
    batch: int | torch.SymInt,
    state_len: int | torch.SymInt,
    channels: int | torch.SymInt,
    state_indices: torch.Tensor | None,
) -> int | torch.SymInt:
    if conv_state.ndim != 3:
        raise ValueError(
            "conv_state must have shape [num_slots, ring_size, channels], "
            f"got {tuple(conv_state.shape)}"
        )
    buf_len = conv_state.shape[1]
    min_ring = state_len + 1
    _check_ge_sym(
        buf_len,
        min_ring,
        sym_msg="ring conv_state dim 1 must be >= state_len + 1",
        concrete_msg=lambda: (
            f"ring conv_state must have shape [num_slots, ring_size >= {min_ring}, "
            f"{channels}], got {tuple(conv_state.shape)}"
        ),
    )
    if conv_state.shape[2] != channels:
        raise ValueError(f"ring conv_state channels ({conv_state.shape[2]}) must match {channels}")
    if state_indices is None and conv_state.shape[0] != batch:
        raise ValueError(
            f"conv_state must have batch size {batch} when state_indices is None, "
            f"got {conv_state.shape[0]}"
        )
    return buf_len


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
    require_strided(conv_state, name="conv_state")
    if conv_state.device != device:
        raise ValueError(f"conv_state must be on {device}, got {conv_state.device}")
    if conv_state.dtype is not dtype:
        raise ValueError(f"conv_state dtype {conv_state.dtype} must match x dtype {dtype}")
    buf_len = _validate_conv_state_shape(
        conv_state,
        batch=batch,
        state_len=state_len,
        channels=channels,
        state_indices=state_indices,
    )
    if conv_state.numel() > 0:
        s0, s1, s2 = conv_state.stride()
        if channels > 1 and s2 != 1:
            raise ValueError(f"conv_state must have contiguous channels (stride(2) == 1), got {s2}")
        if buf_len > 1 and s1 < channels:
            raise ValueError(f"conv_state stride(1) ({s1}) must be >= channels ({channels})")
        min_slot_stride = buf_len * s1 if buf_len > 1 else channels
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


def _validate_conv_ring_pair(
    conv_state: torch.Tensor | None,
    conv_state_pos: torch.Tensor | None,
    *,
    operator: str,
    batch: int | torch.SymInt,
    state_len: int | torch.SymInt,
    channels: int | torch.SymInt,
    dtype: torch.dtype,
    device: torch.device,
    state_indices: torch.Tensor | None,
    will_mutate: bool,
) -> None:
    if conv_state is None:
        if conv_state_pos is not None:
            raise ValueError("conv_state_pos requires conv_state to be provided")
        return
    if conv_state_pos is None:
        raise ValueError(
            f"{operator} conv_state requires conv_state_pos (ring-buffered conv state)"
        )
    _validate_int32_1d(conv_state_pos, name="conv_state_pos", batch=batch, device=device)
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


def _check_no_storage_overlap(
    target: torch.Tensor,
    target_name: str,
    read_tensors: tuple[tuple[str, torch.Tensor | None], ...],
) -> None:
    if torch.compiler.is_compiling():
        return
    for name, read_tensor in read_tensors:
        if read_tensor is not None and tensors_may_overlap(read_tensor, target):
            raise ValueError(f"{name} must not overlap {target_name} in storage")


def validate_causal_conv1d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    dilation: int,
    activation: str | None,
    conv_state: torch.Tensor | None,
    conv_state_pos: torch.Tensor | None,
    state_indices: torch.Tensor | None,
    commit: bool,
) -> tuple[torch.Tensor, int | torch.SymInt]:
    """Validate all ``causal_conv1d`` metadata before mutating any state."""
    if not isinstance(commit, bool):
        raise TypeError(f"commit must be a bool, got {type(commit).__name__}")
    validate_nonnegative_int(dilation, "causal_conv1d dilation must be a positive integer")
    _check_ge_sym(dilation, 1, sym_msg="causal_conv1d dilation must be >= 1")
    if activation is not None and activation != "silu":
        raise ValueError(f"causal_conv1d activation must be 'silu' or None, got {activation!r}")

    require_strided(x, name="x")
    if x.ndim != 3:
        raise ValueError(f"x must have shape [batch, seq_len, channels], got {tuple(x.shape)}")
    if x.dtype not in SUPPORTED_DTYPES:
        raise ValueError(f"x dtype must be float16, bfloat16, or float32, got {x.dtype}")

    batch, _seq_len, channels = x.shape
    device = x.device
    dtype = x.dtype

    weight_2d, kernel_size = _validate_conv_weight_bias(
        weight, bias, channels=channels, dtype=dtype, device=device
    )
    has_state = conv_state is not None
    if state_indices is not None:
        if not has_state:
            raise ValueError("state_indices requires conv_state to be provided")
        _validate_int32_1d(state_indices, name="state_indices", batch=batch, device=device)

    state_len = (kernel_size - 1) * dilation
    has_state_len = True if isinstance(state_len, torch.SymInt) else state_len > 0
    will_mutate = has_state and has_state_len and commit
    _validate_conv_ring_pair(
        conv_state,
        conv_state_pos,
        operator="causal_conv1d",
        batch=batch,
        state_len=state_len,
        channels=channels,
        dtype=dtype,
        device=device,
        state_indices=state_indices,
        will_mutate=will_mutate,
    )
    if conv_state is not None and will_mutate:
        _check_no_storage_overlap(
            conv_state,
            "conv_state",
            (
                ("x", x),
                ("weight", weight),
                ("bias", bias),
                ("state_indices", state_indices),
                ("conv_state_pos", conv_state_pos),
            ),
        )

    return weight_2d, state_len


def _validate_decay_lower_bound(
    decay_lower_bound: float | None,
    *,
    operator: str,
) -> float | None:
    if decay_lower_bound is None:
        return None
    resolved = validate_finite_float(
        decay_lower_bound,
        f"{operator} decay_lower_bound must be a finite float <= 0",
    )
    if torch.compiler.is_compiling() or isinstance(resolved, torch.SymFloat):
        torch._check(resolved <= 0.0, lambda: f"{operator} decay_lower_bound must be <= 0")
    elif resolved > 0.0:
        raise ValueError(f"{operator} decay_lower_bound must be <= 0, got {resolved}")
    return resolved


def _validate_gdn_gate(
    tensor: torch.Tensor,
    *,
    name: str,
    shape: tuple[int | torch.SymInt, ...],
    dtype: torch.dtype,
    device: torch.device,
) -> None:
    require_strided(tensor, name=name)
    if tensor.device != device:
        raise ValueError(f"{name} must be on {device}, got {tensor.device}")
    if tensor.dtype not in (dtype, torch.float32):
        raise ValueError(f"{name} dtype must match query ({dtype}) or float32, got {tensor.dtype}")
    if tensor.ndim != len(shape) or tuple(tensor.shape) != shape:
        raise ValueError(f"{name} must have shape {list(shape)}, got {tuple(tensor.shape)}")


def _validate_gdn_key(
    key: torch.Tensor,
    *,
    batch: int | torch.SymInt,
    seq_len: int | torch.SymInt,
    h_k: int | torch.SymInt,
    d_k: int | torch.SymInt,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[int | torch.SymInt, bool]:
    require_strided(key, name="key")
    if key.device != device or key.dtype is not dtype:
        raise ValueError(
            f"key must match query device ({device}) and dtype ({dtype}), "
            f"got {key.device}, {key.dtype}"
        )
    if key.ndim == 4:
        if tuple(key.shape) != (batch, seq_len, h_k, d_k):
            raise ValueError(
                f"key must match query shape {(batch, seq_len, h_k, d_k)} or "
                f"[{batch}, {seq_len}, {h_k}, n_h, {d_k}], got {tuple(key.shape)}"
            )
        return 1, False
    if key.ndim == 5:
        if (
            key.shape[0] != batch
            or key.shape[1] != seq_len
            or key.shape[2] != h_k
            or key.shape[4] != d_k
        ):
            raise ValueError(
                f"key must have shape [{batch}, {seq_len}, {h_k}, n_h, {d_k}], "
                f"got {tuple(key.shape)}"
            )
        n_h = key.shape[3]
        _check_positive_dim(n_h, "key n_h")
        return n_h, True
    raise ValueError(
        f"key must have shape [{batch}, {seq_len}, {h_k}, {d_k}] or "
        f"[{batch}, {seq_len}, {h_k}, n_h, {d_k}], got {tuple(key.shape)}"
    )


def _validate_gdn_value(
    value: torch.Tensor,
    *,
    batch: int | torch.SymInt,
    seq_len: int | torch.SymInt,
    h_k: int | torch.SymInt,
    n_h: int | torch.SymInt,
    is_5d: bool,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[int | torch.SymInt, int | torch.SymInt]:
    require_strided(value, name="value")
    if value.device != device or value.dtype is not dtype:
        raise ValueError(
            f"value must match query device ({device}) and dtype ({dtype}), "
            f"got {value.device}, {value.dtype}"
        )
    if is_5d:
        if (
            value.ndim != 5
            or value.shape[0] != batch
            or value.shape[1] != seq_len
            or value.shape[3] != n_h
        ):
            raise ValueError(
                f"value must have shape [{batch}, {seq_len}, h_v, {n_h}, d_v], "
                f"got {tuple(value.shape)}"
            )
        h_v, d_v = value.shape[2], value.shape[4]
    else:
        if value.ndim != 4 or value.shape[0] != batch or value.shape[1] != seq_len:
            raise ValueError(
                f"value must have shape [{batch}, {seq_len}, h_v, d_v], got {tuple(value.shape)}"
            )
        h_v, d_v = value.shape[2], value.shape[3]
    _check_positive_dim(h_v, "value h_v")
    _check_positive_dim(d_v, "value d_v")
    if isinstance(h_v, torch.SymInt) or isinstance(h_k, torch.SymInt):
        torch._check(h_v % h_k == 0, lambda: "value h_v must be divisible by query h_k")
    elif h_v % h_k != 0:
        raise ValueError(f"value h_v ({h_v}) must be divisible by query h_k ({h_k})")
    return h_v, d_v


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
    int | torch.SymInt,
    bool,
]:
    require_strided(query, name="query")
    if query.ndim != 4:
        raise ValueError(
            f"query must have shape [batch, seq_len, h_k, d_k], got {tuple(query.shape)}"
        )
    if query.dtype not in SUPPORTED_DTYPES:
        raise ValueError(f"query dtype must be float16, bfloat16, or float32, got {query.dtype}")
    batch, seq_len, h_k, d_k = query.shape
    device = query.device
    dtype = query.dtype
    _check_positive_dim(h_k, "query h_k")
    _check_positive_dim(d_k, "query d_k")

    n_h, is_5d = _validate_gdn_key(
        key, batch=batch, seq_len=seq_len, h_k=h_k, d_k=d_k, device=device, dtype=dtype
    )
    h_v, d_v = _validate_gdn_value(
        value,
        batch=batch,
        seq_len=seq_len,
        h_k=h_k,
        n_h=n_h,
        is_5d=is_5d,
        device=device,
        dtype=dtype,
    )

    g_shape: tuple[int | torch.SymInt, ...] = (batch, seq_len, h_v)
    beta_shape: tuple[int | torch.SymInt, ...] = (
        (batch, seq_len, h_v, n_h) if is_5d else (batch, seq_len, h_v)
    )
    _validate_gdn_gate(beta, name="beta", shape=beta_shape, dtype=dtype, device=device)
    if g is not None:
        _validate_gdn_gate(g, name="g", shape=g_shape, dtype=dtype, device=device)

    return batch, seq_len, h_k, d_k, h_v, d_v, n_h, is_5d


def _validate_pending_writeback_mutability(
    name: str,
    tensor: torch.Tensor,
    seq_len: int | torch.SymInt,
) -> None:
    """Validate mutability and stride injectivity over ``[:, :seq_len]`` for ``update_pending``."""
    if tensor.is_inference() and not torch.is_inference_mode_enabled():
        raise RuntimeError(
            f"Inplace update to inference tensor {name} outside InferenceMode is not allowed."
        )
    if not (isinstance(seq_len, int) and seq_len > 0 and tensor.numel() > 0):
        return
    active_dims: list[tuple[int, int]] = []
    for dim_idx, (dim_size, stride) in enumerate(zip(tensor.shape, tensor.stride(), strict=True)):
        eff_size = seq_len if dim_idx == 1 else dim_size
        if isinstance(eff_size, int) and eff_size > 1:
            if stride == 0:
                raise ValueError(
                    f"{name} must not have broadcast (stride 0) dimensions when update_pending=True"
                )
            if stride < 0:
                raise ValueError(
                    f"{name} must have positive strides on active dimensions "
                    f"(got stride {stride} on dim {dim_idx}) when update_pending=True"
                )
            active_dims.append((stride, eff_size))
    active_dims.sort()
    max_span = 0
    for stride, eff_size in active_dims:
        if stride <= max_span:
            raise ValueError(
                f"{name} has self-overlapping strides over its active slice "
                "(stride aliasing is not allowed when update_pending=True)"
            )
        max_span += (eff_size - 1) * stride


def _validate_gdn_pending(  # noqa: PLR0913 - pending replay + writeback checks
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
        int | torch.SymInt,
    ],
    is_5d: bool,
    seq_len: int | torch.SymInt,
    update_pending: bool,
    dtype: torch.dtype,
    device: torch.device,
) -> None:
    batch, h_k, d_k, h_v, d_v, n_h = dims
    core = (pending_key, pending_value, pending_beta, pending_len)
    provided = sum(t is not None for t in core)
    if provided == 0:
        if pending_g is not None:
            raise ValueError(
                "pending_g requires pending_key, pending_value, pending_beta, and pending_len"
            )
        if update_pending:
            raise ValueError(
                "update_pending=True requires pending_key, pending_value, pending_beta, "
                "and pending_len"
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

    require_strided(pending_key, name="pending_key")
    expected_pk_tail = (h_k, n_h, d_k) if is_5d else (h_k, d_k)
    if (
        pending_key.device != device
        or pending_key.dtype is not dtype
        or pending_key.ndim != (5 if is_5d else 4)
        or pending_key.shape[0] != batch
        or tuple(pending_key.shape[2:]) != expected_pk_tail
    ):
        raise ValueError(
            f"pending_key must match device ({device}), dtype ({dtype}), and shape "
            f"{[batch, 'pending_cap', *expected_pk_tail]}, got {tuple(pending_key.shape)}"
        )
    p_cap = pending_key.shape[1]
    if update_pending:
        _check_ge_sym(
            p_cap,
            seq_len,
            sym_msg="pending capacity must be >= seq_len when update_pending=True",
            concrete_msg=lambda: (
                f"pending capacity ({p_cap}) must be >= seq_len ({seq_len}) "
                "when update_pending=True"
            ),
        )

    require_strided(pending_value, name="pending_value")
    expected_pv_shape = (batch, p_cap, h_v, n_h, d_v) if is_5d else (batch, p_cap, h_v, d_v)
    if (
        pending_value.device != device
        or pending_value.dtype is not dtype
        or tuple(pending_value.shape) != expected_pv_shape
    ):
        raise ValueError(
            f"pending_value must match device ({device}), dtype ({dtype}), and shape "
            f"{list(expected_pv_shape)}, got {tuple(pending_value.shape)}"
        )

    p_g_shape: tuple[int | torch.SymInt, ...] = (batch, p_cap, h_v)
    p_beta_shape: tuple[int | torch.SymInt, ...] = (
        (batch, p_cap, h_v, n_h) if is_5d else (batch, p_cap, h_v)
    )
    _validate_gdn_gate(
        pending_beta, name="pending_beta", shape=p_beta_shape, dtype=dtype, device=device
    )
    if pending_g is not None:
        _validate_gdn_gate(pending_g, name="pending_g", shape=p_g_shape, dtype=dtype, device=device)
    _validate_int32_1d(pending_len, name="pending_len", batch=batch, device=device)
    if update_pending and not torch.compiler.is_compiling():
        for name, t in (
            ("pending_key", pending_key),
            ("pending_value", pending_value),
            ("pending_g", pending_g),
            ("pending_beta", pending_beta),
        ):
            if t is not None:
                _validate_pending_writeback_mutability(name, t, seq_len)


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
    require_strided(state, name="state")
    if state.device != device:
        raise ValueError(f"state must be on {device}, got {state.device}")
    if state.dtype not in SUPPORTED_DTYPES:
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
    require_strided(tensor, name=name, allow_neg_conj=allow_neg_conj)
    if tensor.device != device:
        raise ValueError(f"{name} must be on {device}, got {tensor.device}")
    if tensor.dtype not in SUPPORTED_DTYPES:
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
    norm_before_gate: bool = True,
) -> tuple[float | None, float | None]:
    has_rms_norm = any(
        arg is not None for arg in (norm_weight, norm_eps, norm_weight_offset, norm_gate)
    )
    if not has_rms_norm:
        validate_rms_norm(
            value, None, None, norm_gate_type, None, None, norm_before_gate=norm_before_gate
        )
        return None, None
    resolved_norm_eps, resolved_offset = validate_rms_norm(
        value,
        norm_weight,
        norm_gate,
        norm_gate_type,
        norm_eps,
        norm_weight_offset,
        norm_before_gate=norm_before_gate,
    )
    if norm_weight is not None:
        require_strided(norm_weight, name="norm_weight")
    if norm_gate is not None:
        require_strided(norm_gate, name="norm_gate")
    return resolved_norm_eps, resolved_offset


def _validate_gdn_conv(  # noqa: PLR0913 - groups fused conv metadata validation in one helper
    conv_weight: torch.Tensor | None,
    conv_bias: torch.Tensor | None,
    conv_state: torch.Tensor | None,
    conv_state_pos: torch.Tensor | None,
    conv_dilation: int,
    conv_activation: str | None,
    *,
    dims: tuple[
        int | torch.SymInt,
        int | torch.SymInt,
        int | torch.SymInt,
        int | torch.SymInt,
        int | torch.SymInt,
        int | torch.SymInt,
    ],
    seq_len: int | torch.SymInt,
    dtype: torch.dtype,
    device: torch.device,
    state_indices: torch.Tensor | None,
    commit: bool,
    update_pending: bool,
) -> tuple[torch.Tensor | None, bool]:
    validate_nonnegative_int(conv_dilation, "gated_delta_net conv_dilation must be a positive int")
    _check_ge_sym(conv_dilation, 1, sym_msg="gated_delta_net conv_dilation must be >= 1")
    if conv_activation is not None and conv_activation != "silu":
        raise ValueError(
            f"gated_delta_net conv_activation must be 'silu' or None, got {conv_activation!r}"
        )
    if conv_weight is None:
        if any(t is not None for t in (conv_bias, conv_state, conv_state_pos)):
            raise ValueError(
                "conv_bias, conv_state, and conv_state_pos require conv_weight to be provided"
            )
        return None, False

    batch, h_k, d_k, h_v, d_v, n_h = dims
    conv_channels = (1 + n_h) * h_k * d_k + n_h * h_v * d_v
    weight_2d, kernel_size = _validate_conv_weight_bias(
        conv_weight, conv_bias, channels=conv_channels, dtype=dtype, device=device
    )
    state_len = (kernel_size - 1) * conv_dilation
    has_state_len = True if isinstance(state_len, torch.SymInt) else state_len > 0
    commit_conv = commit or update_pending
    will_mutate_conv = conv_state is not None and has_state_len and commit_conv
    _validate_conv_ring_pair(
        conv_state,
        conv_state_pos,
        operator="gated_delta_net",
        batch=batch,
        state_len=state_len,
        channels=conv_channels,
        dtype=dtype,
        device=device,
        state_indices=state_indices,
        will_mutate=will_mutate_conv,
    )
    if conv_state is not None and update_pending and has_state_len:
        min_ring = state_len + seq_len
        ring_size = conv_state.shape[1]
        _check_ge_sym(
            ring_size,
            min_ring,
            sym_msg=(
                "ring conv_state dim 1 must be >= state_len + seq_len when update_pending=True"
            ),
            concrete_msg=lambda: (
                f"ring conv_state size ({ring_size}) must be >= state_len + seq_len "
                f"({min_ring}) when update_pending=True"
            ),
        )
    return weight_2d, will_mutate_conv


def _check_pending_writeback_overlap(
    update_pending: bool,
    pending_targets: tuple[tuple[str, torch.Tensor | None], ...],
    base_others: tuple[tuple[str, torch.Tensor | None], ...],
) -> None:
    if not update_pending:
        return
    # tensors_may_overlap proves periodic disjointness for packed pending_kv/pending_ab splits
    # while still catching genuine overlap both against other operands and among pending_* targets.
    for idx, (name, target) in enumerate(pending_targets):
        if target is not None:
            _check_no_storage_overlap(target, name, (*base_others, *pending_targets[idx + 1 :]))


def _validate_gdn_scalar_flags(
    use_qk_l2norm: bool,
    commit: bool,
    update_pending: bool,
    scale: float | None,
    l2norm_eps: float | None,
) -> tuple[float | None, float]:
    if not isinstance(use_qk_l2norm, bool):
        raise TypeError(f"use_qk_l2norm must be a bool, got {type(use_qk_l2norm).__name__}")
    if not isinstance(commit, bool):
        raise TypeError(f"commit must be a bool, got {type(commit).__name__}")
    if not isinstance(update_pending, bool):
        raise TypeError(f"update_pending must be a bool, got {type(update_pending).__name__}")
    if update_pending and commit:
        raise ValueError("update_pending=True requires commit=False")
    resolved_scale = (
        None
        if scale is None
        else validate_finite_float(scale, "gated_delta_net scale must be a finite float")
    )
    if l2norm_eps is None:
        return resolved_scale, 1e-6
    resolved_eps = validate_finite_float(
        l2norm_eps, "gated_delta_net l2norm_eps must be finite and non-negative"
    )
    if torch.compiler.is_compiling() or isinstance(resolved_eps, torch.SymFloat):
        torch._check(resolved_eps >= 0.0, lambda: "gated_delta_net l2norm_eps must be >= 0")
    elif resolved_eps < 0.0:
        raise ValueError(f"gated_delta_net l2norm_eps must be >= 0, got {resolved_eps}")
    return resolved_scale, resolved_eps


def validate_gated_delta_net(  # noqa: PLR0913, PLR0917 - mirrors custom_op schema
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
    conv_activation: str | None = "silu",
    update_pending: bool = False,
    norm_before_gate: bool = True,
    decay_lower_bound: float | None = None,
) -> ValidatedGdnArgs:
    """Validate all ``gated_delta_net`` metadata before mutating any state."""
    resolved_scale, resolved_eps = _validate_gdn_scalar_flags(
        use_qk_l2norm, commit, update_pending, scale, l2norm_eps
    )
    resolved_decay_lower_bound = _validate_decay_lower_bound(
        decay_lower_bound, operator="gated_delta_net"
    )
    if resolved_decay_lower_bound is not None and g is None:
        raise ValueError("decay_lower_bound requires g to be provided")

    batch, seq_len, h_k, d_k, h_v, d_v, n_h, is_5d = _validate_gdn_qkv_and_gates(
        query, key, value, g, beta
    )
    device = query.device
    dtype = query.dtype

    _validate_gdn_softplus_params(a_log, dt_bias, has_g=g is not None, h_v=h_v, device=device)
    out_shape_ref = value.select(3, 0) if is_5d else value
    resolved_norm_eps, resolved_norm_offset = _validate_gdn_out_norm(
        out_shape_ref,
        norm_weight,
        norm_eps,
        norm_weight_offset,
        norm_gate,
        norm_gate_type,
        norm_before_gate,
    )

    _validate_gdn_pending(
        pending_key,
        pending_value,
        pending_g,
        pending_beta,
        pending_len,
        has_g=g is not None,
        dims=(batch, h_k, d_k, h_v, d_v, n_h),
        is_5d=is_5d,
        seq_len=seq_len,
        update_pending=update_pending,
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
        dims=(batch, h_k, d_k, h_v, d_v, n_h),
        seq_len=seq_len,
        dtype=dtype,
        device=device,
        state_indices=state_indices,
        commit=commit,
        update_pending=update_pending,
    )

    non_pending_reads: tuple[tuple[str, torch.Tensor | None], ...] = (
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
        ("pending_len", pending_len),
        ("conv_weight", conv_weight),
        ("conv_bias", conv_bias),
        ("conv_state_pos", conv_state_pos),
    )
    pending_targets: tuple[tuple[str, torch.Tensor | None], ...] = (
        ("pending_key", pending_key),
        ("pending_value", pending_value),
        ("pending_g", pending_g),
        ("pending_beta", pending_beta),
    )
    read_tensors: tuple[tuple[str, torch.Tensor | None], ...] = (
        *non_pending_reads,
        *pending_targets,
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

    _check_pending_writeback_overlap(
        update_pending,
        pending_targets,
        (*non_pending_reads, ("state", state), ("conv_state", conv_state)),
    )

    return ValidatedGdnArgs(
        scale=resolved_scale,
        l2norm_eps=resolved_eps,
        norm_eps=resolved_norm_eps,
        norm_weight_offset=resolved_norm_offset,
        conv_weight_2d=conv_weight_2d,
        decay_lower_bound=resolved_decay_lower_bound,
    )


def validate_softplus_decay_gates(
    a: torch.Tensor,
    b: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor | None,
    decay_lower_bound: float | None = None,
) -> float | None:
    """Validate inputs for ``softplus_decay_gates``."""
    resolved_lower_bound = _validate_decay_lower_bound(
        decay_lower_bound, operator="softplus_decay_gates"
    )
    require_strided(a, name="a", allow_neg_conj=True)
    if a.ndim < 1:
        raise ValueError(f"a must have at least 1 dimension, got shape {tuple(a.shape)}")
    if a.dtype not in SUPPORTED_DTYPES:
        raise ValueError(f"a dtype must be float16, bfloat16, or float32, got {a.dtype}")
    device = a.device
    num_heads = a.shape[-1]

    require_strided(b, name="b", allow_neg_conj=True)
    if b.device != device:
        raise ValueError(f"b must be on {device}, got {b.device}")
    if b.dtype not in SUPPORTED_DTYPES:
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
    return resolved_lower_bound


def supports_recurrent_target(device: torch.device) -> bool:
    """Return True when ``device``'s accelerator target supports native recurrent kernels."""
    return device.type == "cuda" and AcceleratorTarget.from_device(device).is_supported


def require_supported_recurrent_device(
    device: torch.device,
    *,
    operator: str,
    check_target: bool,
) -> None:
    """Reject CPU and unsupported GPU targets before launching or mutating."""
    if device.type not in ("cuda", "meta") or (
        check_target and device.type == "cuda" and not supports_recurrent_target(device)
    ):
        raise ValueError(f"{operator} requires a supported CUDA or ROCm GPU, got {device}")


__all__ = [
    "SUPPORTED_DTYPES",
    "ValidatedGdnArgs",
    "require_supported_recurrent_device",
    "supports_recurrent_target",
    "validate_causal_conv1d",
    "validate_gated_delta_net",
    "validate_softplus_decay_gates",
]
