"""Pure-Python compile-safe metadata validation for recurrent operators."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import NamedTuple

import torch

from piper_kernels._norm.validation import Norm, validate_norm
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._validation import (
    require_strided,
    tensors_may_overlap,
    validate_finite_float,
    validate_nonnegative_int,
    validate_workspace_bytes,
)

SUPPORTED_DTYPES: tuple[torch.dtype, ...] = (torch.float16, torch.bfloat16, torch.float32)

type _Dim = int | torch.SymInt
type _GdnDims = tuple[_Dim, _Dim, _Dim, _Dim, _Dim, _Dim]
type _NamedTensors = tuple[tuple[str, torch.Tensor | None], ...]


@dataclass(frozen=True, slots=True)
class ValidatedGdnArgs:
    """Validated normalized scalars and 2-D conv weight for ``gated_delta_net``."""

    scale: float | None
    l2norm_eps: float
    norm_eps: float | None
    norm_weight_offset: float | None
    conv_weight_2d: torch.Tensor | None
    decay_lower_bound: float | None = None


class GdnOpArgs(NamedTuple):
    """Flat operand tuple mirroring the ``piper_kernels::gated_delta_net`` custom_op schema."""

    query: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor
    g: torch.Tensor | None
    beta: torch.Tensor
    scale: float | None
    use_qk_l2norm: bool
    l2norm_eps: float | None
    state: torch.Tensor | None
    state_indices: torch.Tensor | None
    pending_key: torch.Tensor | None
    pending_value: torch.Tensor | None
    pending_g: torch.Tensor | None
    pending_beta: torch.Tensor | None
    pending_len: torch.Tensor | None
    commit: bool
    a_log: torch.Tensor | None
    dt_bias: torch.Tensor | None
    norm_weight: torch.Tensor | None
    norm_eps: float | None
    norm_weight_offset: float | None
    norm_gate: torch.Tensor | None
    norm_gate_type: str
    conv_weight: torch.Tensor | None = None
    conv_bias: torch.Tensor | None = None
    conv_state: torch.Tensor | None = None
    conv_state_pos: torch.Tensor | None = None
    conv_dilation: int = 1
    conv_activation: str | None = "silu"
    update_pending: bool = False
    norm_before_gate: bool = True
    decay_lower_bound: float | None = None
    allow_neg_eigval: bool = False
    workspace_bytes: int | None = None

    @property
    def tensors(self) -> tuple[torch.Tensor | None, ...]:
        """Return every tensor operand for autograd, FakeTensor, and prevalidation checks."""
        return (
            self.query,
            self.key,
            self.value,
            self.g,
            self.beta,
            self.state,
            self.state_indices,
            self.pending_key,
            self.pending_value,
            self.pending_g,
            self.pending_beta,
            self.pending_len,
            self.a_log,
            self.dt_bias,
            self.norm_weight,
            self.norm_gate,
            self.conv_weight,
            self.conv_bias,
            self.conv_state,
            self.conv_state_pos,
        )


def check_bool(value: object, name: str) -> None:
    """Validate that ``value`` is a ``bool``."""
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")


def check_ge_sym(
    value: _Dim,
    minimum: _Dim,
    *,
    sym_msg: str,
    concrete_msg: Callable[[], str] | None = None,
) -> None:
    """Compile-safe ``value >= minimum`` check supporting concrete ints and ``SymInt``."""
    if (
        torch.compiler.is_compiling()
        or isinstance(value, torch.SymInt)
        or isinstance(minimum, torch.SymInt)
    ):
        torch._check(value >= minimum, lambda: sym_msg)
    elif value < minimum:
        raise ValueError(concrete_msg() if concrete_msg is not None else f"{sym_msg}, got {value}")


def _check_positive_dim(dim: _Dim, name: str) -> None:
    check_ge_sym(dim, 1, sym_msg=f"{name} must be >= 1")


def check_tensor(
    tensor: torch.Tensor,
    *,
    name: str,
    device: torch.device,
    dtypes: tuple[torch.dtype, ...],
    shape: tuple[_Dim, ...] | None = None,
    allow_neg_conj: bool = False,
) -> None:
    """Validate strided tensor layout, device, dtype, and optional exact shape."""
    require_strided(tensor, name=name, allow_neg_conj=allow_neg_conj)
    if tensor.device != device:
        raise ValueError(f"{name} must be on {device}, got {tensor.device}")
    if tensor.dtype not in dtypes:
        expected = (
            str(dtypes[0]).removeprefix("torch.")
            if len(dtypes) == 1
            else ", ".join(str(dt).removeprefix("torch.") for dt in dtypes)
        )
        raise ValueError(f"{name} must have dtype {expected}, got {tensor.dtype}")
    if shape is not None and (tensor.ndim != len(shape) or tuple(tensor.shape) != shape):
        raise ValueError(f"{name} must have shape {list(shape)}, got {tuple(tensor.shape)}")


def _check_mutable_inference(tensor: torch.Tensor, name: str, *, will_mutate: bool = True) -> None:
    if (
        will_mutate
        and not torch.compiler.is_compiling()
        and tensor.is_inference()
        and not torch.is_inference_mode_enabled()
    ):
        raise RuntimeError(
            f"Inplace update to inference tensor {name} outside InferenceMode is not allowed."
        )


def _check_nonoverlapping_state_strides(
    tensor: torch.Tensor,
    *,
    name: str,
    inner_name: str,
) -> None:
    """Validate contiguous innermost dim and non-overlapping monotonic outer strides."""
    if any(isinstance(v, torch.SymInt) for v in (*tensor.shape, *tensor.stride())):
        return
    if tensor.numel() == 0:
        return
    shape = tensor.shape
    strides = tensor.stride()
    last = tensor.ndim - 1
    if shape[last] > 1 and strides[last] != 1:
        raise ValueError(
            f"{name} must have contiguous {inner_name} (stride({last}) == 1), got {strides[last]}"
        )
    min_stride = shape[last]
    for dim in range(last - 1, -1, -1):
        if shape[dim] > 1 and strides[dim] < min_stride:
            if dim == 0:
                raise ValueError(
                    f"{name} slots must not overlap: stride(0)={strides[0]} < {min_stride}"
                )
            raise ValueError(f"{name} stride({dim}) ({strides[dim]}) must be >= {min_stride}")
        if shape[dim] > 1:
            min_stride = shape[dim] * strides[dim]


def _check_no_storage_overlap(
    target: torch.Tensor,
    target_name: str,
    read_tensors: _NamedTensors,
) -> None:
    if torch.compiler.is_compiling():
        return
    for name, read_tensor in read_tensors:
        if read_tensor is not None and tensors_may_overlap(read_tensor, target):
            raise ValueError(f"{name} must not overlap {target_name} in storage")


def _validate_conv_params(
    dilation: int,
    activation: str | None,
    *,
    operator: str,
    dilation_name: str,
    activation_name: str,
) -> None:
    validate_nonnegative_int(dilation, f"{operator} {dilation_name} must be a positive int")
    check_ge_sym(dilation, 1, sym_msg=f"{operator} {dilation_name} must be >= 1")
    if activation is not None and activation != "silu":
        raise ValueError(f"{operator} {activation_name} must be 'silu' or None, got {activation!r}")


def _validate_conv_weight_bias(
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    channels: _Dim,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[torch.Tensor, _Dim]:
    check_tensor(weight, name="weight", device=device, dtypes=(dtype, torch.float32))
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
        check_tensor(
            bias, name="bias", device=device, dtypes=(dtype, torch.float32), shape=(channels,)
        )
    return weight_2d, kernel_size


def _validate_conv_ring_pair(
    conv_state: torch.Tensor | None,
    conv_state_pos: torch.Tensor | None,
    *,
    operator: str,
    batch: _Dim,
    state_len: _Dim,
    channels: _Dim,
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
    check_tensor(
        conv_state_pos, name="conv_state_pos", device=device, dtypes=(torch.int32,), shape=(batch,)
    )
    check_tensor(conv_state, name="conv_state", device=device, dtypes=(dtype,))
    if conv_state.ndim != 3:
        raise ValueError(
            "conv_state must have shape [num_slots, ring_size, channels], "
            f"got {tuple(conv_state.shape)}"
        )
    min_ring = state_len + 1
    check_ge_sym(
        conv_state.shape[1],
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
    _check_nonoverlapping_state_strides(conv_state, name="conv_state", inner_name="channels")
    _check_mutable_inference(conv_state, "conv_state", will_mutate=will_mutate)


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
) -> tuple[torch.Tensor, _Dim]:
    """Validate all ``causal_conv1d`` metadata before mutating any state."""
    check_bool(commit, "commit")
    _validate_conv_params(
        dilation,
        activation,
        operator="causal_conv1d",
        dilation_name="dilation",
        activation_name="activation",
    )
    require_strided(x, name="x")
    if x.ndim != 3:
        raise ValueError(f"x must have shape [batch, seq_len, channels], got {tuple(x.shape)}")
    if x.dtype not in SUPPORTED_DTYPES:
        raise ValueError(f"x dtype must be float16, bfloat16, or float32, got {x.dtype}")

    batch, _seq_len, channels = x.shape
    device, dtype = x.device, x.dtype

    weight_2d, kernel_size = _validate_conv_weight_bias(
        weight, bias, channels=channels, dtype=dtype, device=device
    )
    if state_indices is not None:
        if conv_state is None:
            raise ValueError("state_indices requires conv_state to be provided")
        check_tensor(
            state_indices,
            name="state_indices",
            device=device,
            dtypes=(torch.int32,),
            shape=(batch,),
        )

    state_len = (kernel_size - 1) * dilation
    has_state_len = True if isinstance(state_len, torch.SymInt) else state_len > 0
    will_mutate = conv_state is not None and has_state_len and commit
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


def validate_decay_lower_bound(
    decay_lower_bound: float | None,
    *,
    operator: str,
) -> float | None:
    """Validate optional finite ``decay_lower_bound <= 0`` across eager and compiled runs."""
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


def _validate_gdn_qkv_and_gates(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor | None,
    beta: torch.Tensor,
) -> tuple[_Dim, _Dim, _Dim, _Dim, _Dim, _Dim, _Dim, bool]:
    require_strided(query, name="query")
    if query.ndim != 4:
        raise ValueError(
            f"query must have shape [batch, seq_len, h_k, d_k], got {tuple(query.shape)}"
        )
    if query.dtype not in SUPPORTED_DTYPES:
        raise ValueError(f"query dtype must be float16, bfloat16, or float32, got {query.dtype}")
    batch, seq_len, h_k, d_k = query.shape
    device, dtype = query.device, query.dtype
    _check_positive_dim(h_k, "query h_k")
    _check_positive_dim(d_k, "query d_k")

    check_tensor(key, name="key", device=device, dtypes=(dtype,))
    is_5d = key.ndim == 5
    if key.ndim == 4 and tuple(key.shape) == (batch, seq_len, h_k, d_k):
        n_h: _Dim = 1
    elif (
        is_5d
        and key.shape[0] == batch
        and key.shape[1] == seq_len
        and key.shape[2] == h_k
        and key.shape[4] == d_k
    ):
        n_h = key.shape[3]
        _check_positive_dim(n_h, "key n_h")
    else:
        raise ValueError(
            f"key must have shape [{batch}, {seq_len}, {h_k}, {d_k}] or "
            f"[{batch}, {seq_len}, {h_k}, n_h, {d_k}], got {tuple(key.shape)}"
        )

    check_tensor(value, name="value", device=device, dtypes=(dtype,))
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

    gate_dtypes = (dtype, torch.float32)
    beta_shape: tuple[_Dim, ...] = (batch, seq_len, h_v, n_h) if is_5d else (batch, seq_len, h_v)
    check_tensor(beta, name="beta", device=device, dtypes=gate_dtypes, shape=beta_shape)
    if g is not None:
        check_tensor(g, name="g", device=device, dtypes=gate_dtypes, shape=(batch, seq_len, h_v))
    return batch, seq_len, h_k, d_k, h_v, d_v, n_h, is_5d


def _validate_pending_writeback_mutability(
    name: str,
    tensor: torch.Tensor,
    seq_len: _Dim,
) -> None:
    """Validate mutability and stride injectivity over ``[:, :seq_len]`` for ``update_pending``."""
    _check_mutable_inference(tensor, name)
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


def validate_gdn_pending(  # noqa: PLR0913 - pending replay + writeback checks
    pending_key: torch.Tensor | None,
    pending_value: torch.Tensor | None,
    pending_g: torch.Tensor | None,
    pending_beta: torch.Tensor | None,
    pending_len: torch.Tensor | None,
    *,
    has_g: bool,
    dims: _GdnDims,
    is_5d: bool,
    seq_len: _Dim,
    update_pending: bool,
    dtype: torch.dtype,
    device: torch.device,
) -> None:
    """Validate optional speculative pending replay and writeback buffers."""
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

    check_tensor(pending_key, name="pending_key", device=device, dtypes=(dtype,))
    pk_tail = (h_k, n_h, d_k) if is_5d else (h_k, d_k)
    if (
        pending_key.ndim != (5 if is_5d else 4)
        or pending_key.shape[0] != batch
        or tuple(pending_key.shape[2:]) != pk_tail
    ):
        raise ValueError(
            f"pending_key must have shape {[batch, 'pending_cap', *pk_tail]}, "
            f"got {tuple(pending_key.shape)}"
        )
    p_cap = pending_key.shape[1]
    if update_pending:
        check_ge_sym(
            p_cap,
            seq_len,
            sym_msg="pending capacity must be >= seq_len when update_pending=True",
            concrete_msg=lambda: (
                f"pending capacity ({p_cap}) must be >= seq_len ({seq_len}) "
                "when update_pending=True"
            ),
        )

    pv_shape: tuple[_Dim, ...] = (
        (batch, p_cap, h_v, n_h, d_v) if is_5d else (batch, p_cap, h_v, d_v)
    )
    pb_shape: tuple[_Dim, ...] = (batch, p_cap, h_v, n_h) if is_5d else (batch, p_cap, h_v)
    gate_dtypes = (dtype, torch.float32)
    check_tensor(
        pending_value, name="pending_value", device=device, dtypes=(dtype,), shape=pv_shape
    )
    check_tensor(
        pending_beta, name="pending_beta", device=device, dtypes=gate_dtypes, shape=pb_shape
    )
    if pending_g is not None:
        check_tensor(
            pending_g,
            name="pending_g",
            device=device,
            dtypes=gate_dtypes,
            shape=(batch, p_cap, h_v),
        )
    check_tensor(
        pending_len, name="pending_len", device=device, dtypes=(torch.int32,), shape=(batch,)
    )
    if update_pending and not torch.compiler.is_compiling():
        for name, t in (
            ("pending_key", pending_key),
            ("pending_value", pending_value),
            ("pending_g", pending_g),
            ("pending_beta", pending_beta),
        ):
            if t is not None:
                _validate_pending_writeback_mutability(name, t, seq_len)


def validate_gdn_state(
    state: torch.Tensor,
    *,
    batch: _Dim,
    h_v: _Dim,
    d_k: _Dim,
    d_v: _Dim,
    device: torch.device,
    state_indices: torch.Tensor | None,
    will_mutate: bool,
) -> None:
    """Validate recurrent ``state`` tensor metadata, strides, and mutability."""
    check_tensor(state, name="state", device=device, dtypes=SUPPORTED_DTYPES)
    if state.ndim != 4 or tuple(state.shape[1:]) != (h_v, d_k, d_v):
        raise ValueError(
            f"state must have shape [num_slots, {h_v}, {d_k}, {d_v}], got {tuple(state.shape)}"
        )
    if state_indices is None and state.shape[0] != batch:
        raise ValueError(
            f"state must have batch size {batch} when state_indices is None, got {state.shape[0]}"
        )
    _check_nonoverlapping_state_strides(state, name="state", inner_name="d_v")
    _check_mutable_inference(state, "state", will_mutate=will_mutate)


def validate_gdn_conv(  # noqa: PLR0913 - groups fused conv metadata validation in one helper
    conv_weight: torch.Tensor | None,
    conv_bias: torch.Tensor | None,
    conv_state: torch.Tensor | None,
    conv_state_pos: torch.Tensor | None,
    conv_dilation: int,
    conv_activation: str | None,
    *,
    dims: _GdnDims,
    seq_len: _Dim,
    dtype: torch.dtype,
    device: torch.device,
    state_indices: torch.Tensor | None,
    commit: bool,
    update_pending: bool,
    operator: str = "gated_delta_net",
) -> tuple[torch.Tensor | None, bool]:
    """Validate optional fused causal conv1d weight, bias, and circular ring buffer."""
    _validate_conv_params(
        conv_dilation,
        conv_activation,
        operator=operator,
        dilation_name="conv_dilation",
        activation_name="conv_activation",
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
    will_mutate_conv = conv_state is not None and has_state_len and (commit or update_pending)
    _validate_conv_ring_pair(
        conv_state,
        conv_state_pos,
        operator=operator,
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
        check_ge_sym(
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


def validate_gdn_scalar_flags(
    use_qk_l2norm: bool,
    commit: bool,
    update_pending: bool,
    allow_neg_eigval: bool,
    scale: float | None,
    l2norm_eps: float | None,
    *,
    operator: str = "gated_delta_net",
) -> tuple[float | None, float]:
    """Validate boolean flags, ``scale``, and ``l2norm_eps`` for GDN operators."""
    check_bool(use_qk_l2norm, "use_qk_l2norm")
    check_bool(commit, "commit")
    check_bool(update_pending, "update_pending")
    check_bool(allow_neg_eigval, "allow_neg_eigval")
    if update_pending and commit:
        raise ValueError("update_pending=True requires commit=False")
    resolved_scale = (
        None
        if scale is None
        else validate_finite_float(scale, f"{operator} scale must be a finite float")
    )
    if l2norm_eps is None:
        return resolved_scale, 1e-6
    resolved_eps = validate_finite_float(
        l2norm_eps, f"{operator} l2norm_eps must be finite and non-negative"
    )
    if torch.compiler.is_compiling() or isinstance(resolved_eps, torch.SymFloat):
        torch._check(resolved_eps >= 0.0, lambda: f"{operator} l2norm_eps must be >= 0")
    elif resolved_eps < 0.0:
        raise ValueError(f"{operator} l2norm_eps must be >= 0, got {resolved_eps}")
    return resolved_scale, resolved_eps


def validate_gdn_softplus(
    a_log: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    *,
    has_g: bool,
    h_v: _Dim,
    device: torch.device,
) -> None:
    """Validate optional ``a_log`` and ``dt_bias`` decay-gate parameters."""
    if a_log is None:
        if dt_bias is not None:
            raise ValueError("dt_bias requires a_log to be provided")
        return
    if not has_g:
        raise ValueError("a_log requires g to be provided")
    check_tensor(a_log, name="a_log", device=device, dtypes=SUPPORTED_DTYPES, shape=(h_v,))
    if dt_bias is not None:
        check_tensor(dt_bias, name="dt_bias", device=device, dtypes=SUPPORTED_DTYPES, shape=(h_v,))


def _validate_gdn_out_norm(
    out_ref: torch.Tensor,
    norm_weight: torch.Tensor | None,
    norm_eps: float | None,
    norm_weight_offset: float | None,
    norm_gate: torch.Tensor | None,
    norm_gate_type: str,
    norm_before_gate: bool,
) -> tuple[float | None, float | None]:
    if norm_gate_type not in ("silu", "sigmoid"):
        raise ValueError(f"gate_type must be one of ['sigmoid', 'silu'], got {norm_gate_type!r}")
    if not isinstance(norm_before_gate, bool):
        raise TypeError(f"norm_before_gate must be a bool, got {type(norm_before_gate).__name__}")
    if norm_gate is None and not norm_before_gate:
        raise ValueError("norm_before_gate=False requires gate to be provided")
    if not any(arg is not None for arg in (norm_weight, norm_eps, norm_weight_offset, norm_gate)):
        return None, None
    base = Norm.rms(norm_weight, eps=norm_eps, weight_offset=norm_weight_offset)
    spec = (
        base
        if norm_gate is None
        else base.gated(
            norm_gate,
            gate_type="silu" if norm_gate_type == "silu" else "sigmoid",
            norm_before_gate=norm_before_gate,
        )
    )
    validate_norm(out_ref, spec, operator="gated_delta_net")
    if norm_weight is not None:
        require_strided(norm_weight, name="norm_weight")
    if norm_gate is not None:
        require_strided(norm_gate, name="norm_gate")
    return spec._eps_value, spec._weight_offset_value


def _check_gdn_overlaps(
    state: torch.Tensor | None,
    conv_state: torch.Tensor | None,
    non_pending_reads: _NamedTensors,
    pending_targets: _NamedTensors,
    *,
    will_mutate_state: bool,
    will_mutate_conv: bool,
    update_pending: bool,
) -> None:
    read_tensors: _NamedTensors = (*non_pending_reads, *pending_targets)
    if state is not None and will_mutate_state:
        _check_no_storage_overlap(state, "state", (*read_tensors, ("conv_state", conv_state)))
    if conv_state is not None and will_mutate_conv:
        _check_no_storage_overlap(conv_state, "conv_state", (*read_tensors, ("state", state)))
    if update_pending:
        base_others: _NamedTensors = (
            *non_pending_reads,
            ("state", state),
            ("conv_state", conv_state),
        )
        for idx, (name, target) in enumerate(pending_targets):
            if target is not None:
                _check_no_storage_overlap(target, name, (*base_others, *pending_targets[idx + 1 :]))


def validate_gated_delta_net(args: GdnOpArgs) -> ValidatedGdnArgs:
    """Validate all ``gated_delta_net`` metadata before mutating any state."""
    resolved_scale, resolved_eps = validate_gdn_scalar_flags(
        args.use_qk_l2norm,
        args.commit,
        args.update_pending,
        args.allow_neg_eigval,
        args.scale,
        args.l2norm_eps,
    )
    validate_workspace_bytes(args.workspace_bytes, operator="gated_delta_net")
    resolved_decay_lower_bound = validate_decay_lower_bound(
        args.decay_lower_bound, operator="gated_delta_net"
    )
    if resolved_decay_lower_bound is not None and args.g is None:
        raise ValueError("decay_lower_bound requires g to be provided")

    batch, seq_len, h_k, d_k, h_v, d_v, n_h, is_5d = _validate_gdn_qkv_and_gates(
        args.query, args.key, args.value, args.g, args.beta
    )
    device, dtype = args.query.device, args.query.dtype
    dims: _GdnDims = (batch, h_k, d_k, h_v, d_v, n_h)

    validate_gdn_softplus(
        args.a_log, args.dt_bias, has_g=args.g is not None, h_v=h_v, device=device
    )
    resolved_norm_eps, resolved_norm_offset = _validate_gdn_out_norm(
        args.value.select(3, 0) if is_5d else args.value,
        args.norm_weight,
        args.norm_eps,
        args.norm_weight_offset,
        args.norm_gate,
        args.norm_gate_type,
        args.norm_before_gate,
    )
    validate_gdn_pending(
        args.pending_key,
        args.pending_value,
        args.pending_g,
        args.pending_beta,
        args.pending_len,
        has_g=args.g is not None,
        dims=dims,
        is_5d=is_5d,
        seq_len=seq_len,
        update_pending=args.update_pending,
        dtype=dtype,
        device=device,
    )

    if args.state_indices is not None:
        if args.state is None and args.conv_state is None:
            raise ValueError("state_indices requires state or conv_state to be provided")
        check_tensor(
            args.state_indices,
            name="state_indices",
            device=device,
            dtypes=(torch.int32,),
            shape=(batch,),
        )

    conv_weight_2d, will_mutate_conv = validate_gdn_conv(
        args.conv_weight,
        args.conv_bias,
        args.conv_state,
        args.conv_state_pos,
        args.conv_dilation,
        args.conv_activation,
        dims=dims,
        seq_len=seq_len,
        dtype=dtype,
        device=device,
        state_indices=args.state_indices,
        commit=args.commit,
        update_pending=args.update_pending,
    )

    will_mutate_state = args.commit or args.pending_key is not None
    if args.state is not None:
        validate_gdn_state(
            args.state,
            batch=batch,
            h_v=h_v,
            d_k=d_k,
            d_v=d_v,
            device=device,
            state_indices=args.state_indices,
            will_mutate=will_mutate_state,
        )

    _check_gdn_overlaps(
        args.state,
        args.conv_state,
        non_pending_reads=(
            ("query", args.query),
            ("key", args.key),
            ("value", args.value),
            ("g", args.g),
            ("beta", args.beta),
            ("a_log", args.a_log),
            ("dt_bias", args.dt_bias),
            ("norm_weight", args.norm_weight),
            ("norm_gate", args.norm_gate),
            ("state_indices", args.state_indices),
            ("pending_len", args.pending_len),
            ("conv_weight", args.conv_weight),
            ("conv_bias", args.conv_bias),
            ("conv_state_pos", args.conv_state_pos),
        ),
        pending_targets=(
            ("pending_key", args.pending_key),
            ("pending_value", args.pending_value),
            ("pending_g", args.pending_g),
            ("pending_beta", args.pending_beta),
        ),
        will_mutate_state=will_mutate_state,
        will_mutate_conv=will_mutate_conv,
        update_pending=args.update_pending,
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
    allow_neg_eigval: bool = False,
) -> float | None:
    """Validate inputs for ``softplus_decay_gates``."""
    check_bool(allow_neg_eigval, "allow_neg_eigval")
    resolved_lower_bound = validate_decay_lower_bound(
        decay_lower_bound, operator="softplus_decay_gates"
    )
    require_strided(a, name="a", allow_neg_conj=True)
    if a.ndim < 1:
        raise ValueError(f"a must have at least 1 dimension, got shape {tuple(a.shape)}")
    if a.dtype not in SUPPORTED_DTYPES:
        raise ValueError(f"a dtype must be float16, bfloat16, or float32, got {a.dtype}")
    device, num_heads = a.device, a.shape[-1]

    check_tensor(b, name="b", device=device, dtypes=SUPPORTED_DTYPES, allow_neg_conj=True)
    if tuple(b.shape) != tuple(a.shape):
        raise ValueError(f"b shape {tuple(b.shape)} must match a shape {tuple(a.shape)}")

    check_tensor(
        a_log,
        name="a_log",
        device=device,
        dtypes=SUPPORTED_DTYPES,
        shape=(num_heads,),
        allow_neg_conj=True,
    )
    if dt_bias is not None:
        check_tensor(
            dt_bias,
            name="dt_bias",
            device=device,
            dtypes=SUPPORTED_DTYPES,
            shape=(num_heads,),
            allow_neg_conj=True,
        )
    return resolved_lower_bound


def require_supported_recurrent_device(
    device: torch.device,
    *,
    operator: str,
) -> None:
    """Reject non-GPU/non-meta devices using pure metadata (zero hardware probe)."""
    if device.type not in ("cuda", "meta"):
        raise ValueError(f"{operator} requires a supported CUDA or ROCm GPU, got {device}")


def require_supported_recurrent_target(
    device: torch.device,
    *,
    operator: str,
) -> None:
    """Reject CPU and unsupported GPU targets before launching or mutating."""
    if device.type != "cuda" or not AcceleratorTarget.from_device(device).is_supported:
        raise ValueError(f"{operator} requires a supported CUDA or ROCm GPU, got {device}")


__all__ = [
    "SUPPORTED_DTYPES",
    "GdnOpArgs",
    "ValidatedGdnArgs",
    "check_bool",
    "check_ge_sym",
    "check_tensor",
    "require_supported_recurrent_device",
    "require_supported_recurrent_target",
    "validate_causal_conv1d",
    "validate_decay_lower_bound",
    "validate_gated_delta_net",
    "validate_gdn_conv",
    "validate_gdn_pending",
    "validate_gdn_scalar_flags",
    "validate_gdn_softplus",
    "validate_gdn_state",
    "validate_softplus_decay_gates",
]
