"""Pure-Python compile-safe validation for ``projected_gated_delta_net``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

from piper_kernels._input_activations import PreparedActivation
from piper_kernels._norm.validation import (
    Norm,
    NormGateType,
    validate_grouped_input_norm,
    validate_norm_instance,
)
from piper_kernels._residual import validate_optional_residual_gate
from piper_kernels._validation import (
    check_nonoverlapping_strides,
    check_tensor_mutability,
    in_fake_mode,
    is_aligned_inplace_pair,
    reject_autograd,
    require_int_in_range,
    require_strided,
    tensors_may_overlap,
    validate_workspace_bytes,
)
from piper_kernels.ops._linear.validation import (
    validate_prepared_compatibility,
    validate_supported_weight,
    validate_weight_contract,
)
from piper_kernels.ops._recurrent.contracts import GDN_RECURRENT_MAX_DK
from piper_kernels.ops._recurrent.validation import (
    SUPPORTED_DTYPES,
    check_bool,
    check_ge_sym,
    check_tensor,
    require_supported_recurrent_device,
    require_supported_recurrent_target,
    validate_decay_lower_bound,
    validate_gdn_conv,
    validate_gdn_pending,
    validate_gdn_scalar_flags,
    validate_gdn_softplus,
    validate_gdn_state,
)
from piper_kernels.weights._dispatch import QuantizedWeight

type _Dim = int | torch.SymInt
type _NamedTensors = tuple[tuple[str, torch.Tensor | None], ...]

_VALID_MASK_DTYPES: tuple[torch.dtype, ...] = (
    torch.bool,
    torch.uint8,
    torch.int32,
    torch.int64,
    torch.float16,
    torch.bfloat16,
    torch.float32,
)
_VALID_GATE_TYPES: tuple[str, ...] = ("silu", "sigmoid")


@dataclass(frozen=True, slots=True)
class ProjectedGdnWeights:
    """Validated projection weight and bias family for ``projected_gated_delta_net``."""

    qkv: torch.Tensor
    qkv_bias: torch.Tensor | None
    z: torch.Tensor | None
    z_bias: torch.Tensor | None
    a: torch.Tensor | None
    a_bias: torch.Tensor | None
    b: torch.Tensor
    b_bias: torch.Tensor | None
    o: torch.Tensor
    o_bias: torch.Tensor | None


@dataclass(frozen=True, slots=True)
class ProjectedGdnConv:
    """Validated optional causal depthwise conv1d operands."""

    weight_2d: torch.Tensor | None
    bias: torch.Tensor | None
    state: torch.Tensor | None
    state_pos: torch.Tensor | None
    dilation: int
    activation: Literal["silu"] | None


@dataclass(frozen=True, slots=True)
class ProjectedGdnState:
    """Validated optional recurrent state and speculative pending buffers."""

    state: torch.Tensor | None
    state_indices: torch.Tensor | None
    pending_key: torch.Tensor | None
    pending_value: torch.Tensor | None
    pending_g: torch.Tensor | None
    pending_beta: torch.Tensor | None
    pending_len: torch.Tensor | None
    commit: bool
    update_pending: bool


@dataclass(frozen=True, slots=True)
class ProjectedGdnResidual:
    """Validated optional gated/indexed residual and output buffer destination."""

    residual: torch.Tensor | None
    gate: torch.Tensor | None
    gate_indices: torch.Tensor | None
    python_indexing: bool
    out: torch.Tensor | None
    out_aliases_operand: bool


@dataclass(frozen=True, slots=True)
class ProjectedGdnPlan:
    """Validated immutable execution plan for ``projected_gated_delta_net``."""

    source: torch.Tensor | PreparedActivation
    prepared: PreparedActivation | None
    batch: _Dim
    seq_len: _Dim
    in_features: _Dim
    out_features: _Dim
    device: torch.device
    dtype: torch.dtype
    is_meta_or_fake: bool

    num_k_heads: int
    head_k_dim: int
    num_v_heads: int
    head_v_dim: int
    num_steps: int

    weights: ProjectedGdnWeights
    input_norm: Norm | None
    input_norm_grouped_in_row: bool
    input_mask: torch.Tensor | None
    conv: ProjectedGdnConv

    a_log: torch.Tensor | None
    dt_bias: torch.Tensor | None
    decay_lower_bound: float | None
    allow_neg_eigval: bool
    scale: float
    use_qk_l2norm: bool
    l2norm_eps: float

    out_norm: Norm | None
    out_gate_type: NormGateType
    out_norm_before_gate: bool

    state: ProjectedGdnState
    residual: ProjectedGdnResidual
    workspace_bytes: int | None


@dataclass(frozen=True, slots=True)
class _ScalarConfig:
    h_k: int
    d_k: int
    h_v: int
    d_v: int
    n_h: int
    scale: float
    l2norm_eps: float
    decay_lower_bound: float | None
    workspace_bytes: int | None


@dataclass(frozen=True, slots=True)
class _PrimaryInput:
    prepared: PreparedActivation | None
    ref_tensor: torch.Tensor
    batch: _Dim
    seq_len: _Dim
    in_features: _Dim
    device: torch.device
    dtype: torch.dtype


def _leaf_tensors(tensor: torch.Tensor) -> tuple[torch.Tensor, ...]:
    return tensor._storage_tensors() if isinstance(tensor, QuantizedWeight) else (tensor,)


def _may_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    return any(
        tensors_may_overlap(la, lb, conservative_under_compile=True)
        for la in _leaf_tensors(a)
        for lb in _leaf_tensors(b)
    )


def _check_unquantized_tensor(
    tensor: object,
    *,
    name: str,
    device: torch.device,
    dtypes: tuple[torch.dtype, ...],
    shape: tuple[_Dim, ...] | None = None,
    allow_neg_conj: bool = False,
) -> torch.Tensor:
    if isinstance(tensor, QuantizedWeight):
        raise TypeError(f"{name} must be an unquantized torch.Tensor, got {type(tensor).__name__}")
    checked = require_strided(tensor, name=name, allow_neg_conj=allow_neg_conj)
    check_tensor(
        checked,
        name=name,
        device=device,
        dtypes=dtypes,
        shape=shape,
        allow_neg_conj=allow_neg_conj,
    )
    return checked


def _validate_scalars_and_geometry(  # noqa: PLR0913 - scalar and head-geometry validation
    *,
    num_k_heads: int,
    head_k_dim: int,
    num_v_heads: int | None,
    head_v_dim: int | None,
    num_steps: int,
    use_qk_l2norm: bool,
    allow_neg_eigval: bool,
    commit: bool,
    update_pending: bool,
    scale: float | None,
    l2norm_eps: float | None,
    decay_lower_bound: float | None,
    workspace_bytes: int | None,
) -> _ScalarConfig:
    h_k = require_int_in_range(num_k_heads, name="num_k_heads", minimum=1)
    d_k = require_int_in_range(head_k_dim, name="head_k_dim", minimum=1)
    h_v = (
        h_k
        if num_v_heads is None
        else require_int_in_range(num_v_heads, name="num_v_heads", minimum=1)
    )
    d_v = (
        d_k
        if head_v_dim is None
        else require_int_in_range(head_v_dim, name="head_v_dim", minimum=1)
    )
    n_h = require_int_in_range(num_steps, name="num_steps", minimum=1)
    if h_v % h_k != 0:
        raise ValueError(f"num_v_heads ({h_v}) must be divisible by num_k_heads ({h_k})")
    if d_k > GDN_RECURRENT_MAX_DK:
        raise ValueError(
            f"projected_gated_delta_net requires 1 <= head_k_dim <= {GDN_RECURRENT_MAX_DK}, "
            f"got head_k_dim={d_k}"
        )
    resolved_scale, resolved_eps = validate_gdn_scalar_flags(
        use_qk_l2norm,
        commit,
        update_pending,
        allow_neg_eigval,
        scale,
        l2norm_eps,
        operator="projected_gated_delta_net",
    )
    return _ScalarConfig(
        h_k=h_k,
        d_k=d_k,
        h_v=h_v,
        d_v=d_v,
        n_h=n_h,
        scale=d_k**-0.5 if resolved_scale is None else resolved_scale,
        l2norm_eps=resolved_eps,
        decay_lower_bound=validate_decay_lower_bound(
            decay_lower_bound, operator="projected_gated_delta_net"
        ),
        workspace_bytes=validate_workspace_bytes(
            workspace_bytes, operator="projected_gated_delta_net"
        ),
    )


def _parse_primary_input(input: torch.Tensor | PreparedActivation) -> _PrimaryInput:  # noqa: A002
    if isinstance(input, PreparedActivation):
        if (
            len(input.leading_shape) != 2
            or input.logical_dtype not in SUPPORTED_DTYPES
            or input.data.layout is not torch.strided
        ):
            raise ValueError(
                "projected_gated_delta_net PreparedActivation input must be 3-D [B, S, H] "
                "with float16, bfloat16, or float32 logical_dtype"
            )
        batch, seq_len = input.leading_shape
        primary = _PrimaryInput(
            input,
            input.data,
            batch,
            seq_len,
            input.in_features,
            input.data.device,
            input.logical_dtype,
        )
    else:
        if (
            not isinstance(input, torch.Tensor)
            or isinstance(input, QuantizedWeight)
            or input.ndim != 3
            or input.layout is not torch.strided
            or input.dtype not in SUPPORTED_DTYPES
        ):
            raise ValueError(
                "projected_gated_delta_net input must be a 3-D strided float16/bfloat16/float32 "
                "tensor [B, S, H] or PreparedActivation"
            )
        primary = _PrimaryInput(
            None, input, input.shape[0], input.shape[1], input.shape[2], input.device, input.dtype
        )
    if isinstance(primary.in_features, int) and primary.in_features < 1:
        raise ValueError("projected_gated_delta_net input feature width must be positive")
    require_supported_recurrent_device(primary.device, operator="projected_gated_delta_net")
    return primary


def _validate_weight_pair(
    weight: object,
    bias: torch.Tensor | None,
    *,
    name: str,
    expected_in: _Dim,
    expected_out: int | None,
    expected_dtype: torch.dtype,
    device: torch.device,
) -> tuple[torch.Tensor, _Dim]:
    validated_w = validate_supported_weight(weight)
    if not isinstance(validated_w, QuantizedWeight) and validated_w.layout is not torch.strided:
        raise ValueError(f"projected_gated_delta_net {name}_weight must use strided layout")
    if validated_w.device != device:
        raise ValueError(
            f"projected_gated_delta_net {name}_weight must be on {device}, got {validated_w.device}"
        )
    if validated_w.dtype is not expected_dtype:
        raise ValueError(
            f"projected_gated_delta_net {name}_weight dtype ({validated_w.dtype}) must match "
            f"input dtype ({expected_dtype})"
        )
    if validated_w.shape[1] != expected_in:
        raise ValueError(
            f"projected_gated_delta_net {name}_weight in_features ({validated_w.shape[1]}) "
            f"must match expected ({expected_in})"
        )
    out_features: _Dim = validated_w.shape[0]
    check_ge_sym(
        out_features,
        1,
        sym_msg=f"projected_gated_delta_net {name}_weight out_features must be >= 1",
    )
    if expected_out is not None and out_features != expected_out:
        raise ValueError(
            f"projected_gated_delta_net {name}_weight out_features ({out_features}) "
            f"must match expected ({expected_out})"
        )
    if bias is not None:
        _check_unquantized_tensor(
            bias,
            name=f"{name}_bias",
            device=device,
            dtypes=SUPPORTED_DTYPES,
            shape=(out_features,),
            allow_neg_conj=True,
        )
    validate_weight_contract(device, validated_w, bias, weight_dtype=expected_dtype)
    return validated_w, out_features


def _check_optional_weight_pairing(
    raw: ProjectedGdnWeights,
    cfg: _ScalarConfig,
    *,
    a_log: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
) -> None:
    if raw.z is None and raw.z_bias is not None:
        raise ValueError("z_bias requires z_weight to be provided")
    if raw.a is None:
        if raw.a_bias is not None:
            raise ValueError("a_bias requires a_weight to be provided")
        if a_log is not None:
            raise ValueError("a_log requires a_weight to be provided")
        if dt_bias is not None:
            raise ValueError("dt_bias requires a_weight and a_log to be provided")
        if cfg.decay_lower_bound is not None:
            raise ValueError("decay_lower_bound requires a_weight and a_log to be provided")
    elif a_log is None:
        raise ValueError("a_weight requires a_log to be provided")


def _validate_weights(
    primary: _PrimaryInput,
    cfg: _ScalarConfig,
    raw: ProjectedGdnWeights,
    *,
    a_log: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
) -> tuple[ProjectedGdnWeights, _Dim]:
    qkv_dim = (1 + cfg.n_h) * cfg.h_k * cfg.d_k + cfg.n_h * cfg.h_v * cfg.d_v
    v_dim = cfg.h_v * cfg.d_v
    _check_optional_weight_pairing(raw, cfg, a_log=a_log, dt_bias=dt_bias)

    validated: dict[str, torch.Tensor | None] = {}
    out_features: _Dim = 0
    for name, w, b, exp_in, exp_out in (
        ("qkv", raw.qkv, raw.qkv_bias, primary.in_features, qkv_dim),
        ("b", raw.b, raw.b_bias, primary.in_features, cfg.n_h * cfg.h_v),
        ("o", raw.o, raw.o_bias, v_dim, None),
        ("z", raw.z, raw.z_bias, primary.in_features, v_dim),
        ("a", raw.a, raw.a_bias, primary.in_features, cfg.h_v),
    ):
        if w is None:
            validated[name] = None
            continue
        vw, w_out = _validate_weight_pair(
            w,
            b,
            name=name,
            expected_in=exp_in,
            expected_out=exp_out,
            expected_dtype=primary.dtype,
            device=primary.device,
        )
        validated[name] = vw
        if name == "o":
            out_features = w_out

    if validated["a"] is not None:
        validate_gdn_softplus(a_log, dt_bias, has_g=True, h_v=cfg.h_v, device=primary.device)

    v_qkv, v_b, v_o = validated["qkv"], validated["b"], validated["o"]
    assert v_qkv is not None
    assert v_b is not None
    assert v_o is not None
    if primary.prepared is not None:
        for w in (v_qkv, validated["z"], validated["a"], v_b):
            if w is not None:
                validate_prepared_compatibility(primary.prepared, w)

    return (
        ProjectedGdnWeights(
            qkv=v_qkv,
            qkv_bias=raw.qkv_bias,
            z=validated["z"],
            z_bias=raw.z_bias,
            a=validated["a"],
            a_bias=raw.a_bias,
            b=v_b,
            b_bias=raw.b_bias,
            o=v_o,
            o_bias=raw.o_bias,
        ),
        out_features,
    )


def _validate_out_norm(
    out_norm: Norm | None,
    primary: _PrimaryInput,
    cfg: _ScalarConfig,
    *,
    has_z_weight: bool,
    out_gate_type: str,
    out_norm_before_gate: bool,
) -> tuple[Norm | None, NormGateType]:
    if out_gate_type not in _VALID_GATE_TYPES:
        raise ValueError(
            f"out_gate_type must be one of {sorted(_VALID_GATE_TYPES)}, got {out_gate_type!r}"
        )
    check_bool(out_norm_before_gate, "out_norm_before_gate")
    if not has_z_weight:
        if out_gate_type != "silu" or not out_norm_before_gate:
            raise ValueError(
                "out_gate_type and out_norm_before_gate require z_weight to be provided "
                "(for precomputed gates, configure out_norm.gated(...))"
            )
    elif out_norm is None and not out_norm_before_gate:
        raise ValueError("out_norm_before_gate=False requires out_norm to be provided")

    resolved_gate_type: NormGateType = "silu" if out_gate_type == "silu" else "sigmoid"
    if out_norm is None:
        return None, resolved_gate_type

    resolved = validate_norm_instance(
        out_norm,
        operator="projected_gated_delta_net",
        arg_name="out_norm",
        allowed_names=("rms",),
        allow_gate=True,
        allow_modulation=False,
    )
    if has_z_weight and resolved._gate is not None:
        raise ValueError("Cannot combine z_weight with a pre-gated out_norm")
    norm_dtypes = (
        (torch.float32,) if primary.dtype is torch.float32 else (primary.dtype, torch.float32)
    )
    if resolved._weight is not None:
        w = _check_unquantized_tensor(
            resolved._weight, name="out_norm.weight", device=primary.device, dtypes=norm_dtypes
        )
        if tuple(w.shape) not in ((cfg.d_v,), (cfg.h_v, cfg.d_v)):
            raise ValueError(
                f"out_norm.weight must have shape [{cfg.d_v}] or [{cfg.h_v}, {cfg.d_v}], "
                f"got {tuple(w.shape)}"
            )
    if resolved._gate is not None:
        _check_unquantized_tensor(
            resolved._gate,
            name="out_norm.gate",
            device=primary.device,
            dtypes=norm_dtypes,
            shape=(primary.batch, primary.seq_len, cfg.h_v, cfg.d_v),
        )
    return resolved, resolved_gate_type


def _validate_residual_and_out(
    *,
    device: torch.device,
    dtype: torch.dtype,
    out_shape: tuple[_Dim, _Dim, _Dim],
    residual: torch.Tensor | None,
    residual_gate: torch.Tensor | None,
    residual_gate_indices: torch.Tensor | None,
    python_indexing: bool,
    out: torch.Tensor | None,
) -> None:
    check_bool(python_indexing, "python_indexing")
    if residual is None:
        if residual_gate is not None or residual_gate_indices is not None:
            raise ValueError("residual_gate and residual_gate_indices require residual")
    else:
        _check_unquantized_tensor(
            residual,
            name="residual",
            device=device,
            dtypes=(dtype,),
            shape=out_shape,
            allow_neg_conj=True,
        )
        validate_optional_residual_gate(
            residual_gate,
            residual_gate_indices,
            device=device,
            dtype=dtype,
            out_shape=out_shape,
            allowed_dtypes=SUPPORTED_DTYPES,
            operator="projected_gated_delta_net",
        )
    if out is not None:
        _check_unquantized_tensor(out, name="out", device=device, dtypes=(dtype,), shape=out_shape)
        if not torch.compiler.is_compiling():
            check_tensor_mutability(out, name="out")
            check_nonoverlapping_strides(out, name="out")


def _validate_state_and_conv(
    primary: _PrimaryInput,
    cfg: _ScalarConfig,
    st: ProjectedGdnState,
    conv_raw: tuple[
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        int,
        str | None,
    ],
    *,
    has_g: bool,
) -> tuple[ProjectedGdnConv, bool, bool]:
    conv_weight, conv_bias, conv_state, conv_state_pos, conv_dilation, conv_activation = conv_raw
    dims = (primary.batch, cfg.h_k, cfg.d_k, cfg.h_v, cfg.d_v, cfg.n_h)
    validate_gdn_pending(
        st.pending_key,
        st.pending_value,
        st.pending_g,
        st.pending_beta,
        st.pending_len,
        has_g=has_g,
        dims=dims,
        is_5d=cfg.n_h > 1,
        seq_len=primary.seq_len,
        update_pending=st.update_pending,
        dtype=primary.dtype,
        device=primary.device,
    )
    if st.state_indices is not None:
        if st.state is None and conv_state is None:
            raise ValueError("state_indices requires state or conv_state to be provided")
        _check_unquantized_tensor(
            st.state_indices,
            name="state_indices",
            device=primary.device,
            dtypes=(torch.int32,),
            shape=(primary.batch,),
        )
    will_mutate_state = st.state is not None and (st.commit or st.pending_key is not None)
    if st.state is not None:
        validate_gdn_state(
            st.state,
            batch=primary.batch,
            h_v=cfg.h_v,
            d_k=cfg.d_k,
            d_v=cfg.d_v,
            device=primary.device,
            state_indices=st.state_indices,
            will_mutate=will_mutate_state,
        )
        if will_mutate_state:
            check_tensor_mutability(st.state, name="state")
    conv_weight_2d, will_mutate_conv = validate_gdn_conv(
        conv_weight,
        conv_bias,
        conv_state,
        conv_state_pos,
        conv_dilation,
        conv_activation,
        dims=dims,
        seq_len=primary.seq_len,
        dtype=primary.dtype,
        device=primary.device,
        state_indices=st.state_indices,
        commit=st.commit,
        update_pending=st.update_pending,
        operator="projected_gated_delta_net",
    )
    if conv_state is not None and will_mutate_conv:
        check_tensor_mutability(conv_state, name="conv_state")
    if st.update_pending:
        for pname, pt in (
            ("pending_key", st.pending_key),
            ("pending_value", st.pending_value),
            ("pending_g", st.pending_g),
            ("pending_beta", st.pending_beta),
        ):
            if pt is not None:
                check_tensor_mutability(pt, name=pname)
    conv_act: Literal["silu"] | None = None if conv_activation is None else "silu"
    return (
        ProjectedGdnConv(
            conv_weight_2d, conv_bias, conv_state, conv_state_pos, conv_dilation, conv_act
        ),
        will_mutate_state,
        will_mutate_conv,
    )


def _check_disjoint_target(target: torch.Tensor, target_name: str, others: _NamedTensors) -> None:
    for rname, rt in others:
        if rt is not None and _may_overlap(target, rt):
            raise ValueError(f"{rname} must not overlap {target_name} in storage")


def _check_overlaps_and_out_aliasing(
    *,
    ref_tensor: torch.Tensor,
    read_named: _NamedTensors,
    pending_named: _NamedTensors,
    state: torch.Tensor | None,
    conv_state: torch.Tensor | None,
    residual: torch.Tensor | None,
    out: torch.Tensor | None,
    will_mutate_state: bool,
    will_mutate_conv: bool,
    update_pending: bool,
) -> bool:
    if not torch.compiler.is_compiling():
        if state is not None and will_mutate_state:
            _check_disjoint_target(
                state,
                "state",
                (*read_named, *pending_named, ("conv_state", conv_state), ("out", out)),
            )
        if conv_state is not None and will_mutate_conv:
            _check_disjoint_target(
                conv_state,
                "conv_state",
                (*read_named, *pending_named, ("state", state), ("out", out)),
            )
        if update_pending:
            base_others = (*read_named, ("state", state), ("conv_state", conv_state), ("out", out))
            for idx, (pname, pt) in enumerate(pending_named):
                if pt is not None:
                    _check_disjoint_target(pt, pname, (*base_others, *pending_named[idx + 1 :]))
    if out is None:
        return False
    non_primary = (
        *(rt for rname, rt in (*read_named, *pending_named) if rname not in ("input", "residual")),
        state,
        conv_state,
    )
    separate_residual = residual is not None and not is_aligned_inplace_pair(out, residual)
    return (
        any(rt is not None and _may_overlap(out, rt) for rt in non_primary)
        or (
            _may_overlap(out, ref_tensor)
            and (separate_residual or not is_aligned_inplace_pair(out, ref_tensor))
        )
        or (
            residual is not None
            and _may_overlap(out, residual)
            and not is_aligned_inplace_pair(out, residual)
        )
    )


def validate_projected_gated_delta_net(  # noqa: PLR0913 - mirrors public API
    input: torch.Tensor | PreparedActivation,  # noqa: A002 - match linear/ffn terminology
    qkv_weight: torch.Tensor,
    b_weight: torch.Tensor,
    o_weight: torch.Tensor,
    *,
    num_k_heads: int,
    head_k_dim: int,
    num_v_heads: int | None = None,
    head_v_dim: int | None = None,
    num_steps: int = 1,
    z_weight: torch.Tensor | None = None,
    a_weight: torch.Tensor | None = None,
    qkv_bias: torch.Tensor | None = None,
    z_bias: torch.Tensor | None = None,
    a_bias: torch.Tensor | None = None,
    b_bias: torch.Tensor | None = None,
    o_bias: torch.Tensor | None = None,
    input_norm: Norm | None = None,
    input_mask: torch.Tensor | None = None,
    conv_weight: torch.Tensor | None = None,
    conv_bias: torch.Tensor | None = None,
    conv_state: torch.Tensor | None = None,
    conv_state_pos: torch.Tensor | None = None,
    conv_dilation: int = 1,
    conv_activation: Literal["silu"] | None = "silu",
    a_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    decay_lower_bound: float | None = None,
    allow_neg_eigval: bool = False,
    scale: float | None = None,
    use_qk_l2norm: bool = True,
    l2norm_eps: float | None = None,
    out_norm: Norm | None = None,
    out_gate_type: NormGateType = "silu",
    out_norm_before_gate: bool = True,
    state: torch.Tensor | None = None,
    state_indices: torch.Tensor | None = None,
    pending_key: torch.Tensor | None = None,
    pending_value: torch.Tensor | None = None,
    pending_g: torch.Tensor | None = None,
    pending_beta: torch.Tensor | None = None,
    pending_len: torch.Tensor | None = None,
    commit: bool = True,
    update_pending: bool = False,
    residual: torch.Tensor | None = None,
    residual_gate: torch.Tensor | None = None,
    residual_gate_indices: torch.Tensor | None = None,
    python_indexing: bool = True,
    out: torch.Tensor | None = None,
    workspace_bytes: int | None = None,
) -> ProjectedGdnPlan:
    """Validate all operands and return an immutable execution plan before any mutation."""
    cfg = _validate_scalars_and_geometry(
        num_k_heads=num_k_heads,
        head_k_dim=head_k_dim,
        num_v_heads=num_v_heads,
        head_v_dim=head_v_dim,
        num_steps=num_steps,
        use_qk_l2norm=use_qk_l2norm,
        allow_neg_eigval=allow_neg_eigval,
        commit=commit,
        update_pending=update_pending,
        scale=scale,
        l2norm_eps=l2norm_eps,
        decay_lower_bound=decay_lower_bound,
        workspace_bytes=workspace_bytes,
    )
    primary = _parse_primary_input(input)
    pending_named: _NamedTensors = (
        ("pending_key", pending_key),
        ("pending_value", pending_value),
        ("pending_g", pending_g),
        ("pending_beta", pending_beta),
    )
    for name, t in (
        ("a_log", a_log),
        ("dt_bias", dt_bias),
        ("conv_weight", conv_weight),
        ("conv_bias", conv_bias),
        ("conv_state", conv_state),
        ("conv_state_pos", conv_state_pos),
        ("state", state),
        ("state_indices", state_indices),
        ("pending_len", pending_len),
        *pending_named,
    ):
        if isinstance(t, QuantizedWeight):
            raise TypeError(f"{name} must be an unquantized torch.Tensor, got {type(t).__name__}")

    weights, out_features = _validate_weights(
        primary,
        cfg,
        ProjectedGdnWeights(
            qkv_weight,
            qkv_bias,
            z_weight,
            z_bias,
            a_weight,
            a_bias,
            b_weight,
            b_bias,
            o_weight,
            o_bias,
        ),
        a_log=a_log,
        dt_bias=dt_bias,
    )
    resolved_in_norm, in_norm_grouped = validate_grouped_input_norm(
        input_norm,
        primary.ref_tensor,
        in_features=primary.in_features,
        dtype=primary.dtype,
        has_prepared=primary.prepared is not None,
        operator="projected_gated_delta_net",
        arg_name="input_norm",
    )
    if input_mask is not None:
        if primary.prepared is not None:
            raise ValueError("Cannot combine PreparedActivation input with input_mask")
        mask_t = _check_unquantized_tensor(
            input_mask,
            name="input_mask",
            device=primary.device,
            dtypes=_VALID_MASK_DTYPES,
            allow_neg_conj=True,
        )
        if tuple(mask_t.shape) not in (
            (primary.batch, primary.seq_len),
            (primary.batch, primary.seq_len, 1),
        ):
            raise ValueError(
                f"input_mask must have shape [{primary.batch}, {primary.seq_len}] or "
                f"[{primary.batch}, {primary.seq_len}, 1], got {tuple(mask_t.shape)}"
            )

    resolved_out_norm, resolved_gate_type = _validate_out_norm(
        out_norm,
        primary,
        cfg,
        has_z_weight=weights.z is not None,
        out_gate_type=out_gate_type,
        out_norm_before_gate=out_norm_before_gate,
    )
    state_spec = ProjectedGdnState(
        state,
        state_indices,
        pending_key,
        pending_value,
        pending_g,
        pending_beta,
        pending_len,
        commit,
        update_pending,
    )
    conv_spec, will_mutate_state, will_mutate_conv = _validate_state_and_conv(
        primary,
        cfg,
        state_spec,
        (conv_weight, conv_bias, conv_state, conv_state_pos, conv_dilation, conv_activation),
        has_g=weights.a is not None,
    )
    _validate_residual_and_out(
        device=primary.device,
        dtype=primary.dtype,
        out_shape=(primary.batch, primary.seq_len, out_features),
        residual=residual,
        residual_gate=residual_gate,
        residual_gate_indices=residual_gate_indices,
        python_indexing=python_indexing,
        out=out,
    )

    read_named: _NamedTensors = (
        ("input", primary.ref_tensor),
        ("input_scale", None if primary.prepared is None else primary.prepared.scale),
        ("qkv_weight", weights.qkv),
        ("z_weight", weights.z),
        ("a_weight", weights.a),
        ("b_weight", weights.b),
        ("o_weight", weights.o),
        ("qkv_bias", qkv_bias),
        ("z_bias", z_bias),
        ("a_bias", a_bias),
        ("b_bias", b_bias),
        ("o_bias", o_bias),
        *(
            ()
            if resolved_in_norm is None
            else tuple(resolved_in_norm._iter_tensors(prefix="input_norm.", include_indices=True))
        ),
        ("input_mask", input_mask),
        ("conv_weight", conv_weight),
        ("conv_bias", conv_bias),
        ("conv_state_pos", conv_state_pos),
        ("a_log", a_log),
        ("dt_bias", dt_bias),
        *(
            ()
            if resolved_out_norm is None
            else tuple(resolved_out_norm._iter_tensors(prefix="out_norm.", include_indices=True))
        ),
        ("state_indices", state_indices),
        ("pending_len", pending_len),
        ("residual", residual),
        ("residual_gate", residual_gate),
        ("residual_gate_indices", residual_gate_indices),
    )
    all_tensors = tuple(
        leaf
        for _, t in (
            *read_named,
            *pending_named,
            ("state", state),
            ("conv_state", conv_state),
            ("out", out),
        )
        if t is not None
        for leaf in _leaf_tensors(t)
    )
    reject_autograd(*all_tensors, operator="projected_gated_delta_net")

    out_aliases_operand = _check_overlaps_and_out_aliasing(
        ref_tensor=primary.ref_tensor,
        read_named=read_named,
        pending_named=pending_named,
        state=state,
        conv_state=conv_state,
        residual=residual,
        out=out,
        will_mutate_state=will_mutate_state,
        will_mutate_conv=will_mutate_conv,
        update_pending=update_pending,
    )

    is_compiling = torch.compiler.is_compiling()
    is_meta_or_fake = primary.device.type == "meta" or (
        not is_compiling and in_fake_mode(all_tensors)
    )
    if not is_meta_or_fake and not is_compiling:
        require_supported_recurrent_target(primary.device, operator="projected_gated_delta_net")

    return ProjectedGdnPlan(
        source=input,
        prepared=primary.prepared,
        batch=primary.batch,
        seq_len=primary.seq_len,
        in_features=primary.in_features,
        out_features=out_features,
        device=primary.device,
        dtype=primary.dtype,
        is_meta_or_fake=is_meta_or_fake,
        num_k_heads=cfg.h_k,
        head_k_dim=cfg.d_k,
        num_v_heads=cfg.h_v,
        head_v_dim=cfg.d_v,
        num_steps=cfg.n_h,
        weights=weights,
        input_norm=resolved_in_norm,
        input_norm_grouped_in_row=in_norm_grouped,
        input_mask=input_mask,
        conv=conv_spec,
        a_log=a_log,
        dt_bias=dt_bias,
        decay_lower_bound=cfg.decay_lower_bound,
        allow_neg_eigval=allow_neg_eigval,
        scale=cfg.scale,
        use_qk_l2norm=use_qk_l2norm,
        l2norm_eps=cfg.l2norm_eps,
        out_norm=resolved_out_norm,
        out_gate_type=resolved_gate_type,
        out_norm_before_gate=out_norm_before_gate,
        state=state_spec,
        residual=ProjectedGdnResidual(
            residual,
            residual_gate,
            residual_gate_indices,
            python_indexing,
            out,
            out_aliases_operand,
        ),
        workspace_bytes=cfg.workspace_bytes,
    )


__all__ = [
    "ProjectedGdnConv",
    "ProjectedGdnPlan",
    "ProjectedGdnResidual",
    "ProjectedGdnState",
    "ProjectedGdnWeights",
    "validate_projected_gated_delta_net",
]
