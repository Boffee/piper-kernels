"""Pure-Python metadata, shape, scalar, and aliasing validation for Hyper-Connections ops."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

from piper_kernels._rms_norm.validation import (
    Norm,
    validate_norm_instance,
    validate_rms_norm_residual,
    validate_rms_norm_weight,
)
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._validation import (
    check_tensor_mutability,
    is_fake_tensor,
    reject_autograd,
    require_strided,
    tensors_may_overlap,
    validate_finite_float,
    validate_nonnegative_int,
    validate_positive_finite_float,
)
from piper_kernels.weights._convrot.int8.tensor import ConvRotInt8Tensor
from piper_kernels.weights._convrot.int8.validation import (
    validate_storage as validate_convrot_int8_storage,
)
from piper_kernels.weights._convrot.validation import validate_activation_scale
from piper_kernels.weights._dispatch import QuantizedWeight
from piper_kernels.weights._storage import require_untransposed

type ResidualScaleMode = Literal["identity", "hc_sigmoid"]
type SinkhornMode = Literal["softmax_row_col", "softmax_col_row"]
type StreamResMode = Literal["identity", "diag", "full"]

SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_VALID_RESIDUAL_SCALE_MODES = frozenset({"identity", "hc_sigmoid"})
_VALID_SINKHORN_MODES = frozenset({"softmax_row_col", "softmax_col_row"})


@dataclass(frozen=True, slots=True)
class HcPrologue:
    """Validated optional residual-combine + RMSNorm prologue for :func:`hc_prepare`."""

    residual: torch.Tensor | None
    residual_scale: torch.Tensor | None
    residual_scale_mode: ResidualScaleMode
    norm: Norm | None

    def tensors(self) -> tuple[torch.Tensor, ...]:
        """Return non-``None`` prologue tensor operands."""
        norm_weight = None if self.norm is None else self.norm._weight
        return tuple(t for t in (self.residual, self.residual_scale, norm_weight) if t is not None)

    def stream_source(self, x: torch.Tensor) -> torch.Tensor:
        """Return the tensor carrying the ``[..., G, H]`` multi-stream shape."""
        if self.residual is not None and self.residual_scale is not None:
            return self.residual
        return x

    def resolve_neg_conj(self) -> HcPrologue:
        """Resolve lazy neg/conj views on read-only prologue tensors for ``torch.compile``."""

        def _resolve(t: torch.Tensor | None) -> torch.Tensor | None:
            return None if t is None else torch.resolve_neg(torch.resolve_conj(t))

        resolved_norm = (
            self.norm
            if (self.norm is None or self.norm._weight is None)
            else Norm.rms(
                _resolve(self.norm._weight),
                eps=self.norm._eps_opt,
                weight_offset=self.norm._weight_offset_opt,
            )
        )
        return HcPrologue(
            residual=self.residual,
            residual_scale=_resolve(self.residual_scale),
            residual_scale_mode=self.residual_scale_mode,
            norm=resolved_norm,
        )


@dataclass(frozen=True, slots=True)
class HcPrepareSpec:
    """Validated prologue, down-projection scale, and activation config for :func:`hc_prepare`."""

    use_silu: bool
    down_scale: float | None
    prologue: HcPrologue | None


@dataclass(frozen=True, slots=True)
class StreamStepSpec:
    """Validated residual mode, static-weight flags, and norm specs for :func:`stream_step`."""

    res_mode: StreamResMode
    h_res_is_static: bool
    h_post_is_static: bool
    h_pre_is_static: bool
    h_pre_aux_is_static: bool
    norm: Norm | None
    norm_aux: Norm | None


def _require_positive_dim(dim: int | torch.SymInt, *, name: str, op: str) -> None:
    if isinstance(dim, torch.SymInt):
        torch._check(dim >= 1, lambda: f"{op} requires {name} >= 1")
    elif dim < 1:
        raise ValueError(f"{op} requires {name} >= 1, got {dim}")


def _validate_stream_tensor(
    x: torch.Tensor, *, op: str, name: str = "x"
) -> tuple[int | torch.SymInt, int | torch.SymInt]:
    require_strided(x, name=name, allow_neg_conj=True)
    if x.ndim < 2:
        raise ValueError(
            f"{name} must have shape [..., num_streams, hidden_dim] with ndim >= 2, "
            f"got {tuple(x.shape)}"
        )
    if x.dtype not in SUPPORTED_DTYPES:
        raise ValueError(f"{name} dtype must be float16, bfloat16, or float32, got {x.dtype}")
    num_streams, hidden_dim = x.shape[-2], x.shape[-1]
    _require_positive_dim(num_streams, name="num_streams", op=op)
    _require_positive_dim(hidden_dim, name="hidden_dim", op=op)
    return num_streams, hidden_dim


def _validate_matching_tensor(
    tensor: torch.Tensor | None,
    *,
    name: str,
    device: torch.device,
    dtype: torch.dtype,
    valid_shapes: tuple[tuple[int | torch.SymInt, ...], ...],
    ref_name: str = "x",
) -> None:
    if tensor is None:
        return
    require_strided(tensor, name=name, allow_neg_conj=True)
    if tensor.device != device:
        raise ValueError(f"{name} must be on {device}, got {tensor.device}")
    if tensor.dtype not in (dtype, torch.float32):
        raise ValueError(
            f"{name} dtype must match {ref_name} ({dtype}) or float32, got {tensor.dtype}"
        )
    if tuple(tensor.shape) not in valid_shapes:
        expected = " or ".join(str(s) for s in valid_shapes)
        raise ValueError(f"{name} shape {tuple(tensor.shape)} must match {expected}")


def _validate_1d_rms_norm(
    norm: Norm | None,
    *,
    operator: str,
    arg_name: str,
    device: torch.device,
    dtype: torch.dtype,
    hidden_dim: int | torch.SymInt,
) -> Norm | None:
    if norm is None:
        return None
    resolved = validate_norm_instance(
        norm, operator=f"{operator} {arg_name}", allowed_names=("rms",), allow_gate=False
    )
    weight = resolved._weight
    if weight is not None:
        if isinstance(weight, QuantizedWeight):
            raise TypeError(
                f"{arg_name}.weight must be an unquantized torch.Tensor, "
                f"got {type(weight).__name__}"
            )
        require_strided(weight, name=f"{arg_name}.weight", allow_neg_conj=True)
        if weight.device != device:
            raise ValueError(f"{arg_name}.weight must be on {device}, got {weight.device}")
        if weight.dtype not in (dtype, torch.float32):
            raise ValueError(
                f"{arg_name}.weight dtype must match streams ({dtype}) or float32, "
                f"got {weight.dtype}"
            )
        if weight.ndim != 1 or weight.shape[0] != hidden_dim:
            raise ValueError(
                f"{arg_name}.weight must have shape [{hidden_dim}], got {tuple(weight.shape)}"
            )
    return resolved


def _has_internal_stride_overlap(tensor: torch.Tensor) -> bool:
    if (
        torch.compiler.is_compiling()
        or tensor.device.type == "meta"
        or is_fake_tensor(tensor)
        or tensor.numel() <= 1
    ):
        return False
    if any(isinstance(s, torch.SymInt) for s in tensor.shape) or any(
        isinstance(st, torch.SymInt) for st in tensor.stride()
    ):
        return False
    dims = [(int(st), int(s)) for s, st in zip(tensor.shape, tensor.stride(), strict=True) if s > 1]
    if any(st <= 0 for st, _ in dims):
        return True
    dims.sort(key=lambda item: item[0])
    max_reach = 0
    for st, size in dims:
        if st <= max_reach:
            return True
        max_reach += (size - 1) * st
    return False


def _is_identical_view(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a is b:
        return True
    if (
        torch.compiler.is_compiling()
        or a.device.type == "meta"
        or is_fake_tensor(a)
        or is_fake_tensor(b)
    ):
        return False
    if a.device != b.device or a.dtype is not b.dtype or tuple(a.shape) != tuple(b.shape):
        return False
    if any(
        sa != sb for dim, sa, sb in zip(a.shape, a.stride(), b.stride(), strict=True) if dim > 1
    ):
        return False
    return bool(
        a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()
        and a.storage_offset() == b.storage_offset()
    )


def _validate_hc_prologue_residual(
    x: torch.Tensor,
    residual: torch.Tensor,
    *,
    allow_broadcast_group: bool,
) -> None:
    if not allow_broadcast_group:
        validate_rms_norm_residual(residual, x=x)
        return
    require_strided(residual, name="residual", allow_neg_conj=False)
    if residual.device != x.device:
        raise ValueError(f"residual must be on {x.device}, got {residual.device}")
    if residual.dtype is not x.dtype:
        raise ValueError(f"residual dtype must match x ({x.dtype}), got {residual.dtype}")
    if residual.ndim < 2 or tuple(x.shape) != (*residual.shape[:-2], residual.shape[-1]):
        raise ValueError(
            "residual_scale requires residual shape [..., num_groups, hidden_dim] matching "
            f"x shape [..., hidden_dim], got residual {tuple(residual.shape)} and "
            f"x {tuple(x.shape)}"
        )
    validate_rms_norm_residual(residual, x=residual)


def _validate_hc_prologue(
    x: torch.Tensor,
    *,
    residual: torch.Tensor | None,
    residual_scale: torch.Tensor | None,
    residual_scale_mode: str,
    norm: Norm | None,
) -> HcPrologue:
    require_strided(x, name="x", allow_neg_conj=True)
    if x.ndim < 1:
        raise ValueError(f"x must have at least 1 dimension, got shape {tuple(x.shape)}")
    if x.dtype not in SUPPORTED_DTYPES:
        raise ValueError(f"x dtype must be float16, bfloat16, or float32, got {x.dtype}")

    if residual is not None:
        _validate_hc_prologue_residual(
            x, residual, allow_broadcast_group=residual_scale is not None
        )
    if residual_scale_mode not in _VALID_RESIDUAL_SCALE_MODES:
        raise ValueError(
            f"residual_scale_mode must be one of {sorted(_VALID_RESIDUAL_SCALE_MODES)}, "
            f"got {residual_scale_mode!r}"
        )
    if residual_scale is None:
        if residual_scale_mode != "identity":
            raise ValueError("residual_scale_mode requires residual_scale to be provided")
    else:
        if residual is None:
            raise ValueError("residual_scale requires residual to be provided")
        _validate_matching_tensor(
            residual_scale,
            name="residual_scale",
            device=x.device,
            dtype=x.dtype,
            valid_shapes=(tuple(residual.shape[:-1]),),
        )

    norm_target = residual if (residual is not None and residual_scale is not None) else x
    norm_weight = None if norm is None else norm._weight
    validate_rms_norm_weight(
        norm_weight,
        norm_target=norm_target,
        device=x.device,
        dtype=x.dtype,
        resolved_offset=0.0 if norm is None else norm._weight_offset_value,
    )

    if residual is not None:
        reject_autograd(
            x,
            norm_weight,
            residual,
            residual_scale,
            operator="hc_prepare with residual",
        )
    resolved_mode: ResidualScaleMode = (
        "hc_sigmoid" if residual_scale_mode == "hc_sigmoid" else "identity"
    )
    return HcPrologue(
        residual=residual,
        residual_scale=residual_scale,
        residual_scale_mode=resolved_mode,
        norm=norm,
    )


def validate_hc_gate_mix(gate: torch.Tensor, x: torch.Tensor) -> None:
    """Validate metadata for :func:`hc_gate_mix`."""
    require_strided(x, name="x", allow_neg_conj=True)
    require_strided(gate, name="gate", allow_neg_conj=True)
    if x.ndim < 2:
        raise ValueError(
            f"x must have shape [..., num_groups, hidden_dim] with ndim >= 2, got {tuple(x.shape)}"
        )
    if x.dtype not in SUPPORTED_DTYPES:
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


def _validate_convrot_int8_hc_weight(
    weight: ConvRotInt8Tensor,
    *,
    name: str,
    device: torch.device,
    dtype: torch.dtype,
    expected_shape: tuple[int | torch.SymInt, int | torch.SymInt],
) -> None:
    require_untransposed(weight, f"hc_prepare {name}")
    validate_convrot_int8_storage(weight.qdata, weight.scale, weight.group_size, weight.dtype)
    if weight.ndim != 2:
        raise ValueError(
            f"hc_prepare {name} must be a 2-D ConvRotInt8Tensor, got shape {tuple(weight.shape)}"
        )
    if weight.device != device:
        raise ValueError(f"{name} must be on {device}, got {weight.device}")
    validate_activation_scale(
        weight.act_per_tensor_scale, device, prefix=f"hc_prepare {name} ConvRot INT8"
    )
    if weight.dtype is not dtype:
        raise ValueError(
            f"{name} logical dtype must match x ({dtype}) for ConvRotInt8Tensor, got {weight.dtype}"
        )
    if tuple(weight.shape) != expected_shape:
        raise ValueError(f"{name} shape {tuple(weight.shape)} must match {expected_shape}")


def _validate_hc_prepare_quantized_weights(
    x: torch.Tensor,
    down_weight: torch.Tensor,
    up_weight: torch.Tensor,
    *,
    down_bias: torch.Tensor | None,
    up_bias: torch.Tensor | None,
    inject_weight: torch.Tensor | None,
    inject_bias: torch.Tensor | None,
    extra_grad_tensors: tuple[torch.Tensor | None, ...],
    num_streams: int | torch.SymInt,
    flat_dim: int | torch.SymInt,
) -> int | torch.SymInt:
    if not (
        isinstance(down_weight, ConvRotInt8Tensor) and isinstance(up_weight, ConvRotInt8Tensor)
    ):
        raise ValueError(
            "hc_prepare quantized mode requires both down_weight and up_weight to be "
            "ConvRotInt8Tensor"
        )
    if down_weight.ndim != 2 or down_weight.shape[1] != flat_dim:
        raise ValueError(f"down_weight shape {tuple(down_weight.shape)} must be [rank, {flat_dim}]")
    rank = down_weight.shape[0]
    _require_positive_dim(rank, name="rank", op="hc_prepare")
    _validate_convrot_int8_hc_weight(
        down_weight,
        name="down_weight",
        device=x.device,
        dtype=x.dtype,
        expected_shape=(rank, flat_dim),
    )
    _validate_convrot_int8_hc_weight(
        up_weight,
        name="up_weight",
        device=x.device,
        dtype=x.dtype,
        expected_shape=(flat_dim, rank),
    )
    if isinstance(inject_weight, QuantizedWeight):
        if not isinstance(inject_weight, ConvRotInt8Tensor):
            raise ValueError(
                "hc_prepare inject_weight must be an unquantized tensor or ConvRotInt8Tensor"
            )
        _validate_convrot_int8_hc_weight(
            inject_weight,
            name="inject_weight",
            device=x.device,
            dtype=x.dtype,
            expected_shape=(num_streams, flat_dim),
        )
    else:
        _validate_matching_tensor(
            inject_weight,
            name="inject_weight",
            device=x.device,
            dtype=x.dtype,
            valid_shapes=((num_streams, flat_dim),),
        )
    grad_tensors: list[torch.Tensor | None] = [
        x,
        down_weight,
        down_weight.scale,
        down_weight.act_per_tensor_scale,
        up_weight,
        up_weight.scale,
        up_weight.act_per_tensor_scale,
        down_bias,
        up_bias,
        inject_weight,
        inject_bias,
        *extra_grad_tensors,
    ]
    if isinstance(inject_weight, ConvRotInt8Tensor):
        grad_tensors.extend((inject_weight.scale, inject_weight.act_per_tensor_scale))
    reject_autograd(*grad_tensors, operator="hc_prepare with ConvRotInt8Tensor")
    return rank


def validate_hc_prepare(  # noqa: PLR0913
    x: torch.Tensor,
    down_weight: torch.Tensor,
    up_weight: torch.Tensor,
    *,
    down_bias: torch.Tensor | None,
    up_bias: torch.Tensor | None,
    inject_weight: torch.Tensor | None,
    inject_bias: torch.Tensor | None,
    activation: object,
    down_scale: float | None = None,
    residual: torch.Tensor | None = None,
    residual_scale: torch.Tensor | None = None,
    residual_scale_mode: str = "identity",
    norm: Norm | None = None,
) -> HcPrepareSpec:
    """Validate metadata for :func:`hc_prepare` and return resolved prologue/activation spec."""
    resolved_norm = (
        None
        if norm is None
        else validate_norm_instance(
            norm, operator="hc_prepare", allowed_names=("rms",), allow_gate=False
        )
    )
    norm_weight = None if resolved_norm is None else resolved_norm._weight
    if isinstance(norm_weight, QuantizedWeight):
        raise TypeError(
            f"norm.weight must be an unquantized torch.Tensor, got {type(norm_weight).__name__}"
        )
    has_norm = resolved_norm is not None
    has_res_arg = (
        residual is not None or residual_scale is not None or residual_scale_mode != "identity"
    )
    has_prologue = has_norm or has_res_arg
    if has_prologue:
        prologue: HcPrologue | None = _validate_hc_prologue(
            x,
            residual=residual,
            residual_scale=residual_scale,
            residual_scale_mode=residual_scale_mode,
            norm=resolved_norm,
        )
        num_streams, hidden_dim = _validate_stream_tensor(
            prologue.stream_source(x), op="hc_prepare"
        )
    else:
        prologue = None
        num_streams, hidden_dim = _validate_stream_tensor(x, op="hc_prepare")

    device = x.device
    dtype = x.dtype
    flat_dim = num_streams * hidden_dim
    prologue_tensors: tuple[torch.Tensor, ...] = () if prologue is None else prologue.tensors()

    if isinstance(down_weight, QuantizedWeight) or isinstance(up_weight, QuantizedWeight):
        rank = _validate_hc_prepare_quantized_weights(
            x,
            down_weight,
            up_weight,
            down_bias=down_bias,
            up_bias=up_bias,
            inject_weight=inject_weight,
            inject_bias=inject_bias,
            extra_grad_tensors=prologue_tensors,
            num_streams=num_streams,
            flat_dim=flat_dim,
        )
    else:
        if isinstance(inject_weight, QuantizedWeight):
            raise ValueError(
                "hc_prepare requires unquantized inject_weight when down_weight and up_weight "
                "are unquantized"
            )
        require_strided(down_weight, name="down_weight", allow_neg_conj=True)
        if down_weight.device != device:
            raise ValueError(f"down_weight must be on {device}, got {down_weight.device}")
        if down_weight.dtype not in (dtype, torch.float32):
            raise ValueError(
                f"down_weight dtype must match x ({dtype}) or float32, got {down_weight.dtype}"
            )
        if down_weight.ndim != 2 or down_weight.shape[1] != flat_dim:
            raise ValueError(
                f"down_weight shape {tuple(down_weight.shape)} must be [rank, {flat_dim}]"
            )
        rank = down_weight.shape[0]
        _require_positive_dim(rank, name="rank", op="hc_prepare")

        _validate_matching_tensor(
            up_weight,
            name="up_weight",
            device=device,
            dtype=dtype,
            valid_shapes=((flat_dim, rank),),
        )
        _validate_matching_tensor(
            inject_weight,
            name="inject_weight",
            device=device,
            dtype=dtype,
            valid_shapes=((num_streams, flat_dim),),
        )
        if residual is not None:
            reject_autograd(
                x,
                down_weight,
                up_weight,
                down_bias,
                up_bias,
                inject_weight,
                inject_bias,
                *prologue_tensors,
                operator="hc_prepare with residual=",
            )

    _validate_matching_tensor(
        down_bias,
        name="down_bias",
        device=device,
        dtype=dtype,
        valid_shapes=((rank,),),
    )
    _validate_matching_tensor(
        up_bias,
        name="up_bias",
        device=device,
        dtype=dtype,
        valid_shapes=((flat_dim,),),
    )
    if inject_bias is not None and inject_weight is None:
        raise ValueError("hc_prepare inject_bias requires inject_weight")
    _validate_matching_tensor(
        inject_bias,
        name="inject_bias",
        device=device,
        dtype=dtype,
        valid_shapes=((num_streams,),),
    )
    if activation is not None and activation != "silu":
        raise ValueError(f"hc_prepare activation must be 'silu' or None, got {activation!r}")
    resolved_down_scale = (
        None
        if down_scale is None
        else validate_finite_float(down_scale, "hc_prepare down_scale must be a finite float")
    )
    return HcPrepareSpec(
        use_silu=activation == "silu",
        down_scale=resolved_down_scale,
        prologue=prologue,
    )


def validate_mhc_prepare(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    norm_eps: float | None,
    sinkhorn_iters: int | None,
    sinkhorn_eps: float | None,
    sinkhorn_mode: object,
    post_scale: float | None,
) -> tuple[float, int, float, SinkhornMode, float]:
    """Validate metadata for :func:`mhc_prepare` and return resolved scalar/mode parameters."""
    num_streams, hidden_dim = _validate_stream_tensor(x, op="mhc_prepare")
    device = x.device
    dtype = x.dtype
    flat_dim = num_streams * hidden_dim
    out_dim = num_streams * (num_streams + 2)

    _validate_matching_tensor(
        weight,
        name="weight",
        device=device,
        dtype=dtype,
        valid_shapes=((out_dim, flat_dim),),
    )
    _validate_matching_tensor(
        bias,
        name="bias",
        device=device,
        dtype=dtype,
        valid_shapes=((out_dim,),),
    )

    resolved_norm_eps = (
        1e-6
        if norm_eps is None
        else validate_positive_finite_float(
            norm_eps, "mhc_prepare norm_eps must be finite and positive"
        )
    )
    if sinkhorn_iters is None:
        resolved_iters = 20
    else:
        resolved_iters = validate_nonnegative_int(
            sinkhorn_iters, "mhc_prepare sinkhorn_iters must be an integer >= 1"
        )
        if torch.compiler.is_compiling() or isinstance(resolved_iters, torch.SymInt):
            torch._check(resolved_iters >= 1, lambda: "mhc_prepare sinkhorn_iters must be >= 1")
        elif resolved_iters < 1:
            raise ValueError(f"mhc_prepare sinkhorn_iters must be >= 1, got {resolved_iters}")
    if sinkhorn_eps is None:
        resolved_sinkhorn_eps = 1e-6
    else:
        resolved_sinkhorn_eps = validate_finite_float(
            sinkhorn_eps, "mhc_prepare sinkhorn_eps must be finite and non-negative"
        )
        if torch.compiler.is_compiling() or isinstance(resolved_sinkhorn_eps, torch.SymFloat):
            torch._check(
                resolved_sinkhorn_eps >= 0.0,
                lambda: "mhc_prepare sinkhorn_eps must be non-negative",
            )
        elif resolved_sinkhorn_eps < 0.0:
            raise ValueError(
                f"mhc_prepare sinkhorn_eps must be non-negative, got {resolved_sinkhorn_eps}"
            )
    if not isinstance(sinkhorn_mode, str) or sinkhorn_mode not in _VALID_SINKHORN_MODES:
        raise ValueError(
            f"mhc_prepare sinkhorn_mode must be one of {sorted(_VALID_SINKHORN_MODES)}, "
            f"got {sinkhorn_mode!r}"
        )
    resolved_sinkhorn_mode: SinkhornMode = (
        "softmax_col_row" if sinkhorn_mode == "softmax_col_row" else "softmax_row_col"
    )
    resolved_post_scale = (
        2.0
        if post_scale is None
        else validate_finite_float(post_scale, "mhc_prepare post_scale must be a finite float")
    )
    return (
        resolved_norm_eps,
        resolved_iters,
        resolved_sinkhorn_eps,
        resolved_sinkhorn_mode,
        resolved_post_scale,
    )


def require_supported_hyper_connections_device(
    device: torch.device,
    *,
    op_name: str,
) -> None:
    """Reject non-GPU/non-meta devices using pure metadata (zero hardware probe)."""
    if device.type not in ("cuda", "meta"):
        raise ValueError(f"{op_name} requires a supported CUDA or ROCm GPU, got {device}")


def require_supported_hyper_connections_target(
    device: torch.device,
    *,
    op_name: str,
) -> None:
    """Reject CPU and unsupported GPU hardware targets before mutating or dispatching."""
    if device.type != "cuda" or not AcceleratorTarget.from_device(device).is_supported:
        raise ValueError(f"{op_name} requires a supported CUDA or ROCm GPU, got {device}")


def validate_stream_combine(
    streams: torch.Tensor,
    h_pre: torch.Tensor,
    *,
    norm: Norm | None = None,
) -> tuple[bool, Norm | None]:
    """Validate metadata for :func:`stream_combine` and return ``(h_pre_is_static, norm)``."""
    num_streams, hidden_dim = _validate_stream_tensor(streams, op="stream_combine", name="streams")
    leading = streams.shape[:-2]
    device = streams.device
    dtype = streams.dtype

    valid_pre_shapes = (
        ((num_streams,),) if len(leading) == 0 else ((num_streams,), (*leading, num_streams))
    )
    _validate_matching_tensor(
        h_pre,
        name="h_pre",
        device=device,
        dtype=dtype,
        valid_shapes=valid_pre_shapes,
        ref_name="streams",
    )
    resolved_norm = _validate_1d_rms_norm(
        norm,
        operator="stream_combine",
        arg_name="norm",
        device=device,
        dtype=dtype,
        hidden_dim=hidden_dim,
    )
    h_pre_is_static = h_pre.ndim == 1
    return h_pre_is_static, resolved_norm


def _validate_stream_step_h_res(
    h_res: torch.Tensor | None,
    *,
    leading: tuple[int | torch.SymInt, ...],
    num_streams: int | torch.SymInt,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[StreamResMode, bool]:
    if h_res is None:
        return "identity", True
    require_strided(h_res, name="h_res", allow_neg_conj=True)
    if h_res.device != device:
        raise ValueError(f"h_res must be on {device}, got {h_res.device}")
    if h_res.dtype not in (dtype, torch.float32):
        raise ValueError(f"h_res dtype must match streams ({dtype}) or float32, got {h_res.dtype}")
    shape = tuple(h_res.shape)
    if shape == (num_streams,):
        return "diag", True
    if shape == (*leading, num_streams, 1):
        return "diag", False
    if shape == (num_streams, num_streams):
        return "full", True
    if shape == (*leading, num_streams, num_streams):
        return "full", False
    valid = (
        f"{(num_streams,)}, {(num_streams, num_streams)}, "
        f"{(*leading, num_streams, num_streams)}, or {(*leading, num_streams, 1)}"
    )
    raise ValueError(f"h_res shape {shape} must match {valid}")


def _validate_stream_step_out(
    out: torch.Tensor,
    *,
    streams: torch.Tensor,
    read_only_tensors: tuple[tuple[str, torch.Tensor | None], ...],
) -> None:
    require_strided(out, name="out")
    if out.device != streams.device:
        raise ValueError(f"out must be on {streams.device}, got {out.device}")
    if out.dtype is not streams.dtype:
        raise ValueError(f"out dtype must match streams ({streams.dtype}), got {out.dtype}")
    if tuple(out.shape) != tuple(streams.shape):
        raise ValueError(
            f"out shape {tuple(out.shape)} must match streams shape {tuple(streams.shape)}"
        )
    reject_autograd(
        streams,
        out,
        *(t for _, t in read_only_tensors if t is not None),
        operator="stream_step with out=",
    )
    if torch.compiler.is_compiling():
        return
    check_tensor_mutability(out, name="out")
    if _has_internal_stride_overlap(out):
        raise ValueError("out must not use broadcast, negative, or internally overlapping strides")
    for other_name, other in read_only_tensors:
        if other is not None and tensors_may_overlap(out, other):
            raise ValueError(f"out must not alias or overlap {other_name}")
    if tensors_may_overlap(out, streams) and not _is_identical_view(out, streams):
        raise ValueError("out must be disjoint from streams or an identical full alias of streams")


def validate_stream_step(
    streams: torch.Tensor,
    branch_out: torch.Tensor,
    h_res: torch.Tensor | None,
    h_post: torch.Tensor,
    h_pre: torch.Tensor | None = None,
    *,
    norm: Norm | None = None,
    h_pre_aux: torch.Tensor | None = None,
    norm_aux: Norm | None = None,
    out: torch.Tensor | None = None,
) -> StreamStepSpec:
    """Validate metadata, mutability, and aliasing for :func:`stream_step`."""
    num_streams, hidden_dim = _validate_stream_tensor(streams, op="stream_step", name="streams")
    leading = streams.shape[:-2]
    device = streams.device
    dtype = streams.dtype

    _validate_matching_tensor(
        branch_out,
        name="branch_out",
        device=device,
        dtype=dtype,
        valid_shapes=((*leading, hidden_dim),),
        ref_name="streams",
    )
    res_mode, h_res_is_static = _validate_stream_step_h_res(
        h_res,
        leading=leading,
        num_streams=num_streams,
        device=device,
        dtype=dtype,
    )
    valid_vec_shapes = (
        ((num_streams,),) if len(leading) == 0 else ((num_streams,), (*leading, num_streams))
    )
    _validate_matching_tensor(
        h_post,
        name="h_post",
        device=device,
        dtype=dtype,
        valid_shapes=valid_vec_shapes,
        ref_name="streams",
    )
    h_post_is_static = h_post.ndim == 1

    if h_pre is None:
        if norm is not None:
            raise ValueError("stream_step norm requires h_pre to be provided")
        if h_pre_aux is not None:
            raise ValueError("stream_step h_pre_aux requires h_pre to be provided")
        if norm_aux is not None:
            raise ValueError("stream_step norm_aux requires h_pre_aux to be provided")
        resolved_norm: Norm | None = None
        resolved_norm_aux: Norm | None = None
        h_pre_is_static = False
        h_pre_aux_is_static = False
    else:
        _validate_matching_tensor(
            h_pre,
            name="h_pre",
            device=device,
            dtype=dtype,
            valid_shapes=valid_vec_shapes,
            ref_name="streams",
        )
        h_pre_is_static = h_pre.ndim == 1
        resolved_norm = _validate_1d_rms_norm(
            norm,
            operator="stream_step",
            arg_name="norm",
            device=device,
            dtype=dtype,
            hidden_dim=hidden_dim,
        )
        if h_pre_aux is None:
            if norm_aux is not None:
                raise ValueError("stream_step norm_aux requires h_pre_aux to be provided")
            resolved_norm_aux = None
            h_pre_aux_is_static = False
        else:
            _validate_matching_tensor(
                h_pre_aux,
                name="h_pre_aux",
                device=device,
                dtype=dtype,
                valid_shapes=valid_vec_shapes,
                ref_name="streams",
            )
            h_pre_aux_is_static = h_pre_aux.ndim == 1
            resolved_norm_aux = _validate_1d_rms_norm(
                norm_aux,
                operator="stream_step",
                arg_name="norm_aux",
                device=device,
                dtype=dtype,
                hidden_dim=hidden_dim,
            )

    if out is not None:
        _validate_stream_step_out(
            out,
            streams=streams,
            read_only_tensors=(
                ("branch_out", branch_out),
                ("h_res", h_res),
                ("h_post", h_post),
                ("h_pre", h_pre),
                ("h_pre_aux", h_pre_aux),
                ("norm.weight", None if resolved_norm is None else resolved_norm._weight),
                (
                    "norm_aux.weight",
                    None if resolved_norm_aux is None else resolved_norm_aux._weight,
                ),
            ),
        )
    return StreamStepSpec(
        res_mode=res_mode,
        h_res_is_static=h_res_is_static,
        h_post_is_static=h_post_is_static,
        h_pre_is_static=h_pre_is_static,
        h_pre_aux_is_static=h_pre_aux_is_static,
        norm=resolved_norm,
        norm_aux=resolved_norm_aux,
    )


__all__ = [
    "SUPPORTED_DTYPES",
    "HcPrepareSpec",
    "HcPrologue",
    "ResidualScaleMode",
    "SinkhornMode",
    "StreamResMode",
    "StreamStepSpec",
    "require_supported_hyper_connections_device",
    "require_supported_hyper_connections_target",
    "validate_hc_gate_mix",
    "validate_hc_prepare",
    "validate_mhc_prepare",
    "validate_stream_combine",
    "validate_stream_step",
]
