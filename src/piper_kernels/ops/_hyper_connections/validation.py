"""Pure-Python metadata, shape, scalar, and aliasing validation for Hyper-Connections ops."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch._subclasses.fake_tensor import FakeTensor

from piper_kernels._rms_norm import (
    Norm,
    ResidualScaleMode,
    validate_norm_instance,
    validate_rms_norm,
)
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._validation import (
    check_tensor_mutability,
    reject_autograd,
    require_strided,
    tensors_may_overlap,
    validate_finite_float,
    validate_nonnegative_int,
    validate_positive_finite_float,
)
from piper_kernels.weights._convrot._quantization import validate_activation_scale
from piper_kernels.weights._convrot.int8._quantization import (
    validate_storage as validate_convrot_int8_storage,
)
from piper_kernels.weights._convrot.int8.tensor import ConvRotInt8Tensor
from piper_kernels.weights._dispatch import QuantizedWeight, require_untransposed

SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


@dataclass(frozen=True, slots=True)
class HcPrologue:
    """Validated optional residual-combine + RMSNorm prologue for :func:`hc_prepare`."""

    residual: torch.Tensor | None
    residual_scale: torch.Tensor | None
    residual_scale_mode: ResidualScaleMode
    residual_aux: torch.Tensor | None
    residual_aux_gate: torch.Tensor | None
    norm: Norm | None

    def tensors(self) -> tuple[torch.Tensor, ...]:
        """Return non-``None`` prologue tensor operands."""
        norm_weight = None if self.norm is None else self.norm._weight
        return tuple(
            t
            for t in (
                self.residual,
                self.residual_scale,
                self.residual_aux,
                self.residual_aux_gate,
                norm_weight,
            )
            if t is not None
        )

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
            residual_aux=_resolve(self.residual_aux),
            residual_aux_gate=_resolve(self.residual_aux_gate),
            norm=resolved_norm,
        )


@dataclass(frozen=True, slots=True)
class HcPrepareSpec:
    """Validated prologue, down-projection scale, and activation config for :func:`hc_prepare`."""

    use_silu: bool
    down_scale: float | None
    prologue: HcPrologue | None


def _require_positive_dim(dim: int | torch.SymInt, *, name: str, op: str) -> None:
    if isinstance(dim, torch.SymInt):
        torch._check(dim >= 1, lambda: f"{op} requires {name} >= 1")
    elif dim < 1:
        raise ValueError(f"{op} requires {name} >= 1, got {dim}")


def _validate_stream_tensor(
    x: torch.Tensor, *, op: str
) -> tuple[int | torch.SymInt, int | torch.SymInt]:
    require_strided(x, name="x", allow_neg_conj=True)
    if x.ndim < 2:
        raise ValueError(
            f"x must have shape [..., num_streams, hidden_dim] with ndim >= 2, got {tuple(x.shape)}"
        )
    if x.dtype not in SUPPORTED_DTYPES:
        raise ValueError(f"x dtype must be float16, bfloat16, or float32, got {x.dtype}")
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
) -> None:
    if tensor is None:
        return
    require_strided(tensor, name=name, allow_neg_conj=True)
    if tensor.device != device:
        raise ValueError(f"{name} must be on {device}, got {tensor.device}")
    if tensor.dtype not in (dtype, torch.float32):
        raise ValueError(f"{name} dtype must match x ({dtype}) or float32, got {tensor.dtype}")
    if tuple(tensor.shape) not in valid_shapes:
        expected = " or ".join(str(s) for s in valid_shapes)
        raise ValueError(f"{name} shape {tuple(tensor.shape)} must match {expected}")


def _has_internal_stride_overlap(tensor: torch.Tensor) -> bool:
    if (
        torch.compiler.is_compiling()
        or tensor.device.type == "meta"
        or isinstance(tensor, FakeTensor)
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
        or isinstance(a, FakeTensor)
        or isinstance(b, FakeTensor)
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
    residual_aux: torch.Tensor | None = None,
    residual_aux_gate: torch.Tensor | None = None,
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
        any(v is not None for v in (residual, residual_scale, residual_aux, residual_aux_gate))
        or residual_scale_mode != "identity"
    )
    has_prologue = has_norm or has_res_arg
    if has_prologue:
        validate_rms_norm(
            x,
            norm_weight,
            None,
            "silu",
            None if resolved_norm is None else resolved_norm._eps_value,
            None if resolved_norm is None else resolved_norm._weight_offset_value,
            residual,
            residual_scale=residual_scale,
            residual_scale_mode=residual_scale_mode,
            residual_aux=residual_aux,
            residual_aux_gate=residual_aux_gate,
        )
        resolved_mode: ResidualScaleMode = (
            "hc_sigmoid" if residual_scale_mode == "hc_sigmoid" else "identity"
        )
        prologue: HcPrologue | None = HcPrologue(
            residual=residual,
            residual_scale=residual_scale,
            residual_scale_mode=resolved_mode,
            residual_aux=residual_aux,
            residual_aux_gate=residual_aux_gate,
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
    post_scale: float | None,
) -> tuple[float, int, float, float]:
    """Validate metadata for :func:`mhc_prepare` and return resolved scalar parameters."""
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
    resolved_post_scale = (
        2.0
        if post_scale is None
        else validate_finite_float(post_scale, "mhc_prepare post_scale must be a finite float")
    )
    return resolved_norm_eps, resolved_iters, resolved_sinkhorn_eps, resolved_post_scale


def _validate_mhc_combine_out(
    out: torch.Tensor,
    *,
    x: torch.Tensor,
    branch_out: torch.Tensor,
    h_res: torch.Tensor,
    h_post: torch.Tensor,
) -> None:
    require_strided(out, name="out")
    if out.device != x.device:
        raise ValueError(f"out must be on {x.device}, got {out.device}")
    if out.dtype is not x.dtype:
        raise ValueError(f"out dtype must match x ({x.dtype}), got {out.dtype}")
    if tuple(out.shape) != tuple(x.shape):
        raise ValueError(f"out shape {tuple(out.shape)} must match x shape {tuple(x.shape)}")
    reject_autograd(x, branch_out, h_res, h_post, out, operator="mhc_combine with out=")
    if torch.compiler.is_compiling():
        return
    check_tensor_mutability(out, name="out")
    if _has_internal_stride_overlap(out):
        raise ValueError("out must not use broadcast, negative, or internally overlapping strides")
    for other_name, other in (("branch_out", branch_out), ("h_res", h_res), ("h_post", h_post)):
        if tensors_may_overlap(out, other):
            raise ValueError(f"out must not alias or overlap {other_name}")
    if tensors_may_overlap(out, x) and not _is_identical_view(out, x):
        raise ValueError("out must be disjoint from x or an identical full alias of x")


def require_supported_hyper_connections_device(
    device: torch.device,
    *,
    op_name: str,
    check_target: bool = True,
) -> None:
    """Reject CPU and unsupported GPUs before mutating or dispatching."""
    if device.type not in ("cuda", "meta"):
        raise ValueError(f"{op_name} requires a supported CUDA or ROCm GPU, got {device}")
    if (
        device.type == "cuda"
        and check_target
        and not AcceleratorTarget.from_device(device).is_supported
    ):
        raise ValueError(f"{op_name} requires a supported CUDA or ROCm GPU, got {device}")


def validate_mhc_combine(
    x: torch.Tensor,
    branch_out: torch.Tensor,
    h_res: torch.Tensor,
    h_post: torch.Tensor,
    *,
    out: torch.Tensor | None,
) -> None:
    """Validate metadata, mutability, and aliasing for :func:`mhc_combine`."""
    num_streams, hidden_dim = _validate_stream_tensor(x, op="mhc_combine")
    leading = x.shape[:-2]
    device = x.device
    dtype = x.dtype

    _validate_matching_tensor(
        branch_out,
        name="branch_out",
        device=device,
        dtype=dtype,
        valid_shapes=((*leading, hidden_dim),),
    )
    _validate_matching_tensor(
        h_res,
        name="h_res",
        device=device,
        dtype=dtype,
        valid_shapes=((*leading, num_streams, num_streams),),
    )
    _validate_matching_tensor(
        h_post,
        name="h_post",
        device=device,
        dtype=dtype,
        valid_shapes=((*leading, num_streams),),
    )
    if out is not None:
        _validate_mhc_combine_out(out, x=x, branch_out=branch_out, h_res=h_res, h_post=h_post)


__all__ = [
    "SUPPORTED_DTYPES",
    "HcPrepareSpec",
    "HcPrologue",
    "require_supported_hyper_connections_device",
    "validate_hc_gate_mix",
    "validate_hc_prepare",
    "validate_mhc_combine",
    "validate_mhc_prepare",
]
