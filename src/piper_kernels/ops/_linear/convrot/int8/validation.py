"""Pure-Python metadata, storage, and dispatch validation for ConvRot INT8 linear."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

from piper_kernels._input_activations import (
    ActivationSpec,
    input_activation_width,
    validate_activation_spec,
)
from piper_kernels._validation import reject_autograd
from piper_kernels.ops._linear._dispatch import (
    apply_linear_autocast,
    bind_linear_arguments,
    validate_linear_operands,
)
from piper_kernels.weights._convrot._rotation import validate_group_size
from piper_kernels.weights._convrot.int8._quantization import (
    validate_activation_scale,
    validate_storage,
)
from piper_kernels.weights._convrot.int8.tensor import ConvRotInt8Tensor
from piper_kernels.weights._dispatch import require_untransposed

_SUPPORTED_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _validate_bias_static(
    bias: torch.Tensor | None,
    *,
    device: torch.device,
    out_features: int | None = None,
) -> None:
    if bias is None:
        return
    if bias.ndim != 1:
        raise ValueError(f"Linear bias must be 1-D, got shape {tuple(bias.shape)}")
    if bias.dtype not in _SUPPORTED_FLOAT_DTYPES:
        raise ValueError(f"Linear bias dtype must be FP16, BF16, or FP32, got {bias.dtype}")
    if bias.layout is not torch.strided:
        raise ValueError("Linear bias must use strided layout")
    if bias.device != device:
        raise ValueError(f"Linear bias and input must share a device, got {bias.device}/{device}")
    if out_features is not None and bias.shape[0] != out_features:
        raise ValueError(f"Linear bias must have shape ({out_features},), got {tuple(bias.shape)}")


def _validate_weight_scale_static(
    weight_qdata: torch.Tensor,
    weight_scale: torch.Tensor,
    *,
    device: torch.device,
    symbolic: bool,
) -> None:
    if weight_qdata.ndim != 2 or weight_qdata.dtype is not torch.int8:
        raise ValueError(
            "ConvRot INT8 weight_qdata must be a 2-D int8 tensor, "
            f"got {weight_qdata.dtype} {tuple(weight_qdata.shape)}"
        )
    if weight_qdata.layout is not torch.strided:
        raise ValueError("ConvRot INT8 weight_qdata must use strided layout")
    if weight_qdata.device != device:
        raise ValueError(
            f"ConvRot INT8 input and weight must share a device, got {device}/{weight_qdata.device}"
        )
    if weight_scale.ndim not in (1, 2) or weight_scale.dtype is not torch.float32:
        raise ValueError(
            "ConvRot INT8 weight_scale must be a 1-D or 2-D float32 tensor, "
            f"got {weight_scale.dtype} {tuple(weight_scale.shape)}"
        )
    if weight_scale.layout is not torch.strided:
        raise ValueError("ConvRot INT8 weight_scale must use strided layout")
    if weight_scale.device != device:
        raise ValueError(
            "ConvRot INT8 weight_scale and input must share a device, "
            f"got {weight_scale.device}/{device}"
        )
    if not symbolic:
        out_features = weight_qdata.shape[0]
        if tuple(weight_scale.shape) not in ((out_features,), (out_features, 1)):
            raise ValueError(
                f"ConvRot INT8 weight_scale must have shape ({out_features},) or "
                f"({out_features}, 1), got {tuple(weight_scale.shape)}"
            )


def validate_linear(
    input: torch.Tensor,  # noqa: A002
    qdata: torch.Tensor,
    scale: torch.Tensor,
    dtype: torch.dtype,
    group_size: int,
    bias: torch.Tensor | None,
    expected_features: int,
) -> torch.Tensor | None:
    """Validate one INT8 linear and canonicalize its optional bias."""
    validate_storage(qdata, scale, group_size, dtype)
    return validate_linear_operands(
        input,
        out_features=qdata.shape[0],
        expected_features=expected_features,
        weight_device=qdata.device,
        dtype=dtype,
        scale=scale,
        bias=bias,
    )


def validate_linear_storage_call(  # noqa: PLR0913
    input: torch.Tensor,  # noqa: A002
    qdata: torch.Tensor,
    scale: torch.Tensor,
    dtype: torch.dtype,
    group_size: int,
    bias: torch.Tensor | None,
    *,
    activation_fn: str | None,
    input_scale: torch.Tensor | None,
    up_first: bool,
    gate_bound: float | None,
    up_bound: float | None,
    gate_alpha: float | None,
    up_bias: float | None,
) -> tuple[ActivationSpec, torch.Tensor | None]:
    """Validate storage-level ConvRot INT8 linear arguments and return ``(spec, bias)``."""
    if qdata.ndim != 2:
        raise ValueError("ConvRot INT8 linear requires 2-D qdata")
    act = validate_activation_spec(
        activation_fn,
        up_first=up_first,
        gate_bound=gate_bound,
        up_bound=up_bound,
        gate_alpha=gate_alpha,
        up_bias=up_bias,
    )
    validate_activation_scale(input_scale, qdata.device)
    in_features = qdata.shape[1]
    canonical_bias = validate_linear(
        input,
        qdata,
        scale,
        dtype,
        group_size,
        bias,
        in_features * input_activation_width(act.activation_fn),
    )
    return act, canonical_bias


def validate_convrot_int8_linear_op(  # noqa: PLR0913
    input: torch.Tensor,  # noqa: A002
    weight_qdata: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
    group_size: int,
    activation: str | None,
    input_scale: torch.Tensor | None,
    *,
    up_first: bool,
    gate_bound: float | None,
    up_bound: float | None,
    gate_alpha: float | None,
    up_bias: float | None,
    symbolic: bool,
) -> ActivationSpec:
    """Validate direct ``piper_kernels::convrot_int8_linear`` custom-op arguments."""
    act = validate_activation_spec(
        activation,
        up_first=up_first,
        gate_bound=gate_bound,
        up_bound=up_bound,
        gate_alpha=gate_alpha,
        up_bias=up_bias,
    )
    reject_autograd(input, weight_scale, bias, input_scale, operator="ConvRot linear")
    if input.ndim == 0 or input.dtype not in _SUPPORTED_FLOAT_DTYPES:
        raise ValueError(
            "ConvRot INT8 linear input must be floating-point (FP16, BF16, or FP32) "
            f"with a feature axis, got {input.dtype} {tuple(input.shape)}"
        )
    if input.layout is not torch.strided:
        raise ValueError("ConvRot INT8 linear input must use strided layout")
    _validate_weight_scale_static(
        weight_qdata, weight_scale, device=input.device, symbolic=symbolic
    )
    validate_activation_scale(input_scale, input.device)
    _validate_bias_static(
        bias,
        device=input.device,
        out_features=None if symbolic else weight_qdata.shape[0],
    )
    if not symbolic:
        validate_group_size(group_size)
        if not weight_qdata.is_contiguous() or not weight_scale.is_contiguous():
            raise ValueError("ConvRot INT8 weight_qdata and weight_scale must be contiguous")
        in_features = weight_qdata.shape[1]
        if in_features % group_size:
            raise ValueError(
                f"ConvRot in_features {in_features} is not divisible by group size {group_size}"
            )
        expected_width = in_features * input_activation_width(act.activation_fn)
        if input.shape[-1] != expected_width:
            raise ValueError(
                f"Linear input has {input.shape[-1]} features, expected {expected_width}"
            )
    return act


def validate_prepare_input_op(
    input: torch.Tensor,  # noqa: A002
    group_size: int,
    activation: str | None,
    input_scale: torch.Tensor | None,
    *,
    up_first: bool,
    gate_bound: float | None,
    up_bound: float | None,
    gate_alpha: float | None,
    up_bias: float | None,
    symbolic: bool,
) -> ActivationSpec:
    """Validate ``piper_kernels::convrot_int8_prepare_input`` custom-op arguments."""
    act = validate_activation_spec(
        activation,
        up_first=up_first,
        gate_bound=gate_bound,
        up_bound=up_bound,
        gate_alpha=gate_alpha,
        up_bias=up_bias,
    )
    reject_autograd(input, input_scale, operator="ConvRot linear")
    if input.ndim == 0 or input.dtype not in _SUPPORTED_FLOAT_DTYPES:
        raise ValueError("ConvRot preparation requires floating-point input with a feature axis")
    if input.layout is not torch.strided:
        raise ValueError("ConvRot preparation input must use strided layout")
    validate_activation_scale(input_scale, input.device)
    if not symbolic:
        validate_group_size(group_size)
        width_factor = input_activation_width(act.activation_fn)
        if input.shape[-1] % width_factor or (input.shape[-1] // width_factor) % group_size:
            raise ValueError("ConvRot preparation width must be divisible by group size")
    return act


def validate_linear_prepared_op(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    weight_qdata: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
    logical_dtype: torch.dtype,
    *,
    symbolic: bool,
) -> None:
    """Validate ``piper_kernels::convrot_int8_linear_prepared`` custom-op arguments."""
    reject_autograd(input_scale, weight_scale, bias, operator="ConvRot linear")
    if input_qdata.ndim == 0 or input_qdata.dtype is not torch.int8:
        raise ValueError(
            "Prepared ConvRot INT8 input must be at least 1-D int8, "
            f"got {input_qdata.dtype} {tuple(input_qdata.shape)}"
        )
    if input_qdata.layout is not torch.strided:
        raise ValueError("Prepared ConvRot INT8 input must use strided layout")
    if input_scale.dtype is not torch.float32 or input_scale.ndim != input_qdata.ndim - 1:
        raise ValueError(
            "Prepared ConvRot INT8 input_scale must be float32 matching leading dims, "
            f"got {input_scale.dtype} {tuple(input_scale.shape)}"
        )
    if input_scale.layout is not torch.strided or input_scale.device != input_qdata.device:
        raise ValueError("Prepared ConvRot INT8 input_scale must be strided on the input device")
    if logical_dtype not in _SUPPORTED_FLOAT_DTYPES:
        raise ValueError(
            "Prepared ConvRot INT8 linear requires float16, bfloat16, or float32 "
            f"logical_dtype, got {logical_dtype}"
        )
    _validate_weight_scale_static(
        weight_qdata, weight_scale, device=input_qdata.device, symbolic=symbolic
    )
    _validate_bias_static(
        bias,
        device=input_qdata.device,
        out_features=None if symbolic else weight_qdata.shape[0],
    )
    if not symbolic:
        if tuple(input_scale.shape) != tuple(input_qdata.shape[:-1]):
            raise ValueError(
                f"Prepared ConvRot INT8 input_scale must have shape {tuple(input_qdata.shape[:-1])}"
                f", got {tuple(input_scale.shape)}"
            )
        if input_qdata.shape[-1] != weight_qdata.shape[1]:
            raise ValueError(
                f"Prepared ConvRot INT8 input has {input_qdata.shape[-1]} features, "
                f"expected {weight_qdata.shape[1]}"
            )


def validate_multi_args(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    weight_qdata: Sequence[torch.Tensor],
    weight_scales: Sequence[torch.Tensor],
    biases: Sequence[torch.Tensor | None],
    logical_dtype: torch.dtype,
    *,
    symbolic: bool = False,
) -> None:
    """Validate sibling prepared ConvRot INT8 projection arguments and reject autograd."""
    reject_autograd(input_scale, *weight_scales, *biases, operator="ConvRot linear")
    count = len(weight_qdata)
    if count == 0 or len(weight_scales) != count or len(biases) != count:
        raise ValueError(
            "ConvRot INT8 linear_projections requires non-empty matching projection sequences"
        )
    if input_qdata.ndim == 0 or input_qdata.dtype is not torch.int8:
        raise ValueError(f"Prepared ConvRot INT8 input must be int8, got {input_qdata.dtype}")
    if input_qdata.layout is not torch.strided:
        raise ValueError("Prepared ConvRot INT8 input must use strided layout")
    if input_scale.dtype is not torch.float32 or input_scale.ndim != input_qdata.ndim - 1:
        raise ValueError(
            f"Prepared ConvRot INT8 input_scale must be float32, got {input_scale.dtype}"
        )
    if input_scale.layout is not torch.strided or input_scale.device != input_qdata.device:
        raise ValueError("Prepared ConvRot INT8 input_scale must be strided on the input device")
    if logical_dtype not in _SUPPORTED_FLOAT_DTYPES:
        raise ValueError(
            "Prepared ConvRot INT8 linear requires float16, bfloat16, or float32 "
            f"logical_dtype, got {logical_dtype}"
        )
    if not symbolic and tuple(input_scale.shape) != tuple(input_qdata.shape[:-1]):
        raise ValueError(
            f"Prepared ConvRot INT8 input_scale must have shape {tuple(input_qdata.shape[:-1])}, "
            f"got {tuple(input_scale.shape)}"
        )
    for wq, ws, bias in zip(weight_qdata, weight_scales, biases, strict=True):
        _validate_weight_scale_static(wq, ws, device=input_qdata.device, symbolic=symbolic)
        _validate_bias_static(
            bias,
            device=input_qdata.device,
            out_features=None if symbolic else wq.shape[0],
        )
        if not symbolic and input_qdata.shape[-1] != wq.shape[1]:
            raise ValueError(
                f"Prepared ConvRot INT8 input has {input_qdata.shape[-1]} features, "
                f"expected {wq.shape[1]}"
            )


def validate_linear_dispatch_args(
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> tuple[torch.Tensor, ConvRotInt8Tensor, torch.Tensor | None]:
    """Bind, validate, and apply autocast to ``F.linear`` / ATen ConvRot INT8 dispatch args."""
    linear_input, weight, bias = bind_linear_arguments(args, kwargs)
    if not isinstance(linear_input, torch.Tensor) or not isinstance(weight, ConvRotInt8Tensor):
        raise TypeError(
            "ConvRot linear dispatch requires a tensor input and ConvRotInt8Tensor weight"
        )
    if bias is not None and not isinstance(bias, torch.Tensor):
        raise TypeError(f"ConvRot linear bias must be a tensor or None, got {type(bias).__name__}")
    weight._require_matrix("linear")
    require_untransposed(weight, "linear")
    converted_input, converted_weight, canonical_bias = apply_linear_autocast(
        linear_input, weight, bias
    )
    assert isinstance(converted_weight, ConvRotInt8Tensor)
    return converted_input, converted_weight, canonical_bias


__all__ = [
    "validate_convrot_int8_linear_op",
    "validate_linear",
    "validate_linear_dispatch_args",
    "validate_linear_prepared_op",
    "validate_linear_storage_call",
    "validate_multi_args",
    "validate_prepare_input_op",
]
