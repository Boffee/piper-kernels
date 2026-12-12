"""ConvRot INT8 Conv3D ``custom_op``, ``register_fake``, and ``F.conv3d`` dispatch."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

import torch

from piper_kernels._validation import PrevalidationSlot, is_fake_or_compiling
from piper_kernels.weights._convrot.int8 import ConvRotInt8Tensor

from . import dispatch
from .contracts import Conv3dOperands, Padding
from .validation import (
    bind_conv3d_arguments,
    convolution_parameters,
    require_supported_conv3d_device,
    validate_common,
    validate_inference,
    validate_optional_norm,
    weight_storage,
)

_PREVALIDATED_CONV3D: PrevalidationSlot[bool] = PrevalidationSlot(
    "convrot_int8_conv3d_validated_state"
)


@torch.library.custom_op(
    "piper_kernels::convrot_int8_conv3d",
    mutates_args=(),
)
def convrot_int8_conv3d(  # noqa: PLR0913, PLR0917
    input: torch.Tensor,  # noqa: A002
    weight_qdata: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
    group_size: int,
    input_scale: torch.Tensor,
    stride: list[int],
    padding: list[int],
    spatial_reflection: bool,
    residual: torch.Tensor | None,
    norm_weight: torch.Tensor | None = None,
    norm_bias: torch.Tensor | None = None,
    norm_groups: int = 0,
    norm_epsilon: float = 1e-5,
) -> torch.Tensor:
    """Execute static-scale ConvRot INT8 Conv3D with optional GroupNorm+SiLU and residual add."""
    non_null = tuple(
        t
        for t in (
            input,
            weight_qdata,
            weight_scale,
            bias,
            input_scale,
            residual,
            norm_weight,
            norm_bias,
        )
        if t is not None
    )
    cached = _PREVALIDATED_CONV3D.consume(non_null)
    if cached is None:
        shape = validate_common(
            input,
            weight_qdata,
            weight_scale,
            bias,
            group_size,
            input_scale,
            stride,
            cast(Padding, tuple(padding)),
            spatial_reflection,
            residual,
        )
        validate_optional_norm(input, norm_weight, norm_bias, norm_groups, norm_epsilon)
        require_supported_conv3d_device(
            input.device, check_target=not is_fake_or_compiling(non_null)
        )
        if input.device.type == "meta":
            return input.new_empty(shape, dtype=torch.float16)
    operands = Conv3dOperands(
        weight_qdata=weight_qdata,
        weight_scale=weight_scale,
        bias=bias,
        input_scale=input_scale,
        stride=cast(tuple[int, int, int], tuple(stride)),
        padding=cast(Padding, tuple(padding)),
        spatial_reflection=spatial_reflection,
        residual=residual,
    )
    return dispatch.conv3d(
        input,
        operands,
        group_size=group_size,
        norm_weight=norm_weight,
        norm_bias=norm_bias,
        norm_groups=norm_groups,
        norm_epsilon=norm_epsilon,
    )


@convrot_int8_conv3d.register_fake
def _conv3d_fake(  # noqa: PLR0913, PLR0917
    input: torch.Tensor,  # noqa: A002
    weight_qdata: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
    group_size: int,
    input_scale: torch.Tensor,
    stride: list[int],
    padding: list[int],
    spatial_reflection: bool,
    residual: torch.Tensor | None,
    norm_weight: torch.Tensor | None = None,
    norm_bias: torch.Tensor | None = None,
    norm_groups: int = 0,
    norm_epsilon: float = 1e-5,
) -> torch.Tensor:
    shape = validate_common(
        input,
        weight_qdata,
        weight_scale,
        bias,
        group_size,
        input_scale,
        stride,
        cast(Padding, tuple(padding)),
        spatial_reflection,
        residual,
    )
    validate_optional_norm(input, norm_weight, norm_bias, norm_groups, norm_epsilon)
    require_supported_conv3d_device(input.device, check_target=False)
    return input.new_empty(shape, dtype=torch.float16)


def _run_unpacked_conv3d(  # noqa: PLR0913
    input: torch.Tensor,  # noqa: A002
    qdata: torch.Tensor,
    scale: torch.Tensor,
    bias: torch.Tensor | None,
    group_size: int,
    input_scale: torch.Tensor,
    *,
    stride: tuple[int, int, int] = (1, 1, 1),
    padding: Padding = (0, 0, 0, 0, 0, 0),
    spatial_reflection: bool = False,
    residual: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    norm_bias: torch.Tensor | None = None,
    norm_groups: int = 0,
    norm_epsilon: float = 1e-5,
) -> torch.Tensor:
    stride_list = list(stride)
    validate_common(
        input,
        qdata,
        scale,
        bias,
        group_size,
        input_scale,
        stride_list,
        padding,
        spatial_reflection,
        residual,
    )
    validate_optional_norm(input, norm_weight, norm_bias, norm_groups, norm_epsilon)
    non_null = tuple(
        t
        for t in (
            input,
            qdata,
            scale,
            bias,
            input_scale,
            residual,
            norm_weight,
            norm_bias,
        )
        if t is not None
    )
    require_supported_conv3d_device(input.device, check_target=not is_fake_or_compiling(non_null))
    with _PREVALIDATED_CONV3D.bind(non_null, True):
        return convrot_int8_conv3d(
            input,
            qdata,
            scale,
            bias,
            group_size,
            input_scale,
            stride_list,
            list(padding),
            spatial_reflection,
            residual,
            norm_weight,
            norm_bias,
            norm_groups,
            norm_epsilon,
        )


def run_convrot_int8_conv3d(  # noqa: PLR0913
    input: torch.Tensor,  # noqa: A002
    weight: ConvRotInt8Tensor,
    bias: torch.Tensor | None = None,
    *,
    stride: tuple[int, int, int] = (1, 1, 1),
    padding: Padding = (0, 0, 0, 0, 0, 0),
    spatial_reflection: bool = False,
    residual: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    norm_bias: torch.Tensor | None = None,
    norm_groups: int = 0,
    norm_epsilon: float = 1e-5,
) -> torch.Tensor:
    """Validate and execute ConvRot INT8 Conv3D through the registered ``custom_op``."""
    qdata, scale, group_size, input_scale = weight_storage(weight)
    validate_inference((weight, input, scale, input_scale, bias, residual, norm_weight, norm_bias))
    return _run_unpacked_conv3d(
        input,
        qdata,
        scale,
        bias,
        group_size,
        input_scale,
        stride=stride,
        padding=padding,
        spatial_reflection=spatial_reflection,
        residual=residual,
        norm_weight=norm_weight,
        norm_bias=norm_bias,
        norm_groups=norm_groups,
        norm_epsilon=norm_epsilon,
    )


def _convrot_int8_conv3d(
    input: torch.Tensor,  # noqa: A002
    weight: ConvRotInt8Tensor,
    bias: torch.Tensor | None = None,
    *,
    stride: tuple[int, int, int] = (1, 1, 1),
    padding: Padding = (0, 0, 0, 0, 0, 0),
) -> torch.Tensor:
    """Execute a standard convolution with resolved zero padding in F.pad order.

    FP16 autocast converts FP32 inputs/bias without repacking weights; BF16
    autocast is unsupported. Execution returns FP16 on every backend.
    """
    qdata, scale, group_size, input_scale = weight_storage(weight)
    validate_inference((weight, input, scale, input_scale, bias))
    device_type = input.device.type
    if torch.amp.autocast_mode.is_autocast_available(device_type) and torch.is_autocast_enabled(
        device_type
    ):
        dtype = torch.get_autocast_dtype(device_type)
        if dtype is not torch.float16:
            raise ValueError("ConvRot INT8 Conv3D supports only float16 autocast")
        if input.dtype is torch.float32:
            input = input.to(dtype=dtype)  # noqa: A001
        if bias is not None and bias.dtype is torch.float32:
            bias = bias.to(dtype=dtype)
    return _run_unpacked_conv3d(
        input,
        qdata,
        scale,
        bias,
        group_size,
        input_scale,
        stride=stride,
        padding=padding,
    )


@ConvRotInt8Tensor.implements(torch.ops.aten.conv3d.default)
@ConvRotInt8Tensor.implements(torch.ops.aten.conv3d.padding)
@ConvRotInt8Tensor.implements(torch.ops.aten.convolution.default)
@ConvRotInt8Tensor.implements(torch.ops.aten._convolution.default)
@ConvRotInt8Tensor.implements_torch_function(torch.nn.functional.conv3d)
def conv3d_dispatch(
    func: Callable[..., torch.Tensor],
    _types: tuple[type, ...],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> torch.Tensor:
    """Adapt Python/ATen calls to the typed ConvRot INT8 functional boundary."""
    bound = bind_conv3d_arguments(func, args, kwargs)
    input, weight, bias = bound.input, bound.weight, bound.bias  # noqa: A001
    if not isinstance(input, torch.Tensor) or not isinstance(weight, ConvRotInt8Tensor):
        raise TypeError("ConvRot Conv3D requires a tensor input and ConvRotInt8Tensor weight")
    if bias is not None and not isinstance(bias, torch.Tensor):
        raise TypeError("ConvRot Conv3D bias must be a tensor or None")
    stride, padding = convolution_parameters(bound)
    return _convrot_int8_conv3d(input, weight, bias, stride=stride, padding=padding)


__all__ = [
    "conv3d_dispatch",
    "convrot_int8_conv3d",
    "run_convrot_int8_conv3d",
]
