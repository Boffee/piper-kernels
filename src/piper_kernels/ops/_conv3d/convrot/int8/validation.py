"""Pure-Python metadata, shape, layout, and argument validation for ConvRot INT8 Conv3D."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import NamedTuple, cast

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._validation import reject_autograd, validate_positive_finite_float
from piper_kernels.weights._convrot.int8 import ConvRotInt8Tensor
from piper_kernels.weights._convrot.int8._quantization import (
    validate_activation_scale,
    validate_storage,
)

from .contracts import Padding, output_shape


class Conv3dArguments(NamedTuple):
    """Unvalidated arguments captured at the Python/ATen dispatch boundary."""

    input: object
    weight: object
    bias: object
    stride: object
    padding: object
    dilation: object
    groups: object
    transposed: object
    output_padding: object


def _triple(value: object, name: str, *, minimum: int) -> tuple[int, int, int]:
    if type(value) is int:
        values = (value, value, value)
    elif isinstance(value, (tuple, list)):
        values = tuple(value)
        if len(values) == 1:
            values = values * 3
    else:
        raise TypeError(f"ConvRot INT8 Conv3D {name} must be an integer or three integers")
    if len(values) != 3 or any(type(item) is not int or item < minimum for item in values):
        raise ValueError(f"ConvRot INT8 Conv3D {name} must contain three integers >= {minimum}")
    return cast(tuple[int, int, int], values)


def _bind(
    names: Sequence[str], args: tuple[object, ...], kwargs: Mapping[str, object]
) -> dict[str, object]:
    if len(args) > len(names):
        raise TypeError("conv3d() received too many positional arguments")
    bound = dict(zip(names, args, strict=False))
    for name, value in kwargs.items():
        if name not in names:
            raise TypeError(f"conv3d() got an unexpected keyword argument {name!r}")
        if name in bound:
            raise TypeError(f"conv3d() got multiple values for argument {name!r}")
        bound[name] = value
    for name in ("input", "weight"):
        if name not in bound:
            raise TypeError(f"conv3d() missing required argument {name!r}")
    return bound


def bind_conv3d_arguments(
    func: Callable[..., torch.Tensor], args: tuple[object, ...], kwargs: Mapping[str, object]
) -> Conv3dArguments:
    """Bind Python and ATen forms at the semantic operator boundary."""
    names = ("input", "weight", "bias", "stride", "padding", "dilation")
    convolution = func in (torch.ops.aten.convolution.default, torch.ops.aten._convolution.default)
    if convolution:
        names += ("transposed", "output_padding", "groups")
        if func is torch.ops.aten._convolution.default:
            names += ("benchmark", "deterministic", "cudnn_enabled", "allow_tf32")
    else:
        names += ("groups",)
    bound = _bind(names, args, kwargs)
    return Conv3dArguments(
        bound["input"],
        bound["weight"],
        bound.get("bias"),
        bound.get("stride", 1),
        bound.get("padding", 0),
        bound.get("dilation", 1),
        bound.get("groups", 1),
        bound.get("transposed", False),
        bound.get("output_padding", 0),
    )


def convolution_parameters(bound: Conv3dArguments) -> tuple[tuple[int, int, int], Padding]:
    """Validate supported configuration and resolve explicit zero padding."""
    if bound.transposed:
        raise NotImplementedError("ConvRot INT8 Conv3D does not support transposed convolution")
    if _triple(bound.output_padding, "output_padding", minimum=0) != (0, 0, 0):
        raise NotImplementedError("ConvRot INT8 Conv3D does not support output_padding")
    if bound.groups != 1:
        raise NotImplementedError("ConvRot INT8 Conv3D requires groups=1")
    if _triple(bound.dilation, "dilation", minimum=1) != (1, 1, 1):
        raise NotImplementedError("ConvRot INT8 Conv3D requires dilation=1")
    stride = _triple(bound.stride, "stride", minimum=1)
    padding = bound.padding
    if isinstance(padding, str):
        if padding == "valid":
            padding = 0
        elif padding == "same":
            if stride != (1, 1, 1):
                raise ValueError("ConvRot INT8 Conv3D padding='same' requires stride=1")
            padding = 1
        else:
            raise ValueError(f"unsupported ConvRot INT8 Conv3D padding {padding!r}")
    time, height, width = _triple(padding, "padding", minimum=0)
    return stride, (width, width, height, height, time, time)


def weight_storage(
    weight: ConvRotInt8Tensor,
) -> tuple[torch.Tensor, torch.Tensor, int, torch.Tensor]:
    """Validate and unpack 5-D static-scale ConvRot INT8 Conv3D weight storage."""
    if not isinstance(weight, ConvRotInt8Tensor) or weight.ndim != 5:
        raise TypeError("ConvRot INT8 Conv3D requires a 5-D ConvRotInt8Tensor weight")
    if weight.act_per_tensor_scale is None:
        raise ValueError("ConvRot INT8 Conv3D requires a static activation scale on the weight")
    return weight.qdata, weight.scale, weight.group_size, weight.act_per_tensor_scale


def _validate_weight(
    weight_qdata: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
    group_size: int,
) -> None:
    if weight_qdata.ndim != 5:
        raise ValueError(f"ConvRot INT8 Conv3D qdata must be 5-D, got {tuple(weight_qdata.shape)}")
    validate_storage(weight_qdata, weight_scale, group_size, torch.float16)
    if bias is not None:
        if bias.layout is not torch.strided:
            raise ValueError("ConvRot INT8 Conv3D bias must use strided layout")
        if tuple(bias.shape) != (weight_qdata.shape[0],) or bias.dtype not in (
            torch.float16,
            torch.float32,
        ):
            raise ValueError(
                "ConvRot INT8 Conv3D bias must be float16/float32 with one value per output channel"
            )
        if bias.device != weight_qdata.device:
            raise ValueError("ConvRot INT8 Conv3D bias must share the weight device")


def _validate_config(
    stride: list[int],
    padding: Padding,
) -> None:
    if len(stride) != 3 or any(type(value) is not int or value <= 0 for value in stride):
        raise ValueError(
            f"ConvRot INT8 Conv3D stride must contain three positive integers, got {stride}"
        )
    if len(padding) != 6 or any(type(value) is not int or value < 0 for value in padding):
        raise ValueError("ConvRot INT8 Conv3D padding must contain six nonnegative integers")


def validate_common(
    input: torch.Tensor,  # noqa: A002
    weight_qdata: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
    group_size: int,
    input_scale: torch.Tensor,
    stride: list[int],
    padding: Padding,
    spatial_reflection: bool,
    residual: torch.Tensor | None,
) -> tuple[int, int, int, int, int]:
    """Validate ConvRot INT8 Conv3D operands and return the expected output shape."""
    if input.ndim != 5:
        raise ValueError(f"ConvRot INT8 Conv3D input must be NCTHW, got {tuple(input.shape)}")
    if input.dtype not in (torch.float16, torch.float32):
        raise ValueError(f"ConvRot INT8 Conv3D input must be float16 or float32, got {input.dtype}")
    if input.layout is not torch.strided:
        raise ValueError("ConvRot INT8 Conv3D input must use strided layout")
    if any(size <= 0 for size in input.shape):
        raise ValueError("ConvRot INT8 Conv3D input dimensions must be positive")
    _validate_weight(weight_qdata, weight_scale, bias, group_size)
    if weight_qdata.shape[4] != input.shape[1]:
        raise ValueError(
            f"ConvRot INT8 Conv3D input has {input.shape[1]} channels, "
            f"but the weight expects {weight_qdata.shape[4]}"
        )
    validate_activation_scale(input_scale, weight_qdata.device)
    _validate_config(stride, padding)
    if spatial_reflection and (
        max(padding[:2]) >= input.shape[4] or max(padding[2:4]) >= input.shape[3]
    ):
        raise ValueError(
            "ConvRot INT8 Conv3D reflection padding must be smaller than height and width"
        )
    if weight_qdata.device != input.device:
        raise ValueError("ConvRot INT8 Conv3D inputs and weight storage must share a device")

    expected_shape = output_shape(
        input.shape,
        weight_qdata.shape[0],
        stride,
        padding,
    )
    if any(size <= 0 for size in expected_shape):
        raise ValueError("ConvRot INT8 Conv3D kernel does not fit the padded input")
    if residual is not None:
        if residual.layout is not torch.strided:
            raise ValueError("ConvRot INT8 Conv3D residual must use strided layout")
        if residual.device != input.device or residual.dtype is not torch.float16:
            raise ValueError("ConvRot INT8 Conv3D residual must be float16 on the input device")
        if tuple(residual.shape) != expected_shape:
            raise ValueError(
                f"ConvRot INT8 Conv3D residual must have shape {expected_shape}, "
                f"got {tuple(residual.shape)}"
            )
    return expected_shape


def validate_norm(
    input: torch.Tensor,  # noqa: A002
    norm_weight: torch.Tensor,
    norm_bias: torch.Tensor,
    norm_groups: int,
    norm_epsilon: float,
) -> None:
    """Validate framewise GroupNorm + SiLU parameters for fused ConvRot INT8 Conv3D."""
    channels = input.shape[1]
    if norm_groups <= 0 or channels % norm_groups:
        raise ValueError(
            f"Framewise GroupNorm groups must divide {channels} channels, got {norm_groups}"
        )
    for name, tensor in (("weight", norm_weight), ("bias", norm_bias)):
        if tuple(tensor.shape) != (channels,):
            raise ValueError(
                f"Framewise GroupNorm {name} must have shape ({channels},), "
                f"got {tuple(tensor.shape)}"
            )
        if tensor.layout is not torch.strided:
            raise ValueError(f"Framewise GroupNorm {name} must use strided layout")
        if tensor.device != input.device or tensor.dtype not in (torch.float16, torch.float32):
            raise ValueError(
                f"Framewise GroupNorm {name} must be float16/float32 on {input.device}"
            )
    validate_positive_finite_float(
        norm_epsilon,
        "Framewise GroupNorm epsilon must be finite and positive",
    )


def validate_optional_norm(
    input: torch.Tensor,  # noqa: A002
    norm_weight: torch.Tensor | None,
    norm_bias: torch.Tensor | None,
    norm_groups: int,
    norm_epsilon: float,
) -> bool:
    """Validate optional framewise GroupNorm arguments and return whether norm is enabled."""
    if norm_weight is None and norm_bias is None and norm_groups == 0:
        return False
    if (
        norm_weight is None
        or norm_bias is None
        or isinstance(norm_groups, bool)
        or norm_groups == 0
    ):
        raise ValueError(
            "ConvRot INT8 Conv3D framewise GroupNorm requires norm_weight, norm_bias, "
            "and positive norm_groups"
        )
    validate_norm(input, norm_weight, norm_bias, norm_groups, norm_epsilon)
    return True


def supports_conv3d_target(device: torch.device) -> bool:
    """Return True when ``device``'s accelerator target supports ConvRot INT8 Conv3D."""
    return device.type == "cuda" and AcceleratorTarget.from_device(device).is_supported


def require_supported_conv3d_device(device: torch.device, *, check_target: bool) -> None:
    """Reject CPU and unsupported GPU targets before launching or mutating."""
    if device.type not in ("cuda", "meta") or (
        check_target and device.type == "cuda" and not supports_conv3d_target(device)
    ):
        raise ValueError(f"ConvRot INT8 Conv3D requires a supported CUDA or ROCm GPU, got {device}")


def validate_inference(tensors: Sequence[torch.Tensor | None]) -> None:
    """Reject autograd at the public boundary, before custom-op redispatch disables it."""
    reject_autograd(*tensors, operator="ConvRot INT8 Conv3D")


__all__ = [
    "Conv3dArguments",
    "bind_conv3d_arguments",
    "convolution_parameters",
    "require_supported_conv3d_device",
    "supports_conv3d_target",
    "validate_common",
    "validate_inference",
    "validate_norm",
    "validate_optional_norm",
    "weight_storage",
]
