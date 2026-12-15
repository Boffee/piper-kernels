"""Pure-Python stride, padding, GroupNorm, and unquantized operand validation for ``conv3d``."""

from __future__ import annotations

from typing import Literal, cast

import torch

from piper_kernels._validation import validate_positive_finite_float

from .convrot.int8.contracts import Padding

type SpatialPaddingMode = Literal["zeros", "reflect"]


def _normalize_stride(stride: int | tuple[int, int, int]) -> tuple[int, int, int]:
    """Validate and normalize Conv3D stride to a positive 3-tuple ``(T, H, W)``."""
    if type(stride) is int:
        values: tuple[object, ...] = (stride, stride, stride)
    elif isinstance(stride, (tuple, list)):
        values = tuple(stride)
    else:
        raise TypeError("Conv3D stride must be an integer or a 3-tuple of integers")
    if len(values) != 3 or any(type(item) is not int or item <= 0 for item in values):
        raise ValueError(f"Conv3D stride must contain three positive integers, got {stride!r}")
    return values


def _normalize_padding(
    padding: int | tuple[int, int, int] | Padding,
) -> Padding:
    """Resolve ``int``, 3-tuple ``(T, H, W)``, or ``F.pad`` 6-tuple to 6-tuple order."""
    if type(padding) is int:
        if padding < 0:
            raise ValueError(f"Conv3D padding must be nonnegative, got {padding!r}")
        return (padding, padding, padding, padding, padding, padding)
    if not isinstance(padding, (tuple, list)):
        raise TypeError(
            "Conv3D padding must be an integer, a 3-tuple (T, H, W), or a 6-tuple "
            "(W_left, W_right, H_top, H_bottom, T_front, T_back)"
        )
    values = tuple(padding)
    if len(values) not in (3, 6):
        raise ValueError(
            "Conv3D padding must be an integer, a 3-tuple (T, H, W), or a 6-tuple "
            f"(W_left, W_right, H_top, H_bottom, T_front, T_back), got {padding!r}"
        )
    if any(type(item) is not int or item < 0 for item in values):
        raise ValueError(f"Conv3D padding entries must be nonnegative integers, got {padding!r}")
    if len(values) == 3:
        pad_t, pad_h, pad_w = values
        return (pad_w, pad_w, pad_h, pad_h, pad_t, pad_t)
    return cast(Padding, values)


def _validate_pre_conv_options(
    norm_weight: torch.Tensor | None,
    norm_bias: torch.Tensor | None,
    norm_groups: int | None,
    activation: Literal["silu"] | None,
) -> None:
    """Validate optional framewise GroupNorm + SiLU coupling."""
    if activation is not None and activation != "silu":
        raise ValueError(f"Conv3D activation must be 'silu' or None, got {activation!r}")
    present = (norm_weight is not None, norm_bias is not None, norm_groups is not None)
    if any(present) and not all(present):
        raise ValueError(
            "Conv3D framewise GroupNorm requires norm_weight, norm_bias, and norm_groups together"
        )
    has_norm = all(present)
    if has_norm and activation != "silu":
        raise ValueError("Conv3D framewise GroupNorm requires activation='silu'")
    if not has_norm and activation is not None:
        raise ValueError(
            "Conv3D activation='silu' requires norm_weight, norm_bias, and norm_groups"
        )
    if has_norm and (isinstance(norm_groups, bool) or type(norm_groups) is not int):
        raise TypeError("Conv3D norm_groups must be an integer")


def validate_conv3d_options(  # noqa: PLR0913
    input: torch.Tensor,  # noqa: A002 - match torch.nn.functional.conv3d
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    stride: int | tuple[int, int, int],
    padding: int | tuple[int, int, int] | Padding,
    spatial_padding_mode: SpatialPaddingMode,
    norm_weight: torch.Tensor | None,
    norm_bias: torch.Tensor | None,
    norm_groups: int | None,
    activation: Literal["silu"] | None,
    residual: torch.Tensor | None,
) -> tuple[tuple[int, int, int], Padding, bool]:
    """Validate front-door Conv3D tensor types, stride, padding, and pre-conv options."""
    if not isinstance(input, torch.Tensor):
        raise TypeError("Conv3D input must be a torch.Tensor")
    if not isinstance(weight, torch.Tensor):
        raise TypeError("Conv3D weight must be a torch.Tensor")
    if bias is not None and not isinstance(bias, torch.Tensor):
        raise TypeError("Conv3D bias must be a torch.Tensor or None")
    if residual is not None and not isinstance(residual, torch.Tensor):
        raise TypeError("Conv3D residual must be a torch.Tensor or None")
    if norm_weight is not None and not isinstance(norm_weight, torch.Tensor):
        raise TypeError("Conv3D norm_weight must be a torch.Tensor or None")
    if norm_bias is not None and not isinstance(norm_bias, torch.Tensor):
        raise TypeError("Conv3D norm_bias must be a torch.Tensor or None")

    stride_tuple = _normalize_stride(stride)
    pads = _normalize_padding(padding)
    if spatial_padding_mode not in ("zeros", "reflect"):
        raise ValueError(
            f"Conv3D spatial_padding_mode must be 'zeros' or 'reflect', "
            f"got {spatial_padding_mode!r}"
        )
    spatial_reflection = spatial_padding_mode == "reflect" and any(pads[:4])
    _validate_pre_conv_options(norm_weight, norm_bias, norm_groups, activation)
    return stride_tuple, pads, spatial_reflection


def validate_unquantized_operands(  # noqa: PLR0912, PLR0913
    input: torch.Tensor,  # noqa: A002
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    stride: tuple[int, int, int],
    padding: Padding,
    spatial_reflection: bool,
    norm_weight: torch.Tensor | None,
    norm_bias: torch.Tensor | None,
    norm_groups: int | None,
    norm_eps: float,
    residual: torch.Tensor | None,
) -> None:
    """Validate ranks, devices, dtypes, padding, GroupNorm, and residual for unquantized Conv3D."""
    if input.ndim != 5 or input.layout is not torch.strided or not input.is_floating_point():
        raise ValueError(
            f"Conv3D input must be a 5-D strided floating-point tensor, got {tuple(input.shape)} "
            f"({input.dtype})"
        )
    if any(size <= 0 for size in input.shape):
        raise ValueError("Conv3D input dimensions must be positive")
    if weight.ndim != 5 or weight.layout is not torch.strided or not weight.is_floating_point():
        raise ValueError(
            f"Conv3D weight must be a 5-D strided floating-point tensor, got {tuple(weight.shape)} "
            f"({weight.dtype})"
        )
    if any(size <= 0 for size in weight.shape):
        raise ValueError("Conv3D weight dimensions must be positive")
    if weight.device != input.device:
        raise ValueError("Conv3D input and weight must share a device")
    if weight.shape[1] != input.shape[1]:
        raise ValueError(
            f"Conv3D input has {input.shape[1]} channels, but weight expects {weight.shape[1]}"
        )
    if bias is not None and (
        bias.layout is not torch.strided
        or not bias.is_floating_point()
        or tuple(bias.shape) != (weight.shape[0],)
        or bias.device != input.device
    ):
        raise ValueError(
            "Conv3D bias must be a strided floating-point tensor on the input device with one "
            "value per output channel"
        )
    if spatial_reflection and (
        max(padding[:2]) >= input.shape[4] or max(padding[2:4]) >= input.shape[3]
    ):
        raise ValueError("Conv3D reflection padding must be smaller than height and width")

    expected_shape = (
        input.shape[0],
        weight.shape[0],
        (input.shape[2] + padding[4] + padding[5] - weight.shape[2]) // stride[0] + 1,
        (input.shape[3] + padding[2] + padding[3] - weight.shape[3]) // stride[1] + 1,
        (input.shape[4] + padding[0] + padding[1] - weight.shape[4]) // stride[2] + 1,
    )
    if any(size <= 0 for size in expected_shape):
        raise ValueError("Conv3D kernel does not fit the padded input")
    if residual is not None:
        if (
            residual.layout is not torch.strided
            or not residual.is_floating_point()
            or residual.device != input.device
        ):
            raise ValueError("Conv3D residual must be a strided floating-point tensor on device")
        if tuple(residual.shape) != expected_shape:
            raise ValueError(
                f"Conv3D residual must have shape {expected_shape}, got {tuple(residual.shape)}"
            )
    if norm_weight is not None:
        assert norm_bias is not None
        assert norm_groups is not None
        _validate_framewise_group_norm(input, norm_weight, norm_bias, norm_groups, norm_eps)


def _validate_framewise_group_norm(
    input: torch.Tensor,  # noqa: A002
    norm_weight: torch.Tensor,
    norm_bias: torch.Tensor,
    norm_groups: int,
    norm_eps: float,
) -> None:
    """Validate unquantized framewise GroupNorm groups, affine tensors, and epsilon."""
    channels = input.shape[1]
    if norm_groups <= 0 or channels % norm_groups != 0:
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
        if tensor.device != input.device or not tensor.is_floating_point():
            raise ValueError(f"Framewise GroupNorm {name} must be floating-point on {input.device}")
    validate_positive_finite_float(
        norm_eps,
        "Framewise GroupNorm epsilon must be finite and positive",
    )


__all__ = ["SpatialPaddingMode", "validate_conv3d_options", "validate_unquantized_operands"]
