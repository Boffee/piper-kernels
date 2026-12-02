"""Unified 3-D convolution operator across dense and quantized weights."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Literal, TypeGuard, cast

import torch
from torch.nn import functional

from piper_kernels._validation import validate_positive_finite_float
from piper_kernels.weights._dispatch import QuantizedWeight

if TYPE_CHECKING:
    from piper_kernels.weights.convrot.int8 import ConvRotInt8Tensor

type SpatialPaddingMode = Literal["zeros", "reflect"]
type _Conv3dActivation = Literal["silu"]
type Padding6 = tuple[int, int, int, int, int, int]


def _is_convrot_int8(weight: object) -> TypeGuard[ConvRotInt8Tensor]:
    module = sys.modules.get("piper_kernels.weights.convrot.int8.tensor")
    if module is None:
        return False
    cls = getattr(module, "ConvRotInt8Tensor", None)
    return isinstance(cls, type) and isinstance(weight, cls)


def _normalize_stride(stride: int | tuple[int, int, int]) -> tuple[int, int, int]:
    if type(stride) is int:
        values: tuple[object, ...] = (stride, stride, stride)
    elif isinstance(stride, (tuple, list)):
        values = tuple(stride)
    else:
        raise TypeError("Conv3D stride must be an integer or a 3-tuple of integers")
    if len(values) != 3 or any(type(item) is not int or item <= 0 for item in values):
        raise ValueError(f"Conv3D stride must contain three positive integers, got {stride!r}")
    return cast(tuple[int, int, int], values)


def _normalize_padding(
    padding: int | tuple[int, int, int] | Padding6,
) -> Padding6:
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
        pad_t, pad_h, pad_w = cast(tuple[int, int, int], values)
        return (pad_w, pad_w, pad_h, pad_h, pad_t, pad_t)
    return cast(Padding6, values)


def _validate_pre_conv_options(
    norm_weight: torch.Tensor | None,
    norm_bias: torch.Tensor | None,
    norm_groups: int | None,
    activation_fn: _Conv3dActivation | None,
) -> bool:
    if activation_fn is not None and activation_fn != "silu":
        raise ValueError(f"Conv3D activation_fn must be 'silu' or None, got {activation_fn!r}")
    present = (norm_weight is not None, norm_bias is not None, norm_groups is not None)
    if any(present) and not all(present):
        raise ValueError(
            "Conv3D framewise GroupNorm requires norm_weight, norm_bias, and norm_groups together"
        )
    has_norm = all(present)
    if has_norm and activation_fn != "silu":
        raise ValueError("Conv3D framewise GroupNorm requires activation_fn='silu'")
    if not has_norm and activation_fn is not None:
        raise ValueError(
            "Conv3D activation_fn='silu' requires norm_weight, norm_bias, and norm_groups"
        )
    if has_norm and (isinstance(norm_groups, bool) or type(norm_groups) is not int):
        raise TypeError("Conv3D norm_groups must be an integer")
    return has_norm


def _validate_dense_operands(
    input: torch.Tensor,  # noqa: A002
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    stride: tuple[int, int, int],
    padding: Padding6,
    spatial_reflection: bool,
    residual: torch.Tensor | None,
) -> None:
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


def _apply_framewise_group_norm_silu(
    input: torch.Tensor,  # noqa: A002
    norm_weight: torch.Tensor,
    norm_bias: torch.Tensor,
    norm_groups: int,
    norm_eps: float,
) -> torch.Tensor:
    batch, channels, frames, height, width = input.shape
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
    norm_dtype = torch.promote_types(
        input.dtype,
        torch.promote_types(norm_weight.dtype, norm_bias.dtype),
    )
    if norm_dtype in (torch.float16, torch.bfloat16):
        norm_dtype = torch.float32
    # Fold frames into batch so GroupNorm normalizes each frame over (C // G, H, W).
    x_frames = input.permute(0, 2, 1, 3, 4).reshape(batch * frames, channels, height, width)
    x_frames = functional.group_norm(
        x_frames.to(dtype=norm_dtype),
        norm_groups,
        norm_weight.to(dtype=norm_dtype),
        norm_bias.to(dtype=norm_dtype),
        norm_eps,
    )
    x_frames = functional.silu(x_frames).to(dtype=input.dtype)
    return x_frames.reshape(batch, frames, channels, height, width).permute(0, 2, 1, 3, 4)


def _dense_conv3d(  # noqa: PLR0913
    input: torch.Tensor,  # noqa: A002
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    stride: tuple[int, int, int],
    padding: Padding6,
    spatial_reflection: bool,
    norm_weight: torch.Tensor | None,
    norm_bias: torch.Tensor | None,
    norm_groups: int | None,
    norm_eps: float,
    residual: torch.Tensor | None,
) -> torch.Tensor:
    _validate_dense_operands(
        input,
        weight,
        bias,
        stride=stride,
        padding=padding,
        spatial_reflection=spatial_reflection,
        residual=residual,
    )
    x = input
    if norm_weight is not None:
        assert norm_bias is not None
        assert norm_groups is not None
        x = _apply_framewise_group_norm_silu(x, norm_weight, norm_bias, norm_groups, norm_eps)

    if spatial_reflection:
        x = functional.pad(x, (*padding[:4], 0, 0), mode="reflect")
        if any(padding[4:]):
            x = functional.pad(x, (0, 0, 0, 0, *padding[4:]))
        out = functional.conv3d(x, weight, bias, stride=stride, padding=0)
    elif padding[0] == padding[1] and padding[2] == padding[3] and padding[4] == padding[5]:
        out = functional.conv3d(
            x, weight, bias, stride=stride, padding=(padding[4], padding[2], padding[0])
        )
    else:
        x = functional.pad(x, padding)
        out = functional.conv3d(x, weight, bias, stride=stride, padding=0)

    if residual is not None:
        out = out + residual
    return out


def conv3d(  # noqa: PLR0913
    input: torch.Tensor,  # noqa: A002 - match torch.nn.functional.conv3d
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    stride: int | tuple[int, int, int] = (1, 1, 1),
    padding: int | tuple[int, int, int] | Padding6 = (0, 0, 0),
    spatial_padding_mode: SpatialPaddingMode = "zeros",
    norm_weight: torch.Tensor | None = None,
    norm_bias: torch.Tensor | None = None,
    norm_groups: int | None = None,
    norm_eps: float = 1e-5,
    activation_fn: _Conv3dActivation | None = None,
    residual: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply a 3-D convolution across dense floating-point or quantized weights.

    Supports dense 5-D floating-point ``torch.Tensor`` weights (with autograd) and
    static-scale 5-D ``ConvRotInt8Tensor`` weights (inference-only on supported
    CUDA/ROCm GPUs, returning ``float16``).

    ``padding`` follows PyTorch conventions:
    - ``int``: symmetric padding on all six faces ``(p, p, p, p, p, p)``.
    - 3-tuple ``(T, H, W)``: symmetric padding per axis matching ``F.conv3d``.
    - 6-tuple ``(W_left, W_right, H_top, H_bottom, T_front, T_back)``: explicit
      asymmetric padding matching ``F.pad`` (e.g. ``(1, 1, 1, 1, 2, 0)`` for causal
      3x3x3 video convolution with spatial borders).

    Temporal borders always zero-pad; spatial borders use ``spatial_padding_mode``
    (``"zeros"`` or ``"reflect"``). Optionally fuses framewise GroupNorm + SiLU
    (normalizing each ``(N, T)`` frame over ``(C // norm_groups, H, W)``) when
    ``norm_weight``, ``norm_bias``, ``norm_groups``, and ``activation_fn="silu"``
    are supplied together, and optionally adds ``residual`` to the output.
    """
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
    has_norm = _validate_pre_conv_options(norm_weight, norm_bias, norm_groups, activation_fn)

    if _is_convrot_int8(weight):
        from .convrot.int8 import _ops as convrot_ops  # noqa: PLC0415

        if weight.ndim != 5:
            raise TypeError("ConvRot INT8 Conv3D requires a 5-D ConvRotInt8Tensor weight")
        if weight.act_per_tensor_scale is None:
            raise ValueError("ConvRot INT8 Conv3D requires a static activation scale on the weight")
        qdata = weight.qdata
        scale = weight.scale
        group_size = weight.group_size
        input_scale = weight.act_per_tensor_scale
        convrot_ops._validate_inference(
            (weight, input, scale, input_scale, bias, residual, norm_weight, norm_bias)
        )
        stride_list = list(stride_tuple)
        convrot_ops._validate_common(
            input,
            qdata,
            scale,
            bias,
            group_size,
            input_scale,
            stride_list,
            pads,
            spatial_reflection,
            residual,
        )
        if has_norm:
            assert norm_weight is not None
            assert norm_bias is not None
            assert norm_groups is not None
            convrot_ops._validate_norm(input, norm_weight, norm_bias, norm_groups, norm_eps)
            return convrot_ops._conv3d_op(
                input,
                qdata,
                scale,
                bias,
                group_size,
                input_scale,
                stride_list,
                list(pads),
                spatial_reflection,
                residual,
                norm_weight,
                norm_bias,
                norm_groups,
                norm_eps,
            )
        return convrot_ops._conv3d_op(
            input,
            qdata,
            scale,
            bias,
            group_size,
            input_scale,
            stride_list,
            list(pads),
            spatial_reflection,
            residual,
        )

    if isinstance(weight, QuantizedWeight):
        raise TypeError(f"Conv3D does not support quantized weight type {type(weight).__name__}")

    return _dense_conv3d(
        input,
        weight,
        bias,
        stride=stride_tuple,
        padding=pads,
        spatial_reflection=spatial_reflection,
        norm_weight=norm_weight,
        norm_bias=norm_bias,
        norm_groups=norm_groups,
        norm_eps=norm_eps,
        residual=residual,
    )


__all__ = ["SpatialPaddingMode", "conv3d"]
