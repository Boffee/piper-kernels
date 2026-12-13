"""Runtime execution and dispatch helpers for unified 3-D convolution."""

from __future__ import annotations

import torch
from torch.nn import functional

from piper_kernels.weights._convrot.int8.tensor import ConvRotInt8Tensor
from piper_kernels.weights._dispatch import QuantizedWeight

from .convrot.int8 import ops as convrot_ops
from .convrot.int8.contracts import Padding
from .validation import validate_dense_operands, validate_framewise_group_norm


def _apply_framewise_group_norm_silu(
    input: torch.Tensor,  # noqa: A002
    norm_weight: torch.Tensor,
    norm_bias: torch.Tensor,
    norm_groups: int,
    norm_eps: float,
) -> torch.Tensor:
    validate_framewise_group_norm(input, norm_weight, norm_bias, norm_groups, norm_eps)
    batch, channels, frames, height, width = input.shape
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


def run_dense_conv3d(  # noqa: PLR0913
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
) -> torch.Tensor:
    """Validate dense operands and execute PyTorch Conv3D with optional GroupNorm+SiLU/residual."""
    validate_dense_operands(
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


def dispatch_conv3d(  # noqa: PLR0913
    input: torch.Tensor,  # noqa: A002
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    stride: tuple[int, int, int],
    padding: Padding,
    spatial_reflection: bool,
    has_norm: bool,
    norm_weight: torch.Tensor | None,
    norm_bias: torch.Tensor | None,
    norm_groups: int | None,
    norm_eps: float,
    residual: torch.Tensor | None,
) -> torch.Tensor:
    """Route validated Conv3D calls to ConvRot INT8 or dense PyTorch execution."""
    if isinstance(weight, ConvRotInt8Tensor):
        return convrot_ops.run_convrot_int8_conv3d(
            input,
            weight,
            bias,
            stride=stride,
            padding=padding,
            spatial_reflection=spatial_reflection,
            residual=residual,
            norm_weight=norm_weight if has_norm else None,
            norm_bias=norm_bias if has_norm else None,
            norm_groups=norm_groups if (has_norm and norm_groups is not None) else 0,
            norm_epsilon=norm_eps if has_norm else 1e-5,
        )

    if isinstance(weight, QuantizedWeight):
        raise TypeError(f"Conv3D does not support quantized weight type {type(weight).__name__}")

    return run_dense_conv3d(
        input,
        weight,
        bias,
        stride=stride,
        padding=padding,
        spatial_reflection=spatial_reflection,
        norm_weight=norm_weight,
        norm_bias=norm_bias,
        norm_groups=norm_groups,
        norm_eps=norm_eps,
        residual=residual,
    )


__all__ = ["dispatch_conv3d", "run_dense_conv3d"]
