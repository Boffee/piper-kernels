"""Portable ConvRot INT8 high-precision weight quantization."""

from __future__ import annotations

import torch

from piper_kernels._validation import autocast_disabled, in_fake_mode
from piper_kernels.weights._convrot._quantization import dynamic_quantize_rows
from piper_kernels.weights._convrot._rotation import rotate_groups
from piper_kernels.weights._convrot.int8.validation import validate_conv3d_channels
from piper_kernels.weights._convrot.validation import validate_hp_weight


def quantize_weight(
    weight: torch.Tensor,
    group_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a linear, stacked 3-D, or OI-DHW convolution weight per output channel."""
    validate_hp_weight(weight, group_size, ndims=(2, 3, 5))
    if weight.ndim == 3:
        is_concrete = not in_fake_mode((weight,))
        if is_concrete and not bool(torch.isfinite(weight).all()):
            raise ValueError("cannot quantize non-finite ConvRot INT8 weights")
        if weight.numel() == 0:
            return (
                weight.new_empty(weight.shape, dtype=torch.int8),
                weight.new_empty((weight.shape[0], weight.shape[1], 1), dtype=torch.float32),
            )
        with autocast_disabled(weight.device):
            qdata, scale = dynamic_quantize_rows(rotate_groups(weight.float(), group_size))
        if is_concrete and not bool(torch.isfinite(scale).all()):
            raise ValueError("ConvRot INT8 quantization produced non-finite scales")
        return qdata.contiguous(), scale.contiguous()
    if weight.ndim == 5:
        if tuple(weight.shape[2:]) != (3, 3, 3) or weight.shape[0] <= 0:
            raise ValueError("ConvRot INT8 Conv3D weight must have shape [out, in, 3, 3, 3]")
        validate_conv3d_channels(weight.shape[1])
        channels_last = weight.permute(0, 2, 3, 4, 1).to(
            dtype=torch.float32, memory_format=torch.contiguous_format
        )
        rotated = rotate_groups(channels_last, group_size)
        qdata, scale = dynamic_quantize_rows(rotated.flatten(1))
        return qdata.view_as(rotated), scale
    return dynamic_quantize_rows(rotate_groups(weight.float(), group_size))


__all__ = ["quantize_weight"]
