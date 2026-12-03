"""Portable PyTorch reference implementations for ConvRot Trellis linear."""

import math

import torch

from piper_kernels.ops._linear._dispatch import empty_linear_output
from piper_kernels.ops._linear.convrot.int8 import reference as int8_reference
from piper_kernels.weights._convrot._rotation import rotate_groups
from piper_kernels.weights.trellis._layout import TrellisLayout
from piper_kernels.weights.trellis._reference import (
    decode_reference,
    decode_variable_rows_reference,
)


def _decode_trellis_qdata(
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    row_offsets: torch.Tensor | None,
    block_size: int,
) -> torch.Tensor:
    out_features, blocks_per_row = block_scales.shape
    in_features = blocks_per_row * block_size
    if row_offsets is None:
        layout = TrellisLayout.from_storage(block_size, bitstreams.shape[2])
        return decode_reference(bitstreams, block_scales, layout).reshape(out_features, in_features)
    return decode_variable_rows_reference(bitstreams, block_scales, row_offsets, block_size)


def linear_a16(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_offsets: torch.Tensor | None,
    bias: torch.Tensor | None,
    block_size: int,
    group_size: int,
) -> torch.Tensor:
    """Portable FP32-rotated A16 reference for ConvRot Trellis linear."""
    out_features, blocks_per_row = block_scales.shape
    in_features = blocks_per_row * block_size
    empty = empty_linear_output(input, out_features, in_features, bias)
    if empty is not None:
        return empty

    leading_shape = input.shape[:-1]
    rows = math.prod(leading_shape)
    with torch.amp.autocast(input.device.type, enabled=False):
        qdata = _decode_trellis_qdata(bitstreams, block_scales, row_offsets, block_size)
        rotated = rotate_groups(input.reshape(rows, in_features).float(), group_size)
        accumulated = torch.matmul(rotated, qdata.float().T)
        accumulated.mul_(scale.reshape(1, out_features).to(torch.float32))
        if bias is not None:
            accumulated.add_(bias.to(torch.float32))
    return accumulated.to(input.dtype).reshape(*leading_shape, out_features)


def linear_w8a8_prepared(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_offsets: torch.Tensor | None,
    bias: torch.Tensor | None,
    block_size: int,
    logical_dtype: torch.dtype,
) -> torch.Tensor:
    """Portable W8A8 reference for an already rotated and quantized INT8 input."""
    out_features, blocks_per_row = block_scales.shape
    in_features = blocks_per_row * block_size
    leading_shape = input_qdata.shape[:-1]
    if math.prod(leading_shape) == 0 or out_features == 0:
        return input_qdata.new_empty((*leading_shape, out_features), dtype=logical_dtype)
    if in_features == 0:
        if bias is None:
            return input_qdata.new_zeros((*leading_shape, out_features), dtype=logical_dtype)
        return bias.to(logical_dtype).expand(*leading_shape, out_features).clone()
    with torch.amp.autocast(input_qdata.device.type, enabled=False):
        qdata = _decode_trellis_qdata(bitstreams, block_scales, row_offsets, block_size)
        return int8_reference.linear_prepared(
            input_qdata,
            input_scale,
            qdata,
            scale,
            logical_dtype,
            bias,
        )


def linear_w8a8(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_offsets: torch.Tensor | None,
    bias: torch.Tensor | None,
    block_size: int,
    group_size: int,
) -> torch.Tensor:
    """Portable W8A8 reference matching decoded ``ConvRotInt8Tensor`` linear."""
    out_features, blocks_per_row = block_scales.shape
    in_features = blocks_per_row * block_size
    empty = empty_linear_output(input, out_features, in_features, bias)
    if empty is not None:
        return empty
    with torch.amp.autocast(input.device.type, enabled=False):
        qdata = _decode_trellis_qdata(bitstreams, block_scales, row_offsets, block_size)
        return int8_reference.linear(input, qdata, scale, group_size, bias)


__all__ = ["linear_a16", "linear_w8a8", "linear_w8a8_prepared"]
