"""Portable PyTorch reference implementations for ConvRot Trellis linear."""

import torch

from piper_kernels._validation import autocast_disabled
from piper_kernels.ops._linear._common import empty_linear_output
from piper_kernels.ops._linear.convrot.int8 import reference as int8_reference
from piper_kernels.weights.trellis._reference import decode_variable_rows_reference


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
    with autocast_disabled(input.device):
        qdata = decode_variable_rows_reference(bitstreams, block_scales, row_offsets, block_size)
        return int8_reference.linear(input, qdata, scale, group_size, bias)


__all__ = ["linear_w8a8"]
