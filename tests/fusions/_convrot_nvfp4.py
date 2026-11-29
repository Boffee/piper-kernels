"""ConvRot NVFP4 weight and rotation helpers shared by fusion tests."""

import math

import torch

from piper_kernels.weights.convrot.nvfp4 import ConvRotNVFP4Tensor


def rotate_groups(value: torch.Tensor, group_size: int) -> torch.Tensor:
    """Multiply groups along the final dimension by ConvRot's regular Hadamard."""
    h4 = torch.tensor(
        ((1, 1, 1, -1), (1, 1, -1, 1), (1, -1, 1, 1), (-1, 1, 1, 1)),
        device=value.device,
        dtype=torch.float32,
    )
    matrix = h4
    size = 4
    while size < group_size:
        matrix = torch.kron(matrix, h4)
        size *= 4
    matrix = (matrix / math.sqrt(group_size)).to(dtype=value.dtype)
    grouped = value.reshape(-1, value.shape[-1] // group_size, group_size)
    return torch.matmul(grouped, matrix).reshape(value.shape)


def make_weight(
    dense: torch.Tensor,
    activation_scale: torch.Tensor | None,
    dynamic: bool,
    group_size: int,
    high_first: bool,
) -> ConvRotNVFP4Tensor:
    weight = ConvRotNVFP4Tensor.from_hp(
        dense,
        group_size=group_size,
        compute_per_tensor_scale=True,
        act_per_tensor_scale=activation_scale,
        is_swizzled_scales=True,
        act_quant="dynamic" if dynamic else "static",
    )
    if not high_first:
        return weight
    return ConvRotNVFP4Tensor(
        ((weight.qdata & 0x0F) << 4) | (weight.qdata >> 4),
        weight.scale,
        weight.block_size,
        weight.dtype,
        weight.group_size,
        weight.per_tensor_scale,
        weight.act_per_tensor_scale,
        weight.is_swizzled_scales,
        weight.act_quant,
        high_first=True,
    )
