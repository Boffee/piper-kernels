"""Portable rotation primitives shared by ConvRot storage formats."""

import math

import torch
from torch._guards import detect_fake_mode

from piper_kernels._triton import runtime
from piper_kernels.weights._convrot.dispatch import rotate_input

SUPPORTED_GROUP_SIZES = (16, 64, 256)


def validate_group_size(group_size: int) -> int:
    """Validate and concretize a regular block-Hadamard group size supported by ConvRot."""
    if not isinstance(group_size, bool):
        for supported in SUPPORTED_GROUP_SIZES:
            if group_size == supported:
                return supported
    supported_list = ", ".join(map(str, SUPPORTED_GROUP_SIZES))
    raise ValueError(f"ConvRot group size must be one of {supported_list}, got {group_size}")


def _rotate_groups_butterfly(value: torch.Tensor, group_size: int) -> torch.Tensor:
    """Apply factorized H4 butterfly stages without materializing a dense matrix."""
    features = value.shape[-1]
    compute = value.float() if value.dtype in (torch.float16, torch.bfloat16) else value
    rotated = compute.reshape(math.prod(value.shape[:-1]), features // group_size, group_size)
    stride = 1
    while stride < group_size:
        stage = rotated.reshape(
            *rotated.shape[:-1],
            group_size // (4 * stride),
            4,
            stride,
        )
        # Scale by 0.5 per H4 stage and pair additions identically to
        # weights/_convrot/kernels.py:rotate_hadamard_stage(..., normalize=True)
        # so FP32 values near FLT_MAX do not overflow before final normalization.
        first, second, third, fourth = (stage * 0.5).unbind(-2)
        p = first + second
        q = first - second
        r = third + fourth
        s = third - fourth
        rotated = torch.stack((p + s, p - s, q + r, r - q), dim=-2).reshape(rotated.shape)
        stride *= 4
    return rotated.to(dtype=value.dtype).reshape(value.shape)


def rotate_groups(value: torch.Tensor, group_size: int) -> torch.Tensor:
    """Multiply groups along the final dimension by ConvRot's regular Hadamard."""
    validate_group_size(group_size)
    features = value.shape[-1]
    if features % group_size:
        raise ValueError(
            f"ConvRot feature dimension {features} is not divisible by group size {group_size}"
        )
    if (
        value.device.type == "cuda"
        and value.dtype is torch.float32
        and value.numel() > 0
        and not value.requires_grad
        and not torch.compiler.is_compiling()
        and detect_fake_mode() is None
        and runtime.supports_device(value.device)
    ):
        flat = value.reshape(-1, features).resolve_neg().contiguous()
        rotated = torch.empty_like(flat)
        rotate_input(flat, rotated, group_size, num_warps=4)
        return rotated.reshape(value.shape)
    return _rotate_groups_butterfly(value, group_size)
