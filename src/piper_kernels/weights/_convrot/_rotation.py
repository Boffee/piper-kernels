"""Portable rotation primitives shared by ConvRot storage formats."""

from __future__ import annotations

import math

import torch

from piper_kernels._triton import runtime
from piper_kernels._validation import is_fake_or_compiling
from piper_kernels.weights._convrot.dispatch import rotate_input
from piper_kernels.weights._convrot.validation import validate_group_size


def _rotate_groups_butterfly(
    value: torch.Tensor,
    group_size: int,
    *,
    out_dtype: torch.dtype,
) -> torch.Tensor:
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
    return rotated.to(dtype=out_dtype).reshape(value.shape)


def rotate_groups(
    value: torch.Tensor,
    group_size: int,
    *,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Multiply groups along the final dimension by ConvRot's regular Hadamard."""
    validate_group_size(group_size)
    features = value.shape[-1]
    if features % group_size:
        raise ValueError(
            f"ConvRot feature dimension {features} is not divisible by group size {group_size}"
        )
    out_dtype = value.dtype if dtype is None else dtype
    if (
        value.device.type == "cuda"
        and out_dtype is torch.float32
        and value.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and value.numel() > 0
        and not value.requires_grad
        and not is_fake_or_compiling((value,))
        and runtime.supports_device(value.device)
    ):
        flat = value.reshape(-1, features).resolve_neg().contiguous()
        rotated = torch.empty(flat.shape, dtype=out_dtype, device=flat.device)
        rotate_input(flat, rotated, group_size, num_warps=4)
        return rotated.reshape(value.shape)
    return _rotate_groups_butterfly(value, group_size, out_dtype=out_dtype)


__all__ = ["rotate_groups"]
