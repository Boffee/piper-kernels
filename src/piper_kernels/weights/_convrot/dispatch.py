"""Host kernel launcher for grouped ConvRot rotation."""

# Triton JITFunction grid launches pass constexprs and compiler kwargs dynamically.
# pyright: reportArgumentType=false, reportCallIssue=false

from __future__ import annotations

import torch

from piper_kernels._triton.runtime import device_context

from .kernels import convrot_rotate_groups_kernel


def rotate_input(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    rotated: torch.Tensor,
    group_size: int,
    *,
    num_warps: int,
) -> None:
    """Materialize a grouped ConvRot transform into caller-owned storage."""
    rows, features = input.shape
    groups_per_row = features // group_size
    with device_context(input.device):
        convrot_rotate_groups_kernel[(rows * groups_per_row,)](
            input,
            rotated,
            features,
            groups_per_row,
            group_size=group_size,
            inverse_sqrt_group=group_size**-0.5,
            num_warps=num_warps,
        )


__all__ = ["rotate_input"]
