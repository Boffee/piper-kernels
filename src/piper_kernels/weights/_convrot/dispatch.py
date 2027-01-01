"""Host kernel launcher for grouped ConvRot rotation."""

# Triton JITFunction grid launches pass constexprs and compiler kwargs dynamically.
# pyright: reportArgumentType=false, reportCallIssue=false

from __future__ import annotations

import math

import torch

from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.runtime import device_context

from .int8.kernels.dequantize import convrot_int8_dequantize_groups_kernel
from .kernels import convrot_rotate_groups_kernel


def dequantize_convrot_int8_out(
    qdata: torch.Tensor,
    scale: torch.Tensor,
    group_size: int,
    out: torch.Tensor,
) -> None:
    """Dequantize and inverse-rotate 2-D, 3-D, or 5-D ConvRot INT8 directly into ``out``."""
    if out.numel() == 0:
        return
    row_width = int(qdata.shape[-1])
    tile_cols = math.gcd(row_width, 256)
    tiles_per_row = row_width // tile_cols
    if qdata.ndim == 2:
        total_flat_rows = int(qdata.shape[0])
        rows_per_slot = total_flat_rows
        q_slot_stride = 0
        s_slot_stride = 0
        spatial_size = 1
    elif qdata.ndim == 3:
        num_slots, rows_per_slot = int(qdata.shape[0]), int(qdata.shape[1])
        total_flat_rows = num_slots * rows_per_slot
        q_slot_stride = int(qdata.stride(0))
        s_slot_stride = int(scale.stride(0))
        spatial_size = 1
    else:
        spatial_size = math.prod(int(d) for d in qdata.shape[1:4])
        total_flat_rows = int(qdata.shape[0]) * spatial_size
        rows_per_slot = total_flat_rows
        q_slot_stride = 0
        s_slot_stride = 0

    fence_opts = lds_only_fence_options(qdata.device)
    with device_context(qdata.device):
        convrot_int8_dequantize_groups_kernel[(total_flat_rows * tiles_per_row,)](
            qdata,
            scale,
            out,
            row_width,
            rows_per_slot,
            tiles_per_row,
            q_slot_stride,
            s_slot_stride,
            tile_cols=tile_cols,
            group_size=group_size,
            spatial_size=spatial_size,
            num_warps=4,
            **fence_opts,
        )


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
    fence_opts = lds_only_fence_options(input.device)
    with device_context(input.device):
        convrot_rotate_groups_kernel[(rows * groups_per_row,)](
            input,
            rotated,
            features,
            groups_per_row,
            group_size=group_size,
            num_warps=num_warps,
            **fence_opts,
        )


__all__ = [
    "dequantize_convrot_int8_out",
    "rotate_input",
]
