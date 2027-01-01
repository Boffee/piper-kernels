"""Host kernel launcher for grouped ConvRot rotation."""

# Triton JITFunction grid launches pass constexprs and compiler kwargs dynamically.
# pyright: reportArgumentType=false, reportCallIssue=false

from __future__ import annotations

import math

import torch

from piper_kernels._triton import runtime
from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.grid import select_row_tile_config, supports_warp32_rotation
from piper_kernels._triton.runtime import device_context
from piper_kernels._triton.targets import AcceleratorTarget

from .int8.kernels.dequantize import convrot_int8_dequantize_groups_kernel
from .kernels.rotate import convrot_rotate_groups_kernel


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
    tile_cols, num_warps = select_row_tile_config(row_width)
    tiles_per_row = runtime.cdiv(row_width, tile_cols)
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

    target = AcceleratorTarget.from_device(qdata.device)
    use_warp32 = supports_warp32_rotation(target, tile_cols, group_size)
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
            use_warp32=use_warp32,
            accelerator_backend=target.backend,
            num_warps=num_warps,
            **lds_only_fence_options(target),
        )


def rotate_input(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    rotated: torch.Tensor,
    group_size: int,
) -> None:
    """Materialize a grouped ConvRot transform into caller-owned storage."""
    if input.numel() == 0:
        return
    rows, features = int(input.shape[0]), int(input.shape[1])
    tile_cols, num_warps = select_row_tile_config(features)
    tiles_per_row = runtime.cdiv(features, tile_cols)
    target = AcceleratorTarget.from_device(input.device)
    use_warp32 = supports_warp32_rotation(target, tile_cols, group_size)
    with device_context(input.device):
        convrot_rotate_groups_kernel[(rows * tiles_per_row,)](
            input,
            rotated,
            features,
            tiles_per_row,
            tile_cols=tile_cols,
            group_size=group_size,
            use_warp32=use_warp32,
            accelerator_backend=target.backend,
            num_warps=num_warps,
            **lds_only_fence_options(target),
        )


__all__ = [
    "dequantize_convrot_int8_out",
    "rotate_input",
]
