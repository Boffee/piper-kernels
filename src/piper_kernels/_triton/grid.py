"""Cross-vendor host grid-geometry and launch-configuration helpers."""

from __future__ import annotations

from typing import overload

import torch

from ._amd.grid import dodge_rdna4_wave_cliff
from .targets import MAX_GRID_DIM_Y, AcceleratorTarget

_WARP32_GROUP_SIZES = (16, 64, 256)
_WARP32_BLOCK_ELEMS = 256
_MAX_WARP32_BLOCK_ELEMS = 4096
_MAX_WARP32_ROW_CHUNKS = 8
_MAX_WARP32_ROW_WIDTH = 8192

_FUSED_ROW_MAX_WIDTH = 8192


def select_block_grid(
    tensor: torch.Tensor,
    blocks: int,
    *,
    cols_per_program: int = 1,
) -> tuple[tuple[int, int, int], int]:
    """Order inner grid axes ``(blocks, col_blocks, batch)`` by dim-1 vs. dim-2 stride.

    For a rank >= 3 tensor shaped ``[batch, cols, seq, ...]``, places ``col_blocks`` on
    ``gridDim.x`` (returning ``cols_inner=1``) when dim 1 has tighter stride than dim 2
    and ``blocks`` fits within CUDA's 65,535 ``gridDim.y`` limit.
    """
    batch, cols = tensor.shape[0], tensor.shape[1]
    col_blocks = (cols + cols_per_program - 1) // cols_per_program
    cols_inner = int(
        col_blocks > 1 and blocks <= MAX_GRID_DIM_Y and tensor.stride(2) > tensor.stride(1)
    )
    grid = (col_blocks, blocks, batch) if cols_inner else (blocks, col_blocks, batch)
    return grid, cols_inner


def supports_warp32_rotation(
    target: AcceleratorTarget,
    block_size: int,
    group_size: int,
) -> bool:
    """Return whether ``block_size`` maps 1:1 to 32-lane warp/wave ConvRot on ``target``."""
    return (
        target.is_known_architecture
        and group_size in _WARP32_GROUP_SIZES
        and _WARP32_BLOCK_ELEMS <= block_size <= _MAX_WARP32_BLOCK_ELEMS
        and (block_size & (block_size - 1)) == 0
    )


def warp32_row_chunks(
    target: AcceleratorTarget,
    hidden_size: int,
    num_warps: int,
    group_size: int,
) -> int:
    """Return single-pass chunk count ``1..8`` for ``convrot_quantize_row_warp32``, or ``0``."""
    block_size = num_warps * _WARP32_BLOCK_ELEMS
    if (
        group_size <= 0
        or hidden_size <= 0
        or hidden_size > _MAX_WARP32_ROW_WIDTH
        or not supports_warp32_rotation(target, block_size, group_size)
    ):
        return 0
    chunks = (hidden_size + block_size - 1) // block_size
    return chunks if chunks <= _MAX_WARP32_ROW_CHUNKS else 0


def warp32_num_warps(block_size: int) -> int:
    """Return concrete ``block_size // 256`` warps (literal ints for Dynamo tracing)."""
    if block_size <= 256:
        return 1
    if block_size <= 512:
        return 2
    if block_size <= 1024:
        return 4
    if block_size <= 2048:
        return 8
    return 16


def select_row_tile_config(row_width: int) -> tuple[int, int]:
    """Return ``(tile_cols, num_warps)`` maintaining 8 elements/lane on 32-lane warps/waves."""
    if row_width <= 256:
        return 256, 1
    if row_width <= 512:
        return 512, 2
    return 1024, 4


@overload
def warp32_launch_config(
    target: AcceleratorTarget,
    rows: int,
    block_size: int,
    group_size: int,
    *,
    default_num_warps: int,
    num_wgps: int = 0,
) -> tuple[bool, int, int]: ...


@overload
def warp32_launch_config(
    target: AcceleratorTarget,
    rows: torch.SymInt,
    block_size: int,
    group_size: int,
    *,
    default_num_warps: int,
    num_wgps: int = 0,
) -> tuple[bool, int, torch.SymInt]: ...


@overload
def warp32_launch_config(
    target: AcceleratorTarget,
    rows: int | torch.SymInt,
    block_size: int,
    group_size: int,
    *,
    default_num_warps: int,
    num_wgps: int = 0,
) -> tuple[bool, int, int | torch.SymInt]: ...


def warp32_launch_config(
    target: AcceleratorTarget,
    rows: int | torch.SymInt,
    block_size: int,
    group_size: int,
    *,
    default_num_warps: int,
    num_wgps: int = 0,
) -> tuple[bool, int, int | torch.SymInt]:
    """Resolve ``(use_warp32, num_warps, grid_x)`` for 1-CTA/row launches."""
    use_warp32 = supports_warp32_rotation(target, block_size, group_size)
    num_warps = warp32_num_warps(block_size) if use_warp32 else default_num_warps
    grid_x = dodge_rdna4_wave_cliff(rows, num_warps, target=target, num_wgps=num_wgps)
    return use_warp32, num_warps, grid_x


def can_fuse_all_reduce_rows(
    rows: int,
    row_width: int,
    elem_bytes: int,
    *,
    slot_bytes: int,
    max_blocks: int,
) -> bool:
    """Return whether a ``[rows, row_width]`` payload fits the 1-CTA-per-row fused path."""
    if rows <= 0 or row_width <= 0 or rows > max_blocks or row_width > _FUSED_ROW_MAX_WIDTH:
        return False
    vec_elems = 16 // elem_bytes
    row_stride_slot = ((row_width + vec_elems - 1) // vec_elems) * vec_elems
    return rows * row_stride_slot * elem_bytes <= slot_bytes


__all__ = [
    "can_fuse_all_reduce_rows",
    "dodge_rdna4_wave_cliff",
    "select_block_grid",
    "select_row_tile_config",
    "supports_warp32_rotation",
    "warp32_launch_config",
    "warp32_num_warps",
    "warp32_row_chunks",
]
