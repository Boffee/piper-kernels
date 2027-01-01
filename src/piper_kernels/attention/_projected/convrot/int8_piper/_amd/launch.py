"""Thin host launchers wrapped in ``device_context`` for AMD RDNA4 Gluon sparse projections."""

# Gluon launch kwargs (num_warps, llvm_fn_attrs) are outside Python signatures.
# pyright: reportCallIssue=false, reportArgumentType=false, reportGeneralTypeIssues=false

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass

import torch

from piper_kernels._triton._amd.accumulator_seed import gfx1201_int8_accumulator_seed
from piper_kernels._triton.runtime import device_context
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._validation import is_fake_tensor

from ..contracts import (
    HEAD_DIM_VALUES,
    TILE_ROWS,
    SparseKeyOperands,
    SparseQueryOperands,
    SparseValueOperands,
    resolve_row_block_launches,
)
from ..contracts import (
    MEAN_ROUTING as _MEAN_ROUTING,
)
from .kernels import (
    int8_piper_project_key_amd_kernel,
    int8_piper_project_query_amd_kernel,
    int8_piper_project_value_amd_kernel,
)

GLUON_BLOCK_M = 2 * TILE_ROWS
GLUON_BLOCK_N = 128
_BUFFER_OFFSET_LIMIT = 1 << 31


@dataclass(frozen=True, slots=True)
class AmdProjectionLaunch:
    """Resolved dynamic launch parameters for AMD RDNA4 Gluon sparse projections."""

    num_warps: int
    group_m: int
    options: Mapping[str, object]
    target: AcceleratorTarget
    tail_options: Mapping[str, object] | None = None


def _is_16byte_aligned(tensor: torch.Tensor) -> bool:
    if is_fake_tensor(tensor):
        return bool((tensor.storage_offset() * tensor.element_size()) % 16 == 0)
    return tensor.data_ptr() % 16 == 0


def check_operands_aligned(
    input_qdata: torch.Tensor,
    weight_qdata: torch.Tensor,
    *,
    storage_sequence_length: int,
    rotary_dim: int = 0,
    head_dim: int = 128,
) -> bool:
    """Return whether operands are contiguous, 16-byte aligned, and fit 32-bit SRD offsets."""
    if not (
        input_qdata.is_contiguous()
        and weight_qdata.is_contiguous()
        and _is_16byte_aligned(input_qdata)
        and _is_16byte_aligned(weight_qdata)
    ):
        return False
    if head_dim not in HEAD_DIM_VALUES:
        return False
    _batch, sequence_length, input_features = input_qdata.shape
    output_features = weight_qdata.shape[0]
    heads_per_program = GLUON_BLOCK_N // head_dim
    # Per-batch / per-head-block buffer_{load,store} uses signed 32-bit byte/element offsets.
    return (
        sequence_length * input_features < _BUFFER_OFFSET_LIMIT
        and GLUON_BLOCK_M * input_features < _BUFFER_OFFSET_LIMIT
        and output_features < _BUFFER_OFFSET_LIMIT
        and (sequence_length * max(rotary_dim, 1) + head_dim) * 4 < _BUFFER_OFFSET_LIMIT
        and heads_per_program * storage_sequence_length * head_dim < _BUFFER_OFFSET_LIMIT
    )


def _iter_row_block_launches(
    sequence_rows: int,
    heads: int,
    head_dim: int,
    *,
    mask_full_tiles: bool = False,
    start_row_block: int = 0,
    num_row_blocks: int | None = None,
) -> Iterator[tuple[int, int, int, bool]]:
    """Yield ``(grid_x, row_blocks, row_block_offset, mask_rows)`` for RDNA4 128-col grids."""
    col_blocks = (heads * head_dim) // GLUON_BLOCK_N
    for row_blocks, row_block_offset, aligned_rows in resolve_row_block_launches(
        sequence_rows,
        GLUON_BLOCK_M,
        start_row_block=start_row_block,
        num_row_blocks=num_row_blocks,
    ):
        yield (
            row_blocks * col_blocks,
            row_blocks,
            row_block_offset,
            mask_full_tiles or not aligned_rows,
        )


def launch_query(
    operands: SparseQueryOperands,
    launch: AmdProjectionLaunch,
) -> None:
    """Fill per-token INT8 queries, scales, and Q64 summaries via RDNA4 Gluon."""
    query, query_scale, query_summary = operands.out
    batch, heads, storage_sequence_length, head_dim = query.shape
    if batch == 0 or operands.chunk_rows == 0:
        return
    mask_block_lengths = operands.block_lengths is not None
    rotary_dim = 0 if operands.cos is None else operands.cos.shape[1]

    with device_context(operands.input_qdata.device):
        for grid_x, row_blocks, row_block_offset, mask_rows in _iter_row_block_launches(
            operands.chunk_rows, heads, head_dim, mask_full_tiles=mask_block_lengths
        ):
            int8_piper_project_query_amd_kernel[(grid_x, batch)](
                operands.input_qdata,
                operands.input_scale,
                operands.weight_qdata,
                operands.weight_scale,
                operands.bias,
                operands.norm_weight,
                operands.cos,
                operands.sin,
                query,
                query_scale,
                query_summary if operands.emit_summaries else query_scale,
                operands.block_lengths if mask_block_lengths else query_scale,
                operands.input_qdata.shape[1],
                row_block_offset,
                operands.chunk_start,
                operands.chunk_start + operands.chunk_rows,
                storage_sequence_length // TILE_ROWS,
                row_blocks,
                input_features=operands.input_qdata.shape[2],
                heads=heads,
                head_dim=head_dim,
                rotary_dim=rotary_dim,
                norm_epsilon=operands.norm_epsilon,
                softmax_scale=operands.softmax_scale,
                mean_pool_summary=operands.routing_mode == _MEAN_ROUTING,
                mask_block_lengths=mask_block_lengths,
                mask_rows=mask_rows,
                group_m=launch.group_m,
                emit_summaries=operands.emit_summaries,
                accumulator_seed=gfx1201_int8_accumulator_seed(
                    launch.target, operands.input_qdata.shape[2], grid_x * batch
                ),
                num_warps=launch.num_warps,
                **launch.options,
            )


def launch_key(
    operands: SparseKeyOperands,
    launch: AmdProjectionLaunch,
) -> None:
    """Fill K64-centered INT8 keys, scales, centers, and summaries via RDNA4 Gluon."""
    key, key_scale, key_center, key_center_scale, key_summary, key_aux = operands.out
    batch, heads, storage_sequence_length, head_dim = key.shape
    sequence_length = operands.input_qdata.shape[1]
    if batch == 0 or sequence_length == 0:
        return
    mask_block_lengths = operands.block_lengths is not None
    rotary_dim = 0 if operands.cos is None else operands.cos.shape[1]
    mean_pool_summary = operands.routing_mode == _MEAN_ROUTING
    tail_options = launch.options if launch.tail_options is None else launch.tail_options

    with device_context(operands.input_qdata.device):
        for grid_x, row_blocks, row_block_offset, mask_rows in _iter_row_block_launches(
            sequence_length,
            heads,
            head_dim,
            mask_full_tiles=mask_block_lengths,
            start_row_block=operands.start_row_block,
            num_row_blocks=operands.num_row_blocks,
        ):
            options = tail_options if mask_rows else launch.options
            int8_piper_project_key_amd_kernel[(grid_x, batch)](
                operands.input_qdata,
                operands.input_scale,
                operands.weight_qdata,
                operands.weight_scale,
                operands.bias,
                operands.norm_weight,
                operands.cos,
                operands.sin,
                key,
                key_scale,
                key_center,
                key_center_scale,
                key_summary if operands.emit_summaries else key_scale,
                key_aux if operands.emit_summaries else key_scale,
                operands.block_lengths if mask_block_lengths else key_scale,
                sequence_length,
                row_block_offset,
                storage_sequence_length // TILE_ROWS,
                row_blocks,
                input_features=operands.input_qdata.shape[2],
                heads=heads,
                head_dim=head_dim,
                rotary_dim=rotary_dim,
                norm_epsilon=operands.norm_epsilon,
                mean_pool_summary=mean_pool_summary,
                mask_block_lengths=mask_block_lengths,
                mask_rows=mask_rows,
                group_m=launch.group_m,
                emit_summaries=operands.emit_summaries,
                accumulator_seed=gfx1201_int8_accumulator_seed(
                    launch.target, operands.input_qdata.shape[2], grid_x * batch
                ),
                num_warps=launch.num_warps,
                **options,
            )


def launch_value(
    operands: SparseValueOperands,
    launch: AmdProjectionLaunch,
) -> None:
    """Fill 5-D tile-packed INT8 values, per-token multipliers, and BF16 means via RDNA4 Gluon."""
    value, value_scale_multiplier, value_mean = operands.out
    batch, heads, storage_tiles, head_dim = value_mean.shape
    sequence_length = operands.input_qdata.shape[1]
    if batch == 0 or sequence_length == 0:
        return
    mask_block_lengths = operands.block_lengths is not None

    with device_context(operands.input_qdata.device):
        for grid_x, row_blocks, row_block_offset, mask_rows in _iter_row_block_launches(
            sequence_length,
            heads,
            head_dim,
            mask_full_tiles=mask_block_lengths,
            start_row_block=operands.start_row_block,
            num_row_blocks=operands.num_row_blocks,
        ):
            int8_piper_project_value_amd_kernel[(grid_x, batch)](
                operands.input_qdata,
                operands.input_scale,
                operands.weight_qdata,
                operands.weight_scale,
                operands.bias,
                value,
                value_scale_multiplier,
                value_mean,
                operands.block_lengths if mask_block_lengths else value_scale_multiplier,
                sequence_length,
                row_block_offset,
                storage_tiles,
                row_blocks,
                input_features=operands.input_qdata.shape[2],
                heads=heads,
                head_dim=head_dim,
                mask_block_lengths=mask_block_lengths,
                mask_rows=mask_rows,
                group_m=launch.group_m,
                accumulator_seed=gfx1201_int8_accumulator_seed(
                    launch.target, operands.input_qdata.shape[2], grid_x * batch
                ),
                num_warps=launch.num_warps,
                **launch.options,
            )


__all__ = [
    "GLUON_BLOCK_M",
    "GLUON_BLOCK_N",
    "AmdProjectionLaunch",
    "check_operands_aligned",
    "launch_key",
    "launch_query",
    "launch_value",
]
