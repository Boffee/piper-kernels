"""Thin host launchers wrapped in ``device_context`` for NVIDIA Gluon sparse projections."""

# Gluon launch kwargs (num_warps) are outside Python signatures.
# pyright: reportCallIssue=false, reportArgumentType=false, reportGeneralTypeIssues=false

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import torch
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor

from piper_kernels._triton._nvidia import tma as linear_tma
from piper_kernels._triton.runtime import device_context

from ..contracts import (
    MEAN_ROUTING as _MEAN_ROUTING,
)
from ..contracts import (
    TILE_ROWS,
    SparseKeyOperands,
    SparseProjectionPlan,
    SparseQueryOperands,
    SparseValueOperands,
    resolve_row_block_launches,
)
from .kernels import (
    int8_piper_project_key_nvidia_kernel,
    int8_piper_project_query_nvidia_kernel,
    int8_piper_project_value_nvidia_kernel,
)

# The Gluon feature layout and register epilogues compile against this fixed tile.
GLUON_HEAD_DIM = 128
GLUON_BLOCK_M = 128


@dataclass(frozen=True, slots=True)
class NvidiaProjectionLaunch:
    """Resolved dynamic launch parameters for NVIDIA Gluon sparse projections."""

    kernel: Literal["gluon_async_copy", "gluon_tma"]
    num_warps: int

    @classmethod
    def from_plan(cls, plan: SparseProjectionPlan) -> NvidiaProjectionLaunch:
        """Build a Gluon launch spec from a planned ``SparseProjectionPlan``."""
        if plan.kernel not in ("gluon_async_copy", "gluon_tma"):
            raise ValueError(f"Unsupported NVIDIA Gluon projection kernel: {plan.kernel!r}")
        return cls(kernel=plan.kernel, num_warps=plan.num_warps)


def check_operands_aligned(input_qdata: torch.Tensor, weight_qdata: torch.Tensor) -> bool:
    """Return whether operands satisfy contiguous 16-byte async-copy / TMA alignment."""
    return (
        linear_tma.async_copy_operands_aligned(input_qdata, weight_qdata)
        and input_qdata.is_contiguous()
        and weight_qdata.is_contiguous()
    )


def _resolve_operands(
    input_qdata: torch.Tensor,
    weight_qdata: torch.Tensor,
    kernel: str,
) -> tuple[torch.Tensor | TensorDescriptor, torch.Tensor | TensorDescriptor]:
    if kernel == "gluon_tma":
        return (
            linear_tma.build_matrix_descriptor(input_qdata, GLUON_BLOCK_M),
            linear_tma.build_matrix_descriptor(weight_qdata, GLUON_HEAD_DIM),
        )
    if kernel == "gluon_async_copy":
        return input_qdata, weight_qdata
    raise ValueError(f"Unsupported Gluon projection kernel: {kernel}")


def _launch_row_blocks(
    sequence_rows: int,
    launch: Callable[..., None],
    *,
    mask_full_tiles: bool,
    start_row_block: int = 0,
    num_row_blocks: int | None = None,
) -> None:
    """Launch full 128-row tiles (or a validated partial range), then one masked tail.

    ``launch(row_blocks, row_block_offset, mask_rows=...)`` runs one grid. Callers mask
    full tiles too when their validity can end inside a tile, as block lengths do.
    Launch grids put heads on the fastest axis, so the programs that run together share
    their input rows in L2; grouping several row blocks per head, as the Triton kernels
    do, measured 1-3% slower for the sparse projections.
    """
    for row_blocks, row_block_offset, aligned_rows in resolve_row_block_launches(
        sequence_rows,
        GLUON_BLOCK_M,
        start_row_block=start_row_block,
        num_row_blocks=num_row_blocks,
    ):
        launch(row_blocks, row_block_offset, mask_rows=mask_full_tiles or not aligned_rows)


def launch_query(
    operands: SparseQueryOperands,
    launch: NvidiaProjectionLaunch,
) -> None:
    """Fill per-token INT8 queries, scales, and Q64 summaries via NVIDIA Gluon."""
    query, query_scale, query_summary = operands.out
    batch, heads, storage_sequence_length, _head_dim = query.shape
    if batch == 0 or operands.chunk_rows == 0:
        return
    mask_block_lengths = operands.block_lengths is not None
    rotary_dim = 0 if operands.cos is None else operands.cos.shape[1]

    with device_context(operands.input_qdata.device):
        input_operand, weight_operand = _resolve_operands(
            operands.input_qdata, operands.weight_qdata, launch.kernel
        )

        def _launch_grid(row_blocks: int, row_block_offset: int, *, mask_rows: bool) -> None:
            int8_piper_project_query_nvidia_kernel[(heads, row_blocks, batch)](
                input_operand,
                operands.input_scale,
                weight_operand,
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
                input_features=operands.input_qdata.shape[2],
                heads=heads,
                rotary_dim=rotary_dim,
                norm_epsilon=operands.norm_epsilon,
                softmax_scale=operands.softmax_scale,
                mean_pool_summary=operands.routing_mode == _MEAN_ROUTING,
                mask_block_lengths=mask_block_lengths,
                mask_rows=mask_rows,
                emit_summaries=operands.emit_summaries,
                num_warps=launch.num_warps,
            )

        _launch_row_blocks(
            operands.chunk_rows,
            _launch_grid,
            mask_full_tiles=mask_block_lengths,
        )


def launch_key(
    operands: SparseKeyOperands,
    launch: NvidiaProjectionLaunch,
) -> None:
    """Fill K64-centered INT8 keys, scales, centers, and routing summaries via NVIDIA Gluon."""
    key, key_scale, key_center, key_center_scale, key_summary, key_aux = operands.out
    batch, heads, storage_sequence_length, _head_dim = key.shape
    sequence_length = operands.input_qdata.shape[1]
    if batch == 0 or sequence_length == 0:
        return
    mask_block_lengths = operands.block_lengths is not None
    rotary_dim = 0 if operands.cos is None else operands.cos.shape[1]

    with device_context(operands.input_qdata.device):
        input_operand, weight_operand = _resolve_operands(
            operands.input_qdata, operands.weight_qdata, launch.kernel
        )

        def _launch_grid(row_blocks: int, row_block_offset: int, *, mask_rows: bool) -> None:
            int8_piper_project_key_nvidia_kernel[(heads, row_blocks, batch)](
                input_operand,
                operands.input_scale,
                weight_operand,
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
                input_features=operands.input_qdata.shape[2],
                heads=heads,
                rotary_dim=rotary_dim,
                norm_epsilon=operands.norm_epsilon,
                mean_pool_summary=operands.routing_mode == _MEAN_ROUTING,
                mask_block_lengths=mask_block_lengths,
                mask_rows=mask_rows,
                emit_summaries=operands.emit_summaries,
                num_warps=launch.num_warps,
            )

        _launch_row_blocks(
            sequence_length,
            _launch_grid,
            mask_full_tiles=mask_block_lengths,
            start_row_block=operands.start_row_block,
            num_row_blocks=operands.num_row_blocks,
        )


def launch_value(
    operands: SparseValueOperands,
    launch: NvidiaProjectionLaunch,
) -> None:
    """Fill 5-D tile-packed INT8 values, per-token multipliers, and BF16 tile means via Gluon."""
    value, value_scale_multiplier, value_mean = operands.out
    batch, heads, storage_tiles, _head_dim = value_mean.shape
    sequence_length = operands.input_qdata.shape[1]
    if batch == 0 or sequence_length == 0:
        return
    mask_block_lengths = operands.block_lengths is not None

    with device_context(operands.input_qdata.device):
        input_operand, weight_operand = _resolve_operands(
            operands.input_qdata, operands.weight_qdata, launch.kernel
        )

        def _launch_grid(row_blocks: int, row_block_offset: int, *, mask_rows: bool) -> None:
            int8_piper_project_value_nvidia_kernel[(heads, row_blocks, batch)](
                input_operand,
                operands.input_scale,
                weight_operand,
                operands.weight_scale,
                operands.bias,
                value,
                value_scale_multiplier,
                value_mean,
                operands.block_lengths if mask_block_lengths else value_scale_multiplier,
                operands.input_qdata.shape[1],
                row_block_offset,
                storage_tiles,
                input_features=operands.input_qdata.shape[2],
                heads=heads,
                mask_block_lengths=mask_block_lengths,
                mask_rows=mask_rows,
                num_warps=launch.num_warps,
            )

        _launch_row_blocks(
            operands.input_qdata.shape[1],
            _launch_grid,
            mask_full_tiles=mask_block_lengths,
            start_row_block=operands.start_row_block,
            num_row_blocks=operands.num_row_blocks,
        )


__all__ = [
    "GLUON_BLOCK_M",
    "GLUON_HEAD_DIM",
    "NvidiaProjectionLaunch",
    "check_operands_aligned",
    "launch_key",
    "launch_query",
    "launch_value",
]
