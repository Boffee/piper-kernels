"""Host-side operand alignment, TMA descriptor, and grid helpers for NVIDIA Gluon projections."""

from __future__ import annotations

from collections.abc import Callable

import torch
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor

from piper_kernels._triton._nvidia import tma as linear_tma
from piper_kernels._triton.targets import AcceleratorTarget

from .._launch import resolve_row_block_launches
from ._policy import (
    GLUON_BLOCK_M,
    NvidiaExecutionPlan,
    ProjectionOperation,
)

HEAD_DIM = 128
BLOCK_M = GLUON_BLOCK_M


def operands_aligned(input_qdata: torch.Tensor, weight_qdata: torch.Tensor) -> bool:
    """Return whether operands satisfy contiguous 16-byte async-copy / TMA alignment."""
    return (
        linear_tma.async_copy_operands_aligned(input_qdata, weight_qdata)
        and input_qdata.is_contiguous()
        and weight_qdata.is_contiguous()
    )


def resolve_execution_plan(
    select_plan: Callable[..., NvidiaExecutionPlan],
    input_qdata: torch.Tensor,
    weight_qdata: torch.Tensor,
    *,
    operation: ProjectionOperation,
    head_dim: int,
    rotary_dim: int = 0,
    target: AcceleratorTarget | None = None,
    execution_plan: NvidiaExecutionPlan | None = None,
) -> NvidiaExecutionPlan:
    """Return ``execution_plan`` or resolve an NVIDIA Gluon/Triton plan from operands."""
    if execution_plan is not None:
        return execution_plan
    resolved_target = (
        AcceleratorTarget.from_device(input_qdata.device) if target is None else target
    )
    return select_plan(
        resolved_target,
        operation=operation,
        input_features=input_qdata.shape[2],
        head_dim=head_dim,
        rotary_dim=rotary_dim,
        operands_aligned=operands_aligned(input_qdata, weight_qdata),
    )


def resolve_operands(
    input_qdata: torch.Tensor,
    weight_qdata: torch.Tensor,
    execution_plan: NvidiaExecutionPlan,
) -> tuple[torch.Tensor | TensorDescriptor, torch.Tensor | TensorDescriptor]:
    """Return TMA descriptors or raw tensor operands matching ``execution_plan.kernel``."""
    if execution_plan.kernel == "gluon_tma":
        return (
            linear_tma.build_matrix_descriptor(input_qdata, BLOCK_M),
            linear_tma.build_matrix_descriptor(weight_qdata, HEAD_DIM),
        )
    if execution_plan.kernel == "gluon_async_copy":
        return input_qdata, weight_qdata
    raise ValueError(f"Unsupported Gluon projection kernel: {execution_plan.kernel}")


def launch_row_blocks(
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
        BLOCK_M,
        start_row_block=start_row_block,
        num_row_blocks=num_row_blocks,
    ):
        launch(row_blocks, row_block_offset, mask_rows=mask_full_tiles or not aligned_rows)


__all__ = [
    "BLOCK_M",
    "HEAD_DIM",
    "launch_row_blocks",
    "operands_aligned",
    "resolve_execution_plan",
    "resolve_operands",
]
