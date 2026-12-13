"""Host-side operand alignment, compiler option, and grid helpers for RDNA4 Gluon projections."""

from __future__ import annotations

from collections.abc import Callable, Iterator

import torch

from piper_kernels._triton.amd_compiler_workarounds import LDS_ONLY_FENCE_ATTRS

from .._launch import ProjectionExecutionPlan, resolve_row_block_launches
from ._policy import (
    GLUON_BLOCK_M,
    TILE_ROWS,
    AmdExecutionPlan,
    ProjectionOperation,
)

_BUFFER_OFFSET_LIMIT = 1 << 31


def build_kernel_options(*, waves_per_eu: str | None = None) -> dict[str, object]:
    """Build LLVM function attributes keeping LDS-only fences and optional occupancy hints."""
    attrs: tuple[tuple[str, str], ...] = LDS_ONLY_FENCE_ATTRS
    if waves_per_eu is not None:
        attrs = (("amdgpu-waves-per-eu", waves_per_eu), *attrs)
    return {"llvm_fn_attrs": attrs} if attrs else {}


def operands_aligned(
    input_qdata: torch.Tensor,
    weight_qdata: torch.Tensor,
    *,
    storage_sequence_length: int,
    rotary_dim: int = 0,
    head_dim: int = 128,
    output_element_bytes: int = 1,
) -> bool:
    """Return whether operands are contiguous and fit signed 32-bit buffer offsets."""
    if not (input_qdata.is_contiguous() and weight_qdata.is_contiguous()):
        return False
    if head_dim not in (64, 128):
        return False
    _batch, sequence_length, input_features = input_qdata.shape
    output_features = weight_qdata.shape[0]
    heads_per_program = 128 // head_dim
    # Per-batch / per-head-block buffer_{load,store} uses signed 32-bit byte/element offsets.
    return (
        sequence_length * input_features < _BUFFER_OFFSET_LIMIT
        and 128 * input_features < _BUFFER_OFFSET_LIMIT
        and output_features < _BUFFER_OFFSET_LIMIT
        and (sequence_length * max(rotary_dim, 1) + head_dim) * 4 < _BUFFER_OFFSET_LIMIT
        and heads_per_program * storage_sequence_length * head_dim * output_element_bytes
        < _BUFFER_OFFSET_LIMIT
    )


def select_execution_plan(
    select_plan: Callable[..., AmdExecutionPlan],
    input_qdata: torch.Tensor,
    weight_qdata: torch.Tensor,
    *,
    operation: ProjectionOperation,
    head_dim: int,
    rotary_dim: int = 0,
    storage_sequence_length: int | None = None,
    allow_gluon: bool = True,
    output_element_bytes: int = 1,
    **policy_kwargs: object,
) -> AmdExecutionPlan:
    """Resolve operand metadata and select an RDNA4 Gluon or Triton plan."""
    sequence_length = input_qdata.shape[1]
    resolved_storage_sequence = (
        (sequence_length + TILE_ROWS - 1) // TILE_ROWS * TILE_ROWS
        if storage_sequence_length is None
        else storage_sequence_length
    )
    heads = (
        weight_qdata.shape[0] // head_dim
        if head_dim > 0 and weight_qdata.shape[0] % head_dim == 0
        else 0
    )
    return select_plan(
        operation,
        head_dim=head_dim,
        input_features=input_qdata.shape[2],
        heads=heads,
        rotary_dim=rotary_dim,
        operands_aligned=(
            allow_gluon
            and operands_aligned(
                input_qdata,
                weight_qdata,
                storage_sequence_length=resolved_storage_sequence,
                rotary_dim=rotary_dim,
                head_dim=head_dim,
                output_element_bytes=output_element_bytes,
            )
        ),
        **policy_kwargs,
    )


def resolve_execution_plan(
    select_plan: Callable[..., AmdExecutionPlan],
    input_qdata: torch.Tensor,
    weight_qdata: torch.Tensor,
    *,
    operation: ProjectionOperation,
    head_dim: int,
    rotary_dim: int = 0,
    storage_sequence_length: int | None = None,
    execution_plan: ProjectionExecutionPlan | None = None,
    allow_gluon: bool = True,
    output_element_bytes: int = 1,
    **policy_kwargs: object,
) -> tuple[ProjectionExecutionPlan, AmdExecutionPlan | None]:
    """Return ``(plan, gluon_plan)`` where ``gluon_plan`` is set iff RDNA4 Gluon applies."""
    plan: ProjectionExecutionPlan = (
        select_execution_plan(
            select_plan,
            input_qdata,
            weight_qdata,
            operation=operation,
            head_dim=head_dim,
            rotary_dim=rotary_dim,
            storage_sequence_length=storage_sequence_length,
            allow_gluon=allow_gluon,
            output_element_bytes=output_element_bytes,
            **policy_kwargs,
        )
        if execution_plan is None
        else execution_plan
    )
    gluon_plan = (
        plan if allow_gluon and isinstance(plan, AmdExecutionPlan) and plan.uses_gluon else None
    )
    return plan, gluon_plan


def iter_row_block_launches(
    sequence_rows: int,
    heads: int,
    head_dim: int,
    *,
    mask_full_tiles: bool = False,
    start_row_block: int = 0,
    num_row_blocks: int | None = None,
) -> Iterator[tuple[int, int, int, bool]]:
    """Yield ``(grid_x, row_blocks, row_block_offset, mask_rows)`` for RDNA4 128-col grids."""
    col_blocks = (heads * head_dim) // 128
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


__all__ = [
    "build_kernel_options",
    "iter_row_block_launches",
    "operands_aligned",
    "resolve_execution_plan",
    "select_execution_plan",
]
