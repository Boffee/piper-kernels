"""Shared Triton host launchers wrapped in ``device_context`` for sparse projections."""

# Triton kernel call kwargs (num_warps, num_stages, llvm_fn_attrs) are outside Python signatures.
# pyright: reportCallIssue=false, reportArgumentType=false, reportGeneralTypeIssues=false

from __future__ import annotations

from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.runtime import device_context
from piper_kernels.attention._sparse_piper.contracts import MEAN_ROUTING as _MEAN_ROUTING
from piper_kernels.attention._sparse_piper.contracts import TILE_ROWS

from .contracts import (
    SparseKeyOperands,
    SparseProjectionPlan,
    SparseQueryOperands,
    SparseValueOperands,
)
from .kernels import (
    int8_sparse_piper_project_key_kernel,
    int8_sparse_piper_project_query_kernel,
    int8_sparse_piper_project_value_kernel,
)


def launch_triton_query(
    operands: SparseQueryOperands,
    plan: SparseProjectionPlan,
) -> None:
    """Launch shared Triton per-token Q quantization and Q64 summaries for a validated window."""
    execution_plan = plan.to_execution_plan()
    query, query_scale, query_summary = operands.out
    batch, heads, storage_sequence_length, head_dim = query.shape
    if batch == 0 or operands.chunk_rows == 0:
        return
    sequence_length = operands.input_qdata.shape[1]
    rotary_dim = operands.cos.shape[1]
    has_block_lengths = operands.block_lengths is not None
    block_lengths_ptr = operands.block_lengths if has_block_lengths else query_scale
    summary_ptr = query_summary if operands.emit_summaries else query_scale

    with device_context(operands.input_qdata.device):
        for (
            grid,
            _row_block_offset,
            aligned_rows,
            aligned_projection,
        ) in execution_plan.iter_row_block_launches(
            batch, operands.chunk_rows, operands.input_qdata.shape[2], heads
        ):
            int8_sparse_piper_project_query_kernel[grid](
                operands.input_qdata,
                operands.input_scale,
                operands.weight_qdata,
                operands.weight_scale,
                operands.norm_weight,
                operands.cos,
                operands.sin,
                query,
                query_scale,
                summary_ptr,
                block_lengths_ptr,
                batch * sequence_length,
                operands.chunk_start,
                operands.chunk_rows,
                sequence_length,
                operands.chunk_start + operands.chunk_rows,
                storage_sequence_length,
                input_features=operands.input_qdata.shape[2],
                bias_ptr=operands.bias,
                heads=heads,
                heads_per_program=execution_plan.heads_per_program,
                head_dim=head_dim,
                rotary_dim=rotary_dim,
                round_rsqrt_to_nearest=execution_plan.round_rsqrt_to_nearest,
                norm_epsilon=operands.norm_epsilon,
                softmax_scale=operands.softmax_scale,
                mean_pool_summary=operands.routing_mode == _MEAN_ROUTING,
                mask_block_lengths=has_block_lengths,
                mask_ragged_tail=not aligned_rows,
                aligned_projection=aligned_projection,
                block_m=execution_plan.block_m,
                block_n=head_dim * execution_plan.heads_per_program,
                block_k=execution_plan.block_k,
                group_m=execution_plan.group_m,
                emit_summaries=operands.emit_summaries,
                num_warps=execution_plan.num_warps,
                num_stages=execution_plan.num_stages,
                **lds_only_fence_options(execution_plan.lds_only_fences),
            )


def launch_triton_key(
    operands: SparseKeyOperands,
    plan: SparseProjectionPlan,
) -> None:
    """Launch shared Triton K64-centered INT8 key preparation and FP32 routing summaries."""
    execution_plan = plan.to_execution_plan()
    key, key_scale, key_center, key_center_scale, key_summary, key_aux = operands.out
    batch, heads, storage_sequence_length, head_dim = key.shape
    sequence_length = operands.input_qdata.shape[1]
    if batch == 0 or sequence_length == 0:
        return
    rotary_dim = operands.cos.shape[1]
    has_block_lengths = operands.block_lengths is not None
    block_lengths_ptr = operands.block_lengths if has_block_lengths else key_scale
    summary_ptr = key_summary if operands.emit_summaries else key_scale
    aux_ptr = key_aux if operands.emit_summaries else key_scale
    block_n = head_dim * execution_plan.heads_per_program

    with device_context(operands.input_qdata.device):
        for (
            grid,
            row_block_offset,
            aligned_rows,
            aligned_projection,
        ) in execution_plan.iter_row_block_launches(
            batch,
            sequence_length,
            operands.input_qdata.shape[2],
            heads,
            start_row_block=operands.start_row_block,
            num_row_blocks=operands.num_row_blocks,
        ):
            int8_sparse_piper_project_key_kernel[grid](
                operands.input_qdata,
                operands.input_scale,
                operands.weight_qdata,
                operands.weight_scale,
                operands.norm_weight,
                operands.cos,
                operands.sin,
                key,
                key_scale,
                key_center,
                key_center_scale,
                summary_ptr,
                aux_ptr,
                block_lengths_ptr,
                batch * sequence_length,
                sequence_length,
                storage_sequence_length,
                row_block_offset,
                input_features=operands.input_qdata.shape[2],
                heads=heads,
                heads_per_program=execution_plan.heads_per_program,
                head_dim=head_dim,
                rotary_dim=rotary_dim,
                norm_epsilon=operands.norm_epsilon,
                mean_pool_summary=operands.routing_mode == _MEAN_ROUTING,
                mask_block_lengths=has_block_lengths,
                mask_ragged_tail=not aligned_rows,
                aligned_projection=aligned_projection,
                block_m=execution_plan.block_m,
                block_n=block_n,
                block_k=execution_plan.block_k,
                round_rsqrt_to_nearest=execution_plan.round_rsqrt_to_nearest,
                group_m=execution_plan.group_m,
                bias_ptr=operands.bias,
                emit_summaries=operands.emit_summaries,
                num_warps=execution_plan.num_warps,
                num_stages=execution_plan.num_stages,
                enable_fp_fusion=False,
                **lds_only_fence_options(execution_plan.lds_only_fences),
            )


def launch_triton_value(
    operands: SparseValueOperands,
    plan: SparseProjectionPlan,
) -> None:
    """Launch shared Triton K64 tile-centered INT8 values, multipliers, and BF16 tile means."""
    execution_plan = plan.to_execution_plan()
    value, value_scale_multiplier, value_mean = operands.out
    batch, heads, storage_tiles, head_dim = value_mean.shape
    storage_sequence_length = storage_tiles * TILE_ROWS
    block_n = head_dim * execution_plan.heads_per_program
    sequence_length = operands.input_qdata.shape[1]
    if batch == 0 or sequence_length == 0:
        return
    has_block_lengths = operands.block_lengths is not None
    block_lengths_ptr = operands.block_lengths if has_block_lengths else value_scale_multiplier

    with device_context(operands.input_qdata.device):
        for (
            grid,
            row_block_offset,
            _aligned_rows,
            aligned_projection,
        ) in execution_plan.iter_row_block_launches(
            batch,
            sequence_length,
            operands.input_qdata.shape[2],
            heads,
            start_row_block=operands.start_row_block,
            num_row_blocks=operands.num_row_blocks,
        ):
            int8_sparse_piper_project_value_kernel[grid](
                operands.input_qdata,
                operands.input_scale,
                operands.weight_qdata,
                operands.weight_scale,
                value,
                value_scale_multiplier,
                value_mean,
                block_lengths_ptr,
                batch * sequence_length,
                sequence_length,
                storage_sequence_length,
                row_block_offset,
                input_features=operands.input_qdata.shape[2],
                bias_ptr=operands.bias,
                heads=heads,
                heads_per_program=execution_plan.heads_per_program,
                head_dim=head_dim,
                aligned_projection=aligned_projection,
                mask_block_lengths=has_block_lengths,
                packed_amd=plan.accel_backend == "hip",
                block_m=execution_plan.block_m,
                block_n=block_n,
                block_k=execution_plan.block_k,
                group_m=execution_plan.group_m,
                num_warps=execution_plan.num_warps,
                num_stages=execution_plan.num_stages,
                **lds_only_fence_options(execution_plan.lds_only_fences),
            )


__all__ = [
    "launch_triton_key",
    "launch_triton_query",
    "launch_triton_value",
]
