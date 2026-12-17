"""Host ``cp.async`` direct-MMA launch wrapper for NVIDIA Sparse Piper Attention."""

# Gluon launch kwargs (num_warps, num_stages, maxnreg) are outside Python signatures.
# pyright: reportCallIssue=false, reportGeneralTypeIssues=false

from __future__ import annotations

import torch
from torch._subclasses.fake_tensor import is_fake

from piper_kernels._triton.runtime import device_context

from .._prepared import validate_attention_launch
from ..contracts import (
    TILE_ROWS,
    AttentionPlan,
    DenseLaunchInputs,
    PreparedContextOperands,
    PreparedQueryOperands,
)
from .kernels import sparse_piper_attention_nvidia_kernel

_COPY_ALIGNMENT = 16


def _validate_copy_storage(*tensors: torch.Tensor) -> None:
    """Check the alignment required by pointer-based 16-byte ``cp.async`` copies."""
    if any(
        not tensor.is_contiguous() or (not is_fake(tensor) and tensor.data_ptr() % _COPY_ALIGNMENT)
        for tensor in tensors
    ):
        raise ValueError("cp.async sparse Piper requires contiguous 16-byte-aligned Q/K/V storage")


def _output_is_vector_aligned(output: torch.Tensor, strides: tuple[int, int, int]) -> bool:
    """Return whether ``output`` supports 2-element vectorized stores on every row/head."""
    vec_bytes = 8 if output.dtype is torch.float32 else 4
    return (is_fake(output) or output.data_ptr() % vec_bytes == 0) and all(
        s % 2 == 0 for s in strides
    )


def launch_attention(
    context: PreparedContextOperands,
    query_state: PreparedQueryOperands,
    output: torch.Tensor,
    plan: AttentionPlan,
    *,
    query_block_offset: int = 0,
    query_block_count: int | None = None,
    coarse_output: torch.Tensor | None = None,
    coarse_gate: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    dense: DenseLaunchInputs | None = None,
) -> None:
    """Validate copy alignment and launch the Unified K64/K128 NVIDIA sparse attention kernel."""
    _validate_copy_storage(
        query_state.data,
        context.key,
        context.value,
        context.key_scale,
        context.key_center,
        context.value_scale_multiplier,
        context.value_mean,
    )
    launch = validate_attention_launch(
        context,
        query_state,
        output,
        query_block_offset,
        query_block_count,
        coarse_output,
        coarse_gate,
        sinks=sinks,
        dense=dense,
    )
    compile_options: dict[str, int] = (
        {} if plan.max_registers is None else {"maxnreg": plan.max_registers}
    )
    aligned_output = _output_is_vector_aligned(output, launch.output_strides)
    with device_context(output.device):
        grid = (launch.query_block_count, launch.heads, launch.batch)
        sparse_piper_attention_nvidia_kernel[grid](
            query_state.data,
            context.key,
            context.value,
            query_state.scale,
            context.key_scale,
            context.key_center,
            context.key_center_scale,
            context.value_scale_multiplier,
            context.value_mean,
            launch.coarse_output,
            launch.coarse_gate,
            launch.block_lengths,
            launch.routes,
            launch.head_keep_blocks,
            launch.route_head_offsets,
            output,
            launch.query_block_offset,
            launch.global_query_block_offset,
            launch.query_block_offset * TILE_ROWS,
            launch.query_storage_sequence_length,
            launch.storage_sequence_length,
            launch.logical_sequence_length,
            launch.output_sequence_length,
            launch.sparse_key_blocks,
            launch.sparse_query_blocks,
            *launch.route_strides,
            *launch.output_strides,
            *launch.coarse_strides,
            *launch.gate_strides,
            launch.heads,
            launch.heads // context.key.shape[1],
            launch.head_dim,
            launch.mask_block_lengths,
            launch.mask_ragged_tail,
            launch.has_dense_query_suffix,
            launch.apply_coarse_residual,
            plan.paired_k128,
            launch.skip_dense_routing,
            aligned_output,
            sinks_ptr=launch.sinks,
            stride_s=launch.sink_stride,
            has_sink=launch.has_sink,
            route_counts_ptr=launch.route_counts,
            stride_rh=launch.route_head_stride,
            stride_cnt_b=launch.route_count_strides[0],
            stride_cnt_h=launch.route_count_strides[1],
            stride_cnt_q=launch.route_count_strides[2],
            route_head_group_size=launch.route_head_group_size,
            per_query_routes=launch.per_query_routes,
            lse_ptr=launch.lse,
            stride_lb=launch.lse_strides[0],
            stride_lh=launch.lse_strides[1],
            stride_lm=launch.lse_strides[2],
            store_lse=launch.store_lse,
            window_mode=launch.window_mode,
            window_left=launch.window_left,
            window_right=launch.window_right,
            num_warps=plan.num_warps,
            num_stages=1,
            **compile_options,
        )


__all__ = ["launch_attention"]
