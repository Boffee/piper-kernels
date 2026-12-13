"""Host TMA and ``cp.async`` launch wrappers for NVIDIA Sparse Piper Attention."""

# Gluon launch kwargs (num_warps, num_stages, maxnreg) are outside Python signatures.
# pyright: reportCallIssue=false, reportGeneralTypeIssues=false

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor

from piper_kernels._triton.mixed_int8 import install_uint8_int8_dot_hook
from piper_kernels._triton.runtime import device_context
from piper_kernels.attention._kernels.sparse_piper.layout import TILE_ROWS

from .._prepared import _ContextLauncher
from ..contracts import (
    AttentionInputs,
    AttentionPlan,
    PreparedContextOperands,
    PreparedQueryOperands,
    ValidatedAttentionOperands,
)
from .kernels import nvidia_sparse_piper_attention_kernel

_COPY_ALIGNMENT = 16


@dataclass(frozen=True, slots=True)
class NvidiaAttentionLaunch:
    """Resolved NVIDIA Gluon launch geometry and kernel operands."""

    query_operand: torch.Tensor | TensorDescriptor
    key_operand: torch.Tensor | TensorDescriptor
    value_operand: torch.Tensor | TensorDescriptor
    plan: AttentionPlan


def _descriptor(data: torch.Tensor, shape: list[int], block_shape: list[int]) -> TensorDescriptor:
    with device_context(data.device):
        return TensorDescriptor(
            data,
            shape,
            [shape[1], 1],
            block_shape,
            gl.NVMMASharedLayout.get_default_for(block_shape, gl.int8),
        )


def _validate_copy_storage(*tensors: torch.Tensor) -> None:
    """Check the alignment required by pointer-based 16-byte copies."""
    if any(not tensor.is_contiguous() or tensor.data_ptr() % _COPY_ALIGNMENT for tensor in tensors):
        raise ValueError("cp.async sparse Piper requires contiguous 16-byte-aligned Q/K/V storage")


def _attention_inputs_for_launch(
    context: PreparedContextOperands,
    launch: ValidatedAttentionOperands,
) -> AttentionInputs:
    selected_sparse_blocks = (
        context.routes_per_query
        if context.per_query_routes
        else context.routes_per_query // launch.heads
    )
    selected_key_rows = (
        selected_sparse_blocks * TILE_ROWS
        + launch.storage_sequence_length
        - launch.sparse_key_blocks * TILE_ROWS
    )
    return AttentionInputs(
        head_dim=launch.head_dim,
        query_rows=launch.query_rows,
        key_rows=launch.storage_sequence_length,
        skip_dense_routing=launch.skip_dense_routing,
        has_coarse_residual=launch.apply_coarse_residual,
        selected_key_rows=selected_key_rows,
    )


def launch_attention(
    context: PreparedContextOperands,
    query_state: PreparedQueryOperands,
    output: torch.Tensor,
    launch: ValidatedAttentionOperands,
    spec: NvidiaAttentionLaunch,
) -> None:
    """Launch the unified NVIDIA paired-K128 Gluon sparse attention kernel."""
    plan = spec.plan
    compile_options: dict[str, int] = (
        {} if plan.max_registers is None else {"maxnreg": plan.max_registers}
    )
    with device_context(output.device):
        install_uint8_int8_dot_hook()
        grid = (
            (launch.query_rows + plan.block_m - 1) // plan.block_m,
            launch.heads,
            launch.batch,
        )
        nvidia_sparse_piper_attention_kernel[grid](
            spec.query_operand,
            spec.key_operand,
            spec.value_operand,
            query_state.scale,
            context.key_scale,
            context.key_center,
            context.key_center_scale,
            context.value_scale_multiplier,
            context.value_mean,
            launch.coarse_output,
            launch.coarse_gate,
            launch.block_lengths,
            query_state.routes,
            context.head_keep_blocks,
            context.route_head_offsets,
            output,
            launch.query_block_offset,
            launch.global_query_block_offset,
            launch.query_storage_sequence_length,
            launch.storage_sequence_length,
            launch.logical_sequence_length,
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
            plan.block_m,
            plan.num_warps,
            launch.skip_dense_routing,
            launch.output_sequence_length % plan.block_m != 0,
            plan.use_tma,
            launch.output_sequence_length,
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
            num_warps=plan.num_warps,
            num_stages=plan.num_stages,
            **compile_options,
        )


def bind_tma_context(
    context: PreparedContextOperands,
    *,
    plan_attention: Callable[[AttentionInputs], AttentionPlan],
) -> _ContextLauncher:
    """Prepare K/V TMA descriptors once; Q descriptors belong to each query window."""
    if (
        not context.per_query_routes
        and context.routes_per_query == 0
        and context.key.shape[-1] != 64
    ):
        raise ValueError("skip_dense_routing requires NVIDIA D64 attention")
    batch, heads, sequence, head_dim = context.key.shape
    key_descriptor = _descriptor(
        context.key, [batch * heads * sequence, head_dim], [TILE_ROWS, head_dim]
    )
    value_descriptor = _descriptor(
        context.value, [batch * heads * head_dim, sequence], [head_dim, TILE_ROWS]
    )

    def _launch(
        bound_context: PreparedContextOperands,
        query_state: PreparedQueryOperands,
        output: torch.Tensor,
        launch: ValidatedAttentionOperands,
    ) -> None:
        plan = plan_attention(_attention_inputs_for_launch(bound_context, launch))
        query_descriptor = _descriptor(
            query_state.data,
            [launch.batch * launch.heads * launch.query_storage_sequence_length, launch.head_dim],
            [plan.block_m, launch.head_dim],
        )
        launch_attention(
            bound_context,
            query_state,
            output,
            launch,
            NvidiaAttentionLaunch(
                query_operand=query_descriptor,
                key_operand=key_descriptor,
                value_operand=value_descriptor,
                plan=plan,
            ),
        )

    return _ContextLauncher(context, _launch)


def bind_async_copy_context(
    context: PreparedContextOperands,
    *,
    plan_attention: Callable[[AttentionInputs], AttentionPlan],
) -> _ContextLauncher:
    """Bind immutable sequence-global storage for SM8x ``cp.async`` execution."""
    if (
        not context.per_query_routes
        and context.routes_per_query == 0
        and context.key.shape[-1] != 64
    ):
        raise ValueError("skip_dense_routing requires NVIDIA D64 attention")
    _validate_copy_storage(context.key, context.value)

    def _launch(
        bound_context: PreparedContextOperands,
        query_state: PreparedQueryOperands,
        output: torch.Tensor,
        launch: ValidatedAttentionOperands,
    ) -> None:
        _validate_copy_storage(query_state.data)
        plan = plan_attention(_attention_inputs_for_launch(bound_context, launch))
        launch_attention(
            bound_context,
            query_state,
            output,
            launch,
            NvidiaAttentionLaunch(
                query_operand=query_state.data,
                key_operand=bound_context.key,
                value_operand=bound_context.value,
                plan=plan,
            ),
        )

    return _ContextLauncher(context, _launch)


__all__ = [
    "NvidiaAttentionLaunch",
    "bind_async_copy_context",
    "bind_tma_context",
    "launch_attention",
]
