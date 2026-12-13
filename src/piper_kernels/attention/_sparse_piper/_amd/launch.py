"""Host RDNA4 Gluon launch wrappers wrapped in ``device_context`` for Sparse Piper."""

# Gluon launch kwargs (num_warps, num_stages, llvm_fn_attrs) are outside Python signatures.
# pyright: reportCallIssue=false, reportGeneralTypeIssues=false

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch

from piper_kernels._triton.amd_compiler_workarounds import (
    LDS_ONLY_FENCE_ATTRS,
    UNPINNED_WARP_PIPELINE_ATTRS,
)
from piper_kernels._triton.runtime import device_context
from piper_kernels.attention._kernels._grid import select_block_grid
from piper_kernels.attention._kernels.piper._amd import quantization as amd_quantization
from piper_kernels.attention._kernels.piper._amd.fragments import (
    requires_64bit_context_offsets,
    requires_64bit_query_offsets,
)
from piper_kernels.attention._kernels.sparse_piper.layout import TILE_ROWS

from .._prepared import _ContextLauncher, _PreparedSparsePiperOperands
from ..contracts import (
    AttentionInputs,
    AttentionPlan,
    PreparedContextOperands,
    PreparedQueryOperands,
    ValidatedAttentionOperands,
)
from .kernels import (
    AMD_PARAMETER_COUNT,
    amd_prepare_key_kernel,
    amd_prepare_parameters_kernel,
    amd_prepare_value_kernel,
    amd_sparse_piper_attention_kernel,
)


@dataclass(frozen=True, slots=True)
class AmdAttentionLaunch:
    """Resolved RDNA4 folded scale table and kernel launch plan."""

    parameters: torch.Tensor
    plan: AttentionPlan


def build_llvm_fn_attrs(plan: AttentionPlan) -> tuple[tuple[str, str], ...]:
    """Assemble RDNA4 LLVM function attributes for ``amd_sparse_piper_attention_kernel``."""
    attrs: list[tuple[str, str]] = [("target-features", "-cumode")]
    if plan.waves_per_eu is not None:
        attrs.insert(0, ("amdgpu-waves-per-eu", plan.waves_per_eu))
    if plan.unpinned_warp_pipeline:
        attrs.extend(UNPINNED_WARP_PIPELINE_ATTRS)
    if plan.lds_only_fences:
        attrs.extend(LDS_ONLY_FENCE_ATTRS)
    return tuple(attrs)


def prepare_parameters(context: PreparedContextOperands) -> torch.Tensor:
    """Fold immutable K/V scales once; V already has its final physical format."""
    with device_context(context.key.device):
        parameters = torch.empty(
            (*context.key_scale.shape, AMD_PARAMETER_COUNT),
            device=context.key.device,
            dtype=torch.float32,
        )
        count = context.key_scale.numel()
        amd_prepare_parameters_kernel[((count + 255) // 256,)](
            context.key_scale, context.value_scale_multiplier, parameters, count, num_warps=4
        )
    return parameters


def launch_operand_preparation(
    query: torch.Tensor,
    combined_key: torch.Tensor,
    combined_value: torch.Tensor,
    scale: float,
    operands: _PreparedSparsePiperOperands,
) -> None:
    """Populate preallocated sparse-Piper operands using vectorized 8-warp RDNA4 Gluon kernels."""
    _batch, query_heads, logical_sequence_length, head_dim = query.shape
    kv_heads = combined_key.shape[1]
    storage_sequence_length = operands.key.shape[2]
    storage_tiles = storage_sequence_length // TILE_ROWS
    if storage_tiles == 0:
        return
    block_lengths = operands.block_lengths
    emit_summaries = operands.query_summary is not None
    mask_block_lengths = block_lengths is not None
    mask_rows = (logical_sequence_length != storage_sequence_length) or mask_block_lengths
    heads_per_program = 128 // head_dim
    lengths_buffer = block_lengths if block_lengths is not None else operands.key_scale

    with device_context(combined_key.device):
        if query_heads > 0:
            query_grid, query_heads_inner = select_block_grid(
                query, storage_tiles, heads_per_program=heads_per_program
            )
            amd_quantization._prepare_query_kernel[query_grid](
                query,
                operands.query,
                operands.query_scale,
                (
                    operands.query_summary
                    if operands.query_summary is not None
                    else operands.query_scale
                ),
                lengths_buffer,
                logical_sequence_length,
                storage_tiles,
                query.stride(0),
                query.stride(1),
                query.stride(2),
                query_heads,
                query_heads_inner,
                float(scale),
                head_dim,
                emit_summaries,
                mask_block_lengths,
                mask_rows,
                head_dim == 64 and (query_heads % 2 != 0),
                amd_quantization.is_aligned_16b(query),
                num_warps=8,
                num_stages=1,
                llvm_fn_attrs=amd_quantization.PREP_LLVM_FN_ATTRS,
            )
        if kv_heads > 0:
            mask_kv_heads = head_dim == 64 and (kv_heads % 2 != 0)
            key_grid, key_heads_inner = select_block_grid(
                combined_key, storage_tiles, heads_per_program=heads_per_program
            )
            amd_prepare_key_kernel[key_grid](
                combined_key,
                operands.key,
                operands.key_scale,
                operands.key_center,
                operands.key_center_scale,
                operands.key_summary if operands.key_summary is not None else operands.key_scale,
                operands.key_aux if operands.key_aux is not None else operands.key_scale,
                lengths_buffer,
                logical_sequence_length,
                storage_tiles,
                operands.sparse_key_blocks,
                combined_key.stride(0),
                combined_key.stride(1),
                combined_key.stride(2),
                kv_heads,
                key_heads_inner,
                head_dim,
                emit_summaries,
                mask_block_lengths,
                mask_rows,
                mask_kv_heads,
                amd_quantization.is_aligned_16b(combined_key),
                num_warps=8,
                num_stages=1,
                llvm_fn_attrs=amd_quantization.PREP_LLVM_FN_ATTRS,
            )
            value_grid, value_heads_inner = select_block_grid(
                combined_value, storage_tiles, heads_per_program=heads_per_program
            )
            amd_prepare_value_kernel[value_grid](
                combined_value,
                operands.value,
                operands.value_scale_multiplier,
                operands.value_mean,
                lengths_buffer,
                logical_sequence_length,
                storage_tiles,
                combined_value.stride(0),
                combined_value.stride(1),
                combined_value.stride(2),
                kv_heads,
                value_heads_inner,
                head_dim,
                mask_block_lengths,
                mask_rows,
                mask_kv_heads,
                amd_quantization.is_aligned_16b(combined_value),
                num_warps=8,
                num_stages=1,
                llvm_fn_attrs=amd_quantization.PREP_LLVM_FN_ATTRS,
            )


def launch_attention(
    context: PreparedContextOperands,
    query_state: PreparedQueryOperands,
    output: torch.Tensor,
    launch: ValidatedAttentionOperands,
    spec: AmdAttentionLaunch,
) -> None:
    """Launch the RDNA4 wave32 Gluon sparse attention kernel."""
    use_64bit_query_offsets = requires_64bit_query_offsets(
        launch.query_storage_sequence_length,
        launch.head_dim,
    )
    use_64bit_context_offsets = requires_64bit_context_offsets(
        launch.storage_sequence_length,
        launch.head_dim,
    )
    plan = spec.plan
    with device_context(output.device):
        grid = (launch.query_block_count, launch.heads, launch.batch)
        amd_sparse_piper_attention_kernel[grid](
            query_state.data,
            context.key,
            context.value,
            query_state.scale,
            context.key_center,
            context.key_center_scale,
            spec.parameters,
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
            use_64bit_query_offsets,
            use_64bit_context_offsets,
            launch.mask_block_lengths,
            launch.has_dense_query_suffix,
            launch.apply_coarse_residual,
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
            llvm_fn_attrs=build_llvm_fn_attrs(plan),
        )


def bind_context(
    context: PreparedContextOperands,
    *,
    plan_attention: Callable[[AttentionInputs], AttentionPlan],
) -> _ContextLauncher:
    """Own final K/V storage and folded scales for any number of local Q launches."""
    if not context.per_query_routes and context.routes_per_query == 0:
        raise ValueError("AMD sparse Piper does not implement skip_dense_routing")
    parameters = prepare_parameters(context)

    def _launch(
        bound_context: PreparedContextOperands,
        query_state: PreparedQueryOperands,
        output: torch.Tensor,
        launch: ValidatedAttentionOperands,
    ) -> None:
        selected_sparse_blocks = (
            bound_context.routes_per_query
            if bound_context.per_query_routes
            else bound_context.routes_per_query // launch.heads
        )
        plan = plan_attention(
            AttentionInputs(
                head_dim=launch.head_dim,
                query_rows=launch.query_rows,
                key_rows=launch.storage_sequence_length,
                skip_dense_routing=launch.skip_dense_routing,
                has_coarse_residual=launch.apply_coarse_residual,
                selected_key_rows=(
                    selected_sparse_blocks * TILE_ROWS
                    + launch.storage_sequence_length
                    - launch.sparse_key_blocks * TILE_ROWS
                ),
            )
        )
        launch_attention(
            bound_context,
            query_state,
            output,
            launch,
            AmdAttentionLaunch(parameters=parameters, plan=plan),
        )

    return _ContextLauncher(context, _launch)


__all__ = [
    "AmdAttentionLaunch",
    "bind_context",
    "build_llvm_fn_attrs",
    "launch_attention",
    "launch_operand_preparation",
    "prepare_parameters",
]
