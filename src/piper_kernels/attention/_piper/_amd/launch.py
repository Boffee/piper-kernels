"""Host RDNA4 Gluon launch wrappers wrapped in ``device_context`` for Sparse Piper."""

# Gluon launch kwargs (num_warps, num_stages, llvm_fn_attrs) are outside Python signatures.
# pyright: reportCallIssue=false, reportGeneralTypeIssues=false

from __future__ import annotations

import torch
from torch._subclasses.fake_tensor import is_fake

from piper_kernels._triton.amd_compiler_workarounds import (
    LDS_ONLY_FENCE_ATTRS,
    UNPINNED_WARP_PIPELINE_ATTRS,
)
from piper_kernels._triton.runtime import device_context
from piper_kernels.attention._kernels._grid import select_block_grid

from .._prepared import validate_attention_launch
from ..contracts import (
    TILE_ROWS,
    AttentionPlan,
    DenseLaunchInputs,
    PreparedAttentionOperands,
    PreparedContextOperands,
    PreparedQueryOperands,
)
from .kernels import (
    piper_attention_amd_kernel,
    piper_prepare_key_amd_kernel,
    piper_prepare_query_amd_kernel,
    piper_prepare_value_amd_kernel,
)

WGP_LLVM_FN_ATTRS: tuple[tuple[str, str], ...] = (
    ("target-features", "-cumode"),
    *UNPINNED_WARP_PIPELINE_ATTRS,
    *LDS_ONLY_FENCE_ATTRS,
)
CU_LLVM_FN_ATTRS: tuple[tuple[str, str], ...] = (
    ("target-features", "+cumode"),
    *UNPINNED_WARP_PIPELINE_ATTRS,
    *LDS_ONLY_FENCE_ATTRS,
)


def build_llvm_fn_attrs(plan: AttentionPlan) -> tuple[tuple[str, str], ...]:
    """Assemble RDNA4 LLVM function attributes for ``piper_attention_amd_kernel``."""
    return WGP_LLVM_FN_ATTRS if plan.wgp_mode else CU_LLVM_FN_ATTRS


def _is_output_aligned_16b(
    output: torch.Tensor,
    strides: tuple[int, int, int] | None = None,
) -> bool:
    """Return whether ``output`` supports 16-byte aligned vectorized stores."""
    elem_bytes = output.element_size()
    resolved = (
        (output.stride(0), output.stride(1), output.stride(2)) if strides is None else strides
    )
    return (
        output.stride(3) == 1
        and (output.shape[0] == 1 or (resolved[0] * elem_bytes) % 16 == 0)
        and (output.shape[1] == 1 or (resolved[1] * elem_bytes) % 16 == 0)
        and (resolved[2] * elem_bytes) % 16 == 0
        and (is_fake(output) or output.data_ptr() % 16 == 0)
    )


def _is_aligned_16b(tensor: torch.Tensor) -> bool:
    """Return whether vector loads along features satisfy 16-byte address alignment."""
    element_bytes = tensor.element_size()
    return (
        (8 * element_bytes) % 16 == 0
        and tensor.stride(3) == 1
        and (is_fake(tensor) or tensor.data_ptr() % 16 == 0)
        and all((stride * element_bytes) % 16 == 0 for stride in tensor.stride()[:3])
    )


def launch_operand_preparation(
    query: torch.Tensor,
    combined_key: torch.Tensor,
    combined_value: torch.Tensor,
    scale: float,
    operands: PreparedAttentionOperands,
) -> None:
    """Populate preallocated sparse-Piper operands using vectorized 8-warp RDNA4 Gluon kernels."""
    _batch, query_heads, query_logical_length, head_dim = query.shape
    kv_heads = combined_key.shape[1]
    kv_logical_length = combined_key.shape[2]
    query_storage_length = operands.query.shape[2]
    kv_storage_length = operands.key.shape[2]
    query_tiles = query_storage_length // TILE_ROWS
    kv_tiles = kv_storage_length // TILE_ROWS
    if query_tiles == 0 and kv_tiles == 0:
        return
    block_lengths = operands.block_lengths
    emit_summaries = operands.query_summary is not None
    mask_block_lengths = block_lengths is not None
    query_mask_rows = (query_logical_length != query_storage_length) or mask_block_lengths
    kv_mask_rows = (kv_logical_length != kv_storage_length) or mask_block_lengths
    heads_per_program = 2 if head_dim == 64 else 1
    lengths_buffer = block_lengths if block_lengths is not None else operands.key_scale

    with device_context(combined_key.device):
        if query_heads > 0 and query_tiles > 0:
            query_grid, query_heads_inner = select_block_grid(
                query, query_tiles, heads_per_program=heads_per_program
            )
            piper_prepare_query_amd_kernel[query_grid](
                query,
                operands.query,
                operands.query_scale,
                (
                    operands.query_summary
                    if operands.query_summary is not None
                    else operands.query_scale
                ),
                lengths_buffer,
                query_logical_length,
                query_tiles,
                query.stride(0),
                query.stride(1),
                query.stride(2),
                query_heads,
                query_heads_inner,
                float(scale),
                head_dim,
                emit_summaries,
                mask_block_lengths,
                query_mask_rows,
                head_dim == 64 and (query_heads % 2 != 0),
                _is_aligned_16b(query),
                num_warps=8,
                num_stages=1,
                llvm_fn_attrs=LDS_ONLY_FENCE_ATTRS,
            )
        if kv_heads > 0 and kv_tiles > 0:
            mask_kv_heads = head_dim == 64 and (kv_heads % 2 != 0)
            key_grid, key_heads_inner = select_block_grid(
                combined_key, kv_tiles, heads_per_program=heads_per_program
            )
            piper_prepare_key_amd_kernel[key_grid](
                combined_key,
                operands.key,
                operands.key_scale,
                operands.key_center,
                operands.key_center_scale,
                operands.key_summary if operands.key_summary is not None else operands.key_scale,
                operands.key_aux if operands.key_aux is not None else operands.key_scale,
                lengths_buffer,
                kv_logical_length,
                kv_tiles,
                operands.sparse_key_blocks,
                combined_key.stride(0),
                combined_key.stride(1),
                combined_key.stride(2),
                kv_heads,
                key_heads_inner,
                head_dim,
                emit_summaries,
                mask_block_lengths,
                kv_mask_rows,
                mask_kv_heads,
                _is_aligned_16b(combined_key),
                num_warps=8,
                num_stages=1,
                enable_fp_fusion=False,
                llvm_fn_attrs=LDS_ONLY_FENCE_ATTRS,
            )
            value_grid, value_heads_inner = select_block_grid(
                combined_value, kv_tiles, heads_per_program=heads_per_program
            )
            piper_prepare_value_amd_kernel[value_grid](
                combined_value,
                operands.value,
                operands.value_scale_multiplier,
                operands.value_mean,
                lengths_buffer,
                kv_logical_length,
                kv_tiles,
                combined_value.stride(0),
                combined_value.stride(1),
                combined_value.stride(2),
                kv_heads,
                value_heads_inner,
                head_dim,
                mask_block_lengths,
                kv_mask_rows,
                mask_kv_heads,
                _is_aligned_16b(combined_value),
                num_warps=8,
                num_stages=1,
                llvm_fn_attrs=LDS_ONLY_FENCE_ATTRS,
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
    """Validate and launch one query window for RDNA4 pinned-VOPD execution."""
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
    use_64bit_query_offsets = launch.query_storage_sequence_length * (launch.head_dim // 8) > (
        1 << 31
    )
    use_64bit_context_offsets = launch.storage_sequence_length * launch.head_dim > (1 << 32)
    aligned_output = _is_output_aligned_16b(output, launch.output_strides)
    with device_context(output.device):
        grid = (launch.query_block_count, launch.heads, launch.batch)
        piper_attention_amd_kernel[grid](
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
            use_64bit_query_offsets,
            use_64bit_context_offsets,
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
            llvm_fn_attrs=build_llvm_fn_attrs(plan),
        )


__all__ = [
    "build_llvm_fn_attrs",
    "launch_attention",
    "launch_operand_preparation",
]
