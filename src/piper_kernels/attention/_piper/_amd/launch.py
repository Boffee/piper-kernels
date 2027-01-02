"""Host RDNA4 Gluon launch wrappers wrapped in ``device_context`` for Sparse Piper."""

# Gluon launch kwargs (num_warps, num_stages, llvm_fn_attrs) are outside Python signatures.
# pyright: reportCallIssue=false, reportGeneralTypeIssues=false

from __future__ import annotations

import torch

from piper_kernels._triton.amd_compiler_workarounds import (
    LDS_ONLY_FENCE_ATTRS,
    UNPINNED_WARP_PIPELINE_ATTRS,
    lds_only_fence_options,
)
from piper_kernels._triton.grid import select_block_grid
from piper_kernels._triton.runtime import device_context

from .._prepared import validate_attention_launch
from ..contracts import (
    TILE_ROWS,
    AttentionPlan,
    DenseLaunchInputs,
    PreparedContextOperands,
    PreparedKeyOperands,
    PreparedQueryOperands,
    PreparedValueOperands,
    QKPrepInputs,
    padded_sequence_length,
    unpack_qk_prep_inputs,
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


def _is_aligned_16b(
    tensor: torch.Tensor,
    strides: tuple[int, int, int] | None = None,
) -> bool:
    """Return whether 4-D row/feature accesses satisfy 16-byte vector alignment."""
    elem_bytes = tensor.element_size()
    resolved = (
        (tensor.stride(0), tensor.stride(1), tensor.stride(2)) if strides is None else strides
    )
    return (
        (8 * elem_bytes) % 16 == 0
        and tensor.stride(3) == 1
        and (tensor.shape[0] == 1 or (resolved[0] * elem_bytes) % 16 == 0)
        and (tensor.shape[1] == 1 or (resolved[1] * elem_bytes) % 16 == 0)
        and (resolved[2] * elem_bytes) % 16 == 0
        and tensor.data_ptr() % 16 == 0
    )


def launch_query_preparation(
    query: torch.Tensor,
    scale: float,
    operands: PreparedQueryOperands,
    query_summary: torch.Tensor | None,
    block_lengths: torch.Tensor | None,
    transform: QKPrepInputs | None = None,
    mean_pool_summary: bool = False,
) -> None:
    """Populate preallocated Piper Q storage via the vectorized 8-warp RDNA4 Gluon kernel."""
    batch, query_heads, query_logical_length, head_dim = query.shape
    query_storage_length = operands.data.shape[2]
    query_tiles = query_storage_length // TILE_ROWS
    if batch == 0 or query_heads == 0 or query_tiles == 0:
        return
    emit_summaries = query_summary is not None
    eff_mean_pool = emit_summaries and mean_pool_summary
    mask_block_lengths = block_lengths is not None
    query_mask_rows = (query_logical_length != query_storage_length) or mask_block_lengths
    heads_per_program = 2 if head_dim == 64 else 1
    query_grid, query_heads_inner = select_block_grid(
        query, query_tiles, cols_per_program=heads_per_program
    )
    (
        norm_weight,
        cos,
        sin,
        norm_eps,
        rotary_dim,
        has_norm,
        has_norm_weight,
        has_rope,
        partial_rope,
    ) = unpack_qk_prep_inputs(transform, head_dim)
    with device_context(query.device):
        piper_prepare_query_amd_kernel[query_grid](
            query,
            operands.data,
            operands.scale,
            query_summary if query_summary is not None else operands.scale,
            block_lengths if block_lengths is not None else operands.scale,
            norm_weight,
            cos,
            sin,
            query_logical_length,
            query_tiles,
            query.stride(0),
            query.stride(1),
            query.stride(2),
            query_heads,
            query_heads_inner,
            float(scale),
            norm_eps,
            rotary_dim,
            head_dim,
            emit_summaries,
            mask_block_lengths,
            query_mask_rows,
            head_dim == 64 and (query_heads % 2 != 0),
            _is_aligned_16b(query),
            has_norm,
            has_norm_weight,
            has_rope,
            partial_rope,
            eff_mean_pool,
            num_warps=8,
            num_stages=1,
            **lds_only_fence_options(True),
        )


def launch_key_preparation(
    key: torch.Tensor,
    operands: PreparedKeyOperands,
    block_lengths: torch.Tensor | None,
    global_block_offset: int = 0,
    transform: QKPrepInputs | None = None,
    mean_pool_summary: bool = False,
) -> None:
    """Populate preallocated Piper K storage via the vectorized 8-warp RDNA4 Gluon kernel."""
    batch, kv_heads, chunk_logical_length, head_dim = key.shape
    chunk_storage_length = padded_sequence_length(chunk_logical_length)
    chunk_tiles = chunk_storage_length // TILE_ROWS
    total_tiles = operands.key.shape[2] // TILE_ROWS
    if batch == 0 or kv_heads == 0 or chunk_tiles == 0:
        return
    emit_summaries = operands.key_summary is not None
    eff_mean_pool = emit_summaries and mean_pool_summary
    mask_block_lengths = block_lengths is not None
    kv_mask_rows = (chunk_logical_length != chunk_storage_length) or mask_block_lengths
    heads_per_program = 2 if head_dim == 64 else 1
    mask_kv_heads = head_dim == 64 and (kv_heads % 2 != 0)
    key_grid, key_heads_inner = select_block_grid(
        key, chunk_tiles, cols_per_program=heads_per_program
    )
    (
        norm_weight,
        cos,
        sin,
        norm_eps,
        rotary_dim,
        has_norm,
        has_norm_weight,
        has_rope,
        partial_rope,
    ) = unpack_qk_prep_inputs(transform, head_dim)
    with device_context(key.device):
        piper_prepare_key_amd_kernel[key_grid](
            key,
            operands.key,
            operands.key_scale,
            operands.key_center,
            operands.key_center_scale,
            operands.key_summary if operands.key_summary is not None else operands.key_scale,
            operands.key_aux
            if (operands.key_aux is not None and not eff_mean_pool)
            else operands.key_scale,
            block_lengths if block_lengths is not None else operands.key_scale,
            norm_weight,
            cos,
            sin,
            chunk_logical_length,
            total_tiles,
            operands.sparse_key_blocks,
            global_block_offset,
            key.stride(0),
            key.stride(1),
            key.stride(2),
            kv_heads,
            key_heads_inner,
            norm_eps,
            rotary_dim,
            head_dim,
            emit_summaries,
            mask_block_lengths,
            kv_mask_rows,
            mask_kv_heads,
            _is_aligned_16b(key),
            has_norm,
            has_norm_weight,
            has_rope,
            partial_rope,
            eff_mean_pool,
            num_warps=8,
            num_stages=1,
            enable_fp_fusion=False,
            **lds_only_fence_options(True),
        )


def launch_value_preparation(
    value: torch.Tensor,
    operands: PreparedValueOperands,
    block_lengths: torch.Tensor | None,
    global_block_offset: int = 0,
) -> None:
    """Populate preallocated 5-D Piper V storage via the vectorized 8-warp RDNA4 Gluon kernel."""
    batch, kv_heads, chunk_logical_length, head_dim = value.shape
    chunk_storage_length = padded_sequence_length(chunk_logical_length)
    chunk_tiles = chunk_storage_length // TILE_ROWS
    total_tiles = operands.value_mean.shape[2]
    if batch == 0 or kv_heads == 0 or chunk_tiles == 0:
        return
    mask_block_lengths = block_lengths is not None
    kv_mask_rows = (chunk_logical_length != chunk_storage_length) or mask_block_lengths
    heads_per_program = 2 if head_dim == 64 else 1
    mask_kv_heads = head_dim == 64 and (kv_heads % 2 != 0)
    value_grid, value_heads_inner = select_block_grid(
        value, chunk_tiles, cols_per_program=heads_per_program
    )
    with device_context(value.device):
        piper_prepare_value_amd_kernel[value_grid](
            value,
            operands.value,
            operands.value_scale_multiplier,
            operands.value_mean,
            block_lengths if block_lengths is not None else operands.value_scale_multiplier,
            chunk_logical_length,
            total_tiles,
            global_block_offset,
            value.stride(0),
            value.stride(1),
            value.stride(2),
            kv_heads,
            value_heads_inner,
            head_dim,
            mask_block_lengths,
            kv_mask_rows,
            mask_kv_heads,
            _is_aligned_16b(value),
            num_warps=8,
            num_stages=1,
            **lds_only_fence_options(True),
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
    aligned_output = _is_aligned_16b(output, launch.output_strides)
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
            num_stages=plan.num_stages,
            llvm_fn_attrs=build_llvm_fn_attrs(plan),
        )


__all__ = [
    "build_llvm_fn_attrs",
    "launch_attention",
    "launch_key_preparation",
    "launch_query_preparation",
    "launch_value_preparation",
]
