"""Shared host Triton launchers wrapped in ``device_context`` for dense ConvRot projections."""

# Triton JITFunction grid launches pass constexprs and compiler options dynamically.
# pyright: reportArgumentType=false, reportCallIssue=false

from __future__ import annotations

import torch
import triton

from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.runtime import device_context
from piper_kernels.attention._kernels.qk_quantization.int8.sage.reference import (
    resolve_qk_quantization,
)
from piper_kernels.attention._piper import dispatch as _piper_dispatch

from .contracts import (
    DenseKeyOperands,
    DenseProjectionPlan,
    DenseQueryOperands,
    DenseValueOperands,
)
from .kernels import (
    int8_piper_chunk_dequantized_input_mean_kernel,
    int8_piper_project_key_kernel,
    int8_piper_project_prepared_chunk_means_kernel,
    int8_piper_project_query_kernel,
    int8_piper_project_value_kernel,
)

_MEAN_BLOCK_K = 128


def project_value_chunk_means(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    weight_qdata: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    block_n: int,
    block_k: int,
    out: torch.Tensor,
) -> None:
    """Compute per-1024-token represented input means and project them into ``out[B, H, C, D]``."""
    batch, sequence_length, input_features = input_qdata.shape
    if batch == 0:
        return
    _, heads, chunk_count, head_dim = out.shape
    output_features = weight_qdata.shape[0]
    chunk_input_means = torch.empty(
        (batch, chunk_count, input_features),
        device=input_qdata.device,
        dtype=torch.float32,
    )
    with device_context(input_qdata.device):
        int8_piper_chunk_dequantized_input_mean_kernel[
            (chunk_count, triton.cdiv(input_features, _MEAN_BLOCK_K), batch)
        ](
            input_qdata,
            input_scale,
            chunk_input_means,
            sequence_length,
            chunk_count,
            input_features=input_features,
            block_k=_MEAN_BLOCK_K,
            num_warps=4,
        )
        int8_piper_project_prepared_chunk_means_kernel[
            (triton.cdiv(output_features, block_n), chunk_count, batch)
        ](
            chunk_input_means,
            weight_qdata,
            weight_scale,
            out,
            chunk_count,
            input_features=input_features,
            output_features=output_features,
            heads=heads,
            head_dim=head_dim,
            block_n=block_n,
            block_k=block_k,
            bias_ptr=bias,
            num_warps=4,
        )


def launch_triton_query(
    operands: DenseQueryOperands,
    plan: DenseProjectionPlan,
) -> None:
    """Emit INT8 Q directly from the shared FP32 Q/K Triton projection."""
    query, query_scale = operands.out
    batch, heads, storage_length, head_dim = query.shape
    per_thread_scales = resolve_qk_quantization(query_scale, storage_length) == "per_thread"
    sequence_length = operands.input_qdata.shape[1]
    chunk_rows = sequence_length if operands.chunk_rows is None else operands.chunk_rows
    if batch == 0:
        return
    execution_plan = plan.to_execution_plan()
    with device_context(operands.input_qdata.device):
        for (
            grid,
            row_block_offset,
            aligned_rows,
            aligned_projection,
        ) in execution_plan.iter_row_block_launches(
            batch, chunk_rows, operands.input_qdata.shape[2], heads, block_m=64
        ):
            int8_piper_project_query_kernel[grid](
                operands.input_qdata,
                operands.input_scale,
                operands.weight_qdata,
                operands.weight_scale,
                operands.norm_weight,
                operands.cos,
                operands.sin,
                query,
                query_scale,
                row_block_offset,
                operands.chunk_start,
                chunk_rows,
                sequence_length,
                storage_length,
                batch,
                input_features=operands.input_qdata.shape[2],
                heads=heads,
                head_dim=head_dim,
                rotary_dim=operands.cos.shape[1],
                norm_epsilon=operands.norm_epsilon,
                softmax_scale=operands.softmax_scale,
                bias_ptr=operands.bias,
                heads_per_program=execution_plan.heads_per_program,
                block_k=execution_plan.block_k,
                group_m=execution_plan.group_m,
                round_rsqrt_to_nearest=execution_plan.round_rsqrt_to_nearest,
                aligned_projection=aligned_projection,
                mask_ragged_tail=not aligned_rows,
                per_thread_scales=per_thread_scales,
                num_warps=execution_plan.num_warps,
                num_stages=execution_plan.num_stages,
                **lds_only_fence_options(execution_plan.lds_only_fences),
            )


def launch_triton_key(
    operands: DenseKeyOperands,
    plan: DenseProjectionPlan,
) -> None:
    """Project K once into BF16 storage via Triton, then quantize per 1024-token chunk."""
    batch, sequence_length, input_features = operands.input_qdata.shape
    if batch == 0:
        return
    key_int8, key_scale, key_center = operands.out
    _, heads, storage_length, head_dim = key_int8.shape
    stored = operands.input_qdata.new_empty(
        (batch, heads, sequence_length, head_dim), dtype=torch.bfloat16
    )
    execution_plan = plan.to_execution_plan()
    with device_context(operands.input_qdata.device):
        for (
            grid,
            offset,
            aligned_rows,
            aligned_projection,
        ) in execution_plan.iter_row_block_launches(batch, sequence_length, input_features, heads):
            int8_piper_project_key_kernel[grid](
                operands.input_qdata,
                operands.input_scale,
                operands.weight_qdata,
                operands.weight_scale,
                operands.norm_weight,
                operands.cos,
                operands.sin,
                stored,
                batch * sequence_length,
                sequence_length,
                offset,
                input_features=input_features,
                heads=heads,
                heads_per_program=execution_plan.heads_per_program,
                head_dim=head_dim,
                rotary_dim=operands.cos.shape[1],
                norm_epsilon=operands.norm_epsilon,
                aligned_projection=aligned_projection,
                mask_ragged_tail=not aligned_rows,
                block_m=execution_plan.block_m,
                block_n=head_dim * execution_plan.heads_per_program,
                block_k=execution_plan.block_k,
                round_rsqrt_to_nearest=execution_plan.round_rsqrt_to_nearest,
                group_m=execution_plan.group_m,
                bias_ptr=operands.bias,
                num_warps=execution_plan.num_warps,
                num_stages=execution_plan.num_stages,
                **lds_only_fence_options(execution_plan.lds_only_fences),
            )
        _piper_dispatch.prepare_chunk_centered_key(
            stored,
            grouped=resolve_qk_quantization(key_scale, storage_length) == "per_warp",
            storage_key_length=storage_length,
            out=(key_int8, key_scale, key_center),
        )


def launch_triton_value(
    operands: DenseValueOperands,
    plan: DenseProjectionPlan,
) -> None:
    """Project directly into dense V1024-centered per-token V via Triton."""
    value, multiplier, mean = operands.out
    batch, heads, head_dim, storage = value.shape
    if batch == 0:
        return
    sequence = operands.input_qdata.shape[1]
    execution_plan = plan.to_execution_plan()
    with device_context(operands.input_qdata.device):
        project_value_chunk_means(
            operands.input_qdata,
            operands.input_scale,
            operands.weight_qdata,
            operands.weight_scale,
            operands.bias,
            block_n=execution_plan.resolve_value_mean_block_n(head_dim),
            block_k=execution_plan.block_k,
            out=mean,
        )
        for (
            grid,
            offset,
            _aligned_rows,
            aligned_projection,
        ) in execution_plan.iter_row_block_launches(
            batch, sequence, operands.input_qdata.shape[2], heads, block_m=64
        ):
            int8_piper_project_value_kernel[grid](
                operands.input_qdata,
                operands.input_scale,
                operands.weight_qdata,
                operands.weight_scale,
                mean,
                value,
                multiplier,
                operands.bias,
                sequence,
                storage,
                mean.shape[2],
                batch,
                offset,
                input_features=operands.input_qdata.shape[2],
                heads=heads,
                head_dim=head_dim,
                heads_per_program=execution_plan.heads_per_program,
                block_k=execution_plan.block_k,
                group_m=execution_plan.group_m,
                packed_amd=plan.packed_value,
                aligned_projection=aligned_projection,
                num_warps=execution_plan.num_warps,
                num_stages=execution_plan.num_stages,
                **lds_only_fence_options(execution_plan.lds_only_fences),
            )


__all__ = [
    "launch_triton_key",
    "launch_triton_query",
    "launch_triton_value",
    "project_value_chunk_means",
]
