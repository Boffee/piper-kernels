"""Thin NVIDIA SM8x/SM12x host launcher for dense Piper Attention (sync ``cp.async`` & SM12x WS)."""

# Gluon JITFunction grid launches pass constexprs and compiler kwargs dynamically.
# pyright: reportArgumentType=false, reportCallIssue=false

from __future__ import annotations

from dataclasses import replace

import torch
import triton
from torch._subclasses.fake_tensor import is_fake
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor

from piper_kernels._triton.runtime import device_context
from piper_kernels.attention._kernels.qk_quantization.int8.sage import dispatch as qk_quantization

from .._launch import prepare_chunk_centered_key, prepare_chunk_centered_value
from ..contracts import (
    PiperAttentionExecutionPlan,
    PiperAttentionOperands,
    PreparedAttentionOperands,
    PreparedContextOperands,
    PreparedQueryOperands,
)
from ..kernels import BLOCK_N
from ..validation import (
    normalize_window_bounds,
    resolve_attention_outputs,
    validate_attention_launch,
    validate_query_offset,
)
from .kernels import piper_attention_nvidia_kernel, piper_attention_ws_nvidia_kernel

_TMA_MAX_ROWS = 1 << 31


def _can_use_ws_tma(context: PreparedContextOperands, *, rows: int, head_dim: int) -> bool:
    """Return whether K/V operands and rows satisfy SM12x TMA warp-specialized launch bounds."""
    if rows <= BLOCK_N:
        return False
    key = context.key
    value = context.value
    return (
        key.is_contiguous()
        and value.is_contiguous()
        and (is_fake(key) or key.data_ptr() % 16 == 0)
        and (is_fake(value) or value.data_ptr() % 16 == 0)
        and (key.numel() // head_dim) < _TMA_MAX_ROWS
        and (value.numel() // BLOCK_N) < _TMA_MAX_ROWS
    )


def prepare_context(
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    is_causal: bool,
    execution_plan: PiperAttentionExecutionPlan,
    window_left: int | None = None,
    window_right: int | None = None,
) -> PreparedContextOperands:
    """Prepare validated K/V once into K64-padded per-token and 5-D tile-packed storage."""
    key_length = key.shape[2]
    eff_left, eff_right, _ = normalize_window_bounds(is_causal, window_left, window_right)
    with device_context(key.device):
        padded_key_length = int(triton.cdiv(key_length, BLOCK_N)) * BLOCK_N
        key_int8, key_scale, key_center = prepare_chunk_centered_key(
            key,
            storage_key_length=padded_key_length,
            scale_storage_length=padded_key_length,
        )
        value_int8, value_scale_multiplier, value_mean = prepare_chunk_centered_value(
            value,
            storage_key_length=padded_key_length,
            scale_storage_length=padded_key_length,
        )
    return PreparedContextOperands(
        key=key_int8,
        value=value_int8,
        key_scale=key_scale,
        key_center=key_center,
        value_scale_multiplier=value_scale_multiplier,
        value_mean=value_mean,
        key_length=key_length,
        is_causal=is_causal,
        execution_plan=execution_plan,
        window_left=eff_left,
        window_right=eff_right,
    )


def prepare_quantized_context(
    context: PreparedContextOperands,
    *,
    execution_plan: PiperAttentionExecutionPlan,
) -> PreparedContextOperands:
    """Attach the NVIDIA execution plan to pre-quantized K/V context operands."""
    return replace(context, execution_plan=execution_plan)


def prepare_query(
    query: torch.Tensor,
    scale: float,
    *,
    execution_plan: PiperAttentionExecutionPlan,
    global_row_offset: int = 0,
) -> PreparedQueryOperands:
    """Prepare Q with per-token FP32 scales at a tile-aligned global origin."""
    batch, heads, query_length, head_dim = query.shape
    validate_query_offset(
        global_row_offset, block_rows=execution_plan.block_m, name="global_row_offset"
    )
    storage_query_length = int(triton.cdiv(query_length, BLOCK_N)) * BLOCK_N
    with device_context(query.device):
        query_int8, query_scale = qk_quantization.prepare_query(
            query,
            scale,
            granularity="per_token",
            storage_query_length=storage_query_length,
        )
    return PreparedQueryOperands(
        data=query_int8,
        scale=query_scale,
        shape=(batch, heads, query_length, head_dim),
        dtype=query.dtype,
        global_row_offset=global_row_offset,
    )


def prepare_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scale: float,
    is_causal: bool,
    *,
    execution_plan: PiperAttentionExecutionPlan,
    window_left: int | None = None,
    window_right: int | None = None,
) -> PreparedAttentionOperands:
    """Prepare all operands and allocate output before timed or captured launches."""
    context = prepare_context(
        key,
        value,
        is_causal=is_causal,
        execution_plan=execution_plan,
        window_left=window_left,
        window_right=window_right,
    )
    prepared_query = prepare_query(query, scale, execution_plan=execution_plan)
    output = torch.empty(query.shape, device=query.device, dtype=query.dtype)
    return PreparedAttentionOperands(context=context, query=prepared_query, output=output)


def launch_attention_into(
    context: PreparedContextOperands,
    query: PreparedQueryOperands,
    output: torch.Tensor,
    *,
    query_start: int = 0,
    query_rows: int | None = None,
    lse: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
) -> torch.Tensor:
    """Launch a local Q window into caller-owned BHSD output storage."""
    plan = context.execution_plan
    assert plan is not None
    rows = validate_attention_launch(
        context,
        query,
        output,
        block_rows=plan.block_m,
        query_start=query_start,
        query_rows=query_rows,
        lse=lse,
        sinks=sinks,
    )
    if query.shape[0] == 0:
        return output
    batch, heads, _query_length, head_dim = query.shape
    global_query_start = query.global_row_offset + query_start
    query_storage = query.data.shape[2]
    key_storage = context.key.shape[2]
    key_chunks = context.value_mean.shape[2]
    aligned_output = (
        output.stride(3) == 1
        and (output.shape[0] == 1 or output.stride(0) % 2 == 0)
        and (output.shape[1] == 1 or output.stride(1) % 2 == 0)
        and output.stride(2) % 2 == 0
        and (is_fake(output) or output.data_ptr() % 4 == 0)
    )
    eff_left, eff_right, window_mode = normalize_window_bounds(
        context.is_causal, context.window_left, context.window_right
    )
    query_heads_per_kv_head = heads // context.key.shape[1]
    use_ws = plan.kernel == "ws" and _can_use_ws_tma(context, rows=rows, head_dim=head_dim)

    with device_context(output.device):
        if use_ws:
            k_cols = 64 if head_dim == 64 else 128
            k_layout = gl.NVMMASharedLayout.get_default_for([BLOCK_N, k_cols], gl.int8)
            v_layout = gl.NVMMASharedLayout.get_default_for([head_dim, BLOCK_N], gl.int8)
            k_desc = TensorDescriptor(
                context.key,
                [context.key.numel() // head_dim, head_dim],
                [head_dim, 1],
                [BLOCK_N, k_cols],
                k_layout,
            )
            v_desc = TensorDescriptor(
                context.value,
                [context.value.numel() // BLOCK_N, BLOCK_N],
                [BLOCK_N, 1],
                [head_dim, BLOCK_N],
                v_layout,
            )
            piper_attention_ws_nvidia_kernel[(triton.cdiv(rows, 128), heads, batch)](
                query.data,
                k_desc,
                v_desc,
                query.scale,
                context.key_scale,
                context.key_center,
                context.value_scale_multiplier,
                context.value_mean,
                output,
                rows,
                context.key_length,
                query_storage,
                key_storage,
                heads,
                key_chunks,
                query_start,
                global_query_start,
                output.stride(0),
                output.stride(1),
                output.stride(2),
                query_heads_per_kv_head,
                head_dim,
                window_mode,
                plan.num_stages,
                aligned_output,
                lse_ptr=lse,
                stride_lb=0 if lse is None else lse.stride(0),
                stride_lh=0 if lse is None else lse.stride(1),
                stride_lm=1 if lse is None else lse.stride(2),
                window_left=-1 if eff_left is None else eff_left,
                window_right=-1 if eff_right is None else eff_right,
                store_lse=lse is not None,
                sinks_ptr=sinks,
                stride_s=0 if sinks is None else sinks.stride(0),
                has_sink=sinks is not None,
                num_warps=8,
                num_stages=1,
            )
        else:
            block_m = BLOCK_N if (plan.kernel == "ws" and rows <= BLOCK_N) else plan.block_m
            n_stages = min(plan.num_stages, 2) if head_dim == 256 else plan.num_stages
            compile_options = {} if plan.max_registers is None else {"maxnreg": plan.max_registers}
            piper_attention_nvidia_kernel[(triton.cdiv(rows, block_m), heads, batch)](
                query.data,
                context.key,
                context.value,
                query.scale,
                context.key_scale,
                context.key_center,
                context.value_scale_multiplier,
                context.value_mean,
                output,
                rows,
                context.key_length,
                query_storage,
                key_storage,
                heads,
                key_chunks,
                query_start,
                global_query_start,
                output.stride(0),
                output.stride(1),
                output.stride(2),
                query_heads_per_kv_head,
                head_dim,
                window_mode,
                block_m,
                n_stages,
                aligned_output,
                lse_ptr=lse,
                stride_lb=0 if lse is None else lse.stride(0),
                stride_lh=0 if lse is None else lse.stride(1),
                stride_lm=1 if lse is None else lse.stride(2),
                window_left=-1 if eff_left is None else eff_left,
                window_right=-1 if eff_right is None else eff_right,
                store_lse=lse is not None,
                sinks_ptr=sinks,
                stride_s=0 if sinks is None else sinks.stride(0),
                has_sink=sinks is not None,
                num_warps=block_m // 16,
                num_stages=1,
                **compile_options,
            )
    return output


def launch_attention(prepared: PreparedAttentionOperands) -> torch.Tensor:
    """Reuse the prepared output without allocating or preparing operands."""
    return launch_attention_into(prepared.context, prepared.query, prepared.output)


def run_attention(
    operands: PiperAttentionOperands,
    *,
    execution_plan: PiperAttentionExecutionPlan,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Run NVIDIA Piper Attention preparation and its Gluon recurrence."""
    if operands.query.shape[0] == 0:
        empty_out, empty_lse = resolve_attention_outputs(
            operands.query,
            return_lse=operands.return_lse,
            output=operands.output,
            lse=operands.lse,
        )
        if not operands.return_lse:
            return empty_out
        assert empty_lse is not None
        return empty_out, empty_lse

    eff_left, eff_right, _ = normalize_window_bounds(
        operands.is_causal, operands.window_left, operands.window_right
    )
    context = prepare_context(
        operands.key,
        operands.value,
        is_causal=operands.is_causal,
        execution_plan=execution_plan,
        window_left=eff_left,
        window_right=eff_right,
    )
    prepared_query = prepare_query(operands.query, operands.scale, execution_plan=execution_plan)
    target_out, target_lse = resolve_attention_outputs(
        operands.query,
        return_lse=operands.return_lse,
        output=operands.output,
        lse=operands.lse,
    )
    result = launch_attention_into(
        context,
        prepared_query,
        target_out,
        lse=target_lse,
        sinks=operands.sinks,
    )
    if operands.return_lse:
        assert target_lse is not None
        return result, target_lse
    return result


__all__ = [
    "launch_attention",
    "launch_attention_into",
    "prepare_attention",
    "prepare_context",
    "prepare_quantized_context",
    "prepare_query",
    "run_attention",
]
