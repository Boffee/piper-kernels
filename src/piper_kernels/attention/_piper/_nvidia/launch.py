"""Thin NVIDIA SM8x/SM12x host launcher for dense Piper Attention."""

# Gluon JITFunction grid launches pass constexprs and compiler kwargs dynamically.
# pyright: reportArgumentType=false, reportCallIssue=false

from __future__ import annotations

from dataclasses import dataclass, replace

import torch
import triton

from piper_kernels._triton.mixed_int8 import install_uint8_int8_dot_hook
from piper_kernels._triton.runtime import device_context
from piper_kernels.attention._kernels.qk_quantization.int8.sage import triton as qk_quantization
from piper_kernels.attention._kernels.qk_quantization.int8.sage.reference import count_key_scales

from .._launch import launch_quantize_key_k1024, launch_quantize_value_k1024
from ..contracts import (
    KeyPrepOperands,
    PiperAttentionExecutionPlan,
    PiperAttentionOperands,
    PreparedAttentionOperands,
    PreparedContextOperands,
    PreparedQueryOperands,
    ValuePrepOperands,
)
from ..kernels import BLOCK_N, CENTER_CHUNK
from ..validation import (
    normalize_window_bounds,
    resolve_attention_outputs,
    validate_attention_launch,
    validate_query_offset,
)
from .kernels import dense_piper_attention_nvidia_kernel

_NUM_WARPS = 4


@dataclass(frozen=True, slots=True)
class NvidiaAttentionLaunch:
    """Resolved NVIDIA dense Piper Gluon launch parameters."""

    block_m: int
    max_registers: int | None = None
    fuse_query_quantization: bool = False
    output_ctas_per_sm: int = 0

    def to_execution_plan(self) -> PiperAttentionExecutionPlan:
        """Convert launch parameters into the serializable execution plan contract."""
        return PiperAttentionExecutionPlan(
            block_m=self.block_m,
            max_registers=self.max_registers,
            fuse_query_quantization=self.fuse_query_quantization,
            output_ctas_per_sm=self.output_ctas_per_sm,
        )


def _prepare_key_k1024(
    key: torch.Tensor,
    *,
    storage_key_length: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch, heads, key_length, head_dim = key.shape
    chunk_count = int(triton.cdiv(key_length, CENTER_CHUNK))
    scale_count = count_key_scales(storage_key_length, "per_thread")
    key_int8 = torch.empty(
        (batch, heads, storage_key_length, head_dim), device=key.device, dtype=torch.int8
    )
    key_scale = torch.empty((batch, heads, scale_count), device=key.device, dtype=torch.float32)
    key_center = torch.empty(
        (batch, heads, chunk_count, head_dim), device=key.device, dtype=torch.float32
    )
    key_strides = (
        0 if batch <= 1 else key.stride(0),
        0 if heads <= 1 else key.stride(1),
        key.stride(2),
        0 if batch <= 1 else key_int8.stride(0),
        0 if heads <= 1 else key_int8.stride(1),
        key_int8.stride(2),
        0 if batch <= 1 else key_scale.stride(0),
        0 if heads <= 1 else key_scale.stride(1),
        0 if batch <= 1 else key_center.stride(0),
        0 if heads <= 1 else key_center.stride(1),
    )
    launch_quantize_key_k1024(
        KeyPrepOperands(
            key=key,
            key_int8=key_int8,
            key_scale=key_scale,
            key_center=key_center,
            storage_key_length=storage_key_length,
            key_strides=key_strides,
        ),
        grouped=False,
    )
    return key_int8, key_scale, key_center


def _prepare_value_k1024(
    value: torch.Tensor,
    *,
    storage_key_length: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch, heads, key_length, head_dim = value.shape
    chunk_count = int(triton.cdiv(key_length, CENTER_CHUNK))
    value_int8 = torch.empty(
        (batch, heads, head_dim, storage_key_length), device=value.device, dtype=torch.int8
    )
    value_scale_multiplier = torch.empty(
        (batch, heads, storage_key_length), device=value.device, dtype=torch.float32
    )
    value_mean = torch.empty(
        (batch, heads, chunk_count, head_dim), device=value.device, dtype=torch.float32
    )
    value_strides = (
        0 if batch <= 1 else value.stride(0),
        0 if heads <= 1 else value.stride(1),
        value.stride(2),
        0 if batch <= 1 else value_int8.stride(0),
        0 if heads <= 1 else value_int8.stride(1),
        0 if batch <= 1 else value_scale_multiplier.stride(0),
        0 if heads <= 1 else value_scale_multiplier.stride(1),
        0 if batch <= 1 else value_mean.stride(0),
        0 if heads <= 1 else value_mean.stride(1),
    )
    launch_quantize_value_k1024(
        ValuePrepOperands(
            value=value,
            value_int8=value_int8,
            value_scale_multiplier=value_scale_multiplier,
            value_mean=value_mean,
            meta_storage_length=storage_key_length,
            value_strides=value_strides,
        )
    )
    return value_int8, value_scale_multiplier, value_mean


def prepare_context(
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    is_causal: bool,
    execution_plan: PiperAttentionExecutionPlan,
    window_left: int | None = None,
    window_right: int | None = None,
) -> PreparedContextOperands:
    """Prepare validated K/V once into K64-padded per-thread storage."""
    key_length = key.shape[2]
    eff_left, eff_right, _ = normalize_window_bounds(is_causal, window_left, window_right)
    with device_context(key.device):
        install_uint8_int8_dot_hook()
        padded_key_length = int(triton.cdiv(key_length, BLOCK_N)) * BLOCK_N
        key_int8, key_scale, key_center = _prepare_key_k1024(
            key,
            storage_key_length=padded_key_length,
        )
        value_int8, value_scale_multiplier, value_mean = _prepare_value_k1024(
            value,
            storage_key_length=padded_key_length,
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
    """Install the mixed-sign MMA hook and attach the NVIDIA plan to pre-quantized K/V."""
    with device_context(context.key.device):
        install_uint8_int8_dot_hook()
    return replace(context, execution_plan=execution_plan)


def prepare_query(
    query: torch.Tensor,
    scale: float,
    *,
    execution_plan: PiperAttentionExecutionPlan,
    global_row_offset: int = 0,
) -> PreparedQueryOperands:
    """Prepare Q using its K/V plan and a tile-aligned global origin."""
    batch, heads, query_length, head_dim = query.shape
    validate_query_offset(
        global_row_offset, block_rows=execution_plan.block_m, name="global_row_offset"
    )
    if execution_plan.fuse_query_quantization:
        return PreparedQueryOperands(
            data=query,
            scale=None,
            shape=(batch, heads, query_length, head_dim),
            dtype=query.dtype,
            global_row_offset=global_row_offset,
            softmax_scale=scale,
        )
    storage_query_length = (
        int(triton.cdiv(query_length, execution_plan.block_m)) * execution_plan.block_m
    )
    with device_context(query.device):
        query_int8, query_scale = qk_quantization.prepare_query(
            query,
            scale,
            grouped=False,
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
    batch, heads, query_length, head_dim = query.shape
    block_q = plan.block_m
    quantize_query = plan.fuse_query_quantization
    global_query_start = query.global_row_offset + query_start
    query_storage = (
        triton.cdiv(query_length, block_q) * block_q if quantize_query else query.data.shape[2]
    )
    full_query = query_start == 0 and global_query_start == 0 and rows == query_length
    aligned_output = (
        (output.shape[0] == 1 or output.stride(0) % 8 == 0)
        and (output.shape[1] == 1 or output.stride(1) % 8 == 0)
        and output.stride(2) % 8 == 0
    )
    eff_left, eff_right, window_mode = normalize_window_bounds(
        context.is_causal, context.window_left, context.window_right
    )
    compile_options = {} if plan.max_registers is None else {"maxnreg": plan.max_registers}
    with device_context(output.device):
        install_uint8_int8_dot_hook()
        dense_piper_attention_nvidia_kernel[(triton.cdiv(rows, block_q), heads, batch)](
            query.data,
            context.key,
            context.value,
            query.scale,
            context.key_scale,
            context.key_center,
            context.value_scale_multiplier,
            context.value_mean,
            output,
            query.softmax_scale,
            rows,
            query_length,
            context.key_length,
            query_storage,
            context.key.shape[2],
            heads,
            context.value_mean.shape[2],
            query_start,
            global_query_start,
            query.data.stride(0),
            query.data.stride(1),
            query.data.stride(2),
            output.stride(0),
            output.stride(1),
            output.stride(2),
            heads // context.key.shape[1],
            head_dim,
            window_mode,
            block_q,
            quantize_query,
            full_query,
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
            num_warps=_NUM_WARPS,
            num_stages=1,
            **compile_options,
        )
    return output


def launch_attention(prepared: PreparedAttentionOperands) -> torch.Tensor:
    """Reuse the prepared output without allocating or preparing operands."""
    return launch_attention_into(prepared.context, prepared.query, prepared.output)


def launch_quantized_into(
    context: PreparedContextOperands,
    query: PreparedQueryOperands,
    output: torch.Tensor,
    *,
    sinks: torch.Tensor | None = None,
) -> torch.Tensor:
    """Launch pre-quantized NVIDIA dense Piper into caller-owned BHSD output storage."""
    return launch_attention_into(context, query, output, sinks=sinks)


def run_attention(
    operands: PiperAttentionOperands,
    *,
    launch: NvidiaAttentionLaunch,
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
    plan = launch.to_execution_plan()
    context = prepare_context(
        operands.key,
        operands.value,
        is_causal=operands.is_causal,
        execution_plan=plan,
        window_left=eff_left,
        window_right=eff_right,
    )
    prepared_query = prepare_query(operands.query, operands.scale, execution_plan=plan)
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
    "NvidiaAttentionLaunch",
    "launch_attention",
    "launch_attention_into",
    "launch_quantized_into",
    "prepare_attention",
    "prepare_context",
    "prepare_quantized_context",
    "prepare_query",
    "run_attention",
]
