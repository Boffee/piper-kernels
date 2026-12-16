"""Thin NVIDIA SM8x/SM12x host launcher for dense Piper Attention (double-buffered ``cp.async``)."""

# Gluon JITFunction grid launches pass constexprs and compiler kwargs dynamically.
# pyright: reportArgumentType=false, reportCallIssue=false

from __future__ import annotations

import torch
import triton
from torch._subclasses.fake_tensor import is_fake

from piper_kernels._triton.runtime import device_context
from piper_kernels.attention._kernels.qk_quantization.int8.sage import dispatch as qk_quantization

from .._launch import prepare_context_operands, run_attention_operands
from ..contracts import (
    PiperAttentionOperands,
    PiperAttentionPlan,
    PreparedContextOperands,
    PreparedQueryOperands,
)
from ..kernels import BLOCK_N
from ..validation import (
    normalize_window_bounds,
    validate_attention_launch,
    validate_query_offset,
)
from .kernels import piper_attention_nvidia_kernel


def prepare_context(
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    is_causal: bool,
    plan: PiperAttentionPlan,
    window_left: int | None = None,
    window_right: int | None = None,
) -> PreparedContextOperands:
    """Prepare validated K/V once into K64-padded per-token and 5-D tile-packed storage."""
    return prepare_context_operands(
        key,
        value,
        is_causal=is_causal,
        plan=plan,
        window_left=window_left,
        window_right=window_right,
    )


def prepare_query(
    query: torch.Tensor,
    scale: float,
    *,
    plan: PiperAttentionPlan,
    global_row_offset: int = 0,
) -> PreparedQueryOperands:
    """Prepare Q with per-token FP32 scales at a tile-aligned global origin."""
    batch, heads, query_length, head_dim = query.shape
    validate_query_offset(global_row_offset, block_rows=plan.block_m, name="global_row_offset")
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


def launch_attention_into(
    context: PreparedContextOperands,
    query: PreparedQueryOperands,
    output: torch.Tensor,
    *,
    query_start: int = 0,
    query_rows: int | None = None,
    lse: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    plan: PiperAttentionPlan | None = None,
) -> torch.Tensor:
    """Launch a local Q window into caller-owned BHSD output storage."""
    resolved_plan = context.plan if plan is None else plan
    assert resolved_plan is not None
    rows = validate_attention_launch(
        context,
        query,
        output,
        block_rows=resolved_plan.block_m,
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
    compile_options = (
        {} if resolved_plan.max_registers is None else {"maxnreg": resolved_plan.max_registers}
    )

    with device_context(output.device):
        piper_attention_nvidia_kernel[(triton.cdiv(rows, resolved_plan.block_m), heads, batch)](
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
            resolved_plan.block_m,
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
            num_warps=resolved_plan.block_m // 16,
            num_stages=1,
            **compile_options,
        )
    return output


def run_attention(
    operands: PiperAttentionOperands,
    *,
    plan: PiperAttentionPlan,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Run NVIDIA Piper Attention preparation and its Gluon recurrence."""
    return run_attention_operands(
        operands,
        plan=plan,
        prepare_query_fn=lambda q, s: prepare_query(q, s, plan=plan),
        launch_into_fn=lambda ctx, pq, out, lse, sinks: launch_attention_into(
            ctx, pq, out, lse=lse, sinks=sinks, plan=plan
        ),
    )


__all__ = [
    "launch_attention_into",
    "prepare_context",
    "prepare_query",
    "run_attention",
]
