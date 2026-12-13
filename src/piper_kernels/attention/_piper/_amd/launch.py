"""Thin AMD RDNA4 host launcher and offline quantizer compiler for dense Piper Attention."""

# Gluon JITFunction grid launches pass constexprs and compiler kwargs dynamically.
# pyright: reportArgumentType=false, reportCallIssue=false

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
import triton

from piper_kernels._triton import amd_compiler_workarounds
from piper_kernels._triton.runtime import device_context
from piper_kernels.attention._kernels.piper._amd import quantization as amd_quantization

from .._launch import build_kernel_source, validate_compile_args
from ..contracts import (
    KeyPrepOperands,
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
from .kernels import dense_piper_attention_amd_kernel

# Launch attributes shared by every dense RDNA4 kernel compile in WGP mode.
LLVM_FN_ATTRS: tuple[tuple[str, str], ...] = (
    ("target-features", "-cumode"),
    *amd_compiler_workarounds.UNPINNED_WARP_PIPELINE_ATTRS,
    *amd_compiler_workarounds.LDS_ONLY_FENCE_ATTRS,
)

_CU_MODE_LLVM_FN_ATTRS: tuple[tuple[str, str], ...] = (
    ("target-features", "+cumode"),
    *amd_compiler_workarounds.UNPINNED_WARP_PIPELINE_ATTRS,
    *amd_compiler_workarounds.LDS_ONLY_FENCE_ATTRS,
)

_KEY_DIV16_STRIDES = frozenset(
    {
        "stride_kb",
        "stride_kh",
        "stride_kn",
        "stride_ob",
        "stride_oh",
        "stride_on",
        "stride_sh",
        "stride_cb",
        "stride_ch",
    }
)
_VALUE_DIV16_STRIDES = frozenset(
    {
        "stride_vb",
        "stride_vh",
        "stride_vn",
        "stride_ob",
        "stride_oh",
        "stride_mb",
        "stride_mh",
        "stride_cb",
        "stride_ch",
    }
)


@dataclass(frozen=True, slots=True)
class AmdAttentionLaunch:
    """Resolved AMD RDNA4 dense Piper Gluon launch parameters."""

    peel_boundary: bool = False
    wgp_mode: bool = True


def build_llvm_fn_attrs(*, wgp_mode: bool = True) -> tuple[tuple[str, str], ...]:
    """Return RDNA4 LLVM function attributes for WGP mode (``-cumode``) or CU mode."""
    return LLVM_FN_ATTRS if wgp_mode else _CU_MODE_LLVM_FN_ATTRS


def launch_prepare_key_k1024(operands: KeyPrepOperands) -> None:
    """Launch the RDNA4 Gluon K1024 key centering and quantization kernel."""
    with device_context(operands.key.device):
        amd_quantization.launch_prepare_key_k1024(
            operands.key,
            operands.key_int8,
            operands.key_scale,
            operands.key_center,
            storage_key_length=operands.storage_key_length,
            key_strides=operands.key_strides,
        )


def launch_prepare_value_k1024(operands: ValuePrepOperands) -> None:
    """Launch the RDNA4 Gluon V1024 value centering and WMMA-packing kernel."""
    with device_context(operands.value.device):
        amd_quantization.launch_prepare_value_k1024(
            operands.value,
            operands.value_int8,
            operands.value_scale_multiplier,
            operands.value_mean,
            meta_storage_length=operands.meta_storage_length,
            value_strides=operands.value_strides,
        )


def _prepare_key_k1024(
    key: torch.Tensor,
    *,
    storage_key_length: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch, heads, key_length, head_dim = key.shape
    chunk_count = int(triton.cdiv(key_length, CENTER_CHUNK))
    scale_count = int(triton.cdiv(key_length, BLOCK_N))
    key_int8 = torch.empty(
        (batch, heads, storage_key_length, head_dim), device=key.device, dtype=torch.int8
    )
    key_scale = torch.empty((batch, heads, scale_count), device=key.device, dtype=torch.float32)
    key_center = torch.empty(
        (batch, heads, chunk_count, head_dim), device=key.device, dtype=torch.float32
    )
    if batch == 0 or heads == 0 or chunk_count == 0:
        return key_int8, key_scale, key_center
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
    launch_prepare_key_k1024(
        KeyPrepOperands(
            key=key,
            key_int8=key_int8,
            key_scale=key_scale,
            key_center=key_center,
            storage_key_length=storage_key_length,
            key_strides=key_strides,
        )
    )
    return key_int8, key_scale, key_center


def prepare_value(
    value: torch.Tensor,
    *,
    storage_length: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Center V per 1024-token chunk, quantize per token, and pack RDNA4 WMMA tiles."""
    batch, heads, key_length, head_dim = value.shape
    chunk_count = int(triton.cdiv(key_length, CENTER_CHUNK))
    value_int8 = torch.empty(
        (batch, heads, storage_length // BLOCK_N, head_dim, BLOCK_N),
        device=value.device,
        dtype=torch.int8,
    )
    value_scale_multiplier = torch.empty(
        (batch, heads, storage_length), device=value.device, dtype=torch.float32
    )
    value_mean = torch.empty(
        (batch, heads, chunk_count, head_dim), device=value.device, dtype=torch.float32
    )
    if batch == 0 or heads == 0 or chunk_count == 0:
        return value_int8, value_scale_multiplier, value_mean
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
    launch_prepare_value_k1024(
        ValuePrepOperands(
            value=value,
            value_int8=value_int8,
            value_scale_multiplier=value_scale_multiplier,
            value_mean=value_mean,
            meta_storage_length=storage_length,
            value_strides=value_strides,
        )
    )
    return value_int8, value_scale_multiplier, value_mean


def prepare_context(
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    is_causal: bool,
    window_left: int | None = None,
    window_right: int | None = None,
    launch: AmdAttentionLaunch | None = None,
) -> PreparedContextOperands:
    """Prepare validated K/V once, independently of Q and output storage."""
    eff_left, eff_right, _ = normalize_window_bounds(is_causal, window_left, window_right)
    key_storage = int(triton.cdiv(key.shape[2], BLOCK_N)) * BLOCK_N
    with device_context(key.device):
        key_int8, key_scale, key_center = _prepare_key_k1024(
            key,
            storage_key_length=key_storage,
        )
        packed_value, multiplier, value_mean = prepare_value(
            value,
            storage_length=key_storage,
        )
    return PreparedContextOperands(
        key=key_int8,
        value=packed_value,
        key_scale=key_scale,
        key_center=key_center,
        value_scale_multiplier=multiplier,
        value_mean=value_mean,
        key_length=key.shape[2],
        is_causal=is_causal,
        window_left=eff_left,
        window_right=eff_right,
        peel_boundary=None if launch is None else launch.peel_boundary,
        wgp_mode=True if launch is None else launch.wgp_mode,
    )


def prepare_query(
    query: torch.Tensor,
    scale: float,
    *,
    global_row_offset: int = 0,
) -> PreparedQueryOperands:
    """Prepare Q storage at an aligned global origin for full or ranged launches."""
    validate_query_offset(global_row_offset, block_rows=BLOCK_N, name="global_row_offset")
    batch, heads, query_length, head_dim = query.shape
    query_storage = int(triton.cdiv(query_length, BLOCK_N)) * BLOCK_N
    query_int8, query_scale = amd_quantization.prepare_query(
        query,
        scale,
        storage_sequence_length=query_storage,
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
    window_left: int | None = None,
    window_right: int | None = None,
    launch: AmdAttentionLaunch | None = None,
) -> PreparedAttentionOperands:
    """Prepare operands and allocate the reusable output before timed launches."""
    context = prepare_context(
        key,
        value,
        is_causal=is_causal,
        window_left=window_left,
        window_right=window_right,
        launch=launch,
    )
    prepared_query = prepare_query(query, scale)
    output = torch.empty(query.shape, dtype=query.dtype, device=query.device)
    return PreparedAttentionOperands(context=context, query=prepared_query, output=output)


def _launch_window_into(
    context: PreparedContextOperands,
    query: PreparedQueryOperands,
    output: torch.Tensor,
    *,
    query_start: int,
    rows: int,
    lse: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    launch: AmdAttentionLaunch | None = None,
) -> torch.Tensor:
    batch, heads, _, head_dim = query.shape
    query_storage = query.data.shape[2]
    key_storage = context.key.shape[2]
    key_chunks = context.key_center.shape[2]
    eff_left, eff_right, window_mode = normalize_window_bounds(
        context.is_causal, context.window_left, context.window_right
    )
    if launch is not None:
        peel_boundary = launch.peel_boundary
        wgp_mode = launch.wgp_mode
    else:
        peel_boundary = (
            context.peel_boundary
            if context.peel_boundary is not None
            else (head_dim == 128 and window_mode != "windowed")
        )
        wgp_mode = context.wgp_mode
    with device_context(query.data.device):
        dense_piper_attention_amd_kernel[(triton.cdiv(rows, BLOCK_N), heads, batch)](
            query.data,
            context.key,
            context.value,
            query.scale,
            context.key_scale,
            context.key_center,
            context.value_scale_multiplier,
            context.value_mean,
            output,
            query_start,
            rows,
            query.global_row_offset + query_start,
            context.key_length,
            query_storage,
            key_storage,
            heads,
            key_chunks,
            output.stride(0),
            output.stride(1),
            output.stride(2),
            heads // context.key.shape[1],
            head_dim,
            window_mode,
            query_storage * (head_dim // 8) > (1 << 31),
            key_storage * head_dim > (1 << 32),
            lse_ptr=lse,
            stride_lb=0 if lse is None else lse.stride(0),
            stride_lh=0 if lse is None else lse.stride(1),
            stride_lm=1 if lse is None else lse.stride(2),
            store_lse=lse is not None,
            window_left=-1 if eff_left is None else eff_left,
            window_right=-1 if eff_right is None else eff_right,
            sinks_ptr=sinks,
            stride_s=0 if sinks is None else sinks.stride(0),
            has_sink=sinks is not None,
            peel_boundary=peel_boundary,
            num_warps=4,
            num_stages=1,
            llvm_fn_attrs=build_llvm_fn_attrs(wgp_mode=wgp_mode),
        )
    return output


def launch_attention_into(
    context: PreparedContextOperands,
    query: PreparedQueryOperands,
    output: torch.Tensor,
    *,
    query_start: int = 0,
    query_rows: int | None = None,
    lse: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    launch: AmdAttentionLaunch | None = None,
) -> torch.Tensor:
    """Fill a caller-owned output for an aligned window of prepared Q."""
    rows = validate_attention_launch(
        context,
        query,
        output,
        block_rows=BLOCK_N,
        query_start=query_start,
        query_rows=query_rows,
        lse=lse,
        sinks=sinks,
    )
    if query.shape[0] == 0:
        return output
    return _launch_window_into(
        context,
        query,
        output,
        query_start=query_start,
        rows=rows,
        lse=lse,
        sinks=sinks,
        launch=launch,
    )


def launch_attention(
    prepared: PreparedAttentionOperands,
    *,
    launch: AmdAttentionLaunch | None = None,
) -> torch.Tensor:
    """Reuse the prepared output without allocating or preparing operands."""
    return launch_attention_into(
        prepared.context,
        prepared.query,
        prepared.output,
        launch=launch,
    )


def launch_quantized_into(
    context: PreparedContextOperands,
    query: PreparedQueryOperands,
    output: torch.Tensor,
    *,
    sinks: torch.Tensor | None = None,
) -> torch.Tensor:
    """Launch pre-quantized AMD dense Piper into caller-owned BHSD output storage."""
    return launch_attention_into(context, query, output, sinks=sinks)


def run_attention(
    operands: PiperAttentionOperands,
    *,
    launch: AmdAttentionLaunch | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Run AMD RDNA4 Piper Attention preparation and its Gluon recurrence."""
    target_out, target_lse = resolve_attention_outputs(
        operands.query,
        return_lse=operands.return_lse,
        output=operands.output,
        lse=operands.lse,
    )
    if operands.query.shape[0] > 0:
        context = prepare_context(
            operands.key,
            operands.value,
            is_causal=operands.is_causal,
            window_left=operands.window_left,
            window_right=operands.window_right,
            launch=launch,
        )
        prepared_query = prepare_query(operands.query, operands.scale)
        launch_attention_into(
            context,
            prepared_query,
            target_out,
            lse=target_lse,
            sinks=operands.sinks,
            launch=launch,
        )
    if operands.return_lse:
        assert target_lse is not None
        return target_out, target_lse
    return target_out


def compile_dense_quantize_kernels(
    target: object,
    *,
    dtype: torch.dtype = torch.bfloat16,
    head_dim: int = 128,
    mask_heads: bool = False,
    compile_fn: Callable[[object, object, dict[str, object]], object] | None = None,
) -> tuple[object, object]:
    """Offline-compile dense RDNA4 K1024 and V1024 Gluon preparation kernels."""
    triton_dtype = validate_compile_args(dtype, head_dim)
    compiler = triton.compile if compile_fn is None else compile_fn
    key_source = build_kernel_source(
        amd_quantization._prepare_key_k1024_kernel,
        constants={
            "head_dim": head_dim,
            "mask_heads": mask_heads,
            "aligned_16b": True,
        },
        overrides={
            "key_ptr": f"*{triton_dtype}",
            "output_ptr": "*i8",
            "scale_ptr": "*fp32",
            "center_ptr": "*fp32",
        },
        gluon=True,
        div16_names=_KEY_DIV16_STRIDES,
    )
    value_source = build_kernel_source(
        amd_quantization._prepare_value_k1024_kernel,
        constants={
            "head_dim": head_dim,
            "mask_heads": mask_heads,
            "aligned_16b": True,
        },
        overrides={
            "value_ptr": f"*{triton_dtype}",
            "output_ptr": "*i8",
            "scale_multiplier_ptr": "*fp32",
            "value_mean_ptr": "*fp32",
        },
        gluon=True,
        div16_names=_VALUE_DIV16_STRIDES,
    )
    gluon_options: dict[str, object] = {
        "num_warps": 8,
        "num_stages": 1,
        "llvm_fn_attrs": amd_quantization.PREP_LLVM_FN_ATTRS,
    }
    return (
        compiler(key_source, target, gluon_options),
        compiler(value_source, target, gluon_options),
    )


__all__ = [
    "LLVM_FN_ATTRS",
    "AmdAttentionLaunch",
    "build_llvm_fn_attrs",
    "compile_dense_quantize_kernels",
    "launch_attention",
    "launch_attention_into",
    "launch_prepare_key_k1024",
    "launch_prepare_value_k1024",
    "launch_quantized_into",
    "prepare_attention",
    "prepare_context",
    "prepare_query",
    "prepare_value",
    "run_attention",
]
