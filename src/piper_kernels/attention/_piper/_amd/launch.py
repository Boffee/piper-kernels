"""Thin AMD RDNA4 host launcher and offline quantizer compiler for dense Piper Attention."""

# Gluon JITFunction grid launches pass constexprs and compiler kwargs dynamically.
# pyright: reportArgumentType=false, reportCallIssue=false

from __future__ import annotations

from collections.abc import Callable

import torch
import triton
from torch._subclasses.fake_tensor import is_fake

from piper_kernels._triton import amd_compiler_workarounds
from piper_kernels._triton.runtime import device_context
from piper_kernels.attention._kernels.piper._amd import (
    launch as amd_quantization_launch,
)
from piper_kernels.attention._kernels.piper._amd import (
    quantization as amd_quantization,
)

from .._launch import (
    build_kernel_source,
    prepare_context_operands,
    run_attention_operands,
    validate_compile_args,
)
from ..contracts import (
    KeyPrepOperands,
    PiperAttentionOperands,
    PiperAttentionPlan,
    PreparedContextOperands,
    PreparedQueryOperands,
    ValuePrepOperands,
)
from ..kernels import BLOCK_N
from ..validation import (
    normalize_window_bounds,
    validate_attention_launch,
    validate_query_offset,
)
from .kernels import piper_attention_amd_kernel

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

_DEFAULT_AMD_PLAN = PiperAttentionPlan(accel_backend="hip")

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


def build_llvm_fn_attrs(*, wgp_mode: bool = True) -> tuple[tuple[str, str], ...]:
    """Return RDNA4 LLVM function attributes for WGP mode (``-cumode``) or CU mode."""
    return LLVM_FN_ATTRS if wgp_mode else _CU_MODE_LLVM_FN_ATTRS


def launch_prepare_key_k1024(operands: KeyPrepOperands) -> None:
    """Launch the RDNA4 Gluon K1024 key centering and quantization kernel."""
    with device_context(operands.key.device):
        amd_quantization_launch.launch_prepare_key_k1024(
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
        amd_quantization_launch.launch_prepare_value_k1024(
            operands.value,
            operands.value_int8,
            operands.value_scale_multiplier,
            operands.value_mean,
            meta_storage_length=operands.meta_storage_length,
            value_strides=operands.value_strides,
        )


def prepare_context(
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    is_causal: bool,
    window_left: int | None = None,
    window_right: int | None = None,
    plan: PiperAttentionPlan | None = None,
) -> PreparedContextOperands:
    """Prepare validated K/V once, independently of Q and output storage."""
    return prepare_context_operands(
        key,
        value,
        is_causal=is_causal,
        plan=_DEFAULT_AMD_PLAN if plan is None else plan,
        window_left=window_left,
        window_right=window_right,
        key_launcher=launch_prepare_key_k1024,
        value_launcher=launch_prepare_value_k1024,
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
    query_int8, query_scale = amd_quantization_launch.prepare_query(
        query,
        scale,
        storage_sequence_length=query_storage,
        per_token=True,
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
    batch, heads, _, head_dim = query.shape
    query_storage = query.data.shape[2]
    key_storage = context.key.shape[2]
    key_chunks = context.key_center.shape[2]
    eff_left, eff_right, window_mode = normalize_window_bounds(
        context.is_causal, context.window_left, context.window_right
    )
    resolved_plan = context.plan if plan is None else plan
    wgp_mode = True if resolved_plan is None else resolved_plan.wgp_mode
    aligned_output = (
        output.stride(3) == 1
        and (output.shape[0] == 1 or output.stride(0) % 8 == 0)
        and (output.shape[1] == 1 or output.stride(1) % 8 == 0)
        and output.stride(2) % 8 == 0
        and (is_fake(output) or output.data_ptr() % 16 == 0)
    )
    with device_context(query.data.device):
        piper_attention_amd_kernel[(triton.cdiv(rows, BLOCK_N), heads, batch)](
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
            aligned_output=aligned_output,
            num_warps=4,
            num_stages=1,
            llvm_fn_attrs=build_llvm_fn_attrs(wgp_mode=wgp_mode),
        )
    return output


def run_attention(
    operands: PiperAttentionOperands,
    *,
    plan: PiperAttentionPlan | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Run AMD RDNA4 Piper Attention preparation and its Gluon recurrence."""
    resolved_plan = _DEFAULT_AMD_PLAN if plan is None else plan
    return run_attention_operands(
        operands,
        plan=resolved_plan,
        prepare_query_fn=prepare_query,
        launch_into_fn=lambda ctx, pq, out, lse, sinks: launch_attention_into(
            ctx, pq, out, lse=lse, sinks=sinks, plan=resolved_plan
        ),
        key_launcher=launch_prepare_key_k1024,
        value_launcher=launch_prepare_value_k1024,
    )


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
        amd_quantization.piper_prepare_key_k1024_amd_kernel,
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
        amd_quantization.piper_prepare_value_k1024_amd_kernel,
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
    "build_llvm_fn_attrs",
    "compile_dense_quantize_kernels",
    "launch_attention_into",
    "launch_prepare_key_k1024",
    "launch_prepare_value_k1024",
    "prepare_context",
    "prepare_query",
    "run_attention",
]
