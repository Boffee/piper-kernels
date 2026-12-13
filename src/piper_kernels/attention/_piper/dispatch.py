"""Shared host orchestration and lazy vendor backend routing for dense Piper Attention."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import nullcontext
from functools import cache

import torch
import triton
from torch._guards import detect_fake_mode

from piper_kernels._triton import runtime
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._kernels.qk_quantization.int8.sage.reference import (
    QKQuantizationGranularity,
    count_key_scales,
    resolve_qk_quantization,
)

from ._amd.tuning import resolve_arch_tuning as _resolve_amd_tuning
from ._launch import (
    compile_merge_attention_lse,
    launch_merge_attention_lse_chunk,
    launch_quantize_key_k1024,
    launch_quantize_value_k1024,
    launch_triton_lse_merge,
)
from ._nvidia.tuning import resolve_arch_tuning as _resolve_nvidia_tuning
from .contracts import (
    KeyPrepOperands,
    PiperAttentionBackend,
    PiperAttentionExecutionPlan,
    PiperAttentionInputs,
    PiperAttentionOperands,
    PiperAttentionPlan,
    PreparedContextOperands,
    PreparedQueryOperands,
    ValuePrepOperands,
    WindowMode,
    resolve_window_mode,
)
from .kernels import BLOCK_N, CENTER_CHUNK, REDUCE_NUM_WARPS
from .validation import can_launch_merge_attention_lse, normalize_window_bounds


@cache
def _get_nvidia_backend() -> PiperAttentionBackend:
    from ._nvidia.backend import BACKEND  # noqa: PLC0415

    return BACKEND


@cache
def _get_amd_backend() -> PiperAttentionBackend:
    from ._amd.backend import BACKEND  # noqa: PLC0415

    return BACKEND


def supports_nvidia_target(target: AcceleratorTarget) -> bool:
    """Return whether ``target`` is a supported NVIDIA dense Piper GPU."""
    return _resolve_nvidia_tuning(target) is not None


def supports_amd_target(target: AcceleratorTarget) -> bool:
    """Return whether ``target`` uses the four-wave Q64/K64 ROCm RDNA4 dense Piper kernel."""
    return _resolve_amd_tuning(target) is not None


def supports_target(target: AcceleratorTarget) -> bool:
    """Return whether ``target`` has a native NVIDIA or AMD dense Piper backend."""
    return _resolve_nvidia_tuning(target) is not None or _resolve_amd_tuning(target) is not None


def select_backend(target: AcceleratorTarget) -> PiperAttentionBackend | None:
    """Return the native vendor backend for ``target``, or ``None`` when unsupported."""
    if _resolve_nvidia_tuning(target) is not None:
        return _get_nvidia_backend()
    if _resolve_amd_tuning(target) is not None:
        return _get_amd_backend()
    return None


def supports_quantized_query(target: AcceleratorTarget) -> bool:
    """Require native dense attention: NVIDIA SM89/SM12x per-thread or RDNA4 Q32/K64 groups."""
    nv_arch = _resolve_nvidia_tuning(target)
    if nv_arch is not None:
        return nv_arch.attention.supports_quantized_query
    return _resolve_amd_tuning(target) is not None


def select_qk_quantization(target: AcceleratorTarget) -> QKQuantizationGranularity:
    """Return the Q/K scale granularity that quantized operands must use on ``target``.

    ``per_thread`` stores the scale of each row's per-thread group for every Q row
    and K key (used on NVIDIA); ``per_warp`` stores FP32 scales per Q32/K64 group
    (used on AMD RDNA4).
    """
    return "per_thread" if target.is_nvidia_cuda else "per_warp"


def select_execution_plan(
    target: AcceleratorTarget,
    *,
    head_dim: int,
    is_causal: bool = False,
    quantized_query: bool = False,
    window_mode: WindowMode | None = None,
) -> PiperAttentionExecutionPlan:
    """Resolve the NVIDIA dense Piper execution plan from target, head width, and window mode."""
    resolved_mode = resolve_window_mode(is_causal, window_mode)
    plan = _get_nvidia_backend().plan_attention(
        target,
        PiperAttentionInputs(
            head_dim=head_dim,
            window_mode=resolved_mode,
            quantized_query=quantized_query,
        ),
    )
    assert plan.execution_plan is not None
    return plan.execution_plan


def default_execution_plan(
    query: torch.Tensor,
    is_causal: bool,
    *,
    window_mode: WindowMode | None = None,
    target: AcceleratorTarget | None = None,
) -> PiperAttentionExecutionPlan:
    """Resolve production NVIDIA policy for preparation, benchmarks, and tests."""
    head_dim = query.shape[3]
    resolved_target = AcceleratorTarget.from_device(query.device) if target is None else target
    return select_execution_plan(
        resolved_target,
        head_dim=head_dim,
        is_causal=is_causal,
        window_mode=window_mode,
    )


def plan_attention(
    target: AcceleratorTarget,
    inputs: PiperAttentionInputs,
) -> PiperAttentionPlan:
    """Resolve a 1-shot vendor execution plan for ``(target, inputs)``."""
    backend = select_backend(target)
    if backend is None:
        raise ValueError(
            f"Piper Attention requires a supported NVIDIA SM8x/SM12x or AMD RDNA4 GPU, got {target}"
        )
    return backend.plan_attention(target, inputs)


def run_piper_attention(  # noqa: PLR0913 - validated dense attention dispatch facade
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scale: float,
    is_causal: bool,
    *,
    window_left: int | None = None,
    window_right: int | None = None,
    sinks: torch.Tensor | None = None,
    return_lse: bool = False,
    output: torch.Tensor | None = None,
    lse: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Select the native vendor backend, build a 1-shot plan, and execute dense Piper."""
    target = AcceleratorTarget.from_device(query.device)
    backend = select_backend(target)
    if backend is None:
        raise ValueError(
            "Piper Attention requires a supported NVIDIA SM8x/SM12x or AMD RDNA4 GPU, "
            f"got {query.device}"
        )
    eff_left, eff_right, window_mode = normalize_window_bounds(is_causal, window_left, window_right)
    plan = backend.plan_attention(
        target,
        PiperAttentionInputs(
            head_dim=query.shape[3],
            window_mode=window_mode,
            quantized_query=False,
        ),
    )
    return plan.run_attention(
        PiperAttentionOperands(
            query=query,
            key=key,
            value=value,
            scale=scale,
            is_causal=is_causal,
            window_left=eff_left,
            window_right=eff_right,
            sinks=sinks,
            return_lse=return_lse,
            output=output,
            lse=lse,
        )
    )


def prepare_chunk_centered_key(
    key: torch.Tensor,
    *,
    grouped: bool,
    storage_key_length: int,
    scale_storage_length: int | None = None,
    out: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    use_amd_gluon: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize K1024-centered keys and return ``(key_int8, key_scale, key_center)``."""
    if use_amd_gluon and not grouped:
        raise ValueError("RDNA4 Gluon K1024 preparation requires grouped=True")
    batch, heads, key_length, head_dim = key.shape
    chunk_count = int(triton.cdiv(key_length, CENTER_CHUNK))
    granularity = "per_warp" if grouped else "per_thread"
    key_shape = (batch, heads, storage_key_length, head_dim)
    scale_length = key_length if scale_storage_length is None else scale_storage_length
    scale_count = (
        count_key_scales(scale_length, granularity)
        if not grouped
        else int(triton.cdiv(scale_length, BLOCK_N))
    )
    if out is None:
        key_int8 = torch.empty(key_shape, device=key.device, dtype=torch.int8)
        key_scale = torch.empty((batch, heads, scale_count), device=key.device, dtype=torch.float32)
        key_center = torch.empty(
            (batch, heads, chunk_count, head_dim), device=key.device, dtype=torch.float32
        )
    else:
        key_int8, key_scale, key_center = out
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
    operands = KeyPrepOperands(
        key=key,
        key_int8=key_int8,
        key_scale=key_scale,
        key_center=key_center,
        storage_key_length=storage_key_length,
        key_strides=key_strides,
    )
    if use_amd_gluon:
        _get_amd_backend().launch_prepare_key_k1024(operands)
        return key_int8, key_scale, key_center
    launch_quantize_key_k1024(operands, grouped=grouped)
    return key_int8, key_scale, key_center


def prepare_chunk_centered_value(
    value: torch.Tensor,
    *,
    storage_key_length: int,
    scale_storage_length: int | None = None,
    pack_wmma: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize V1024-centered values in one pass without sequence-wide reductions."""
    batch, heads, key_length, head_dim = value.shape
    chunk_count = int(triton.cdiv(key_length, CENTER_CHUNK))
    meta_length = key_length if scale_storage_length is None else scale_storage_length
    value_shape = (
        (batch, heads, storage_key_length // BLOCK_N, head_dim, BLOCK_N)
        if pack_wmma
        else (batch, heads, head_dim, storage_key_length)
    )
    value_int8 = torch.empty(value_shape, device=value.device, dtype=torch.int8)
    value_scale_multiplier = torch.empty(
        (batch, heads, meta_length), device=value.device, dtype=torch.float32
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
    operands = ValuePrepOperands(
        value=value,
        value_int8=value_int8,
        value_scale_multiplier=value_scale_multiplier,
        value_mean=value_mean,
        meta_storage_length=meta_length,
        value_strides=value_strides,
    )
    if pack_wmma:
        _get_amd_backend().launch_prepare_value_k1024(operands)
        return value_int8, value_scale_multiplier, value_mean
    launch_quantize_value_k1024(operands)
    return value_int8, value_scale_multiplier, value_mean


def _require_granularity(
    target: AcceleratorTarget,
    scales: torch.Tensor,
    rows: torch.Tensor,
) -> None:
    """Reject Q/K scales whose layout the target's attention kernels do not read."""
    granularity = resolve_qk_quantization(scales, rows.shape[2])
    if select_qk_quantization(target) != granularity:
        raise RuntimeError(
            f"quantized Piper {granularity} Q/K scales are unavailable on {rows.device}"
        )


def prepare_quantized_context(
    key: torch.Tensor,
    key_scale: torch.Tensor,
    key_center: torch.Tensor,
    value: torch.Tensor,
    multiplier: torch.Tensor,
    value_mean: torch.Tensor,
    *,
    key_length: int,
    is_causal: bool,
) -> PreparedContextOperands:
    """Wrap validated native K/V once for full or chunked query execution."""
    target = AcceleratorTarget.from_device(key.device)
    if not supports_quantized_query(target):
        raise RuntimeError(f"quantized Piper Attention is unavailable on {key.device}")
    _require_granularity(target, key_scale, key)
    backend = select_backend(target)
    assert backend is not None
    raw_context = PreparedContextOperands(
        key=key,
        value=value,
        key_scale=key_scale,
        key_center=key_center,
        value_scale_multiplier=multiplier,
        value_mean=value_mean,
        key_length=key_length,
        is_causal=is_causal,
    )
    return backend.prepare_quantized_context(target, raw_context)


def launch_quantized_attention_into(
    context: PreparedContextOperands,
    query: torch.Tensor,
    query_scale: torch.Tensor,
    output: torch.Tensor,
    *,
    global_row_offset: int = 0,
    sinks: torch.Tensor | None = None,
) -> torch.Tensor:
    """Consume local Q storage and fill a validated BHSD output window."""
    batch, heads, rows, head_dim = output.shape
    prepared = PreparedQueryOperands(
        data=query,
        scale=query_scale,
        shape=(batch, heads, rows, head_dim),
        dtype=output.dtype,
        global_row_offset=global_row_offset,
    )
    if context.execution_plan is not None:
        return _get_nvidia_backend().launch_quantized_into(context, prepared, output, sinks=sinks)
    return _get_amd_backend().launch_quantized_into(context, prepared, output, sinks=sinks)


def _resolve_lse_merge_num_warps(device: torch.device) -> int:
    target = AcceleratorTarget.from_device(device)
    nv_arch = _resolve_nvidia_tuning(target)
    if nv_arch is not None:
        return nv_arch.lse_merge.num_warps
    amd_arch = _resolve_amd_tuning(target)
    if amd_arch is not None:
        return amd_arch.lse_merge.num_warps
    return REDUCE_NUM_WARPS


def run_merge_attention_lse(
    outputs: Sequence[torch.Tensor],
    lses: Sequence[torch.Tensor],
    *,
    sinks: torch.Tensor | None,
    ref_shape: tuple[int, ...],
    ref_dtype: torch.dtype,
    ref_device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Execute fused Triton multi-wave LSE merge when eligible, else differentiable PyTorch."""
    ref_lse_shape = ref_shape[:-1]
    all_inputs = (*outputs, *lses) if sinks is None else (*outputs, *lses, sinks)
    acc_dtype = (
        torch.float64
        if ref_dtype is torch.float64
        or any(lse.dtype is torch.float64 for lse in lses)
        or (sinks is not None and sinks.dtype is torch.float64)
        else torch.float32
    )
    needs_grad = torch.is_grad_enabled() and any(t.requires_grad for t in all_inputs)
    is_compiling = torch.compiler.is_compiling()
    is_standalone_fake = (not is_compiling) and (detect_fake_mode(all_inputs) is not None)
    triton_ok = (
        (ref_device.type == "cuda")
        and (not needs_grad)
        and (acc_dtype is torch.float32)
        and (not is_standalone_fake)
        and (is_compiling or not any(t.is_neg() or t.is_conj() for t in all_inputs))
    )
    if triton_ok and (is_compiling or runtime.supports_device(ref_device)):
        if is_compiling:
            outputs = [torch.resolve_neg(torch.resolve_conj(t)) for t in outputs]
            lses = [torch.resolve_neg(torch.resolve_conj(t)) for t in lses]
            if sinks is not None:
                sinks = torch.resolve_neg(torch.resolve_conj(sinks))
        sinks_expanded = None if sinks is None else sinks.expand(ref_lse_shape)
        if ref_shape[-1] > 0 and can_launch_merge_attention_lse(
            outputs, lses, sinks=sinks_expanded
        ):
            num_warps = _resolve_lse_merge_num_warps(ref_device)
            return launch_triton_lse_merge(
                outputs,
                lses,
                sinks_expanded,
                ref_shape=ref_shape,
                ref_lse_shape=ref_lse_shape,
                ref_dtype=ref_dtype,
                ref_device=ref_device,
                num_warps=num_warps,
            )

    autocast_ctx = (
        torch.amp.autocast(device_type=ref_device.type, enabled=False)
        if torch.amp.is_autocast_available(ref_device.type)
        else nullcontext()
    )
    with autocast_ctx:
        num_waves = len(outputs)
        out_stack = torch.stack([out.to(acc_dtype) for out in outputs], dim=0)
        lse_stack = torch.stack([lse.to(acc_dtype) for lse in lses], dim=0)
        lse_all = (
            lse_stack
            if sinks is None
            else torch.cat((lse_stack, sinks.to(acc_dtype).expand(ref_lse_shape).unsqueeze(0)), 0)
        )
        all_nan = torch.isnan(lse_all) | torch.isposinf(lse_all)
        valid = (lse_all != -float("inf")) & (~all_nan)
        has_nan = all_nan.any(dim=0)
        has_any = valid.any(dim=0)
        active = has_any & (~has_nan)
        max_lse = torch.where(valid, lse_all, -float("inf")).amax(dim=0)
        safe_max = torch.where(active, max_lse, 0.0)
        weights = torch.where(
            valid,
            torch.exp(torch.where(valid, lse_all - safe_max.unsqueeze(0), 0.0)),
            0.0,
        )
        safe_denom = torch.where(active, weights.sum(dim=0), 1.0)
        wave_weights = torch.where(active.unsqueeze(0), weights[:num_waves] / safe_denom, 0.0)
        safe_out = torch.where(valid[:num_waves].unsqueeze(-1), out_stack, 0.0)
        merged_out = torch.where(
            has_nan.unsqueeze(-1),
            float("nan"),
            torch.where(
                valid[:num_waves].any(dim=0).unsqueeze(-1),
                (wave_weights.unsqueeze(-1) * safe_out).sum(dim=0),
                0.0,
            ),
        )
        merged_lse = torch.where(
            has_nan,
            float("nan"),
            torch.where(has_any, safe_max + torch.log(safe_denom), -float("inf")),
        )
        return merged_out.to(ref_dtype), merged_lse


__all__ = [
    "compile_merge_attention_lse",
    "default_execution_plan",
    "launch_merge_attention_lse_chunk",
    "launch_quantized_attention_into",
    "plan_attention",
    "prepare_chunk_centered_key",
    "prepare_chunk_centered_value",
    "prepare_quantized_context",
    "run_merge_attention_lse",
    "run_piper_attention",
    "select_backend",
    "select_execution_plan",
    "select_qk_quantization",
    "supports_amd_target",
    "supports_nvidia_target",
    "supports_quantized_query",
    "supports_target",
]
