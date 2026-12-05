"""Dense Piper boundaries for quantized Q and optional quantized K/V producers."""

import torch
from torch.fx.experimental.symbolic_shapes import statically_known_true

from piper_kernels._triton import (
    mixed_int8,
    runtime,
)
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._kernels.qk_quantization.int8.sage.reference import (
    QKQuantizationGranularity,
    count_key_scales,
    resolve_qk_quantization,
)

from . import _backend
from ._amd import gluon as amd_backend
from ._nvidia import policy as nvidia_policy
from ._nvidia import triton as nvidia_backend
from ._validation import PreparedContext, PreparedQuery


def supports_quantized_query(target: AcceleratorTarget) -> bool:
    """Require native dense attention: SM12x or RDNA4 Q32/K64 groups, or SM89 per-thread scales."""
    return nvidia_policy.supports_quantized_query(target) or _backend.supports_amd_target(target)


def select_qk_quantization(target: AcceleratorTarget) -> QKQuantizationGranularity:
    """Return the Q/K scale granularity that quantized operands must use on target.

    ``per_warp`` stores FP32 scales per Q32/K64 group; ``per_thread`` stores the
    scale of each row's per-thread group for every Q row and K key.
    """
    if target.is_nvidia_cuda and not nvidia_policy.groups_qk_scales(target):
        return "per_thread"
    return "per_warp"


def _require_granularity(
    target: AcceleratorTarget, scales: torch.Tensor, rows: torch.Tensor
) -> None:
    """Reject Q/K scales whose layout the target's attention kernels do not read."""
    granularity = resolve_qk_quantization(scales, rows.shape[2])
    if select_qk_quantization(target) != granularity:
        raise RuntimeError(
            f"quantized Piper {granularity} Q/K scales are unavailable on {rows.device}"
        )


def _is_contiguous_strided(tensor: torch.Tensor) -> bool:
    """Check contiguous strides without forcing 0/1 symbolic size guards on unit-hint dims."""
    if tensor.layout is not torch.strided:
        return False
    expected = 1
    for size, stride in zip(reversed(tensor.shape), reversed(tensor.stride()), strict=True):
        if stride != expected and not statically_known_true(size == 1):
            return False
        expected *= size
    return True


def validate_quantized_context(  # noqa: PLR0913
    key: torch.Tensor,
    key_scale: torch.Tensor,
    key_center: torch.Tensor,
    value: torch.Tensor,
    multiplier: torch.Tensor,
    log_scale: torch.Tensor,
    value_mean: torch.Tensor,
    *,
    query_shape: tuple[int, int, int, int],
    query_device: torch.device,
    key_length: int,
    is_causal: bool,
    output_dtype: torch.dtype,
) -> None:
    """Check native K/V metadata without allocating a query tensor.

    K scales are per K64 group or, for per-thread quantization, per stored key;
    ``key_center`` and ``value_mean`` store per-1024-token chunk FP32 means.
    """
    batch, heads, query_length, head_dim = query_shape
    if not isinstance(is_causal, bool):
        raise TypeError("quantized Piper is_causal must be a boolean")
    if isinstance(key_length, bool) or not isinstance(key_length, (int, torch.SymInt)):
        raise TypeError("quantized Piper key_length must be an integer")
    if key_length < 1 or (is_causal and key_length != query_length):
        raise ValueError("quantized Piper requires positive key length and square causal attention")
    if output_dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("quantized Piper output must use FP16/BF16")
    storage = (key_length + 63) // 64 * 64
    key_chunks = (key_length + 1023) // 1024
    if key.ndim != 4 or key.shape[1] < 1 or heads % key.shape[1]:
        raise ValueError("quantized Piper key must have compatible GQA heads")
    kv_heads = key.shape[1]
    num_key_scales = count_key_scales(storage, resolve_qk_quantization(key_scale, storage))
    expected = (
        (key, (batch, kv_heads, storage, head_dim), torch.int8),
        (key_scale, (batch, kv_heads, num_key_scales), torch.float32),
        (key_center, (batch, kv_heads, key_chunks, head_dim), torch.float32),
        (value, (batch, kv_heads, head_dim, storage), torch.int8),
        (multiplier, (batch, kv_heads, storage), torch.float32),
        (log_scale, (batch, kv_heads, storage), torch.float32),
        (value_mean, (batch, kv_heads, key_chunks, head_dim), torch.float32),
    )
    for tensor, expected_shape, dtype in expected:
        if tensor.shape != expected_shape or tensor.dtype is not dtype:
            raise ValueError("quantized Piper K/V metadata must match the padded native contract")
    for tensor in (key, key_scale, key_center, value, multiplier, log_scale, value_mean):
        if tensor.device != query_device:
            raise ValueError("quantized Piper operands must share a device")
        if not _is_contiguous_strided(tensor):
            raise ValueError("quantized Piper operands must be contiguous strided tensors")
        if torch.is_grad_enabled() and tensor.requires_grad:
            raise RuntimeError("quantized Piper Attention is an inference-only operator")


type QuantizedContext = PreparedContext


def prepare_quantized_context(
    key: torch.Tensor,
    key_scale: torch.Tensor,
    key_center: torch.Tensor,
    value: torch.Tensor,
    multiplier: torch.Tensor,
    log_scale: torch.Tensor,
    value_mean: torch.Tensor,
    *,
    query_length: int,
    key_length: int,
    is_causal: bool,
) -> QuantizedContext:
    """Wrap validated native K/V once for full or chunked query execution."""
    target = AcceleratorTarget.from_device(key.device)
    if not supports_quantized_query(target):
        raise RuntimeError(f"quantized Piper Attention is unavailable on {key.device}")
    _require_granularity(target, key_scale, key)
    if target.is_nvidia_cuda:
        plan = nvidia_policy.select_execution_plan(
            target,
            head_dim=key.shape[-1],
            is_causal=is_causal,
            query_length=query_length,
            key_length=key_length,
            quantized_query=True,
        )
        with runtime.device_context(key.device):
            mixed_int8.install_uint8_int8_dot_hook()
            key_argument, value_argument = (
                nvidia_backend._make_key_value_descriptors(
                    key, value, split_pv_head_dim=plan.split_pv_head_dim
                )
                if plan.use_tensor_descriptors
                else (key, value)
            )
        return PreparedContext(
            key=key_argument,
            value=value_argument,
            key_scale=key_scale,
            key_center=key_center,
            value_scale_multiplier=multiplier,
            value_log_scale=log_scale,
            value_mean=value_mean,
            key_length=key_length,
            is_causal=is_causal,
            execution_plan=plan,
            padded_kv=True,
        )
    return PreparedContext(
        key=key,
        value=value,
        key_scale=key_scale,
        key_center=key_center,
        value_scale_multiplier=multiplier,
        value_log_scale=log_scale,
        value_mean=value_mean,
        key_length=key_length,
        is_causal=is_causal,
    )


def launch_quantized_attention_into(
    context: QuantizedContext,
    query: torch.Tensor,
    query_scale: torch.Tensor,
    output: torch.Tensor,
    *,
    global_row_offset: int = 0,
    sinks: torch.Tensor | None = None,
) -> torch.Tensor:
    """Consume local Q storage and fill a validated BHSD output window."""
    batch, heads, rows, head_dim = output.shape
    shape = (batch, heads, rows, head_dim)
    if context.execution_plan is not None:
        plan = context.execution_plan
        descriptor = (
            nvidia_backend._make_query_descriptor(query, plan.block_m)
            if plan.use_tensor_descriptors and plan.block_m == 128
            else None
        )
        prepared = PreparedQuery(
            data=query,
            scale=query_scale,
            descriptor=descriptor,
            shape=shape,
            dtype=output.dtype,
            global_row_offset=global_row_offset,
        )
        return nvidia_backend._launch_piper_attention_into(context, prepared, output, sinks=sinks)
    prepared = PreparedQuery(
        data=query,
        scale=query_scale,
        shape=shape,
        dtype=output.dtype,
        global_row_offset=global_row_offset,
    )
    return amd_backend.launch_attention_into(context, prepared, output, sinks=sinks)
