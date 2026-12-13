"""Pure-Python metadata checks and operand validation for dense Piper Attention."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch.fx.experimental.symbolic_shapes import statically_known_true

from piper_kernels._validation import validate_nonnegative_int
from piper_kernels.attention._kernels.qk_quantization.int8.sage.reference import (
    count_key_scales,
    resolve_qk_quantization,
)
from piper_kernels.attention._validation import (
    validate_attention_inputs,
    validate_attention_sinks,
)

from .contracts import (
    PreparedAttentionOperands,
    PreparedContextOperands,
    PreparedQueryOperands,
    WindowMode,
)

PreparedContext = PreparedContextOperands
PreparedQuery = PreparedQueryOperands
PreparedAttention = PreparedAttentionOperands

_INT64_MAX = (1 << 63) - 1
SUPPORTED_LSE_DTYPES: tuple[torch.dtype, ...] = (
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
)


def normalize_window_bounds(
    is_causal: bool,
    window_left: int | None,
    window_right: int | None,
) -> tuple[int | None, int | None, WindowMode]:
    """Collapse ``(is_causal, window_left, window_right)`` into effective bounds and mode."""
    eff_left = window_left
    eff_right: int | None = 0 if is_causal else window_right
    if eff_left is None and eff_right is None:
        return None, None, "none"
    right_is_zero = (
        statically_known_true(eff_right == 0)
        if isinstance(eff_right, torch.SymInt)
        else eff_right == 0
    )
    if eff_left is None and right_is_zero:
        return None, 0, "causal"
    return eff_left, eff_right, "windowed"


def validate_query_offset(offset: int, *, block_rows: int, name: str) -> None:
    """Keep prepared query origins and launch starts aligned to query tiles."""
    if isinstance(offset, bool) or not isinstance(offset, int):
        raise TypeError(f"Piper Attention {name} must be an integer")
    if offset < 0 or offset % block_rows:
        raise ValueError(f"Piper Attention {name} must be a nonnegative multiple of {block_rows}")


def resolve_query_window(
    query_length: int,
    *,
    query_start: int,
    query_rows: int | None,
    global_row_offset: int,
    block_rows: int,
    key_length: int,
    is_causal: bool,
) -> int:
    """Resolve a local Q range while preserving its global causal coordinates."""
    validate_query_offset(query_start, block_rows=block_rows, name="query_start")
    validate_query_offset(global_row_offset, block_rows=block_rows, name="global_row_offset")
    if query_rows is not None and (isinstance(query_rows, bool) or not isinstance(query_rows, int)):
        raise TypeError("Piper Attention query_rows must be an integer or None")
    rows = query_length - query_start if query_rows is None else query_rows
    if rows < 1 or query_start + rows > query_length:
        raise ValueError("Piper Attention query window must fit the prepared query")
    if is_causal and global_row_offset + query_start + rows > key_length:
        raise ValueError("Piper Attention causal query window must fit the key sequence")
    return rows


def _validate_nonoverlapping_strides(
    tensor: torch.Tensor,
    shape: tuple[int, ...],
    message: str,
) -> None:
    """Reject overlapping strides using only host metadata."""
    span = 1
    for stride, size in sorted(zip(tensor.stride(), shape, strict=True)):
        if size > 1:
            if stride < span:
                raise ValueError(message)
            span = stride * (size - 1) + span


def resolve_attention_outputs(
    query: torch.Tensor,
    *,
    return_lse: bool,
    output: torch.Tensor | None = None,
    lse: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Return caller-owned or freshly allocated output and optional FP32 LSE buffers."""
    target_out = (
        torch.empty(query.shape, device=query.device, dtype=query.dtype)
        if output is None
        else output
    )
    target_lse = (
        (
            torch.empty(query.shape[:3], device=query.device, dtype=torch.float32)
            if lse is None
            else lse
        )
        if return_lse
        else None
    )
    return target_out, target_lse


def validate_output_buffer(
    output: torch.Tensor,
    *,
    shape: tuple[int, int, int, int],
    dtype: torch.dtype,
    device: torch.device,
) -> None:
    """Validate padded or permuted dense layouts with contiguous head features."""
    if (
        output.layout is not torch.strided
        or output.shape != shape
        or output.dtype is not dtype
        or output.device != device
        or output.stride(-1) != 1
    ):
        raise ValueError(
            "Piper Attention output must match the query shape, dtype, and device "
            "and use strided storage with contiguous head features"
        )
    _validate_nonoverlapping_strides(
        output,
        shape,
        "Piper Attention output must use nonoverlapping padded or permuted storage",
    )


def validate_lse_buffer(
    lse: torch.Tensor,
    *,
    shape: tuple[int, int, int],
    device: torch.device,
) -> None:
    """Validate float32 strided LSE storage."""
    if (
        lse.layout is not torch.strided
        or lse.shape != shape
        or lse.dtype is not torch.float32
        or lse.device != device
    ):
        raise ValueError(
            "Piper Attention lse must match [batch, heads, rows], float32, query device, "
            "and strided storage"
        )
    _validate_nonoverlapping_strides(
        lse,
        shape,
        "Piper Attention lse must use nonoverlapping storage",
    )


def validate_attention_launch(
    context: PreparedContextOperands,
    query: PreparedQueryOperands,
    output: torch.Tensor,
    *,
    block_rows: int,
    query_start: int = 0,
    query_rows: int | None = None,
    lse: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
) -> int:
    """Validate launch window, output/LSE buffers, and sinks before entering a GPU context."""
    batch, heads, query_length, head_dim = query.shape
    rows = resolve_query_window(
        query_length,
        query_start=query_start,
        query_rows=query_rows,
        global_row_offset=query.global_row_offset,
        block_rows=block_rows,
        key_length=context.key_length,
        is_causal=context.is_causal,
    )
    validate_output_buffer(
        output,
        shape=(batch, heads, rows, head_dim),
        dtype=query.dtype,
        device=query.data.device,
    )
    if lse is not None:
        validate_lse_buffer(
            lse,
            shape=(batch, heads, rows),
            device=query.data.device,
        )
    validate_attention_sinks(
        "Piper Attention",
        sinks,
        heads=heads,
        device=query.data.device,
    )
    return rows


def validate_op_window_bound(value: int, name: str) -> None:
    """Validate an encoded custom-op window bound (``-1`` or nonnegative int64)."""
    message = f"Piper Attention {name} must be -1 or a nonnegative integer"
    if isinstance(value, bool) or not isinstance(value, (int, torch.SymInt)):
        raise TypeError(f"{message}, got {type(value).__name__}")
    if torch.compiler.is_compiling() or isinstance(value, torch.SymInt):
        torch._check(value >= -1, lambda: message)
        torch._check(value <= _INT64_MAX, lambda: message)
        return
    if value < -1 or value > _INT64_MAX:
        raise ValueError(f"{message}, got {value}")


def decode_op_window(window_left: int, window_right: int) -> tuple[int | None, int | None]:
    """Validate and decode custom-op sentinel ``-1`` window bounds to ``None``."""
    validate_op_window_bound(window_left, "window_left")
    validate_op_window_bound(window_right, "window_right")
    return (
        None if window_left == -1 else window_left,
        None if window_right == -1 else window_right,
    )


def validate_piper_attention_inputs(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scale: float | None,
    is_causal: bool,
    window_left: int | None,
    window_right: int | None,
    sinks: torch.Tensor | None,
    return_lse: bool,
) -> tuple[float, int, int]:
    """Validate public ``piper_attention`` args and return ``(scale, left, right)``."""
    if not isinstance(is_causal, bool):
        raise TypeError("Piper Attention is_causal must be a bool")
    if not isinstance(return_lse, bool):
        raise TypeError("Piper Attention return_lse must be a bool")
    converted_scale = validate_attention_inputs(
        "Piper Attention",
        query,
        key,
        value,
        scale,
        is_causal,
    )
    validate_attention_sinks(
        "Piper Attention",
        sinks,
        heads=query.shape[2],
        device=query.device,
    )
    resolved_left = (
        -1
        if window_left is None
        else validate_nonnegative_int(
            window_left,
            "Piper Attention window_left must be a nonnegative integer",
        )
    )
    resolved_right = (
        -1
        if window_right is None
        else validate_nonnegative_int(
            window_right,
            "Piper Attention window_right must be a nonnegative integer",
        )
    )
    return converted_scale, resolved_left, resolved_right


def _require_tensor(value: object, *, name: str) -> torch.Tensor:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(value).__name__}")
    return value


def _validate_lse_sinks(
    sinks: torch.Tensor,
    *,
    ref_lse_shape: tuple[int, ...],
    ref_device: torch.device,
) -> None:
    checked_sinks = _require_tensor(sinks, name="sinks")
    if checked_sinks.device != ref_device:
        raise ValueError(f"sinks must share device {ref_device}, got {checked_sinks.device}")
    if checked_sinks.layout is not torch.strided:
        raise ValueError("sinks must use strided layout")
    if checked_sinks.dtype not in SUPPORTED_LSE_DTYPES:
        raise ValueError(
            "sinks must use a supported floating dtype "
            f"(float16, bfloat16, float32, or float64), got {checked_sinks.dtype}"
        )
    if checked_sinks.ndim != len(ref_lse_shape) or not all(
        s_dim in (l_dim, 1) for s_dim, l_dim in zip(checked_sinks.shape, ref_lse_shape, strict=True)
    ):
        hint = (
            " (for per-head [H] sinks on [B, S, H] inputs, reshape to [1, 1, H])"
            if len(ref_lse_shape) == 3 and checked_sinks.ndim == 1
            else ""
        )
        raise ValueError(
            f"sinks shape {tuple(checked_sinks.shape)} must have rank {len(ref_lse_shape)} "
            f"and broadcast to lses shape {ref_lse_shape}{hint}"
        )


def validate_lse_waves(
    outputs: Sequence[torch.Tensor],
    lses: Sequence[torch.Tensor],
    sinks: torch.Tensor | None = None,
) -> tuple[tuple[int, ...], torch.dtype, torch.device]:
    """Validate public ``merge_attention_lse`` sequences and optional sinks."""
    if (
        not isinstance(outputs, Sequence)
        or isinstance(outputs, (str, bytes, bytearray))
        or not isinstance(lses, Sequence)
        or isinstance(lses, (str, bytes, bytearray))
    ):
        raise TypeError("outputs and lses must be sequences of torch.Tensor")
    if len(outputs) == 0:
        raise ValueError("outputs and lses must not be empty")
    if len(outputs) != len(lses):
        raise ValueError(
            f"outputs and lses must have equal lengths, got {len(outputs)} and {len(lses)}"
        )

    ref_out = _require_tensor(outputs[0], name="outputs[0]")
    if ref_out.ndim < 1:
        raise ValueError(f"outputs[0] must have at least 1 dim, got {tuple(ref_out.shape)}")
    ref_shape = tuple(ref_out.shape)
    ref_lse_shape = ref_shape[:-1]
    ref_dtype = ref_out.dtype
    ref_device = ref_out.device

    for idx, (out, lse) in enumerate(zip(outputs, lses, strict=True)):
        checked_out = _require_tensor(out, name=f"outputs[{idx}]")
        checked_lse = _require_tensor(lse, name=f"lses[{idx}]")
        expected_out_dtype: torch.dtype | tuple[torch.dtype, ...] = (
            SUPPORTED_LSE_DTYPES if idx == 0 else ref_dtype
        )
        for label, tensor, expected_shape, expected_dtype in (
            (f"outputs[{idx}]", checked_out, ref_shape, expected_out_dtype),
            (f"lses[{idx}]", checked_lse, ref_lse_shape, SUPPORTED_LSE_DTYPES),
        ):
            if tensor.device != ref_device:
                raise ValueError(
                    f"outputs[{idx}] and lses[{idx}] must share device {ref_device}, "
                    f"got {checked_out.device} and {checked_lse.device}"
                )
            if tensor.layout is not torch.strided:
                raise ValueError(f"{label} must use strided layout")
            if (
                tensor.dtype not in expected_dtype
                if isinstance(expected_dtype, tuple)
                else tensor.dtype is not expected_dtype
            ):
                if isinstance(expected_dtype, tuple):
                    raise ValueError(
                        f"{label} must use a supported floating dtype "
                        f"(float16, bfloat16, float32, or float64), got {tensor.dtype}"
                    )
                raise ValueError(
                    f"{label} dtype ({tensor.dtype}) must match outputs[0] ({ref_dtype})"
                )
            if tuple(tensor.shape) != expected_shape:
                raise ValueError(f"{label} shape {tuple(tensor.shape)} must match {expected_shape}")

    if sinks is not None:
        _validate_lse_sinks(sinks, ref_lse_shape=ref_lse_shape, ref_device=ref_device)
    return ref_shape, ref_dtype, ref_device


def coalesce_4d_strides(
    outputs: Sequence[torch.Tensor],
    lses: Sequence[torch.Tensor],
    leading_dims: tuple[int, ...],
    sinks: torch.Tensor | None = None,
) -> tuple[tuple[int, int, int], list[tuple[int, ...]], tuple[int, ...]] | None:
    """Coalesce leading dimensions to <= 4 axes across all strided waves, or return None."""
    dims = list(leading_dims)
    out_strides = [list(out.stride()[:-1]) for out in outputs]
    lse_strides = [list(lse.stride()) for lse in lses]
    sink_strides = [list(sinks.stride())] if sinks is not None else []
    all_strides = (*out_strides, *lse_strides, *sink_strides)
    idx = len(dims) - 2
    while len(dims) > 4 and idx >= 0:
        can_merge = all(
            dims[idx] == 1 or dims[idx + 1] == 1 or s[idx] == s[idx + 1] * dims[idx + 1]
            for s in all_strides
        )
        if can_merge:
            merged_dim = dims[idx] * dims[idx + 1]
            for s in all_strides:
                kept = (
                    s[idx + 1] if dims[idx] == 1 else (s[idx] if dims[idx + 1] == 1 else s[idx + 1])
                )
                s[idx : idx + 2] = [kept]
            dims[idx : idx + 2] = [merged_dim]
            if idx >= len(dims) - 1:
                idx -= 1
        else:
            idx -= 1
    if len(dims) > 4:
        return None
    pad = 4 - len(dims)
    padded_dims = ([1] * pad) + dims
    per_wave_strides: list[tuple[int, ...]] = []
    for out, os, ls in zip(outputs, out_strides, lse_strides, strict=True):
        padded_os = ([0] * pad) + os
        padded_ls = ([0] * pad) + ls
        per_wave_strides.append((*padded_os, out.stride(-1), *padded_ls))
    padded_sink = tuple(([0] * pad) + sink_strides[0]) if sink_strides else (0, 0, 0, 0)
    return (padded_dims[1], padded_dims[2], padded_dims[3]), per_wave_strides, padded_sink


def can_launch_merge_attention_lse(
    outputs: Sequence[torch.Tensor],
    lses: Sequence[torch.Tensor],
    sinks: torch.Tensor | None = None,
) -> bool:
    """Return whether ``outputs``, ``lses``, and ``sinks`` can run in the fused Triton kernel."""
    leading_dims = tuple(outputs[0].shape[:-1])
    check_tensors = (*outputs, *lses) if sinks is None else (*outputs, *lses, sinks)
    if len(leading_dims) <= 4 or all(t.is_contiguous() for t in check_tensors):
        return True
    return coalesce_4d_strides(outputs, lses, leading_dims, sinks=sinks) is not None


def is_contiguous_strided(tensor: torch.Tensor) -> bool:
    """Check contiguous strides without forcing 0/1 symbolic size guards on unit-hint dims."""
    if tensor.layout is not torch.strided:
        return False
    expected = 1
    for size, stride in zip(reversed(tensor.shape), reversed(tensor.stride()), strict=True):
        if stride != expected and not statically_known_true(size == 1):
            return False
        expected *= size
    return True


def validate_quantized_context(  # noqa: PLR0913 - validated native K/V contract tuple
    key: torch.Tensor,
    key_scale: torch.Tensor,
    key_center: torch.Tensor,
    value: torch.Tensor,
    multiplier: torch.Tensor,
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
        (value_mean, (batch, kv_heads, key_chunks, head_dim), torch.float32),
    )
    for tensor, expected_shape, dtype in expected:
        if tensor.shape != expected_shape or tensor.dtype is not dtype:
            raise ValueError("quantized Piper K/V metadata must match the padded native contract")
    for tensor in (key, key_scale, key_center, value, multiplier, value_mean):
        if tensor.device != query_device:
            raise ValueError("quantized Piper operands must share a device")
        if not is_contiguous_strided(tensor):
            raise ValueError("quantized Piper operands must be contiguous strided tensors")
        if torch.is_grad_enabled() and tensor.requires_grad:
            raise RuntimeError("quantized Piper Attention is an inference-only operator")


__all__ = [
    "SUPPORTED_LSE_DTYPES",
    "PreparedAttention",
    "PreparedContext",
    "PreparedQuery",
    "can_launch_merge_attention_lse",
    "coalesce_4d_strides",
    "decode_op_window",
    "is_contiguous_strided",
    "normalize_window_bounds",
    "resolve_attention_outputs",
    "resolve_query_window",
    "validate_attention_launch",
    "validate_lse_buffer",
    "validate_lse_waves",
    "validate_op_window_bound",
    "validate_output_buffer",
    "validate_piper_attention_inputs",
    "validate_quantized_context",
    "validate_query_offset",
]
