"""Portable reference for Piper Attention's key-scaled integer-PV attention.

Piper Attention follows the fused online-softmax structure of FlashAttention
and the INT8 QK smoothing/quantization of SageAttention. Its distinct PV path
uses one signed-INT8 scale per V row and a nonnegative UINT8 probability
operand. The reference is intentionally readable rather than fast.
"""

import contextlib
from collections.abc import Sequence

import torch

from piper_kernels.attention._kernels.qk_quantization.int8.sage._rotation import (
    rotate_signed_hadamard_heads,
)
from piper_kernels.attention._kernels.qk_quantization.int8.sage.reference import (
    QKQuantizationGranularity,
    quantize_centered_query_key,
)
from piper_kernels.attention._validation import fold_attention_sink

from .validation import normalize_window_bounds

_CENTER_CHUNK = 1024
_PV_BLOCK = 64
_P_UINT8_RANGE = 255.0
_V_INT8_RANGE = 127.0
_SCALE_EPSILON = 1e-7
# Keep per-chunk mean restoration finite when a constant chunk has tiny residual scale.
_VALUE_MEAN_SCALE_FLOOR = 2.0**-80


def _disable_autocast(device: torch.device) -> contextlib.AbstractContextManager[object]:
    if torch.amp.is_autocast_available(device.type):
        return torch.amp.autocast(device_type=device.type, enabled=False)
    return contextlib.nullcontext()


def _advance_winner_frame(
    running_max: torch.Tensor,
    running_bias: torch.Tensor,
    scores: torch.Tensor,
    block_max: torch.Tensor,
    block_bias: torch.Tensor,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    has_nan = torch.isnan(scores).any(dim=-1) | torch.isnan(block_max + block_bias)
    m_clean = torch.where(has_nan, float("nan"), block_max)
    has_block = ((m_clean != -float("inf")) & (block_bias != -float("inf"))) | has_nan
    has_running = running_max != -float("inf")
    bias_diff = torch.where(block_bias == running_bias, 0.0, block_bias - running_bias)
    raw_delta = (m_clean - running_max) + bias_diff
    delta = torch.where(
        has_block,
        torch.where(has_running, raw_delta, float("inf")),
        -float("inf"),
    )
    tile_wins = (delta > 0.0) | has_nan
    next_max = torch.where(tile_wins, m_clean, running_max)
    next_bias = torch.where(tile_wins, block_bias, running_bias)
    decay = torch.exp(-torch.abs(delta))
    old_weight = torch.where(has_running, torch.where(tile_wins, decay, 1.0), 0.0)
    current_weight = torch.where(has_block, torch.where(tile_wins, 1.0, decay), 0.0)
    safe_block_max = torch.where(has_block, m_clean, 0.0)
    return next_max, next_bias, old_weight, current_weight, has_block, safe_block_max


def _quantize_value_per_key(
    value: torch.Tensor,
    value_mean: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    value_float = value.float()
    mean_floor = (
        value_mean.float().abs().amax(dim=-1) * _VALUE_MEAN_SCALE_FLOOR
    ).repeat_interleave(_CENTER_CHUNK, dim=-1)[:, :, : value.shape[2]]
    scale = torch.maximum(
        value_float.abs().amax(dim=-1) / _V_INT8_RANGE + _SCALE_EPSILON,
        mean_floor,
    )
    quantized = (
        (value_float / scale[..., None]).round().clamp(-_V_INT8_RANGE, _V_INT8_RANGE).to(torch.int8)
    )
    return quantized, scale


def _chunk_means(tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Subtract and return per-1024-token chunk means in FP32."""
    float_tensor = tensor.float()
    batch, heads, length, head_dim = float_tensor.shape
    chunks = (length + _CENTER_CHUNK - 1) // _CENTER_CHUNK
    means = float_tensor.new_empty((batch, heads, chunks, head_dim))
    centered = torch.empty_like(float_tensor)
    for chunk in range(chunks):
        start = chunk * _CENTER_CHUNK
        stop = min(start + _CENTER_CHUNK, length)
        chunk_mean = float_tensor[:, :, start:stop].mean(dim=2)
        means[:, :, chunk] = chunk_mean
        centered[:, :, start:stop] = float_tensor[:, :, start:stop] - chunk_mean[:, :, None, :]
    return centered, means


def _prepare_reference_operands(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scale: float,
    qk_quantization: QKQuantizationGranularity,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    key_centered, key_mean = _chunk_means(key)
    value_centered, value_mean = _chunk_means(value)
    key_center = rotate_signed_hadamard_heads(key_mean).float()
    query_int8, key_int8, query_scale, key_scale = quantize_centered_query_key(
        query,
        key_centered,
        granularity=qk_quantization,
    )
    value_int8, value_scale = _quantize_value_per_key(value_centered, value_mean)
    batch, query_heads, query_length, width = query.shape
    heads = key.shape[1]
    groups = query_heads // heads
    query_int8 = query_int8.reshape(batch, heads, groups * query_length, width)
    query_scale = query_scale.reshape(batch, heads, groups * query_length)
    k_bias = (
        torch.matmul(
            query_int8.float() * query_scale[..., None],
            key_center.transpose(-1, -2),
        )
        * scale
    )
    return query_int8, key_int8, query_scale, key_scale, k_bias, value_int8, value_scale, value_mean


def reference_piper_attention(  # noqa: PLR0915
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scale: float,
    is_causal: bool,
    *,
    qk_quantization: QKQuantizationGranularity = "per_thread",
    window_left: int | None = None,
    window_right: int | None = None,
    sinks: torch.Tensor | None = None,
    return_lse: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Evaluate Piper Attention with K1024 + V1024 chunk centering and INT8 Q/K/V.

    Expects token-major ``[batch, sequence, heads, head_dim]`` Q/K/V tensors and
    returns ``output`` ``[batch, query_sequence, query_heads, head_dim]`` (plus
    FP32 natural-log ``lse`` ``[batch, query_sequence, query_heads]`` when
    ``return_lse=True``).
    """
    output_dtype = query.dtype
    if query.shape[0] == 0:
        empty_out = torch.empty_like(query, memory_format=torch.contiguous_format)
        if not return_lse:
            return empty_out
        empty_lse = torch.empty(query.shape[:3], device=query.device, dtype=torch.float32)
        return empty_out, empty_lse

    query_bhsd = query.transpose(1, 2)
    key_bhsd = key.transpose(1, 2)
    value_bhsd = value.transpose(1, 2)
    (
        query_int8,
        key_int8,
        query_scale,
        key_scale,
        k_bias,
        value_int8,
        value_scale,
        value_mean,
    ) = _prepare_reference_operands(query_bhsd, key_bhsd, value_bhsd, scale, qk_quantization)

    batch, heads, query_length, width = query_int8.shape
    key_length = key_bhsd.shape[2]
    numerator = torch.zeros(
        (batch, heads, query_length, width),
        device=query.device,
        dtype=torch.float32,
    )
    denominator = torch.zeros(
        (batch, heads, query_length),
        device=query.device,
        dtype=torch.float32,
    )
    running_max = torch.full_like(denominator, -float("inf"))
    running_bias = torch.zeros_like(denominator)
    query_positions = torch.arange(query_length, device=query.device) % query_bhsd.shape[2]

    eff_left, eff_right, window_mode = normalize_window_bounds(is_causal, window_left, window_right)
    has_window = window_mode != "none"
    if isinstance(eff_right, int):
        k_max_excl = min(key_length, (query_bhsd.shape[2] - 1) + eff_right + 1)
    else:
        k_max_excl = key_length

    for chunk_start in range(0, k_max_excl, _CENTER_CHUNK):
        chunk = chunk_start // _CENTER_CHUNK
        chunk_end = min(chunk_start + _CENTER_CHUNK, k_max_excl)
        chunk_bias = k_bias[:, :, :, chunk]
        chunk_denom = torch.zeros_like(denominator)
        for start in range(chunk_start, chunk_end, _PV_BLOCK):
            stop = min(start + _PV_BLOCK, chunk_end)
            key_block = key_int8[:, :, start:stop]
            integer_scores = torch.matmul(
                query_int8.float(),
                key_block.transpose(-1, -2).float(),
            )
            scores = (
                integer_scores
                * query_scale[:, :, :, None]
                * key_scale[:, :, None, start:stop]
                * scale
            )
            if has_window:
                key_positions = torch.arange(start, stop, device=query.device)
                valid = torch.ones(
                    (query_length, stop - start),
                    dtype=torch.bool,
                    device=query.device,
                )
                if eff_left is not None:
                    valid &= (query_positions[:, None] - key_positions[None, :]) <= eff_left
                if eff_right is not None:
                    valid &= (key_positions[None, :] - query_positions[:, None]) <= eff_right
                scores = scores.masked_fill(~valid[None, None, :, :], -float("inf"))

            block_value_scale = value_scale[:, :, start:stop]
            shifted_scores = torch.where(
                scores != -float("inf"),
                scores + torch.log(block_value_scale[:, :, None, :]),
                -float("inf"),
            )
            block_max = shifted_scores.amax(dim=-1)
            tile_bias = torch.where(block_max != -float("inf"), chunk_bias, 0.0)
            next_max, next_bias, old_weight, current_weight, has_block, safe_block_max = (
                _advance_winner_frame(running_max, running_bias, scores, block_max, tile_bias)
            )
            probabilities = torch.where(
                has_block[..., None],
                torch.exp(scores - safe_block_max[..., None]),
                0.0,
            )

            row_sum = probabilities.sum(dim=-1) * current_weight
            numerator *= old_weight[..., None]
            denominator = denominator * old_weight + row_sum
            chunk_denom = chunk_denom * old_weight + row_sum
            probability_codes = (
                (probabilities * block_value_scale[:, :, None, :] * _P_UINT8_RANGE)
                .round()
                .clamp(0, _P_UINT8_RANGE)
            )
            partial = torch.matmul(
                probability_codes,
                value_int8[:, :, start:stop].float(),
            )
            numerator += partial * current_weight[..., None]
            running_max = next_max
            running_bias = next_bias
        numerator += torch.where(
            (chunk_denom > 0.0)[..., None],
            (chunk_denom * _P_UINT8_RANGE)[..., None] * value_mean[:, :, chunk : chunk + 1],
            0.0,
        )

    has_any = running_max != -float("inf")
    safe_denom = torch.where(has_any & (denominator != 0.0), denominator, 1.0)
    output_f32 = torch.where(
        has_any[..., None],
        numerator / (safe_denom[..., None] * _P_UINT8_RANGE),
        0.0,
    ).reshape(query_bhsd.shape)
    lse = torch.where(
        has_any,
        (running_max + running_bias) + torch.log(safe_denom),
        -float("inf"),
    ).reshape(query_bhsd.shape[:3])
    if sinks is not None:
        output_f32, lse = fold_attention_sink(output_f32, lse, sinks.view(1, -1, 1))
    output = output_f32.to(output_dtype).transpose(1, 2).contiguous()
    if not return_lse:
        return output
    return output, lse.transpose(1, 2).contiguous()


def reference_merge_attention_lse(
    outputs: Sequence[torch.Tensor],
    lses: Sequence[torch.Tensor],
    *,
    sinks: torch.Tensor | None,
    ref_shape: tuple[int, ...],
    ref_dtype: torch.dtype,
    ref_device: torch.device,
    acc_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable PyTorch reference for multi-wave attention LSE merging."""
    ref_lse_shape = ref_shape[:-1]
    autocast_ctx = (
        torch.amp.autocast(device_type=ref_device.type, enabled=False)
        if torch.amp.is_autocast_available(ref_device.type)
        else contextlib.nullcontext()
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


__all__ = ["reference_merge_attention_lse", "reference_piper_attention"]
