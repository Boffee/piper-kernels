"""Portable FP32/FP64 mathematical reference for dense ConvRot INT8 Piper Q/K/V projections."""

from __future__ import annotations

import math

import torch

from piper_kernels.attention._kernels.qk_quantization.int8.sage._rotation import (
    rotate_signed_hadamard_heads,
)
from piper_kernels.attention._kernels.qk_quantization.int8.sage.reference import (
    validate_qk_quantization,
)

from .contracts import KeyOutput, QueryOutput, ValueOutput

_CHUNK_ROWS = 1024
_TILE_ROWS = 64
_SCALE_EPSILON = 1e-7
_VALUE_MEAN_SCALE_FLOOR = 2.0**-80


def _project_linear(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    weight_qdata: torch.Tensor,
    weight_scale: torch.Tensor,
    *,
    head_dim: int,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    batch, sequence, _ = input_qdata.shape
    heads = weight_qdata.shape[0] // head_dim
    projected = (
        (input_qdata.double() @ weight_qdata.double().T)
        * input_scale.double()[..., None]
        * weight_scale.double()[:, 0]
    )
    if bias is not None:
        projected = projected + bias.double()
    return projected.reshape(batch, sequence, heads, head_dim)


def _round_half_away_to_int8(values: torch.Tensor) -> torch.Tensor:
    return torch.trunc(values + 0.5 * values.sign()).clamp(-127, 127).to(torch.int8)


def _quantize_qk_groups(
    rotated: torch.Tensor,
    sequence: int,
    head_dim: int,
    granularity: str,
    group_rows: int,
    scale_factor: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch, heads = rotated.shape[:2]
    storage = (sequence + _TILE_ROWS - 1) // _TILE_ROWS * _TILE_ROWS
    padded = rotated.new_zeros((batch, heads, storage, head_dim))
    padded[:, :, :sequence] = rotated
    if granularity == "per_thread":
        if group_rows == 32:
            groups = padded.reshape(batch, heads, storage // 32, 4, 8, head_dim)
            scale = groups.abs().amax((-1, -3), keepdim=True) / 127.0 + _SCALE_EPSILON
            codes = _round_half_away_to_int8(groups / scale)
            row_scale = scale.expand(-1, -1, -1, 4, -1, 1).reshape(batch, heads, storage).clone()
            row_scale[:, :, sequence:] = 0.0
        else:
            groups = padded.reshape(batch, heads, storage // 64, 8, 4, 2, head_dim)
            scale = groups.abs().amax((-1, -2, -4), keepdim=True) / 127.0 + _SCALE_EPSILON
            codes = _round_half_away_to_int8(groups / scale)
            row_scale = scale.expand(-1, -1, -1, 8, -1, 2, 1).reshape(batch, heads, storage).clone()
        return codes.reshape_as(padded), (row_scale * scale_factor).float()
    groups = padded.reshape(batch, heads, storage // group_rows, group_rows, head_dim)
    scale = groups.abs().amax((-1, -2)) / 127.0 + _SCALE_EPSILON
    codes = _round_half_away_to_int8(groups / scale[..., None, None])
    if group_rows == 32:
        valid_groups = (sequence + group_rows - 1) // group_rows
        scale[:, :, valid_groups:] = 0.0
    return codes.reshape_as(padded), (scale * scale_factor).float()


def reference_qk_transform(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    weight_qdata: torch.Tensor,
    weight_scale: torch.Tensor,
    norm_weight: torch.Tensor | None,
    cos: torch.Tensor,
    sin: torch.Tensor,
    norm_epsilon: float,
    *,
    head_dim: int,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute dequantized projection + per-head RMSNorm + split-half RoPE in ``[B, H, S, D]``."""
    projected = _project_linear(
        input_qdata,
        input_scale,
        weight_qdata,
        weight_scale,
        head_dim=head_dim,
        bias=bias,
    )
    normalized = projected * torch.rsqrt(projected.square().mean(-1, keepdim=True) + norm_epsilon)
    if norm_weight is not None:
        normalized = normalized * norm_weight.double()
    rotary_dim = cos.shape[1]
    if rotary_dim > 0:
        first, second = normalized[..., :rotary_dim].chunk(2, -1)
        rotated = torch.cat((-second, first), -1)
        rotary = (
            normalized[..., :rotary_dim] * cos.double()[None, :, None]
            + rotated * sin.double()[None, :, None]
        )
        transformed = torch.cat((rotary, normalized[..., rotary_dim:]), -1)
    else:
        transformed = normalized
    return transformed.transpose(1, 2).float()


def reference_project_query(  # noqa: PLR0913 - mirrors Q projection math operands
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    weight_qdata: torch.Tensor,
    weight_scale: torch.Tensor,
    norm_weight: torch.Tensor | None,
    cos: torch.Tensor,
    sin: torch.Tensor,
    norm_epsilon: float,
    softmax_scale: float,
    *,
    head_dim: int,
    qk_quantization: str,
    bias: torch.Tensor | None = None,
    chunk_start: int = 0,
    chunk_rows: int | None = None,
) -> QueryOutput:
    """Compute reference Q64-padded INT8 Q codes and FP32 base-2 scales for a query window."""
    granularity = validate_qk_quantization(qk_quantization)
    sequence = input_qdata.shape[1]
    rows = sequence - chunk_start if chunk_rows is None else chunk_rows
    end = chunk_start + rows
    transformed = reference_qk_transform(
        input_qdata[:, chunk_start:end],
        input_scale[:, chunk_start:end],
        weight_qdata,
        weight_scale,
        norm_weight,
        cos[chunk_start:end],
        sin[chunk_start:end],
        norm_epsilon,
        head_dim=head_dim,
        bias=bias,
    )
    rotated = rotate_signed_hadamard_heads(transformed).double()
    return _quantize_qk_groups(
        rotated,
        rows,
        head_dim,
        granularity,
        32,
        softmax_scale * math.log2(math.e),
    )


def reference_project_key(  # noqa: PLR0913 - mirrors K projection math operands
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    weight_qdata: torch.Tensor,
    weight_scale: torch.Tensor,
    norm_weight: torch.Tensor | None,
    cos: torch.Tensor,
    sin: torch.Tensor,
    norm_epsilon: float,
    *,
    head_dim: int,
    qk_quantization: str,
    bias: torch.Tensor | None = None,
) -> KeyOutput:
    """Compute reference K1024-centered INT8 K codes, FP32 scales, and rotated centers."""
    granularity = validate_qk_quantization(qk_quantization)
    sequence = input_qdata.shape[1]
    # K rounds transformed rows to BF16 before K1024 chunk centering and signed Hadamard.
    stored = (
        reference_qk_transform(
            input_qdata,
            input_scale,
            weight_qdata,
            weight_scale,
            norm_weight,
            cos,
            sin,
            norm_epsilon,
            head_dim=head_dim,
            bias=bias,
        )
        .bfloat16()
        .float()
    )
    chunk_count = (sequence + _CHUNK_ROWS - 1) // _CHUNK_ROWS
    centers: list[torch.Tensor] = []
    centered = torch.zeros_like(stored)
    for chunk in range(chunk_count):
        start = chunk * _CHUNK_ROWS
        end = min(start + _CHUNK_ROWS, sequence)
        mean = stored[:, :, start:end].mean(dim=2)
        centers.append(rotate_signed_hadamard_heads(mean))
        centered[:, :, start:end] = stored[:, :, start:end] - mean[:, :, None, :]
    rotated = rotate_signed_hadamard_heads(centered).double()
    codes, scales = _quantize_qk_groups(rotated, sequence, head_dim, granularity, 64, 1.0)
    return codes, scales, torch.stack(centers, dim=2).float()


def unpack_amd_value_codes(codes: torch.Tensor, heads: int, head_dim: int) -> torch.Tensor:
    """Unpack RDNA4 WMMA-packed INT8 V codes into ``[B, H, storage, D]``."""
    batch = codes.shape[0]
    storage = codes.shape[3]
    packed = codes.view(batch, heads, storage // _TILE_ROWS, head_dim, _TILE_ROWS)
    token = torch.arange(_TILE_ROWS, device=codes.device)
    permutation = (token & ~24) | ((token & 8) << 1) | ((token & 16) >> 1)
    return packed[..., permutation].permute(0, 1, 2, 4, 3).reshape(batch, heads, storage, head_dim)


def _pack_amd_value_codes(codes_bhsd: torch.Tensor) -> torch.Tensor:
    batch, heads, storage, head_dim = codes_bhsd.shape
    tiles = codes_bhsd.view(batch, heads, storage // _TILE_ROWS, _TILE_ROWS, head_dim)
    token = torch.arange(_TILE_ROWS, device=codes_bhsd.device)
    permutation = (token & ~24) | ((token & 8) << 1) | ((token & 16) >> 1)
    # Bit-swap between bit 3 and bit 4 is an involution (inverse == self).
    packed = tiles.permute(0, 1, 2, 4, 3)[..., permutation].contiguous()
    return packed.view(batch, heads, head_dim, storage)


def reference_project_value(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    weight_qdata: torch.Tensor,
    weight_scale: torch.Tensor,
    *,
    head_dim: int,
    bias: torch.Tensor | None = None,
    packed_amd: bool = False,
) -> ValueOutput:
    """Compute reference V1024-centered INT8 V codes, FP32 multipliers, and chunk means."""
    batch, sequence, _ = input_qdata.shape
    heads = weight_qdata.shape[0] // head_dim
    storage = (sequence + _TILE_ROWS - 1) // _TILE_ROWS * _TILE_ROWS
    projected = _project_linear(
        input_qdata,
        input_scale,
        weight_qdata,
        weight_scale,
        head_dim=head_dim,
        bias=bias,
    ).transpose(1, 2)
    chunk_count = (sequence + _CHUNK_ROWS - 1) // _CHUNK_ROWS
    means: list[torch.Tensor] = []
    centered = projected.clone()
    scale_floor = torch.zeros(
        (batch, heads, storage), device=input_qdata.device, dtype=torch.float64
    )
    for chunk in range(chunk_count):
        start = chunk * _CHUNK_ROWS
        end = min(start + _CHUNK_ROWS, sequence)
        chunk_mean = projected[:, :, start:end].mean(dim=2)
        means.append(chunk_mean.float())
        centered[:, :, start:end] = projected[:, :, start:end] - chunk_mean[:, :, None, :]
        chunk_floor = chunk_mean.abs().amax(dim=-1, keepdim=True) * _VALUE_MEAN_SCALE_FLOOR
        pad_end = min(start + _CHUNK_ROWS, storage)
        scale_floor[:, :, start:pad_end] = chunk_floor
    padded = centered.new_zeros((batch, heads, storage, head_dim))
    padded[:, :, :sequence] = centered
    residual_scale = padded.abs().amax(dim=-1) / 127.0 + _SCALE_EPSILON
    value_scale = torch.maximum(residual_scale, scale_floor)
    codes_bhsd = _round_half_away_to_int8(padded / value_scale[..., None])
    codes = (
        _pack_amd_value_codes(codes_bhsd) if packed_amd else codes_bhsd.transpose(2, 3).contiguous()
    )
    multipliers = (value_scale * 255.0).float()
    return codes, multipliers, torch.stack(means, dim=2)


__all__ = [
    "reference_project_key",
    "reference_project_query",
    "reference_project_value",
    "reference_qk_transform",
    "unpack_amd_value_codes",
]
