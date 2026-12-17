"""Portable reference for Sage-style per-token INT8 Q/K quantization."""

from __future__ import annotations

import torch

from ._rotation import rotate_signed_hadamard_heads

SCALE_EPSILON = 1e-7


def _pad_sequence(value: torch.Tensor, multiple: int) -> tuple[torch.Tensor, int]:
    length = value.shape[2]
    padded_length = (length + multiple - 1) // multiple * multiple
    if padded_length == length:
        return value, length
    padded = value.new_zeros((*value.shape[:2], padded_length, value.shape[3]))
    padded[:, :, :length] = value
    return padded, length


def quantize_per_token(
    value: torch.Tensor,
    quantization_range: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize each token row independently with one FP32 scale per row."""
    values_float = value.float()
    scale = values_float.abs().amax(dim=-1) / quantization_range + SCALE_EPSILON
    quantized = (
        (values_float / scale[..., None])
        .round()
        .clamp(-quantization_range, quantization_range)
        .to(torch.int8)
    )
    return quantized, scale


def quantize_centered_query_key(
    query: torch.Tensor,
    key_centered: torch.Tensor,
    *,
    quantization_range: int = 127,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Rotate and per-token quantize Q and already-centered K without global mean subtraction."""
    query_int8, query_scale = quantize_per_token(
        rotate_signed_hadamard_heads(query.float()),
        quantization_range,
    )
    key_int8, key_scale = quantize_per_token(
        rotate_signed_hadamard_heads(key_centered.float()),
        quantization_range,
    )
    return query_int8, key_int8, query_scale, key_scale


def quantize_query_key(
    query: torch.Tensor,
    key: torch.Tensor,
    *,
    quantization_range: int = 127,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Center and smooth K, then per-token quantize signed-Hadamard Q/K."""
    key_float = key.float()
    key_centered = key_float - key_float.mean(dim=2, keepdim=True)
    return quantize_centered_query_key(
        query,
        key_centered,
        quantization_range=quantization_range,
    )


def encode_residual_int8(
    values: torch.Tensor,
    *,
    quantization_range: int = 127,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode an FP32 vector as a two-term INT8 residual expansion along dim=-1."""
    values_float = values.float()
    scale_0 = values_float.abs().amax(dim=-1, keepdim=True) / quantization_range + SCALE_EPSILON
    quantized_0 = (
        (values_float / scale_0)
        .round()
        .clamp(-quantization_range, quantization_range)
        .to(torch.int8)
    )
    residual = values_float - quantized_0.float() * scale_0
    scale_1 = residual.abs().amax(dim=-1, keepdim=True) / quantization_range + SCALE_EPSILON
    quantized_1 = (
        (residual / scale_1).round().clamp(-quantization_range, quantization_range).to(torch.int8)
    )
    return torch.stack((quantized_0, quantized_1), dim=-2), torch.cat((scale_0, scale_1), dim=-1)


def quantize_tile_centered_query_key(
    query: torch.Tensor,
    key: torch.Tensor,
    *,
    tile_rows: int,
    valid_key_rows: torch.Tensor | None = None,
    quantization_range: int = 127,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Tile-mean-center K and per-token quantize Q/K, returning 2-term rotated K centers."""
    batch, kv_heads, key_length, head_dim = key.shape
    padded_key, _ = _pad_sequence(key.float(), tile_rows)
    tile_count = padded_key.shape[2] // tile_rows
    key_tiles = padded_key.reshape(batch, kv_heads, tile_count, tile_rows, head_dim)
    if valid_key_rows is None:
        valid = torch.ones((tile_count, tile_rows), device=key.device, dtype=torch.bool)
        if padded_key.shape[2] != key_length:
            valid.view(-1)[key_length:] = False
        valid_mask = valid[None, None, :, :, None]
    else:
        valid_mask = valid_key_rows.reshape(1, 1, tile_count, tile_rows, 1).bool()
    valid_key_tiles = torch.where(valid_mask, key_tiles, 0.0)
    rotated_key_tiles = rotate_signed_hadamard_heads(valid_key_tiles)
    valid_count = valid_mask.sum(dim=3, keepdim=True).clamp(min=1).float()
    rotated_center = torch.where(valid_mask, rotated_key_tiles, 0.0).sum(dim=3, keepdim=True) / (
        valid_count
    )
    rotated_centered = torch.where(valid_mask, rotated_key_tiles - rotated_center, 0.0).reshape_as(
        padded_key
    )[:, :, :key_length]
    key_center, key_center_scale = encode_residual_int8(
        rotated_center.squeeze(3),
        quantization_range=quantization_range,
    )

    query_int8, query_scale = quantize_per_token(
        rotate_signed_hadamard_heads(query.float()),
        quantization_range,
    )
    key_int8, key_scale = quantize_per_token(rotated_centered, quantization_range)
    return query_int8, key_int8, query_scale, key_scale, key_center, key_center_scale


__all__ = [
    "SCALE_EPSILON",
    "encode_residual_int8",
    "quantize_centered_query_key",
    "quantize_per_token",
    "quantize_query_key",
    "quantize_tile_centered_query_key",
]
