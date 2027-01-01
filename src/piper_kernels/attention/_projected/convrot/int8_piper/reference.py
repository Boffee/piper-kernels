"""Portable FP32 PyTorch math reference for fused ConvRot INT8 sparse-Piper Q/K/V projections."""

from __future__ import annotations

import math

import torch

from piper_kernels.attention._kernels.qk_quantization.int8.sage._rotation import (
    rotate_signed_hadamard_heads,
)
from piper_kernels.attention._piper.contracts import (
    MEAN_ROUTING,
    TILE_ROWS,
    padded_sequence_length,
)

from .contracts import KeyOutput, QueryOutput, ValueOutput

_INT8_MAX = 127.0
_SCALE_EPS = 1e-7
_VALUE_MEAN_SCALE_FLOOR = 2.0**-80
_P_UINT8_RANGE = 255.0
_LOG2_E = math.log2(math.e)


def _round_symmetric_int8(values: torch.Tensor) -> torch.Tensor:
    """Round floating-point values to nearest-even and clamp to symmetric INT8."""
    return values.round().clamp(-_INT8_MAX, _INT8_MAX).to(torch.int8)


def _reference_convrot_linear(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    weight_qdata: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    compute_dtype: torch.dtype,
) -> torch.Tensor:
    """Compute dequantized ConvRot INT8 linear projection in ``compute_dtype``."""
    projected = (
        torch.matmul(input_qdata.to(compute_dtype), weight_qdata.to(compute_dtype).T)
        * input_scale.to(compute_dtype)[..., None]
        * weight_scale.to(compute_dtype)[:, 0]
    )
    if bias is not None:
        projected = projected + bias.to(compute_dtype)
    return projected


def _reference_qk_rmsnorm_rope(
    projected: torch.Tensor,
    norm_weight: torch.Tensor | None,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    *,
    heads: int,
    head_dim: int,
    norm_epsilon: float | None,
) -> torch.Tensor:
    """Apply optional per-head RMSNorm and split-half RoPE, returning FP32 BHSD."""
    batch, sequence_length, _ = projected.shape
    compute_dtype = projected.dtype
    values = projected.reshape(batch, sequence_length, heads, head_dim)
    if norm_epsilon is not None:
        values = values * torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + norm_epsilon)
        if norm_weight is not None:
            values = values * norm_weight.to(compute_dtype)
    if cos is not None:
        assert sin is not None
        rotary_dim = cos.shape[1]
        if rotary_dim > 0:
            rotary = values[..., :rotary_dim]
            first, second = rotary.chunk(2, dim=-1)
            rotated = torch.cat((-second, first), dim=-1)
            rotary = (
                rotary * cos.to(compute_dtype)[None, :, None, :]
                + rotated * sin.to(compute_dtype)[None, :, None, :]
            )
            values = torch.cat((rotary, values[..., rotary_dim:]), dim=-1)
    return values.transpose(1, 2).float().contiguous()


def _padded_blocks_and_mask(
    values: torch.Tensor,
    *,
    block_lengths: torch.Tensor | None = None,
    block_offset: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad ``[B, H, rows, D]`` to K64 tiles and build the ``[tiles, 64]`` valid-row mask."""
    rows = values.shape[2]
    storage_length = padded_sequence_length(rows)
    storage_tiles = storage_length // TILE_ROWS
    padded = values.new_zeros((*values.shape[:2], storage_length, values.shape[3]))
    padded[:, :, :rows] = values
    blocks = padded.unflatten(2, (storage_tiles, TILE_ROWS))
    valid = (torch.arange(storage_length, device=values.device) < rows).unflatten(
        0, (storage_tiles, TILE_ROWS)
    )
    if block_lengths is not None:
        window_lengths = block_lengths[block_offset : block_offset + storage_tiles]
        valid = valid & (
            torch.arange(TILE_ROWS, device=values.device)[None, :] < window_lengths[:, None]
        )
    return blocks, valid


def reconstruct_key_center(
    key_center: torch.Tensor,
    key_center_scale: torch.Tensor,
    *,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Decode a 2-term residual INT8 rotated K64 center tensor to floating point."""
    return key_center[..., 0, :].to(dtype) * key_center_scale[..., 0:1].to(dtype) + key_center[
        ..., 1, :
    ].to(dtype) * key_center_scale[..., 1:2].to(dtype)


def pack_value_storage(value_codes: torch.Tensor, *, packed_amd: bool = False) -> torch.Tensor:
    """Pack canonical ``[B, H, S, D]`` INT8 values into 5-D ``[B, H, T, D, 64]`` storage."""
    batch, heads, sequence, head_dim = value_codes.shape
    tiles = sequence // TILE_ROWS
    tile_packed = value_codes.reshape(batch, heads, tiles, TILE_ROWS, head_dim).transpose(-2, -1)
    if not packed_amd:
        return tile_packed.contiguous()
    return (
        tile_packed.reshape(batch, heads, tiles, head_dim, 2, 2, 2, 8)
        .transpose(-3, -2)
        .reshape(batch, heads, tiles, head_dim, TILE_ROWS)
        .contiguous()
    )


def reference_project_query(  # noqa: PLR0913
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    weight_qdata: torch.Tensor,
    weight_scale: torch.Tensor,
    norm_weight: torch.Tensor | None,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    *,
    head_dim: int,
    norm_epsilon: float | None,
    softmax_scale: float,
    routing_mode: int,
    block_lengths: torch.Tensor | None = None,
    chunk_start: int = 0,
    chunk_rows: int | None = None,
    bias: torch.Tensor | None = None,
    emit_summaries: bool = True,
) -> QueryOutput:
    """Portable FP32 reference for one sparse ConvRot INT8 query-window projection."""
    sequence_length = input_qdata.shape[1]
    rows = sequence_length - chunk_start if chunk_rows is None else chunk_rows
    heads = weight_qdata.shape[0] // head_dim
    window_input = input_qdata[:, chunk_start : chunk_start + rows]
    window_scale = input_scale[:, chunk_start : chunk_start + rows]
    window_cos = None if cos is None else cos[chunk_start : chunk_start + rows]
    window_sin = None if sin is None else sin[chunk_start : chunk_start + rows]

    projected = _reference_convrot_linear(
        window_input,
        window_scale,
        weight_qdata,
        weight_scale,
        bias,
        compute_dtype=torch.float32,
    )
    transformed = _reference_qk_rmsnorm_rope(
        projected,
        norm_weight,
        window_cos,
        window_sin,
        heads=heads,
        head_dim=head_dim,
        norm_epsilon=norm_epsilon,
    )
    blocks, valid = _padded_blocks_and_mask(
        transformed,
        block_lengths=block_lengths,
        block_offset=chunk_start // TILE_ROWS,
    )
    valid_4d = valid[None, None, :, :, None]
    masked_blocks = blocks.masked_fill(~valid_4d, 0.0)
    if emit_summaries:
        if routing_mode == MEAN_ROUTING:
            counts = valid.sum(dim=1).float()
            query_summary = masked_blocks.sum(dim=3) / counts[None, None, :, None]
        else:
            block_max = blocks.masked_fill(~valid_4d, -torch.inf).amax(dim=3)
            block_min = blocks.masked_fill(~valid_4d, torch.inf).amin(dim=3)
            query_summary = block_max + block_min
    else:
        query_summary = transformed.new_empty((0,), dtype=torch.float32)

    rotated = rotate_signed_hadamard_heads(masked_blocks.flatten(2, 3))
    row_valid = valid.flatten()
    raw_scale = rotated.abs().amax(dim=-1) / _INT8_MAX + _SCALE_EPS
    raw_scale = torch.where(row_valid[None, None, :], raw_scale, 1.0)
    stored_scale = torch.where(
        row_valid[None, None, :],
        raw_scale * (softmax_scale * _LOG2_E),
        0.0,
    )
    query_codes = _round_symmetric_int8(rotated / raw_scale[..., None]).contiguous()
    return query_codes, stored_scale.contiguous(), query_summary.contiguous()


def reference_project_key(  # noqa: PLR0913
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    weight_qdata: torch.Tensor,
    weight_scale: torch.Tensor,
    norm_weight: torch.Tensor | None,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    *,
    head_dim: int,
    norm_epsilon: float | None,
    routing_mode: int,
    block_lengths: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    emit_summaries: bool = True,
) -> KeyOutput:
    """Portable FP32 reference for sparse ConvRot INT8 tile-centered key projection."""
    batch = input_qdata.shape[0]
    heads = weight_qdata.shape[0] // head_dim
    projected = _reference_convrot_linear(
        input_qdata,
        input_scale,
        weight_qdata,
        weight_scale,
        bias,
        compute_dtype=torch.float32,
    )
    transformed = _reference_qk_rmsnorm_rope(
        projected,
        norm_weight,
        cos,
        sin,
        heads=heads,
        head_dim=head_dim,
        norm_epsilon=norm_epsilon,
    )
    blocks, valid = _padded_blocks_and_mask(transformed, block_lengths=block_lengths)
    valid_4d = valid[None, None, :, :, None]
    masked_blocks = blocks.masked_fill(~valid_4d, 0.0)
    if emit_summaries:
        if routing_mode == MEAN_ROUTING:
            counts = valid.sum(dim=1).float()
            key_summary = masked_blocks.sum(dim=3) / counts[None, None, :, None]
            key_aux = key_summary.new_empty((batch, heads, 0, head_dim))
        else:
            key_summary = blocks.masked_fill(~valid_4d, -torch.inf).amax(dim=3)
            key_aux = blocks.masked_fill(~valid_4d, torch.inf).amin(dim=3)
    else:
        key_summary = transformed.new_empty((0,), dtype=torch.float32)
        key_aux = transformed.new_empty((0,), dtype=torch.float32)

    rotated = rotate_signed_hadamard_heads(masked_blocks)
    lengths = valid.sum(dim=1).clamp(min=1).float()
    center = (rotated * valid_4d).sum(dim=3) / lengths[None, None, :, None]

    centered = (rotated - center[:, :, :, None, :]).masked_fill(~valid_4d, 0.0)
    key_scale = centered.abs().amax(dim=-1) / _INT8_MAX + _SCALE_EPS
    key_codes = _round_symmetric_int8(centered / key_scale[..., None]).flatten(2, 3).contiguous()
    key_scale_flat = key_scale.flatten(2, 3).contiguous()

    center_scale_0 = center.abs().amax(dim=-1) / _INT8_MAX + _SCALE_EPS
    center_0 = _round_symmetric_int8(center / center_scale_0[..., None])
    residual = center - center_0.float() * center_scale_0[..., None]
    center_scale_1 = residual.abs().amax(dim=-1) / _INT8_MAX + _SCALE_EPS
    center_1 = _round_symmetric_int8(residual / center_scale_1[..., None])
    key_center = torch.stack((center_0, center_1), dim=-2).contiguous()
    key_center_scale = torch.stack((center_scale_0, center_scale_1), dim=-1).contiguous()
    return (
        key_codes,
        key_scale_flat,
        key_center,
        key_center_scale,
        key_summary.contiguous(),
        key_aux.contiguous(),
    )


def reference_project_value(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    weight_qdata: torch.Tensor,
    weight_scale: torch.Tensor,
    *,
    head_dim: int,
    packed_amd: bool = False,
    block_lengths: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
) -> ValueOutput:
    """Portable FP32 reference for sparse ConvRot INT8 tile-centered value projection."""
    batch, sequence_length, _ = input_qdata.shape
    heads = weight_qdata.shape[0] // head_dim
    projected = _reference_convrot_linear(
        input_qdata,
        input_scale,
        weight_qdata,
        weight_scale,
        bias,
        compute_dtype=torch.float32,
    )
    values = projected.view(batch, sequence_length, heads, head_dim).transpose(1, 2).contiguous()
    blocks, valid = _padded_blocks_and_mask(values, block_lengths=block_lengths)
    valid_4d = valid[None, None, :, :, None]
    lengths = valid.sum(dim=1).clamp(min=1).float()
    value_mean = ((blocks * valid_4d).sum(dim=3) / lengths[None, None, :, None]).to(torch.bfloat16)
    centered = (blocks - value_mean.float()[:, :, :, None, :]) * valid_4d
    value_scale = torch.maximum(
        centered.abs().amax(dim=-1) / _INT8_MAX + _SCALE_EPS,
        value_mean.float().abs().amax(dim=-1)[..., None] * _VALUE_MEAN_SCALE_FLOOR,
    )
    quantized = _round_symmetric_int8(centered / value_scale[..., None]).flatten(2, 3)
    packed = pack_value_storage(quantized, packed_amd=packed_amd)
    return (
        packed,
        (value_scale * _P_UINT8_RANGE).flatten(2, 3).contiguous(),
        value_mean.contiguous(),
    )


__all__ = [
    "pack_value_storage",
    "reconstruct_key_center",
    "reference_project_key",
    "reference_project_query",
    "reference_project_value",
]
