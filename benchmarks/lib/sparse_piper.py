"""Bounded-memory reference checks for sparse Piper attention."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

import torch

from piper_kernels.attention.kernels.qk_quantization.int8.sage.reference import (
    quantize_tile_centered_query_key,
)
from piper_kernels.attention.kernels.sparse_piper.layout import ValueFormat


class _PreparedQuery(Protocol):
    @property
    def data(self) -> torch.Tensor: ...
    @property
    def scale(self) -> torch.Tensor: ...
    @property
    def routes(self) -> torch.Tensor: ...
    @property
    def global_block_offset(self) -> int: ...


class _PreparedContext(Protocol):
    @property
    def key(self) -> torch.Tensor: ...
    @property
    def value(self) -> torch.Tensor: ...
    @property
    def value_format(self) -> ValueFormat: ...
    @property
    def key_scale(self) -> torch.Tensor: ...
    @property
    def key_center(self) -> torch.Tensor: ...
    @property
    def key_center_scale(self) -> torch.Tensor: ...
    @property
    def value_scale_multiplier(self) -> torch.Tensor: ...
    @property
    def value_mean(self) -> torch.Tensor: ...
    @property
    def route_head_offsets(self) -> torch.Tensor: ...
    @property
    def routes_per_query(self) -> int: ...
    @property
    def block_lengths(self) -> torch.Tensor | None: ...
    @property
    def sparse_key_blocks(self) -> int: ...
    @property
    def sparse_query_blocks(self) -> int | None: ...
    @property
    def logical_sequence_length(self) -> int: ...


class _PreparedSparseAttention(Protocol):
    @property
    def query(self) -> _PreparedQuery: ...
    @property
    def context(self) -> _PreparedContext: ...


def reference_value_storage(value: torch.Tensor, value_format: ValueFormat) -> torch.Tensor:
    """Encode canonical [B,H,D,S] codes for reference fixtures, outside measured paths."""
    if value_format is ValueFormat.TRANSPOSED:
        return value
    batch, heads, head_dim, sequence = value.shape
    return (
        value.reshape(batch, heads, head_dim, sequence // 64, 2, 2, 2, 8)
        .transpose(-3, -2)
        .reshape(batch, heads, head_dim, sequence // 64, 64)
        .permute(0, 1, 3, 2, 4)
        .contiguous()
    )


def _selected_tiles_and_validity(
    prepared: _PreparedSparseAttention,
    batch: int,
    head: int,
    query_block: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Resolve one query block's paired block indices and valid-token mask."""
    query, context = prepared.query, prepared.context
    device = query.data.device
    global_block = query.global_block_offset + query_block
    stored_blocks = context.key.shape[2] // 64
    use_routes = context.sparse_query_blocks is None or global_block < context.sparse_query_blocks
    if use_routes and context.routes_per_query != 0:
        start, stop = context.route_head_offsets[head : head + 2].tolist()
        tiles = query.routes[batch, query_block, start:stop].long()
    else:
        tiles = torch.arange(context.sparse_key_blocks, device=device)
    tiles = torch.cat(
        (tiles, torch.arange(context.sparse_key_blocks, stored_blocks, device=device))
    )
    tile_count = tiles.numel()
    if tile_count % 2:
        tiles = torch.cat((tiles, tiles[-1:]))
    offsets = torch.arange(64, device=device)
    indices = (tiles[:, None] * 64 + offsets).flatten()
    if context.block_lengths is None:
        valid = indices < context.logical_sequence_length
        rows = min(64, context.logical_sequence_length - global_block * 64)
    else:
        valid = (offsets < context.block_lengths[tiles, None]).flatten()
        rows = 64
    valid &= torch.arange(indices.numel(), device=device) < tile_count * 64
    return tiles, indices, valid, rows


@dataclass(frozen=True, slots=True)
class _PairedAttentionOperands:
    """Quantized operands for one paired K128 FP64 reference block."""

    q: torch.Tensor
    q_scale: torch.Tensor
    k: torch.Tensor
    k_scale: torch.Tensor
    key_center: torch.Tensor
    key_center_scale: torch.Tensor
    values: torch.Tensor
    multiplier: torch.Tensor
    tile_means: torch.Tensor
    valid: torch.Tensor
    pairs: int


def _paired_fp64_attention(
    operands: _PairedAttentionOperands,
    *,
    output_dtype: torch.dtype,
) -> torch.Tensor:
    """Evaluate paired K128 quantized attention in FP64 with global normalization."""
    rows = operands.q.shape[0]
    q_fp64 = operands.q.double()
    q_scale_fp64 = operands.q_scale[:rows].double()
    rotated_center = (
        operands.key_center[:, 0].double() * operands.key_center_scale[:, 0, None].double()
        + operands.key_center[:, 1].double() * operands.key_center_scale[:, 1, None].double()
    )
    k_bias = ((q_fp64 @ rotated_center.T) * q_scale_fp64[:, None]).repeat_interleave(64, dim=-1)
    scores = (q_fp64 @ operands.k.double().T) * q_scale_fp64[:, None] * operands.k_scale.double()[
        None, :
    ] + k_bias
    scores = (
        scores.masked_fill(~operands.valid[None, :], -torch.inf)
        .reshape(rows, operands.pairs, 128)
        .transpose(0, 1)
    )
    multipliers = operands.multiplier.double().reshape(operands.pairs, 1, 128)
    pair_max = (scores + torch.log2(multipliers / 255)).amax(dim=-1)
    probabilities = torch.exp2(scores - pair_max[:, :, None])
    codes = (probabilities * multipliers + 0.5).floor().clamp(0, 255)
    products = torch.bmm(codes, operands.values.double())
    weights = torch.exp2(pair_max - pair_max.amax(dim=0))
    tile_masses = (
        probabilities.reshape(operands.pairs, rows, 2, 64).sum(dim=-1) * weights[:, :, None] * 255.0
    )
    numerator = (products * weights[:, :, None]).sum(dim=0) + (
        tile_masses.transpose(0, 1).reshape(rows, operands.pairs * 2)
        @ operands.tile_means.double().reshape(operands.pairs * 2, -1)
    )
    denominator = (probabilities.sum(dim=-1) * weights).sum(dim=0)
    output = numerator / (denominator.clamp_min(1e-30)[:, None] * 255)
    return output.to(output_dtype)


def reference_sampled_sparse_query(
    query_block: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    selected_tiles: torch.Tensor,
    *,
    scale: float,
    output_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Quantize only selected tiles and evaluate one sparse query block in FP64."""
    device = query_block.device
    sequence, head_dim = key.shape
    tile_count = selected_tiles.numel()
    offsets = torch.arange(64, device=device)
    raw_indices = (selected_tiles[:, None] * 64 + offsets).flatten()
    valid_real = raw_indices < sequence
    safe_indices = raw_indices.clamp_max(sequence - 1)
    k_gathered = torch.where(valid_real[:, None], key.index_select(0, safe_indices), 0)
    v_gathered = torch.where(valid_real[:, None], value.index_select(0, safe_indices), 0)
    valid_tiles = valid_real.reshape(tile_count, 64)

    q_int8, k_int8, q_scale, k_scale, k_center, k_center_scale = quantize_tile_centered_query_key(
        query_block[None, None],
        k_gathered[None, None],
        tile_rows=64,
        granularity="per_warp",
        valid_key_rows=valid_tiles,
    )

    v_tiles = v_gathered.float().reshape(tile_count, 64, head_dim)
    valid_count = valid_tiles.sum(dim=1, keepdim=True).clamp_min(1.0)
    v_mean = (v_tiles.sum(dim=1) / valid_count).bfloat16()
    v_centered = torch.where(valid_tiles[:, :, None], v_tiles - v_mean.float()[:, None, :], 0.0)
    v_scale = torch.maximum(
        v_centered.abs().amax(dim=(1, 2)) / 127.0 + 1e-7,
        v_mean.float().abs().amax(dim=-1) * 2.0**-80,
    )
    v_int8 = (v_centered / v_scale[:, None, None]).round().clamp(-127, 127).to(torch.int8)
    v_multiplier = (v_scale * 255.0).repeat_interleave(64)

    k_data = k_int8[0, 0]
    k_scale_data = k_scale[0, 0]
    k_center_data = k_center[0, 0]
    k_center_scale_data = k_center_scale[0, 0]
    v_data = v_int8
    v_mean_data = v_mean
    valid = valid_real
    if tile_count % 2:
        k_data = torch.cat((k_data, k_data.new_zeros((64, head_dim))))
        k_scale_data = torch.cat((k_scale_data, k_scale_data.new_zeros((64,))))
        k_center_data = torch.cat((k_center_data, k_center_data.new_zeros((1, 2, head_dim))))
        k_center_scale_data = torch.cat(
            (k_center_scale_data, k_center_scale_data.new_zeros((1, 2)))
        )
        v_data = torch.cat((v_data, v_data.new_zeros((1, 64, head_dim))))
        v_multiplier = torch.cat((v_multiplier, torch.full((64,), 255.0, device=device)))
        v_mean_data = torch.cat((v_mean_data, v_mean_data.new_zeros((1, head_dim))))
        valid = torch.cat((valid, torch.zeros(64, dtype=torch.bool, device=device)))
    pairs = (tile_count + tile_count % 2) // 2

    return _paired_fp64_attention(
        _PairedAttentionOperands(
            q=q_int8[0, 0],
            q_scale=q_scale[0, 0].double() * (scale * math.log2(math.e)),
            k=k_data,
            k_scale=k_scale_data,
            key_center=k_center_data,
            key_center_scale=k_center_scale_data,
            values=v_data.reshape(pairs, 128, head_dim),
            multiplier=v_multiplier,
            tile_means=v_mean_data.reshape(pairs, 2, head_dim),
            valid=valid,
            pairs=pairs,
        ),
        output_dtype=output_dtype,
    )


def reference_prepared_query(
    prepared: _PreparedSparseAttention,
    batch: int,
    head: int,
    query_block: int,
    *,
    output_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Independent FP64 paired attention for one query block and one head.

    Quantized operands are shared with the kernel, but matrix products and
    probability quantization use PyTorch FP64. Pair results are combined with
    a single global normalization, not the kernel's online FP32 recurrence.
    Memory scales with one selected sequence, never the full attention matrix.
    """
    query, context = prepared.query, prepared.context
    kv_head = head // (query.data.shape[1] // context.key.shape[1])
    tiles, indices, valid, rows = _selected_tiles_and_validity(prepared, batch, head, query_block)
    pairs = tiles.numel() // 2
    q = query.data[batch, head, query_block * 64 : query_block * 64 + rows]
    q_scale = query.scale[batch, head, query_block * 2 : query_block * 2 + 2].repeat_interleave(32)
    k = context.key[batch, kv_head].index_select(0, indices)
    k_scale = context.key_scale[batch, kv_head, tiles].repeat_interleave(64)
    key_center = context.key_center[batch, kv_head, tiles]
    key_center_scale = context.key_center_scale[batch, kv_head, tiles]
    multiplier = context.value_scale_multiplier[batch, kv_head, tiles, 0].repeat_interleave(64)
    if context.value_format is ValueFormat.AMD_WMMA:
        # Decode with a reshape/transpose of token bit axes, independently of
        # the producer's address arithmetic. Gather first to bound memory.
        selected = context.value[batch, kv_head].index_select(0, tiles)
        values = selected.reshape(-1, query.data.shape[-1], 2, 2, 2, 8)
        values = values.transpose(-3, -2).reshape(-1, query.data.shape[-1], 64)
        values = values.transpose(1, 2)
    else:
        values = context.value[batch, kv_head].index_select(1, indices).T
    return _paired_fp64_attention(
        _PairedAttentionOperands(
            q=q,
            q_scale=q_scale,
            k=k,
            k_scale=k_scale,
            key_center=key_center,
            key_center_scale=key_center_scale,
            values=values.reshape(pairs, 128, query.data.shape[-1]),
            multiplier=multiplier,
            tile_means=context.value_mean[batch, kv_head, tiles].reshape(pairs, 2, -1),
            valid=valid,
            pairs=pairs,
        ),
        output_dtype=output_dtype,
    )
