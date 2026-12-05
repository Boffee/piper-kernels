"""Portable references for Sparse Piper Attention."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from piper_kernels.attention._kernels.qk_quantization.int8.sage.reference import (
    quantize_tile_centered_query_key,
)
from piper_kernels.attention._kernels.sparse_piper.layout import TILE_ROWS as _BLOCK_ROWS
from piper_kernels.attention._validation import fold_attention_sink

from ._budget import _normalize_head_keep_ratios, _resolve_route_layout
from ._contracts import routing_mode_from_name, valid_block_rows
from ._routing import PackedRoutes, packed_routes_from_sequences

_RECURRENCE_ROWS = 128
_P_UINT8_RANGE = 255.0
_V_INT8_RANGE = 127.0
_SCALE_EPSILON = 1e-7
_VALUE_MEAN_SCALE_FLOOR = 2.0**-80


def _active_indices(
    routes: PackedRoutes,
    *,
    batch: int,
    head: int,
    query_block: int,
    sparse_key_blocks: int,
    sequence_length: int,
    route_head_offsets: list[int],
    block_lengths: torch.Tensor | None,
    use_sparse_routes: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    route_start, route_stop = route_head_offsets[head : head + 2]
    selected_blocks = (
        routes.indices[
            batch,
            query_block,
            route_start:route_stop,
        ].long()
        if use_sparse_routes and routes.indices.shape[-1] != 0
        else torch.arange(sparse_key_blocks, device=routes.indices.device)
    )
    row_offsets = torch.arange(_BLOCK_ROWS, device=routes.indices.device)
    sparse_rows = (selected_blocks[:, None] * _BLOCK_ROWS + row_offsets).flatten()
    sparse_key_rows = sparse_key_blocks * _BLOCK_ROWS
    suffix_rows = torch.arange(
        sparse_key_rows,
        sequence_length,
        device=routes.indices.device,
    )
    key_indices = torch.cat((sparse_rows, suffix_rows))

    suffix_tiles = torch.arange(
        sparse_key_blocks,
        (sequence_length + _BLOCK_ROWS - 1) // _BLOCK_ROWS,
        device=routes.indices.device,
    )
    tile_indices = torch.cat((selected_blocks, suffix_tiles))
    valid_keys = (
        None
        if block_lengths is None
        else valid_block_rows(block_lengths.index_select(0, tile_indices)).flatten()
    )
    return key_indices, tile_indices, valid_keys


def _resolve_valid_tile_rows(
    sequence_length: int,
    tile_count: int,
    block_lengths: torch.Tensor | None,
    device: torch.device,
) -> torch.Tensor:
    if block_lengths is not None:
        return valid_block_rows(block_lengths)
    storage_length = tile_count * _BLOCK_ROWS
    return (torch.arange(storage_length, device=device) < sequence_length).reshape(
        tile_count, _BLOCK_ROWS
    )


def _quantize_value_per_tile(
    value_centered: torch.Tensor,
    value_mean: torch.Tensor,
    valid_rows: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize centered V with one scalar scale per logical K64 tile."""
    batch, heads, key_length, head_dim = value_centered.shape
    tile_count, _ = valid_rows.shape
    storage_length = tile_count * _BLOCK_ROWS
    padded = value_centered.new_zeros((batch, heads, storage_length, head_dim))
    padded[:, :, :key_length] = value_centered
    grouped = padded.reshape(batch, heads, tile_count, _BLOCK_ROWS, head_dim)
    grouped = torch.where(valid_rows[None, None, :, :, None], grouped, 0)
    scale = torch.maximum(
        grouped.abs().amax(dim=(3, 4)) / _V_INT8_RANGE + _SCALE_EPSILON,
        value_mean.float().abs().amax(dim=-1) * _VALUE_MEAN_SCALE_FLOOR,
    )
    quantized = (
        (grouped / scale[..., None, None])
        .round()
        .clamp(-_V_INT8_RANGE, _V_INT8_RANGE)
        .to(torch.int8)
    )
    return quantized.flatten(2, 3)[:, :, :key_length], scale


def _quantize_query_key(
    query: torch.Tensor,
    key: torch.Tensor,
    valid_key_rows: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Match the native per-Q32 and per-K64 tile-centered grouped quantization."""
    return quantize_tile_centered_query_key(
        query,
        key,
        tile_rows=_BLOCK_ROWS,
        granularity="per_warp",
        valid_key_rows=valid_key_rows,
    )


def _resolve_reference_routes(
    query: torch.Tensor,
    key: torch.Tensor,
    routes: PackedRoutes | None,
    *,
    sparse_key_blocks: int,
    head_keep_ratios: Sequence[float] | None,
    routing: str,
    block_lengths: torch.Tensor | None,
) -> PackedRoutes:
    if routes is not None:
        return routes
    if head_keep_ratios is None:
        raise ValueError("either routes or head_keep_ratios must be provided")
    layout = _resolve_route_layout(
        _normalize_head_keep_ratios(head_keep_ratios),
        sparse_key_blocks,
        query.device,
    )
    return packed_routes_from_sequences(
        query.transpose(1, 2),
        key[:, : sparse_key_blocks * _BLOCK_ROWS].transpose(1, 2),
        layout,
        routing_mode_from_name(routing),
        block_lengths,
    )


def reference_sparse_piper_attention(  # noqa: PLR0913, PLR0915
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    routes: PackedRoutes | None = None,
    *,
    sparse_key_blocks: int,
    scale: float | None = None,
    block_lengths: torch.Tensor | None = None,
    sparse_query_blocks: int | None = None,
    head_keep_ratios: Sequence[float] | None = None,
    routing: str = "minmax",
    sinks: torch.Tensor | None = None,
) -> torch.Tensor:
    """Evaluate the selected quantized Sparse Piper algorithm in PyTorch.

    This matches the native algorithmic contract: grouped INT8 Q/K centered per
    K64 tile with 2-term INT8 rotated midpoints, V64 tile-centered and tile-scaled
    INT8 V with BF16 tile means, paired K128 recurrence, UINT8 probabilities,
    and a pre-rounding FP32 denominator. It is a correctness reference, not a
    fast fallback.
    """
    resolved_routes = _resolve_reference_routes(
        query,
        key,
        routes,
        sparse_key_blocks=sparse_key_blocks,
        head_keep_ratios=head_keep_ratios,
        routing=routing,
        block_lengths=block_lengths,
    )
    resolved_scale = query.shape[-1] ** -0.5 if scale is None else scale
    batch, sequence, heads, head_dim = query.shape
    query_blocks = (sequence + _BLOCK_ROWS - 1) // _BLOCK_ROWS
    query_head_major = query.transpose(1, 2)
    key_head_major = key.transpose(1, 2)
    value_head_major = value.transpose(1, 2)

    if block_lengths is not None:
        valid_rows = valid_block_rows(block_lengths).reshape(-1)
        valid_rows = valid_rows[None, None, :, None]
        query_head_major = torch.where(valid_rows, query_head_major, 0)
        key_head_major = torch.where(valid_rows, key_head_major, 0)
        value_head_major = torch.where(valid_rows, value_head_major, 0)

    value_float = value_head_major.float()
    tile_count = (sequence + _BLOCK_ROWS - 1) // _BLOCK_ROWS
    storage_length = tile_count * _BLOCK_ROWS
    padded_value = value_float.new_zeros((batch, key.shape[2], storage_length, head_dim))
    padded_value[:, :, :sequence] = value_float
    grouped_value = padded_value.reshape(batch, key.shape[2], tile_count, _BLOCK_ROWS, head_dim)
    valid_tile_rows = _resolve_valid_tile_rows(sequence, tile_count, block_lengths, query.device)
    masked_value = torch.where(valid_tile_rows[None, None, :, :, None], grouped_value, 0.0)
    valid_count = valid_tile_rows.sum(dim=1, keepdim=True).clamp_min(1.0)
    value_mean = (masked_value.sum(dim=3) / valid_count[None, None, :, :]).bfloat16()
    value_centered = torch.where(
        valid_tile_rows[None, None, :, :, None],
        masked_value - value_mean.float().unsqueeze(3),
        0.0,
    ).flatten(2, 3)[:, :, :sequence]
    query_int8, key_int8, query_scale, key_scale, key_center, key_center_scale = (
        _quantize_query_key(
            query_head_major,
            key_head_major,
            valid_tile_rows,
        )
    )
    value_int8, value_scale = _quantize_value_per_tile(
        value_centered,
        value_mean,
        valid_tile_rows,
    )
    output = torch.empty_like(query_head_major)
    route_head_offsets = resolved_routes.route_head_offsets.detach().cpu().tolist()

    for batch_index in range(batch):
        for head in range(heads):
            kv_head = head // (heads // key.shape[2])
            for query_block in range(query_blocks):
                key_indices, tile_indices, valid_keys = _active_indices(
                    resolved_routes,
                    batch=batch_index,
                    head=head,
                    query_block=query_block,
                    sparse_key_blocks=sparse_key_blocks,
                    sequence_length=sequence,
                    route_head_offsets=route_head_offsets,
                    block_lengths=block_lengths,
                    use_sparse_routes=(
                        sparse_query_blocks is None or query_block < sparse_query_blocks
                    ),
                )
                selected_key = key_int8[batch_index, kv_head].index_select(0, key_indices)
                selected_value = value_int8[batch_index, kv_head].index_select(0, key_indices)
                selected_key_scale = key_scale[batch_index, kv_head].index_select(0, key_indices)
                selected_value_scale = value_scale[batch_index, kv_head].index_select(
                    0,
                    tile_indices,
                )
                selected_key_center = key_center[batch_index, kv_head].index_select(0, tile_indices)
                selected_key_center_scale = key_center_scale[batch_index, kv_head].index_select(
                    0, tile_indices
                )
                selected_value_mean = value_mean[batch_index, kv_head].index_select(0, tile_indices)
                query_start = query_block * _BLOCK_ROWS
                query_stop = min(query_start + _BLOCK_ROWS, sequence)
                block_query = query_int8[batch_index, head, query_start:query_stop]
                block_query_scale = query_scale[batch_index, head, query_start:query_stop]
                numerator = torch.zeros(
                    (query_stop - query_start, head_dim),
                    device=query.device,
                    dtype=torch.float32,
                )
                denominator = torch.zeros(
                    (query_stop - query_start,),
                    device=query.device,
                    dtype=torch.float32,
                )
                running_max = torch.full_like(denominator, -float("inf"))

                for pair_start in range(0, key_indices.numel(), _RECURRENCE_ROWS):
                    pair_stop = min(pair_start + _RECURRENCE_ROWS, key_indices.numel())
                    pair_tile_start = pair_start // _BLOCK_ROWS
                    pair_tile_stop = (pair_stop + _BLOCK_ROWS - 1) // _BLOCK_ROWS
                    pair_centers = selected_key_center[pair_tile_start:pair_tile_stop]
                    pair_center_scales = selected_key_center_scale[pair_tile_start:pair_tile_stop]
                    pair_rotated_centers = (
                        pair_centers[:, 0].float() * pair_center_scales[:, 0, None]
                        + pair_centers[:, 1].float() * pair_center_scales[:, 1, None]
                    )
                    k_bias = (
                        (block_query.float() @ pair_rotated_centers.mT)
                        * block_query_scale[:, None]
                        * resolved_scale
                    ).repeat_interleave(_BLOCK_ROWS, dim=-1)[:, : pair_stop - pair_start]
                    integer_scores = (
                        block_query.float() @ selected_key[pair_start:pair_stop].float().mT
                    )
                    scores = (
                        integer_scores
                        * block_query_scale[:, None]
                        * selected_key_scale[None, pair_start:pair_stop]
                        * resolved_scale
                        + k_bias
                    )
                    if valid_keys is not None:
                        scores = scores.masked_fill(
                            ~valid_keys[pair_start:pair_stop][None, :],
                            -float("inf"),
                        )
                    pair_value_scales = selected_value_scale[pair_tile_start:pair_tile_stop]
                    row_value_scales = pair_value_scales.repeat_interleave(
                        _BLOCK_ROWS,
                    )[: pair_stop - pair_start]
                    shifted_scores = scores + torch.log(row_value_scales[None, :])
                    block_max = shifted_scores.amax(dim=-1)
                    next_max = torch.maximum(running_max, block_max)
                    old_weight = torch.exp(running_max - next_max)
                    current_weight = torch.exp(block_max - next_max)
                    probabilities = torch.exp(scores - block_max[:, None])

                    numerator *= old_weight[:, None]
                    denominator = (
                        denominator * old_weight + probabilities.sum(dim=-1) * current_weight
                    )
                    for tile_start in range(pair_start, pair_stop, _BLOCK_ROWS):
                        tile_stop = min(tile_start + _BLOCK_ROWS, pair_stop)
                        probability_start = tile_start - pair_start
                        probability_stop = tile_stop - pair_start
                        tile_ordinal = tile_start // _BLOCK_ROWS
                        probability_tile = probabilities[:, probability_start:probability_stop]
                        probability_codes = (
                            (probability_tile * selected_value_scale[tile_ordinal] * _P_UINT8_RANGE)
                            .round()
                            .clamp(0, _P_UINT8_RANGE)
                        )
                        partial = probability_codes @ selected_value[tile_start:tile_stop].float()
                        tile_mass = probability_tile.sum(dim=-1)
                        numerator += (
                            partial * current_weight[:, None]
                            + (tile_mass * current_weight * _P_UINT8_RANGE)[:, None]
                            * selected_value_mean[tile_ordinal].float()[None, :]
                        )
                    running_max = next_max

                safe_denom = denominator.clamp_min(1e-30)
                block_output = numerator / (safe_denom[:, None] * _P_UINT8_RANGE)
                if sinks is not None:
                    lse_kv = running_max + torch.log(safe_denom)
                    block_output, _ = fold_attention_sink(block_output, lse_kv, sinks[head])
                output[batch_index, head, query_start:query_stop] = block_output.to(query.dtype)

    return output.transpose(1, 2).contiguous()


def reference_exact_sparse_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    routes: PackedRoutes,
    *,
    sparse_key_blocks: int,
    scale: float,
    block_lengths: torch.Tensor | None = None,
    sparse_query_blocks: int | None = None,
    sinks: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply the same routes with exact BF16 inputs and FP32 attention math."""
    batch, sequence, heads, _head_dim = query.shape
    query_blocks = (sequence + _BLOCK_ROWS - 1) // _BLOCK_ROWS
    output = torch.empty_like(query)
    route_head_offsets = routes.route_head_offsets.detach().cpu().tolist()

    for batch_index in range(batch):
        for head in range(heads):
            kv_head = head // (heads // key.shape[2])
            for query_block in range(query_blocks):
                key_indices, _tile_indices, valid_keys = _active_indices(
                    routes,
                    batch=batch_index,
                    head=head,
                    query_block=query_block,
                    sparse_key_blocks=sparse_key_blocks,
                    sequence_length=sequence,
                    route_head_offsets=route_head_offsets,
                    block_lengths=block_lengths,
                    use_sparse_routes=(
                        sparse_query_blocks is None or query_block < sparse_query_blocks
                    ),
                )
                query_start = query_block * _BLOCK_ROWS
                query_stop = min(query_start + _BLOCK_ROWS, sequence)
                block_query = query[batch_index, query_start:query_stop, head].float()
                selected_key = key[batch_index, key_indices, kv_head].float()
                selected_value = value[batch_index, key_indices, kv_head].float()
                scores = block_query @ selected_key.mT * scale
                if valid_keys is not None:
                    scores = scores.masked_fill(~valid_keys[None, :], -float("inf"))
                probability = torch.softmax(scores, dim=-1)
                block_output = probability @ selected_value
                if sinks is not None:
                    lse_kv = torch.logsumexp(scores, dim=-1)
                    block_output, _ = fold_attention_sink(block_output, lse_kv, sinks[head])
                output[batch_index, query_start:query_stop, head] = block_output.to(value.dtype)
    return output
