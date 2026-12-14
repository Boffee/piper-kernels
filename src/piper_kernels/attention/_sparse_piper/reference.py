"""Portable references for Sparse Piper Attention."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from piper_kernels.attention._kernels.qk_quantization.int8.sage.reference import (
    quantize_tile_centered_query_key,
)
from piper_kernels.attention._kernels.sparse_piper.layout import TILE_ROWS as _BLOCK_ROWS
from piper_kernels.attention._validation import fold_attention_sink

from . import dispatch as _dispatch
from ._budget import (
    _normalize_head_keep_ratios,
    _normalize_ratio_profile,
    _resolve_route_layout,
)
from ._routing import PackedRoutes, packed_routes_from_sequences
from .contracts import PreparedBoundOperands, routing_mode_from_name
from .validation import (
    build_portable_force_block_bitmask,
    normalize_per_query_routes,
    valid_block_rows,
    validate_force_blocks,
)

_RECURRENCE_ROWS = 128
_P_UINT8_RANGE = 255.0
_V_INT8_RANGE = 127.0
_SCALE_EPSILON = 1e-7
_VALUE_MEAN_SCALE_FLOOR = 2.0**-80


def _active_indices(  # noqa: PLR0913
    routes: PackedRoutes | None,
    *,
    per_query_routes: tuple[torch.Tensor, torch.Tensor] | None = None,
    batch: int,
    head: int,
    heads: int,
    query_block: int,
    sparse_key_blocks: int,
    sequence_length: int,
    route_head_offsets: list[int] | None,
    block_lengths: torch.Tensor | None,
    use_sparse_routes: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    if per_query_routes is not None:
        indices_4d, counts_3d = per_query_routes
        device = indices_4d.device
        b_idx = 0 if indices_4d.shape[0] == 1 else batch
        h_route = indices_4d.shape[1]
        h_idx = 0 if h_route == 1 else head // (heads // h_route)
        count = int(counts_3d[b_idx, h_idx, query_block].item())
        selected_blocks = (
            indices_4d[b_idx, h_idx, query_block, :count].long()
            if use_sparse_routes
            else torch.arange(sparse_key_blocks, device=device)
        )
    else:
        assert routes is not None
        assert route_head_offsets is not None
        device = routes.indices.device
        route_start, route_stop = route_head_offsets[head : head + 2]
        selected_blocks = (
            routes.indices[
                batch,
                query_block,
                route_start:route_stop,
            ].long()
            if use_sparse_routes and routes.indices.shape[-1] != 0
            else torch.arange(sparse_key_blocks, device=device)
        )
    row_offsets = torch.arange(_BLOCK_ROWS, device=device)
    sparse_rows = (selected_blocks[:, None] * _BLOCK_ROWS + row_offsets).flatten()
    sparse_key_rows = sparse_key_blocks * _BLOCK_ROWS
    suffix_rows = torch.arange(
        sparse_key_rows,
        sequence_length,
        device=device,
    )
    key_indices = torch.cat((sparse_rows, suffix_rows))

    suffix_tiles = torch.arange(
        sparse_key_blocks,
        (sequence_length + _BLOCK_ROWS - 1) // _BLOCK_ROWS,
        device=device,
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


def _normalize_reference_per_query_routes(
    query: torch.Tensor,
    force_block_indices: torch.Tensor | None,
    force_block_counts: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    validate_force_blocks(
        force_block_indices,
        force_block_counts,
        query_blocks=(query.shape[2] + _BLOCK_ROWS - 1) // _BLOCK_ROWS,
        device=query.device,
        batch=query.shape[0],
        heads=query.shape[1],
        allow_per_query_routes=True,
        required=True,
    )
    assert force_block_indices is not None
    assert force_block_counts is not None
    return normalize_per_query_routes(force_block_indices, force_block_counts)


def _empty_block_output(
    rows: int,
    head_dim: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
    sink: torch.Tensor | None,
) -> torch.Tensor:
    block_output = torch.zeros((rows, head_dim), device=device, dtype=torch.float32)
    if sink is not None:
        lse_kv = torch.full((rows,), -float("inf"), device=device, dtype=torch.float32)
        block_output, _ = fold_attention_sink(block_output, lse_kv, sink)
    return block_output.to(dtype)


def _resolve_reference_routes(
    query: torch.Tensor,
    key: torch.Tensor,
    routes: PackedRoutes | None,
    *,
    sparse_key_blocks: int,
    head_keep_ratios: float | Sequence[float] | None,
    routing: str,
    block_lengths: torch.Tensor | None,
    force_block_indices: torch.Tensor | None = None,
    force_block_counts: torch.Tensor | None = None,
) -> tuple[PackedRoutes | None, tuple[torch.Tensor, torch.Tensor] | None]:
    if routes is not None:
        return routes, None
    if head_keep_ratios is None:
        if force_block_indices is not None or force_block_counts is not None:
            return None, _normalize_reference_per_query_routes(
                query, force_block_indices, force_block_counts
            )
        raise ValueError("either routes, head_keep_ratios, or force_block_indices must be provided")
    profile = _normalize_ratio_profile(head_keep_ratios)
    if profile.is_zero:
        return None, _normalize_reference_per_query_routes(
            query, force_block_indices, force_block_counts
        )
    validate_force_blocks(
        force_block_indices,
        force_block_counts,
        query_blocks=(query.shape[2] + _BLOCK_ROWS - 1) // _BLOCK_ROWS,
        device=query.device,
        batch=query.shape[0],
        heads=query.shape[1],
    )
    layout = _resolve_route_layout(
        profile.expand_units(query.shape[1]),
        sparse_key_blocks,
        query.device,
    )
    force_block_mask = (
        None
        if force_block_indices is None
        or force_block_counts is None
        or layout.keeps_all_blocks(sparse_key_blocks)
        else build_portable_force_block_bitmask(
            force_block_indices,
            force_block_counts,
            sparse_key_blocks,
        )
    )
    return (
        packed_routes_from_sequences(
            query,
            key[:, :, : sparse_key_blocks * _BLOCK_ROWS],
            layout,
            routing_mode_from_name(routing),
            block_lengths,
            force_block_mask=force_block_mask,
        ),
        None,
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
    head_keep_ratios: float | Sequence[float] | None = None,
    routing: str = "minmax",
    force_block_indices: torch.Tensor | None = None,
    force_block_counts: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
) -> torch.Tensor:
    """Evaluate the selected quantized Sparse Piper algorithm in PyTorch.

    Expects token-major ``[batch, sequence, heads, head_dim]`` Q/K/V tensors and
    returns contiguous token-major ``[batch, sequence, heads, head_dim]`` output.
    This matches the native algorithmic contract: grouped INT8 Q/K centered per
    K64 tile with 2-term INT8 rotated midpoints, V64 tile-centered and tile-scaled
    INT8 V with BF16 tile means, paired K128 recurrence, UINT8 probabilities,
    and a pre-rounding FP32 denominator. It is a correctness reference, not a
    fast fallback.
    """
    query_head_major = query.transpose(1, 2)
    key_head_major = key.transpose(1, 2)
    value_head_major = value.transpose(1, 2)
    resolved_routes, per_query_routes = _resolve_reference_routes(
        query_head_major,
        key_head_major,
        routes,
        sparse_key_blocks=sparse_key_blocks,
        head_keep_ratios=head_keep_ratios,
        routing=routing,
        block_lengths=block_lengths,
        force_block_indices=force_block_indices,
        force_block_counts=force_block_counts,
    )
    resolved_scale = query.shape[-1] ** -0.5 if scale is None else scale
    batch, heads, sequence, head_dim = query_head_major.shape
    kv_heads = key_head_major.shape[1]
    query_blocks = (sequence + _BLOCK_ROWS - 1) // _BLOCK_ROWS

    if block_lengths is not None:
        valid_rows = valid_block_rows(block_lengths).reshape(-1)
        valid_rows = valid_rows[None, None, :, None]
        query_head_major = torch.where(valid_rows, query_head_major, 0)
        key_head_major = torch.where(valid_rows, key_head_major, 0)
        value_head_major = torch.where(valid_rows, value_head_major, 0)

    value_float = value_head_major.float()
    tile_count = (sequence + _BLOCK_ROWS - 1) // _BLOCK_ROWS
    storage_length = tile_count * _BLOCK_ROWS
    padded_value = value_float.new_zeros((batch, kv_heads, storage_length, head_dim))
    padded_value[:, :, :sequence] = value_float
    grouped_value = padded_value.reshape(batch, kv_heads, tile_count, _BLOCK_ROWS, head_dim)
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
    output = torch.empty(query.shape, dtype=query.dtype, device=query.device)
    output_head_major = output.transpose(1, 2)
    route_head_offsets = (
        None
        if resolved_routes is None
        else resolved_routes.route_head_offsets.detach().cpu().tolist()
    )

    for batch_index in range(batch):
        for head in range(heads):
            kv_head = head // (heads // kv_heads)
            for query_block in range(query_blocks):
                key_indices, tile_indices, valid_keys = _active_indices(
                    resolved_routes,
                    per_query_routes=per_query_routes,
                    batch=batch_index,
                    head=head,
                    heads=heads,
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
                if key_indices.numel() == 0:
                    output_head_major[batch_index, head, query_start:query_stop] = (
                        _empty_block_output(
                            query_stop - query_start,
                            head_dim,
                            device=query.device,
                            dtype=query.dtype,
                            sink=None if sinks is None else sinks[head],
                        )
                    )
                    continue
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
                output_head_major[batch_index, head, query_start:query_stop] = block_output.to(
                    query.dtype
                )

    return output


def reference_exact_sparse_attention(  # noqa: PLR0913
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    routes: PackedRoutes | None = None,
    *,
    sparse_key_blocks: int,
    scale: float,
    block_lengths: torch.Tensor | None = None,
    sparse_query_blocks: int | None = None,
    force_block_indices: torch.Tensor | None = None,
    force_block_counts: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply the same routes with exact BF16 inputs and FP32 attention math."""
    query_bhsd = query.transpose(1, 2)
    key_bhsd = key.transpose(1, 2)
    value_bhsd = value.transpose(1, 2)
    batch, heads, sequence, head_dim = query_bhsd.shape
    query_blocks = (sequence + _BLOCK_ROWS - 1) // _BLOCK_ROWS
    per_query_routes = (
        _normalize_reference_per_query_routes(query_bhsd, force_block_indices, force_block_counts)
        if routes is None
        else None
    )
    output = torch.empty(query.shape, dtype=query.dtype, device=query.device)
    output_bhsd = output.transpose(1, 2)
    route_head_offsets = (
        None if routes is None else routes.route_head_offsets.detach().cpu().tolist()
    )

    for batch_index in range(batch):
        for head in range(heads):
            kv_head = head // (heads // key_bhsd.shape[1])
            for query_block in range(query_blocks):
                key_indices, _tile_indices, valid_keys = _active_indices(
                    routes,
                    per_query_routes=per_query_routes,
                    batch=batch_index,
                    head=head,
                    heads=heads,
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
                if key_indices.numel() == 0:
                    output_bhsd[batch_index, head, query_start:query_stop] = _empty_block_output(
                        query_stop - query_start,
                        head_dim,
                        device=query.device,
                        dtype=value.dtype,
                        sink=None if sinks is None else sinks[head],
                    )
                    continue
                block_query = query_bhsd[batch_index, head, query_start:query_stop].float()
                selected_key = key_bhsd[batch_index, kv_head, key_indices].float()
                selected_value = value_bhsd[batch_index, kv_head, key_indices].float()
                scores = block_query @ selected_key.mT * scale
                if valid_keys is not None:
                    scores = scores.masked_fill(~valid_keys[None, :], -float("inf"))
                probability = torch.softmax(scores, dim=-1)
                block_output = probability @ selected_value
                if sinks is not None:
                    lse_kv = torch.logsumexp(scores, dim=-1)
                    block_output, _ = fold_attention_sink(block_output, lse_kv, sinks[head])
                output_bhsd[batch_index, head, query_start:query_stop] = block_output.to(
                    value.dtype
                )
    return output


def prepare_reference_sparse_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    head_keep_ratios: float | Sequence[float],
    sparse_key_blocks: int,
    scale: float,
    routing: str = "minmax",
) -> tuple[PreparedBoundOperands, PackedRoutes]:
    """Prepare native quantized operands and routes for bounded-memory reference checks."""
    backend = _dispatch.require_attention_backend(query)
    layout = _resolve_route_layout(
        _normalize_head_keep_ratios(head_keep_ratios),
        sparse_key_blocks,
        query.device,
    )
    routes = packed_routes_from_sequences(
        query,
        key[:, :, : sparse_key_blocks * _BLOCK_ROWS],
        layout,
        routing_mode_from_name(routing),
        skip_dense_routing=_dispatch.skip_dense_routing_for(query, backend=backend),
    )
    prepared = backend.prepare(
        query,
        scale,
        sparse_key_blocks=sparse_key_blocks,
        combined_key=key,
        combined_value=value,
    ).with_routes(
        routes.indices,
        routes.head_keep_blocks,
        routes.route_head_offsets,
        bind=backend.bind_context,
    )
    return prepared, routes


def mean_pool_block_values(
    value: torch.Tensor,
    block_lengths: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reference K64 block mean pooling on ``[B, H, S, D]`` returning ``[B, H, blocks, D]`` FP32."""
    sequence_length = value.shape[2]
    if block_lengths is not None:
        block_count = block_lengths.numel()
        blocks = value.unflatten(2, (block_count, _BLOCK_ROWS))
        valid = (
            torch.arange(_BLOCK_ROWS, device=block_lengths.device)[None, :]
            < (block_lengths[:, None])
        )
        masked = torch.where(valid.reshape(1, 1, block_count, _BLOCK_ROWS, 1), blocks, 0)
        pooled = masked.sum(dim=3, dtype=torch.float32) / block_lengths.reshape(
            1, 1, block_count, 1
        )
        return pooled.contiguous()
    full_rows = (sequence_length // _BLOCK_ROWS) * _BLOCK_ROWS
    parts: list[torch.Tensor] = []
    if full_rows:
        parts.append(
            value[:, :, :full_rows]
            .unflatten(2, (full_rows // _BLOCK_ROWS, _BLOCK_ROWS))
            .sum(dim=3, dtype=torch.float32)
            / _BLOCK_ROWS
        )
    if full_rows != sequence_length:
        parts.append(value[:, :, full_rows:].mean(dim=2, keepdim=True, dtype=torch.float32))
    pooled = parts[0] if len(parts) == 1 else torch.cat(parts, dim=2)
    return pooled.contiguous()


def coarse_attention(block_scores: torch.Tensor, pooled_value: torch.Tensor) -> torch.Tensor:
    """Reference dense FP32 attention over coarse block scores and pooled values."""
    value = pooled_value
    if block_scores.shape[1] != value.shape[1]:
        value = value.repeat_interleave(block_scores.shape[1] // value.shape[1], dim=1)
    return torch.matmul(torch.softmax(block_scores, dim=-1), value)


def apply_coarse_attention_residual(
    coarse_output: torch.Tensor,
    coarse_gate: torch.Tensor,
) -> torch.Tensor:
    """Expand Q64 coarse block outputs to tokens and apply the head-major gate."""
    expanded = coarse_output.repeat_interleave(_BLOCK_ROWS, dim=2)[:, :, : coarse_gate.shape[2]]
    return (coarse_gate.float() * expanded).to(coarse_gate.dtype).contiguous()


def coarse_attention_residual(
    block_scores: torch.Tensor,
    pooled_value: torch.Tensor,
    coarse_gate: torch.Tensor,
) -> torch.Tensor:
    """Reference gated coarse-attention residual."""
    return apply_coarse_attention_residual(
        coarse_attention(block_scores, pooled_value),
        coarse_gate,
    )


__all__ = [
    "apply_coarse_attention_residual",
    "coarse_attention",
    "coarse_attention_residual",
    "mean_pool_block_values",
    "prepare_reference_sparse_attention",
    "reference_exact_sparse_attention",
    "reference_sparse_piper_attention",
]
