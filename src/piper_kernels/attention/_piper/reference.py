"""Portable K64+V64 quantized, exact sparse, coarse, and LSE-merge references for Piper."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from piper_kernels.attention._kernels.qk_quantization.int8.sage.reference import (
    quantize_tile_centered_query_key,
)
from piper_kernels.attention._validation import fold_attention_sink

from . import dispatch as _dispatch
from ._budget import (
    _normalize_head_keep_ratios,
    _normalize_ratio_profile,
    _resolve_route_layout,
)
from ._launch import pytorch_merge_attention_lse as reference_merge_attention_lse
from ._routing import PackedRoutes, packed_routes_from_sequences
from .contracts import TILE_ROWS as _BLOCK_ROWS
from .contracts import PreparedSparseOperands, routing_mode_from_name
from .validation import (
    build_portable_force_block_bitmask,
    normalize_per_query_routes,
    normalize_window_bounds,
    valid_block_rows,
    validate_force_blocks,
)

_P_UINT8_RANGE = 255.0
_V_INT8_RANGE = 127.0
_SCALE_EPSILON = 1e-7
# Keep per-tile mean restoration finite when a constant tile has tiny residual scale.
_VALUE_MEAN_SCALE_FLOOR = 2.0**-80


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


def _quantize_value_per_token(
    value_centered: torch.Tensor,
    value_mean: torch.Tensor,
    valid_rows: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize K64-centered V with one scalar scale per token."""
    batch, heads, key_length, head_dim = value_centered.shape
    tile_count, _ = valid_rows.shape
    storage_length = tile_count * _BLOCK_ROWS
    padded = value_centered.new_zeros((batch, heads, storage_length, head_dim))
    padded[:, :, :key_length] = value_centered
    grouped = padded.reshape(batch, heads, tile_count, _BLOCK_ROWS, head_dim)
    grouped = torch.where(valid_rows[None, None, :, :, None], grouped, 0)
    mean_floor = value_mean.float().abs().amax(dim=-1) * _VALUE_MEAN_SCALE_FLOOR
    scale = torch.maximum(
        grouped.abs().amax(dim=4) / _V_INT8_RANGE + _SCALE_EPSILON,
        mean_floor[..., None],
    )
    quantized = (
        (grouped / scale[..., None]).round().clamp(-_V_INT8_RANGE, _V_INT8_RANGE).to(torch.int8)
    )
    return quantized.flatten(2, 3)[:, :, :key_length], scale.flatten(2, 3)[:, :, :key_length]


def _quantize_query_key(
    query: torch.Tensor,
    key: torch.Tensor,
    valid_key_rows: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Match the native per-token Q and K64-mean-centered per-token K quantization."""
    return quantize_tile_centered_query_key(
        query,
        key,
        tile_rows=_BLOCK_ROWS,
        valid_key_rows=valid_key_rows,
    )


def _center_value_tiles(
    value_head_major: torch.Tensor,
    valid_tile_rows: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute BF16 per-K64 tile means and FP32 centered value residuals."""
    batch, kv_heads, sequence, head_dim = value_head_major.shape
    tile_count = valid_tile_rows.shape[0]
    storage_length = tile_count * _BLOCK_ROWS
    value_float = value_head_major.float()
    padded_value = value_float.new_zeros((batch, kv_heads, storage_length, head_dim))
    padded_value[:, :, :sequence] = value_float
    grouped_value = padded_value.reshape(batch, kv_heads, tile_count, _BLOCK_ROWS, head_dim)
    masked_value = torch.where(valid_tile_rows[None, None, :, :, None], grouped_value, 0.0)
    valid_count = valid_tile_rows.sum(dim=1, keepdim=True).clamp_min(1.0)
    value_mean = (masked_value.sum(dim=3) / valid_count[None, None, :, :]).bfloat16()
    value_centered = torch.where(
        valid_tile_rows[None, None, :, :, None],
        masked_value - value_mean.float().unsqueeze(3),
        0.0,
    ).flatten(2, 3)[:, :, :sequence]
    return value_centered, value_mean


def reference_piper_attention(  # noqa: PLR0915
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
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Evaluate dense Piper Attention with Unified K64 + V64 centering and INT8 Q/K/V.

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
    batch, query_heads, query_seq, width = query_bhsd.shape
    kv_heads = key_bhsd.shape[1]
    key_length = key_bhsd.shape[2]
    groups = query_heads // kv_heads
    tile_count = (key_length + _BLOCK_ROWS - 1) // _BLOCK_ROWS
    valid_tile_rows = _resolve_valid_tile_rows(key_length, tile_count, None, query.device)

    value_centered, value_mean = _center_value_tiles(value_bhsd, valid_tile_rows)
    query_int8, key_int8, query_scale, key_scale, key_center, key_center_scale = (
        _quantize_query_key(query_bhsd, key_bhsd, valid_tile_rows)
    )
    value_int8, value_scale = _quantize_value_per_token(value_centered, value_mean, valid_tile_rows)

    rotated_center = (
        key_center[:, :, :, 0].float() * key_center_scale[:, :, :, 0:1]
        + key_center[:, :, :, 1].float() * key_center_scale[:, :, :, 1:2]
    )
    query_int8 = query_int8.reshape(batch, kv_heads, groups * query_seq, width)
    query_scale = query_scale.reshape(batch, kv_heads, groups * query_seq)
    k_bias = (
        torch.matmul(
            query_int8.float() * query_scale[..., None],
            rotated_center.transpose(-1, -2),
        )
        * scale
    )

    grouped_q = groups * query_seq
    numerator = torch.zeros(
        (batch, kv_heads, grouped_q, width),
        device=query.device,
        dtype=torch.float32,
    )
    denominator = torch.zeros(
        (batch, kv_heads, grouped_q),
        device=query.device,
        dtype=torch.float32,
    )
    running_max = torch.full_like(denominator, -float("inf"))
    running_bias = torch.zeros_like(denominator)
    query_positions = torch.arange(grouped_q, device=query.device) % query_seq

    eff_left, eff_right, window_mode = normalize_window_bounds(is_causal, window_left, window_right)
    has_window = window_mode != "none"
    k_max_excl = (
        min(key_length, (query_seq - 1) + eff_right + 1)
        if isinstance(eff_right, int)
        else key_length
    )

    for tile_idx, start in enumerate(range(0, k_max_excl, _BLOCK_ROWS)):
        stop = min(start + _BLOCK_ROWS, k_max_excl)
        key_block = key_int8[:, :, start:stop]
        integer_scores = torch.matmul(
            query_int8.float(),
            key_block.transpose(-1, -2).float(),
        )
        scores = (
            integer_scores * query_scale[:, :, :, None] * key_scale[:, :, None, start:stop] * scale
        )
        if has_window:
            key_positions = torch.arange(start, stop, device=query.device)
            valid = torch.ones(
                (grouped_q, stop - start),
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
        tile_bias = torch.where(block_max != -float("inf"), k_bias[:, :, :, tile_idx], 0.0)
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
        probability_codes = (
            (probabilities * block_value_scale[:, :, None, :] * _P_UINT8_RANGE)
            .round()
            .clamp(0, _P_UINT8_RANGE)
        )
        partial = torch.matmul(
            probability_codes,
            value_int8[:, :, start:stop].float(),
        )
        tile_v_mean = value_mean[:, :, tile_idx : tile_idx + 1].float()
        numerator += partial * current_weight[..., None] + torch.where(
            (row_sum > 0.0)[..., None],
            (row_sum * _P_UINT8_RANGE)[..., None] * tile_v_mean,
            0.0,
        )
        running_max = next_max
        running_bias = next_bias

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
    This matches the native algorithmic contract: per-token INT8 Q and K64-mean-
    centered per-token INT8 K with 2-term INT8 rotated means, V64 tile-centered
    per-token INT8 V with BF16 tile means, single-K64 online softmax, UINT8
    probabilities, and a pre-rounding FP32 denominator. It is a correctness
    reference, not a fast fallback.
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

    tile_count = (sequence + _BLOCK_ROWS - 1) // _BLOCK_ROWS
    valid_tile_rows = _resolve_valid_tile_rows(sequence, tile_count, block_lengths, query.device)
    value_centered, value_mean = _center_value_tiles(value_head_major, valid_tile_rows)
    query_int8, key_int8, query_scale, key_scale, key_center, key_center_scale = (
        _quantize_query_key(
            query_head_major,
            key_head_major,
            valid_tile_rows,
        )
    )
    value_int8, value_scale = _quantize_value_per_token(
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
                    key_indices,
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

                for tile_ordinal, tile_start in enumerate(
                    range(0, key_indices.numel(), _BLOCK_ROWS)
                ):
                    tile_stop = min(tile_start + _BLOCK_ROWS, key_indices.numel())
                    rotated_center = (
                        selected_key_center[tile_ordinal, 0].float()
                        * selected_key_center_scale[tile_ordinal, 0]
                        + selected_key_center[tile_ordinal, 1].float()
                        * selected_key_center_scale[tile_ordinal, 1]
                    )
                    k_bias = (
                        (block_query.float() @ rotated_center) * block_query_scale * resolved_scale
                    )
                    integer_scores = (
                        block_query.float() @ selected_key[tile_start:tile_stop].float().mT
                    )
                    scores = (
                        integer_scores
                        * block_query_scale[:, None]
                        * selected_key_scale[None, tile_start:tile_stop]
                        * resolved_scale
                        + k_bias[:, None]
                    )
                    if valid_keys is not None:
                        scores = scores.masked_fill(
                            ~valid_keys[tile_start:tile_stop][None, :],
                            -float("inf"),
                        )
                    tile_v_scale = selected_value_scale[tile_start:tile_stop]
                    shifted_scores = torch.where(
                        scores != -float("inf"),
                        scores + torch.log(tile_v_scale[None, :]),
                        -float("inf"),
                    )
                    block_max = shifted_scores.amax(dim=-1)
                    has_block = block_max != -float("inf")
                    next_max = torch.maximum(running_max, block_max)
                    old_weight = torch.where(
                        running_max != -float("inf"),
                        torch.exp(running_max - next_max),
                        0.0,
                    )
                    current_weight = torch.where(
                        has_block,
                        torch.exp(block_max - next_max),
                        0.0,
                    )
                    safe_block_max = torch.where(has_block, block_max, 0.0)
                    probabilities = torch.where(
                        has_block[:, None],
                        torch.exp(scores - safe_block_max[:, None]),
                        0.0,
                    )

                    tile_mass = probabilities.sum(dim=-1)
                    numerator *= old_weight[:, None]
                    denominator = denominator * old_weight + tile_mass * current_weight
                    probability_codes = (
                        (probabilities * tile_v_scale[None, :] * _P_UINT8_RANGE)
                        .round()
                        .clamp(0, _P_UINT8_RANGE)
                    )
                    partial = probability_codes @ selected_value[tile_start:tile_stop].float()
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
) -> tuple[PreparedSparseOperands, PackedRoutes]:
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
        backend=backend,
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
    "PackedRoutes",
    "apply_coarse_attention_residual",
    "coarse_attention",
    "coarse_attention_residual",
    "mean_pool_block_values",
    "prepare_reference_sparse_attention",
    "reference_exact_sparse_attention",
    "reference_merge_attention_lse",
    "reference_piper_attention",
    "reference_sparse_piper_attention",
]
