"""Shared Triton operand-preparation and Gluon traversal primitives for Sparse Piper."""

# Triton/Gluon device-function parameters and return types are not Python runtime values.
# pyright: reportArgumentType=false, reportCallIssue=false, reportGeneralTypeIssues=false

from __future__ import annotations

import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from piper_kernels._triton.primitives import round_to_int8
from piper_kernels.attention._kernels.piper.kernels import (
    pack_amd_wmma_token,
    piper_int8_scale,
)
from piper_kernels.attention._kernels.qk_quantization.int8.sage import (
    kernels as qk_quantization,
)

_P_UINT8_RANGE = tl.constexpr(255.0)
# Keep per-tile mean restoration finite when a constant tile has tiny residual scale.
_VALUE_MEAN_SCALE_FLOOR = tl.constexpr(2.0**-80)


@triton.jit
def summarize_block_tiles(
    values,
    valid_rows,
    mean_pool_summary: tl.constexpr,
    combine_extrema: tl.constexpr,
):
    """Reduce ``[heads,blocks,rows,features]`` through one routing policy."""
    valid = valid_rows[None, :, :, None]
    if mean_pool_summary:
        valid_count = tl.sum(valid_rows.to(tl.int32), axis=1)
        primary = tl.sum(tl.where(valid, values, 0.0), axis=2) / valid_count[None, :, None]
        auxiliary = primary
    else:
        maximum = tl.max(tl.where(valid, values, -float("inf")), axis=2)
        minimum = tl.min(tl.where(valid, values, float("inf")), axis=2)
        primary = maximum + minimum if combine_extrema else maximum  # pyright: ignore[reportOperatorIssue]
        auxiliary = minimum
    return primary, auxiliary


@triton.jit
def quantize_value_tile(
    values,
    valid_rows,
    heads_per_program: tl.constexpr,
    head_dim: tl.constexpr,
    block_m: tl.constexpr,
    scale_rows: tl.constexpr,
):
    """Per-K64 tile-center and per-token encode V, returning codes, multipliers, and BF16 means."""
    num_tiles: tl.constexpr = block_m // scale_rows
    grouped = tl.reshape(
        tl.permute(values, (1, 0, 2)),
        (
            heads_per_program,
            num_tiles,
            scale_rows,
            head_dim,
        ),
    )
    grouped_valid = tl.reshape(valid_rows, (num_tiles, scale_rows))
    masked = tl.where(grouped_valid[None, :, :, None], grouped, 0.0)
    valid_count = tl.maximum(tl.sum(grouped_valid.to(tl.float32), axis=1), 1.0)
    mean_fp32 = tl.sum(masked, axis=2) / valid_count[None, :, None]
    mean_bf16 = mean_fp32.to(tl.bfloat16)
    centered = tl.where(
        grouped_valid[None, :, :, None],
        masked - mean_bf16.to(tl.float32)[:, :, None, :],
        0.0,
    )
    maximum = tl.max(tl.abs(centered), axis=3)
    mean_magnitude = tl.max(tl.abs(mean_bf16.to(tl.float32)), axis=2)
    value_scale = tl.maximum(
        piper_int8_scale(maximum),
        mean_magnitude[:, :, None] * _VALUE_MEAN_SCALE_FLOOR,
    )
    quantized = round_to_int8(centered / value_scale[:, :, :, None], symmetric=tl.constexpr(True))
    return (
        tl.reshape(quantized, (heads_per_program, block_m, head_dim)),
        tl.reshape(value_scale * _P_UINT8_RANGE, (heads_per_program, block_m)),
        mean_bf16,
    )


@triton.jit
def store_query_tile(
    values,
    query_ptr,
    query_scale_ptr,
    query_summary_ptr,
    block_lengths_ptr,
    batch,
    heads,
    head_offsets,
    global_sequence_offsets,
    storage_sequence_offsets,
    logical_sequence_length,
    storage_sequence_length,
    global_query_block,
    storage_query_block,
    softmax_scale: tl.constexpr,
    mean_pool_summary: tl.constexpr,
    mask_block_lengths: tl.constexpr,
    mask_ragged_tail: tl.constexpr,
    heads_per_program: tl.constexpr,
    head_dim: tl.constexpr,
    block_m: tl.constexpr,
    emit_summaries: tl.constexpr = True,
):
    """Per-token quantize and store one transformed sparse-Piper query tile and route summary."""
    # Head-major operands can exceed 2**31 elements for long video sequences.
    head_offsets = head_offsets.to(tl.int64)
    feature_offsets = tl.arange(0, head_dim)
    valid_rows = global_sequence_offsets < logical_sequence_length
    if mask_block_lengths:
        block_length = tl.load(block_lengths_ptr + global_query_block)
        valid_rows = valid_rows & (
            global_sequence_offsets - global_query_block * block_m < block_length
        )
    if mask_block_lengths or mask_ragged_tail:
        values = tl.where(valid_rows[:, None, None], values, 0.0)
    if emit_summaries:
        summary_values = tl.reshape(
            tl.permute(values, (1, 0, 2)),
            (heads_per_program, 1, block_m, head_dim),
        )
        summary, _summary_aux = summarize_block_tiles(
            summary_values,
            tl.reshape(valid_rows, (1, block_m)),
            mean_pool_summary,
            tl.constexpr(True),
        )
        summary = tl.reshape(summary, (heads_per_program, head_dim))
        summary_offsets = (
            (batch * heads + head_offsets[:, None]) * (storage_sequence_length // block_m)
            + storage_query_block
        ) * head_dim + feature_offsets[None, :]
        tl.store(
            query_summary_ptr + summary_offsets,
            summary,
            mask=head_offsets[:, None] < heads,
        )

    row_valid = (head_offsets[:, None] < heads) & valid_rows[None, :]
    quantized, stored_scale = qk_quantization.quantize_query_per_token_tile(
        values,
        row_valid,
        softmax_scale,
        heads_per_program,
        head_dim,
        block_m,
    )
    query_offsets = (
        (batch * heads + head_offsets[:, None, None]) * storage_sequence_length * head_dim
        + storage_sequence_offsets[None, :, None].to(tl.int64) * head_dim
        + feature_offsets[None, None, :]
    )
    tl.store(
        query_ptr + query_offsets,
        quantized,
        mask=head_offsets[:, None, None] < heads,
    )
    scale_offsets = (
        batch * heads + head_offsets[:, None]
    ) * storage_sequence_length + storage_sequence_offsets[None, :].to(tl.int64)
    tl.store(
        query_scale_ptr + scale_offsets,
        stored_scale,
        mask=head_offsets[:, None] < heads,
    )


@triton.jit
def store_key_tile(
    values,
    key_ptr,
    key_scale_ptr,
    key_center_ptr,
    key_center_scale_ptr,
    key_summary_ptr,
    key_aux_ptr,
    block_lengths_ptr,
    batch,
    heads,
    head_offsets,
    sequence_offsets,
    logical_sequence_length,
    storage_sequence_length,
    row_block,
    mean_pool_summary: tl.constexpr,
    mask_block_lengths: tl.constexpr,
    heads_per_program: tl.constexpr,
    head_dim: tl.constexpr,
    block_m: tl.constexpr,
    scale_rows: tl.constexpr,
    emit_summaries: tl.constexpr = True,
):
    """K64-mean-center, per-token quantize, and store one sparse-Piper key tile and summaries."""
    head_offsets = head_offsets.to(tl.int64)
    feature_offsets = tl.arange(0, head_dim)
    local_tile_offsets = tl.arange(0, block_m // scale_rows)
    tile_offsets = (row_block * (block_m // scale_rows) + local_tile_offsets).to(tl.int64)
    row_in_tile = tl.arange(0, scale_rows)
    if mask_block_lengths:
        lengths = tl.load(
            block_lengths_ptr + tile_offsets,
            mask=tile_offsets < storage_sequence_length // scale_rows,
            other=0,
        )
        valid = row_in_tile[None, :] < lengths[:, None]
    else:
        valid = tile_offsets[:, None] * scale_rows + row_in_tile[None, :] < logical_sequence_length
    values = tl.where(
        tl.reshape(valid, (block_m,))[:, None, None],
        values,
        0.0,
    )
    tile_count = storage_sequence_length // scale_rows
    tile_base_offsets = (batch * heads + head_offsets[:, None]) * tile_count + tile_offsets[None, :]
    tile_mask = (head_offsets[:, None] < heads) & (tile_offsets[None, :] < tile_count)
    if emit_summaries:
        grouped = tl.reshape(
            tl.permute(values, (1, 0, 2)),
            (
                heads_per_program,
                block_m // scale_rows,
                scale_rows,
                head_dim,
            ),
        )
        key_summary, key_aux = summarize_block_tiles(
            grouped,
            valid,
            mean_pool_summary,
            tl.constexpr(False),
        )
        summary_offsets = tile_base_offsets[:, :, None] * head_dim + feature_offsets[None, None, :]
        tl.store(key_summary_ptr + summary_offsets, key_summary, mask=tile_mask[:, :, None])
        if not mean_pool_summary:
            tl.store(key_aux_ptr + summary_offsets, key_aux, mask=tile_mask[:, :, None])

    quantized, key_scale, center_0, center_1, center_scale_0, center_scale_1 = (
        qk_quantization.quantize_tile_centered_key_tile(
            values,
            valid,
            heads_per_program,
            head_dim,
            block_m,
            scale_rows,
        )
    )
    seq_64 = sequence_offsets.to(tl.int64)
    row_mask = (head_offsets[:, None] < heads) & (
        sequence_offsets[None, :] < storage_sequence_length
    )
    key_offsets = (
        (batch * heads + head_offsets[:, None, None]) * storage_sequence_length * head_dim
        + seq_64[None, :, None] * head_dim
        + feature_offsets[None, None, :]
    )
    tl.store(
        key_ptr + key_offsets,
        quantized,
        mask=row_mask[:, :, None],
    )
    token_scale_offsets = (
        batch * heads + head_offsets[:, None]
    ) * storage_sequence_length + seq_64[None, :]
    tl.store(key_scale_ptr + token_scale_offsets, key_scale, mask=row_mask)

    center_offsets_0 = (tile_base_offsets * 2)[:, :, None] * head_dim + feature_offsets[
        None, None, :
    ]
    center_offsets_1 = center_offsets_0 + head_dim
    tl.store(key_center_ptr + center_offsets_0, center_0, mask=tile_mask[:, :, None])
    tl.store(key_center_ptr + center_offsets_1, center_1, mask=tile_mask[:, :, None])
    tl.store(key_center_scale_ptr + tile_base_offsets * 2, center_scale_0, mask=tile_mask)
    tl.store(key_center_scale_ptr + tile_base_offsets * 2 + 1, center_scale_1, mask=tile_mask)


@triton.jit
def value_storage_offsets(
    head,
    row,
    feature,
    storage_sequence_length,
    head_dim: tl.constexpr,
    packed_amd: tl.constexpr = False,
):
    """Map logical coordinates to 5-D tile-packed ``[B,H,T,D,64]`` INT8 V storage."""
    head = head.to(tl.int64)
    row = row.to(tl.int64)
    token = pack_amd_wmma_token(row % 64) if packed_amd else (row % 64)
    return ((head * (storage_sequence_length // 64) + row // 64) * head_dim + feature) * 64 + token


@triton.jit
def store_value_tile(
    values,
    value_ptr,
    value_scale_ptr,
    value_mean_ptr,
    block_lengths_ptr,
    batch,
    heads,
    head_offsets,
    sequence_offsets,
    logical_sequence_length,
    storage_sequence_length,
    row_block,
    mask_block_lengths: tl.constexpr,
    heads_per_program: tl.constexpr,
    head_dim: tl.constexpr,
    block_m: tl.constexpr,
    scale_rows: tl.constexpr,
    packed_amd: tl.constexpr = False,
):
    """Per-K64 tile-center and per-token quantize one sparse-Piper value tile into 5-D V."""
    head_offsets = head_offsets.to(tl.int64)
    feature_offsets = tl.arange(0, head_dim)
    tile_count = storage_sequence_length // scale_rows
    local_tile_offsets = tl.arange(0, block_m // scale_rows)
    tile_offsets = (row_block * (block_m // scale_rows) + local_tile_offsets).to(tl.int64)
    tile_base_offsets = (batch * heads + head_offsets[:, None]) * tile_count + tile_offsets[None, :]
    if mask_block_lengths:
        block_lengths = tl.load(
            block_lengths_ptr + tile_offsets,
            mask=tile_offsets < tile_count,
            other=0,
        )
        rows_in_tile = tl.arange(0, scale_rows)
        grouped_valid = rows_in_tile[None, :] < block_lengths[:, None]
        valid_rows = tl.reshape(grouped_valid, (block_m,))
    else:
        valid_rows = sequence_offsets < logical_sequence_length
    quantized, value_scale_multiplier, value_mean = quantize_value_tile(
        values,
        valid_rows,
        heads_per_program,
        head_dim,
        block_m,
        scale_rows,
    )
    value_mean_offsets = tile_base_offsets[:, :, None] * head_dim + feature_offsets[None, None, :]
    tile_mask = (head_offsets[:, None] < heads) & (tile_offsets[None, :] < tile_count)
    tl.store(
        value_mean_ptr + value_mean_offsets,
        value_mean,
        mask=tile_mask[:, :, None],
    )
    row_mask = (head_offsets[:, None] < heads) & (
        sequence_offsets[None, :] < storage_sequence_length
    )
    value_offsets = value_storage_offsets(
        batch * heads + head_offsets[:, None, None],
        sequence_offsets[None, :, None],
        feature_offsets[None, None, :],
        storage_sequence_length,
        head_dim,
        packed_amd,
    )
    tl.store(
        value_ptr + value_offsets,
        quantized,
        mask=row_mask[:, :, None],
    )
    token_scale_offsets = (
        batch * heads + head_offsets[:, None]
    ) * storage_sequence_length + sequence_offsets[None, :].to(tl.int64)
    tl.store(
        value_scale_ptr + token_scale_offsets,
        value_scale_multiplier,
        mask=row_mask,
    )


@gluon.jit
def schedule_program_coords(
    head,
    local_query_block,
    heads,
    global_query_block_offset,
    sparse_query_blocks,
    has_dense_query_suffix: gl.constexpr,
    is_causal_mode: gl.constexpr = False,
):
    """Map CTA indices to ``(head, local_query_block)`` for causal or suffix-first scheduling."""
    if is_causal_mode:
        local_query_block = gl.num_programs(0) - 1 - local_query_block
    elif has_dense_query_suffix:
        query_blocks = gl.num_programs(0)
        sparse = gl.minimum(
            gl.maximum(sparse_query_blocks - global_query_block_offset, 0), query_blocks
        )
        dense = query_blocks - sparse
        linear = head * query_blocks + local_query_block
        dense_programs = heads * dense
        sparse_linear = linear - dense_programs
        in_dense = linear < dense_programs
        head = gl.where(
            in_dense,
            linear // gl.maximum(dense, 1),
            sparse_linear // gl.maximum(sparse, 1),
        )
        local_query_block = gl.where(
            in_dense,
            sparse + linear % gl.maximum(dense, 1),
            sparse_linear % gl.maximum(sparse, 1),
        )
    return head, local_query_block


@gluon.jit
def resolve_cta_routes(
    routes_ptr,
    head_keep_blocks_ptr,
    route_head_offsets_ptr,
    route_counts_ptr,
    batch,
    head,
    query_block,
    global_query_block,
    sparse_key_blocks,
    sparse_query_blocks,
    stride_rb,
    stride_rq,
    stride_rr,
    stride_rh,
    stride_cnt_b,
    stride_cnt_h,
    stride_cnt_q,
    route_head_group_size: gl.constexpr,
    per_query_routes: gl.constexpr,
    skip_dense_routing: gl.constexpr,
    has_dense_query_suffix: gl.constexpr,
):
    """Resolve one CTA's route pointer, sparse tile counts, and routing enable flag."""
    batch_64 = batch.to(gl.int64)
    query_block_64 = query_block.to(gl.int64)
    if per_query_routes:
        route_head = (head // route_head_group_size).to(gl.int64)
        route_base = (
            routes_ptr + batch_64 * stride_rb + route_head * stride_rh + query_block_64 * stride_rq
        )
        routed_sparse_tile_count = gl.load(
            route_counts_ptr
            + batch_64 * stride_cnt_b
            + route_head * stride_cnt_h
            + query_block_64 * stride_cnt_q
        )
        if has_dense_query_suffix:
            use_sparse_routes = global_query_block < sparse_query_blocks
            selected_sparse_tile_count = gl.where(
                use_sparse_routes,
                routed_sparse_tile_count,
                sparse_key_blocks,
            )
        else:
            use_sparse_routes = True
            selected_sparse_tile_count = routed_sparse_tile_count
    elif skip_dense_routing:
        route_base = routes_ptr
        routed_sparse_tile_count = sparse_key_blocks
        selected_sparse_tile_count = sparse_key_blocks
        use_sparse_routes = False
    else:
        head_64 = head.to(gl.int64)
        route_head_offset = gl.load(route_head_offsets_ptr + head_64)
        route_base = (
            routes_ptr
            + batch_64 * stride_rb
            + query_block_64 * stride_rq
            + route_head_offset.to(gl.int64) * stride_rr
        )
        routed_sparse_tile_count = gl.load(head_keep_blocks_ptr + head_64)
        if has_dense_query_suffix:
            use_sparse_routes = global_query_block < sparse_query_blocks
            selected_sparse_tile_count = gl.where(
                use_sparse_routes,
                routed_sparse_tile_count,
                sparse_key_blocks,
            )
        else:
            use_sparse_routes = True
            selected_sparse_tile_count = routed_sparse_tile_count
    return route_base, routed_sparse_tile_count, selected_sparse_tile_count, use_sparse_routes


@gluon.jit
def tile_offset(
    routes,
    position,
    routed_count,
    selected_count,
    sparse_blocks,
    route_stride,
    use_routes,
    mask_route_load: gl.constexpr = False,
):
    """Map a traversal position to a K/V tile index."""
    safe_position = gl.minimum(position, gl.maximum(routed_count - 1, 0))
    if mask_route_load:
        route = gl.load(
            routes + safe_position * route_stride,
            mask=position < routed_count,
            other=0,
        ).to(gl.int32)
    else:
        route = gl.load(routes + safe_position * route_stride).to(gl.int32)
    sparse_tile = gl.where(use_routes, route, position)
    dense_tile = sparse_blocks + (position - selected_count)
    return gl.where(position < selected_count, sparse_tile, dense_tile)


__all__ = [
    "quantize_value_tile",
    "resolve_cta_routes",
    "schedule_program_coords",
    "store_key_tile",
    "store_query_tile",
    "store_value_tile",
    "summarize_block_tiles",
    "tile_offset",
    "value_storage_offsets",
]
