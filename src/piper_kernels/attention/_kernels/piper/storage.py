"""Shared Triton quantized Q/K/V rotation and tile-storage helpers for Unified K64 Piper."""

# Triton JIT device-function parameters and return types are not Python runtime values.
# pyright: reportArgumentType=false, reportCallIssue=false, reportGeneralTypeIssues=false

from __future__ import annotations

import triton
import triton.language as tl

from piper_kernels._triton.primitives import round_to_int8

from . import SIGNED_HADAMARD_MASK
from .kernels import pack_amd_wmma_token, piper_int8_scale, summarize_block_tiles

LOG2_E = tl.constexpr(1.4426950408889634)
P_UINT8_RANGE = tl.constexpr(255.0)
# Keep per-tile mean restoration finite when a constant tile has tiny residual scale.
VALUE_MEAN_SCALE_FLOOR = tl.constexpr(2.0**-80)
_SIGNED_HADAMARD_WORD_0 = tl.constexpr(SIGNED_HADAMARD_MASK[0])
_SIGNED_HADAMARD_WORD_1 = tl.constexpr(SIGNED_HADAMARD_MASK[1])
_SIGNED_HADAMARD_WORD_2 = tl.constexpr(SIGNED_HADAMARD_MASK[2])
_SIGNED_HADAMARD_WORD_3 = tl.constexpr(SIGNED_HADAMARD_MASK[3])
_SIGNED_HADAMARD_WORD_4 = tl.constexpr(SIGNED_HADAMARD_MASK[4])
_SIGNED_HADAMARD_WORD_5 = tl.constexpr(SIGNED_HADAMARD_MASK[5])
_SIGNED_HADAMARD_WORD_6 = tl.constexpr(SIGNED_HADAMARD_MASK[6])
_SIGNED_HADAMARD_WORD_7 = tl.constexpr(SIGNED_HADAMARD_MASK[7])


@triton.jit
def _hadamard_stage(
    values,
    head_dim: tl.constexpr,
    butterfly_distance: tl.constexpr,
):
    rows: tl.constexpr = values.shape[0]
    outer: tl.constexpr = head_dim // (2 * butterfly_distance)
    grouped = tl.reshape(values, (rows, outer, 2, butterfly_distance))
    pairs = tl.permute(grouped, (0, 1, 3, 2))
    low, high = tl.split(pairs)
    transformed = tl.join(low + high, low - high)
    return tl.reshape(tl.permute(transformed, (0, 1, 3, 2)), (rows, head_dim))


@triton.jit
def rotate_signed_hadamard_heads(values, head_dim: tl.constexpr):
    """Apply the fixed signed, normalized Hadamard rotation to D64, D128, or D256 heads."""
    offsets = tl.arange(0, head_dim)
    word_group = offsets // 32
    words = tl.where(
        word_group == 0,
        _SIGNED_HADAMARD_WORD_0,
        tl.where(
            word_group == 1,
            _SIGNED_HADAMARD_WORD_1,
            tl.where(
                word_group == 2,
                _SIGNED_HADAMARD_WORD_2,
                _SIGNED_HADAMARD_WORD_3,
            ),
        ),
    )
    if head_dim == 256:
        words_hi = tl.where(
            word_group == 4,
            _SIGNED_HADAMARD_WORD_4,
            tl.where(
                word_group == 5,
                _SIGNED_HADAMARD_WORD_5,
                tl.where(
                    word_group == 6,
                    _SIGNED_HADAMARD_WORD_6,
                    _SIGNED_HADAMARD_WORD_7,
                ),
            ),
        )
        words = tl.where(word_group < 4, words, words_hi)
    words = words.to(tl.uint32)
    signs = tl.where(((words >> (offsets % 32)) & 1) != 0, 1.0, -1.0)
    values *= signs[None, :]

    values = _hadamard_stage(values, head_dim, tl.constexpr(1))
    values = _hadamard_stage(values, head_dim, tl.constexpr(2))
    values = _hadamard_stage(values, head_dim, tl.constexpr(4))
    values = _hadamard_stage(values, head_dim, tl.constexpr(8))
    values = _hadamard_stage(values, head_dim, tl.constexpr(16))
    values = _hadamard_stage(values, head_dim, tl.constexpr(32))
    if head_dim >= 128:
        values = _hadamard_stage(values, head_dim, tl.constexpr(64))
    if head_dim == 256:
        values = _hadamard_stage(values, head_dim, tl.constexpr(128))
        return values * 0.0625
    if head_dim == 128:
        return values * 0.08838834764831845
    return values * 0.125


@triton.jit
def _quantize_query_per_token_tile(
    values,
    row_valid,
    softmax_scale,
    heads_per_program: tl.constexpr,
    head_dim: tl.constexpr,
    block_m: tl.constexpr,
):
    """Return per-token INT8 Q and per-row base-2 recurrence scales for one tile."""
    smoothed = rotate_signed_hadamard_heads(
        tl.reshape(values, (block_m * heads_per_program, head_dim)),
        head_dim,
    )
    smoothed = tl.permute(
        tl.reshape(smoothed, (block_m, heads_per_program, head_dim)),
        (1, 0, 2),
    )
    maximum = tl.max(tl.abs(smoothed), axis=2)
    raw_scale = piper_int8_scale(maximum)
    quantized = round_to_int8(smoothed / raw_scale[:, :, None], symmetric=tl.constexpr(True))
    stored_scale = tl.where(row_valid, raw_scale * (softmax_scale * LOG2_E), 0.0)
    return quantized, stored_scale


@triton.jit
def encode_residual_int8_tile(values):
    """Encode an FP32 ``[heads, tiles, D]`` tile as two residual INT8 terms + scales."""
    max_0 = tl.max(tl.abs(values), axis=2)
    scale_0 = piper_int8_scale(max_0)
    quantized_0 = round_to_int8(values / scale_0[:, :, None], symmetric=tl.constexpr(True))
    residual = values - quantized_0.to(tl.float32) * scale_0[:, :, None]
    max_1 = tl.max(tl.abs(residual), axis=2)
    scale_1 = piper_int8_scale(max_1)
    quantized_1 = round_to_int8(residual / scale_1[:, :, None], symmetric=tl.constexpr(True))
    return quantized_0, quantized_1, scale_0, scale_1


@triton.jit
def quantize_tile_centered_key_tile(
    values,
    valid,
    heads_per_program: tl.constexpr,
    head_dim: tl.constexpr,
    block_m: tl.constexpr,
    scale_rows: tl.constexpr,
):
    """K64-mean-center and per-token INT8-encode K in one Hadamard pass + 2-term rotated mean.

    ``values`` must already be zeroed outside ``valid`` so the Hadamard
    butterfly never mixes uninitialized/padded elements into valid features.
    """
    smoothed = rotate_signed_hadamard_heads(
        tl.reshape(values, (block_m * heads_per_program, head_dim)),
        head_dim,
    )
    num_tiles: tl.constexpr = block_m // scale_rows
    grouped = tl.reshape(
        tl.permute(
            tl.reshape(smoothed, (block_m, heads_per_program, head_dim)),
            (1, 0, 2),
        ),
        (heads_per_program, num_tiles, scale_rows, head_dim),
    )
    grouped_valid = tl.reshape(valid, (num_tiles, scale_rows))
    valid_mask = grouped_valid[None, :, :, None]
    valid_count = tl.maximum(tl.sum(grouped_valid.to(tl.float32), axis=1), 1.0)
    rotated_center = tl.sum(tl.where(valid_mask, grouped, 0.0), axis=2) / valid_count[None, :, None]
    centered = tl.where(valid_mask, grouped - rotated_center[:, :, None, :], 0.0)
    maximum = tl.max(tl.abs(centered), axis=3)
    key_scale = piper_int8_scale(maximum)
    quantized = round_to_int8(centered / key_scale[:, :, :, None], symmetric=tl.constexpr(True))
    center_0, center_1, center_scale_0, center_scale_1 = encode_residual_int8_tile(rotated_center)
    return (
        tl.reshape(quantized, (heads_per_program, block_m, head_dim)),
        tl.reshape(key_scale, (heads_per_program, block_m)),
        center_0,
        center_1,
        center_scale_0,
        center_scale_1,
    )


@triton.jit
def _quantize_value_tile(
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
        mean_magnitude[:, :, None] * VALUE_MEAN_SCALE_FLOOR,
    )
    quantized = round_to_int8(centered / value_scale[:, :, :, None], symmetric=tl.constexpr(True))
    return (
        tl.reshape(quantized, (heads_per_program, block_m, head_dim)),
        tl.reshape(value_scale * P_UINT8_RANGE, (heads_per_program, block_m)),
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
    quantized, stored_scale = _quantize_query_per_token_tile(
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
        quantize_tile_centered_key_tile(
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
def _value_storage_offsets(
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
    quantized, value_scale_multiplier, value_mean = _quantize_value_tile(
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
    value_offsets = _value_storage_offsets(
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


__all__ = [
    "LOG2_E",
    "P_UINT8_RANGE",
    "VALUE_MEAN_SCALE_FLOOR",
    "encode_residual_int8_tile",
    "quantize_tile_centered_key_tile",
    "rotate_signed_hadamard_heads",
    "store_key_tile",
    "store_query_tile",
    "store_value_tile",
]
