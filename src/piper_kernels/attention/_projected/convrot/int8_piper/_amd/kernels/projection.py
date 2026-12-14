"""Pure RDNA4 Gluon GPU kernels for fused ConvRot INT8 dense-Piper Q/K/V projections."""

# Gluon exposes low-level signatures and layouts that are not modeled by static type checkers.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportCallIssue=false
# pyright: reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from piper_kernels._triton.primitives import round_to_int8
from piper_kernels.attention._kernels.piper.kernels import piper_int8_scale

from ...._amd import _fragments as fragments

_DO_NOT_SPECIALIZE_VALUE = (*fragments.DO_NOT_SPECIALIZE, "chunk_count")


@gluon.jit
def _store_query_half(
    values,
    cos_ptr,
    sin_ptr,
    query_base_ptr,
    query_scale_ptr,
    batch_head_index,
    storage_tile,
    storage_tiles,
    seq_first_row,
    query_sequence_end,
    logical_sequence_length,
    head_dim: gl.constexpr,
    rotary_dim: gl.constexpr,
    softmax_scale: gl.constexpr,
    mask_rows: gl.constexpr,
):
    values, _row_valid, block_length = fragments.rope_and_mask_half(
        values,
        cos_ptr,
        sin_ptr,
        seq_first_row,
        query_sequence_end,
        logical_sequence_length,
        head_dim,
        rotary_dim,
        mask_rows,
        None,
        0,
        False,
    )
    fragments.quantize_and_store_query_half(
        values,
        query_base_ptr,
        query_scale_ptr,
        batch_head_index,
        storage_tile,
        storage_tiles,
        seq_first_row,
        query_sequence_end,
        block_length,
        head_dim,
        softmax_scale,
        False,
        mask_rows,
    )


@gluon.jit
def _store_key_half(
    values,
    cos_ptr,
    sin_ptr,
    stored_base_ptr,
    tile_index,
    storage_tiles,
    seq_first_row,
    logical_sequence_length,
    head_dim: gl.constexpr,
    rotary_dim: gl.constexpr,
    mask_rows: gl.constexpr,
):
    values, _row_valid, _block_length = fragments.rope_and_mask_half(
        values,
        cos_ptr,
        sin_ptr,
        seq_first_row,
        logical_sequence_length,
        logical_sequence_length,
        head_dim,
        rotary_dim,
        mask_rows,
        None,
        0,
        False,
    )
    fragments.store_head_major(
        stored_base_ptr,
        values.to(gl.bfloat16),
        tile_index,
        storage_tiles * fragments.GL_TILE_ROWS,
        head_dim,
    )


@gluon.jit
def _store_value_half(
    values,
    mean_ptr,
    value_base_ptr,
    multiplier_ptr,
    batch_head_index,
    tile_index,
    storage_tiles,
    chunk_count,
    chunk_index,
    seq_first_row,
    logical_sequence_length,
    head_dim: gl.constexpr,
    mask_rows: gl.constexpr,
):
    column_offsets = gl.arange(0, 128, gl.SliceLayout(0, fragments.TILE_HALF_LAYOUT))
    batch_head_64 = batch_head_index.to(gl.int64)
    chunk_64 = chunk_index.to(gl.int64)
    chunk_count_64 = chunk_count.to(gl.int64)
    storage_rows_64 = storage_tiles.to(gl.int64) * fragments.GL_TILE_ROWS
    if head_dim == 64:
        mean_offsets = (
            (batch_head_64 + (column_offsets // 64).to(gl.int64)) * chunk_count_64 + chunk_64
        ) * 64 + (column_offsets % 64)
    else:
        mean_offsets = (batch_head_64 * chunk_count_64 + chunk_64) * 128 + column_offsets
    chunk_mean = gl.load(mean_ptr + mean_offsets).to(gl.float32)
    centered = values - chunk_mean[None, :]
    if mask_rows:
        rows_local = gl.arange(0, 64, gl.SliceLayout(1, fragments.TILE_HALF_LAYOUT))
        row_valid = (seq_first_row + rows_local) < logical_sequence_length
        centered = gl.where(row_valid[:, None], centered, 0.0)

    if head_dim == 64:
        centered_heads = gl.reshape(centered, [64, 2, 64])
        residual_scale = piper_int8_scale(gl.max(gl.abs(centered_heads), axis=2))
        mean_floor = (
            gl.max(gl.abs(gl.reshape(chunk_mean, [2, 64])), axis=1)
            * fragments.GL_VALUE_MEAN_SCALE_FLOOR
        )
        mean_floor_bcast = gl.convert_layout(
            mean_floor, gl.SliceLayout(0, residual_scale.type.layout)
        )
        value_scale = gl.maximum(residual_scale, mean_floor_bcast[None, :])
        value_codes = gl.reshape(
            round_to_int8(centered_heads / value_scale[:, :, None], symmetric=True),
            [64, 128],
        )
        meta_layout: gl.constexpr = value_scale.type.layout
        meta_rows = gl.arange(0, 64, gl.SliceLayout(1, meta_layout))
        meta_heads = gl.arange(0, 2, gl.SliceLayout(0, meta_layout))
        meta_offsets = (batch_head_64 + meta_heads[None, :].to(gl.int64)) * storage_rows_64 + (
            tile_index * fragments.GL_TILE_ROWS + meta_rows[:, None]
        )
    else:
        residual_scale = piper_int8_scale(gl.max(gl.abs(centered), axis=1))
        mean_floor = gl.max(gl.abs(chunk_mean), axis=0) * fragments.GL_VALUE_MEAN_SCALE_FLOOR
        value_scale = gl.maximum(residual_scale, mean_floor)
        value_codes = round_to_int8(centered / value_scale[:, None], symmetric=True)
        meta_rows = gl.arange(0, 64, value_scale.type.layout)
        meta_offsets = batch_head_64 * storage_rows_64 + (
            tile_index * fragments.GL_TILE_ROWS + meta_rows
        )

    gl.store(multiplier_ptr + meta_offsets, value_scale * fragments.GL_P_UINT8_RANGE)
    fragments.store_amd_wmma_value_codes(
        value_base_ptr, value_codes, tile_index, storage_tiles, head_dim
    )


@gluon.jit(do_not_specialize=fragments.DO_NOT_SPECIALIZE_QUERY)
def int8_piper_project_query_amd_kernel(
    input_ptr,
    input_scale_ptr,
    weight_ptr,
    weight_scale_ptr,
    bias_ptr,
    norm_weight_ptr,
    cos_ptr,
    sin_ptr,
    query_ptr,
    query_scale_ptr,
    logical_sequence_length,
    row_block_offset,
    chunk_start,
    query_sequence_end,
    storage_tiles,
    num_row_blocks,
    input_features: gl.constexpr,
    heads: gl.constexpr,
    head_dim: gl.constexpr,
    rotary_dim: gl.constexpr,
    norm_epsilon: gl.constexpr,
    softmax_scale: gl.constexpr,
    mask_rows: gl.constexpr,
    group_m: gl.constexpr,
):
    """Project a Q window tile and emit INT8 queries and Q32 base-2 scales."""
    half_top, half_bot, batch_head_index, batch_head_stride, storage_tile_top, seq_first_row = (
        fragments.project_dequantized_halves(
            input_ptr,
            input_scale_ptr,
            weight_ptr,
            weight_scale_ptr,
            bias_ptr,
            norm_weight_ptr,
            row_block_offset,
            chunk_start,
            logical_sequence_length,
            storage_tiles,
            num_row_blocks,
            input_features,
            heads,
            head_dim,
            norm_epsilon,
            True,
            mask_rows,
            group_m,
        )
    )
    query_base_ptr = query_ptr + batch_head_stride * fragments.GL_TILE_ROWS * head_dim
    _store_query_half(
        half_top,
        cos_ptr,
        sin_ptr,
        query_base_ptr,
        query_scale_ptr,
        batch_head_index,
        storage_tile_top,
        storage_tiles,
        seq_first_row,
        query_sequence_end,
        logical_sequence_length,
        head_dim,
        rotary_dim,
        softmax_scale,
        mask_rows,
    )
    storage_tile_bot = storage_tile_top + 1
    if (not mask_rows) or (
        (storage_tile_bot < storage_tiles)
        and (seq_first_row + fragments.GL_TILE_ROWS < query_sequence_end)
    ):
        _store_query_half(
            half_bot,
            cos_ptr,
            sin_ptr,
            query_base_ptr,
            query_scale_ptr,
            batch_head_index,
            storage_tile_bot,
            storage_tiles,
            seq_first_row + fragments.GL_TILE_ROWS,
            query_sequence_end,
            logical_sequence_length,
            head_dim,
            rotary_dim,
            softmax_scale,
            mask_rows,
        )


@gluon.jit(do_not_specialize=fragments.DO_NOT_SPECIALIZE)
def int8_piper_project_key_amd_kernel(
    input_ptr,
    input_scale_ptr,
    weight_ptr,
    weight_scale_ptr,
    bias_ptr,
    norm_weight_ptr,
    cos_ptr,
    sin_ptr,
    stored_ptr,
    logical_sequence_length,
    row_block_offset,
    storage_tiles,
    num_row_blocks,
    input_features: gl.constexpr,
    heads: gl.constexpr,
    head_dim: gl.constexpr,
    rotary_dim: gl.constexpr,
    norm_epsilon: gl.constexpr,
    mask_rows: gl.constexpr,
    group_m: gl.constexpr,
):
    """Project a K tile and emit BF16 rows for K1024 chunk quantization."""
    half_top, half_bot, _batch_head_index, batch_head_stride, tile_top, seq_first_row = (
        fragments.project_dequantized_halves(
            input_ptr,
            input_scale_ptr,
            weight_ptr,
            weight_scale_ptr,
            bias_ptr,
            norm_weight_ptr,
            row_block_offset,
            0,
            logical_sequence_length,
            storage_tiles,
            num_row_blocks,
            input_features,
            heads,
            head_dim,
            norm_epsilon,
            True,
            mask_rows,
            group_m,
        )
    )
    stored_base_ptr = stored_ptr + batch_head_stride * fragments.GL_TILE_ROWS * head_dim
    _store_key_half(
        half_top,
        cos_ptr,
        sin_ptr,
        stored_base_ptr,
        tile_top,
        storage_tiles,
        seq_first_row,
        logical_sequence_length,
        head_dim,
        rotary_dim,
        mask_rows,
    )
    tile_bot = tile_top + 1
    if (not mask_rows) or (
        (tile_bot < storage_tiles)
        and (seq_first_row + fragments.GL_TILE_ROWS < logical_sequence_length)
    ):
        _store_key_half(
            half_bot,
            cos_ptr,
            sin_ptr,
            stored_base_ptr,
            tile_bot,
            storage_tiles,
            seq_first_row + fragments.GL_TILE_ROWS,
            logical_sequence_length,
            head_dim,
            rotary_dim,
            mask_rows,
        )


@gluon.jit(do_not_specialize=_DO_NOT_SPECIALIZE_VALUE)
def int8_piper_project_value_amd_kernel(
    input_ptr,
    input_scale_ptr,
    weight_ptr,
    weight_scale_ptr,
    bias_ptr,
    mean_ptr,
    value_ptr,
    multiplier_ptr,
    logical_sequence_length,
    row_block_offset,
    storage_tiles,
    chunk_count,
    num_row_blocks,
    input_features: gl.constexpr,
    heads: gl.constexpr,
    head_dim: gl.constexpr,
    mask_rows: gl.constexpr,
    group_m: gl.constexpr,
):
    """Project a V tile, subtract its V1024 chunk mean, and emit AMD-WMMA INT8 values."""
    half_top, half_bot, batch_head_index, batch_head_stride, tile_top, seq_first_row = (
        fragments.project_dequantized_halves(
            input_ptr,
            input_scale_ptr,
            weight_ptr,
            weight_scale_ptr,
            bias_ptr,
            None,
            row_block_offset,
            0,
            logical_sequence_length,
            storage_tiles,
            num_row_blocks,
            input_features,
            heads,
            head_dim,
            1e-5,
            False,
            mask_rows,
            group_m,
        )
    )
    value_base_ptr = value_ptr + batch_head_stride * fragments.GL_TILE_ROWS * head_dim
    # Each 1024-token chunk is 8 consecutive 128-row tiles, so top and bot share one chunk.
    chunk_index = (tile_top * fragments.GL_TILE_ROWS) // 1024
    _store_value_half(
        half_top,
        mean_ptr,
        value_base_ptr,
        multiplier_ptr,
        batch_head_index,
        tile_top,
        storage_tiles,
        chunk_count,
        chunk_index,
        seq_first_row,
        logical_sequence_length,
        head_dim,
        mask_rows,
    )
    tile_bot = tile_top + 1
    if (not mask_rows) or (
        (tile_bot < storage_tiles)
        and (seq_first_row + fragments.GL_TILE_ROWS < logical_sequence_length)
    ):
        _store_value_half(
            half_bot,
            mean_ptr,
            value_base_ptr,
            multiplier_ptr,
            batch_head_index,
            tile_bot,
            storage_tiles,
            chunk_count,
            chunk_index,
            seq_first_row + fragments.GL_TILE_ROWS,
            logical_sequence_length,
            head_dim,
            mask_rows,
        )
