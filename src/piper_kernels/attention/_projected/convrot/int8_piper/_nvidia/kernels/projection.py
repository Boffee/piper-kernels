"""Pure SM89/SM12x Gluon GPU kernels for dense ConvRot INT8 Piper Q/K/V projections.

Each program projects 128 rows onto one D128 head with the shared projection
fragments, using ``cp.async`` copies on SM89 and TMA loads on SM12x. Programs run
at the 255-register limit.
"""

# Gluon exposes low-level signatures that are not fully modeled by static type checkers.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportCallIssue=false
# pyright: reportGeneralTypeIssues=false, reportIndexIssue=false

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from piper_kernels._triton.primitives import round_to_int8
from piper_kernels.attention._kernels.piper.kernels import piper_int8_scale

from ...._nvidia import _fragments as fragments

_TILE_ROWS = 64

_GL_HEAD_DIM = gl.constexpr(fragments.HEAD_DIM)
_GL_BLOCK_M = gl.constexpr(fragments.BLOCK_M)
_GL_TILE_ROWS = gl.constexpr(_TILE_ROWS)
_GL_QUERY_SCALE_ROWS = gl.constexpr(32)
_GL_P_UINT8_RANGE = gl.constexpr(255.0)
_GL_VALUE_MEAN_SCALE_FLOOR = gl.constexpr(2.0**-80)
_GL_LOG2_E = gl.constexpr(1.4426950408889634)
_GL_FEATURE_LAYOUT = fragments.FEATURE_LAYOUT

# Sequence lengths and offsets vary per call; specializing them would compile one
# kernel per divisibility class. Storage extents arrive as K64 tile counts, so the
# kernels still know that row strides are multiples of 64.
_DO_NOT_SPECIALIZE = ("logical_sequence_length", "row_block_offset", "storage_tiles")
_DO_NOT_SPECIALIZE_VALUE = (*_DO_NOT_SPECIALIZE, "chunk_count")
_DO_NOT_SPECIALIZE_QUERY = (*_DO_NOT_SPECIALIZE, "chunk_start", "query_sequence_end")


@gluon.jit(do_not_specialize=_DO_NOT_SPECIALIZE_QUERY)
def int8_piper_project_query_nvidia_kernel(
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
    input_features: gl.constexpr,
    heads: gl.constexpr,
    rotary_dim: gl.constexpr,
    norm_epsilon: gl.constexpr,
    softmax_scale: gl.constexpr,
    per_thread_scales: gl.constexpr,
    mask_rows: gl.constexpr,
):
    """Project a Q window tile and emit INT8 rows with per-row or Q32 base-2 scales.

    Rows past the window end store zero codes and scales.
    """
    head = gl.program_id(0)
    row_block = row_block_offset + gl.program_id(1)
    batch = gl.program_id(2)
    first_row = chunk_start + row_block * _GL_BLOCK_M
    values, _positions, features = fragments.project_rmsnorm_rope(
        input_ptr,
        input_scale_ptr,
        weight_ptr,
        weight_scale_ptr,
        bias_ptr,
        norm_weight_ptr,
        cos_ptr,
        sin_ptr,
        batch,
        head,
        first_row,
        logical_sequence_length,
        input_features,
        rotary_dim,
        norm_epsilon,
        mask_rows,
    )
    if mask_rows:
        rows = first_row + gl.arange(0, _GL_BLOCK_M, gl.SliceLayout(1, _GL_FEATURE_LAYOUT))
        valid = (rows < query_sequence_end)[:, None] & (features >= 0)[None, :]
        values = gl.where(valid, values, 0.0)
    smoothed = fragments.signed_hadamard(values, features)

    batch_head = batch * heads + head
    storage_rows = storage_tiles * _GL_TILE_ROWS
    if per_thread_scales:
        grouped = gl.reshape(smoothed, [_GL_BLOCK_M // 32, 4, 8, _GL_HEAD_DIM])
        row_maximum = gl.max(gl.abs(grouped), axis=3)
        raw_scale = piper_int8_scale(gl.expand_dims(gl.max(row_maximum, axis=1), 1))
        quantized = round_to_int8(grouped / gl.expand_dims(raw_scale, 3), symmetric=True)
        row_scale, _ = gl.broadcast(raw_scale, row_maximum)
        row_scale = gl.reshape(row_scale, [_GL_BLOCK_M]) * (softmax_scale * _GL_LOG2_E)
        # Store from the row layout; moving the scales to another layout spills.
        local_rows = row_block * _GL_BLOCK_M + gl.arange(0, _GL_BLOCK_M, row_scale.type.layout)
        scale_pointers = query_scale_ptr + batch_head * storage_rows + local_rows
        if mask_rows:
            row_scale = gl.where(chunk_start + local_rows < query_sequence_end, row_scale, 0.0)
            gl.store(scale_pointers, row_scale, mask=local_rows < storage_rows)
        else:
            gl.store(scale_pointers, row_scale)
    else:
        groups: gl.constexpr = _GL_BLOCK_M // _GL_QUERY_SCALE_ROWS
        grouped = gl.reshape(smoothed, [groups, _GL_QUERY_SCALE_ROWS, _GL_HEAD_DIM])
        raw_scale = piper_int8_scale(gl.max(gl.max(gl.abs(grouped), axis=2), axis=1))
        if mask_rows:
            group_layout: gl.constexpr = raw_scale.type.layout
            group_starts = first_row + gl.arange(0, groups, group_layout) * _GL_QUERY_SCALE_ROWS
            group_valid = group_starts < query_sequence_end
            raw_scale = gl.where(group_valid, raw_scale, 1.0)
            stored_scale = gl.where(group_valid, raw_scale * (softmax_scale * _GL_LOG2_E), 0.0)
        else:
            stored_scale = raw_scale * (softmax_scale * _GL_LOG2_E)
        quantized = round_to_int8(grouped / raw_scale[:, None, None], symmetric=True)
        storage_groups = storage_rows // _GL_QUERY_SCALE_ROWS
        fragments.store_scales(
            query_scale_ptr + batch_head * storage_groups,
            stored_scale,
            row_block * groups,
            storage_groups,
            mask_rows,
        )
    fragments.store_rows(
        query_ptr + batch_head.to(gl.int64) * storage_rows * _GL_HEAD_DIM,
        quantized,
        row_block * _GL_BLOCK_M,
        storage_rows,
        mask_rows,
    )


@gluon.jit(do_not_specialize=_DO_NOT_SPECIALIZE)
def int8_piper_project_key_nvidia_kernel(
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
    input_features: gl.constexpr,
    heads: gl.constexpr,
    rotary_dim: gl.constexpr,
    norm_epsilon: gl.constexpr,
    mask_rows: gl.constexpr,
):
    """Project a K tile and emit BF16 rows for K1024 chunk quantization."""
    head = gl.program_id(0)
    row_block = row_block_offset + gl.program_id(1)
    batch = gl.program_id(2)
    first_row = row_block * _GL_BLOCK_M
    values, _positions, features = fragments.project_rmsnorm_rope(
        input_ptr,
        input_scale_ptr,
        weight_ptr,
        weight_scale_ptr,
        bias_ptr,
        norm_weight_ptr,
        cos_ptr,
        sin_ptr,
        batch,
        head,
        first_row,
        logical_sequence_length,
        input_features,
        rotary_dim,
        norm_epsilon,
        mask_rows,
    )
    if mask_rows:
        rows = first_row + gl.arange(0, _GL_BLOCK_M, gl.SliceLayout(1, _GL_FEATURE_LAYOUT))
        valid = (rows < logical_sequence_length)[:, None] & (features >= 0)[None, :]
        values = gl.where(valid, values, 0.0)
    batch_head = batch * heads + head
    storage_rows = storage_tiles * _GL_TILE_ROWS
    fragments.store_rows(
        stored_ptr + batch_head.to(gl.int64) * storage_rows * _GL_HEAD_DIM,
        values.to(gl.bfloat16),
        first_row,
        storage_rows,
        mask_rows,
    )


@gluon.jit(do_not_specialize=_DO_NOT_SPECIALIZE_VALUE)
def int8_piper_project_value_nvidia_kernel(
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
    input_features: gl.constexpr,
    heads: gl.constexpr,
    mask_rows: gl.constexpr,
):
    """Project a V tile, subtract its V1024 chunk mean, and emit transposed INT8 values."""
    head = gl.program_id(0)
    row_block = row_block_offset + gl.program_id(1)
    batch = gl.program_id(2)
    value, sequence, tile_offsets, _rows_in_tile, features = fragments.project_value_tiles(
        input_ptr,
        input_scale_ptr,
        weight_ptr,
        weight_scale_ptr,
        bias_ptr,
        batch,
        head,
        row_block,
        logical_sequence_length,
        input_features,
        _GL_TILE_ROWS,
        mask_rows,
    )

    batch_head = batch * heads + head
    chunk = (row_block * _GL_BLOCK_M) // 1024
    mean_pointers = (
        mean_ptr
        + (batch_head.to(gl.int64) * chunk_count.to(gl.int64) + chunk.to(gl.int64)) * _GL_HEAD_DIM
        + features
    )
    chunk_mean = gl.load(mean_pointers)
    value -= chunk_mean[None, None, :]
    if mask_rows:
        value = gl.where((sequence < logical_sequence_length)[:, :, None], value, 0.0)
    residual_scale = piper_int8_scale(gl.max(gl.abs(value), axis=2))
    mean_floor = gl.max(gl.abs(chunk_mean), axis=0) * _GL_VALUE_MEAN_SCALE_FLOOR
    value_scale = gl.maximum(residual_scale, mean_floor)
    quantized = round_to_int8(value / value_scale[:, :, None], symmetric=True)

    storage_rows = storage_tiles * _GL_TILE_ROWS
    fragments.store_value_codes(
        value_ptr + batch_head.to(gl.int64) * _GL_HEAD_DIM * storage_rows,
        quantized,
        sequence,
        features,
        tile_offsets,
        storage_tiles,
        mask_rows,
    )
    metadata = batch_head * storage_rows + sequence
    multiplier = value_scale * _GL_P_UINT8_RANGE
    if mask_rows:
        in_storage = (tile_offsets < storage_tiles)[:, None]
        gl.store(multiplier_ptr + metadata, multiplier, mask=in_storage)
    else:
        gl.store(multiplier_ptr + metadata, multiplier)
