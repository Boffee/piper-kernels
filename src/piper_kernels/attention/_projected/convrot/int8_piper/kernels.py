"""Pure shared Triton GPU kernels for fused sparse-Piper ConvRot INT8 Q/K/V projections."""

# Triton parameters and constexpr args are not ordinary Python parameters.
# pyright: reportCallIssue=false, reportArgumentType=false, reportGeneralTypeIssues=false

import triton
import triton.language as tl
from triton.language.extra import libdevice

from piper_kernels.attention._kernels.piper import storage as piper_tile_ops
from piper_kernels.ops._linear.convrot.int8.kernels import gemm as convrot_int8_kernels

from .contracts import TILE_ROWS

_JIT_VALUE_TILE_ROWS = tl.constexpr(TILE_ROWS)


@triton.jit
def _rmsnorm_rope_tile(
    projection,
    norm_weight_ptr,
    cos_ptr,
    sin_ptr,
    sequence_offsets,
    sequence_length,
    heads_per_program: tl.constexpr,
    head_dim: tl.constexpr,
    rotary_dim: tl.constexpr,
    norm_epsilon: tl.constexpr,
    mask_ragged_tail: tl.constexpr,
    block_m: tl.constexpr,
    round_rsqrt_to_nearest: tl.constexpr = False,
):
    """Apply optional FP32 RMSNorm and optional split-half RoPE."""
    values = projection
    if norm_epsilon is not None:
        variance = tl.sum(values * values, axis=2) / head_dim + norm_epsilon
        # Resolve generic libdevice through the compiling target. Only some targets
        # implement the correctly rounded variant, so a compile-time flag selects it.
        # A function passed as a constexpr would enter Triton's cache key through its
        # repr, whose per-process address prevents reuse of the on-disk kernel cache.
        if round_rsqrt_to_nearest:
            inverse_rms = libdevice.rsqrt_rn(variance)
        else:
            inverse_rms = libdevice.rsqrt(variance)
        values = values * inverse_rms[:, :, None]  # pyright: ignore[reportOptionalSubscript]
        if norm_weight_ptr is not None:
            feature_offsets = tl.arange(0, head_dim)
            norm_weight = tl.load(norm_weight_ptr + feature_offsets).to(tl.float32)
            values = values * norm_weight[None, None, :]

    if rotary_dim > 0:
        feature_offsets = tl.arange(0, head_dim)
        half_rotary_dim: tl.constexpr = rotary_dim // 2
        paired_features = tl.where(
            feature_offsets < half_rotary_dim,
            feature_offsets + half_rotary_dim,
            tl.where(
                feature_offsets < rotary_dim,
                feature_offsets - half_rotary_dim,
                feature_offsets,
            ),
        )
        paired_indices = tl.broadcast_to(
            paired_features[None, None, :],
            (block_m, heads_per_program, head_dim),
        )
        paired = tl.gather(values, paired_indices, axis=2)
        rotated = tl.where(feature_offsets[None, None, :] < half_rotary_dim, -paired, paired)
        rotary_features = feature_offsets < rotary_dim
        if mask_ragged_tail:
            rope_load_mask = (sequence_offsets[:, None, None] < sequence_length) & rotary_features[
                None, None, :
            ]
        else:
            rope_load_mask = rotary_features[None, None, :]
        cos = tl.load(
            cos_ptr + sequence_offsets[:, None, None] * rotary_dim + feature_offsets[None, None, :],
            mask=rope_load_mask,
            other=1.0,
        )
        sin = tl.load(
            sin_ptr + sequence_offsets[:, None, None] * rotary_dim + feature_offsets[None, None, :],
            mask=rope_load_mask,
            other=0.0,
        )
        rotary = values * cos + rotated * sin
        values = tl.where(
            rotary_features[None, None, :],
            rotary,
            values,
        )
    return values


@triton.jit
def _projection_tile_ids(group_m: tl.constexpr):
    """Optionally group row/head tiles for reuse without changing the launch grid."""
    row, head = tl.program_id(0), tl.program_id(1)
    if group_m:
        rows, heads = tl.num_programs(0), tl.num_programs(1)
        program = row + head * rows
        group = program // (group_m * heads)
        first_row = group * group_m
        group_rows = tl.minimum(rows - first_row, group_m)
        within_group = program % (group_m * heads)
        row = first_row + within_group % group_rows
        head = within_group // group_rows
    return row, head


@triton.jit
def _project_tile(
    input_ptr,
    input_scale_ptr,
    weight_ptr,
    weight_scale_ptr,
    row_offsets,
    weight_offsets,
    rows,
    input_features: tl.constexpr,
    output_features: tl.constexpr,
    aligned_projection: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
    bias_ptr=None,
):
    """Return an FP32 ConvRot projection tile with optional bias, before transforms."""
    projection = convrot_int8_kernels.scaled_int8_matmul(
        input_ptr,
        weight_ptr,
        input_scale_ptr,
        weight_scale_ptr,
        row_offsets,
        weight_offsets,
        rows,
        output_features,
        input_features,
        block_m,
        block_n,
        block_k,
        aligned_projection,
    )
    if bias_ptr is not None:
        bias = tl.load(bias_ptr + weight_offsets, weight_offsets < output_features, 0).to(
            tl.float32
        )
        projection += bias[None, :]
    return projection


@triton.jit
def _project_rmsnorm_rope_tile(
    input_ptr,
    input_scale_ptr,
    weight_ptr,
    weight_scale_ptr,
    norm_weight_ptr,
    cos_ptr,
    sin_ptr,
    row_offsets,
    weight_offsets,
    sequence_offsets,
    rows,
    sequence_length,
    input_features: tl.constexpr,
    output_features: tl.constexpr,
    heads_per_program: tl.constexpr,
    head_dim: tl.constexpr,
    rotary_dim: tl.constexpr,
    norm_epsilon: tl.constexpr,
    aligned_projection: tl.constexpr,
    mask_ragged_tail: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
    round_rsqrt_to_nearest: tl.constexpr = False,
    bias_ptr=None,
):
    """Return one FP32 optionally normalized and rotated projection tile."""
    projection = _project_tile(
        input_ptr,
        input_scale_ptr,
        weight_ptr,
        weight_scale_ptr,
        row_offsets,
        weight_offsets,
        rows,
        input_features,
        output_features,
        aligned_projection,
        block_m,
        block_n,
        block_k,
        bias_ptr=bias_ptr,
    )
    projection = tl.reshape(projection, (block_m, heads_per_program, head_dim))
    return _rmsnorm_rope_tile(
        projection,
        norm_weight_ptr,
        cos_ptr,
        sin_ptr,
        sequence_offsets,
        sequence_length,
        heads_per_program,
        head_dim,
        rotary_dim,
        norm_epsilon,
        mask_ragged_tail,
        block_m,
        round_rsqrt_to_nearest,
    )


@triton.jit
def _assert_sparse_tile_contract(
    heads_per_program: tl.constexpr,
    head_dim: tl.constexpr,
    block_n: tl.constexpr,
    rotary_dim: tl.constexpr = 0,
    validate_rotary: tl.constexpr = False,
):
    tl.static_assert(heads_per_program == 1 or heads_per_program == 2)  # noqa: PLR1714
    tl.static_assert(block_n == heads_per_program * head_dim)
    tl.static_assert(head_dim == 64 or head_dim == 128)  # noqa: PLR1714
    if validate_rotary:
        tl.static_assert(rotary_dim <= head_dim)
        tl.static_assert(rotary_dim % 2 == 0)


@triton.jit
def int8_piper_project_query_kernel(
    input_ptr,
    input_scale_ptr,
    weight_ptr,
    weight_scale_ptr,
    norm_weight_ptr,
    cos_ptr,
    sin_ptr,
    query_ptr,
    query_scale_ptr,
    query_summary_ptr,
    block_lengths_ptr,
    rows,
    chunk_start,
    chunk_rows,
    logical_sequence_length,
    query_sequence_end,
    storage_sequence_length,
    input_features: tl.constexpr,
    heads: tl.constexpr,
    heads_per_program: tl.constexpr,
    head_dim: tl.constexpr,
    rotary_dim: tl.constexpr,
    norm_epsilon: tl.constexpr,
    softmax_scale: tl.constexpr,
    mean_pool_summary: tl.constexpr,
    mask_block_lengths: tl.constexpr,
    mask_ragged_tail: tl.constexpr,
    aligned_projection: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
    round_rsqrt_to_nearest: tl.constexpr = False,
    group_m: tl.constexpr = 0,
    bias_ptr=None,
    emit_summaries: tl.constexpr = True,
):
    """Project a Q64 tile and emit per-token INT8 queries plus route summaries."""
    tl.static_assert(block_m == 64)
    _assert_sparse_tile_contract(heads_per_program, head_dim, block_n, rotary_dim, True)

    storage_query_block, head_block = _projection_tile_ids(group_m)
    if mask_ragged_tail:
        storage_query_block = chunk_rows // block_m
    global_query_block = chunk_start // block_m + storage_query_block
    batch = tl.program_id(2)
    storage_sequence_offsets = storage_query_block * block_m + tl.arange(0, block_m)
    global_sequence_offsets = chunk_start + storage_sequence_offsets
    row_offsets = batch * logical_sequence_length + global_sequence_offsets
    projection_feature_offsets = tl.arange(0, block_n)
    head_offsets = head_block * heads_per_program + tl.arange(0, heads_per_program)
    weight_offsets = head_block * block_n + projection_feature_offsets
    rope = _project_rmsnorm_rope_tile(
        input_ptr,
        input_scale_ptr,
        weight_ptr,
        weight_scale_ptr,
        norm_weight_ptr,
        cos_ptr,
        sin_ptr,
        row_offsets,
        weight_offsets,
        global_sequence_offsets,
        rows,
        query_sequence_end,
        input_features,
        heads * head_dim,
        heads_per_program,
        head_dim,
        rotary_dim,
        norm_epsilon,
        aligned_projection,
        mask_ragged_tail,
        block_m,
        block_n,
        block_k,
        round_rsqrt_to_nearest,
        bias_ptr=bias_ptr,
    )

    piper_tile_ops.store_query_tile(
        rope,
        query_ptr,
        query_scale_ptr,
        query_summary_ptr,
        block_lengths_ptr,
        batch,
        heads,
        head_offsets,
        global_sequence_offsets,
        storage_sequence_offsets,
        query_sequence_end,
        storage_sequence_length,
        global_query_block,
        storage_query_block,
        softmax_scale,
        mean_pool_summary,
        mask_block_lengths,
        mask_ragged_tail,
        heads_per_program,
        head_dim,
        block_m,
        emit_summaries=emit_summaries,
    )


@triton.jit
def int8_piper_project_key_kernel(
    input_ptr,
    input_scale_ptr,
    weight_ptr,
    weight_scale_ptr,
    norm_weight_ptr,
    cos_ptr,
    sin_ptr,
    key_ptr,
    key_scale_ptr,
    key_center_ptr,
    key_center_scale_ptr,
    key_summary_ptr,
    key_aux_ptr,
    block_lengths_ptr,
    rows,
    logical_sequence_length,
    storage_sequence_length,
    row_block_offset,
    input_features: tl.constexpr,
    heads: tl.constexpr,
    heads_per_program: tl.constexpr,
    head_dim: tl.constexpr,
    rotary_dim: tl.constexpr,
    norm_epsilon: tl.constexpr,
    mean_pool_summary: tl.constexpr,
    mask_block_lengths: tl.constexpr,
    mask_ragged_tail: tl.constexpr,
    aligned_projection: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
    round_rsqrt_to_nearest: tl.constexpr = False,
    group_m: tl.constexpr = 0,
    bias_ptr=None,
    emit_summaries: tl.constexpr = True,
):
    """Project K tiles and emit K64-centered INT8 keys, scales, centers, and route summaries."""
    tl.static_assert(block_m % _JIT_VALUE_TILE_ROWS == 0)
    _assert_sparse_tile_contract(heads_per_program, head_dim, block_n, rotary_dim, True)

    row_block, head_block = _projection_tile_ids(group_m)
    row_block += row_block_offset
    batch = tl.program_id(2)
    sequence_offsets = row_block * block_m + tl.arange(0, block_m)
    row_offsets = batch * logical_sequence_length + sequence_offsets
    projection_feature_offsets = tl.arange(0, block_n)
    head_offsets = head_block * heads_per_program + tl.arange(0, heads_per_program)
    weight_offsets = head_block * block_n + projection_feature_offsets
    rope = _project_rmsnorm_rope_tile(
        input_ptr,
        input_scale_ptr,
        weight_ptr,
        weight_scale_ptr,
        norm_weight_ptr,
        cos_ptr,
        sin_ptr,
        row_offsets,
        weight_offsets,
        sequence_offsets,
        rows,
        logical_sequence_length,
        input_features,
        heads * head_dim,
        heads_per_program,
        head_dim,
        rotary_dim,
        norm_epsilon,
        aligned_projection,
        mask_ragged_tail,
        block_m,
        block_n,
        block_k,
        round_rsqrt_to_nearest,
        bias_ptr=bias_ptr,
    )
    piper_tile_ops.store_key_tile(
        rope,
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
        mean_pool_summary,
        mask_block_lengths,
        heads_per_program,
        head_dim,
        block_m,
        _JIT_VALUE_TILE_ROWS,
        emit_summaries=emit_summaries,
    )


@triton.jit
def int8_piper_project_value_kernel(
    input_ptr,
    input_scale_ptr,
    weight_ptr,
    weight_scale_ptr,
    value_ptr,
    value_scale_ptr,
    value_mean_ptr,
    block_lengths_ptr,
    rows,
    logical_sequence_length,
    storage_sequence_length,
    row_block_offset,
    input_features: tl.constexpr,
    heads: tl.constexpr,
    heads_per_program: tl.constexpr,
    head_dim: tl.constexpr,
    aligned_projection: tl.constexpr,
    mask_block_lengths: tl.constexpr,
    packed_amd: tl.constexpr = False,
    block_m: tl.constexpr = 64,
    block_n: tl.constexpr = 128,
    block_k: tl.constexpr = 64,
    group_m: tl.constexpr = 0,
    bias_ptr=None,
):
    """Project one or two heads over whole K64 tiles and emit sparse Piper's V format."""
    tl.static_assert(block_m % _JIT_VALUE_TILE_ROWS == 0)
    _assert_sparse_tile_contract(heads_per_program, head_dim, block_n)

    row_block, head_block = _projection_tile_ids(group_m)
    row_block += row_block_offset
    batch = tl.program_id(2)
    sequence_offsets = row_block * block_m + tl.arange(0, block_m)
    row_offsets = batch * logical_sequence_length + sequence_offsets
    projection_feature_offsets = tl.arange(0, block_n)
    head_offsets = head_block * heads_per_program + tl.arange(0, heads_per_program)
    weight_offsets = head_block * block_n + projection_feature_offsets
    projection = _project_tile(
        input_ptr,
        input_scale_ptr,
        weight_ptr,
        weight_scale_ptr,
        row_offsets,
        weight_offsets,
        rows,
        input_features,
        heads * head_dim,
        aligned_projection,
        block_m,
        block_n,
        block_k,
        bias_ptr=bias_ptr,
    )
    projection = tl.reshape(projection, (block_m, heads_per_program, head_dim))
    piper_tile_ops.store_value_tile(
        projection,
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
        mask_block_lengths,
        heads_per_program,
        head_dim,
        block_m,
        _JIT_VALUE_TILE_ROWS,
        packed_amd,
    )


__all__ = [
    "int8_piper_project_key_kernel",
    "int8_piper_project_query_kernel",
    "int8_piper_project_value_kernel",
]
