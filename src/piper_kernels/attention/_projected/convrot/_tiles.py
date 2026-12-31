"""Pure Triton JIT tile projection, RMSNorm, and split-half RoPE helpers."""

# Triton JIT launch options and constexpr parameters are not ordinary Python types.
# pyright: reportArgumentType=false, reportCallIssue=false, reportGeneralTypeIssues=false

from __future__ import annotations

import triton
import triton.language as tl
from triton.language.extra import libdevice

from piper_kernels.ops._linear.convrot.int8.kernels import gemm as convrot_int8_kernels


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
def projection_tile_ids(group_m: tl.constexpr):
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
def project_tile(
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
def project_rmsnorm_rope_tile(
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
    projection = project_tile(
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
