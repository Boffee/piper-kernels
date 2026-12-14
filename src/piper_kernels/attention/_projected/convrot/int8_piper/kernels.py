"""Pure Triton GPU compute kernels for dense ConvRot INT8 Piper Q/K/V projections."""

# Triton JIT parameters and constexpr args are not ordinary Python runtime types.
# pyright: reportCallIssue=false, reportArgumentType=false, reportGeneralTypeIssues=false
# pyright: reportAssignmentType=false, reportAttributeAccessIssue=false

import triton
import triton.language as tl

from piper_kernels.attention._kernels.piper.kernels import pack_amd_wmma_token
from piper_kernels.attention._kernels.qk_quantization.int8.sage import kernels as qk_quantization
from piper_kernels.attention._piper.kernels import quantization as _piper_quantization

from .._tiles import project_rmsnorm_rope_tile, project_tile, projection_tile_ids

_CHUNK_ROWS = 1024
_TL_CHUNK_ROWS = tl.constexpr(_CHUNK_ROWS)
_MEAN_TILE_ROWS = tl.constexpr(64)


@triton.jit(do_not_specialize=["sequence_length", "chunk_count"])
def int8_piper_chunk_dequantized_input_mean_kernel(
    input_ptr,
    input_scale_ptr,
    chunk_mean_ptr,
    sequence_length,
    chunk_count,
    input_features: tl.constexpr,
    block_k: tl.constexpr,
):
    """Reduce one 1024-token chunk of dequantized ConvRot input rows per CTA."""
    chunk = tl.program_id(0).to(tl.int64)
    feature_block = tl.program_id(1).to(tl.int64)
    batch = tl.program_id(2).to(tl.int64)
    chunk_start = chunk * _TL_CHUNK_ROWS
    valid_count = tl.minimum(_TL_CHUNK_ROWS, sequence_length - chunk_start)
    active_tiles = tl.cdiv(valid_count, _MEAN_TILE_ROWS)
    feature_offsets = feature_block * block_k + tl.arange(0, block_k)
    valid_features = feature_offsets < input_features
    row_offsets = tl.arange(0, _MEAN_TILE_ROWS)
    accumulator = tl.zeros((block_k,), dtype=tl.float32)
    for tile_idx in tl.range(0, active_tiles, disable_licm=True):
        rows = chunk_start + tile_idx * _MEAN_TILE_ROWS + row_offsets
        valid_rows = rows < sequence_length
        values = tl.load(
            input_ptr
            + (batch * sequence_length + rows[:, None]) * input_features
            + feature_offsets[None, :],
            mask=valid_rows[:, None] & valid_features[None, :],
            other=0,
        ).to(tl.float32)
        scales = tl.load(
            input_scale_ptr + batch * sequence_length + rows,
            mask=valid_rows,
            other=0.0,
        )
        accumulator += tl.sum(values * scales[:, None], axis=0)
    mean = accumulator / tl.maximum(valid_count, 1).to(tl.float32)
    tl.store(
        chunk_mean_ptr + (batch * chunk_count + chunk) * input_features + feature_offsets,
        mean,
        mask=valid_features,
    )


@triton.jit(do_not_specialize=["chunk_count"])
def int8_piper_project_prepared_chunk_means_kernel(
    chunk_mean_ptr,
    weight_ptr,
    weight_scale_ptr,
    value_mean_ptr,
    chunk_count,
    input_features: tl.constexpr,
    output_features: tl.constexpr,
    heads: tl.constexpr,
    head_dim: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
    bias_ptr=None,
):
    """Project each 1024-token input mean directly into ``value_mean[B, H, C, D]``."""
    output_block = tl.program_id(0)
    chunk = tl.program_id(1).to(tl.int64)
    batch = tl.program_id(2).to(tl.int64)
    output_offsets = output_block * block_n + tl.arange(0, block_n)
    feature_offsets = tl.arange(0, block_k)
    input_base = chunk_mean_ptr + (batch * chunk_count + chunk) * input_features
    accumulator = tl.zeros((block_n,), dtype=tl.float32)
    for feature_block in range(tl.cdiv(input_features, block_k)):
        remaining_features = input_features - feature_block * block_k
        represented_mean = tl.load(
            input_base + feature_block * block_k + feature_offsets,
            mask=feature_offsets < remaining_features,
            other=0.0,
        )
        weight = tl.load(
            weight_ptr
            + output_offsets[:, None] * input_features
            + feature_block * block_k
            + feature_offsets[None, :],
            mask=(output_offsets[:, None] < output_features)
            & (feature_offsets[None, :] < remaining_features),
            other=0,
        ).to(tl.float32)
        accumulator += tl.sum(weight * represented_mean[None, :], axis=1)
    weight_scale = tl.load(
        weight_scale_ptr + output_offsets,
        mask=output_offsets < output_features,
        other=0.0,
    )
    projected_mean = accumulator * weight_scale
    if bias_ptr is not None:
        projected_mean += tl.load(
            bias_ptr + output_offsets, output_offsets < output_features, 0
        ).to(tl.float32)
    head_offsets = output_offsets // head_dim
    dim_offsets = output_offsets % head_dim
    out_offsets = (
        (batch * heads + head_offsets.to(tl.int64)) * chunk_count + chunk
    ) * head_dim + dim_offsets
    tl.store(
        value_mean_ptr + out_offsets,
        projected_mean,
        mask=output_offsets < output_features,
    )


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
    row_block_offset,
    chunk_start,
    chunk_rows,
    sequence_length,
    storage_length,
    batch_size,
    input_features: tl.constexpr,
    heads: tl.constexpr,
    head_dim: tl.constexpr,
    rotary_dim: tl.constexpr,
    norm_epsilon: tl.constexpr,
    softmax_scale: tl.constexpr,
    heads_per_program: tl.constexpr,
    block_k: tl.constexpr,
    group_m: tl.constexpr,
    round_rsqrt_to_nearest: tl.constexpr,
    aligned_projection: tl.constexpr,
    mask_ragged_tail: tl.constexpr,
    per_thread_scales: tl.constexpr,
    bias_ptr=None,
):
    """Project a Q window tile and emit INT8 Q rows with Q32 or per-row scales."""
    block_m: tl.constexpr = 64
    block_n: tl.constexpr = heads_per_program * head_dim
    row_block, head_block = projection_tile_ids(group_m)
    row_block += row_block_offset
    batch = tl.program_id(2)
    sequence_offsets = row_block * block_m + tl.arange(0, block_m)
    head_offsets = head_block * heads_per_program + tl.arange(0, heads_per_program)
    weight_offsets = head_block * block_n + tl.arange(0, block_n)
    transformed = project_rmsnorm_rope_tile(
        input_ptr,
        input_scale_ptr,
        weight_ptr,
        weight_scale_ptr,
        norm_weight_ptr,
        cos_ptr,
        sin_ptr,
        batch * sequence_length + chunk_start + sequence_offsets,
        weight_offsets,
        chunk_start + sequence_offsets,
        batch_size * sequence_length,
        sequence_length,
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
    group_offsets = tl.arange(0, 2)
    if per_thread_scales:
        # Each row stores the scale of its per-thread group.
        row_valid = head_offsets[:, None] < heads
        if mask_ragged_tail:
            transformed = tl.where(
                sequence_offsets[:, None, None] < chunk_rows,
                transformed,
                0.0,
            )
            row_valid = row_valid & (sequence_offsets[None, :] < chunk_rows)
        quantized, scale = qk_quantization.quantize_query_per_thread_tile(
            transformed,
            row_valid,
            softmax_scale,
            heads_per_program,
            head_dim,
            block_m,
        )
    else:
        group_valid = head_offsets[:, None] < heads
        if mask_ragged_tail:
            transformed = tl.where(
                sequence_offsets[:, None, None] < chunk_rows,
                transformed,
                0.0,
            )
            group_valid = group_valid & (
                row_block * block_m + group_offsets[None, :] * 32 < chunk_rows
            )
        quantized, scale = qk_quantization.quantize_query_tile(
            transformed,
            group_valid,
            softmax_scale,
            heads_per_program,
            head_dim,
            block_m,
            32,
        )
    batch_heads = batch * heads + head_offsets.to(tl.int64)
    query_offsets = (
        batch_heads[:, None, None] * storage_length * head_dim
        + sequence_offsets[None, :, None] * head_dim
        + tl.arange(0, head_dim)[None, None, :]
    )
    tl.store(query_ptr + query_offsets, quantized, mask=head_offsets[:, None, None] < heads)
    if per_thread_scales:
        scale_offsets = batch_heads[:, None] * storage_length + sequence_offsets[None, :]
    else:
        scale_offsets = (
            batch_heads[:, None] * (storage_length // 32) + row_block * 2 + group_offsets[None, :]
        )
    tl.store(query_scale_ptr + scale_offsets, scale, mask=head_offsets[:, None] < heads)


@triton.jit
def int8_piper_project_key_kernel(
    input_ptr,
    input_scale_ptr,
    weight_ptr,
    weight_scale_ptr,
    norm_weight_ptr,
    cos_ptr,
    sin_ptr,
    stored_ptr,
    rows,
    sequence_length,
    row_block_offset,
    input_features: tl.constexpr,
    heads: tl.constexpr,
    heads_per_program: tl.constexpr,
    head_dim: tl.constexpr,
    rotary_dim: tl.constexpr,
    norm_epsilon: tl.constexpr,
    aligned_projection: tl.constexpr,
    mask_ragged_tail: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
    round_rsqrt_to_nearest: tl.constexpr,
    group_m: tl.constexpr,
    bias_ptr=None,
):
    """Project RMSNorm/RoPE K rows into BF16 storage for K1024 chunk quantization."""
    row_block, head_block = projection_tile_ids(group_m)
    row_block += row_block_offset
    batch = tl.program_id(2)
    sequence_offsets = row_block * block_m + tl.arange(0, block_m)
    head_offsets = head_block * heads_per_program + tl.arange(0, heads_per_program)
    feature_offsets = tl.arange(0, head_dim)
    weight_offsets = head_block * block_n + tl.arange(0, block_n)
    transformed = project_rmsnorm_rope_tile(
        input_ptr,
        input_scale_ptr,
        weight_ptr,
        weight_scale_ptr,
        norm_weight_ptr,
        cos_ptr,
        sin_ptr,
        batch * sequence_length + sequence_offsets,
        weight_offsets,
        sequence_offsets,
        rows,
        sequence_length,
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
    stored = tl.permute(transformed, (1, 0, 2)).to(tl.bfloat16)
    batch_heads = batch * heads + head_offsets.to(tl.int64)
    offsets = (
        batch_heads[:, None, None] * sequence_length * head_dim
        + sequence_offsets[None, :, None].to(tl.int64) * head_dim
        + feature_offsets[None, None, :]
    )
    tl.store(
        stored_ptr + offsets,
        stored,
        (head_offsets[:, None, None] < heads) & (sequence_offsets[None, :, None] < sequence_length),
    )


@triton.jit(do_not_specialize=["sequence_length", "storage_length", "chunk_count"])
def int8_piper_project_value_kernel(
    input_ptr,
    input_scale_ptr,
    weight_ptr,
    weight_scale_ptr,
    mean_ptr,
    value_ptr,
    multiplier_ptr,
    bias_ptr,
    sequence_length,
    storage_length,
    chunk_count,
    batch_size,
    row_block_offset,
    input_features: tl.constexpr,
    heads: tl.constexpr,
    head_dim: tl.constexpr,
    heads_per_program: tl.constexpr,
    block_k: tl.constexpr,
    group_m: tl.constexpr,
    packed_amd: tl.constexpr,
    aligned_projection: tl.constexpr,
):
    """Project V tiles, subtract V1024 chunk means, and emit transposed/packed INT8 codes."""
    block_m: tl.constexpr = 64
    block_n: tl.constexpr = heads_per_program * head_dim
    row_block, head_block = projection_tile_ids(group_m)
    row_block += row_block_offset
    batch = tl.program_id(2)
    rows = row_block * block_m + tl.arange(0, block_m)
    features = head_block * block_n + tl.arange(0, block_n)
    value = project_tile(
        input_ptr,
        input_scale_ptr,
        weight_ptr,
        weight_scale_ptr,
        batch * sequence_length + rows,
        features,
        batch_size * sequence_length,
        input_features,
        heads * head_dim,
        aligned_projection,
        block_m,
        block_n,
        block_k,
        bias_ptr=bias_ptr,
    )
    head_offsets = head_block * heads_per_program + tl.arange(0, heads_per_program)
    dim = tl.arange(0, head_dim)
    chunk = (row_block * block_m) // 1024
    mean_offsets = (
        (batch * heads + head_offsets[:, None].to(tl.int64)) * chunk_count.to(tl.int64)
        + chunk.to(tl.int64)
    ) * head_dim + dim[None, :]
    mean = tl.load(mean_ptr + mean_offsets, head_offsets[:, None] < heads, 0.0)
    value_3d = value.reshape((block_m, heads_per_program, head_dim)) - mean[None, :, :]
    value_3d = tl.where(rows[:, None, None] < sequence_length, value_3d, 0.0)
    scale_floor_per_head = tl.max(tl.abs(mean), axis=1) * _piper_quantization.VALUE_MEAN_SCALE_FLOOR
    scale_floor = tl.broadcast_to(
        scale_floor_per_head[None, :], (block_m, heads_per_program)
    ).reshape((block_m * heads_per_program,))
    codes, scales = _piper_quantization.quantize_value_rows(
        value_3d.reshape((block_m * heads_per_program, head_dim)),
        scale_floor=scale_floor,
    )
    codes = codes.reshape((block_m, heads_per_program, head_dim)).permute((1, 0, 2))
    scales = scales.reshape((block_m, heads_per_program)).T
    batch_heads = batch * heads + head_offsets.to(tl.int64)
    if packed_amd:
        packed_token = pack_amd_wmma_token(tl.arange(0, block_m))
        offsets = (
            (batch_heads[:, None, None] * (storage_length // 64) + row_block) * head_dim * 64
            + dim[None, None, :] * 64
            + packed_token[None, :, None]
        )
    else:
        offsets = (
            batch_heads[:, None, None] * head_dim + dim[None, None, :]
        ) * storage_length + rows[None, :, None]
    tl.store(value_ptr + offsets, codes, head_offsets[:, None, None] < heads)
    metadata = batch_heads[:, None] * storage_length + rows[None, :]
    tl.store(multiplier_ptr + metadata, scales * 255.0, head_offsets[:, None] < heads)


__all__ = [
    "int8_piper_chunk_dequantized_input_mean_kernel",
    "int8_piper_project_key_kernel",
    "int8_piper_project_prepared_chunk_means_kernel",
    "int8_piper_project_query_kernel",
    "int8_piper_project_value_kernel",
]
