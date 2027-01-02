"""Vectorized 8-warp RDNA4 Gluon quantization helpers for Piper Attention preparation."""

# Gluon device parameters, layouts, and static tuples are not Python runtime values.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false
# pyright: reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false
# pyright: reportOperatorIssue=false

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from piper_kernels._triton.primitives import round_to_int8
from piper_kernels.attention._kernels.piper._amd.quantization import (
    GL_D64_NORM,
    GL_D128_NORM,
    GL_D256_NORM,
    GL_LOG2_E,
    GL_P_UINT8_RANGE,
    GL_TILE_ROWS,
    GL_TILE_ROWS_F32,
    GL_VALUE_MEAN_SCALE_FLOOR,
    VALUE_STORE_LAYOUT,
    compute_hadamard_signs,
)
from piper_kernels.attention._kernels.piper.kernels import piper_int8_scale

VALUE_256_STORE_LAYOUT = gl.constexpr(gl.BlockedLayout([1, 8], [8, 4], [8, 1], [1, 0]))

# Coalesced [64, 128] tile layout (8 wave32 warps, 8 contiguous columns per register block -> b128).
VEC_TILE_LAYOUT = gl.constexpr(
    gl.DistributedLinearLayout(
        reg_bases=[[0, 1], [0, 2], [0, 4], [1, 0], [2, 0]],
        lane_bases=[[0, 8], [0, 16], [0, 32], [0, 64], [4, 0]],
        warp_bases=[[8, 0], [16, 0], [32, 0]],
        block_bases=[],
        shape=[64, 128],
    )
)
# Coalesced [32, 256] tile layout for D=256 (8 wave32 warps; 32 lanes span D=256 for zero-LDS ops).
VEC_TILE_256_LAYOUT = gl.constexpr(
    gl.DistributedLinearLayout(
        reg_bases=[[0, 1], [0, 2], [0, 4], [1, 0], [2, 0]],
        lane_bases=[[0, 8], [0, 16], [0, 32], [0, 64], [0, 128]],
        warp_bases=[[4, 0], [8, 0], [16, 0]],
        block_bases=[],
        shape=[32, 256],
    )
)
MEAN_BCAST_LAYOUT = gl.constexpr(
    gl.DistributedLinearLayout(
        reg_bases=[[0, 1], [0, 2], [0, 4], [1, 0], [2, 0]],
        lane_bases=[[0, 8], [0, 16], [0, 32], [0, 64], [4, 0]],
        warp_bases=[[0, 0], [0, 0], [0, 0]],
        block_bases=[],
        shape=[8, 128],
    )
)
MINMAX_REDUCE_LAYOUT = gl.constexpr(
    gl.DistributedLinearLayout(
        reg_bases=[[0, 1, 0], [0, 2, 0], [0, 4, 0], [1, 0, 0]],
        lane_bases=[[0, 0, 1], [0, 0, 2], [0, 0, 4], [0, 0, 8], [0, 0, 0]],
        warp_bases=[[0, 0, 16], [0, 0, 32], [0, 0, 64]],
        block_bases=[],
        shape=[2, 8, 128],
    )
)

PREP_COMMON_DO_NOT_SPECIALIZE = (
    "logical_sequence_length",
    "storage_tiles",
    "stride_b",
    "stride_h",
    "stride_n",
    "heads",
    "heads_inner",
)
PREP_QK_DO_NOT_SPECIALIZE = (
    *PREP_COMMON_DO_NOT_SPECIALIZE,
    "norm_eps",
    "rotary_dim",
)

_SWIZZLE_SWAP_ASM = gl.constexpr(
    tuple(
        "\n\t".join(
            [f"ds_swizzle_b32 ${i}, ${i + 8} offset:{spec}" for i in range(8)]
            # LLVM SIInsertWaitcnts does not track DS_CNT across INLINEASM.
            + ["s_wait_dscnt 0x0"]
        )
        for spec in (
            "swizzle(SWAP,1)",
            "swizzle(SWAP,2)",
            "swizzle(SWAP,4)",
            "swizzle(SWAP,8)",
            "0x401f",
        )
    )
)
_SWIZZLE_SWAP_CONSTRAINTS = gl.constexpr(",".join(["=&v"] * 8 + ["v"] * 8))


@gluon.jit
def resolve_vec_tile_ids(heads, heads_inner, head_dim: gl.constexpr):
    """Decode ``(batch_index, tile_index, head_base, batch_head_index)`` from grid IDs."""
    program_id_0 = gl.program_id(0)
    program_id_1 = gl.program_id(1)
    batch_index = gl.program_id(2)
    heads_per_program: gl.constexpr = 2 if head_dim == 64 else 1
    column_block = gl.where(heads_inner != 0, program_id_0, program_id_1)
    tile_index = gl.where(heads_inner != 0, program_id_1, program_id_0)
    head_base = column_block * heads_per_program
    batch_head_index = batch_index * heads + head_base
    return batch_index, tile_index, head_base, batch_head_index


@gluon.jit
def load_tile_vec(
    input_ptr,
    batch_index,
    head_base,
    tile_index,
    stride_b,
    stride_h,
    stride_n,
    block_lengths_ptr,
    logical_sequence_length,
    heads,
    head_dim: gl.constexpr,
    mask_block_lengths: gl.constexpr,
    mask_rows: gl.constexpr,
    mask_heads: gl.constexpr,
    aligned_16b: gl.constexpr,
    half_idx=0,
    block_length_offset=0,
):
    """Load one ``[64, 128]`` (D<=128) or ``[32, 256]`` (D=256 half) tile."""
    tile_rows: gl.constexpr = 32 if head_dim == 256 else 64
    tile_cols: gl.constexpr = 256 if head_dim == 256 else 128
    tile_layout: gl.constexpr = VEC_TILE_256_LAYOUT if head_dim == 256 else VEC_TILE_LAYOUT
    rows_local = gl.arange(0, tile_rows, gl.SliceLayout(1, tile_layout))
    columns = gl.arange(0, tile_cols, gl.SliceLayout(0, tile_layout))
    sequence_rows = tile_index.to(gl.int64) * GL_TILE_ROWS + half_idx * 32 + rows_local

    if head_dim == 64:
        local_head = columns // 64
        features = columns % 64
        offsets = (
            batch_index.to(gl.int64) * stride_b
            + (head_base + local_head[None, :]).to(gl.int64) * stride_h
            + sequence_rows[:, None] * stride_n
            + features[None, :]
        )
    else:
        offsets = (
            batch_index.to(gl.int64) * stride_b
            + head_base.to(gl.int64) * stride_h
            + sequence_rows[:, None] * stride_n
            + columns[None, :]
        )

    if aligned_16b:
        ptrs = gl.max_contiguous(gl.multiple_of(input_ptr + offsets, [1, 16]), [1, 8])
    else:
        ptrs = input_ptr + offsets

    if mask_rows:
        if mask_block_lengths:
            block_length = gl.load(block_lengths_ptr + tile_index + block_length_offset)
            row_valid = ((half_idx * 32 + rows_local) < block_length) & (
                sequence_rows < logical_sequence_length
            )
        else:
            row_valid = sequence_rows < logical_sequence_length
        if mask_heads and head_dim == 64:
            head_valid = (head_base + (columns // 64)) < heads
            valid_mask = row_valid[:, None] & head_valid[None, :]
        else:
            valid_mask = row_valid[:, None]
        values = gl.load(ptrs, mask=valid_mask, other=0.0).to(gl.float32)
    else:
        row_valid = gl.full([tile_rows], True, gl.int1, gl.SliceLayout(1, tile_layout))
        if mask_heads and head_dim == 64:
            head_valid = (head_base + (columns // 64)) < heads
            values = gl.load(ptrs, mask=head_valid[None, :], other=0.0).to(gl.float32)
        else:
            values = gl.load(ptrs).to(gl.float32)
    return values, row_valid


@gluon.jit
def reduce_column_minmax_vec(
    values,
    row_valid,
    mask_rows: gl.constexpr,
    broadcast_to_tile: gl.constexpr,
    head_dim: gl.constexpr = 128,
):
    """Reduce ``[64, 128]`` or ``[32, 256]`` across 8 warps into per-column ``(max, min)``."""
    if head_dim == 256:
        if mask_rows:
            valid = gl.convert_layout(row_valid, gl.SliceLayout(1, values.type.layout))
            inf_pad = gl.where(valid[:, None], 0.0, float("inf"))
            warp_max = gl.max(gl.reshape(values - inf_pad, [8, 4, 256]), axis=1)
            warp_min = gl.min(gl.reshape(values + inf_pad, [8, 4, 256]), axis=1)
        else:
            grouped = gl.reshape(values, [8, 4, 256])
            warp_max = gl.max(grouped, axis=1)
            warp_min = gl.min(grouped, axis=1)
        col_max = gl.max(warp_max, axis=0)
        col_min = gl.min(warp_min, axis=0)
        if broadcast_to_tile:
            tile_row_layout: gl.constexpr = gl.SliceLayout(0, VEC_TILE_256_LAYOUT)
            col_max = gl.convert_layout(col_max, tile_row_layout)
            col_min = gl.convert_layout(col_min, tile_row_layout)
        return col_max, col_min
    else:
        if mask_rows:
            valid = gl.convert_layout(row_valid, gl.SliceLayout(1, values.type.layout))
            inf_pad = gl.where(valid[:, None], 0.0, float("inf"))
            max_input = gl.reshape(values - inf_pad, [8, 8, 128])
            min_input = gl.reshape(values + inf_pad, [8, 8, 128])
            warp_max = gl.max(max_input, axis=1)
            warp_min = gl.min(min_input, axis=1)
        else:
            grouped = gl.reshape(values, [8, 8, 128])
            warp_max = gl.max(grouped, axis=1)
            warp_min = gl.min(grouped, axis=1)

        packed = gl.permute(gl.join(warp_max, warp_min), [2, 0, 1])
        per_column = gl.convert_layout(packed, MINMAX_REDUCE_LAYOUT)
        reg_max, reg_min = gl.split(gl.permute(per_column, [1, 2, 0]))
        col_max = gl.max(reg_max, axis=0)
        col_min = gl.min(reg_min, axis=0)
        if broadcast_to_tile:
            tile_row_layout: gl.constexpr = gl.SliceLayout(0, VEC_TILE_LAYOUT)
            col_max = gl.convert_layout(col_max, tile_row_layout)
            col_min = gl.convert_layout(col_min, tile_row_layout)
        return col_max, col_min


@gluon.jit
def reduce_column_mean_vec(values, valid_count_f32, head_dim: gl.constexpr = 128):
    """Compute exact columnwise mean of zero-padded ``[64, 128]`` or ``[32, 256]`` tile."""
    if head_dim == 256:
        warp_sum = gl.sum(gl.reshape(values, [8, 4, 256]), axis=1)
        return gl.div_rn(gl.sum(warp_sum, axis=0), valid_count_f32)
    else:
        warp_sum = gl.sum(gl.reshape(values, [8, 8, 128]), axis=1)
        per_column = gl.convert_layout(warp_sum, MEAN_BCAST_LAYOUT)
        return gl.div_rn(gl.sum(per_column, axis=0), valid_count_f32)


@gluon.jit
def _swizzle_swap(values, stage_index: gl.constexpr):
    """Wave32 intra-lane exchange via batched ``ds_swizzle_b32`` + explicit DS wait."""
    return gl.inline_asm_elementwise(
        asm=_SWIZZLE_SWAP_ASM[stage_index],
        constraints=_SWIZZLE_SWAP_CONSTRAINTS,
        args=[values],
        dtype=gl.float32,
        is_pure=True,
        pack=8,
    )


@gluon.jit
def load_and_transform_tile_vec(
    input_ptr,
    batch_index,
    head_base,
    tile_index,
    stride_b,
    stride_h,
    stride_n,
    block_lengths_ptr,
    logical_sequence_length,
    heads,
    norm_weight_ptr,
    cos_ptr,
    sin_ptr,
    norm_eps,
    rotary_dim,
    head_dim: gl.constexpr,
    mask_block_lengths: gl.constexpr,
    mask_rows: gl.constexpr,
    mask_heads: gl.constexpr,
    aligned_16b: gl.constexpr,
    has_norm: gl.constexpr,
    has_norm_weight: gl.constexpr,
    has_rope: gl.constexpr,
    partial_rope: gl.constexpr,
    half_idx=0,
    block_length_offset=0,
):
    """Load one RDNA4 tile and apply optional FP32 RMSNorm and split-half RoPE."""
    values, row_valid = load_tile_vec(
        input_ptr,
        batch_index,
        head_base,
        tile_index,
        stride_b,
        stride_h,
        stride_n,
        block_lengths_ptr,
        logical_sequence_length,
        heads,
        head_dim,
        mask_block_lengths,
        mask_rows,
        mask_heads,
        aligned_16b,
        half_idx,
        block_length_offset,
    )
    if not has_norm and not has_rope:
        return values, row_valid

    tile_rows: gl.constexpr = 32 if head_dim == 256 else 64
    tile_cols: gl.constexpr = 256 if head_dim == 256 else 128
    tile_layout: gl.constexpr = VEC_TILE_256_LAYOUT if head_dim == 256 else VEC_TILE_LAYOUT
    columns = gl.arange(0, tile_cols, gl.SliceLayout(0, tile_layout))
    features = (columns % 64) if head_dim == 64 else columns

    inv_rms = None
    if has_norm:
        if head_dim == 64:
            values_heads = gl.reshape(values, [64, 2, 64])
            inv_rms = gl.rsqrt(
                gl.sum(values_heads * values_heads, axis=2) * (1.0 / 64.0) + norm_eps
            )
            values = gl.reshape(values_heads * inv_rms[:, :, None], [64, 128])
        else:
            inv_head_dim: gl.constexpr = 1.0 / head_dim
            inv_rms = gl.rsqrt(gl.sum(values * values, axis=1) * inv_head_dim + norm_eps)
            values = values * inv_rms[:, None]
        if has_norm_weight:
            norm_w = gl.load(norm_weight_ptr + features).to(gl.float32)
            values = values * norm_w[None, :]

    if has_rope:
        rows_local = gl.arange(0, tile_rows, gl.SliceLayout(1, tile_layout))
        sequence_rows = tile_index.to(gl.int64) * GL_TILE_ROWS + half_idx * 32 + rows_local
        if not partial_rope:
            # Full RoPE (rotary_dim == head_dim): half_dim maps directly onto one wave32 lane bit:
            # D=64 -> lane bit 2 (stage 2), D=128 -> lane bit 3 (stage 3), D=256 -> bit 4 (stage 4).
            full_stage: gl.constexpr = 2 if head_dim == 64 else (3 if head_dim == 128 else 4)
            half_dim: gl.constexpr = head_dim // 2
            peer = _swizzle_swap(values, full_stage)
            rope_offsets = (sequence_rows * head_dim)[:, None] + features[None, :]
            if mask_rows:
                cos = gl.load(
                    cos_ptr + rope_offsets,
                    mask=row_valid[:, None],
                    other=1.0,
                ).to(gl.float32)
            else:
                cos = gl.load(cos_ptr + rope_offsets).to(gl.float32)
            values = values * cos
            if mask_rows:
                sin = gl.load(
                    sin_ptr + rope_offsets,
                    mask=row_valid[:, None],
                    other=0.0,
                ).to(gl.float32)
            else:
                sin = gl.load(sin_ptr + rope_offsets).to(gl.float32)
            rotated = gl.where((features < half_dim)[None, :], -peer, peer)
            values = values + rotated * sin
        else:
            half_rotary = rotary_dim // 2
            in_lo = features < half_rotary
            in_rotary = features < rotary_dim
            rope_mask = (
                (row_valid[:, None] & in_rotary[None, :]) if mask_rows else in_rotary[None, :]
            )
            rope_row = sequence_rows * rotary_dim.to(gl.int64)
            cos = gl.load(
                cos_ptr + rope_row[:, None] + features[None, :],
                mask=rope_mask,
                other=1.0,
            ).to(gl.float32)
            values = gl.where(in_rotary[None, :], values * cos, values)

            paired_features = gl.where(in_lo, features + half_rotary, features - half_rotary)
            in_row = batch_index.to(gl.int64) * stride_b + sequence_rows * stride_n
            if head_dim == 64:
                local_head = columns // 64
                paired_offsets = (
                    in_row[:, None]
                    + (head_base + local_head[None, :]).to(gl.int64) * stride_h
                    + paired_features[None, :]
                )
                if mask_heads:
                    paired_mask = rope_mask & ((head_base + local_head) < heads)[None, :]
                else:
                    paired_mask = rope_mask
            else:
                paired_offsets = (in_row + head_base.to(gl.int64) * stride_h)[
                    :, None
                ] + paired_features[None, :]
                paired_mask = rope_mask
            paired_vals = gl.load(input_ptr + paired_offsets, mask=paired_mask, other=0.0).to(
                gl.float32
            )
            if has_norm:
                if head_dim == 64:
                    paired_vals = gl.reshape(
                        gl.reshape(paired_vals, [64, 2, 64]) * inv_rms[:, :, None],  # pyright: ignore[reportOptionalSubscript]
                        [64, 128],
                    )
                else:
                    paired_vals = paired_vals * inv_rms[:, None]  # pyright: ignore[reportOptionalSubscript]
                if has_norm_weight:
                    norm_w_paired = gl.load(
                        norm_weight_ptr + paired_features, mask=in_rotary, other=0.0
                    ).to(gl.float32)
                    paired_vals = paired_vals * norm_w_paired[None, :]
            sin = gl.load(
                sin_ptr + rope_row[:, None] + features[None, :],
                mask=rope_mask,
                other=0.0,
            ).to(gl.float32)
            rotated = gl.where(in_lo[None, :], -paired_vals, paired_vals)
            values = gl.where(in_rotary[None, :], values + rotated * sin, values)

    if mask_rows:
        if mask_heads and head_dim == 64:
            head_valid = (head_base + (columns // 64)) < heads
            values = gl.where(row_valid[:, None] & head_valid[None, :], values, 0.0)
        else:
            values = gl.where(row_valid[:, None], values, 0.0)
    elif mask_heads and head_dim == 64:
        head_valid = (head_base + (columns // 64)) < heads
        values = gl.where(head_valid[None, :], values, 0.0)
    return values, row_valid


@gluon.jit
def apply_signed_hadamard_vec_1d_256(col_vec):
    """Apply signed Hadamard-256 to a 1-D ``[256]`` vector in ``SliceLayout(0, VEC_TILE_256)``."""
    columns = gl.arange(0, 256, col_vec.type.layout)
    rotated = col_vec * compute_hadamard_signs(columns, 256)
    low, high = gl.split(gl.reshape(rotated, [128, 2]))
    rotated = gl.reshape(gl.join(low + high, low - high), [256])
    low, high = gl.split(gl.permute(gl.reshape(rotated, [64, 2, 2]), [0, 2, 1]))
    rotated = gl.reshape(gl.permute(gl.join(low + high, low - high), [0, 2, 1]), [256])
    low, high = gl.split(gl.permute(gl.reshape(rotated, [32, 2, 4]), [0, 2, 1]))
    rotated = gl.reshape(gl.permute(gl.join(low + high, low - high), [0, 2, 1]), [256])
    columns_flat = gl.arange(0, 256, rotated.type.layout)
    for stage in gl.static_range(5):
        peer = _swizzle_swap(rotated, stage)
        rotated = gl.where(((columns_flat & (8 << stage)) != 0), peer - rotated, rotated + peer)
    return gl.convert_layout(rotated * GL_D256_NORM, col_vec.type.layout)


@gluon.jit
def apply_signed_hadamard_vec(values, head_dim: gl.constexpr):
    """Apply signed Hadamard-64, -128, or -256 in registers and lane swizzles."""
    tile_rows: gl.constexpr = 32 if head_dim == 256 else 64
    tile_cols: gl.constexpr = 256 if head_dim == 256 else 128
    columns = gl.arange(0, tile_cols, gl.SliceLayout(0, values.type.layout))
    rotated = values * compute_hadamard_signs(columns % head_dim, head_dim)[None, :]

    # Stages 1, 2, and 4 stay in thread-local registers.
    low, high = gl.split(gl.reshape(rotated, [tile_rows, tile_cols // 2, 2]))
    rotated = gl.reshape(gl.join(low + high, low - high), [tile_rows, tile_cols])
    low, high = gl.split(
        gl.permute(gl.reshape(rotated, [tile_rows, tile_cols // 4, 2, 2]), [0, 1, 3, 2])
    )
    rotated = gl.reshape(
        gl.permute(gl.join(low + high, low - high), [0, 1, 3, 2]), [tile_rows, tile_cols]
    )
    low, high = gl.split(
        gl.permute(gl.reshape(rotated, [tile_rows, tile_cols // 8, 2, 4]), [0, 1, 3, 2])
    )
    rotated = gl.reshape(
        gl.permute(gl.join(low + high, low - high), [0, 1, 3, 2]), [tile_rows, tile_cols]
    )

    # Stages 8, 16, 32 (and 64 for D>=128, 128 for D=256) map onto lane bits 0..4 via ds_swizzle.
    n_swizzles: gl.constexpr = 3 if head_dim == 64 else (4 if head_dim == 128 else 5)
    for stage in gl.static_range(n_swizzles):
        peer = _swizzle_swap(rotated, stage)
        rotated = gl.where(((columns & (8 << stage)) != 0)[None, :], peer - rotated, rotated + peer)

    norm: gl.constexpr = (
        GL_D64_NORM if head_dim == 64 else (GL_D128_NORM if head_dim == 128 else GL_D256_NORM)
    )
    return rotated * norm


@gluon.jit
def store_head_major_vec(
    output_ptr,
    tile_int8,
    batch_head_index,
    tile_index,
    storage_tiles,
    head_base,
    heads,
    head_dim: gl.constexpr,
    mask_heads: gl.constexpr,
    half_idx=0,
):
    """Store one ``[64, 128]`` or ``[32, 256]`` INT8 tile into head-major storage."""
    tile_rows: gl.constexpr = 32 if head_dim == 256 else 64
    tile_cols: gl.constexpr = 256 if head_dim == 256 else 128
    layout: gl.constexpr = tile_int8.type.layout
    rows = gl.arange(0, tile_rows, gl.SliceLayout(1, layout))
    columns = gl.arange(0, tile_cols, gl.SliceLayout(0, layout))
    batch_head_64 = batch_head_index.to(gl.int64)
    storage_rows = storage_tiles.to(gl.int64) * GL_TILE_ROWS
    row_base = tile_index.to(gl.int64) * GL_TILE_ROWS + half_idx * 32 + rows[:, None]
    if head_dim == 64:
        local_head = columns // 64
        offsets = (
            (batch_head_64 + local_head[None, :].to(gl.int64)) * storage_rows + row_base
        ) * 64 + (columns % 64)[None, :]
        if mask_heads:
            gl.store(
                output_ptr + offsets,
                tile_int8,
                mask=((head_base + local_head) < heads)[None, :],
            )
        else:
            gl.store(output_ptr + offsets, tile_int8)
    else:
        offsets = (batch_head_64 * storage_rows + row_base) * head_dim + columns[None, :]
        gl.store(output_ptr + offsets, tile_int8)


@gluon.jit
def store_summary_vec(
    output_ptr,
    summary,
    batch_head_index,
    tile_index,
    tiles_stride,
    head_base,
    heads,
    head_dim: gl.constexpr,
    mask_heads: gl.constexpr,
):
    """Store one ``[128]`` or ``[256]`` summary/mean vector into ``[batch, heads, tiles, D]``."""
    tile_cols: gl.constexpr = 256 if head_dim == 256 else 128
    columns = gl.arange(0, tile_cols, summary.type.layout)
    batch_head_64 = batch_head_index.to(gl.int64)
    tiles_64 = tiles_stride.to(gl.int64)
    tile_index_64 = tile_index.to(gl.int64)
    if head_dim == 64:
        local_head = columns // 64
        offsets = ((batch_head_64 + local_head.to(gl.int64)) * tiles_64 + tile_index_64) * 64 + (
            columns % 64
        )
        if mask_heads:
            gl.store(output_ptr + offsets, summary, mask=(head_base + local_head) < heads)
        else:
            gl.store(output_ptr + offsets, summary)
    else:
        offsets = (batch_head_64 * tiles_64 + tile_index_64) * head_dim + columns
        gl.store(output_ptr + offsets, summary)


@gluon.jit
def store_per_token_scales_vec(
    scale_ptr,
    scales,
    base_offset,
    row_start,
    stride_h,
    head_base,
    heads,
    row_limit,
    head_dim: gl.constexpr,
    mask_rows: gl.constexpr,
    mask_heads: gl.constexpr,
):
    """Store per-token FP32 scales for D=64 (2-head tile) or D=128/256 (1-head tile)."""
    tile_rows: gl.constexpr = 32 if head_dim == 256 else 64
    if head_dim == 64:
        out_rows = row_start + gl.arange(0, 64, gl.SliceLayout(1, scales.type.layout))
        scale_heads = gl.arange(0, 2, gl.SliceLayout(0, scales.type.layout))
        ptrs = (
            scale_ptr
            + base_offset
            + (head_base + scale_heads[None, :]).to(gl.int64) * stride_h.to(gl.int64)
            + out_rows[:, None]
        )
        if mask_rows or mask_heads:
            row_ok = (out_rows < row_limit.to(gl.int64))[:, None]
            head_ok = ((head_base + scale_heads) < heads)[None, :]
            mask = (
                (row_ok & head_ok)
                if (mask_rows and mask_heads)
                else (row_ok if mask_rows else head_ok)
            )
            gl.store(ptrs, scales, mask=mask)
        else:
            gl.store(ptrs, scales)
    else:
        out_rows = row_start + gl.arange(0, tile_rows, scales.type.layout)
        ptrs = scale_ptr + base_offset + head_base.to(gl.int64) * stride_h.to(gl.int64) + out_rows
        if mask_rows:
            gl.store(ptrs, scales, mask=out_rows < row_limit.to(gl.int64))
        else:
            gl.store(ptrs, scales)


@gluon.jit
def quantize_per_token_int8_vec(values, head_dim: gl.constexpr):
    """Symmetric per-token INT8 quantize one ``[64, 128]`` (D<=128) or ``[32, 256]`` tile."""
    if head_dim == 64:
        values_heads = gl.reshape(values, [64, 2, 64])
        scale = piper_int8_scale(gl.max(gl.abs(values_heads), axis=2))
        codes = gl.reshape(
            round_to_int8(values_heads / scale[:, :, None], symmetric=True), [64, 128]
        )
    else:
        scale = piper_int8_scale(gl.max(gl.abs(values), axis=1))
        codes = round_to_int8(values / scale[:, None], symmetric=True)
    return codes, scale


@gluon.jit
def value_mean_scale_floor_vec(mean_bcast, head_dim: gl.constexpr):
    """Compute per-head value residual scale floor from a broadcasted tile or chunk mean."""
    if head_dim == 64:
        return gl.max(gl.abs(gl.reshape(mean_bcast, [2, 64])), axis=1) * GL_VALUE_MEAN_SCALE_FLOOR
    else:
        return gl.max(gl.abs(mean_bcast), axis=0) * GL_VALUE_MEAN_SCALE_FLOOR


@gluon.jit
def quantize_centered_value_vec(
    values,
    row_valid,
    mean_bcast,
    scale_floor,
    head_dim: gl.constexpr,
    mask_rows: gl.constexpr,
):
    """Center, floor-clamp per-token scale, and symmetric INT8 quantize one value tile."""
    centered = values - mean_bcast[None, :]
    if mask_rows:
        row_mask = gl.convert_layout(row_valid, gl.SliceLayout(1, centered.type.layout))
        centered = gl.where(row_mask[:, None], centered, 0.0)
    if head_dim == 64:
        centered_heads = gl.reshape(centered, [64, 2, 64])
        residual_scale = piper_int8_scale(gl.max(gl.abs(centered_heads), axis=2))
        floor_local = gl.convert_layout(scale_floor, gl.SliceLayout(0, residual_scale.type.layout))
        value_scale = gl.maximum(residual_scale, floor_local[None, :])
        value_codes = gl.reshape(
            round_to_int8(centered_heads / value_scale[:, :, None], symmetric=True), [64, 128]
        )
    else:
        residual_scale = piper_int8_scale(gl.max(gl.abs(centered), axis=1))
        value_scale = gl.maximum(residual_scale, scale_floor)
        value_codes = round_to_int8(centered / value_scale[:, None], symmetric=True)
    return value_codes, value_scale


@gluon.jit
def store_value_wmma_tile(
    output_ptr,
    value_codes,
    out_outer,
    head_base,
    out_tile_64,
    stride_ob,
    stride_oh,
    heads,
    head_dim: gl.constexpr,
    mask_heads: gl.constexpr,
    aligned_16b: gl.constexpr,
    half_idx=0,
):
    """Transpose one V tile (or D=256 half) with bit3<->bit4 swizzle into vectorized b64 stores."""
    if head_dim == 256:
        value_swizzled = gl.reshape(
            gl.permute(gl.reshape(value_codes, [2, 2, 8, 256]), [3, 1, 0, 2]),
            [256, 32],
        )
        store_layout: gl.constexpr = VALUE_256_STORE_LAYOUT
        n_feat: gl.constexpr = 256
        n_tok: gl.constexpr = 32
    else:
        value_swizzled = gl.reshape(
            gl.permute(gl.reshape(value_codes, [2, 2, 2, 8, 128]), [4, 0, 2, 1, 3]),
            [128, 64],
        )
        store_layout: gl.constexpr = VALUE_STORE_LAYOUT
        n_feat: gl.constexpr = 128
        n_tok: gl.constexpr = 64
    value_transposed = gl.convert_layout(value_swizzled, store_layout)
    feature_offsets = gl.arange(0, n_feat, gl.SliceLayout(1, store_layout))
    token_offsets = gl.arange(0, n_tok, gl.SliceLayout(0, store_layout)) + half_idx * 32
    base_offsets = out_outer * stride_ob.to(gl.int64) + token_offsets[None, :]
    if head_dim == 64:
        local_head = feature_offsets // 64
        value_offsets = (
            base_offsets
            + (head_base + local_head[:, None]).to(gl.int64) * stride_oh.to(gl.int64)
            + (out_tile_64 * 64 + (feature_offsets % 64)[:, None]) * GL_TILE_ROWS
        )
    else:
        value_offsets = (
            base_offsets
            + head_base.to(gl.int64) * stride_oh.to(gl.int64)
            + (out_tile_64 * head_dim + feature_offsets[:, None]) * GL_TILE_ROWS
        )
    value_ptrs = (
        gl.max_contiguous(gl.multiple_of(output_ptr + value_offsets, [1, 8]), [1, 8])
        if aligned_16b
        else output_ptr + value_offsets
    )
    if head_dim == 64 and mask_heads:
        local_head = feature_offsets // 64
        gl.store(
            value_ptrs,
            value_transposed,
            mask=((head_base + local_head) < heads)[:, None],
        )
    else:
        gl.store(value_ptrs, value_transposed)


__all__ = [
    "GL_LOG2_E",
    "GL_P_UINT8_RANGE",
    "GL_TILE_ROWS",
    "GL_TILE_ROWS_F32",
    "PREP_COMMON_DO_NOT_SPECIALIZE",
    "PREP_QK_DO_NOT_SPECIALIZE",
    "VEC_TILE_256_LAYOUT",
    "VEC_TILE_LAYOUT",
    "apply_signed_hadamard_vec",
    "apply_signed_hadamard_vec_1d_256",
    "load_and_transform_tile_vec",
    "load_tile_vec",
    "quantize_centered_value_vec",
    "quantize_per_token_int8_vec",
    "reduce_column_mean_vec",
    "reduce_column_minmax_vec",
    "resolve_vec_tile_ids",
    "store_head_major_vec",
    "store_per_token_scales_vec",
    "store_summary_vec",
    "store_value_wmma_tile",
    "value_mean_scale_floor_vec",
]
