"""Shared vectorized 8-warp RDNA4 Gluon quantization primitives for Q, K1024, and V1024."""

# Gluon device parameters, layouts, and static tuples are not Python runtime values.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false
# pyright: reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false
# pyright: reportOperatorIssue=false

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from piper_kernels._triton.amd_compiler_workarounds import LDS_ONLY_FENCE_ATTRS
from piper_kernels._triton.primitives import round_to_int8
from piper_kernels.attention._kernels.piper.kernels import piper_int8_scale
from piper_kernels.attention._kernels.qk_quantization.int8.sage._rotation import (
    SIGNED_HADAMARD_MASK,
)

TILE_ROWS = 64
CENTER_CHUNK = 1024
TILES_PER_CHUNK = CENTER_CHUNK // TILE_ROWS
QUERY_SCALE_ROWS = 32

GL_TILE_ROWS = gl.constexpr(TILE_ROWS)
GL_TILE_ROWS_F32 = gl.constexpr(float(TILE_ROWS))
GL_CENTER_CHUNK = gl.constexpr(CENTER_CHUNK)
GL_TILES_PER_CHUNK = gl.constexpr(TILES_PER_CHUNK)
GL_QUERY_SCALE_ROWS = gl.constexpr(QUERY_SCALE_ROWS)
_GL_HADAMARD_W0 = gl.constexpr(SIGNED_HADAMARD_MASK[0])
_GL_HADAMARD_W1 = gl.constexpr(SIGNED_HADAMARD_MASK[1])
_GL_HADAMARD_W2 = gl.constexpr(SIGNED_HADAMARD_MASK[2])
_GL_HADAMARD_W3 = gl.constexpr(SIGNED_HADAMARD_MASK[3])
_GL_HADAMARD_W4 = gl.constexpr(SIGNED_HADAMARD_MASK[4])
_GL_HADAMARD_W5 = gl.constexpr(SIGNED_HADAMARD_MASK[5])
_GL_HADAMARD_W6 = gl.constexpr(SIGNED_HADAMARD_MASK[6])
_GL_HADAMARD_W7 = gl.constexpr(SIGNED_HADAMARD_MASK[7])
GL_LOG2_E = gl.constexpr(1.4426950408889634)
GL_VALUE_MEAN_SCALE_FLOOR = gl.constexpr(2.0**-80)
GL_P_UINT8_RANGE = gl.constexpr(255.0)
GL_D256_NORM = gl.constexpr(0.0625)
GL_D128_NORM = gl.constexpr(0.08838834764831845)
GL_D64_NORM = gl.constexpr(0.125)

VALUE_STORE_LAYOUT = gl.constexpr(gl.BlockedLayout([1, 8], [4, 8], [8, 1], [1, 0]))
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

PREP_LLVM_FN_ATTRS = LDS_ONLY_FENCE_ATTRS
PREP_COMMON_DO_NOT_SPECIALIZE = (
    "logical_sequence_length",
    "storage_tiles",
    "stride_b",
    "stride_h",
    "stride_n",
    "heads",
    "heads_inner",
)
_K1024_DO_NOT_SPECIALIZE = (
    "key_length",
    "storage_key_length",
    "scale_groups",
    "heads",
    "stride_kb",
    "stride_kh",
    "stride_kn",
    "stride_ob",
    "stride_oh",
    "stride_on",
    "stride_sb",
    "stride_sh",
    "stride_cb",
    "stride_ch",
)
_V1024_DO_NOT_SPECIALIZE = (
    "key_length",
    "meta_storage_length",
    "heads",
    "stride_vb",
    "stride_vh",
    "stride_vn",
    "stride_ob",
    "stride_oh",
    "stride_mb",
    "stride_mh",
    "stride_cb",
    "stride_ch",
)

_SWIZZLE_SWAP_ASM = gl.constexpr(
    tuple(
        "\n\t".join(
            [f"ds_swizzle_b32 ${i}, ${i + 8} offset:swizzle(SWAP,{mask})" for i in range(8)]
            # LLVM SIInsertWaitcnts does not track DS_CNT across INLINEASM.
            + ["s_wait_dscnt 0x0"]
        )
        for mask in (1, 2, 4, 8)
    )
)
_SWIZZLE_SWAP_16_ASM = gl.constexpr(
    "\n\t".join(
        [f"ds_swizzle_b32 ${i}, ${i + 8} offset:0x401f" for i in range(8)] + ["s_wait_dscnt 0x0"]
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
def compute_hadamard_signs(column_offsets, head_dim: gl.constexpr = 128):
    """Return ``+1.0``/``-1.0`` signs for ``column_offsets`` in ``[0, head_dim)``."""
    word_group = column_offsets // 32
    words = gl.where(
        word_group == 0,
        _GL_HADAMARD_W0,
        gl.where(
            word_group == 1,
            _GL_HADAMARD_W1,
            gl.where(word_group == 2, _GL_HADAMARD_W2, _GL_HADAMARD_W3),
        ),
    )
    if head_dim == 256:
        words_hi = gl.where(
            word_group == 4,
            _GL_HADAMARD_W4,
            gl.where(
                word_group == 5,
                _GL_HADAMARD_W5,
                gl.where(word_group == 6, _GL_HADAMARD_W6, _GL_HADAMARD_W7),
            ),
        )
        words = gl.where(word_group < 4, words, words_hi)
    words = words.to(gl.uint32)
    return gl.where(((words >> (column_offsets % 32).to(gl.uint32)) & 1) != 0, 1.0, -1.0)


@gluon.jit
def mask_query_group_scales(
    raw_scale,
    group_offsets,
    seq_first_row,
    query_sequence_end,
    block_length,
    scale_factor,
    mask_rows: gl.constexpr,
    mask_block_lengths: gl.constexpr,
    two_heads: gl.constexpr,
):
    """Keep positive denominators while zeroing stored Q32 scales for empty groups."""
    if not mask_rows:
        return raw_scale, raw_scale * scale_factor
    group_valid = (seq_first_row + group_offsets * GL_QUERY_SCALE_ROWS) < query_sequence_end
    if mask_block_lengths:
        group_valid = group_valid & (group_offsets * GL_QUERY_SCALE_ROWS < block_length)
    valid_mask = group_valid[:, None] if two_heads else group_valid
    return gl.where(valid_mask, raw_scale, 1.0), gl.where(valid_mask, raw_scale * scale_factor, 0.0)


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
):
    """Load one ``[64, 128]`` tile (1x D128 or 2x D64 heads) into ``VEC_TILE_LAYOUT``."""
    rows_local = gl.arange(0, 64, gl.SliceLayout(1, VEC_TILE_LAYOUT))
    columns = gl.arange(0, 128, gl.SliceLayout(0, VEC_TILE_LAYOUT))
    sequence_rows = tile_index.to(gl.int64) * GL_TILE_ROWS + rows_local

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
            block_length = gl.load(block_lengths_ptr + tile_index)
            row_valid = rows_local < block_length
        else:
            row_valid = sequence_rows < logical_sequence_length
        if mask_heads:
            head_valid = (head_base + (columns // 64)) < heads
            valid_mask = row_valid[:, None] & head_valid[None, :]
        else:
            valid_mask = row_valid[:, None]
        values = gl.load(ptrs, mask=valid_mask, other=0.0).to(gl.float32)
    else:
        row_valid = gl.full([64], True, gl.int1, gl.SliceLayout(1, VEC_TILE_LAYOUT))
        if mask_heads:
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
):
    """Reduce ``[64, 128]`` across 8 warps into per-column ``(max, min)``."""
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
def reduce_column_mean_vec(values, valid_count_f32):
    """Compute exact columnwise mean of zero-padded ``[64, 128]`` in ``SliceLayout(0, tile)``."""
    warp_sum = gl.sum(gl.reshape(values, [8, 8, 128]), axis=1)
    per_column = gl.convert_layout(warp_sum, MEAN_BCAST_LAYOUT)
    return gl.sum(per_column, axis=0) / valid_count_f32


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
def _swizzle_swap_16(values):
    """Wave32 half-wave swap (lane XOR 16) via batched ``ds_swizzle_b32 offset:0x401f``."""
    return gl.inline_asm_elementwise(
        asm=_SWIZZLE_SWAP_16_ASM,
        constraints=_SWIZZLE_SWAP_CONSTRAINTS,
        args=[values],
        dtype=gl.float32,
        is_pure=True,
        pack=8,
    )


@gluon.jit
def _load_tile_256_vec(
    input_ptr,
    batch_index,
    head_index,
    row_start,
    stride_b,
    stride_h,
    stride_n,
    logical_sequence_length,
    mask_rows: gl.constexpr,
    aligned_16b: gl.constexpr,
):
    """Load one ``[32, 256]`` half-tile into ``VEC_TILE_256_LAYOUT``."""
    rows_local = gl.arange(0, 32, gl.SliceLayout(1, VEC_TILE_256_LAYOUT))
    columns = gl.arange(0, 256, gl.SliceLayout(0, VEC_TILE_256_LAYOUT))
    sequence_rows = row_start.to(gl.int64) + rows_local
    offsets = (
        batch_index.to(gl.int64) * stride_b
        + head_index.to(gl.int64) * stride_h
        + sequence_rows[:, None] * stride_n
        + columns[None, :]
    )
    if aligned_16b:
        ptrs = gl.max_contiguous(gl.multiple_of(input_ptr + offsets, [1, 16]), [1, 8])
    else:
        ptrs = input_ptr + offsets
    if mask_rows:
        row_valid = sequence_rows < logical_sequence_length
        values = gl.load(ptrs, mask=row_valid[:, None], other=0.0).to(gl.float32)
    else:
        row_valid = gl.full([32], True, gl.int1, gl.SliceLayout(1, VEC_TILE_256_LAYOUT))
        values = gl.load(ptrs).to(gl.float32)
    return values, row_valid


@gluon.jit
def _apply_signed_hadamard_256_vec(values):
    """Apply signed Hadamard-256 on ``[32, 256]`` in registers and 5 wave32 ds_swizzle passes."""
    columns = gl.arange(0, 256, gl.SliceLayout(0, values.type.layout))
    rotated = values * compute_hadamard_signs(columns, 256)[None, :]

    # Stages 1, 2, and 4 stay in thread-local registers.
    low, high = gl.split(gl.reshape(rotated, [32, 128, 2]))
    rotated = gl.reshape(gl.join(low + high, low - high), [32, 256])
    low, high = gl.split(gl.permute(gl.reshape(rotated, [32, 64, 2, 2]), [0, 1, 3, 2]))
    rotated = gl.reshape(gl.permute(gl.join(low + high, low - high), [0, 1, 3, 2]), [32, 256])
    low, high = gl.split(gl.permute(gl.reshape(rotated, [32, 32, 2, 4]), [0, 1, 3, 2]))
    rotated = gl.reshape(gl.permute(gl.join(low + high, low - high), [0, 1, 3, 2]), [32, 256])

    # Stages 8, 16, 32, 64, 128 map directly onto lane bits 0..4 via zero-LDS ds_swizzle_b32.
    peer8 = _swizzle_swap(rotated, 0)
    rotated = gl.where(((columns & 8) != 0)[None, :], peer8 - rotated, rotated + peer8)
    peer16 = _swizzle_swap(rotated, 1)
    rotated = gl.where(((columns & 16) != 0)[None, :], peer16 - rotated, rotated + peer16)
    peer32 = _swizzle_swap(rotated, 2)
    rotated = gl.where(((columns & 32) != 0)[None, :], peer32 - rotated, rotated + peer32)
    peer64 = _swizzle_swap(rotated, 3)
    rotated = gl.where(((columns & 64) != 0)[None, :], peer64 - rotated, rotated + peer64)
    peer128 = _swizzle_swap_16(rotated)
    rotated = gl.where(((columns & 128) != 0)[None, :], peer128 - rotated, rotated + peer128)
    return rotated * GL_D256_NORM


@gluon.jit
def _store_value_wmma_half_256(
    output_ptr,
    value_codes,
    out_outer,
    head_base,
    out_tile_64,
    half_idx: gl.constexpr,
    stride_ob,
    stride_oh,
    aligned_16b: gl.constexpr,
):
    """Transpose one ``[32, 256]`` V half-tile with bit3<->bit4 swizzle into b64 stores."""
    value_swizzled = gl.reshape(
        gl.permute(gl.reshape(value_codes, [2, 2, 8, 256]), [3, 1, 0, 2]),
        [256, 32],
    )
    value_transposed = gl.convert_layout(value_swizzled, VALUE_256_STORE_LAYOUT)
    feature_offsets = gl.arange(0, 256, gl.SliceLayout(1, VALUE_256_STORE_LAYOUT))
    token_offsets = gl.arange(0, 32, gl.SliceLayout(0, VALUE_256_STORE_LAYOUT))
    value_offsets = (
        out_outer * stride_ob.to(gl.int64)
        + head_base.to(gl.int64) * stride_oh.to(gl.int64)
        + (out_tile_64 * 256 + feature_offsets[:, None]) * GL_TILE_ROWS
        + (half_idx * 32 + token_offsets[None, :])
    )
    value_ptrs = (
        gl.max_contiguous(gl.multiple_of(output_ptr + value_offsets, [1, 8]), [1, 8])
        if aligned_16b
        else output_ptr + value_offsets
    )
    gl.store(value_ptrs, value_transposed)


@gluon.jit
def apply_signed_hadamard_vec(values, head_dim: gl.constexpr):
    """Apply signed Hadamard-64 or Hadamard-128 in registers and lane swizzles."""
    columns = gl.arange(0, 128, gl.SliceLayout(0, values.type.layout))
    rotated = values * compute_hadamard_signs(columns % head_dim)[None, :]

    # Stages 1, 2, and 4 stay in thread-local registers.
    low, high = gl.split(gl.reshape(rotated, [64, 64, 2]))
    rotated = gl.reshape(gl.join(low + high, low - high), [64, 128])
    low, high = gl.split(gl.permute(gl.reshape(rotated, [64, 32, 2, 2]), [0, 1, 3, 2]))
    rotated = gl.reshape(gl.permute(gl.join(low + high, low - high), [0, 1, 3, 2]), [64, 128])
    low, high = gl.split(gl.permute(gl.reshape(rotated, [64, 16, 2, 4]), [0, 1, 3, 2]))
    rotated = gl.reshape(gl.permute(gl.join(low + high, low - high), [0, 1, 3, 2]), [64, 128])

    # Stages 8, 16, 32 (and 64 for D128) map directly onto lane bits 0..3 via ds_swizzle_b32.
    peer8 = _swizzle_swap(rotated, 0)
    rotated = gl.where(((columns & 8) != 0)[None, :], peer8 - rotated, rotated + peer8)
    peer16 = _swizzle_swap(rotated, 1)
    rotated = gl.where(((columns & 16) != 0)[None, :], peer16 - rotated, rotated + peer16)
    peer32 = _swizzle_swap(rotated, 2)
    rotated = gl.where(((columns & 32) != 0)[None, :], peer32 - rotated, rotated + peer32)

    if head_dim == 64:
        return rotated * GL_D64_NORM
    peer64 = _swizzle_swap(rotated, 3)
    rotated = gl.where(((columns & 64) != 0)[None, :], peer64 - rotated, rotated + peer64)
    return rotated * GL_D128_NORM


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
):
    """Store one ``[64, 128]`` INT8 tile into ``[batch, heads, storage_rows, head_dim]``."""
    layout: gl.constexpr = tile_int8.type.layout
    rows = gl.arange(0, 64, gl.SliceLayout(1, layout))
    columns = gl.arange(0, 128, gl.SliceLayout(0, layout))
    batch_head_64 = batch_head_index.to(gl.int64)
    storage_rows = storage_tiles.to(gl.int64) * GL_TILE_ROWS
    row_base = tile_index.to(gl.int64) * GL_TILE_ROWS + rows[:, None]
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
        offsets = (batch_head_64 * storage_rows + row_base) * 128 + columns[None, :]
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
    """Store one ``[128]`` summary/mean vector into ``[batch, heads, tiles, head_dim]``."""
    columns = gl.arange(0, 128, summary.type.layout)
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
        offsets = (batch_head_64 * tiles_64 + tile_index_64) * 128 + columns
        gl.store(output_ptr + offsets, summary)


@gluon.jit(do_not_specialize=PREP_COMMON_DO_NOT_SPECIALIZE)
def piper_prepare_query_amd_kernel(
    query_ptr,
    query_int8_ptr,
    query_scale_ptr,
    query_summary_ptr,
    block_lengths_ptr,
    logical_sequence_length,
    storage_tiles,
    stride_b,
    stride_h,
    stride_n,
    heads,
    heads_inner,
    softmax_scale,
    head_dim: gl.constexpr,
    emit_summaries: gl.constexpr,
    mask_block_lengths: gl.constexpr,
    mask_rows: gl.constexpr,
    mask_heads: gl.constexpr,
    aligned_16b: gl.constexpr,
    per_token: gl.constexpr = False,
):
    """Quantize queries with signed Hadamard rotation and optional min+max summaries."""
    batch_index, tile_index, head_base, batch_head_index = resolve_vec_tile_ids(
        heads, heads_inner, head_dim
    )
    batch_head_64 = batch_head_index.to(gl.int64)
    storage_tiles_64 = storage_tiles.to(gl.int64)
    tile_index_64 = tile_index.to(gl.int64)
    scale_factor = softmax_scale * GL_LOG2_E
    sequence_first_row = tile_index_64 * GL_TILE_ROWS

    if head_dim == 256:
        gl.static_assert(per_token)
        storage_rows = storage_tiles_64 * GL_TILE_ROWS
        for half_idx in gl.static_range(2):
            row_start = sequence_first_row + half_idx * 32
            values, row_valid = _load_tile_256_vec(
                query_ptr,
                batch_index,
                head_base,
                row_start,
                stride_b,
                stride_h,
                stride_n,
                logical_sequence_length,
                mask_rows,
                aligned_16b,
            )
            rotated = _apply_signed_hadamard_256_vec(values)
            raw_scale = piper_int8_scale(gl.max(gl.abs(rotated), axis=1))
            query_codes = round_to_int8(rotated / raw_scale[:, None], symmetric=True)
            scale_rows = gl.arange(0, 32, raw_scale.type.layout)
            out_rows = row_start + scale_rows
            if mask_rows:
                valid_scale = gl.convert_layout(row_valid, raw_scale.type.layout)
                stored_scale = gl.where(valid_scale, raw_scale * scale_factor, 0.0)
            else:
                stored_scale = raw_scale * scale_factor
            gl.store(
                query_scale_ptr + batch_head_64 * storage_rows + out_rows,
                stored_scale,
            )
            code_rows = row_start + gl.arange(0, 32, gl.SliceLayout(1, query_codes.type.layout))
            code_cols = gl.arange(0, 256, gl.SliceLayout(0, query_codes.type.layout))
            out_offsets = (batch_head_64 * storage_rows + code_rows[:, None]) * 256 + code_cols[
                None, :
            ]
            gl.store(query_int8_ptr + out_offsets, query_codes)
        return

    values, row_valid = load_tile_vec(
        query_ptr,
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
    )

    if emit_summaries:
        col_max, col_min = reduce_column_minmax_vec(
            values,
            row_valid,
            mask_rows=mask_rows,
            broadcast_to_tile=False,
        )
        store_summary_vec(
            query_summary_ptr,
            col_max + col_min,
            batch_head_index,
            tile_index,
            storage_tiles,
            head_base,
            heads,
            head_dim=head_dim,
            mask_heads=mask_heads,
        )

    rotated = apply_signed_hadamard_vec(values, head_dim)

    if per_token:
        storage_rows = storage_tiles_64 * GL_TILE_ROWS
        if head_dim == 64:
            rotated_heads = gl.reshape(rotated, [64, 2, 64])
            raw_scale = piper_int8_scale(gl.max(gl.abs(rotated_heads), axis=2))
            query_codes = gl.reshape(
                round_to_int8(rotated_heads / raw_scale[:, :, None], symmetric=True), [64, 128]
            )
            scale_layout: gl.constexpr = raw_scale.type.layout
            scale_rows = gl.arange(0, 64, gl.SliceLayout(1, scale_layout))
            head_offsets = gl.arange(0, 2, gl.SliceLayout(0, scale_layout))
            if mask_rows:
                valid_scale = gl.convert_layout(row_valid, gl.SliceLayout(1, scale_layout))
                stored_scale = gl.where(valid_scale[:, None], raw_scale * scale_factor, 0.0)
            else:
                stored_scale = raw_scale * scale_factor
            scale_offsets = (batch_head_64 + head_offsets[None, :].to(gl.int64)) * storage_rows + (
                sequence_first_row + scale_rows[:, None]
            )
            if mask_heads:
                gl.store(
                    query_scale_ptr + scale_offsets,
                    stored_scale,
                    mask=(head_base + head_offsets[None, :]) < heads,
                )
            else:
                gl.store(query_scale_ptr + scale_offsets, stored_scale)
        else:
            raw_scale = piper_int8_scale(gl.max(gl.abs(rotated), axis=1))
            query_codes = round_to_int8(rotated / raw_scale[:, None], symmetric=True)
            scale_rows = gl.arange(0, 64, raw_scale.type.layout)
            if mask_rows:
                valid_scale = gl.convert_layout(row_valid, raw_scale.type.layout)
                stored_scale = gl.where(valid_scale, raw_scale * scale_factor, 0.0)
            else:
                stored_scale = raw_scale * scale_factor
            scale_offsets = batch_head_64 * storage_rows + (sequence_first_row + scale_rows)
            gl.store(query_scale_ptr + scale_offsets, stored_scale)
    elif head_dim == 64:
        grouped = gl.reshape(rotated, [2, GL_QUERY_SCALE_ROWS, 2, 64])
        raw_scale = piper_int8_scale(gl.max(gl.max(gl.abs(grouped), axis=3), axis=1))
        group_offsets = gl.arange(0, 2, gl.SliceLayout(1, raw_scale.type.layout))
        head_offsets = gl.arange(0, 2, gl.SliceLayout(0, raw_scale.type.layout))
        # Standalone Q32 scale masking follows logical sequence bounds even under block_lengths.
        raw_scale, stored_scale = mask_query_group_scales(
            raw_scale,
            group_offsets,
            sequence_first_row,
            logical_sequence_length,
            GL_TILE_ROWS,
            scale_factor,
            mask_rows=mask_rows,
            mask_block_lengths=False,
            two_heads=True,
        )
        query_codes = gl.reshape(
            round_to_int8(grouped / raw_scale[:, None, :, None], symmetric=True), [64, 128]
        )
        scale_offsets = (batch_head_64 + head_offsets[None, :].to(gl.int64)) * (
            storage_tiles_64 * 2
        ) + (tile_index_64 * 2 + group_offsets[:, None])
        if mask_heads:
            gl.store(
                query_scale_ptr + scale_offsets,
                stored_scale,
                mask=(head_base + head_offsets[None, :]) < heads,
            )
        else:
            gl.store(query_scale_ptr + scale_offsets, stored_scale)
    else:
        grouped = gl.reshape(rotated, [2, GL_QUERY_SCALE_ROWS, 128])
        raw_scale = piper_int8_scale(gl.max(gl.max(gl.abs(grouped), axis=2), axis=1))
        group_offsets = gl.arange(0, 2, raw_scale.type.layout)
        raw_scale, stored_scale = mask_query_group_scales(
            raw_scale,
            group_offsets,
            sequence_first_row,
            logical_sequence_length,
            GL_TILE_ROWS,
            scale_factor,
            mask_rows=mask_rows,
            mask_block_lengths=False,
            two_heads=False,
        )
        query_codes = gl.reshape(
            round_to_int8(grouped / raw_scale[:, None, None], symmetric=True), [64, 128]
        )
        scale_offsets = batch_head_64 * (storage_tiles_64 * 2) + (tile_index_64 * 2 + group_offsets)
        gl.store(query_scale_ptr + scale_offsets, stored_scale)

    store_head_major_vec(
        query_int8_ptr,
        query_codes,
        batch_head_index,
        tile_index,
        storage_tiles,
        head_base,
        heads,
        head_dim=head_dim,
        mask_heads=mask_heads,
    )


@gluon.jit
def _store_chunk_summary_vec(
    output_ptr,
    summary,
    out_outer,
    out_chunk,
    stride_cb,
    stride_ch,
    head_base,
    heads,
    head_dim: gl.constexpr,
    mask_heads: gl.constexpr,
):
    """Store one ``[128]`` FP32 K/V chunk summary into strided chunk storage."""
    columns = gl.arange(0, 128, summary.type.layout)
    outer_base = out_outer * stride_cb.to(gl.int64)
    chunk_offset = out_chunk.to(gl.int64) * head_dim
    if head_dim == 64:
        local_head = columns // 64
        head_index = (head_base + local_head).to(gl.int64)
        offsets = outer_base + head_index * stride_ch.to(gl.int64) + chunk_offset + (columns % 64)
        if mask_heads:
            gl.store(output_ptr + offsets, summary, mask=(head_base + local_head) < heads)
        else:
            gl.store(output_ptr + offsets, summary)
    else:
        offsets = (
            outer_base + head_base.to(gl.int64) * stride_ch.to(gl.int64) + chunk_offset + columns
        )
        gl.store(output_ptr + offsets, summary)


@gluon.jit
def _accumulate_chunk_mean_vec(
    input_ptr,
    in_outer,
    head_base,
    tile_base,
    full_tiles,
    has_partial_tile,
    stride_b,
    stride_h,
    stride_n,
    key_length,
    valid_count,
    heads,
    head_dim: gl.constexpr,
    mask_heads: gl.constexpr,
    aligned_16b: gl.constexpr,
):
    """Load all active tiles of one K1024/V1024 chunk and return column mean in VEC slice."""
    # Pre-scale tiles by 1 / valid_count so cancelling large inputs (e.g. +-2**124) stay finite.
    inv_count = 1.0 / gl.maximum(valid_count, 1).to(gl.float32)
    mean_acc = gl.zeros([64, 128], gl.float32, VEC_TILE_LAYOUT)
    for tile in range(full_tiles):
        values, _row_valid = load_tile_vec(
            input_ptr,
            in_outer,
            head_base,
            tile_base + tile,
            stride_b,
            stride_h,
            stride_n,
            input_ptr,
            key_length,
            heads,
            head_dim,
            False,
            False,
            mask_heads,
            aligned_16b,
        )
        mean_acc = gl.fma(values, inv_count, mean_acc)
    if has_partial_tile:
        values, _row_valid = load_tile_vec(
            input_ptr,
            in_outer,
            head_base,
            tile_base + full_tiles,
            stride_b,
            stride_h,
            stride_n,
            input_ptr,
            key_length,
            heads,
            head_dim,
            False,
            True,
            mask_heads,
            aligned_16b,
        )
        mean_acc = gl.fma(values, inv_count, mean_acc)
    mean = reduce_column_mean_vec(mean_acc, 1.0)
    return mean, gl.convert_layout(mean, gl.SliceLayout(0, VEC_TILE_LAYOUT))


@gluon.jit
def _quantize_key_k1024_tile(
    key_ptr,
    output_ptr,
    scale_ptr,
    mean_bcast,
    batch,
    batch_64,
    head_base,
    tile_index,
    stride_kb,
    stride_kh,
    stride_kn,
    stride_ob,
    stride_oh,
    stride_on,
    stride_sb,
    stride_sh,
    key_length,
    storage_key_length,
    scale_groups,
    heads,
    head_dim: gl.constexpr,
    mask_rows: gl.constexpr,
    mask_heads: gl.constexpr,
    aligned_16b: gl.constexpr,
):
    """Center, rotate, quantize, and store one ``[64, 128]`` K64 tile."""
    values, row_valid = load_tile_vec(
        key_ptr,
        batch,
        head_base,
        tile_index,
        stride_kb,
        stride_kh,
        stride_kn,
        key_ptr,
        key_length,
        heads,
        head_dim,
        False,
        mask_rows,
        mask_heads,
        aligned_16b,
    )
    centered = values - mean_bcast[None, :]
    if mask_rows:
        row_mask = gl.convert_layout(row_valid, gl.SliceLayout(1, centered.type.layout))
        centered = gl.where(row_mask[:, None], centered, 0.0)
    rotated = apply_signed_hadamard_vec(centered, head_dim)

    tile_64 = tile_index.to(gl.int64)
    scale_base = batch_64 * stride_sb.to(gl.int64) + tile_64 * GL_TILE_ROWS
    if head_dim == 64:
        rotated_heads = gl.reshape(rotated, [64, 2, 64])
        key_scale = piper_int8_scale(gl.max(gl.abs(rotated_heads), axis=2))
        key_codes = gl.reshape(
            round_to_int8(rotated_heads / key_scale[:, :, None], symmetric=True),
            [64, 128],
        )
        scale_layout: gl.constexpr = key_scale.type.layout
        scale_rows = gl.arange(0, 64, gl.SliceLayout(1, scale_layout))
        scale_heads = gl.arange(0, 2, gl.SliceLayout(0, scale_layout))
        out_scale_rows = tile_64 * GL_TILE_ROWS + scale_rows
        scale_offsets = (
            scale_base
            + (head_base + scale_heads[None, :]).to(gl.int64) * stride_sh.to(gl.int64)
            + scale_rows[:, None]
        )
        head_scale_valid = (head_base + scale_heads) < heads
        if mask_rows:
            row_scale_mask = out_scale_rows < scale_groups.to(gl.int64)
            store_scale_mask = (
                row_scale_mask[:, None] & head_scale_valid[None, :]
                if mask_heads
                else row_scale_mask[:, None]
            )
            gl.store(scale_ptr + scale_offsets, key_scale, mask=store_scale_mask)
        elif mask_heads:
            gl.store(scale_ptr + scale_offsets, key_scale, mask=head_scale_valid[None, :])
        else:
            gl.store(scale_ptr + scale_offsets, key_scale)
    else:
        key_scale = piper_int8_scale(gl.max(gl.abs(rotated), axis=1))
        key_codes = round_to_int8(rotated / key_scale[:, None], symmetric=True)
        scale_rows = gl.arange(0, 64, key_scale.type.layout)
        out_scale_rows = tile_64 * GL_TILE_ROWS + scale_rows
        scale_offsets = scale_base + head_base.to(gl.int64) * stride_sh.to(gl.int64) + scale_rows
        if mask_rows:
            gl.store(
                scale_ptr + scale_offsets,
                key_scale,
                mask=out_scale_rows < scale_groups.to(gl.int64),
            )
        else:
            gl.store(scale_ptr + scale_offsets, key_scale)

    layout: gl.constexpr = key_codes.type.layout
    rows_local = gl.arange(0, 64, gl.SliceLayout(1, layout))
    columns = gl.arange(0, 128, gl.SliceLayout(0, layout))
    out_rows = tile_64 * GL_TILE_ROWS + rows_local
    out_base = batch_64 * stride_ob.to(gl.int64) + out_rows[:, None] * stride_on.to(gl.int64)
    if head_dim == 64:
        local_head = columns // 64
        out_offsets = (
            out_base
            + (head_base + local_head[None, :]).to(gl.int64) * stride_oh.to(gl.int64)
            + (columns % 64)[None, :]
        )
        head_valid = (head_base + local_head) < heads
    else:
        out_offsets = out_base + head_base.to(gl.int64) * stride_oh.to(gl.int64) + columns[None, :]
        head_valid = gl.full([128], True, gl.int1, gl.SliceLayout(0, layout))

    out_ptrs = (
        gl.max_contiguous(gl.multiple_of(output_ptr + out_offsets, [1, 8]), [1, 8])
        if aligned_16b
        else output_ptr + out_offsets
    )
    if mask_rows:
        row_store_mask = out_rows < storage_key_length.to(gl.int64)
        store_mask = (
            row_store_mask[:, None] & head_valid[None, :] if mask_heads else row_store_mask[:, None]
        )
        gl.store(out_ptrs, key_codes, mask=store_mask)
    elif mask_heads:
        gl.store(out_ptrs, key_codes, mask=head_valid[None, :])
    else:
        gl.store(out_ptrs, key_codes)


@gluon.jit
def _store_value_wmma_tile(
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
):
    """Transpose one ``[64, 128]`` V tile with bit3<->bit4 swizzle into vectorized b64 stores."""
    # Fold AMD-WMMA token bit3<->bit4 swizzle into the transpose so stores vectorize as b64.
    value_swizzled = gl.reshape(
        gl.permute(gl.reshape(value_codes, [2, 2, 2, 8, 128]), [4, 0, 2, 1, 3]),
        [128, 64],
    )
    value_transposed = gl.convert_layout(value_swizzled, VALUE_STORE_LAYOUT)
    feature_offsets = gl.arange(0, 128, gl.SliceLayout(1, VALUE_STORE_LAYOUT))
    token_offsets = gl.arange(0, 64, gl.SliceLayout(0, VALUE_STORE_LAYOUT))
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
            + (out_tile_64 * 128 + feature_offsets[:, None]) * GL_TILE_ROWS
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


@gluon.jit
def _quantize_value_k1024_tile(
    value_ptr,
    output_ptr,
    scale_multiplier_ptr,
    mean_bcast,
    scale_floor,
    batch,
    batch_64,
    head_base,
    tile_index,
    stride_vb,
    stride_vh,
    stride_vn,
    stride_ob,
    stride_oh,
    stride_mb,
    stride_mh,
    key_length,
    meta_storage_length,
    heads,
    head_dim: gl.constexpr,
    mask_rows: gl.constexpr,
    mask_heads: gl.constexpr,
    aligned_16b: gl.constexpr,
):
    """Center, quantize, and pack one ``[64, 128]`` V64 tile into AMD-WMMA layout."""
    values, row_valid = load_tile_vec(
        value_ptr,
        batch,
        head_base,
        tile_index,
        stride_vb,
        stride_vh,
        stride_vn,
        value_ptr,
        key_length,
        heads,
        head_dim,
        False,
        mask_rows,
        mask_heads,
        aligned_16b,
    )
    centered = values - mean_bcast[None, :]
    if mask_rows:
        row_mask = gl.convert_layout(row_valid, gl.SliceLayout(1, centered.type.layout))
        centered = gl.where(row_mask[:, None], centered, 0.0)

    tile_64 = tile_index.to(gl.int64)
    meta_base = batch_64 * stride_mb.to(gl.int64) + tile_64 * GL_TILE_ROWS
    if head_dim == 64:
        centered_heads = gl.reshape(centered, [64, 2, 64])
        residual_scale = piper_int8_scale(gl.max(gl.abs(centered_heads), axis=2))
        floor_local = gl.convert_layout(scale_floor, gl.SliceLayout(0, residual_scale.type.layout))
        value_scale = gl.maximum(residual_scale, floor_local[None, :])
        value_codes = gl.reshape(
            round_to_int8(centered_heads / value_scale[:, :, None], symmetric=True), [64, 128]
        )
        scale_layout: gl.constexpr = value_scale.type.layout
        meta_rows = gl.arange(0, 64, gl.SliceLayout(1, scale_layout))
        scale_heads = gl.arange(0, 2, gl.SliceLayout(0, scale_layout))
        out_rows = tile_64 * GL_TILE_ROWS + meta_rows
        scale_offsets = (
            meta_base
            + (head_base + scale_heads[None, :]).to(gl.int64) * stride_mh.to(gl.int64)
            + meta_rows[:, None]
        )
        stored_scale = value_scale * GL_P_UINT8_RANGE
        head_valid = (head_base + scale_heads) < heads
        if mask_rows:
            row_meta_mask = out_rows < meta_storage_length.to(gl.int64)
            meta_mask = (
                row_meta_mask[:, None] & head_valid[None, :]
                if mask_heads
                else row_meta_mask[:, None]
            )
            gl.store(scale_multiplier_ptr + scale_offsets, stored_scale, mask=meta_mask)
        elif mask_heads:
            gl.store(scale_multiplier_ptr + scale_offsets, stored_scale, mask=head_valid[None, :])
        else:
            gl.store(scale_multiplier_ptr + scale_offsets, stored_scale)
    else:
        residual_scale = piper_int8_scale(gl.max(gl.abs(centered), axis=1))
        value_scale = gl.maximum(residual_scale, scale_floor)
        value_codes = round_to_int8(centered / value_scale[:, None], symmetric=True)
        meta_rows = gl.arange(0, 64, value_scale.type.layout)
        out_rows = tile_64 * GL_TILE_ROWS + meta_rows
        scale_offsets = meta_base + head_base.to(gl.int64) * stride_mh.to(gl.int64) + meta_rows
        stored_scale = value_scale * GL_P_UINT8_RANGE
        if mask_rows:
            gl.store(
                scale_multiplier_ptr + scale_offsets,
                stored_scale,
                mask=out_rows < meta_storage_length.to(gl.int64),
            )
        else:
            gl.store(scale_multiplier_ptr + scale_offsets, stored_scale)

    _store_value_wmma_tile(
        output_ptr,
        value_codes,
        batch_64,
        head_base,
        tile_64,
        stride_ob,
        stride_oh,
        heads,
        head_dim,
        mask_heads,
        aligned_16b,
    )


@gluon.jit
def _resolve_chunk_bounds(chunk, key_length):
    """Resolve valid token count and tile range for a dense K1024/V1024 chunk."""
    chunk_start = chunk.to(gl.int64) * GL_CENTER_CHUNK
    valid_count = gl.maximum(
        gl.minimum(GL_CENTER_CHUNK, key_length.to(gl.int64) - chunk_start),
        0,
    ).to(gl.int32)
    full_tiles = valid_count // GL_TILE_ROWS
    has_partial_tile = (valid_count % GL_TILE_ROWS) != 0
    tile_base = chunk.to(gl.int64) * GL_TILES_PER_CHUNK
    return valid_count, full_tiles, has_partial_tile, tile_base


@gluon.jit
def _accumulate_chunk_mean_256_vec(
    input_ptr,
    batch,
    head_base,
    tile_base,
    full_tiles,
    has_partial_tile,
    stride_b,
    stride_h,
    stride_n,
    key_length,
    valid_count,
    aligned_16b: gl.constexpr,
):
    """Load all active tiles of one D=256 K1024/V1024 chunk and return column mean [256]."""
    inv_count = 1.0 / gl.maximum(valid_count, 1).to(gl.float32)
    mean_acc = gl.zeros([32, 256], gl.float32, VEC_TILE_256_LAYOUT)
    for tile in range(full_tiles):
        tile_row_base = (tile_base + tile) * GL_TILE_ROWS
        for half_idx in gl.static_range(2):
            values, _ = _load_tile_256_vec(
                input_ptr,
                batch,
                head_base,
                tile_row_base + half_idx * 32,
                stride_b,
                stride_h,
                stride_n,
                key_length,
                False,
                aligned_16b,
            )
            mean_acc = gl.fma(values, inv_count, mean_acc)
    if has_partial_tile:
        tile_row_base = (tile_base + full_tiles) * GL_TILE_ROWS
        for half_idx in gl.static_range(2):
            values, _ = _load_tile_256_vec(
                input_ptr,
                batch,
                head_base,
                tile_row_base + half_idx * 32,
                stride_b,
                stride_h,
                stride_n,
                key_length,
                True,
                aligned_16b,
            )
            mean_acc = gl.fma(values, inv_count, mean_acc)
    warp_sum = gl.sum(gl.reshape(mean_acc, [8, 4, 256]), axis=1)
    mean = gl.sum(warp_sum, axis=0)
    return mean, gl.convert_layout(mean, gl.SliceLayout(0, VEC_TILE_256_LAYOUT))


@gluon.jit
def _quantize_key_k1024_tile_256(
    key_ptr,
    output_ptr,
    scale_ptr,
    mean_bcast,
    batch,
    batch_64,
    head_base,
    tile_index,
    stride_kb,
    stride_kh,
    stride_kn,
    stride_ob,
    stride_oh,
    stride_on,
    stride_sb,
    stride_sh,
    key_length,
    storage_key_length,
    scale_length,
    mask_rows: gl.constexpr,
    aligned_16b: gl.constexpr,
):
    """Center, Hadamard-256 rotate, and per-token quantize one D=256 K64 tile (2x [32, 256])."""
    tile_64 = tile_index.to(gl.int64)
    head_64 = head_base.to(gl.int64)
    scale_head_base = batch_64 * stride_sb.to(gl.int64) + head_64 * stride_sh.to(gl.int64)
    out_head_base = batch_64 * stride_ob.to(gl.int64) + head_64 * stride_oh.to(gl.int64)
    for half_idx in gl.static_range(2):
        row_start = tile_64 * GL_TILE_ROWS + half_idx * 32
        values, row_valid = _load_tile_256_vec(
            key_ptr,
            batch,
            head_base,
            row_start,
            stride_kb,
            stride_kh,
            stride_kn,
            key_length,
            mask_rows,
            aligned_16b,
        )
        centered = values - mean_bcast[None, :]
        if mask_rows:
            row_mask = gl.convert_layout(row_valid, gl.SliceLayout(1, centered.type.layout))
            centered = gl.where(row_mask[:, None], centered, 0.0)
        rotated = _apply_signed_hadamard_256_vec(centered)
        key_scale = piper_int8_scale(gl.max(gl.abs(rotated), axis=1))
        key_codes = round_to_int8(rotated / key_scale[:, None], symmetric=True)
        scale_rows = row_start + gl.arange(0, 32, key_scale.type.layout)
        if mask_rows:
            gl.store(
                scale_ptr + scale_head_base + scale_rows,
                key_scale,
                mask=scale_rows < scale_length.to(gl.int64),
            )
        else:
            gl.store(scale_ptr + scale_head_base + scale_rows, key_scale)
        out_rows = row_start + gl.arange(0, 32, gl.SliceLayout(1, key_codes.type.layout))
        columns = gl.arange(0, 256, gl.SliceLayout(0, key_codes.type.layout))
        out_offsets = out_head_base + out_rows[:, None] * stride_on.to(gl.int64) + columns[None, :]
        out_ptrs = (
            gl.max_contiguous(gl.multiple_of(output_ptr + out_offsets, [1, 8]), [1, 8])
            if aligned_16b
            else output_ptr + out_offsets
        )
        if mask_rows:
            gl.store(
                out_ptrs,
                key_codes,
                mask=(out_rows < storage_key_length.to(gl.int64))[:, None],
            )
        else:
            gl.store(out_ptrs, key_codes)


@gluon.jit
def _quantize_value_k1024_tile_256(
    value_ptr,
    output_ptr,
    scale_multiplier_ptr,
    mean_bcast,
    scale_floor,
    batch,
    batch_64,
    head_base,
    tile_index,
    stride_vb,
    stride_vh,
    stride_vn,
    stride_ob,
    stride_oh,
    stride_mb,
    stride_mh,
    key_length,
    meta_storage_length,
    mask_rows: gl.constexpr,
    aligned_16b: gl.constexpr,
):
    """Center, per-token quantize, and WMMA-pack one D=256 V64 tile (2x [32, 256])."""
    tile_64 = tile_index.to(gl.int64)
    head_64 = head_base.to(gl.int64)
    meta_head_base = batch_64 * stride_mb.to(gl.int64) + head_64 * stride_mh.to(gl.int64)
    for half_idx in gl.static_range(2):
        row_start = tile_64 * GL_TILE_ROWS + half_idx * 32
        values, row_valid = _load_tile_256_vec(
            value_ptr,
            batch,
            head_base,
            row_start,
            stride_vb,
            stride_vh,
            stride_vn,
            key_length,
            mask_rows,
            aligned_16b,
        )
        centered = values - mean_bcast[None, :]
        if mask_rows:
            row_mask = gl.convert_layout(row_valid, gl.SliceLayout(1, centered.type.layout))
            centered = gl.where(row_mask[:, None], centered, 0.0)
        residual_scale = piper_int8_scale(gl.max(gl.abs(centered), axis=1))
        value_scale = gl.maximum(residual_scale, scale_floor)
        value_codes = round_to_int8(centered / value_scale[:, None], symmetric=True)
        meta_rows = row_start + gl.arange(0, 32, value_scale.type.layout)
        stored_scale = value_scale * GL_P_UINT8_RANGE
        if mask_rows:
            gl.store(
                scale_multiplier_ptr + meta_head_base + meta_rows,
                stored_scale,
                mask=meta_rows < meta_storage_length.to(gl.int64),
            )
        else:
            gl.store(scale_multiplier_ptr + meta_head_base + meta_rows, stored_scale)
        _store_value_wmma_half_256(
            output_ptr,
            value_codes,
            batch_64,
            head_base,
            tile_64,
            half_idx,
            stride_ob,
            stride_oh,
            aligned_16b,
        )


@gluon.jit(do_not_specialize=_K1024_DO_NOT_SPECIALIZE)
def piper_prepare_key_k1024_amd_kernel(
    key_ptr,
    output_ptr,
    scale_ptr,
    center_ptr,
    key_length,
    storage_key_length,
    scale_groups,
    stride_kb,
    stride_kh,
    stride_kn,
    stride_ob,
    stride_oh,
    stride_on,
    stride_sb,
    stride_sh,
    stride_cb,
    stride_ch,
    heads,
    head_dim: gl.constexpr,
    mask_heads: gl.constexpr,
    aligned_16b: gl.constexpr,
):
    """Center per K1024 chunk, rotate with Hadamard, and store per-token INT8 keys on RDNA4."""
    chunk = gl.program_id(0)
    column_block = gl.program_id(1)
    batch = gl.program_id(2)
    batch_64 = batch.to(gl.int64)
    heads_per_program: gl.constexpr = 2 if head_dim == 64 else 1
    head_base = column_block * heads_per_program
    valid_count, full_tiles, has_partial_tile, tile_base = _resolve_chunk_bounds(chunk, key_length)

    if head_dim == 256:
        _key_mean, mean_bcast = _accumulate_chunk_mean_256_vec(
            key_ptr,
            batch,
            head_base,
            tile_base,
            full_tiles,
            has_partial_tile,
            stride_kb,
            stride_kh,
            stride_kn,
            key_length,
            valid_count,
            aligned_16b,
        )
        mean_tile = gl.zeros([32, 256], gl.float32, VEC_TILE_256_LAYOUT) + mean_bcast[None, :]
        rotated_mean_tile = _apply_signed_hadamard_256_vec(mean_tile)
        rows_local = gl.arange(0, 32, gl.SliceLayout(1, VEC_TILE_256_LAYOUT))
        row0 = gl.where((rows_local == 0)[:, None], rotated_mean_tile, 0.0)
        rotated_mean = gl.sum(gl.sum(gl.reshape(row0, [8, 4, 256]), axis=1), axis=0)
        cols = gl.arange(0, 256, rotated_mean.type.layout)
        gl.store(
            center_ptr
            + batch_64 * stride_cb.to(gl.int64)
            + head_base.to(gl.int64) * stride_ch.to(gl.int64)
            + chunk.to(gl.int64) * 256
            + cols,
            rotated_mean,
        )
        for tile in range(full_tiles):
            _quantize_key_k1024_tile_256(
                key_ptr,
                output_ptr,
                scale_ptr,
                mean_bcast,
                batch,
                batch_64,
                head_base,
                tile_base + tile,
                stride_kb,
                stride_kh,
                stride_kn,
                stride_ob,
                stride_oh,
                stride_on,
                stride_sb,
                stride_sh,
                key_length,
                storage_key_length,
                scale_groups,
                False,
                aligned_16b,
            )
        if has_partial_tile:
            _quantize_key_k1024_tile_256(
                key_ptr,
                output_ptr,
                scale_ptr,
                mean_bcast,
                batch,
                batch_64,
                head_base,
                tile_base + full_tiles,
                stride_kb,
                stride_kh,
                stride_kn,
                stride_ob,
                stride_oh,
                stride_on,
                stride_sb,
                stride_sh,
                key_length,
                storage_key_length,
                scale_groups,
                True,
                aligned_16b,
            )
        return

    _key_mean, mean_bcast = _accumulate_chunk_mean_vec(
        key_ptr,
        batch,
        head_base,
        tile_base,
        full_tiles,
        has_partial_tile,
        stride_kb,
        stride_kh,
        stride_kn,
        key_length,
        valid_count,
        heads,
        head_dim,
        mask_heads,
        aligned_16b,
    )
    # Rotate row 0 only before reducing across warps to avoid 64x overflow on 2^124 inputs.
    mean_tile = gl.zeros([64, 128], gl.float32, VEC_TILE_LAYOUT) + mean_bcast[None, :]
    rotated_mean_tile = apply_signed_hadamard_vec(mean_tile, head_dim)
    rows_local = gl.arange(0, 64, gl.SliceLayout(1, VEC_TILE_LAYOUT))
    rotated_mean = reduce_column_mean_vec(
        gl.where((rows_local == 0)[:, None], rotated_mean_tile, 0.0), 1.0
    )
    _store_chunk_summary_vec(
        center_ptr,
        rotated_mean,
        batch_64,
        chunk,
        stride_cb,
        stride_ch,
        head_base,
        heads,
        head_dim,
        mask_heads,
    )

    for tile in range(full_tiles):
        _quantize_key_k1024_tile(
            key_ptr,
            output_ptr,
            scale_ptr,
            mean_bcast,
            batch,
            batch_64,
            head_base,
            tile_base + tile,
            stride_kb,
            stride_kh,
            stride_kn,
            stride_ob,
            stride_oh,
            stride_on,
            stride_sb,
            stride_sh,
            key_length,
            storage_key_length,
            scale_groups,
            heads,
            head_dim,
            False,
            mask_heads,
            aligned_16b,
        )
    if has_partial_tile:
        _quantize_key_k1024_tile(
            key_ptr,
            output_ptr,
            scale_ptr,
            mean_bcast,
            batch,
            batch_64,
            head_base,
            tile_base + full_tiles,
            stride_kb,
            stride_kh,
            stride_kn,
            stride_ob,
            stride_oh,
            stride_on,
            stride_sb,
            stride_sh,
            key_length,
            storage_key_length,
            scale_groups,
            heads,
            head_dim,
            True,
            mask_heads,
            aligned_16b,
        )


@gluon.jit(do_not_specialize=_V1024_DO_NOT_SPECIALIZE)
def piper_prepare_value_k1024_amd_kernel(
    value_ptr,
    output_ptr,
    scale_multiplier_ptr,
    value_mean_ptr,
    key_length,
    meta_storage_length,
    stride_vb,
    stride_vh,
    stride_vn,
    stride_ob,
    stride_oh,
    stride_mb,
    stride_mh,
    stride_cb,
    stride_ch,
    heads,
    head_dim: gl.constexpr,
    mask_heads: gl.constexpr,
    aligned_16b: gl.constexpr,
):
    """Center per V1024 chunk and quantize into packed AMD-WMMA V storage on RDNA4."""
    chunk = gl.program_id(0)
    column_block = gl.program_id(1)
    batch = gl.program_id(2)
    batch_64 = batch.to(gl.int64)
    heads_per_program: gl.constexpr = 2 if head_dim == 64 else 1
    head_base = column_block * heads_per_program
    valid_count, full_tiles, has_partial_tile, tile_base = _resolve_chunk_bounds(chunk, key_length)

    if head_dim == 256:
        value_mean, mean_bcast = _accumulate_chunk_mean_256_vec(
            value_ptr,
            batch,
            head_base,
            tile_base,
            full_tiles,
            has_partial_tile,
            stride_vb,
            stride_vh,
            stride_vn,
            key_length,
            valid_count,
            aligned_16b,
        )
        cols = gl.arange(0, 256, value_mean.type.layout)
        gl.store(
            value_mean_ptr
            + batch_64 * stride_cb.to(gl.int64)
            + head_base.to(gl.int64) * stride_ch.to(gl.int64)
            + chunk.to(gl.int64) * 256
            + cols,
            value_mean,
        )
        scale_floor = gl.max(gl.abs(mean_bcast), axis=0) * GL_VALUE_MEAN_SCALE_FLOOR
        for tile in range(full_tiles):
            _quantize_value_k1024_tile_256(
                value_ptr,
                output_ptr,
                scale_multiplier_ptr,
                mean_bcast,
                scale_floor,
                batch,
                batch_64,
                head_base,
                tile_base + tile,
                stride_vb,
                stride_vh,
                stride_vn,
                stride_ob,
                stride_oh,
                stride_mb,
                stride_mh,
                key_length,
                meta_storage_length,
                False,
                aligned_16b,
            )
        if has_partial_tile:
            _quantize_value_k1024_tile_256(
                value_ptr,
                output_ptr,
                scale_multiplier_ptr,
                mean_bcast,
                scale_floor,
                batch,
                batch_64,
                head_base,
                tile_base + full_tiles,
                stride_vb,
                stride_vh,
                stride_vn,
                stride_ob,
                stride_oh,
                stride_mb,
                stride_mh,
                key_length,
                meta_storage_length,
                True,
                aligned_16b,
            )
        return

    value_mean, mean_bcast = _accumulate_chunk_mean_vec(
        value_ptr,
        batch,
        head_base,
        tile_base,
        full_tiles,
        has_partial_tile,
        stride_vb,
        stride_vh,
        stride_vn,
        key_length,
        valid_count,
        heads,
        head_dim,
        mask_heads,
        aligned_16b,
    )
    _store_chunk_summary_vec(
        value_mean_ptr,
        value_mean,
        batch_64,
        chunk,
        stride_cb,
        stride_ch,
        head_base,
        heads,
        head_dim,
        mask_heads,
    )
    if head_dim == 64:
        scale_floor = (
            gl.max(gl.abs(gl.reshape(mean_bcast, [2, 64])), axis=1) * GL_VALUE_MEAN_SCALE_FLOOR
        )
    else:
        scale_floor = gl.max(gl.abs(mean_bcast), axis=0) * GL_VALUE_MEAN_SCALE_FLOOR

    for tile in range(full_tiles):
        _quantize_value_k1024_tile(
            value_ptr,
            output_ptr,
            scale_multiplier_ptr,
            mean_bcast,
            scale_floor,
            batch,
            batch_64,
            head_base,
            tile_base + tile,
            stride_vb,
            stride_vh,
            stride_vn,
            stride_ob,
            stride_oh,
            stride_mb,
            stride_mh,
            key_length,
            meta_storage_length,
            heads,
            head_dim,
            False,
            mask_heads,
            aligned_16b,
        )
    if has_partial_tile:
        _quantize_value_k1024_tile(
            value_ptr,
            output_ptr,
            scale_multiplier_ptr,
            mean_bcast,
            scale_floor,
            batch,
            batch_64,
            head_base,
            tile_base + full_tiles,
            stride_vb,
            stride_vh,
            stride_vn,
            stride_ob,
            stride_oh,
            stride_mb,
            stride_mh,
            key_length,
            meta_storage_length,
            heads,
            head_dim,
            True,
            mask_heads,
            aligned_16b,
        )
