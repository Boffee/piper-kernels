"""Shared vectorized 8-warp RDNA4 Gluon quantization primitives for Q, K1024, and V1024."""

# Gluon device parameters, layouts, and static tuples are not Python runtime values.
# ruff: noqa: ANN001, ANN202, PLR0913, PLR0917
# pyright: reportArgumentType=false, reportAssignmentType=false, reportCallIssue=false
# pyright: reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false

from __future__ import annotations

import torch
import triton
from torch._subclasses.fake_tensor import is_fake
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from piper_kernels._triton.amd_compiler_workarounds import LDS_ONLY_FENCE_ATTRS
from piper_kernels._triton.runtime import device_context
from piper_kernels.attention.kernels._grid import select_block_grid
from piper_kernels.attention.kernels.qk_quantization.int8.sage._rotation import (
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
GL_LOG2_E = gl.constexpr(1.4426950408889634)
GL_INT8_RANGE = gl.constexpr(127.0)
GL_SCALE_EPSILON = gl.constexpr(1e-7)
GL_VALUE_MEAN_SCALE_FLOOR = gl.constexpr(2.0**-80)
GL_P_UINT8_RANGE = gl.constexpr(255.0)
GL_D128_NORM = gl.constexpr(0.08838834764831845)
GL_D64_NORM = gl.constexpr(0.125)

VALUE_STORE_LAYOUT = gl.constexpr(gl.BlockedLayout([1, 8], [4, 8], [8, 1], [1, 0]))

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
    "num_slots",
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
    "num_slots",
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
_SWIZZLE_SWAP_CONSTRAINTS = gl.constexpr(",".join(["=&v"] * 8 + ["v"] * 8))


def is_aligned_16b(tensor: torch.Tensor) -> bool:
    """Return whether vector loads along features satisfy 16-byte address alignment."""
    element_bytes = tensor.element_size()
    return (
        (8 * element_bytes) % 16 == 0
        and tensor.stride(3) == 1
        and (is_fake(tensor) or tensor.data_ptr() % 16 == 0)
        and all((stride * element_bytes) % 16 == 0 for stride in tensor.stride()[:3])
    )


def _is_aligned_kv_strides(
    input_tensor: torch.Tensor,
    input_stride_batch: int,
    input_stride_head: int,
    input_stride_token: int,
    output_tensor: torch.Tensor,
    output_stride_batch: int,
    output_stride_head: int,
    output_stride_token: int | None = None,
) -> bool:
    """Check 16-byte alignment on K/V inputs and 8-byte alignment on INT8 outputs."""
    element_bytes = input_tensor.element_size()
    input_aligned = (
        (8 * element_bytes) % 16 == 0
        and input_tensor.stride(-1) == 1
        and (is_fake(input_tensor) or input_tensor.data_ptr() % 16 == 0)
        and all(
            (stride * element_bytes) % 16 == 0
            for stride in (input_stride_batch, input_stride_head, input_stride_token)
        )
    )
    output_strides = (
        (output_stride_batch, output_stride_head)
        if output_stride_token is None
        else (output_stride_batch, output_stride_head, output_stride_token)
    )
    output_aligned = (
        output_tensor.stride(-1) == 1
        and (is_fake(output_tensor) or output_tensor.data_ptr() % 8 == 0)
        and all(stride % 8 == 0 for stride in output_strides)
    )
    return input_aligned and output_aligned


@gluon.jit
def resolve_vec_tile_ids(heads, heads_inner, head_dim: gl.constexpr):
    """Decode ``(batch_index, tile_index, head_base, batch_head_index)`` from grid IDs."""
    program_id_0 = gl.program_id(0)
    program_id_1 = gl.program_id(1)
    batch_index = gl.program_id(2)
    heads_per_program: gl.constexpr = 128 // head_dim
    column_block = gl.where(heads_inner != 0, program_id_0, program_id_1)
    tile_index = gl.where(heads_inner != 0, program_id_1, program_id_0)
    head_base = column_block * heads_per_program
    batch_head_index = batch_index * heads + head_base
    return batch_index, tile_index, head_base, batch_head_index


@gluon.jit
def round_to_int8(values):
    """Round symmetrically and clamp to INT8 codes in ``[-127, 127]``."""
    rounded = values + 0.5 * gl.where(values >= 0, 1.0, -1.0)
    return gl.maximum(-GL_INT8_RANGE, gl.minimum(GL_INT8_RANGE, rounded)).to(gl.int8)


@gluon.jit
def compute_int8_scale(maximum):
    """Compute positive INT8 quantization scale from an absolute maximum."""
    return maximum / GL_INT8_RANGE + GL_SCALE_EPSILON


@gluon.jit
def compute_hadamard_signs(column_offsets):
    """Return ``+1.0``/``-1.0`` signs for ``column_offsets`` in ``[0, 128)``."""
    word_group = column_offsets // 32
    words = gl.where(
        word_group == 0,
        _GL_HADAMARD_W0,
        gl.where(
            word_group == 1,
            _GL_HADAMARD_W1,
            gl.where(word_group == 2, _GL_HADAMARD_W2, _GL_HADAMARD_W3),
        ),
    ).to(gl.uint32)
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


@gluon.jit
def _compute_per_row_query_scales(
    raw_abs_max,
    sequence_first_row,
    row_offsets,
    logical_sequence_length,
    scale_factor,
    mask_rows: gl.constexpr,
):
    """Mask empty or zero-norm per-row query scales before INT8 division and base-2 storage."""
    raw_div = raw_abs_max / GL_INT8_RANGE
    row_indices = sequence_first_row + row_offsets
    inactive = raw_div == 0.0
    if mask_rows:
        inactive = inactive | (row_indices >= logical_sequence_length)
    return (
        row_indices,
        gl.where(inactive, 1.0, raw_div),
        gl.where(inactive, 0.0, raw_div * scale_factor),
    )


@gluon.jit(do_not_specialize=PREP_COMMON_DO_NOT_SPECIALIZE)
def _prepare_query_kernel(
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
    per_row: gl.constexpr = False,
):
    """Quantize queries with signed Hadamard rotation and optional min+max summaries."""
    batch_index, tile_index, head_base, batch_head_index = resolve_vec_tile_ids(
        heads, heads_inner, head_dim
    )
    batch_head_64 = batch_head_index.to(gl.int64)
    storage_tiles_64 = storage_tiles.to(gl.int64)
    tile_index_64 = tile_index.to(gl.int64)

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
    scale_factor = softmax_scale * GL_LOG2_E
    sequence_first_row = tile_index_64 * GL_TILE_ROWS

    if head_dim == 64:
        if per_row:
            grouped = gl.reshape(rotated, [64, 2, 64])
            row_max = gl.max(gl.abs(grouped), axis=2)
            head_offsets = gl.arange(0, 2, gl.SliceLayout(0, row_max.type.layout))  # pyright: ignore[reportAttributeAccessIssue]
            row_indices, raw_scale, stored_scale = _compute_per_row_query_scales(
                row_max,
                sequence_first_row,
                gl.arange(0, 64, gl.SliceLayout(1, row_max.type.layout))[:, None],  # pyright: ignore[reportAttributeAccessIssue]
                logical_sequence_length,
                scale_factor,
                mask_rows=mask_rows,
            )
            query_codes = gl.reshape(round_to_int8(grouped / raw_scale[:, :, None]), [64, 128])
            scale_offsets = (batch_head_64 + head_offsets[None, :].to(gl.int64)) * (
                storage_tiles_64 * GL_TILE_ROWS
            ) + row_indices
        else:
            grouped = gl.reshape(rotated, [2, GL_QUERY_SCALE_ROWS, 2, 64])
            raw_scale = compute_int8_scale(gl.max(gl.max(gl.abs(grouped), axis=3), axis=1))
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
                round_to_int8(grouped / raw_scale[:, None, :, None]), [64, 128]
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
        if per_row:
            row_max = gl.max(gl.abs(rotated), axis=1)
            row_indices, raw_scale, stored_scale = _compute_per_row_query_scales(
                row_max,
                sequence_first_row,
                gl.arange(0, 64, row_max.type.layout),  # pyright: ignore[reportAttributeAccessIssue]
                logical_sequence_length,
                scale_factor,
                mask_rows=mask_rows,
            )
            query_codes = round_to_int8(rotated / raw_scale[:, None])
            scale_offsets = batch_head_64 * (storage_tiles_64 * GL_TILE_ROWS) + row_indices
        else:
            grouped = gl.reshape(rotated, [2, GL_QUERY_SCALE_ROWS, 128])
            raw_scale = compute_int8_scale(gl.max(gl.max(gl.abs(grouped), axis=2), axis=1))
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
            query_codes = gl.reshape(round_to_int8(grouped / raw_scale[:, None, None]), [64, 128])
            scale_offsets = batch_head_64 * (storage_tiles_64 * 2) + (
                tile_index_64 * 2 + group_offsets
            )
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


def prepare_query(
    query: torch.Tensor,
    scale: float,
    *,
    storage_sequence_length: int,
    per_row: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize queries with signed Hadamard rotation into padded head-major storage."""
    batch, heads, logical_sequence_length, head_dim = query.shape
    storage_tiles = storage_sequence_length // TILE_ROWS
    query_int8 = torch.empty(
        (batch, heads, storage_sequence_length, head_dim),
        device=query.device,
        dtype=torch.int8,
    )
    query_scale = torch.empty(
        (batch, heads, storage_sequence_length if per_row else storage_tiles * 2),
        device=query.device,
        dtype=torch.float32,
    )
    if batch == 0 or heads == 0 or storage_tiles == 0:
        return query_int8, query_scale
    if logical_sequence_length == 0:
        with device_context(query.device):
            query_int8.zero_()
            query_scale.zero_()
        return query_int8, query_scale

    grid, heads_inner = select_block_grid(query, storage_tiles, heads_per_program=128 // head_dim)
    with device_context(query.device):
        _prepare_query_kernel[grid](
            query,
            query_int8,
            query_scale,
            query_scale,
            query_scale,
            logical_sequence_length,
            storage_tiles,
            query.stride(0),
            query.stride(1),
            query.stride(2),
            heads,
            heads_inner,
            float(scale),
            head_dim,
            False,
            False,
            logical_sequence_length != storage_sequence_length,
            head_dim == 64 and (heads % 2 != 0),
            is_aligned_16b(query),
            per_row=per_row,
            num_warps=8,
            num_stages=1,
            llvm_fn_attrs=PREP_LLVM_FN_ATTRS,
        )
    return query_int8, query_scale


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
    scatter_slots: gl.constexpr,
    mask_heads: gl.constexpr,
):
    """Store one ``[128]`` FP32 K/V chunk summary into strided chunk storage."""
    columns = gl.arange(0, 128, summary.type.layout)
    outer_base = out_outer * stride_cb.to(gl.int64)
    chunk_offset = 0 if scatter_slots else out_chunk.to(gl.int64) * head_dim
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
def _accumulate_chunk_sum_vec(
    input_ptr,
    in_outer,
    head_base,
    in_tile_base,
    full_tiles,
    has_partial_tile,
    stride_b,
    stride_h,
    stride_n,
    active_key_length,
    valid_count,
    heads,
    head_dim: gl.constexpr,
    scatter_slots: gl.constexpr,
    mask_heads: gl.constexpr,
    aligned_16b: gl.constexpr,
):
    """Load all active tiles of one K1024/V1024 chunk and return column mean in VEC slice."""
    sum_acc = gl.zeros([64, 128], gl.float32, VEC_TILE_LAYOUT)
    for tile in range(full_tiles):
        tile_index = tile if scatter_slots else in_tile_base + tile
        values, _row_valid = load_tile_vec(
            input_ptr,
            in_outer,
            head_base,
            tile_index,
            stride_b,
            stride_h,
            stride_n,
            input_ptr,
            active_key_length,
            heads,
            head_dim,
            False,
            False,
            mask_heads,
            aligned_16b,
        )
        sum_acc = sum_acc + values
    if (not scatter_slots) and has_partial_tile:
        partial_index = in_tile_base + full_tiles
        values, _row_valid = load_tile_vec(
            input_ptr,
            in_outer,
            head_base,
            partial_index,
            stride_b,
            stride_h,
            stride_n,
            input_ptr,
            active_key_length,
            heads,
            head_dim,
            False,
            True,
            mask_heads,
            aligned_16b,
        )
        sum_acc = sum_acc + values
    mean = reduce_column_mean_vec(sum_acc, gl.maximum(valid_count, 1).to(gl.float32))
    return mean, gl.convert_layout(mean, gl.SliceLayout(0, VEC_TILE_LAYOUT))


@gluon.jit
def _quantize_key_k1024_tile(
    key_ptr,
    output_ptr,
    scale_ptr,
    mean_bcast,
    in_outer,
    out_outer,
    head_base,
    in_tile,
    out_tile,
    stride_kb,
    stride_kh,
    stride_kn,
    stride_ob,
    stride_oh,
    stride_on,
    stride_sb,
    stride_sh,
    active_key_length,
    storage_key_length,
    scale_groups,
    heads,
    head_dim: gl.constexpr,
    scatter_slots: gl.constexpr,
    mask_rows: gl.constexpr,
    mask_heads: gl.constexpr,
    aligned_16b: gl.constexpr,
):
    """Center, rotate, quantize, and store one ``[64, 128]`` K64 tile."""
    values, row_valid = load_tile_vec(
        key_ptr,
        in_outer,
        head_base,
        in_tile,
        stride_kb,
        stride_kh,
        stride_kn,
        key_ptr,
        active_key_length,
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

    out_tile_64 = out_tile.to(gl.int64)
    scale_base = out_outer * stride_sb.to(gl.int64) + out_tile_64
    if head_dim == 64:
        rotated_heads = gl.reshape(rotated, [64, 2, 64])
        key_scale = compute_int8_scale(gl.max(gl.max(gl.abs(rotated_heads), axis=2), axis=0))
        key_codes = gl.reshape(round_to_int8(rotated_heads / key_scale[None, :, None]), [64, 128])
        scale_heads = gl.arange(0, 2, key_scale.type.layout)
        scale_offsets = scale_base + (head_base + scale_heads).to(gl.int64) * stride_sh.to(gl.int64)
        if scatter_slots or (out_tile_64 < scale_groups.to(gl.int64)):
            if mask_heads:
                gl.store(
                    scale_ptr + scale_offsets,
                    key_scale,
                    mask=(head_base + scale_heads) < heads,
                )
            else:
                gl.store(scale_ptr + scale_offsets, key_scale)
    else:
        key_scale = compute_int8_scale(gl.max(gl.max(gl.abs(rotated), axis=1), axis=0))
        key_codes = round_to_int8(rotated / key_scale)
        scale_offset = scale_base + head_base.to(gl.int64) * stride_sh.to(gl.int64)
        if scatter_slots or (out_tile_64 < scale_groups.to(gl.int64)):
            gl.store(scale_ptr + scale_offset, key_scale)

    layout: gl.constexpr = key_codes.type.layout
    rows_local = gl.arange(0, 64, gl.SliceLayout(1, layout))
    columns = gl.arange(0, 128, gl.SliceLayout(0, layout))
    out_rows = out_tile_64 * GL_TILE_ROWS + rows_local
    out_base = out_outer * stride_ob.to(gl.int64) + out_rows[:, None] * stride_on.to(gl.int64)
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
    in_outer,
    out_outer,
    head_base,
    in_tile,
    out_tile,
    stride_vb,
    stride_vh,
    stride_vn,
    stride_ob,
    stride_oh,
    stride_mb,
    stride_mh,
    active_key_length,
    meta_storage_length,
    heads,
    scale_by_p_range: gl.constexpr,
    scatter_slots: gl.constexpr,
    head_dim: gl.constexpr,
    mask_rows: gl.constexpr,
    mask_heads: gl.constexpr,
    aligned_16b: gl.constexpr,
):
    """Center, quantize, and pack one ``[64, 128]`` V64 tile into AMD-WMMA layout."""
    values, row_valid = load_tile_vec(
        value_ptr,
        in_outer,
        head_base,
        in_tile,
        stride_vb,
        stride_vh,
        stride_vn,
        value_ptr,
        active_key_length,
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

    out_tile_64 = out_tile.to(gl.int64)
    meta_base = out_outer * stride_mb.to(gl.int64) + out_tile_64 * GL_TILE_ROWS
    if head_dim == 64:
        centered_heads = gl.reshape(centered, [64, 2, 64])
        residual_scale = compute_int8_scale(gl.max(gl.abs(centered_heads), axis=2))
        floor_local = gl.convert_layout(scale_floor, gl.SliceLayout(0, residual_scale.type.layout))
        value_scale = gl.maximum(residual_scale, floor_local[None, :])
        value_codes = gl.reshape(round_to_int8(centered_heads / value_scale[:, :, None]), [64, 128])
        scale_layout: gl.constexpr = value_scale.type.layout
        meta_rows = gl.arange(0, 64, gl.SliceLayout(1, scale_layout))
        scale_heads = gl.arange(0, 2, gl.SliceLayout(0, scale_layout))
        out_rows = out_tile_64 * GL_TILE_ROWS + meta_rows
        scale_offsets = (
            meta_base
            + (head_base + scale_heads[None, :]).to(gl.int64) * stride_mh.to(gl.int64)
            + meta_rows[:, None]
        )
        stored_scale = value_scale * GL_P_UINT8_RANGE if scale_by_p_range else value_scale
        head_valid = (head_base + scale_heads) < heads
        if (not scatter_slots) and mask_rows:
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
        residual_scale = compute_int8_scale(gl.max(gl.abs(centered), axis=1))
        value_scale = gl.maximum(residual_scale, scale_floor)
        value_codes = round_to_int8(centered / value_scale[:, None])
        meta_rows = gl.arange(0, 64, value_scale.type.layout)
        out_rows = out_tile_64 * GL_TILE_ROWS + meta_rows
        scale_offsets = meta_base + head_base.to(gl.int64) * stride_mh.to(gl.int64) + meta_rows
        stored_scale = value_scale * GL_P_UINT8_RANGE if scale_by_p_range else value_scale
        if (not scatter_slots) and mask_rows:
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
        out_outer,
        head_base,
        out_tile_64,
        stride_ob,
        stride_oh,
        heads,
        head_dim,
        mask_heads,
        aligned_16b,
    )


@gluon.jit
def _resolve_chunk_bounds(
    slot_ids_ptr,
    batch,
    chunk,
    key_length,
    has_key_lengths: gl.constexpr,
):
    """Resolve active length, valid token count, and tile range for a dense/tail chunk."""
    active_key_length = (
        gl.minimum(gl.maximum(gl.load(slot_ids_ptr + batch), 0), key_length)
        if has_key_lengths
        else key_length
    )
    chunk_start = chunk.to(gl.int64) * GL_CENTER_CHUNK
    valid_count = gl.maximum(
        gl.minimum(GL_CENTER_CHUNK, active_key_length.to(gl.int64) - chunk_start),
        0,
    ).to(gl.int32)
    full_tiles = valid_count // GL_TILE_ROWS
    has_partial_tile = (valid_count % GL_TILE_ROWS) != 0
    tile_base = chunk.to(gl.int64) * GL_TILES_PER_CHUNK
    return active_key_length, valid_count, full_tiles, has_partial_tile, tile_base


@gluon.jit(do_not_specialize=_K1024_DO_NOT_SPECIALIZE)
def _prepare_key_k1024_kernel(
    key_ptr,
    output_ptr,
    scale_ptr,
    center_ptr,
    slot_ids_ptr,
    key_length,
    storage_key_length,
    scale_groups,
    num_slots,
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
    scatter_slots: gl.constexpr,
    head_dim: gl.constexpr,
    has_key_lengths: gl.constexpr,
    mask_heads: gl.constexpr,
    aligned_16b: gl.constexpr,
):
    """Center per K1024 chunk, rotate with signed Hadamard, and store K64 INT8 keys on RDNA4."""
    gl.static_assert(not (scatter_slots and has_key_lengths))
    chunk = gl.program_id(0)
    column_block = gl.program_id(1)
    batch = gl.program_id(2)
    heads_per_program: gl.constexpr = 128 // head_dim
    head_base = column_block * heads_per_program

    if scatter_slots:
        slot = gl.load(slot_ids_ptr + chunk)
        active_chunk = (slot >= 0) & (slot < num_slots)
        in_outer = chunk
        out_outer = slot.to(gl.int64)
        active_key_length = GL_CENTER_CHUNK
        valid_count = GL_CENTER_CHUNK
        full_tiles = GL_TILES_PER_CHUNK
        has_partial_tile = False
        in_tile_base = 0
        out_tile_base = 0
    else:
        active_chunk = True
        in_outer = batch
        out_outer = batch.to(gl.int64)
        active_key_length, valid_count, full_tiles, has_partial_tile, in_tile_base = (
            _resolve_chunk_bounds(slot_ids_ptr, batch, chunk, key_length, has_key_lengths)
        )
        out_tile_base = in_tile_base

    if active_chunk:
        _key_mean, mean_bcast = _accumulate_chunk_sum_vec(
            key_ptr,
            in_outer,
            head_base,
            in_tile_base,
            full_tiles,
            has_partial_tile,
            stride_kb,
            stride_kh,
            stride_kn,
            active_key_length,
            valid_count,
            heads,
            head_dim,
            scatter_slots,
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
            out_outer,
            chunk,
            stride_cb,
            stride_ch,
            head_base,
            heads,
            head_dim,
            scatter_slots,
            mask_heads,
        )

        for tile in range(full_tiles):
            in_tile = tile if scatter_slots else in_tile_base + tile
            out_tile = tile if scatter_slots else out_tile_base + tile
            _quantize_key_k1024_tile(
                key_ptr,
                output_ptr,
                scale_ptr,
                mean_bcast,
                in_outer,
                out_outer,
                head_base,
                in_tile,
                out_tile,
                stride_kb,
                stride_kh,
                stride_kn,
                stride_ob,
                stride_oh,
                stride_on,
                stride_sb,
                stride_sh,
                active_key_length,
                storage_key_length,
                scale_groups,
                heads,
                head_dim,
                scatter_slots,
                False,
                mask_heads,
                aligned_16b,
            )
        if (not scatter_slots) and has_partial_tile:
            in_tile = in_tile_base + full_tiles
            out_tile = out_tile_base + full_tiles
            _quantize_key_k1024_tile(
                key_ptr,
                output_ptr,
                scale_ptr,
                mean_bcast,
                in_outer,
                out_outer,
                head_base,
                in_tile,
                out_tile,
                stride_kb,
                stride_kh,
                stride_kn,
                stride_ob,
                stride_oh,
                stride_on,
                stride_sb,
                stride_sh,
                active_key_length,
                storage_key_length,
                scale_groups,
                heads,
                head_dim,
                scatter_slots,
                True,
                mask_heads,
                aligned_16b,
            )


@gluon.jit(do_not_specialize=_V1024_DO_NOT_SPECIALIZE)
def _prepare_value_k1024_kernel(
    value_ptr,
    output_ptr,
    scale_multiplier_ptr,
    value_mean_ptr,
    slot_ids_ptr,
    key_length,
    meta_storage_length,
    num_slots,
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
    scale_by_p_range: gl.constexpr,
    scatter_slots: gl.constexpr,
    head_dim: gl.constexpr,
    has_key_lengths: gl.constexpr,
    mask_heads: gl.constexpr,
    aligned_16b: gl.constexpr,
):
    """Center per V1024 chunk and quantize into packed AMD-WMMA V storage on RDNA4."""
    gl.static_assert(not (scatter_slots and has_key_lengths))
    chunk = gl.program_id(0)
    column_block = gl.program_id(1)
    batch = gl.program_id(2)
    heads_per_program: gl.constexpr = 128 // head_dim
    head_base = column_block * heads_per_program

    if scatter_slots:
        slot = gl.load(slot_ids_ptr + chunk)
        active_chunk = (slot >= 0) & (slot < num_slots)
        in_outer = chunk
        out_outer = slot.to(gl.int64)
        active_key_length = GL_CENTER_CHUNK
        valid_count = GL_CENTER_CHUNK
        full_tiles = GL_TILES_PER_CHUNK
        has_partial_tile = False
        in_tile_base = 0
        out_tile_base = 0
    else:
        active_chunk = True
        in_outer = batch
        out_outer = batch.to(gl.int64)
        active_key_length, valid_count, full_tiles, has_partial_tile, in_tile_base = (
            _resolve_chunk_bounds(slot_ids_ptr, batch, chunk, key_length, has_key_lengths)
        )
        out_tile_base = in_tile_base

    if active_chunk:
        value_mean, mean_bcast = _accumulate_chunk_sum_vec(
            value_ptr,
            in_outer,
            head_base,
            in_tile_base,
            full_tiles,
            has_partial_tile,
            stride_vb,
            stride_vh,
            stride_vn,
            active_key_length,
            valid_count,
            heads,
            head_dim,
            scatter_slots,
            mask_heads,
            aligned_16b,
        )
        _store_chunk_summary_vec(
            value_mean_ptr,
            value_mean,
            out_outer,
            chunk,
            stride_cb,
            stride_ch,
            head_base,
            heads,
            head_dim,
            scatter_slots,
            mask_heads,
        )
        if head_dim == 64:
            scale_floor = (
                gl.max(gl.abs(gl.reshape(mean_bcast, [2, 64])), axis=1) * GL_VALUE_MEAN_SCALE_FLOOR
            )
        else:
            scale_floor = gl.max(gl.abs(mean_bcast), axis=0) * GL_VALUE_MEAN_SCALE_FLOOR

        for tile in range(full_tiles):
            in_tile = tile if scatter_slots else in_tile_base + tile
            out_tile = tile if scatter_slots else out_tile_base + tile
            _quantize_value_k1024_tile(
                value_ptr,
                output_ptr,
                scale_multiplier_ptr,
                mean_bcast,
                scale_floor,
                in_outer,
                out_outer,
                head_base,
                in_tile,
                out_tile,
                stride_vb,
                stride_vh,
                stride_vn,
                stride_ob,
                stride_oh,
                stride_mb,
                stride_mh,
                active_key_length,
                meta_storage_length,
                heads,
                scale_by_p_range,
                scatter_slots,
                head_dim,
                False,
                mask_heads,
                aligned_16b,
            )
        if (not scatter_slots) and has_partial_tile:
            in_tile = in_tile_base + full_tiles
            out_tile = out_tile_base + full_tiles
            _quantize_value_k1024_tile(
                value_ptr,
                output_ptr,
                scale_multiplier_ptr,
                mean_bcast,
                scale_floor,
                in_outer,
                out_outer,
                head_base,
                in_tile,
                out_tile,
                stride_vb,
                stride_vh,
                stride_vn,
                stride_ob,
                stride_oh,
                stride_mb,
                stride_mh,
                active_key_length,
                meta_storage_length,
                heads,
                scale_by_p_range,
                scatter_slots,
                head_dim,
                True,
                mask_heads,
                aligned_16b,
            )


def prepare_key_k1024(
    key: torch.Tensor,
    *,
    storage_key_length: int,
    scale_storage_length: int | None = None,
    out: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    key_lengths: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize K1024-centered K64 keys on RDNA4 into ``(key_int8, key_scale, key_center)``."""
    batch, heads, key_length, head_dim = key.shape
    chunk_count = int(triton.cdiv(key_length, CENTER_CHUNK))
    scale_length = key_length if scale_storage_length is None else scale_storage_length
    scale_count = int(triton.cdiv(scale_length, TILE_ROWS))
    if out is None:
        key_int8 = torch.empty(
            (batch, heads, storage_key_length, head_dim),
            device=key.device,
            dtype=torch.int8,
        )
        key_scale = torch.empty((batch, heads, scale_count), device=key.device, dtype=torch.float32)
        key_center = torch.empty(
            (batch, heads, chunk_count, head_dim),
            device=key.device,
            dtype=torch.float32,
        )
    else:
        key_int8, key_scale, key_center = out
    if batch == 0 or heads == 0 or chunk_count == 0:
        return key_int8, key_scale, key_center

    stride_kb = 0 if batch <= 1 else key.stride(0)
    stride_kh = 0 if heads <= 1 else key.stride(1)
    stride_kn = key.stride(2)
    stride_ob = 0 if batch <= 1 else key_int8.stride(0)
    stride_oh = 0 if heads <= 1 else key_int8.stride(1)
    stride_on = key_int8.stride(2)
    stride_sb = 0 if batch <= 1 else key_scale.stride(0)
    stride_sh = 0 if heads <= 1 else key_scale.stride(1)
    stride_cb = 0 if batch <= 1 else key_center.stride(0)
    stride_ch = 0 if heads <= 1 else key_center.stride(1)
    grid = (chunk_count, triton.cdiv(heads, 128 // head_dim), batch)
    aligned = _is_aligned_kv_strides(
        key,
        stride_kb,
        stride_kh,
        stride_kn,
        key_int8,
        stride_ob,
        stride_oh,
        stride_on,
    )
    with device_context(key.device):
        _prepare_key_k1024_kernel[grid](
            key,
            key_int8,
            key_scale,
            key_center,
            key_int8 if key_lengths is None else key_lengths,
            key_length,
            storage_key_length,
            key_scale.shape[2],
            0,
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
            scatter_slots=False,
            head_dim=head_dim,
            has_key_lengths=key_lengths is not None,
            mask_heads=head_dim == 64 and (heads % 2 != 0),
            aligned_16b=aligned,
            num_warps=8,
            num_stages=1,
            llvm_fn_attrs=PREP_LLVM_FN_ATTRS,
        )
    return key_int8, key_scale, key_center


def prepare_value_k1024(
    value: torch.Tensor,
    *,
    storage_key_length: int,
    scale_storage_length: int | None = None,
    scale_by_p_range: bool = True,
    log_scale_dtype: torch.dtype = torch.float32,
    key_lengths: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize V1024-centered AMD-WMMA values on RDNA4 without materializing global log scales."""
    batch, heads, key_length, head_dim = value.shape
    chunk_count = int(triton.cdiv(key_length, CENTER_CHUNK))
    meta_length = key_length if scale_storage_length is None else scale_storage_length
    value_int8 = torch.empty(
        (batch, heads, storage_key_length // TILE_ROWS, head_dim, TILE_ROWS),
        device=value.device,
        dtype=torch.int8,
    )
    value_scale_multiplier = torch.empty(
        (batch, heads, meta_length),
        device=value.device,
        dtype=torch.float32,
    )
    value_log_scale = torch.empty((1,), device=value.device, dtype=log_scale_dtype)
    value_mean = torch.empty(
        (batch, heads, chunk_count, head_dim),
        device=value.device,
        dtype=torch.float32,
    )
    if batch == 0 or heads == 0 or chunk_count == 0:
        return value_int8, value_scale_multiplier, value_log_scale, value_mean

    stride_vb = 0 if batch <= 1 else value.stride(0)
    stride_vh = 0 if heads <= 1 else value.stride(1)
    stride_vn = value.stride(2)
    stride_ob = 0 if batch <= 1 else value_int8.stride(0)
    stride_oh = 0 if heads <= 1 else value_int8.stride(1)
    stride_mb = 0 if batch <= 1 else value_scale_multiplier.stride(0)
    stride_mh = 0 if heads <= 1 else value_scale_multiplier.stride(1)
    stride_cb = 0 if batch <= 1 else value_mean.stride(0)
    stride_ch = 0 if heads <= 1 else value_mean.stride(1)
    grid = (chunk_count, triton.cdiv(heads, 128 // head_dim), batch)
    aligned = _is_aligned_kv_strides(
        value,
        stride_vb,
        stride_vh,
        stride_vn,
        value_int8,
        stride_ob,
        stride_oh,
    )
    with device_context(value.device):
        _prepare_value_k1024_kernel[grid](
            value,
            value_int8,
            value_scale_multiplier,
            value_mean,
            value_int8 if key_lengths is None else key_lengths,
            key_length,
            meta_length,
            0,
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
            scale_by_p_range=scale_by_p_range,
            scatter_slots=False,
            head_dim=head_dim,
            has_key_lengths=key_lengths is not None,
            mask_heads=head_dim == 64 and (heads % 2 != 0),
            aligned_16b=aligned,
            num_warps=8,
            num_stages=1,
            llvm_fn_attrs=PREP_LLVM_FN_ATTRS,
        )
    return value_int8, value_scale_multiplier, value_log_scale, value_mean


def freeze_kv_chunks(
    key: torch.Tensor,
    value: torch.Tensor,
    slot_ids: torch.Tensor,
    key_int8: torch.Tensor,
    key_scale: torch.Tensor,
    key_center: torch.Tensor,
    value_int8: torch.Tensor,
    value_scale: torch.Tensor,
    value_mean: torch.Tensor,
) -> None:
    """Quantize validated 1024-token chunks directly into RDNA4 persistent pool slots."""
    num_new, kv_heads, _, head_dim = key.shape
    num_slots = key_int8.shape[0]
    if num_new == 0 or num_slots == 0 or kv_heads == 0:
        return

    key_stride_chunk = 0 if num_new <= 1 else key.stride(0)
    key_stride_head = 0 if kv_heads <= 1 else key.stride(1)
    key_stride_token = key.stride(2)
    value_stride_chunk = 0 if num_new <= 1 else value.stride(0)
    value_stride_head = 0 if kv_heads <= 1 else value.stride(1)
    value_stride_token = value.stride(2)
    key_out_stride_slot = 0 if num_slots <= 1 else key_int8.stride(0)
    key_out_stride_head = 0 if kv_heads <= 1 else key_int8.stride(1)
    key_out_stride_token = key_int8.stride(2)
    key_scale_stride_slot = 0 if num_slots <= 1 else key_scale.stride(0)
    key_scale_stride_head = 0 if kv_heads <= 1 else key_scale.stride(1)
    key_center_stride_slot = 0 if num_slots <= 1 else key_center.stride(0)
    key_center_stride_head = 0 if kv_heads <= 1 else key_center.stride(1)
    value_out_stride_slot = 0 if num_slots <= 1 else value_int8.stride(0)
    value_out_stride_head = 0 if kv_heads <= 1 else value_int8.stride(1)
    value_scale_stride_slot = 0 if num_slots <= 1 else value_scale.stride(0)
    value_scale_stride_head = 0 if kv_heads <= 1 else value_scale.stride(1)
    value_mean_stride_slot = 0 if num_slots <= 1 else value_mean.stride(0)
    value_mean_stride_head = 0 if kv_heads <= 1 else value_mean.stride(1)

    grid = (num_new, triton.cdiv(kv_heads, 128 // head_dim), 1)
    mask_heads = head_dim == 64 and (kv_heads % 2 != 0)
    key_aligned = _is_aligned_kv_strides(
        key,
        key_stride_chunk,
        key_stride_head,
        key_stride_token,
        key_int8,
        key_out_stride_slot,
        key_out_stride_head,
        key_out_stride_token,
    )
    value_aligned = _is_aligned_kv_strides(
        value,
        value_stride_chunk,
        value_stride_head,
        value_stride_token,
        value_int8,
        value_out_stride_slot,
        value_out_stride_head,
    )

    with device_context(key.device):
        _prepare_key_k1024_kernel[grid](
            key,
            key_int8,
            key_scale,
            key_center,
            slot_ids,
            CENTER_CHUNK,
            CENTER_CHUNK,
            key_scale.shape[2],
            num_slots,
            key_stride_chunk,
            key_stride_head,
            key_stride_token,
            key_out_stride_slot,
            key_out_stride_head,
            key_out_stride_token,
            key_scale_stride_slot,
            key_scale_stride_head,
            key_center_stride_slot,
            key_center_stride_head,
            kv_heads,
            scatter_slots=True,
            head_dim=head_dim,
            has_key_lengths=False,
            mask_heads=mask_heads,
            aligned_16b=key_aligned,
            num_warps=8,
            num_stages=1,
            llvm_fn_attrs=PREP_LLVM_FN_ATTRS,
        )
        _prepare_value_k1024_kernel[grid](
            value,
            value_int8,
            value_scale,
            value_mean,
            slot_ids,
            CENTER_CHUNK,
            CENTER_CHUNK,
            num_slots,
            value_stride_chunk,
            value_stride_head,
            value_stride_token,
            value_out_stride_slot,
            value_out_stride_head,
            value_scale_stride_slot,
            value_scale_stride_head,
            value_mean_stride_slot,
            value_mean_stride_head,
            kv_heads,
            scale_by_p_range=False,
            scatter_slots=True,
            head_dim=head_dim,
            has_key_lengths=False,
            mask_heads=mask_heads,
            aligned_16b=value_aligned,
            num_warps=8,
            num_stages=1,
            llvm_fn_attrs=PREP_LLVM_FN_ATTRS,
        )
