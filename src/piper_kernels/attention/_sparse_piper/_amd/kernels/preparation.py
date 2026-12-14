"""Pure AMD RDNA4 Gluon key/value operand-preparation kernels for Sparse Piper."""

# Gluon device parameters and layouts are not Python runtime values.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportCallIssue=false
# pyright: reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from piper_kernels._triton.primitives import gluon_round_to_int8
from piper_kernels.attention._kernels.piper._amd import quantization as amd_quantization


@gluon.jit
def _store_key_centers(
    center,
    key_center_ptr,
    key_center_scale_ptr,
    batch_head_64,
    storage_tiles_64,
    tile_index_64,
    head_base,
    heads,
    head_dim: gl.constexpr,
    mask_heads: gl.constexpr,
):
    """Quantize and store two-stage residual INT8 key centers for D64 or D128."""
    if head_dim == 64:
        center_heads = gl.reshape(center, [2, 64])
        center_scale_0 = amd_quantization.compute_int8_scale(gl.max(gl.abs(center_heads), axis=1))
        center_codes_0 = gluon_round_to_int8(center_heads / center_scale_0[:, None], symmetric=True)
        residual = center_heads - center_codes_0.to(gl.float32) * center_scale_0[:, None]
        center_scale_1 = amd_quantization.compute_int8_scale(gl.max(gl.abs(residual), axis=1))
        center_codes_1 = gluon_round_to_int8(residual / center_scale_1[:, None], symmetric=True)
        center_layout: gl.constexpr = center_codes_0.type.layout
        center_head_offsets = gl.arange(0, 2, gl.SliceLayout(1, center_layout))
        feature_offsets = gl.arange(0, 64, gl.SliceLayout(0, center_layout))
        center_offsets = (
            (batch_head_64 + center_head_offsets[:, None].to(gl.int64)) * storage_tiles_64
            + tile_index_64
        ) * 128 + feature_offsets[None, :]
        scale_head_offsets = gl.arange(0, 2, center_scale_0.type.layout)
        center_scale_offsets = (
            (batch_head_64 + scale_head_offsets.to(gl.int64)) * storage_tiles_64 + tile_index_64
        ) * 2
        if mask_heads:
            center_mask_2d = ((head_base + center_head_offsets) < heads)[:, None]
            center_mask_1d = (head_base + scale_head_offsets) < heads
            gl.store(key_center_ptr + center_offsets, center_codes_0, mask=center_mask_2d)
            gl.store(key_center_ptr + center_offsets + 64, center_codes_1, mask=center_mask_2d)
            gl.store(
                key_center_scale_ptr + center_scale_offsets, center_scale_0, mask=center_mask_1d
            )
            gl.store(
                key_center_scale_ptr + center_scale_offsets + 1,
                center_scale_1,
                mask=center_mask_1d,
            )
        else:
            gl.store(key_center_ptr + center_offsets, center_codes_0)
            gl.store(key_center_ptr + center_offsets + 64, center_codes_1)
            gl.store(key_center_scale_ptr + center_scale_offsets, center_scale_0)
            gl.store(key_center_scale_ptr + center_scale_offsets + 1, center_scale_1)
        return
    center_scale_0 = amd_quantization.compute_int8_scale(gl.max(gl.abs(center), axis=0))
    center_codes_0 = gluon_round_to_int8(center / center_scale_0, symmetric=True)
    residual = center - center_codes_0.to(gl.float32) * center_scale_0
    center_scale_1 = amd_quantization.compute_int8_scale(gl.max(gl.abs(residual), axis=0))
    center_codes_1 = gluon_round_to_int8(residual / center_scale_1, symmetric=True)
    feature_offsets = gl.arange(0, 128, center_codes_0.type.layout)
    center_offsets = (batch_head_64 * storage_tiles_64 + tile_index_64) * 256 + feature_offsets
    gl.store(key_center_ptr + center_offsets, center_codes_0)
    gl.store(key_center_ptr + center_offsets + 128, center_codes_1)
    center_scale_offsets = (batch_head_64 * storage_tiles_64 + tile_index_64) * 2
    gl.store(key_center_scale_ptr + center_scale_offsets, center_scale_0)
    gl.store(key_center_scale_ptr + center_scale_offsets + 1, center_scale_1)


@gluon.jit(do_not_specialize=(*amd_quantization.PREP_COMMON_DO_NOT_SPECIALIZE, "sparse_key_blocks"))
def sparse_piper_prepare_key_amd_kernel(
    key_ptr,
    key_int8_ptr,
    key_scale_ptr,
    key_center_ptr,
    key_center_scale_ptr,
    key_summary_ptr,
    key_aux_ptr,
    block_lengths_ptr,
    logical_sequence_length,
    storage_tiles,
    sparse_key_blocks,
    stride_b,
    stride_h,
    stride_n,
    heads,
    heads_inner,
    head_dim: gl.constexpr,
    emit_summaries: gl.constexpr,
    mask_block_lengths: gl.constexpr,
    mask_rows: gl.constexpr,
    mask_heads: gl.constexpr,
    aligned_16b: gl.constexpr,
):
    """Quantize K64-centered keys in Gluon with optional min/max routing summaries."""
    batch_index, tile_index, head_base, batch_head_index = amd_quantization.resolve_vec_tile_ids(
        heads, heads_inner, head_dim
    )
    batch_head_64 = batch_head_index.to(gl.int64)
    storage_tiles_64 = storage_tiles.to(gl.int64)
    tile_index_64 = tile_index.to(gl.int64)

    values, row_valid = amd_quantization.load_tile_vec(
        key_ptr,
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

    if emit_summaries and tile_index < sparse_key_blocks:
        col_max, col_min = amd_quantization.reduce_column_minmax_vec(
            values,
            row_valid,
            mask_rows=mask_rows,
            broadcast_to_tile=False,
        )
        amd_quantization.store_summary_vec(
            key_summary_ptr,
            col_max,
            batch_head_index,
            tile_index,
            sparse_key_blocks,
            head_base,
            heads,
            head_dim=head_dim,
            mask_heads=mask_heads,
        )
        amd_quantization.store_summary_vec(
            key_aux_ptr,
            col_min,
            batch_head_index,
            tile_index,
            sparse_key_blocks,
            head_base,
            heads,
            head_dim=head_dim,
            mask_heads=mask_heads,
        )

    rotated = amd_quantization.apply_signed_hadamard_vec(values, head_dim)
    if mask_rows:
        rotated = gl.where(row_valid[:, None], rotated, 0.0)

    rotated_max, rotated_min = amd_quantization.reduce_column_minmax_vec(
        rotated,
        row_valid,
        mask_rows=mask_rows,
        broadcast_to_tile=True,
    )
    if mask_rows:
        center = gl.where(rotated_max >= rotated_min, 0.5 * (rotated_max + rotated_min), 0.0)
    else:
        center = 0.5 * (rotated_max + rotated_min)
    center = gl.convert_layout(center, gl.SliceLayout(0, rotated.type.layout))

    _store_key_centers(
        center,
        key_center_ptr,
        key_center_scale_ptr,
        batch_head_64,
        storage_tiles_64,
        tile_index_64,
        head_base,
        heads,
        head_dim,
        mask_heads,
    )

    centered = rotated - center[None, :]
    if mask_rows:
        centered = gl.where(row_valid[:, None], centered, 0.0)

    if head_dim == 64:
        centered_heads = gl.reshape(centered, [64, 2, 64])
        key_scale = amd_quantization.compute_int8_scale(
            gl.max(gl.max(gl.abs(centered_heads), axis=2), axis=0)
        )
        key_codes = gl.reshape(
            gluon_round_to_int8(centered_heads / key_scale[None, :, None], symmetric=True),
            [64, 128],
        )
        amd_quantization.store_head_major_vec(
            key_int8_ptr,
            key_codes,
            batch_head_index,
            tile_index,
            storage_tiles,
            head_base,
            heads,
            head_dim=head_dim,
            mask_heads=mask_heads,
        )
        scale_head_offsets = gl.arange(0, 2, key_scale.type.layout)
        key_scale_offsets = (
            batch_head_64 + scale_head_offsets.to(gl.int64)
        ) * storage_tiles_64 + tile_index_64
        if mask_heads:
            gl.store(
                key_scale_ptr + key_scale_offsets,
                key_scale,
                mask=(head_base + scale_head_offsets) < heads,
            )
        else:
            gl.store(key_scale_ptr + key_scale_offsets, key_scale)
    else:
        key_scale = amd_quantization.compute_int8_scale(
            gl.max(gl.max(gl.abs(centered), axis=1), axis=0)
        )
        key_codes = gluon_round_to_int8(centered / key_scale, symmetric=True)
        amd_quantization.store_head_major_vec(
            key_int8_ptr,
            key_codes,
            batch_head_index,
            tile_index,
            storage_tiles,
            head_base,
            heads,
            head_dim=head_dim,
            mask_heads=False,
        )
        gl.store(key_scale_ptr + batch_head_64 * storage_tiles_64 + tile_index_64, key_scale)


@gluon.jit(do_not_specialize=amd_quantization.PREP_COMMON_DO_NOT_SPECIALIZE)
def sparse_piper_prepare_value_amd_kernel(
    value_ptr,
    value_int8_ptr,
    value_scale_ptr,
    value_mean_ptr,
    block_lengths_ptr,
    logical_sequence_length,
    storage_tiles,
    stride_b,
    stride_h,
    stride_n,
    heads,
    heads_inner,
    head_dim: gl.constexpr,
    mask_block_lengths: gl.constexpr,
    mask_rows: gl.constexpr,
    mask_heads: gl.constexpr,
    aligned_16b: gl.constexpr,
):
    """Center values per K64 tile and store directly in packed ``ValueFormat.AMD_WMMA`` layout."""
    batch_index, tile_index, head_base, batch_head_index = amd_quantization.resolve_vec_tile_ids(
        heads, heads_inner, head_dim
    )
    batch_head_64 = batch_head_index.to(gl.int64)
    storage_tiles_64 = storage_tiles.to(gl.int64)
    tile_index_64 = tile_index.to(gl.int64)

    values, row_valid = amd_quantization.load_tile_vec(
        value_ptr,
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
    if mask_rows:
        valid_count = gl.maximum(gl.sum(row_valid.to(gl.int32), axis=0), 1).to(gl.float32)
        mean_bf16 = amd_quantization.reduce_column_mean_vec(values, valid_count).to(gl.bfloat16)
    else:
        mean_bf16 = amd_quantization.reduce_column_mean_vec(
            values, amd_quantization.GL_TILE_ROWS_F32
        ).to(gl.bfloat16)

    amd_quantization.store_summary_vec(
        value_mean_ptr,
        mean_bf16,
        batch_head_index,
        tile_index,
        storage_tiles,
        head_base,
        heads,
        head_dim=head_dim,
        mask_heads=mask_heads,
    )

    mean_f32 = gl.convert_layout(mean_bf16.to(gl.float32), gl.SliceLayout(0, values.type.layout))
    centered = values - mean_f32[None, :]
    if mask_rows:
        centered = gl.where(row_valid[:, None], centered, 0.0)

    if head_dim == 64:
        centered_heads = gl.reshape(centered, [64, 2, 64])
        residual_scale = amd_quantization.compute_int8_scale(
            gl.max(gl.max(gl.abs(centered_heads), axis=2), axis=0)
        )
        mean_magnitude = gl.convert_layout(
            gl.max(gl.abs(gl.reshape(mean_f32, [2, 64])), axis=1), residual_scale.type.layout
        )
        value_scale = gl.maximum(
            residual_scale, mean_magnitude * amd_quantization.GL_VALUE_MEAN_SCALE_FLOOR
        )
        value_codes = gl.reshape(
            gluon_round_to_int8(centered_heads / value_scale[None, :, None], symmetric=True),
            [64, 128],
        )
        scale_head_offsets = gl.arange(0, 2, value_scale.type.layout)
        value_scale_offsets = (
            batch_head_64 + scale_head_offsets.to(gl.int64)
        ) * storage_tiles_64 + tile_index_64
        if mask_heads:
            gl.store(
                value_scale_ptr + value_scale_offsets,
                value_scale * amd_quantization.GL_P_UINT8_RANGE,
                mask=(head_base + scale_head_offsets) < heads,
            )
        else:
            gl.store(
                value_scale_ptr + value_scale_offsets,
                value_scale * amd_quantization.GL_P_UINT8_RANGE,
            )
    else:
        residual_scale = amd_quantization.compute_int8_scale(
            gl.max(gl.max(gl.abs(centered), axis=1), axis=0)
        )
        mean_magnitude = gl.max(gl.abs(mean_f32), axis=0)
        value_scale = gl.maximum(
            residual_scale, mean_magnitude * amd_quantization.GL_VALUE_MEAN_SCALE_FLOOR
        )
        value_codes = gluon_round_to_int8(centered / value_scale, symmetric=True)
        gl.store(
            value_scale_ptr + batch_head_64 * storage_tiles_64 + tile_index_64,
            value_scale * amd_quantization.GL_P_UINT8_RANGE,
        )

    # Fold AMD-WMMA token bit3<->bit4 swizzle into the transpose so stores vectorize cleanly.
    value_store_layout: gl.constexpr = amd_quantization.VALUE_STORE_LAYOUT
    value_swizzled = gl.reshape(
        gl.permute(gl.reshape(value_codes, [2, 2, 2, 8, 128]), [4, 0, 2, 1, 3]),
        [128, 64],
    )
    value_transposed = gl.convert_layout(value_swizzled, value_store_layout)
    feature_offsets = gl.arange(0, 128, gl.SliceLayout(1, value_store_layout))
    token_offsets = gl.arange(0, 64, gl.SliceLayout(0, value_store_layout))
    if head_dim == 64:
        local_head = feature_offsets // 64
        value_offsets = (
            (
                (
                    (batch_head_64 + local_head[:, None].to(gl.int64)) * storage_tiles_64
                    + tile_index_64
                )
                * 64
                + (feature_offsets % 64)[:, None]
            )
            * amd_quantization.GL_TILE_ROWS
        ) + token_offsets[None, :]
        if mask_heads:
            gl.store(
                value_int8_ptr + value_offsets,
                value_transposed,
                mask=((head_base + local_head) < heads)[:, None],
            )
        else:
            gl.store(value_int8_ptr + value_offsets, value_transposed)
    else:
        value_offsets = (
            (batch_head_64 * storage_tiles_64 + tile_index_64) * 128 + feature_offsets[:, None]
        ) * amd_quantization.GL_TILE_ROWS + token_offsets[None, :]
        gl.store(value_int8_ptr + value_offsets, value_transposed)
