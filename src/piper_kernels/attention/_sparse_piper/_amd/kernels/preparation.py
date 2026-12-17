"""Pure AMD RDNA4 Gluon key/value operand-preparation kernels for Sparse Piper."""

# Gluon device parameters and layouts are not Python runtime values.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportCallIssue=false
# pyright: reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from piper_kernels._triton.primitives import round_to_int8
from piper_kernels.attention._kernels.piper._amd import quantization as amd_quantization
from piper_kernels.attention._kernels.piper.kernels import piper_int8_scale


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
    """Quantize and store two-stage residual INT8 key centers for D64, D128, or D256."""
    if head_dim == 64:
        center_heads = gl.reshape(center, [2, 64])
        center_scale_0 = piper_int8_scale(gl.max(gl.abs(center_heads), axis=1))
        center_codes_0 = round_to_int8(center_heads / center_scale_0[:, None], symmetric=True)
        residual = center_heads - center_codes_0.to(gl.float32) * center_scale_0[:, None]
        center_scale_1 = piper_int8_scale(gl.max(gl.abs(residual), axis=1))
        center_codes_1 = round_to_int8(residual / center_scale_1[:, None], symmetric=True)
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
    else:
        center_scale_0 = piper_int8_scale(gl.max(gl.abs(center), axis=0))
        center_codes_0 = round_to_int8(center / center_scale_0, symmetric=True)
        residual = center - center_codes_0.to(gl.float32) * center_scale_0
        center_scale_1 = piper_int8_scale(gl.max(gl.abs(residual), axis=0))
        center_codes_1 = round_to_int8(residual / center_scale_1, symmetric=True)
        feature_offsets = gl.arange(0, head_dim, center_codes_0.type.layout)
        center_offsets = (batch_head_64 * storage_tiles_64 + tile_index_64) * (
            2 * head_dim
        ) + feature_offsets
        gl.store(key_center_ptr + center_offsets, center_codes_0)
        gl.store(key_center_ptr + center_offsets + head_dim, center_codes_1)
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
    """K64-mean-center and per-token quantize keys in Gluon with optional min/max summaries."""
    batch_index, tile_index, head_base, batch_head_index = amd_quantization.resolve_vec_tile_ids(
        heads, heads_inner, head_dim
    )
    batch_head_64 = batch_head_index.to(gl.int64)
    storage_tiles_64 = storage_tiles.to(gl.int64)
    tile_index_64 = tile_index.to(gl.int64)
    storage_rows = storage_tiles_64 * amd_quantization.GL_TILE_ROWS
    scale_batch_base = batch_index.to(gl.int64) * heads.to(gl.int64) * storage_rows

    if head_dim == 256:
        rot_sum_acc = gl.zeros([32, 256], gl.float32, amd_quantization.VEC_TILE_256_LAYOUT)
        valid_total = gl.zeros((), gl.int32)
        summary_layout: gl.constexpr = gl.SliceLayout(0, amd_quantization.VEC_TILE_256_LAYOUT)
        cmax_acc = gl.full([256], -float("inf"), gl.float32, summary_layout)
        cmin_acc = gl.full([256], float("inf"), gl.float32, summary_layout)
        for half_idx in gl.static_range(2):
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
                half_idx,
            )
            if emit_summaries:  # noqa: SIM102
                if tile_index < sparse_key_blocks:
                    cmax, cmin = amd_quantization.reduce_column_minmax_vec(
                        values,
                        row_valid,
                        mask_rows=mask_rows,
                        broadcast_to_tile=True,
                        head_dim=head_dim,
                    )
                    cmax_acc = gl.maximum(cmax_acc, cmax)
                    cmin_acc = gl.minimum(cmin_acc, cmin)
            rotated = amd_quantization.apply_signed_hadamard_vec(values, head_dim)
            if mask_rows:
                rotated = gl.where(row_valid[:, None], rotated, 0.0)
                valid_total = valid_total + gl.sum(row_valid.to(gl.int32), axis=0)
            rot_sum_acc = rot_sum_acc + rotated

        if emit_summaries:  # noqa: SIM102
            if tile_index < sparse_key_blocks:
                amd_quantization.store_summary_vec(
                    key_summary_ptr,
                    cmax_acc,
                    batch_head_index,
                    tile_index,
                    sparse_key_blocks,
                    head_base,
                    heads,
                    head_dim=head_dim,
                    mask_heads=False,
                )
                amd_quantization.store_summary_vec(
                    key_aux_ptr,
                    cmin_acc,
                    batch_head_index,
                    tile_index,
                    sparse_key_blocks,
                    head_base,
                    heads,
                    head_dim=head_dim,
                    mask_heads=False,
                )

        valid_count_f32 = (
            gl.maximum(valid_total, 1).to(gl.float32)
            if mask_rows
            else amd_quantization.GL_TILE_ROWS_F32
        )
        center = amd_quantization.reduce_column_mean_vec(rot_sum_acc, valid_count_f32, head_dim)
        center_bcast = gl.convert_layout(
            center, gl.SliceLayout(0, amd_quantization.VEC_TILE_256_LAYOUT)
        )
        _store_key_centers(
            center_bcast,
            key_center_ptr,
            key_center_scale_ptr,
            batch_head_64,
            storage_tiles_64,
            tile_index_64,
            head_base,
            heads,
            head_dim,
            False,
        )

        for half_idx in gl.static_range(2):
            row_start = tile_index_64 * amd_quantization.GL_TILE_ROWS + half_idx * 32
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
                half_idx,
            )
            rotated = amd_quantization.apply_signed_hadamard_vec(values, head_dim)
            centered = rotated - center_bcast[None, :]
            if mask_rows:
                centered = gl.where(row_valid[:, None], centered, 0.0)
            key_scale = piper_int8_scale(gl.max(gl.abs(centered), axis=1))
            key_codes = round_to_int8(centered / key_scale[:, None], symmetric=True)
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
                half_idx=half_idx,
            )
            amd_quantization.store_per_token_scales_vec(
                key_scale_ptr,
                key_scale,
                scale_batch_base,
                row_start,
                storage_rows,
                head_base,
                heads,
                storage_rows,
                head_dim,
                False,
                False,
            )
    else:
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
                head_dim=head_dim,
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
            valid_count = gl.maximum(gl.sum(row_valid.to(gl.int32), axis=0), 1).to(gl.float32)
        else:
            valid_count = amd_quantization.GL_TILE_ROWS_F32
        center = gl.convert_layout(
            amd_quantization.reduce_column_mean_vec(rotated, valid_count, head_dim),
            gl.SliceLayout(0, rotated.type.layout),
        )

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
            key_scale = piper_int8_scale(gl.max(gl.abs(centered_heads), axis=2))
            key_codes = gl.reshape(
                round_to_int8(centered_heads / key_scale[:, :, None], symmetric=True),
                [64, 128],
            )
        else:
            key_scale = piper_int8_scale(gl.max(gl.abs(centered), axis=1))
            key_codes = round_to_int8(centered / key_scale[:, None], symmetric=True)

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
        amd_quantization.store_per_token_scales_vec(
            key_scale_ptr,
            key_scale,
            scale_batch_base,
            tile_index_64 * amd_quantization.GL_TILE_ROWS,
            storage_rows,
            head_base,
            heads,
            storage_rows,
            head_dim,
            False,
            mask_heads,
        )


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
    """Center values per K64 tile, per-token scale, and pack into 5-D AMD-WMMA INT8 layout."""
    batch_index, tile_index, head_base, batch_head_index = amd_quantization.resolve_vec_tile_ids(
        heads, heads_inner, head_dim
    )
    batch_64 = batch_index.to(gl.int64)
    storage_tiles_64 = storage_tiles.to(gl.int64)
    tile_index_64 = tile_index.to(gl.int64)
    storage_rows = storage_tiles_64 * amd_quantization.GL_TILE_ROWS
    scale_batch_base = batch_64 * heads.to(gl.int64) * storage_rows
    stride_oh = storage_tiles_64 * head_dim * amd_quantization.GL_TILE_ROWS
    stride_ob = heads.to(gl.int64) * stride_oh

    if head_dim == 256:
        val_sum_acc = gl.zeros([32, 256], gl.float32, amd_quantization.VEC_TILE_256_LAYOUT)
        valid_total = gl.zeros((), gl.int32)
        for half_idx in gl.static_range(2):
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
                half_idx,
            )
            val_sum_acc = val_sum_acc + values
            if mask_rows:
                valid_total = valid_total + gl.sum(row_valid.to(gl.int32), axis=0)
        valid_count_f32 = (
            gl.maximum(valid_total, 1).to(gl.float32)
            if mask_rows
            else amd_quantization.GL_TILE_ROWS_F32
        )
        mean_bf16 = amd_quantization.reduce_column_mean_vec(
            val_sum_acc, valid_count_f32, head_dim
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
            mask_heads=False,
        )
        mean_f32 = gl.convert_layout(
            mean_bf16.to(gl.float32), gl.SliceLayout(0, amd_quantization.VEC_TILE_256_LAYOUT)
        )
        scale_floor = gl.max(gl.abs(mean_f32), axis=0) * amd_quantization.GL_VALUE_MEAN_SCALE_FLOOR

        for half_idx in gl.static_range(2):
            row_start = tile_index_64 * amd_quantization.GL_TILE_ROWS + half_idx * 32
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
                half_idx,
            )
            centered = values - mean_f32[None, :]
            if mask_rows:
                centered = gl.where(row_valid[:, None], centered, 0.0)
            residual_scale = piper_int8_scale(gl.max(gl.abs(centered), axis=1))
            value_scale = gl.maximum(residual_scale, scale_floor)
            value_codes = round_to_int8(centered / value_scale[:, None], symmetric=True)
            amd_quantization.store_per_token_scales_vec(
                value_scale_ptr,
                value_scale * amd_quantization.GL_P_UINT8_RANGE,
                scale_batch_base,
                row_start,
                storage_rows,
                head_base,
                heads,
                storage_rows,
                head_dim,
                False,
                False,
            )
            amd_quantization.store_value_wmma_tile(
                value_int8_ptr,
                value_codes,
                batch_64,
                head_base,
                tile_index_64,
                stride_ob,
                stride_oh,
                heads,
                head_dim,
                False,
                aligned_16b,
                half_idx,
            )
    else:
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
            mean_bf16 = amd_quantization.reduce_column_mean_vec(values, valid_count, head_dim).to(
                gl.bfloat16
            )
        else:
            mean_bf16 = amd_quantization.reduce_column_mean_vec(
                values, amd_quantization.GL_TILE_ROWS_F32, head_dim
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

        mean_f32 = gl.convert_layout(
            mean_bf16.to(gl.float32), gl.SliceLayout(0, values.type.layout)
        )
        centered = values - mean_f32[None, :]
        if mask_rows:
            centered = gl.where(row_valid[:, None], centered, 0.0)

        if head_dim == 64:
            centered_heads = gl.reshape(centered, [64, 2, 64])
            residual_scale = piper_int8_scale(gl.max(gl.abs(centered_heads), axis=2))
            floor_local = gl.convert_layout(
                gl.max(gl.abs(gl.reshape(mean_f32, [2, 64])), axis=1)
                * amd_quantization.GL_VALUE_MEAN_SCALE_FLOOR,
                gl.SliceLayout(0, residual_scale.type.layout),
            )
            value_scale = gl.maximum(residual_scale, floor_local[None, :])
            value_codes = gl.reshape(
                round_to_int8(centered_heads / value_scale[:, :, None], symmetric=True),
                [64, 128],
            )
        else:
            residual_scale = piper_int8_scale(gl.max(gl.abs(centered), axis=1))
            scale_floor = (
                gl.max(gl.abs(mean_f32), axis=0) * amd_quantization.GL_VALUE_MEAN_SCALE_FLOOR
            )
            value_scale = gl.maximum(residual_scale, scale_floor)
            value_codes = round_to_int8(centered / value_scale[:, None], symmetric=True)

        amd_quantization.store_per_token_scales_vec(
            value_scale_ptr,
            value_scale * amd_quantization.GL_P_UINT8_RANGE,
            scale_batch_base,
            tile_index_64 * amd_quantization.GL_TILE_ROWS,
            storage_rows,
            head_base,
            heads,
            storage_rows,
            head_dim,
            False,
            mask_heads,
        )
        amd_quantization.store_value_wmma_tile(
            value_int8_ptr,
            value_codes,
            batch_64,
            head_base,
            tile_index_64,
            stride_ob,
            stride_oh,
            heads,
            head_dim,
            mask_heads,
            aligned_16b,
        )
