"""Pure AMD RDNA4 Gluon query/key/value operand-preparation kernels for Piper Attention."""

# Gluon device parameters and layouts are not Python runtime values.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportCallIssue=false
# pyright: reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from piper_kernels._triton.primitives import round_to_int8
from piper_kernels.attention._kernels.piper.kernels import piper_int8_scale

from . import _quantization as amd_quantization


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


@gluon.jit
def _store_key_minmax_summaries(
    key_summary_ptr,
    key_aux_ptr,
    col_max,
    col_min,
    batch_head_index,
    tile_index,
    sparse_key_blocks,
    head_base,
    heads,
    head_dim: gl.constexpr,
    mask_heads: gl.constexpr,
):
    """Store per-tile key min/max routing summaries for D64, D128, or D256."""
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


@gluon.jit
def _quantize_store_key_half(
    rotated,
    row_valid,
    center,
    key_int8_ptr,
    key_scale_ptr,
    batch_head_index,
    tile_index,
    storage_tiles,
    scale_batch_base,
    tile_index_64,
    storage_rows,
    head_base,
    heads,
    head_dim: gl.constexpr,
    mask_rows: gl.constexpr,
    mask_heads: gl.constexpr,
    half_idx=0,
):
    """Center, per-token INT8-quantize, and store one key tile (or D256 half-tile)."""
    centered = rotated - center[None, :]
    if mask_rows:
        centered = gl.where(row_valid[:, None], centered, 0.0)
    key_codes, key_scale = amd_quantization.quantize_per_token_int8_vec(centered, head_dim)

    row_start = tile_index_64 * amd_quantization.GL_TILE_ROWS + half_idx * 32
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
        mask_heads,
    )


@gluon.jit
def _quantize_store_value_half(
    values,
    row_valid,
    mean_f32,
    scale_floor,
    value_int8_ptr,
    value_scale_ptr,
    batch_64,
    scale_batch_base,
    tile_index_64,
    storage_rows,
    stride_ob,
    stride_oh,
    head_base,
    heads,
    head_dim: gl.constexpr,
    mask_rows: gl.constexpr,
    mask_heads: gl.constexpr,
    aligned_16b: gl.constexpr,
    half_idx: gl.constexpr,
):
    """Mean-center, per-token INT8-quantize, and pack one value tile (or D256 half-tile)."""
    value_codes, value_scale = amd_quantization.quantize_centered_value_vec(
        values, row_valid, mean_f32, scale_floor, head_dim, mask_rows
    )

    row_start = tile_index_64 * amd_quantization.GL_TILE_ROWS + half_idx * 32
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
        half_idx,
    )


@gluon.jit(do_not_specialize=amd_quantization.PREP_QK_DO_NOT_SPECIALIZE)
def piper_prepare_query_amd_kernel(
    query_ptr,
    query_int8_ptr,
    query_scale_ptr,
    query_summary_ptr,
    block_lengths_ptr,
    norm_weight_ptr,
    cos_ptr,
    sin_ptr,
    logical_sequence_length,
    storage_tiles,
    stride_b,
    stride_h,
    stride_n,
    heads,
    heads_inner,
    softmax_scale,
    norm_eps,
    rotary_dim,
    head_dim: gl.constexpr,
    emit_summaries: gl.constexpr,
    mask_block_lengths: gl.constexpr,
    mask_rows: gl.constexpr,
    mask_heads: gl.constexpr,
    aligned_16b: gl.constexpr,
    has_norm: gl.constexpr = False,
    has_norm_weight: gl.constexpr = False,
    has_rope: gl.constexpr = False,
    partial_rope: gl.constexpr = False,
    mean_pool_summary: gl.constexpr = False,
):
    """Per-token quantize Q with optional RMSNorm, RoPE, signed Hadamard, and summaries."""
    batch_index, tile_index, head_base, batch_head_index = amd_quantization.resolve_vec_tile_ids(
        heads, heads_inner, head_dim
    )
    storage_tiles_64 = storage_tiles.to(gl.int64)
    tile_index_64 = tile_index.to(gl.int64)
    scale_factor = softmax_scale * amd_quantization.GL_LOG2_E
    sequence_first_row = tile_index_64 * amd_quantization.GL_TILE_ROWS
    storage_rows = storage_tiles_64 * amd_quantization.GL_TILE_ROWS
    n_halves: gl.constexpr = 2 if head_dim == 256 else 1
    summary_layout_256: gl.constexpr = gl.SliceLayout(0, amd_quantization.VEC_TILE_256_LAYOUT)

    col_max_acc = None
    col_min_acc = None
    summary_sum_acc = None
    summary_mean = None
    valid_total = gl.zeros((), gl.int32)
    for half_idx in gl.static_range(n_halves):
        row_start = sequence_first_row + half_idx * 32
        values, row_valid = amd_quantization.load_and_transform_tile_vec(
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
            norm_weight_ptr,
            cos_ptr,
            sin_ptr,
            norm_eps,
            rotary_dim,
            head_dim,
            mask_block_lengths,
            mask_rows,
            mask_heads,
            aligned_16b,
            has_norm,
            has_norm_weight,
            has_rope,
            partial_rope,
            half_idx,
        )

        if emit_summaries:
            if mean_pool_summary:
                if head_dim == 256:
                    half_sum = gl.convert_layout(
                        gl.sum(gl.sum(gl.reshape(values, [8, 4, 256]), axis=1), axis=0),
                        summary_layout_256,
                    )
                    summary_sum_acc = half_sum if half_idx == 0 else (summary_sum_acc + half_sum)
                    if mask_rows:
                        half_valid = gl.sum(row_valid.to(gl.int32), axis=0)
                        valid_total = half_valid if half_idx == 0 else (valid_total + half_valid)
                else:
                    valid_count_f32 = (
                        gl.maximum(gl.sum(row_valid.to(gl.int32), axis=0), 1).to(gl.float32)
                        if mask_rows
                        else amd_quantization.GL_TILE_ROWS_F32
                    )
                    summary_mean = amd_quantization.reduce_column_mean_vec(
                        values, valid_count_f32, head_dim
                    )
            else:
                cmax, cmin = amd_quantization.reduce_column_minmax_vec(
                    values,
                    row_valid,
                    mask_rows=mask_rows,
                    broadcast_to_tile=False,
                    head_dim=head_dim,
                )
                if half_idx == 0:
                    col_max_acc = cmax
                    col_min_acc = cmin
                else:
                    col_max_acc = gl.maximum(col_max_acc, cmax)
                    col_min_acc = gl.minimum(col_min_acc, cmin)

        rotated = amd_quantization.apply_signed_hadamard_vec(values, head_dim)
        query_codes, raw_scale = amd_quantization.quantize_per_token_int8_vec(rotated, head_dim)
        if mask_rows:
            if head_dim == 64:
                valid_scale = gl.convert_layout(row_valid, gl.SliceLayout(1, raw_scale.type.layout))
                stored_scale = gl.where(valid_scale[:, None], raw_scale * scale_factor, 0.0)
            else:
                valid_scale = gl.convert_layout(row_valid, raw_scale.type.layout)
                stored_scale = gl.where(valid_scale, raw_scale * scale_factor, 0.0)
        else:
            stored_scale = raw_scale * scale_factor
        amd_quantization.store_per_token_scales_vec(
            query_scale_ptr,
            stored_scale,
            batch_index.to(gl.int64) * heads.to(gl.int64) * storage_rows,
            row_start,
            storage_rows,
            head_base,
            heads,
            storage_rows,
            head_dim,
            False,
            mask_heads,
        )

        amd_quantization.store_head_major_vec(
            query_int8_ptr,
            query_codes,
            batch_head_index,
            tile_index,
            storage_tiles,
            head_base,
            heads,
            head_dim=head_dim,
            mask_heads=mask_heads,
            half_idx=half_idx,
        )

    if emit_summaries:
        if mean_pool_summary:
            if head_dim == 256:
                valid_count_f32 = (
                    gl.maximum(valid_total, 1).to(gl.float32)
                    if mask_rows
                    else amd_quantization.GL_TILE_ROWS_F32
                )
                summary_out = gl.div_rn(summary_sum_acc, valid_count_f32)
            else:
                summary_out = summary_mean
        else:
            summary_out = col_max_acc + col_min_acc
        amd_quantization.store_summary_vec(
            query_summary_ptr,
            summary_out,
            batch_head_index,
            tile_index,
            storage_tiles,
            head_base,
            heads,
            head_dim=head_dim,
            mask_heads=mask_heads,
        )


@gluon.jit(
    do_not_specialize=(
        *amd_quantization.PREP_QK_DO_NOT_SPECIALIZE,
        "sparse_key_blocks",
        "global_block_offset",
    )
)
def piper_prepare_key_amd_kernel(
    key_ptr,
    key_int8_ptr,
    key_scale_ptr,
    key_center_ptr,
    key_center_scale_ptr,
    key_summary_ptr,
    key_aux_ptr,
    block_lengths_ptr,
    norm_weight_ptr,
    cos_ptr,
    sin_ptr,
    logical_sequence_length,
    storage_tiles,
    sparse_key_blocks,
    global_block_offset,
    stride_b,
    stride_h,
    stride_n,
    heads,
    heads_inner,
    norm_eps,
    rotary_dim,
    head_dim: gl.constexpr,
    emit_summaries: gl.constexpr,
    mask_block_lengths: gl.constexpr,
    mask_rows: gl.constexpr,
    mask_heads: gl.constexpr,
    aligned_16b: gl.constexpr,
    has_norm: gl.constexpr = False,
    has_norm_weight: gl.constexpr = False,
    has_rope: gl.constexpr = False,
    partial_rope: gl.constexpr = False,
    mean_pool_summary: gl.constexpr = False,
):
    """K64-mean-center and per-token quantize K in Gluon with optional norm, RoPE, and summaries."""
    batch_index, tile_index, head_base, batch_head_index = amd_quantization.resolve_vec_tile_ids(
        heads, heads_inner, head_dim
    )
    batch_head_64 = batch_head_index.to(gl.int64)
    storage_tiles_64 = storage_tiles.to(gl.int64)
    out_tile = tile_index + global_block_offset
    out_tile_64 = tile_index.to(gl.int64) + global_block_offset.to(gl.int64)
    storage_rows = storage_tiles_64 * amd_quantization.GL_TILE_ROWS
    scale_batch_base = batch_index.to(gl.int64) * heads.to(gl.int64) * storage_rows

    if head_dim == 256:
        # Reduce each 32-row half into an 8-VGPR/lane [256] sum inside the loop so LLVM cannot
        # overlap half-0 and half-1 live ranges (keeps D=256 zero-spill even with FP32 RoPE).
        summary_layout: gl.constexpr = gl.SliceLayout(0, amd_quantization.VEC_TILE_256_LAYOUT)
        cmax_acc = gl.full([256], -float("inf"), gl.float32, summary_layout)
        cmin_acc = gl.full([256], float("inf"), gl.float32, summary_layout)
        raw_sum = gl.zeros([256], gl.float32, summary_layout)
        valid_total = gl.zeros((), gl.int32)
        for half_idx in range(2):
            values, row_valid = amd_quantization.load_and_transform_tile_vec(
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
                norm_weight_ptr,
                cos_ptr,
                sin_ptr,
                norm_eps,
                rotary_dim,
                256,
                mask_block_lengths,
                mask_rows,
                False,
                aligned_16b,
                has_norm,
                has_norm_weight,
                has_rope,
                partial_rope,
                half_idx,
                global_block_offset,
            )
            if emit_summaries and not mean_pool_summary:  # noqa: SIM102
                if out_tile < sparse_key_blocks:
                    cmax, cmin = amd_quantization.reduce_column_minmax_vec(
                        values,
                        row_valid,
                        mask_rows=mask_rows,
                        broadcast_to_tile=True,
                        head_dim=256,
                    )
                    cmax_acc = gl.maximum(cmax_acc, cmax)
                    cmin_acc = gl.minimum(cmin_acc, cmin)
            half_sum = gl.convert_layout(
                gl.sum(gl.sum(gl.reshape(values, [8, 4, 256]), axis=1), axis=0),
                summary_layout,
            )
            raw_sum = raw_sum + half_sum
            if mask_rows:
                valid_total = valid_total + gl.sum(row_valid.to(gl.int32), axis=0)

        if emit_summaries and not mean_pool_summary:  # noqa: SIM102
            if out_tile < sparse_key_blocks:
                _store_key_minmax_summaries(
                    key_summary_ptr,
                    key_aux_ptr,
                    cmax_acc,
                    cmin_acc,
                    batch_head_index,
                    out_tile,
                    sparse_key_blocks,
                    head_base,
                    heads,
                    256,
                    False,
                )

        valid_count_f32 = (
            gl.maximum(valid_total, 1).to(gl.float32)
            if mask_rows
            else amd_quantization.GL_TILE_ROWS_F32
        )
        raw_mean = gl.div_rn(raw_sum, valid_count_f32)
        if emit_summaries and mean_pool_summary:  # noqa: SIM102
            if out_tile < sparse_key_blocks:
                amd_quantization.store_summary_vec(
                    key_summary_ptr,
                    raw_mean,
                    batch_head_index,
                    out_tile,
                    sparse_key_blocks,
                    head_base,
                    heads,
                    head_dim=256,
                    mask_heads=False,
                )
        center = amd_quantization.apply_signed_hadamard_vec_1d_256(raw_mean)
        _store_key_centers(
            center,
            key_center_ptr,
            key_center_scale_ptr,
            batch_head_64,
            storage_tiles_64,
            out_tile_64,
            head_base,
            heads,
            256,
            False,
        )

        for half_idx in range(2):
            values, row_valid = amd_quantization.load_and_transform_tile_vec(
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
                norm_weight_ptr,
                cos_ptr,
                sin_ptr,
                norm_eps,
                rotary_dim,
                256,
                mask_block_lengths,
                mask_rows,
                False,
                aligned_16b,
                has_norm,
                has_norm_weight,
                has_rope,
                partial_rope,
                half_idx,
                global_block_offset,
            )
            rotated = amd_quantization.apply_signed_hadamard_vec(values, 256)
            _quantize_store_key_half(
                rotated,
                row_valid,
                center,
                key_int8_ptr,
                key_scale_ptr,
                batch_head_index,
                out_tile,
                storage_tiles,
                scale_batch_base,
                out_tile_64,
                storage_rows,
                head_base,
                heads,
                256,
                mask_rows,
                False,
                half_idx,
            )
        return

    eff_mask_heads: gl.constexpr = mask_heads and head_dim == 64
    values, row_valid = amd_quantization.load_and_transform_tile_vec(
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
        norm_weight_ptr,
        cos_ptr,
        sin_ptr,
        norm_eps,
        rotary_dim,
        head_dim,
        mask_block_lengths,
        mask_rows,
        mask_heads,
        aligned_16b,
        has_norm,
        has_norm_weight,
        has_rope,
        partial_rope,
        0,
        global_block_offset,
    )
    valid_count_f32 = (
        gl.maximum(gl.sum(row_valid.to(gl.int32), axis=0), 1).to(gl.float32)
        if mask_rows
        else amd_quantization.GL_TILE_ROWS_F32
    )
    if emit_summaries:  # noqa: SIM102
        if out_tile < sparse_key_blocks:
            if mean_pool_summary:
                amd_quantization.store_summary_vec(
                    key_summary_ptr,
                    amd_quantization.reduce_column_mean_vec(values, valid_count_f32, head_dim),
                    batch_head_index,
                    out_tile,
                    sparse_key_blocks,
                    head_base,
                    heads,
                    head_dim=head_dim,
                    mask_heads=eff_mask_heads,
                )
            else:
                cmax, cmin = amd_quantization.reduce_column_minmax_vec(
                    values,
                    row_valid,
                    mask_rows=mask_rows,
                    broadcast_to_tile=False,
                    head_dim=head_dim,
                )
                _store_key_minmax_summaries(
                    key_summary_ptr,
                    key_aux_ptr,
                    cmax,
                    cmin,
                    batch_head_index,
                    out_tile,
                    sparse_key_blocks,
                    head_base,
                    heads,
                    head_dim,
                    eff_mask_heads,
                )

    rotated = amd_quantization.apply_signed_hadamard_vec(values, head_dim)
    if mask_rows:
        rotated = gl.where(row_valid[:, None], rotated, 0.0)
    center = gl.convert_layout(
        amd_quantization.reduce_column_mean_vec(rotated, valid_count_f32, head_dim),
        gl.SliceLayout(0, rotated.type.layout),
    )
    _store_key_centers(
        center,
        key_center_ptr,
        key_center_scale_ptr,
        batch_head_64,
        storage_tiles_64,
        out_tile_64,
        head_base,
        heads,
        head_dim,
        eff_mask_heads,
    )
    _quantize_store_key_half(
        rotated,
        row_valid,
        center,
        key_int8_ptr,
        key_scale_ptr,
        batch_head_index,
        out_tile,
        storage_tiles,
        scale_batch_base,
        out_tile_64,
        storage_rows,
        head_base,
        heads,
        head_dim,
        mask_rows,
        eff_mask_heads,
        0,
    )


@gluon.jit(
    do_not_specialize=(*amd_quantization.PREP_COMMON_DO_NOT_SPECIALIZE, "global_block_offset")
)
def piper_prepare_value_amd_kernel(
    value_ptr,
    value_int8_ptr,
    value_scale_ptr,
    value_mean_ptr,
    block_lengths_ptr,
    logical_sequence_length,
    storage_tiles,
    global_block_offset,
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
    out_tile = tile_index + global_block_offset
    out_tile_64 = tile_index.to(gl.int64) + global_block_offset.to(gl.int64)
    storage_rows = storage_tiles_64 * amd_quantization.GL_TILE_ROWS
    scale_batch_base = batch_64 * heads.to(gl.int64) * storage_rows
    stride_oh = storage_tiles_64 * head_dim * amd_quantization.GL_TILE_ROWS
    stride_ob = heads.to(gl.int64) * stride_oh

    n_halves: gl.constexpr = 2 if head_dim == 256 else 1
    tile_rows: gl.constexpr = 32 if head_dim == 256 else 64
    tile_cols: gl.constexpr = 256 if head_dim == 256 else 128
    tile_layout: gl.constexpr = (
        amd_quantization.VEC_TILE_256_LAYOUT
        if head_dim == 256
        else amd_quantization.VEC_TILE_LAYOUT
    )
    eff_mask_heads: gl.constexpr = mask_heads and head_dim == 64

    val_sum = gl.zeros([tile_rows, tile_cols], gl.float32, tile_layout)
    row_valid_cached = None
    valid_total = gl.zeros((), gl.int32)
    for half_idx in gl.static_range(n_halves):
        values, row_valid_cached = amd_quantization.load_tile_vec(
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
            global_block_offset,
        )
        val_sum = values if half_idx == 0 else (val_sum + values)
        if mask_rows:
            half_valid = gl.sum(row_valid_cached.to(gl.int32), axis=0)
            valid_total = half_valid if half_idx == 0 else (valid_total + half_valid)

    valid_count_f32 = (
        gl.maximum(valid_total, 1).to(gl.float32)
        if mask_rows
        else amd_quantization.GL_TILE_ROWS_F32
    )
    mean_bf16 = amd_quantization.reduce_column_mean_vec(val_sum, valid_count_f32, head_dim).to(
        gl.bfloat16
    )
    amd_quantization.store_summary_vec(
        value_mean_ptr,
        mean_bf16,
        batch_head_index,
        out_tile,
        storage_tiles,
        head_base,
        heads,
        head_dim=head_dim,
        mask_heads=eff_mask_heads,
    )
    mean_f32 = gl.convert_layout(mean_bf16.to(gl.float32), gl.SliceLayout(0, tile_layout))
    scale_floor = amd_quantization.value_mean_scale_floor_vec(mean_f32, head_dim)

    for half_idx in gl.static_range(n_halves):
        if n_halves == 2:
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
                global_block_offset,
            )
        else:
            values = val_sum
            row_valid = row_valid_cached
        _quantize_store_value_half(
            values,
            row_valid,
            mean_f32,
            scale_floor,
            value_int8_ptr,
            value_scale_ptr,
            batch_64,
            scale_batch_base,
            out_tile_64,
            storage_rows,
            stride_ob,
            stride_oh,
            head_base,
            heads,
            head_dim,
            mask_rows,
            eff_mask_heads,
            aligned_16b,
            half_idx,
        )
