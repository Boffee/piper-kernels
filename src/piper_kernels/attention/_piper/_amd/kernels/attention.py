"""Pure AMD RDNA4 Gluon kernel for dense Piper Attention (Q64/K64 recurrence).

Architecture and codegen behavior:
- Uses four wave32 warps and Q64/K64 tiles with Q32/K64 scale groups, paired with
  eight-warp vectorized Gluon Q, K1024, and V1024 preparation (``ds_swizzle_b32``
  signed Hadamard rotation and direct packed WMMA V storage). Supports causal
  attention (traversing longest query prefixes first), rectangular non-causal attention,
  ragged tails, outer strides, and GQA/MQA, avoiding a full-size V transpose/repacking
  allocation.
- Softmax processes 16-column fragments, staging per-chunk V scale multipliers and
  derived log scales once per K1024 chunk in 8 KB LDS and combining score scaling
  with FP32 maxima and exponential arguments while warp-pipeline stages prioritize
  QK/PV matrix work over softmax. Probability rounding uses the logical K64 tile's
  maximum and each token's V scale via fused-FMA round-to-nearest-even byte packing;
  the epilogue multiplies by the per-row reciprocal of ``max(denominator, 1e-30) * 255.0``.
  Interior tiles omit elementwise masks; key tails and causal diagonals retain them
  (peeled after the interior loop when ``peel_boundary=True`` to keep 8 waves/SIMD).
- ``gfx1201`` has hardware coverage on RX 9070 XT; ``gfx1200`` has offline
  compilation coverage only.
"""

# Gluon device types and layouts are not Python runtime values.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportCallIssue=false
# pyright: reportGeneralTypeIssues=false, reportIndexIssue=false, reportAttributeAccessIssue=false

from __future__ import annotations

import math

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from piper_kernels.attention._kernels.piper._amd.fragments import (
    MMA_LAYOUT,
    concat_columns,
    four_fragments,
    pack_scaled_probabilities,
    pv_tiles,
    qk_fp32_center_bias,
    qk_tiles,
    query_fragments,
    rescale_numerator,
    scalar_fma,
)
from piper_kernels.attention._kernels.piper.gluon import (
    advance_tile_max,
    advance_tile_max_safe,
    fold_attention_sink_log2,
    max_propagate_nan,
)

from ...kernels import TILES_PER_CHUNK

_GL_TILES_PER_CHUNK = gl.constexpr(TILES_PER_CHUNK)
_GL_LN2 = gl.constexpr(math.log(2.0))
_GL_LOG2_SCALE_EPSILON = gl.constexpr(math.log2(1e-7))
_GL_INV_255 = gl.constexpr(1.0 / 255.0)


@gluon.jit
def _unfused_mul(a, b):
    """Multiply FP32 values via opaque ``v_mul_f32`` so LLVM cannot contract into FMA."""
    return gl.inline_asm_elementwise(
        "v_mul_f32 $0, $1, $2",
        constraints="=v,v,v",
        args=(a, b),
        dtype=gl.float32,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def _softmax_tile_from_smem(scores, block_max, scale, smem_mult, local_tile):
    """Consume K64 scores in 16-column fragments while gathering V multipliers from LDS."""
    fragments = four_fragments(scores)
    row_layout: gl.constexpr = block_max.type.layout
    packed_fragments, sums = (), ()
    for fragment in gl.static_range(4):
        scores_fragment = fragments[fragment]
        frag_cols = gl.arange(
            0, 16, gl.SliceLayout(0, gl.SliceLayout(1, scores_fragment.type.layout))
        )
        frag_mult = smem_mult.gather(local_tile * 64 + fragment * 16 + frag_cols, 0)[None, :]
        max_local = gl.convert_layout(block_max, gl.SliceLayout(2, scores_fragment.type.layout))
        mult_local = gl.convert_layout(frag_mult, gl.SliceLayout(1, scores_fragment.type.layout))
        if scale is None:
            probabilities = gl.exp2(scores_fragment - max_local[:, :, None])
        else:
            scale_local = gl.convert_layout(scale, max_local.type.layout)
            probabilities = gl.exp2(
                gl.fma(scores_fragment, scale_local[:, :, None], -max_local[:, :, None])
            )
        total = gl.convert_layout(gl.sum(probabilities, 2), row_layout)
        packed_fragments += (pack_scaled_probabilities(probabilities, mult_local[:, None, :]),)
        sums += (total,)
        with gl.amd.warp_pipeline_stage("softmax", priority=0):
            pass
    packed = concat_columns(
        concat_columns(packed_fragments[0], packed_fragments[1]),
        concat_columns(packed_fragments[2], packed_fragments[3]),
    )
    return packed, (sums[0] + sums[1]) + (sums[2] + sums[3])


@gluon.jit
def _safe_softmax_pv_step(
    scores,
    block_max,
    tile_k_bias,
    smem_mult,
    local_tile,
    value_base_ptr,
    key_blocks,
    running_max,
    running_bias,
    denominator,
    chunk_denom,
    numerator,
    wide_context_offsets: gl.constexpr,
):
    """Run safe online softmax, probability packing, and PV update for one K64 tile."""
    next_max, next_bias, old_weight, current_weight, has_block, safe_block_max = (
        advance_tile_max_safe(running_max, running_bias, block_max, tile_k_bias)
    )
    packed, total = _softmax_tile_from_smem(scores, safe_block_max, None, smem_mult, local_tile)
    row_sum = gl.where(has_block, total * current_weight, 0.0)
    denominator = denominator * old_weight + row_sum
    chunk_denom = chunk_denom * old_weight + row_sum
    numerator = pv_tiles(
        packed,
        value_base_ptr,
        key_blocks,
        key_blocks,
        rescale_numerator(numerator, old_weight),
        current_weight,
        wide_context_offsets,
        two_tiles=False,
    )
    return next_max, next_bias, denominator, chunk_denom, numerator


@gluon.jit
def _dense_tile_step(
    query,
    key_base_ptr,
    value_base_ptr,
    key_scale_base_ptr,
    smem_mult,
    smem_log,
    query_scale,
    k_bias,
    tile,
    local_tile,
    global_query_rows,
    key_length,
    eff_wl,
    eff_wr,
    running_max,
    running_bias,
    denominator,
    chunk_denom,
    numerator,
    block_layout: gl.constexpr,
    column_layout: gl.constexpr,
    head_dim: gl.constexpr,
    is_causal_mode: gl.constexpr,
    is_windowed_mode: gl.constexpr,
    wide_context_offsets: gl.constexpr,
    safe_softmax: gl.constexpr,
    window_left,
    window_right,
    boundary,
):
    """Execute QK WMMA, softmax + fast probability packing, and PV WMMA for one K64 tile."""
    key_blocks = gl.full([1], tile, gl.int32, block_layout)
    scores = qk_tiles(
        query,
        key_base_ptr,
        key_blocks,
        key_blocks,
        wide_context_offsets,
        head_dim,
        two_tiles=False,
    )
    scale = query_scale * gl.load(key_scale_base_ptr + tile)
    if boundary:
        # Keep boundary coordinates local so LLVM does not hoist them across interior tiles.
        boundary_cols = gl.arange(0, 64, gl.SliceLayout(0, column_layout))
        key_rows = (
            tile.to(gl.int64) * 64 + boundary_cols
            if wide_context_offsets
            else tile * 64 + boundary_cols
        )
        valid = (key_rows[None, None, :] < key_length) & (
            global_query_rows[None, :, None] == global_query_rows[None, :, None]
        )
        if is_causal_mode:
            valid = valid & (key_rows[None, None, :] <= global_query_rows[None, :, None])
        elif is_windowed_mode:
            if window_left >= 0:
                valid = valid & (
                    key_rows[None, None, :].to(gl.int64)
                    >= (global_query_rows[None, :, None].to(gl.int64) - eff_wl)
                )
            if window_right >= 0:
                valid = valid & (
                    key_rows[None, None, :].to(gl.int64)
                    <= (global_query_rows[None, :, None].to(gl.int64) + eff_wr)
                )
        # Fused scaling must not turn a masked zero-scale score into 0 * -inf.
        scores = gl.where(valid, gl.where(scale[:, :, None] == 0, 0.0, scores), -float("inf"))
        scale = gl.where(scale == 0, 1.0, scale)
    log_cols = gl.arange(0, 64, gl.SliceLayout(0, column_layout))
    log_scale = smem_log.gather(local_tile * 64 + log_cols, 0)[None, :]
    if safe_softmax:
        # Pre-scale FP32 scores via unfused v_mul_f32 so LLVM cannot contract
        # scores * scale - maximum back into FMA and mismatch block_max rounding.
        scores = _unfused_mul(scores, scale[:, :, None])
        if boundary:
            shifted_scores = gl.where(
                scores != -float("inf"), scores + log_scale[:, None, :], -float("inf")
            )
        else:
            shifted_scores = scores + log_scale[:, None, :]
        block_max = gl.reduce(shifted_scores, 2, max_propagate_nan)
        tile_k_bias = k_bias
        if is_causal_mode and boundary:
            tile_start_n = tile.to(gl.int64) * 64 if wide_context_offsets else tile * 64
            tile_has_keys = tile_start_n <= global_query_rows[None, :]
            block_max = gl.where(tile_has_keys, block_max, -float("inf"))
            tile_k_bias = gl.where(tile_has_keys, k_bias, 0.0)
        elif is_windowed_mode and boundary:
            tile_k_bias = gl.where(block_max != -float("inf"), k_bias, 0.0)
        running_max, running_bias, denominator, chunk_denom, numerator = _safe_softmax_pv_step(
            scores,
            block_max,
            tile_k_bias,
            smem_mult,
            local_tile,
            value_base_ptr,
            key_blocks,
            running_max,
            running_bias,
            denominator,
            chunk_denom,
            numerator,
            wide_context_offsets,
        )
    else:
        block_max = gl.max(
            scalar_fma(scores, scale[:, :, None], log_scale[:, None, :]),
            2,
        )
        next_max, next_bias, old_weight, current_weight = advance_tile_max(
            running_max,
            running_bias,
            block_max,
            k_bias,
        )
        packed, total = _softmax_tile_from_smem(scores, block_max, scale, smem_mult, local_tile)
        row_sum = total * current_weight
        denominator = denominator * old_weight + row_sum
        chunk_denom = chunk_denom * old_weight + row_sum
        numerator = pv_tiles(
            packed,
            value_base_ptr,
            key_blocks,
            key_blocks,
            rescale_numerator(numerator, old_weight),
            current_weight,
            wide_context_offsets,
            two_tiles=False,
        )
        running_max = next_max
        running_bias = next_bias
    return running_max, running_bias, denominator, chunk_denom, numerator


@gluon.jit
def _fold_safe_value_mean(numerator, chunk_denom, value_mean):
    """Fold non-empty K1024 value means into the FP32 numerator."""
    active = chunk_denom > 0.0
    return numerator + gl.where(
        active[:, :, None],
        (chunk_denom * 255.0)[:, :, None] * value_mean[:, None, :],
        0.0,
    )


@gluon.jit
def _finalize_safe_output(numerator, denominator, running_max, running_bias):
    """Normalize FP32 numerator and natural-log LSE with empty-row guards."""
    has_any = running_max != -float("inf")
    safe_denom = gl.where(has_any & (denominator != 0.0), denominator, 1.0)
    inverse_denominator = 1.0 / (safe_denom * 255.0)
    output = gl.where(has_any[:, :, None], numerator * inverse_denominator[:, :, None], 0.0)
    lse = gl.where(
        has_any,
        ((running_max + running_bias) + gl.log2(safe_denom)) * _GL_LN2,
        -float("inf"),
    )
    return output, lse


@gluon.jit(
    do_not_specialize=[
        "query_start",
        "query_rows",
        "global_query_start",
        "key_length",
        "query_storage",
        "key_storage",
        "heads",
        "key_chunks",
        "stride_ob",
        "stride_oh",
        "stride_om",
        "stride_lb",
        "stride_lh",
        "stride_lm",
        "stride_s",
        "window_left",
        "window_right",
    ]
)
def dense_piper_attention_amd_kernel(  # noqa: PLR0912, PLR0915
    query_ptr,
    key_ptr,
    value_ptr,
    query_scale_ptr,
    key_scale_ptr,
    key_center_ptr,
    multiplier_ptr,
    value_mean_ptr,
    output_ptr,
    query_start,
    query_rows,
    global_query_start,
    key_length,
    query_storage,
    key_storage,
    heads,
    key_chunks,
    stride_ob,
    stride_oh,
    stride_om,
    query_heads_per_kv_head: gl.constexpr,
    head_dim: gl.constexpr,
    window_mode: gl.constexpr,
    wide_query_offsets: gl.constexpr,
    wide_context_offsets: gl.constexpr,
    lse_ptr=None,
    stride_lb=0,
    stride_lh=0,
    stride_lm=1,
    store_lse: gl.constexpr = False,
    window_left=-1,
    window_right=-1,
    sinks_ptr=None,
    stride_s=0,
    has_sink: gl.constexpr = False,
    peel_boundary: gl.constexpr = False,
):
    """Fused UINT8-P/INT8-V RDNA4 online attention with K1024+V1024 centering."""
    is_causal_mode: gl.constexpr = window_mode == "causal"
    is_windowed_mode: gl.constexpr = window_mode == "windowed"
    safe_softmax: gl.constexpr = store_lse or is_windowed_mode
    head = gl.program_id(1).to(gl.int64)
    batch = gl.program_id(2).to(gl.int64)
    batch_head = batch * heads + head
    kv_batch_head = batch * (heads // query_heads_per_kv_head) + head // query_heads_per_kv_head
    # Launch causal query blocks longest-prefix-first to prevent tail-wave imbalance.
    query_block = (
        (gl.num_programs(0) - 1 - gl.program_id(0)) if is_causal_mode else gl.program_id(0)
    )
    stored_query_block = query_start // 64 + query_block
    row_layout: gl.constexpr = gl.SliceLayout(2, MMA_LAYOUT)
    block_layout: gl.constexpr = gl.SliceLayout(1, row_layout)
    column_layout: gl.constexpr = gl.SliceLayout(1, MMA_LAYOUT)
    blocks = gl.full([1], stored_query_block, gl.int32, block_layout)
    rows = gl.arange(0, 64, gl.SliceLayout(0, row_layout))
    features = gl.arange(0, head_dim, gl.SliceLayout(0, column_layout))
    output_rows = (
        query_block.to(gl.int64) * 64 + rows if wide_query_offsets else query_block * 64 + rows
    )
    global_query_rows = (
        global_query_start.to(gl.int64) + output_rows
        if wide_context_offsets
        else global_query_start + query_block * 64 + rows
    )
    query = query_fragments(
        query_ptr + batch_head * query_storage * head_dim,
        blocks,
        wide_query_offsets,
        head_dim,
    )
    query_scale = gl.load(
        query_scale_ptr
        + batch_head * (query_storage // 32)
        + stored_query_block * 2
        + rows[None, :] // 32,
    )
    numerator = gl.zeros([1, 64, head_dim], gl.float32, MMA_LAYOUT)
    denominator = gl.zeros([1, 64], gl.float32, row_layout)
    running_max = gl.full([1, 64], -float("inf"), gl.float32, row_layout)
    running_bias = gl.zeros([1, 64], gl.float32, row_layout)
    first_tile = 0
    tile_count = gl.cdiv(key_length, 64)
    full_tile_end = key_length // 64
    first_causal_tile = 0
    global_query_block = 0
    boundary_tile_lo = 0
    boundary_tile_hi = tile_count
    eff_wl = gl.zeros((), dtype=gl.int64)
    eff_wr = gl.zeros((), dtype=gl.int64)
    if is_causal_mode:
        global_row_start = global_query_start.to(gl.int64) + query_block.to(gl.int64) * 64
        if peel_boundary:
            global_query_block = (global_query_start // 64 + query_block).to(gl.int32)
            tile_count = gl.minimum(tile_count, global_query_block + 1)
            full_tile_end = gl.minimum(full_tile_end, global_query_block)
        elif safe_softmax:
            causal_end = gl.maximum(global_row_start + 64, 0)
            tile_count = gl.minimum(tile_count, gl.cdiv(causal_end, 64).to(gl.int32))
            first_causal_tile = (gl.maximum(global_row_start + 1, 0) // 64).to(gl.int32)
        else:
            global_query_block = (global_query_start // 64 + query_block).to(gl.int32)
            tile_count = gl.minimum(tile_count, global_query_block + 1)
    elif is_windowed_mode:
        eff_wl = gl.minimum(
            window_left.to(gl.int64),
            gl.maximum(0, global_query_start.to(gl.int64) + query_rows.to(gl.int64)),
        )
        eff_wr = gl.minimum(
            window_right.to(gl.int64), key_length.to(gl.int64) + query_rows.to(gl.int64)
        )
        global_row_start = global_query_start.to(gl.int64) + query_block.to(gl.int64) * 64
        global_row_end = (
            gl.minimum(
                global_row_start + 64, global_query_start.to(gl.int64) + query_rows.to(gl.int64)
            )
            - 1
        )
        vis_k_start = (
            gl.maximum(0, global_row_start - eff_wl)
            if window_left >= 0
            else gl.zeros((), dtype=gl.int64)
        )
        vis_k_end = (
            gl.minimum(key_length.to(gl.int64), global_row_end + eff_wr + 1)
            if window_right >= 0
            else key_length.to(gl.int64)
        )
        if vis_k_start >= vis_k_end:
            first_tile = 0
            tile_count = 0
        else:
            first_tile = (vis_k_start // 64).to(gl.int32)
            tile_count = gl.minimum(tile_count, gl.cdiv(vis_k_end, 64).to(gl.int32))
        boundary_tile_lo = (
            gl.cdiv(gl.maximum(0, global_row_end - eff_wl), 64).to(gl.int32)
            if window_left >= 0
            else 0
        )
        boundary_tile_hi = (
            gl.minimum(tile_count, ((global_row_start + eff_wr) // 64).to(gl.int32))
            if window_right >= 0
            else tile_count
        )
    key_base_ptr = key_ptr + kv_batch_head * key_storage * head_dim
    value_base_ptr = value_ptr + kv_batch_head * key_storage * head_dim
    key_scale_base_ptr = key_scale_ptr + kv_batch_head * (key_storage // 64)
    multiplier_base_ptr = multiplier_ptr + kv_batch_head * key_storage
    smem_mult = gl.allocate_shared_memory(gl.float32, [1024], gl.SwizzledSharedLayout(1, 1, 1, [0]))
    smem_log = gl.allocate_shared_memory(gl.float32, [1024], gl.SwizzledSharedLayout(1, 1, 1, [0]))
    linear_layout: gl.constexpr = gl.BlockedLayout([8], [32], [4], [0])
    token_offset_type: gl.constexpr = gl.int64 if wide_context_offsets else gl.int32
    first_chunk = first_tile // _GL_TILES_PER_CHUNK
    chunk_count = gl.cdiv(tile_count, _GL_TILES_PER_CHUNK)
    for chunk in range(first_chunk, chunk_count):
        chunk_token_offsets = chunk.to(token_offset_type) * 1024 + gl.arange(
            0, 1024, linear_layout
        ).to(token_offset_type)
        chunk_multipliers = gl.load(
            multiplier_base_ptr + chunk_token_offsets, chunk_token_offsets < key_storage, 0.0
        )
        smem_mult.store(chunk_multipliers)
        raw_value_scale = chunk_multipliers * _GL_INV_255
        smem_log.store(
            gl.where(raw_value_scale == 0.0, _GL_LOG2_SCALE_EPSILON, gl.log2(raw_value_scale))
        )
        gl.barrier()
        k_bias = qk_fp32_center_bias(
            query_ptr + batch_head * query_storage * head_dim,
            stored_query_block,
            key_center_ptr + (kv_batch_head * key_chunks + chunk) * head_dim,
            query_scale,
            rows,
            wide_query_offsets,
            head_dim,
            row_layout,
        )
        chunk_denom = gl.zeros([1, 64], gl.float32, row_layout)
        chunk_tile_base = chunk * _GL_TILES_PER_CHUNK
        tile_start = gl.maximum(chunk_tile_base, first_tile)
        tile_stop = gl.minimum(chunk_tile_base + _GL_TILES_PER_CHUNK, tile_count)
        if peel_boundary:
            interior_stop = gl.maximum(tile_start, gl.minimum(tile_stop, full_tile_end))
            for tile in range(tile_start, interior_stop):
                running_max, running_bias, denominator, chunk_denom, numerator = _dense_tile_step(
                    query,
                    key_base_ptr,
                    value_base_ptr,
                    key_scale_base_ptr,
                    smem_mult,
                    smem_log,
                    query_scale,
                    k_bias,
                    tile,
                    tile - chunk_tile_base,
                    global_query_rows,
                    key_length,
                    eff_wl,
                    eff_wr,
                    running_max,
                    running_bias,
                    denominator,
                    chunk_denom,
                    numerator,
                    block_layout,
                    column_layout,
                    head_dim,
                    is_causal_mode,
                    is_windowed_mode,
                    wide_context_offsets,
                    safe_softmax,
                    window_left,
                    window_right,
                    False,
                )
            if interior_stop < tile_stop:
                running_max, running_bias, denominator, chunk_denom, numerator = _dense_tile_step(
                    query,
                    key_base_ptr,
                    value_base_ptr,
                    key_scale_base_ptr,
                    smem_mult,
                    smem_log,
                    query_scale,
                    k_bias,
                    interior_stop,
                    interior_stop - chunk_tile_base,
                    global_query_rows,
                    key_length,
                    eff_wl,
                    eff_wr,
                    running_max,
                    running_bias,
                    denominator,
                    chunk_denom,
                    numerator,
                    block_layout,
                    column_layout,
                    head_dim,
                    is_causal_mode,
                    is_windowed_mode,
                    wide_context_offsets,
                    safe_softmax,
                    window_left,
                    window_right,
                    True,
                )
        else:
            for tile in range(tile_start, tile_stop):
                boundary = (tile + 1) * 64 > key_length
                if is_causal_mode:
                    if safe_softmax:
                        boundary = boundary | (tile >= first_causal_tile)
                    else:
                        boundary = boundary | (tile == global_query_block)
                elif is_windowed_mode:
                    boundary = boundary | (tile < boundary_tile_lo) | (tile >= boundary_tile_hi)
                running_max, running_bias, denominator, chunk_denom, numerator = _dense_tile_step(
                    query,
                    key_base_ptr,
                    value_base_ptr,
                    key_scale_base_ptr,
                    smem_mult,
                    smem_log,
                    query_scale,
                    k_bias,
                    tile,
                    tile - chunk_tile_base,
                    global_query_rows,
                    key_length,
                    eff_wl,
                    eff_wr,
                    running_max,
                    running_bias,
                    denominator,
                    chunk_denom,
                    numerator,
                    block_layout,
                    column_layout,
                    head_dim,
                    is_causal_mode,
                    is_windowed_mode,
                    wide_context_offsets,
                    safe_softmax,
                    window_left,
                    window_right,
                    boundary,
                )
        value_mean = gl.load(
            value_mean_ptr + (kv_batch_head * key_chunks + chunk) * head_dim + features[None, :]
        )
        if safe_softmax:
            numerator = _fold_safe_value_mean(numerator, chunk_denom, value_mean)
        else:
            numerator += (chunk_denom * 255.0)[:, :, None] * value_mean[:, None, :]
        gl.barrier()
    if safe_softmax or has_sink:
        if has_sink:
            has_any = running_max != -float("inf")
            safe_denom = gl.where(has_any & (denominator != 0.0), denominator, 1.0)
            lse_kv_log2 = (running_max + running_bias) + gl.log2(safe_denom)
            sink_ln = gl.load(sinks_ptr + head * stride_s).to(gl.float32)
            out_scale, lse = fold_attention_sink_log2(lse_kv_log2, has_any, sink_ln)
            row_scale = out_scale * (1.0 / (safe_denom * 255.0))
            output = numerator * row_scale[:, :, None]
        else:
            output, lse = _finalize_safe_output(numerator, denominator, running_max, running_bias)
        if store_lse:
            gl.store(
                lse_ptr
                + batch * stride_lb
                + head * stride_lh
                + output_rows[None, :].to(gl.int64) * stride_lm,
                lse,
                output_rows[None, :] < query_rows,
            )
    else:
        inverse_denominator = 1.0 / (gl.maximum(denominator, 1e-30) * 255.0)
        output = numerator * inverse_denominator[:, :, None]
    offsets = (
        batch * stride_ob + head * stride_oh + output_rows[None, :, None].to(gl.int64) * stride_om
    )
    gl.store(
        output_ptr + offsets + features[None, None, :],
        output,
        output_rows[None, :, None] < query_rows,
    )


__all__ = ["dense_piper_attention_amd_kernel"]
