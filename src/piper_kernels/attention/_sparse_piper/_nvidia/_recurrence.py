"""Paired-K128 recurrence arithmetic shared by NVIDIA TMA and ``cp.async`` kernels.

Every function here consumes register tensors or shared-memory descriptors that
the calling kernel has already filled, keeping one numerical contract across
SM8x and SM120: grouped INT8 Q/K, centered tile-scaled INT8 V, UINT8
probabilities, paired K128 online softmax, per-pair FP32 V-mean restoration, and
an FP32 numerator and denominator rounded once at the store.
"""

# Gluon exposes low-level signatures that are not fully modeled by type checkers.
# ruff: noqa: ANN001, ANN202, PLR0913, PLR0917
# pyright: reportArgumentType=false, reportAssignmentType=false, reportCallIssue=false
# pyright: reportIndexIssue=false

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.ampere import mma_v2

from piper_kernels.attention._kernels.piper._nvidia.fragments import (
    packed_float32_to_uint8,
    rescale_packed,
    uint8_int8_mma,
)
from piper_kernels.attention._kernels.piper.gluon import (
    conservative_value_log_scale_bound,
    fold_attention_sink_log2,
)
from piper_kernels.attention._kernels.sparse_piper.gluon import tile_offset
from piper_kernels.attention._kernels.sparse_piper.layout import TILE_ROWS

_GL_BLOCK_N = gl.constexpr(TILE_ROWS)
K_BIAS_GROUP_TILES = gl.constexpr(16)
_K_BIAS_GROUP_PAIRS = gl.constexpr(8)


@gluon.jit
def _fma_fp32(lhs, rhs, addend):
    return gl.inline_asm_elementwise(
        asm="fma.rn.f32 $0, $1, $2, $3;",
        constraints="=f,f,f,f",
        args=[lhs, rhs, addend],
        dtype=gl.float32,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def resolve_batch_tiles(
    batch_tile_start,
    tile_count,
    route_base,
    routed_sparse_tile_count,
    selected_sparse_tile_count,
    sparse_key_blocks,
    stride_rr,
    use_sparse_routes,
    skip_dense_routing: gl.constexpr,
    layout: gl.constexpr,
    mask_route_load: gl.constexpr = False,
):
    """Resolve one 16-tile batch of routed/dense key tile indices."""
    positions = gl.minimum(
        batch_tile_start + gl.arange(0, K_BIAS_GROUP_TILES, layout),
        tile_count - 1,
    )
    return tile_offset(
        route_base,
        positions,
        routed_sparse_tile_count,
        selected_sparse_tile_count,
        sparse_key_blocks,
        stride_rr,
        use_sparse_routes,
        skip_dense_routing,
        mask_route_load=mask_route_load,
    )


@gluon.jit
def build_k_bias_cache(block_m: gl.constexpr, mma_layout: gl.constexpr):
    """Build the initial 8-pair K-bias batch cache ahead of the recurrence loop."""
    dummy = gl.zeros([block_m, K_BIAS_GROUP_TILES], gl.float32, mma_layout)
    return gl.split(gl.reshape(dummy, [block_m, _K_BIAS_GROUP_PAIRS, 2]))


@gluon.jit
def _compute_k_bias_batch(
    query,
    query_scale,
    key_center_ptr,
    key_center_scale_ptr,
    key_center_shared,
    route_base,
    batch_tile_start,
    tile_count,
    routed_sparse_tile_count,
    selected_sparse_tile_count,
    sparse_key_blocks,
    stride_rr,
    use_sparse_routes,
    skip_dense_routing: gl.constexpr,
    kv_batch_head,
    sequence_tiles,
    head_dim: gl.constexpr,
    mma_warps: gl.constexpr,
    mma_layout: gl.constexpr,
    key_layout: gl.constexpr,
    mask_route_load: gl.constexpr = False,
):
    """Compute Q @ rotated_center^T score biases for one batch of 16 routed/dense tiles."""
    gl.static_assert(key_center_shared.shape[0] == K_BIAS_GROUP_TILES)
    elements_d: gl.constexpr = 8 if (mma_warps == 4 and head_dim == 64) else 16
    threads_d: gl.constexpr = head_dim // elements_d
    threads_m: gl.constexpr = 32 // threads_d
    load_layout: gl.constexpr = gl.BlockedLayout(
        [1, elements_d], [threads_m, threads_d], [mma_warps, 1], [1, 0]
    )
    tile_layout: gl.constexpr = gl.SliceLayout(1, load_layout)
    feature_layout: gl.constexpr = gl.SliceLayout(0, load_layout)
    tiles = resolve_batch_tiles(
        batch_tile_start,
        tile_count,
        route_base,
        routed_sparse_tile_count,
        selected_sparse_tile_count,
        sparse_key_blocks,
        stride_rr,
        use_sparse_routes,
        skip_dense_routing,
        tile_layout,
        mask_route_load,
    )

    kv_head_base = kv_batch_head.to(gl.int64) * sequence_tiles
    feature_offsets = gl.arange(0, head_dim, feature_layout)
    center_pointers_0 = (
        key_center_ptr
        + (kv_head_base + tiles[:, None].to(gl.int64)) * (2 * head_dim)
        + feature_offsets[None, :]
    )
    center_pointers_1 = center_pointers_0 + head_dim
    zero_acc = gl.zeros([query.shape[0], K_BIAS_GROUP_TILES], gl.int32, mma_layout)
    center_0 = gl.load(center_pointers_0)
    key_center_shared.store(center_0)
    gl.barrier()
    dot_0 = mma_v2(query, key_center_shared.permute([1, 0]).load(key_layout), zero_acc)
    center_1 = gl.load(center_pointers_1)
    gl.barrier()
    key_center_shared.store(center_1)
    gl.barrier()
    dot_1 = mma_v2(query, key_center_shared.permute([1, 0]).load(key_layout), zero_acc)

    scale_tiles = resolve_batch_tiles(
        batch_tile_start,
        tile_count,
        route_base,
        routed_sparse_tile_count,
        selected_sparse_tile_count,
        sparse_key_blocks,
        stride_rr,
        use_sparse_routes,
        skip_dense_routing,
        gl.SliceLayout(0, mma_layout),
        mask_route_load,
    )
    scale_base = (kv_head_base + scale_tiles.to(gl.int64)) * 2
    scale_0 = gl.load(key_center_scale_ptr + scale_base)
    scale_1 = gl.load(key_center_scale_ptr + scale_base + 1)
    return (
        dot_0.to(gl.float32) * scale_0[None, :] + dot_1.to(gl.float32) * scale_1[None, :]
    ) * query_scale[:, None]


@gluon.jit
def _extract_pair_k_bias(bias_cache_0, bias_cache_1, local_pair, row_layout: gl.constexpr):
    """Select one pair's tile biases from the active 16-tile bias batch."""
    pair_columns: gl.constexpr = gl.arange(
        0, _K_BIAS_GROUP_PAIRS, gl.SliceLayout(0, bias_cache_0.type.layout)
    )[None, :]
    k_bias_0 = gl.convert_layout(
        gl.sum(gl.where(pair_columns == local_pair, bias_cache_0, 0.0), axis=1), row_layout
    )
    k_bias_1 = gl.convert_layout(
        gl.sum(gl.where(pair_columns == local_pair, bias_cache_1, 0.0), axis=1), row_layout
    )
    return k_bias_0, k_bias_1


@gluon.jit
def compute_pair_k_bias(
    pair_index,
    bias_cache_0,
    bias_cache_1,
    query,
    query_scale,
    key_center_ptr,
    key_center_scale_ptr,
    key_center_shared,
    route_base,
    tile_count,
    routed_sparse_tile_count,
    selected_sparse_tile_count,
    sparse_key_blocks,
    stride_rr,
    use_sparse_routes,
    skip_dense_routing: gl.constexpr,
    kv_batch_head,
    sequence_tiles,
    head_dim: gl.constexpr,
    mma_warps: gl.constexpr,
    mma_layout: gl.constexpr,
    key_layout: gl.constexpr,
    row_layout: gl.constexpr,
    mask_route_load: gl.constexpr = False,
):
    """Refresh the 8-pair K-bias batch on boundaries and return this pair's biases."""
    local_pair = pair_index % _K_BIAS_GROUP_PAIRS  # pyright: ignore[reportOperatorIssue]
    if local_pair == 0:
        bias_batch = _compute_k_bias_batch(
            query,
            query_scale,
            key_center_ptr,
            key_center_scale_ptr,
            key_center_shared,
            route_base,
            pair_index * 2,
            tile_count,
            routed_sparse_tile_count,
            selected_sparse_tile_count,
            sparse_key_blocks,
            stride_rr,
            use_sparse_routes,
            skip_dense_routing,
            kv_batch_head,
            sequence_tiles,
            head_dim,
            mma_warps,
            mma_layout,
            key_layout,
            mask_route_load,
        )
        bias_cache_0, bias_cache_1 = gl.split(
            gl.reshape(bias_batch, [query.shape[0], _K_BIAS_GROUP_PAIRS, 2])
        )
    k_bias_0, k_bias_1 = _extract_pair_k_bias(bias_cache_0, bias_cache_1, local_pair, row_layout)
    return k_bias_0, k_bias_1, bias_cache_0, bias_cache_1


@gluon.jit
def compute_pair_softmax_bounds(
    integer_scores_0,
    integer_scores_1,
    query_scale,
    key_scale_ptr,
    value_scale_multiplier_ptr,
    block_lengths_ptr,
    k_bias_0,
    k_bias_1,
    running_max,
    kv_batch_head,
    start_n_0,
    start_n_1,
    has_second,
    sequence_tiles,
    logical_sequence_length,
    mma_layout: gl.constexpr,
    mask_block_lengths: gl.constexpr,
    mask_ragged_tail: gl.constexpr,
    mask_duplicate: gl.constexpr,
):
    """Load pair scales, mask invalid keys, and compute online-softmax bounds."""
    column_layout: gl.constexpr = gl.SliceLayout(0, mma_layout)
    offsets_n = gl.arange(0, _GL_BLOCK_N, column_layout)
    tile_0 = start_n_0 // _GL_BLOCK_N
    tile_1 = start_n_1 // _GL_BLOCK_N
    key_scale_0 = gl.load(key_scale_ptr + kv_batch_head * sequence_tiles + tile_0)
    key_scale_1 = gl.load(key_scale_ptr + kv_batch_head * sequence_tiles + tile_1)
    score_scale_0 = query_scale * key_scale_0
    score_scale_1 = query_scale * key_scale_1

    valid_keys_0 = gl.full([_GL_BLOCK_N], True, gl.int1, column_layout)
    valid_keys_1 = valid_keys_0
    if mask_block_lengths:
        valid_keys_0 = offsets_n < gl.load(block_lengths_ptr + tile_0)
        valid_keys_1 = offsets_n < gl.load(block_lengths_ptr + tile_1)
    elif mask_ragged_tail:
        valid_keys_0 = start_n_0 + offsets_n < logical_sequence_length
        valid_keys_1 = start_n_1 + offsets_n < logical_sequence_length
    if mask_block_lengths or mask_ragged_tail:
        if mask_duplicate:
            valid_keys_1 &= has_second
        integer_scores_0 = gl.where(valid_keys_0[None, :], integer_scores_0, -2147483648)
        integer_scores_1 = gl.where(valid_keys_1[None, :], integer_scores_1, -2147483648)

    score_max_0 = gl.max(integer_scores_0, axis=1).to(gl.float32) * score_scale_0 + k_bias_0  # pyright: ignore[reportAttributeAccessIssue]
    score_max_1 = gl.max(integer_scores_1, axis=1).to(gl.float32) * score_scale_1 + k_bias_1  # pyright: ignore[reportAttributeAccessIssue]
    if mask_duplicate:
        score_max_1 = gl.where(has_second, score_max_1, -float("inf"))

    value_scale_multiplier_0 = gl.load(
        value_scale_multiplier_ptr + kv_batch_head * sequence_tiles + tile_0
    ).to(gl.float32)
    value_scale_multiplier_1 = gl.load(
        value_scale_multiplier_ptr + kv_batch_head * sequence_tiles + tile_1
    ).to(gl.float32)
    value_log_scale_0 = conservative_value_log_scale_bound(value_scale_multiplier_0)
    value_log_scale_1 = conservative_value_log_scale_bound(value_scale_multiplier_1)
    block_max = gl.maximum(
        score_max_0 + value_log_scale_0,
        score_max_1 + value_log_scale_1,
    )
    next_max = gl.maximum(running_max, block_max)
    old_weight = gl.exp2(running_max - next_max)
    current_weight = gl.exp2(block_max - next_max)
    return (
        integer_scores_0,
        integer_scores_1,
        score_scale_0,
        score_scale_1,
        value_scale_multiplier_0,
        value_scale_multiplier_1,
        valid_keys_0,
        valid_keys_1,
        block_max,
        next_max,
        old_weight,
        current_weight,
    )


@gluon.jit
def piper_probability_pair(
    query,
    key_shared_pair,
    query_scale,
    key_scale_ptr,
    value_scale_multiplier_ptr,
    block_lengths_ptr,
    k_bias_0,
    k_bias_1,
    denominator,
    running_max,
    kv_batch_head,
    start_n_0,
    start_n_1,
    has_second,
    sequence_tiles,
    logical_sequence_length,
    mma_layout: gl.constexpr,
    key_layout: gl.constexpr,
    probability_layout: gl.constexpr,
    mask_block_lengths: gl.constexpr,
    mask_ragged_tail: gl.constexpr,
    mask_duplicate: gl.constexpr,
):
    """Advance one shared Piper coordinate over two independently scaled K64 tiles."""
    block_m: gl.constexpr = query.shape[0]
    row_layout: gl.constexpr = running_max.type.layout
    column_layout: gl.constexpr = gl.SliceLayout(0, mma_layout)
    key = key_shared_pair.permute([1, 0]).load(key_layout)
    integer_scores = mma_v2(
        query,
        key,
        gl.zeros([block_m, 2 * _GL_BLOCK_N], gl.int32, mma_layout),
    )
    integer_scores_0, integer_scores_1 = gl.split(
        gl.permute(
            gl.reshape(integer_scores, [block_m, 2, _GL_BLOCK_N]),
            [0, 2, 1],
        )
    )
    integer_scores_0 = gl.convert_layout(integer_scores_0, mma_layout)
    integer_scores_1 = gl.convert_layout(integer_scores_1, mma_layout)
    (
        integer_scores_0,
        integer_scores_1,
        score_scale_0,
        score_scale_1,
        value_scale_multiplier_0,
        value_scale_multiplier_1,
        valid_keys_0,
        valid_keys_1,
        block_max,
        next_max,
        old_weight,
        current_weight,
    ) = compute_pair_softmax_bounds(
        integer_scores_0,
        integer_scores_1,
        query_scale,
        key_scale_ptr,
        value_scale_multiplier_ptr,
        block_lengths_ptr,
        k_bias_0,
        k_bias_1,
        running_max,
        kv_batch_head,
        start_n_0,
        start_n_1,
        has_second,
        sequence_tiles,
        logical_sequence_length,
        mma_layout,
        mask_block_lengths,
        mask_ragged_tail,
        mask_duplicate,
    )
    delta_0 = k_bias_0 - block_max
    delta_1 = k_bias_1 - block_max
    shifted_0 = integer_scores_0.to(gl.float32) * score_scale_0[:, None] + delta_0[:, None]
    shifted_1 = integer_scores_1.to(gl.float32) * score_scale_1[:, None] + delta_1[:, None]
    shifted_scores = gl.reshape(
        gl.permute(gl.join(shifted_0, shifted_1), [0, 2, 1]),
        [block_m, 2 * _GL_BLOCK_N],
    )
    shifted_scores = gl.convert_layout(shifted_scores, mma_layout)
    paired_columns = gl.arange(0, 2 * _GL_BLOCK_N, column_layout)
    value_scale_multiplier = gl.where(
        paired_columns < _GL_BLOCK_N,
        value_scale_multiplier_0,
        value_scale_multiplier_1,
    )
    if mask_block_lengths or mask_ragged_tail:
        valid_keys = gl.reshape(
            gl.permute(gl.join(valid_keys_0, valid_keys_1), [1, 0]), [2 * _GL_BLOCK_N]
        )
        valid_keys = gl.convert_layout(valid_keys, column_layout)
        shifted_scores = gl.where(valid_keys[None, :], shifted_scores, -float("inf"))
    elif mask_duplicate:
        valid_keys = (paired_columns < _GL_BLOCK_N) | has_second
        shifted_scores = gl.where(valid_keys[None, :], shifted_scores, -float("inf"))
    probabilities = gl.exp2(shifted_scores)
    probability_uint8 = packed_float32_to_uint8(
        probabilities * value_scale_multiplier[None, :] + 0.5
    )
    probability_uint8 = gl.convert_layout(probability_uint8, probability_layout)
    p0, p1 = gl.split(gl.permute(gl.reshape(probabilities, [block_m, 2, _GL_BLOCK_N]), [0, 2, 1]))
    mass_0 = gl.convert_layout(gl.sum(p0, axis=1), row_layout)
    mass_1 = gl.convert_layout(gl.sum(p1, axis=1), row_layout)
    if mask_duplicate:
        mass_1 = gl.where(has_second, mass_1, 0.0)
    denominator = denominator * old_weight + (mass_0 + mass_1) * current_weight
    return (
        probability_uint8,
        denominator,
        next_max,
        old_weight,
        current_weight,
        mass_0,
        mass_1,
        block_max,
    )


@gluon.jit
def piper_pv_pair(
    probability_uint8,
    value_shared_pair,
    accumulator,
    old_weight,
    current_weight,
    mma_layout: gl.constexpr,
    value_layout: gl.constexpr,
):
    """Accumulate two K64 PV tiles in INT32 and update the FP32 numerator."""
    head_dim: gl.constexpr = accumulator.shape[1]
    block_m: gl.constexpr = accumulator.shape[0]
    value_0 = value_shared_pair.index(0).permute([1, 0]).load(value_layout)
    value_1 = value_shared_pair.index(1).permute([1, 0]).load(value_layout)
    value = gl.reshape(
        gl.permute(gl.join(value_0, value_1), [2, 0, 1]),
        [2 * _GL_BLOCK_N, head_dim],
    )
    value = gl.convert_layout(value, value_layout)
    # Each product sum is bounded by 128 * 255 * 128 = 4,177,920 in magnitude:
    # safe in INT32 and exactly representable when converted to FP32.
    partial = uint8_int8_mma(
        probability_uint8,
        value,
        gl.zeros([block_m, head_dim], gl.int32, mma_layout),
    )
    return rescale_packed(partial, accumulator, old_weight, current_weight)


@gluon.jit
def accumulate_value_mean_pair(
    accumulator,
    value_mean_ptr,
    mass_0,
    mass_1,
    current_weight,
    kv_batch_head,
    start_n_0,
    start_n_1,
    sequence_tiles,
    mma_layout: gl.constexpr,
):
    """Add per-K64 tile V mean restoration directly into the FP32 numerator."""
    head_dim: gl.constexpr = accumulator.shape[1]
    offsets_d = gl.arange(0, head_dim, gl.SliceLayout(0, mma_layout))
    base = kv_batch_head.to(gl.int64) * sequence_tiles
    tile_0 = (start_n_0 // _GL_BLOCK_N).to(gl.int64)
    tile_1 = (start_n_1 // _GL_BLOCK_N).to(gl.int64)
    value_mean_0 = gl.load(value_mean_ptr + (base + tile_0) * head_dim + offsets_d).to(gl.float32)
    value_mean_1 = gl.load(value_mean_ptr + (base + tile_1) * head_dim + offsets_d).to(gl.float32)
    weight_0 = (mass_0 * current_weight * 255.0)[:, None]
    weight_1 = (mass_1 * current_weight * 255.0)[:, None]
    return accumulator + weight_0 * value_mean_0[None, :] + weight_1 * value_mean_1[None, :]


@gluon.jit
def store_attention_output_strip(
    accumulator_strip,
    denom_scale,
    valid_queries,
    coarse_output_ptr,
    coarse_gate_ptr,
    output_ptr,
    batch,
    head,
    query_block,
    output_start_m,
    offsets_m,
    stride_ob,
    stride_oh,
    stride_on,
    stride_cb,
    stride_ch,
    stride_cq,
    stride_gb,
    stride_gh,
    stride_gn,
    strip_offset: gl.constexpr,
    mma_layout: gl.constexpr,
    mask_ragged_tail: gl.constexpr,
    apply_coarse_residual: gl.constexpr,
    mask_output_tail: gl.constexpr,
    is_reciprocal_scale: gl.constexpr = False,
):
    """Normalize one head-width strip, add an optional coarse residual, and store."""
    width: gl.constexpr = accumulator_strip.shape[1]
    column_layout: gl.constexpr = gl.SliceLayout(0, mma_layout)
    offsets_d = strip_offset + gl.arange(0, width, column_layout)
    output = (
        accumulator_strip * denom_scale if is_reciprocal_scale else accumulator_strip / denom_scale
    )
    if apply_coarse_residual:
        coarse = gl.load(
            coarse_output_ptr
            + batch * stride_cb
            + head * stride_ch
            + query_block * stride_cq
            + offsets_d
        ).to(gl.float32)
        gate_offsets = (
            batch * stride_gb
            + head * stride_gh
            + (output_start_m + offsets_m[:, None]) * stride_gn
            + offsets_d[None, :]
        )
        if mask_ragged_tail:
            gate = gl.load(
                coarse_gate_ptr + gate_offsets,
                mask=valid_queries[:, None],
                other=0.0,
            ).to(gl.float32)
        else:
            gate = gl.load(coarse_gate_ptr + gate_offsets).to(gl.float32)
        # Round once at the output store, after combining both FP32 terms.
        output = _fma_fp32(gate, coarse[None, :], output)
    output_offsets = (
        batch * stride_ob
        + head * stride_oh
        + (output_start_m + offsets_m[:, None]) * stride_on
        + offsets_d[None, :]
    )
    if mask_output_tail:
        gl.store(
            output_ptr + output_offsets,
            output.to(output_ptr.dtype.element_ty),
            mask=valid_queries[:, None],
        )
    else:
        gl.store(output_ptr + output_offsets, output.to(output_ptr.dtype.element_ty))


@gluon.jit
def store_attention_output(
    accumulator,
    denominator,
    running_max,
    coarse_output_ptr,
    coarse_gate_ptr,
    output_ptr,
    batch,
    head,
    query_block,
    global_query_block,
    output_start_m,
    offsets_m,
    logical_sequence_length,
    output_sequence_length,
    stride_ob,
    stride_oh,
    stride_on,
    stride_cb,
    stride_ch,
    stride_cq,
    stride_gb,
    stride_gh,
    stride_gn,
    mma_layout: gl.constexpr,
    mask_ragged_tail: gl.constexpr,
    apply_coarse_residual: gl.constexpr,
    mask_output_tail: gl.constexpr,
    sinks_ptr=None,
    stride_s=0,
    has_sink: gl.constexpr = False,
):
    """Normalize, fold optional sink & coarse residual, and store once."""
    block_m: gl.constexpr = accumulator.shape[0]
    safe_denom = gl.maximum(denominator, 1e-30)
    valid_queries = global_query_block * _GL_BLOCK_N + offsets_m < logical_sequence_length
    if block_m == 128:
        valid_queries = output_start_m + offsets_m < output_sequence_length
    if has_sink:
        lse_kv_log2 = running_max + gl.log2(safe_denom)
        sink_ln = gl.load(sinks_ptr + head.to(gl.int64) * stride_s).to(gl.float32)
        sink_scale, _lse_sink = fold_attention_sink_log2(
            lse_kv_log2, running_max != -float("inf"), sink_ln
        )
        scale_arg = (sink_scale / (safe_denom * 255.0))[:, None]
    else:
        scale_arg = (safe_denom * 255.0)[:, None]
    store_attention_output_strip(
        accumulator,
        scale_arg,
        valid_queries,
        coarse_output_ptr,
        coarse_gate_ptr,
        output_ptr,
        batch,
        head,
        query_block,
        output_start_m,
        offsets_m,
        stride_ob,
        stride_oh,
        stride_on,
        stride_cb,
        stride_ch,
        stride_cq,
        stride_gb,
        stride_gh,
        stride_gn,
        0,
        mma_layout,
        mask_ragged_tail,
        apply_coarse_residual,
        mask_output_tail,
        is_reciprocal_scale=has_sink,
    )
