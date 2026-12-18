"""Shared vendor-neutral Triton and Gluon primitives for dense and sparse Piper Attention."""

# Triton and Gluon device parameters and layouts are not Python runtime values.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportCallIssue=false
# pyright: reportIndexIssue=false, reportOperatorIssue=false

import math

import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from . import LOG2_255, VALUE_LOG_BOUND_CORRECTION

_GL_LOG2_255 = gl.constexpr(LOG2_255)
_GL_VALUE_LOG_BOUND_CORRECTION = gl.constexpr(VALUE_LOG_BOUND_CORRECTION)
_GL_LN2 = gl.constexpr(math.log(2.0))
_GL_LOG2_E = gl.constexpr(1.4426950408889634)


@triton.jit
def pack_amd_wmma_token(token):
    """Exchange token bits 3 and 4 within a K64 tile for RDNA4 WMMA reduction order."""
    return (token & ~24) | ((token & 8) << 1) | ((token & 16) >> 1)


@triton.jit
def piper_int8_scale(maximum):
    """Map a group's absolute maximum onto symmetric INT8 with ``1e-7`` epsilon."""
    return maximum / 127.0 + 1e-7


@gluon.jit
def fold_attention_sink_log2(lse_kv_log2, has_kv, sink_ln):
    """Fold natural-log sink logits into base-2 KV LSE in the final FP32 epilogue."""
    kv_nan = (lse_kv_log2 != lse_kv_log2) | (lse_kv_log2 == float("inf"))  # noqa: PLR0124
    sink_nan = (sink_ln != sink_ln) | (sink_ln == float("inf"))  # noqa: PLR0124
    is_nan = kv_nan | sink_nan
    kv_valid = has_kv & (~kv_nan)
    sink_valid = (sink_ln != -float("inf")) & (~sink_nan)
    both_valid = kv_valid & sink_valid

    lse_kv_ln = lse_kv_log2 * _GL_LN2
    safe_kv = gl.where(both_valid, lse_kv_ln, 0.0)
    safe_sink = gl.where(both_valid, sink_ln, 0.0)
    m = gl.maximum(safe_kv, safe_sink)
    w_kv = gl.exp2((safe_kv - m) * _GL_LOG2_E)
    w_sink = gl.exp2((safe_sink - m) * _GL_LOG2_E)
    den = w_kv + w_sink
    both_scale = w_kv / den
    both_lse_ln = m + gl.log2(den) * _GL_LN2

    out_scale = gl.where(
        is_nan,
        float("nan"),
        gl.where(both_valid, both_scale, gl.where(kv_valid, 1.0, 0.0)),
    )
    lse_out_ln = gl.where(
        is_nan,
        float("nan"),
        gl.where(
            both_valid,
            both_lse_ln,
            gl.where(kv_valid, lse_kv_ln, gl.where(sink_valid, sink_ln, -float("inf"))),
        ),
    )
    return out_scale, lse_out_ln


@gluon.jit
def advance_tile_max(running_max, running_bias, block_max, k_bias):
    """Update winner-frame running maximum across chunks without round-tripping."""
    has_block = block_max != -float("inf")
    has_running = running_max != -float("inf")
    raw_delta = (block_max - running_max) + (k_bias - running_bias)
    delta = gl.where(
        has_block,
        gl.where(has_running, raw_delta, float("inf")),
        -float("inf"),
    )
    tile_wins = delta > 0.0
    next_max = gl.where(tile_wins, block_max, running_max)
    next_bias = gl.where(tile_wins, k_bias, running_bias)
    decay = gl.exp2(-gl.abs(delta))
    old_weight = gl.where(tile_wins, decay, 1.0)
    current_weight = gl.where(tile_wins, 1.0, decay)
    return next_max, next_bias, old_weight, current_weight


@gluon.jit
def max_propagate_nan(a, b):
    """Max reducer that propagates NaNs across lanes."""
    return gl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL)


@gluon.jit
def advance_tile_max_safe(running_max, running_bias, block_max, k_bias):
    """Update winner-frame running maximum with NaN, -inf, and same-bias guards."""
    has_nan = (block_max + k_bias) != (block_max + k_bias)
    m_clean = gl.where(has_nan, float("nan"), block_max)
    has_block = ((m_clean != -float("inf")) & (k_bias != -float("inf"))) | has_nan
    has_running = running_max != -float("inf")
    bias_diff = gl.where(k_bias == running_bias, 0.0, k_bias - running_bias)
    raw_delta = (m_clean - running_max) + bias_diff
    delta = gl.where(
        has_block,
        gl.where(has_running, raw_delta, float("inf")),
        -float("inf"),
    )
    tile_wins = (delta > 0.0) | has_nan
    next_max = gl.where(tile_wins, m_clean, running_max)
    next_bias = gl.where(tile_wins, k_bias, running_bias)
    decay = gl.exp2(-gl.abs(delta))
    old_weight = gl.where(has_running, gl.where(tile_wins, decay, 1.0), 0.0)
    current_weight = gl.where(has_block, gl.where(tile_wins, 1.0, decay), 0.0)
    safe_block_max = gl.where(has_block, m_clean, 0.0)
    return next_max, next_bias, old_weight, current_weight, has_block, safe_block_max


@gluon.jit
def pair_tile_max(bm0, kb0, bm1, kb1, has_second):
    """Select winning ``(max, bias)`` of a K128 tile pair without forming ``bm + kb``."""
    kb_diff = gl.where(kb1 == kb0, 0.0, kb1 - kb0)
    t1_wins = has_second & (((bm1 - bm0) + kb_diff) > 0.0)
    pair_max = gl.where(t1_wins, bm1, bm0)
    pair_bias = gl.where(t1_wins, kb1, kb0)
    kb0_rel = gl.where(kb0 == pair_bias, 0.0, kb0 - pair_bias)
    kb1_rel = gl.where(kb1 == pair_bias, 0.0, kb1 - pair_bias)
    return pair_max, pair_bias, kb0_rel, kb1_rel


@gluon.jit
def pair_tile_max_safe(bm0, kb0, bm1, kb1, has_second):
    """Select K128 pair ``(max, bias)`` and relative biases with NaN/``-inf`` guards."""
    nan0 = (bm0 != -float("inf")) & ((bm0 + kb0) != (bm0 + kb0))
    nan1 = has_second & (bm1 != -float("inf")) & ((bm1 + kb1) != (bm1 + kb1))
    has_b0 = ((bm0 != -float("inf")) & (kb0 != -float("inf"))) | nan0
    has_b1 = has_second & (((bm1 != -float("inf")) & (kb1 != -float("inf"))) | nan1)
    m0 = gl.where(nan0, float("nan"), gl.where(has_b0, bm0, -float("inf")))
    m1 = gl.where(nan1, float("nan"), gl.where(has_b1, bm1, -float("inf")))
    kb_diff = gl.where(kb1 == kb0, 0.0, kb1 - kb0)
    delta = (m1 - m0) + kb_diff
    t1_wins = has_b1 & ((~has_b0) | (delta > 0.0) | nan1) & (~nan0)
    pair_max = gl.where(t1_wins, m1, m0)
    pair_bias = gl.where(has_b0 | has_b1, gl.where(t1_wins, kb1, kb0), 0.0)
    kb0_rel = gl.where(kb0 == pair_bias, 0.0, kb0 - pair_bias)
    kb1_rel = gl.where(kb1 == pair_bias, 0.0, kb1 - pair_bias)
    return pair_max, pair_bias, kb0_rel, kb1_rel, has_b0, has_b1


@gluon.jit
def conservative_value_log_scale_bound(value_scale_multiplier):
    """Bound log2(scale) from the positive FP32 multiplier's IEEE-754 bits."""
    return value_scale_multiplier.to(gl.int32, bitcast=True).to(gl.float32) * (1.0 / 8388608.0) - (
        127.0 + _GL_LOG2_255 - _GL_VALUE_LOG_BOUND_CORRECTION
    )


@gluon.jit
def compute_cta_window_tiles(
    global_query_start,
    query_block,
    query_rows,
    key_length,
    raw_tile_end,
    window_left,
    window_right,
    block_m: gl.constexpr,
    window_mode: gl.constexpr,
):
    """Compute scalar CTA tile range ``[first_tile, tile_end)`` and interior tile bounds."""
    is_causal: gl.constexpr = window_mode == "causal"
    is_windowed: gl.constexpr = window_mode == "windowed"
    first_tile = gl.zeros((), dtype=gl.int32)
    tile_end = raw_tile_end
    full_tile_end = (key_length // 64).to(gl.int32)
    boundary_lo = gl.zeros((), dtype=gl.int32)
    boundary_hi = full_tile_end
    key_len_i64 = key_length.to(gl.int64)
    global_row_start = global_query_start.to(gl.int64) + query_block.to(gl.int64) * block_m
    eff_wl = gl.zeros((), dtype=gl.int64)
    eff_wr = gl.zeros((), dtype=gl.int64)
    if is_causal:
        first_causal_tile = (gl.maximum(global_row_start, 0) // 64).to(gl.int32)
        causal_end = gl.maximum(global_row_start + block_m, 0)
        tile_end = gl.minimum(tile_end, gl.cdiv(causal_end, 64).to(gl.int32))
        boundary_hi = gl.minimum(gl.minimum(tile_end, full_tile_end), first_causal_tile)
    elif is_windowed:
        q_end_i64 = global_query_start.to(gl.int64) + query_rows.to(gl.int64)
        eff_wl = gl.minimum(window_left.to(gl.int64), gl.maximum(0, q_end_i64))
        eff_wr = gl.minimum(window_right.to(gl.int64), key_len_i64 + query_rows.to(gl.int64))
        global_row_end = gl.minimum(global_row_start + block_m, q_end_i64) - 1
        vis_k_start = (
            gl.maximum(0, global_row_start - eff_wl)
            if window_left >= 0
            else gl.zeros((), dtype=gl.int64)
        )
        vis_k_end = (
            gl.minimum(key_len_i64, global_row_end + eff_wr + 1)
            if window_right >= 0
            else key_len_i64
        )
        if vis_k_start >= vis_k_end:
            first_tile = gl.zeros((), dtype=gl.int32)
            tile_end = gl.zeros((), dtype=gl.int32)
        else:
            first_tile = (vis_k_start // 64).to(gl.int32)
            tile_end = gl.minimum(tile_end, gl.cdiv(vis_k_end, 64).to(gl.int32))
        boundary_lo = (
            gl.cdiv(gl.maximum(0, global_row_end - eff_wl), 64).to(gl.int32)
            if window_left >= 0
            else gl.zeros((), dtype=gl.int32)
        )
        max_full_tile = gl.minimum(tile_end, full_tile_end)
        boundary_hi = (
            gl.minimum(max_full_tile, ((global_row_start + eff_wr) // 64).to(gl.int32))
            if window_right >= 0
            else max_full_tile
        )
    return (
        first_tile,
        tile_end,
        boundary_lo,
        boundary_hi,
        global_row_start,
        eff_wl,
        eff_wr,
    )


@gluon.jit
def compute_row_window_bounds(
    global_row,
    key_length,
    window_left,
    window_right,
    eff_wl,
    eff_wr,
    zero_vec,
    window_mode: gl.constexpr,
    offset_type: gl.constexpr,
    row_delta: gl.constexpr = 0,
):
    """Compute per-lane inclusive key bounds for 1 row (``row_delta==0``) or 2 rows."""
    is_causal: gl.constexpr = window_mode == "causal"
    is_windowed: gl.constexpr = window_mode == "windowed"
    key_len_i64 = key_length.to(gl.int64)
    k_lo0 = zero_vec.to(offset_type)
    k_hi0 = zero_vec.to(offset_type) + (key_len_i64 - 1).to(offset_type)
    k_lo1 = k_lo0
    k_hi1 = k_hi0
    if is_causal:
        k_hi0 = gl.minimum(key_len_i64 - 1, global_row).to(offset_type)
        if row_delta != 0:
            k_hi1 = gl.minimum(key_len_i64 - 1, global_row + row_delta).to(offset_type)
    elif is_windowed:
        if window_left >= 0:
            k_lo0 = gl.minimum(key_len_i64, gl.maximum(0, global_row - eff_wl)).to(offset_type)
            if row_delta != 0:
                k_lo1 = gl.minimum(key_len_i64, gl.maximum(0, global_row + row_delta - eff_wl)).to(
                    offset_type
                )
        if window_right >= 0:
            k_hi0 = gl.minimum(key_len_i64 - 1, global_row + eff_wr).to(offset_type)
            if row_delta != 0:
                k_hi1 = gl.minimum(key_len_i64 - 1, global_row + row_delta + eff_wr).to(offset_type)
    if row_delta != 0:
        return k_lo0, k_hi0, k_lo1, k_hi1
    else:
        return k_lo0, k_hi0


@triton.jit
def summarize_block_tiles(
    values,
    valid_rows,
    mean_pool_summary: tl.constexpr,
    combine_extrema: tl.constexpr,
):
    """Reduce ``[heads,blocks,rows,features]`` through one routing policy."""
    valid = valid_rows[None, :, :, None]
    if mean_pool_summary:
        valid_count = tl.sum(valid_rows.to(tl.int32), axis=1)
        primary = tl.sum(tl.where(valid, values, 0.0), axis=2) / valid_count[None, :, None]
        auxiliary = primary
    else:
        maximum = tl.max(tl.where(valid, values, -float("inf")), axis=2)
        minimum = tl.min(tl.where(valid, values, float("inf")), axis=2)
        primary = maximum + minimum if combine_extrema else maximum
        auxiliary = minimum
    return primary, auxiliary


@gluon.jit
def schedule_program_coords(
    head,
    local_query_block,
    heads,
    global_query_block_offset,
    sparse_query_blocks,
    has_dense_query_suffix: gl.constexpr,
    is_causal_mode: gl.constexpr = False,
):
    """Map CTA indices to ``(head, local_query_block)`` for causal or suffix-first scheduling."""
    if is_causal_mode:
        local_query_block = gl.num_programs(0) - 1 - local_query_block
    elif has_dense_query_suffix:
        query_blocks = gl.num_programs(0)
        sparse = gl.minimum(
            gl.maximum(sparse_query_blocks - global_query_block_offset, 0), query_blocks
        )
        dense = query_blocks - sparse
        linear = head * query_blocks + local_query_block
        dense_programs = heads * dense
        sparse_linear = linear - dense_programs
        in_dense = linear < dense_programs
        head = gl.where(
            in_dense,
            linear // gl.maximum(dense, 1),
            sparse_linear // gl.maximum(sparse, 1),
        )
        local_query_block = gl.where(
            in_dense,
            sparse + linear % gl.maximum(dense, 1),
            sparse_linear % gl.maximum(sparse, 1),
        )
    return head, local_query_block


@gluon.jit
def resolve_cta_routes(
    routes_ptr,
    head_keep_blocks_ptr,
    route_head_offsets_ptr,
    route_counts_ptr,
    batch,
    head,
    query_block,
    global_query_block,
    sparse_key_blocks,
    sparse_query_blocks,
    stride_rb,
    stride_rq,
    stride_rr,
    stride_rh,
    stride_cnt_b,
    stride_cnt_h,
    stride_cnt_q,
    route_head_group_size: gl.constexpr,
    per_query_routes: gl.constexpr,
    skip_dense_routing: gl.constexpr,
    has_dense_query_suffix: gl.constexpr,
):
    """Resolve one CTA's route pointer, sparse tile counts, and routing enable flag."""
    batch_64 = batch.to(gl.int64)
    query_block_64 = query_block.to(gl.int64)
    if per_query_routes:
        route_head = (head // route_head_group_size).to(gl.int64)
        route_base = (
            routes_ptr + batch_64 * stride_rb + route_head * stride_rh + query_block_64 * stride_rq
        )
        routed_sparse_tile_count = gl.load(
            route_counts_ptr
            + batch_64 * stride_cnt_b
            + route_head * stride_cnt_h
            + query_block_64 * stride_cnt_q
        )
        if has_dense_query_suffix:
            use_sparse_routes = global_query_block < sparse_query_blocks
            selected_sparse_tile_count = gl.where(
                use_sparse_routes,
                routed_sparse_tile_count,
                sparse_key_blocks,
            )
        else:
            use_sparse_routes = True
            selected_sparse_tile_count = routed_sparse_tile_count
    elif skip_dense_routing:
        route_base = routes_ptr
        routed_sparse_tile_count = sparse_key_blocks
        selected_sparse_tile_count = sparse_key_blocks
        use_sparse_routes = False
    else:
        head_64 = head.to(gl.int64)
        route_head_offset = gl.load(route_head_offsets_ptr + head_64)
        route_base = (
            routes_ptr
            + batch_64 * stride_rb
            + query_block_64 * stride_rq
            + route_head_offset.to(gl.int64) * stride_rr
        )
        routed_sparse_tile_count = gl.load(head_keep_blocks_ptr + head_64)
        if has_dense_query_suffix:
            use_sparse_routes = global_query_block < sparse_query_blocks
            selected_sparse_tile_count = gl.where(
                use_sparse_routes,
                routed_sparse_tile_count,
                sparse_key_blocks,
            )
        else:
            use_sparse_routes = True
            selected_sparse_tile_count = routed_sparse_tile_count
    return route_base, routed_sparse_tile_count, selected_sparse_tile_count, use_sparse_routes


@gluon.jit
def tile_offset(
    routes,
    position,
    routed_count,
    selected_count,
    sparse_blocks,
    route_stride,
    use_routes,
    mask_route_load: gl.constexpr = False,
):
    """Map a traversal position to a K/V tile index."""
    safe_position = gl.minimum(position, gl.maximum(routed_count - 1, 0))
    if mask_route_load:
        route = gl.load(
            routes + safe_position * route_stride,
            mask=position < routed_count,
            other=0,
        ).to(gl.int32)
    else:
        route = gl.load(routes + safe_position * route_stride).to(gl.int32)
    sparse_tile = gl.where(use_routes, route, position)
    dense_tile = sparse_blocks + (position - selected_count)
    return gl.where(position < selected_count, sparse_tile, dense_tile)


__all__ = [
    "advance_tile_max",
    "advance_tile_max_safe",
    "compute_cta_window_tiles",
    "compute_row_window_bounds",
    "conservative_value_log_scale_bound",
    "fold_attention_sink_log2",
    "max_propagate_nan",
    "pack_amd_wmma_token",
    "pair_tile_max",
    "pair_tile_max_safe",
    "piper_int8_scale",
    "resolve_cta_routes",
    "schedule_program_coords",
    "summarize_block_tiles",
    "tile_offset",
]
