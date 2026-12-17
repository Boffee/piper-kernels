"""Dense-specific NVIDIA SM80+ Gluon tile helpers (K1024 centering, window bounds, epilogue)."""

# Gluon device helpers use inline-PTX signatures and untyped Gluon tensor locals.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false
# pyright: reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false
# pyright: reportOperatorIssue=false

from __future__ import annotations

import math

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from piper_kernels.attention._kernels.piper._nvidia.isa import (
    acc4_fma_inplace,
    ctaid_i32,
    ldmatrix_x4_shared,
    pack_2f32,
    quad_max_f32,
    quad_max_propagate_nan_f32,
    quad_sum_f32,
    sched_barrier,
    stg_if,
    tid_i32,
)
from piper_kernels.attention._kernels.piper._nvidia.tile_ops import (
    chain_pv_addr,
    max2,
    pack_subtile_32tok,
    pv_kpair_32ch,
    qk_subtile_32tok,
    scale_mask_subtile,
)
from piper_kernels.attention._kernels.piper.kernels import (
    advance_tile_max,
    advance_tile_max_safe,
    fold_attention_sink_log2,
)

_GL_LN2 = gl.constexpr(math.log(2.0))


@gluon.jit
def _dot_q_chunk_with_center(qa0, qa1, qa2, qa3, kc_ptr, dot0, dot1):
    """Accumulate ``q_int8[row0/1, 32] . key_center[32]`` across one lane's 8 columns."""
    for b in gl.static_range(4):
        c_lo = gl.load(kc_ptr + b)
        c_hi = gl.load(kc_ptr + 16 + b)
        dot0 = gl.fma((qa0 >> (b * 8)).to(gl.int8).to(gl.float32), c_lo, dot0)
        dot1 = gl.fma((qa1 >> (b * 8)).to(gl.int8).to(gl.float32), c_lo, dot1)
        dot0 = gl.fma((qa2 >> (b * 8)).to(gl.int8).to(gl.float32), c_hi, dot0)
        dot1 = gl.fma((qa3 >> (b * 8)).to(gl.int8).to(gl.float32), c_hi, dot1)
    return dot0, dot1


@gluon.jit
def compute_chunk_k_bias(
    q_frags, q_ldm_addr, q_scales, key_center_base, chunk, tid4, zero_f32, head_dim: gl.constexpr
):
    """Compute per-chunk ``(Q_int8 * q_scale) @ key_center[chunk]`` in FP32 from Q fragments."""
    kc_base = key_center_base + chunk.to(gl.int64) * head_dim + (tid4 * 4).to(gl.int64)
    dot0 = zero_f32
    dot1 = zero_f32
    for kp in gl.static_range(head_dim // 32):
        if head_dim == 256:
            a0, a1, a2, a3 = ldmatrix_x4_shared(q_ldm_addr, kp * 512)
            dot0, dot1 = _dot_q_chunk_with_center(a0, a1, a2, a3, kc_base + kp * 32, dot0, dot1)
            sched_barrier()
        else:
            a0, a1, a2, a3 = q_frags[kp]
            dot0, dot1 = _dot_q_chunk_with_center(a0, a1, a2, a3, kc_base + kp * 32, dot0, dot1)
    return quad_sum_f32(dot0) * q_scales[0], quad_sum_f32(dot1) * q_scales[1]


@gluon.jit
def run_dense_tile_step(
    q_frags,
    q_ldm_addr,
    q_scales,
    k_base,
    v_base,
    k_off0,
    v_off,
    meta_addr,
    k_bias0,
    k_bias1,
    tile,
    tid4,
    zero_i32,
    zero_mask,
    k_lo0,
    k_hi0,
    k_lo1,
    k_hi1,
    is_boundary,
    sm_state,
    accs,
    head_dim: gl.constexpr,
    boundary_mode: gl.constexpr,
    has_left: gl.constexpr,
    safe_softmax: gl.constexpr,
):
    """Run QK MMA, shifted-scale online softmax + UINT8 packing, and in-place PV for 1 K64 tile."""
    fused_q_scale: gl.constexpr = (boundary_mode == "none") and (not safe_softmax)
    chain_all: gl.constexpr = head_dim == 256
    chain_mid: gl.constexpr = head_dim == 128
    run_max0, run_max1, run_bias0, run_bias1, denom0, denom1, cdenom0, cdenom1 = sm_state
    tile_k = tile * 64

    qks0 = qk_subtile_32tok(q_frags, q_ldm_addr, k_base, k_off0, zero_i32, 0, head_dim)
    sc0, m_a0, m_a1 = scale_mask_subtile(
        qks0, q_scales, meta_addr, tid4, k_lo0, k_hi0, k_lo1, k_hi1, tile_k, is_boundary,
        0, boundary_mode, has_left, safe_softmax, fused_q_scale,
    )  # fmt: skip
    sched_barrier()
    qks1 = qk_subtile_32tok(q_frags, q_ldm_addr, k_base, k_off0, zero_i32, 1, head_dim)
    sc1, m_b0, m_b1 = scale_mask_subtile(
        qks1, q_scales, meta_addr, tid4, k_lo0, k_hi0, k_lo1, k_hi1, tile_k, is_boundary,
        1, boundary_mode, has_left, safe_softmax, fused_q_scale,
    )  # fmt: skip
    sched_barrier()

    m_loc0 = max2(m_a0, m_b0, safe_softmax)
    m_loc1 = max2(m_a1, m_b1, safe_softmax)
    if safe_softmax:
        block_max0 = quad_max_propagate_nan_f32(m_loc0)
        block_max1 = quad_max_propagate_nan_f32(m_loc1)
        tb0 = gl.where(block_max0 != -float("inf"), k_bias0, 0.0)
        tb1 = gl.where(block_max1 != -float("inf"), k_bias1, 0.0)
        next_max0, next_bias0, old_w0, cur_w0, has_b0, safe_m0 = advance_tile_max_safe(
            run_max0, run_bias0, block_max0, tb0
        )
        next_max1, next_bias1, old_w1, cur_w1, has_b1, safe_m1 = advance_tile_max_safe(
            run_max1, run_bias1, block_max1, tb1
        )
        neg_m0, neg_m1 = -safe_m0, -safe_m1
    else:
        block_max0 = quad_max_f32(m_loc0)
        block_max1 = quad_max_f32(m_loc1)
        next_max0, next_bias0, old_w0, cur_w0 = advance_tile_max(
            run_max0, run_bias0, block_max0, k_bias0
        )
        next_max1, next_bias1, old_w1, cur_w1 = advance_tile_max(
            run_max1, run_bias1, block_max1, k_bias1
        )
        has_b0 = block_max0 != -float("inf")
        has_b1 = block_max1 != -float("inf")
        neg_m0 = gl.where(has_b0, -block_max0, 0.0)
        neg_m1 = gl.where(has_b1, -block_max1, 0.0)

    sel_p = gl.where((tid4 & 1) == 0, 0x5410, 0x3276).to(gl.uint32)
    quad_src = ((tid4 & 1) << 1) | (tid4 >> 1)
    pa0, pa1, pa2, pa3, sum0a, sum1a = pack_subtile_32tok(
        sc0, q_scales, neg_m0, neg_m1, has_b0, has_b1, meta_addr, tid4, sel_p, quad_src,
        0, safe_softmax, fused_q_scale,
    )  # fmt: skip
    sched_barrier()
    pb0, pb1, pb2, pb3, sum0b, sum1b = pack_subtile_32tok(
        sc1, q_scales, neg_m0, neg_m1, has_b0, has_b1, meta_addr, tid4, sel_p, quad_src,
        1, safe_softmax, fused_q_scale,
    )  # fmt: skip

    tot0 = quad_sum_f32(sum0a + sum0b)
    tot1 = quad_sum_f32(sum1a + sum1b)
    rsum0 = gl.where(has_b0, tot0 * cur_w0, 0.0) if safe_softmax else (tot0 * cur_w0)
    rsum1 = gl.where(has_b1, tot1 * cur_w1, 0.0) if safe_softmax else (tot1 * cur_w1)
    denom0 = gl.fma(denom0, old_w0, rsum0)
    denom1 = gl.fma(denom1, old_w1, rsum1)
    cdenom0 = gl.fma(cdenom0, old_w0, rsum0)
    cdenom1 = gl.fma(cdenom1, old_w1, rsum1)
    sched_barrier()

    p_frags = (pa0, pa1, pa2, pa3, pb0, pb1, pb2, pb3)
    softmax_done = denom0.to(gl.int32, bitcast=True) ^ denom1.to(gl.int32, bitcast=True)
    pv_addr = (
        ((v_base + v_off) ^ (softmax_done & zero_mask))
        if (chain_all or chain_mid)
        else (v_base + v_off)
    )
    n_kp: gl.constexpr = head_dim // 32
    new_accs = ()
    for kp in gl.static_range(n_kp):
        acc_kp = pv_kpair_32ch(
            accs[kp], p_frags, pv_addr, old_w0, old_w1, cur_w0, cur_w1, zero_i32, kp
        )
        new_accs += (acc_kp,)
        if (chain_all and (kp + 1 < n_kp)) or (chain_mid and (kp == 1)):
            pv_addr = chain_pv_addr(pv_addr, acc_kp, zero_mask)

    new_sm = (next_max0, next_max1, next_bias0, next_bias1, denom0, denom1, cdenom0, cdenom1)
    return new_sm, new_accs


@gluon.jit
def fold_value_mean_chunk(
    accs,
    value_mean_base,
    chunk,
    cdenom0,
    cdenom1,
    tid4,
    head_dim: gl.constexpr,
    safe_softmax: gl.constexpr,
):
    """Fold one 1024-token chunk's ``value_mean`` into all FP32 output accumulators."""
    w0 = gl.where(cdenom0 > 0.0, cdenom0 * 255.0, 0.0) if safe_softmax else (cdenom0 * 255.0)
    w1 = gl.where(cdenom1 > 0.0, cdenom1 * 255.0, 0.0) if safe_softmax else (cdenom1 * 255.0)
    vm_ptr = value_mean_base + chunk.to(gl.int64) * head_dim + (tid4 * 2).to(gl.int64)
    new_accs = ()
    for kp in gl.static_range(head_dim // 32):
        acc_kp = accs[kp]
        folded = ()
        for n8 in gl.static_range(4):
            off = kp * 32 + n8 * 8
            vme, vmo = gl.load(vm_ptr + off), gl.load(vm_ptr + off + 1)
            a0, a1, a2, a3 = acc4_fma_inplace(
                acc_kp[n8 * 4 + 0], acc_kp[n8 * 4 + 1], acc_kp[n8 * 4 + 2], acc_kp[n8 * 4 + 3],
                vme, vmo, w0, w1,
            )  # fmt: skip
            folded += (a0, a1, a2, a3)
        sched_barrier()
        new_accs += (folded,)
    return new_accs


@gluon.jit
def compute_window_bounds(
    query_block,
    global_query_start,
    query_rows,
    key_length,
    window_left,
    window_right,
    m_warp,
    gid,
    tid4,
    zero_i32,
    block_m: gl.constexpr,
    window_mode: gl.constexpr,
):
    """Compute CTA tile range and per-lane inclusive ``[k_lo, k_hi]`` bounds in one pass."""
    is_causal: gl.constexpr = window_mode == "causal"
    is_windowed: gl.constexpr = window_mode == "windowed"
    first_tile = gl.zeros((), dtype=gl.int32)
    tile_count = gl.cdiv(key_length, 64).to(gl.int32)
    boundary_lo = gl.zeros((), dtype=gl.int32)
    boundary_hi = (key_length // 64).to(gl.int32)
    key_len_i64 = key_length.to(gl.int64)
    lane_tok = tid4 * 2
    k_lo0 = zero_i32 - lane_tok
    k_lo1 = k_lo0
    k_hi0 = (zero_i32 + (key_length - 1)) - lane_tok
    k_hi1 = k_hi0

    if is_causal or is_windowed:
        global_row_start = global_query_start.to(gl.int64) + query_block.to(gl.int64) * block_m
        global_row0 = global_row_start + (m_warp * 16 + gid).to(gl.int64)
        if is_causal:
            first_causal_tile = (gl.maximum(global_row_start, 0) // 64).to(gl.int32)
            causal_end = gl.maximum(global_row_start + block_m, 0)
            tile_count = gl.minimum(tile_count, gl.cdiv(causal_end, 64).to(gl.int32))
            boundary_hi = gl.minimum((key_length // 64).to(gl.int32), first_causal_tile)
            k_hi0 = gl.minimum(key_len_i64 - 1, global_row0).to(gl.int32) - lane_tok
            k_hi1 = gl.minimum(key_len_i64 - 1, global_row0 + 8).to(gl.int32) - lane_tok
        else:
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
                tile_count = gl.zeros((), dtype=gl.int32)
            else:
                first_tile = (vis_k_start // 64).to(gl.int32)
                tile_count = gl.minimum(tile_count, gl.cdiv(vis_k_end, 64).to(gl.int32))
            boundary_lo = (
                gl.cdiv(gl.maximum(0, global_row_end - eff_wl), 64).to(gl.int32)
                if window_left >= 0
                else gl.zeros((), dtype=gl.int32)
            )
            boundary_hi = (
                gl.minimum(tile_count, ((global_row_start + eff_wr) // 64).to(gl.int32))
                if window_right >= 0
                else tile_count
            )
            if window_left >= 0:
                k_lo0 = (
                    gl.minimum(key_len_i64, gl.maximum(0, global_row0 - eff_wl)).to(gl.int32)
                    - lane_tok
                )
                k_lo1 = (
                    gl.minimum(key_len_i64, gl.maximum(0, global_row0 + 8 - eff_wl)).to(gl.int32)
                    - lane_tok
                )
            if window_right >= 0:
                k_hi0 = gl.minimum(key_len_i64 - 1, global_row0 + eff_wr).to(gl.int32) - lane_tok
                k_hi1 = (
                    gl.minimum(key_len_i64 - 1, global_row0 + 8 + eff_wr).to(gl.int32) - lane_tok
                )
    return first_tile, tile_count, boundary_lo, boundary_hi, k_lo0, k_hi0, k_lo1, k_hi1


@gluon.jit
def store_epilogue(
    output_ptr,
    lse_ptr,
    sinks_ptr,
    accs,
    sm_state,
    query_rows,
    stride_ob,
    stride_oh,
    stride_om,
    stride_lb,
    stride_lh,
    stride_lm,
    stride_s,
    block_m: gl.constexpr,
    head_dim: gl.constexpr,
    window_mode: gl.constexpr,
    aligned_output: gl.constexpr,
    safe_softmax: gl.constexpr,
    store_lse: gl.constexpr,
    has_sink: gl.constexpr,
):
    """Normalize accumulators, fold optional sinks, and write output using fresh epilogue coords."""
    is_causal_mode: gl.constexpr = window_mode == "causal"
    out_dtype: gl.constexpr = output_ptr.dtype.element_ty
    is_bf16: gl.constexpr = out_dtype == gl.bfloat16
    run_max0, run_max1, run_bias0, run_bias1, denom0, denom1, _cd0, _cd1 = sm_state

    # Re-read %ctaid / %tid in the epilogue so output coords stay dead across the tile loop.
    tid_e = tid_i32(denom0.to(gl.int32, bitcast=True))
    m_warp = tid_e >> 5
    lane = tid_e & 31
    gid = lane >> 2
    tid4 = lane & 3
    pid0 = ctaid_i32(0)
    query_block = (gl.num_programs(0) - 1 - pid0) if is_causal_mode else pid0
    head = ctaid_i32(1)
    batch = ctaid_i32(2)

    row0 = (query_block * block_m + m_warp * 16 + gid).to(gl.int64)
    row1 = row0 + 8
    row0_ok = row0 < query_rows
    row1_ok = row1 < query_rows

    if safe_softmax or has_sink:
        has0 = run_max0 != -float("inf")
        has1 = run_max1 != -float("inf")
        safe_d0 = gl.where(has0 & (denom0 != 0.0), denom0, 1.0)
        safe_d1 = gl.where(has1 & (denom1 != 0.0), denom1, 1.0)
        inv_d0 = 1.0 / (safe_d0 * 255.0)
        inv_d1 = 1.0 / (safe_d1 * 255.0)
        if has_sink:
            lse_kv0 = (run_max0 + run_bias0) + gl.log2(safe_d0)
            lse_kv1 = (run_max1 + run_bias1) + gl.log2(safe_d1)
            sink_ln = gl.load(sinks_ptr + head.to(gl.int64) * stride_s).to(gl.float32)
            os0, lse0 = fold_attention_sink_log2(lse_kv0, has0, sink_ln)
            os1, lse1 = fold_attention_sink_log2(lse_kv1, has1, sink_ln)
            sc0, sc1 = os0 * inv_d0, os1 * inv_d1
        else:
            sc0 = gl.where(has0, inv_d0, 0.0)
            sc1 = gl.where(has1, inv_d1, 0.0)
            lse0 = gl.where(
                has0, ((run_max0 + run_bias0) + gl.log2(safe_d0)) * _GL_LN2, -float("inf")
            )
            lse1 = gl.where(
                has1, ((run_max1 + run_bias1) + gl.log2(safe_d1)) * _GL_LN2, -float("inf")
            )
        if store_lse:
            lse_bh = lse_ptr + batch.to(gl.int64) * stride_lb + head.to(gl.int64) * stride_lh
            is_rep = tid4 == 0
            stg_if(lse_bh + row0 * stride_lm, lse0, is_rep & row0_ok, True)
            stg_if(lse_bh + row1 * stride_lm, lse1, is_rep & row1_ok, True)
    else:
        sc0 = 1.0 / (gl.maximum(denom0, 1e-30) * 255.0)
        sc1 = 1.0 / (gl.maximum(denom1, 1e-30) * 255.0)

    out_bh = output_ptr + batch.to(gl.int64) * stride_ob + head.to(gl.int64) * stride_oh
    out_r0 = out_bh + row0 * stride_om
    out_r1 = out_bh + row1 * stride_om
    col_off = (tid4 * 2).to(gl.int64)
    n_kp: gl.constexpr = head_dim // 32
    for kp in gl.static_range(n_kp):
        acc_kp = accs[kp]
        for n8 in gl.static_range(4):
            v0 = acc_kp[n8 * 4 + 0] * sc0
            v1 = acc_kp[n8 * 4 + 1] * sc0
            v2 = acc_kp[n8 * 4 + 2] * sc1
            v3 = acc_kp[n8 * 4 + 3] * sc1
            base_col = kp * 32 + n8 * 8
            if aligned_output:
                stg_if(out_r0 + base_col + col_off, pack_2f32(v0, v1, is_bf16), row0_ok, False)
                stg_if(out_r1 + base_col + col_off, pack_2f32(v2, v3, is_bf16), row1_ok, False)
            else:
                gl.store(out_r0 + base_col + col_off + 0, v0.to(out_dtype), mask=row0_ok)
                gl.store(out_r0 + base_col + col_off + 1, v1.to(out_dtype), mask=row0_ok)
                gl.store(out_r1 + base_col + col_off + 0, v2.to(out_dtype), mask=row1_ok)
                gl.store(out_r1 + base_col + col_off + 1, v3.to(out_dtype), mask=row1_ok)
        if kp + 1 < n_kp:
            sched_barrier()


__all__ = [
    "compute_chunk_k_bias",
    "compute_window_bounds",
    "fold_value_mean_chunk",
    "run_dense_tile_step",
    "store_epilogue",
]
