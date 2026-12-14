"""Shared NVIDIA SM80+ Gluon device helpers for Trellis KV attention kernels."""

# Gluon JIT helpers use uppercase constexpr conventions, wide pointer signatures, and
# untyped Gluon tensor locals.
# ruff: noqa: N803, N806, PLR0915
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false, reportOptionalMemberAccess=false, reportUnboundVariable=false

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from .isa import (
    acc4_update_inplace,
    ctaid_i32,
    ldg_ca_u32,
    lds_v2_f32,
    lds_v2_u32,
    mma_m16n8k32_u8s8,
    pack_4f32_to_u8x4_rni,
    prmt_pack_4bytes,
    quad_max_f32,
    quad_sum_f32,
    sched_barrier,
    sts_u32,
    tid_i32,
)

_ID_SHARED = gl.constexpr(gl.SwizzledSharedLayout(1, 1, 1, [0]))


@gluon.jit
def _resolve_eff_max_pages(
    num_pages_ptr,
    b,
    max_pages,
    IS_SPARSE_BLK4: gl.constexpr,
    HAS_FROZEN_PAGE_CAP: gl.constexpr,
):
    """Clamp frozen logical page limit to ``num_pages[b]`` in sparse mode when capped."""
    return (
        gl.maximum(0, gl.minimum(gl.load(num_pages_ptr + b.to(gl.int64)).to(gl.int32), max_pages))
        if (IS_SPARSE_BLK4 and HAS_FROZEN_PAGE_CAP)
        else max_pages
    )


@gluon.jit
def _compute_sparse_window_bounds(
    b,
    q_idx,
    q_offsets_ptr,
    q_offset_scalar,
    window_left,
    window_right,
    HAS_SPARSE_WINDOW: gl.constexpr,
    HAS_Q_OFFSETS: gl.constexpr,
    HAS_WIN_LEFT: gl.constexpr,
    HAS_WIN_RIGHT: gl.constexpr,
):
    """Compute ``(blk_lo, rem_lo, blk_hi, rem_hi)`` int32 bounds for MODE 0 sparse windows."""
    zero32 = gl.zeros((), dtype=gl.int32)
    if not HAS_SPARSE_WINDOW:
        return zero32, zero32, zero32, zero32

    zero64 = gl.zeros((), dtype=gl.int64)
    q_off64 = (
        gl.load(q_offsets_ptr + b.to(gl.int64)).to(gl.int64)
        if HAS_Q_OFFSETS
        else (zero64 + q_offset_scalar)
    )
    q_pos64 = q_off64 + q_idx.to(gl.int64)
    max_blk64 = zero64 + 0x7FFFFFFF
    max_tok64 = (max_blk64 << 2) | 3

    if HAS_WIN_LEFT:
        wl64 = zero64 + window_left
        lo_all = q_pos64 <= 0
        k_lo64 = gl.where(lo_all, zero64, q_pos64 - wl64)
        lo_clamped = gl.maximum(zero64, k_lo64)
        lo_oob = k_lo64 > max_tok64
        sp_blk_lo = gl.where(lo_oob, max_blk64, lo_clamped >> 2).to(gl.int32)
        sp_rem_lo = gl.where(lo_oob, zero64 + 4, lo_clamped & 3).to(gl.int32)
    else:
        sp_blk_lo = zero32
        sp_rem_lo = zero32

    if HAS_WIN_RIGHT:
        wr64 = zero64 + window_right
        hi_above_max = q_pos64 > max_tok64
        headroom = gl.where(hi_above_max, zero64, max_tok64 - q_pos64)
        hi_all = hi_above_max | (wr64 >= headroom)
        k_hi64 = gl.where(hi_all, max_tok64, q_pos64 + wr64)
        hi_neg = k_hi64 < 0
        hi_clamped = gl.maximum(zero64, k_hi64)
        sp_blk_hi = gl.where(hi_neg, zero64 - 1, hi_clamped >> 2).to(gl.int32)
        sp_rem_hi = gl.where(hi_neg, zero64 - 1, hi_clamped & 3).to(gl.int32)
    else:
        sp_blk_hi = zero32
        sp_rem_hi = zero32

    return sp_blk_lo, sp_rem_lo, sp_blk_hi, sp_rem_hi


@gluon.jit
def _resolve_tok8(
    tile_idx,
    tok_in_tile,
    active_items,
    num_pool_pages,
    max_pages,
    pt_row,
    pt_sp,
    bt_row,
    sp_blk_lo,
    sp_rem_lo,
    sp_blk_hi,
    sp_rem_hi,
    TILE_TOK: gl.constexpr,
    TILE_BLKS4: gl.constexpr,
    PAGE_TOK: gl.constexpr,
    BLKS4_PER_PAGE: gl.constexpr,
    IS_SPARSE_BLK4: gl.constexpr,
    HAS_PAGE_TABLE: gl.constexpr,
    HAS_SPARSE_WINDOW: gl.constexpr = False,
    HAS_WIN_LEFT: gl.constexpr = False,
    HAS_WIN_RIGHT: gl.constexpr = False,
):
    """Resolve compact int32 ``(page_id, tok_in_page, tok_valid)`` for one token per ``gid``."""
    LOG2_PT: gl.constexpr = (
        2 if PAGE_TOK == 4 else (4 if PAGE_TOK == 16 else (5 if PAGE_TOK == 32 else 6))
    )
    LOG2_B4: gl.constexpr = LOG2_PT - 2
    if IS_SPARSE_BLK4:
        blk4_slot = tile_idx * TILE_BLKS4 + (tok_in_tile >> 2)
        in_blks = blk4_slot < active_items
        raw_blk4 = gl.load(
            bt_row + gl.where(in_blks, blk4_slot, 0).to(gl.int64), mask=in_blks, other=-1
        ).to(gl.int32)
        blk_ok = in_blks & (raw_blk4 >= 0)
        blk_nn = gl.where(blk_ok, raw_blk4, 0)
        tok_in_blk4 = tok_in_tile & 3
        if HAS_SPARSE_WINDOW:
            if HAS_WIN_LEFT:
                blk_ok = blk_ok & (
                    (blk_nn > sp_blk_lo) | ((blk_nn == sp_blk_lo) & (tok_in_blk4 >= sp_rem_lo))
                )
            if HAS_WIN_RIGHT:
                blk_ok = blk_ok & (
                    (blk_nn < sp_blk_hi) | ((blk_nn == sp_blk_hi) & (tok_in_blk4 <= sp_rem_hi))
                )
        logical_p = blk_nn if LOG2_B4 == 0 else (blk_nn >> LOG2_B4)
        if HAS_PAGE_TABLE:
            lp_ok = blk_ok & (logical_p < max_pages)
            raw_page = gl.load(
                pt_row + gl.where(lp_ok, logical_p, 0).to(gl.int64) * pt_sp,
                mask=lp_ok,
                other=-1,
            ).to(gl.int32)
            tok_valid = lp_ok & (raw_page >= 0) & (raw_page < num_pool_pages)
        else:
            raw_page = logical_p
            tok_valid = blk_ok & (raw_page < max_pages)
        page_id = gl.where(tok_valid, raw_page, 0)
        tok_in_page = gl.where(
            tok_valid,
            tok_in_blk4
            if BLKS4_PER_PAGE == 1
            else (((blk_nn & (BLKS4_PER_PAGE - 1)) << 2) | tok_in_blk4),
            0,
        )
    else:
        tok_abs = tile_idx * TILE_TOK + tok_in_tile
        in_seq = tok_abs < active_items
        logical_p = gl.where(in_seq, tok_abs >> LOG2_PT, 0)
        if HAS_PAGE_TABLE:
            raw_page = gl.load(pt_row + logical_p.to(gl.int64) * pt_sp, mask=in_seq, other=-1).to(
                gl.int32
            )
            tok_valid = in_seq & (raw_page >= 0) & (raw_page < num_pool_pages)
            page_id = gl.where(tok_valid, raw_page, 0)
        else:
            tok_valid = in_seq & (logical_p < num_pool_pages)
            page_id = gl.where(tok_valid, logical_p, 0)
        tok_in_page = gl.where(tok_valid, tok_abs & (PAGE_TOK - 1), 0)
    return page_id, tok_in_page, tok_valid


@gluon.jit
def _compute_tile_window_bounds(
    b,
    q_idx,
    m_block,
    split_id,
    q_row0,
    q_row1,
    zero_i32,
    num_pages_ptr,
    num_blocks_ptr,
    tail_len_ptr,
    nb_sb,
    nb_sq,
    seq_q,
    max_pages,
    max_blocks,
    tail_cap,
    window_left,
    window_right,
    split_k,
    GQA: gl.constexpr,
    PACK_GQA: gl.constexpr,
    IS_SPARSE_BLK4: gl.constexpr,
    SPARSE_PER_QUERY: gl.constexpr,
    HAS_WINDOW: gl.constexpr,
    HAS_WIN_LEFT: gl.constexpr,
    HAS_WIN_RIGHT: gl.constexpr,
    HAS_TAIL_LEN: gl.constexpr,
    BLOCK_M: gl.constexpr,
    TILE_TOK: gl.constexpr,
    TILE_BLKS4: gl.constexpr,
    PAGE_TOK: gl.constexpr,
):
    """Compute Split-KV tile bounds ``[t_start, t_end)`` and per-row sliding window limits."""
    if IS_SPARSE_BLK4:
        nb_off = b.to(gl.int64) * nb_sb + (q_idx.to(gl.int64) * nb_sq if SPARSE_PER_QUERY else 0)
        active_items = gl.maximum(
            0, gl.minimum(gl.load(num_blocks_ptr + nb_off).to(gl.int32), max_blocks)
        )
        total_tiles = (active_items + TILE_BLKS4 - 1) // TILE_BLKS4
    else:
        active_pages = gl.maximum(0, gl.minimum(gl.load(num_pages_ptr + b).to(gl.int32), max_pages))
        active_items = active_pages * PAGE_TOK
        total_tiles = (active_items + TILE_TOK - 1) // TILE_TOK

    if HAS_WINDOW:
        active_tail = (
            gl.maximum(0, gl.minimum(gl.load(tail_len_ptr + b).to(gl.int32), tail_cap)).to(gl.int64)
            if HAS_TAIL_LEN
            else gl.zeros((), dtype=gl.int64)
        )
        zero64 = gl.zeros((), dtype=gl.int64)
        frozen_tokens = active_items.to(gl.int64)
        total_kv = frozen_tokens + active_tail
        seq_q64 = zero64 + seq_q
        eff_wl = gl.minimum(zero64 + window_left, total_kv)
        eff_wr = gl.minimum(zero64 + window_right, total_kv + seq_q64)
        global_query_start = total_kv - seq_q64
        m_block64 = m_block.to(gl.int64)
        q_row0_64 = q_row0.to(gl.int64)
        q_row1_64 = q_row1.to(gl.int64)

        if PACK_GQA:
            q_tile_first = m_block64 * BLOCK_M
            q_tile_last = gl.minimum(q_tile_first + BLOCK_M, GQA * seq_q64) - 1
            same_head = (q_tile_first // seq_q64) == (q_tile_last // seq_q64)
            q_idx_min = gl.where(same_head, q_tile_first % seq_q64, 0)
            q_idx_max = gl.where(same_head, q_tile_last % seq_q64, seq_q64 - 1)
            q_idx_row0 = q_row0_64 % seq_q64
            q_idx_row1 = q_row1_64 % seq_q64
        else:
            q_idx_min = m_block64 * BLOCK_M
            q_idx_max = gl.minimum(q_idx_min + BLOCK_M, seq_q64) - 1
            q_idx_row0 = q_row0_64
            q_idx_row1 = q_row1_64

        k_min = gl.maximum(0, global_query_start + q_idx_min - eff_wl) if HAS_WIN_LEFT else zero64
        k_max_excl = (
            gl.minimum(frozen_tokens, gl.maximum(0, global_query_start + q_idx_max + eff_wr + 1))
            if HAS_WIN_RIGHT
            else frozen_tokens
        )
        vis_t_start = gl.minimum(total_tiles.to(gl.int64), k_min // TILE_TOK).to(gl.int32)
        vis_t_end = gl.maximum(
            vis_t_start,
            gl.minimum(total_tiles.to(gl.int64), (k_max_excl + TILE_TOK - 1) // TILE_TOK).to(
                gl.int32
            ),
        )
        vis_tiles = vis_t_end - vis_t_start
        tiles_per_split = (vis_tiles + split_k - 1) // split_k
        t_start = gl.minimum(vis_t_end, vis_t_start + split_id * tiles_per_split)
        t_end = gl.minimum(vis_t_end, t_start + tiles_per_split)

        q_pos0 = global_query_start + q_idx_row0
        q_pos1 = global_query_start + q_idx_row1
        k_lo0 = (
            gl.maximum(0, gl.minimum(frozen_tokens, q_pos0 - eff_wl)).to(gl.int32)
            if HAS_WIN_LEFT
            else zero_i32
        )
        k_lo1 = (
            gl.maximum(0, gl.minimum(frozen_tokens, q_pos1 - eff_wl)).to(gl.int32)
            if HAS_WIN_LEFT
            else zero_i32
        )
        k_hi0 = (
            gl.maximum(-1, gl.minimum(frozen_tokens, q_pos0 + eff_wr)).to(gl.int32)
            if HAS_WIN_RIGHT
            else zero_i32
        )
        k_hi1 = (
            gl.maximum(-1, gl.minimum(frozen_tokens, q_pos1 + eff_wr)).to(gl.int32)
            if HAS_WIN_RIGHT
            else zero_i32
        )
    else:
        tiles_per_split = (total_tiles + split_k - 1) // split_k
        t_start = split_id * tiles_per_split
        t_end = gl.minimum(t_start + tiles_per_split, total_tiles)
        k_lo0 = zero_i32
        k_lo1 = zero_i32
        k_hi0 = zero_i32
        k_hi1 = zero_i32

    return active_items, t_start, t_end, k_lo0, k_lo1, k_hi0, k_hi1


@gluon.jit
def _load_q_chunk(q_base_ptr, kp: gl.constexpr, HEAD_DIM: gl.constexpr):
    """Load one 16x32 INT8 Q fragment ``(a0, a1, a2, a3)`` from a single per-lane base pointer."""
    ROW8_BYTES: gl.constexpr = 8 * HEAD_DIM
    KP_BYTES: gl.constexpr = kp * 32
    a0 = ldg_ca_u32(q_base_ptr, KP_BYTES)
    a1 = ldg_ca_u32(q_base_ptr, ROW8_BYTES + KP_BYTES)
    a2 = ldg_ca_u32(q_base_ptr, KP_BYTES + 16)
    a3 = ldg_ca_u32(q_base_ptr, ROW8_BYTES + KP_BYTES + 16)
    return a0, a1, a2, a3


@gluon.jit
def _store_swizzled_tok8(smem_base, tok_local, tid4, b0, b1, off_bytes: gl.constexpr = 0):
    """Bank-conflict-free XOR-swizzled store of 8 tokens x 32 int8 weights into SMEM."""
    t_xor = tok_local & 7
    row_base = smem_base + tok_local * 32
    sts_u32(row_base + (tid4 ^ t_xor) * 4, b0, off_bytes)
    sts_u32(row_base + ((4 + tid4) ^ t_xor) * 4, b1, off_bytes)


@gluon.jit
def _load_v_transposed_pair(
    v_base, gid, tid4, sel_pair, c_pair: gl.constexpr, kp: gl.constexpr = 0
):
    """Zero-bank-conflict ``v2.u32`` + ``prmt`` transposed read of 32 tokens x 16 V dims."""
    KP_OFF: gl.constexpr = kp * 1024
    c_even = c_pair * 4 + (gid >> 2) * 2
    t0 = tid4 * 2
    v_rd = v_base + (t0 * 8 + (c_even ^ t0)) * 4
    a0, b0 = lds_v2_u32(v_rd, KP_OFF + 0)
    b1, a1 = lds_v2_u32(v_rd, KP_OFF + 32)
    a2, b2 = lds_v2_u32(v_rd, KP_OFF + 256)
    b3, a3 = lds_v2_u32(v_rd, KP_OFF + 288)
    ba0 = prmt_pack_4bytes(a0, a1, a2, a3, sel_pair)
    bb0 = prmt_pack_4bytes(b0, b1, b2, b3, sel_pair)
    a4, b4 = lds_v2_u32(v_rd, KP_OFF + 512)
    b5, a5 = lds_v2_u32(v_rd, KP_OFF + 544)
    a6, b6 = lds_v2_u32(v_rd, KP_OFF + 768)
    b7, a7 = lds_v2_u32(v_rd, KP_OFF + 800)
    ba1 = prmt_pack_4bytes(a4, a5, a6, a7, sel_pair)
    bb1 = prmt_pack_4bytes(b4, b5, b6, b7, sel_pair)
    return ba0, ba1, bb0, bb1


@gluon.jit
def _scale_mask_qk4(
    qk,
    q_scale0,
    q_scale1,
    ks_e,
    ks_o,
    vb_e,
    vb_o,
    tok_even,
    rel_lo0,
    rel_hi0,
    rel_lo1,
    rel_hi1,
    HAS_WINDOW: gl.constexpr,
    HAS_LEFT: gl.constexpr,
    HAS_RIGHT: gl.constexpr,
):
    """Scale one ``m16n8k32`` QK output ``(d0, d1, d2, d3)`` and apply optional window mask."""
    s0 = gl.fma(qk[0].to(gl.float32) * q_scale0, ks_e, vb_e)
    s1 = gl.fma(qk[1].to(gl.float32) * q_scale0, ks_o, vb_o)
    s2 = gl.fma(qk[2].to(gl.float32) * q_scale1, ks_e, vb_e)
    s3 = gl.fma(qk[3].to(gl.float32) * q_scale1, ks_o, vb_o)
    if HAS_WINDOW:
        neg_inf = -float("inf")
        tok_odd = tok_even + 1
        if HAS_LEFT and HAS_RIGHT:
            s0 = gl.where((tok_even >= rel_lo0) & (tok_even <= rel_hi0), s0, neg_inf)
            s1 = gl.where((tok_odd >= rel_lo0) & (tok_odd <= rel_hi0), s1, neg_inf)
            s2 = gl.where((tok_even >= rel_lo1) & (tok_even <= rel_hi1), s2, neg_inf)
            s3 = gl.where((tok_odd >= rel_lo1) & (tok_odd <= rel_hi1), s3, neg_inf)
        elif HAS_LEFT:
            s0 = gl.where(tok_even >= rel_lo0, s0, neg_inf)
            s1 = gl.where(tok_odd >= rel_lo0, s1, neg_inf)
            s2 = gl.where(tok_even >= rel_lo1, s2, neg_inf)
            s3 = gl.where(tok_odd >= rel_lo1, s3, neg_inf)
        elif HAS_RIGHT:
            s0 = gl.where(tok_even <= rel_hi0, s0, neg_inf)
            s1 = gl.where(tok_odd <= rel_hi0, s1, neg_inf)
            s2 = gl.where(tok_even <= rel_hi1, s2, neg_inf)
            s3 = gl.where(tok_odd <= rel_hi1, s3, neg_inf)
    return s0, s1, s2, s3


@gluon.jit
def _online_softmax_row(running_max, m_loc):
    """NaN-safe online softmax update across the 4 lanes sharing a query row."""
    tile_max = quad_max_f32(m_loc)
    tile_has_valid = tile_max > -float("inf")
    m_new = gl.maximum(running_max, tile_max)
    has_m = m_new > -float("inf")
    safe_m_new = gl.where(has_m, m_new, 0.0)
    old_w = gl.where(has_m & (running_max > -float("inf")), gl.exp2(running_max - safe_m_new), 0.0)
    cur_w = gl.where(tile_has_valid, gl.exp2(tile_max - safe_m_new), 0.0)
    safe_tile_max = gl.where(tile_has_valid, tile_max, 0.0)
    return m_new, old_w, cur_w, safe_tile_max


@gluon.jit
def _exp_sum_pack_4(s0, s1, s2, s3, neg_tile_max, vs0_sc, vs1_sc, vs2_sc, vs3_sc):
    """Compute branchless ``exp2(s - tile_max)``, partial sum, and packed UINT8 probabilities.

    Masked entries carry ``-inf`` while ``neg_tile_max`` is always finite, so hardware
    ``ex2.approx.f32(-inf) == +0.0`` produces exact zero without per-element comparisons.
    """
    p0 = gl.exp2(s0 + neg_tile_max)
    p1 = gl.exp2(s1 + neg_tile_max)
    p2 = gl.exp2(s2 + neg_tile_max)
    p3 = gl.exp2(s3 + neg_tile_max)
    s_sum = (p0 + p1) + (p2 + p3)
    packed = pack_4f32_to_u8x4_rni(p0 * vs0_sc, p1 * vs1_sc, p2 * vs2_sc, p3 * vs3_sc)
    return packed, s_sum


@gluon.jit
def _pack_softmax_subtile(
    s0, s1, s2, s3, neg_m0, neg_m1, vs_rd, inv_v_max, VS_OFF: gl.constexpr = 0
):
    """Pack one 32-token subtile of softmax scores into four ``u32`` UINT8 MMA A-operands."""
    vs0_e, vs0_o = lds_v2_f32(vs_rd, VS_OFF + 0)
    vs1_e, vs1_o = lds_v2_f32(vs_rd, VS_OFF + 32)
    vs0_e, vs0_o = vs0_e * inv_v_max, vs0_o * inv_v_max
    vs1_e, vs1_o = vs1_e * inv_v_max, vs1_o * inv_v_max
    p_a0, sum0a = _exp_sum_pack_4(s0[0], s0[1], s1[0], s1[1], neg_m0, vs0_e, vs0_o, vs1_e, vs1_o)
    p_a1, sum1a = _exp_sum_pack_4(s0[2], s0[3], s1[2], s1[3], neg_m1, vs0_e, vs0_o, vs1_e, vs1_o)
    vs2_e, vs2_o = lds_v2_f32(vs_rd, VS_OFF + 64)
    vs3_e, vs3_o = lds_v2_f32(vs_rd, VS_OFF + 96)
    vs2_e, vs2_o = vs2_e * inv_v_max, vs2_o * inv_v_max
    vs3_e, vs3_o = vs3_e * inv_v_max, vs3_o * inv_v_max
    p_a2, sum0b = _exp_sum_pack_4(s2[0], s2[1], s3[0], s3[1], neg_m0, vs2_e, vs2_o, vs3_e, vs3_o)
    p_a3, sum1b = _exp_sum_pack_4(s2[2], s2[3], s3[2], s3[3], neg_m1, vs2_e, vs2_o, vs3_e, vs3_o)
    return p_a0, p_a1, p_a2, p_a3, sum0a + sum0b, sum1a + sum1b


@gluon.jit
def _softmax_pack_tile(
    s0,
    s1,
    s2,
    s3,
    running_max0,
    running_max1,
    vs_rd,
    v_tmax,
    VS_OFF: gl.constexpr = 0,
):
    """Run online softmax max update + packed UINT8 probability encoding for one 32-tok tile."""
    m_loc0 = gl.maximum(
        gl.maximum(gl.maximum(s0[0], s0[1]), gl.maximum(s1[0], s1[1])),
        gl.maximum(gl.maximum(s2[0], s2[1]), gl.maximum(s3[0], s3[1])),
    )
    m_loc1 = gl.maximum(
        gl.maximum(gl.maximum(s0[2], s0[3]), gl.maximum(s1[2], s1[3])),
        gl.maximum(gl.maximum(s2[2], s2[3]), gl.maximum(s3[2], s3[3])),
    )
    running_max0, old_w0, cur_w0, safe_m0 = _online_softmax_row(running_max0, m_loc0)
    running_max1, old_w1, cur_w1, safe_m1 = _online_softmax_row(running_max1, m_loc1)

    inv_v_max = gl.where(v_tmax > 0.0, 255.0 / gl.maximum(v_tmax, 1e-30), 0.0)
    v_ts = v_tmax * (1.0 / 255.0)
    p_a0, p_a1, p_a2, p_a3, sum0, sum1 = _pack_softmax_subtile(
        s0, s1, s2, s3, -safe_m0, -safe_m1, vs_rd, inv_v_max, VS_OFF
    )
    return (
        running_max0,
        running_max1,
        old_w0,
        old_w1,
        cur_w0,
        cur_w1,
        v_ts,
        p_a0,
        p_a1,
        p_a2,
        p_a3,
        sum0,
        sum1,
    )


@gluon.jit
def _pv_update_kpair(
    acc_kp,
    p_a0,
    p_a1,
    p_a2,
    p_a3,
    v_base,
    gid,
    tid4,
    sel_pair,
    old_w0,
    old_w1,
    pv_sc0,
    pv_sc1,
    zero_i32,
    kp: gl.constexpr = 0,
):
    """Run 4 ``u8*s8`` MMAs over one 32-token x 32-dim V chunk and update 16 FP32 accumulators."""
    ba0, ba1, bb0, bb1 = _load_v_transposed_pair(v_base, gid, tid4, sel_pair, 0, kp)
    pva0 = mma_m16n8k32_u8s8(
        p_a0, p_a1, p_a2, p_a3, ba0, ba1, zero_i32, zero_i32, zero_i32, zero_i32
    )
    na0, na1, na2, na3 = acc4_update_inplace(
        acc_kp[0], acc_kp[1], acc_kp[2], acc_kp[3],
        pva0[0], pva0[1], pva0[2], pva0[3], old_w0, old_w1, pv_sc0, pv_sc1,
    )  # fmt: skip
    pvb0 = mma_m16n8k32_u8s8(
        p_a0, p_a1, p_a2, p_a3, bb0, bb1, zero_i32, zero_i32, zero_i32, zero_i32
    )
    nb0, nb1, nb2, nb3 = acc4_update_inplace(
        acc_kp[4], acc_kp[5], acc_kp[6], acc_kp[7],
        pvb0[0], pvb0[1], pvb0[2], pvb0[3], old_w0, old_w1, pv_sc0, pv_sc1,
    )  # fmt: skip
    sched_barrier()

    ba2, ba3, bb2, bb3 = _load_v_transposed_pair(v_base, gid, tid4, sel_pair, 1, kp)
    pva1 = mma_m16n8k32_u8s8(
        p_a0, p_a1, p_a2, p_a3, ba2, ba3, zero_i32, zero_i32, zero_i32, zero_i32
    )
    nc0, nc1, nc2, nc3 = acc4_update_inplace(
        acc_kp[8], acc_kp[9], acc_kp[10], acc_kp[11],
        pva1[0], pva1[1], pva1[2], pva1[3], old_w0, old_w1, pv_sc0, pv_sc1,
    )  # fmt: skip
    pvb1 = mma_m16n8k32_u8s8(
        p_a0, p_a1, p_a2, p_a3, bb2, bb3, zero_i32, zero_i32, zero_i32, zero_i32
    )
    nd0, nd1, nd2, nd3 = acc4_update_inplace(
        acc_kp[12], acc_kp[13], acc_kp[14], acc_kp[15],
        pvb1[0], pvb1[1], pvb1[2], pvb1[3], old_w0, old_w1, pv_sc0, pv_sc1,
    )  # fmt: skip
    sched_barrier()
    return (na0, na1, na2, na3, nb0, nb1, nb2, nb3, nc0, nc1, nc2, nc3, nd0, nd1, nd2, nd3)


@gluon.jit
def _pv_update_128d(
    acc0,
    acc1,
    acc2,
    acc3,
    p_a0,
    p_a1,
    p_a2,
    p_a3,
    v_base,
    gid,
    tid4,
    sel_pair,
    old_w0,
    old_w1,
    pv_sc0,
    pv_sc1,
    zero_i32,
):
    """Update all 4 kpairs (128 dims = 64 FP32 accumulators) for one 32-token V tile."""
    acc0 = _pv_update_kpair(
        acc0, p_a0, p_a1, p_a2, p_a3, v_base, gid, tid4, sel_pair,
        old_w0, old_w1, pv_sc0, pv_sc1, zero_i32, 0,
    )  # fmt: skip
    acc1 = _pv_update_kpair(
        acc1, p_a0, p_a1, p_a2, p_a3, v_base, gid, tid4, sel_pair,
        old_w0, old_w1, pv_sc0, pv_sc1, zero_i32, 1,
    )  # fmt: skip
    acc2 = _pv_update_kpair(
        acc2, p_a0, p_a1, p_a2, p_a3, v_base, gid, tid4, sel_pair,
        old_w0, old_w1, pv_sc0, pv_sc1, zero_i32, 2,
    )  # fmt: skip
    acc3 = _pv_update_kpair(
        acc3, p_a0, p_a1, p_a2, p_a3, v_base, gid, tid4, sel_pair,
        old_w0, old_w1, pv_sc0, pv_sc1, zero_i32, 3,
    )  # fmt: skip
    return acc0, acc1, acc2, acc3


@gluon.jit
def _store_qk4_smem(base_addr, qk, off_bytes: gl.constexpr):
    """Store one subgroup's 4 INT32 QK fragments striped by lane (zero bank conflicts)."""
    sts_u32(base_addr, qk[0].to(gl.uint32), off_bytes + 0)
    sts_u32(base_addr, qk[1].to(gl.uint32), off_bytes + 128)
    sts_u32(base_addr, qk[2].to(gl.uint32), off_bytes + 256)
    sts_u32(base_addr, qk[3].to(gl.uint32), off_bytes + 384)


@gluon.jit
def _store_acc_kpair_direct(
    out_rot_ptr,
    out_row0,
    out_row1,
    acc_kp,
    inv0,
    inv1,
    d_off_a,
    kp: gl.constexpr,
    MASK_GQA: gl.constexpr = False,
    m0=None,
    m1=None,
    CONTIGUOUS_D: gl.constexpr = False,
):
    """Store normalized 32-dim accumulator slice directly to global ``out_rot``."""
    base_d = kp * 32 + d_off_a
    C1: gl.constexpr = 8 if CONTIGUOUS_D else 4
    C2: gl.constexpr = 16
    C3: gl.constexpr = 24 if CONTIGUOUS_D else 20
    if MASK_GQA:
        gl.store(out_rot_ptr + out_row0 + base_d + 0, acc_kp[0] * inv0, mask=m0)
        gl.store(out_rot_ptr + out_row0 + base_d + 1, acc_kp[1] * inv0, mask=m0)
        gl.store(out_rot_ptr + out_row1 + base_d + 0, acc_kp[2] * inv1, mask=m1)
        gl.store(out_rot_ptr + out_row1 + base_d + 1, acc_kp[3] * inv1, mask=m1)
        gl.store(out_rot_ptr + out_row0 + base_d + C1, acc_kp[4] * inv0, mask=m0)
        gl.store(out_rot_ptr + out_row0 + base_d + (C1 + 1), acc_kp[5] * inv0, mask=m0)
        gl.store(out_rot_ptr + out_row1 + base_d + C1, acc_kp[6] * inv1, mask=m1)
        gl.store(out_rot_ptr + out_row1 + base_d + (C1 + 1), acc_kp[7] * inv1, mask=m1)
        gl.store(out_rot_ptr + out_row0 + base_d + C2, acc_kp[8] * inv0, mask=m0)
        gl.store(out_rot_ptr + out_row0 + base_d + (C2 + 1), acc_kp[9] * inv0, mask=m0)
        gl.store(out_rot_ptr + out_row1 + base_d + C2, acc_kp[10] * inv1, mask=m1)
        gl.store(out_rot_ptr + out_row1 + base_d + (C2 + 1), acc_kp[11] * inv1, mask=m1)
        gl.store(out_rot_ptr + out_row0 + base_d + C3, acc_kp[12] * inv0, mask=m0)
        gl.store(out_rot_ptr + out_row0 + base_d + (C3 + 1), acc_kp[13] * inv0, mask=m0)
        gl.store(out_rot_ptr + out_row1 + base_d + C3, acc_kp[14] * inv1, mask=m1)
        gl.store(out_rot_ptr + out_row1 + base_d + (C3 + 1), acc_kp[15] * inv1, mask=m1)
    else:
        gl.store(out_rot_ptr + out_row0 + base_d + 0, acc_kp[0] * inv0)
        gl.store(out_rot_ptr + out_row0 + base_d + 1, acc_kp[1] * inv0)
        gl.store(out_rot_ptr + out_row1 + base_d + 0, acc_kp[2] * inv1)
        gl.store(out_rot_ptr + out_row1 + base_d + 1, acc_kp[3] * inv1)
        gl.store(out_rot_ptr + out_row0 + base_d + C1, acc_kp[4] * inv0)
        gl.store(out_rot_ptr + out_row0 + base_d + (C1 + 1), acc_kp[5] * inv0)
        gl.store(out_rot_ptr + out_row1 + base_d + C1, acc_kp[6] * inv1)
        gl.store(out_rot_ptr + out_row1 + base_d + (C1 + 1), acc_kp[7] * inv1)
        gl.store(out_rot_ptr + out_row0 + base_d + C2, acc_kp[8] * inv0)
        gl.store(out_rot_ptr + out_row0 + base_d + (C2 + 1), acc_kp[9] * inv0)
        gl.store(out_rot_ptr + out_row1 + base_d + C2, acc_kp[10] * inv1)
        gl.store(out_rot_ptr + out_row1 + base_d + (C2 + 1), acc_kp[11] * inv1)
        gl.store(out_rot_ptr + out_row0 + base_d + C3, acc_kp[12] * inv0)
        gl.store(out_rot_ptr + out_row0 + base_d + (C3 + 1), acc_kp[13] * inv0)
        gl.store(out_rot_ptr + out_row1 + base_d + C3, acc_kp[14] * inv1)
        gl.store(out_rot_ptr + out_row1 + base_d + (C3 + 1), acc_kp[15] * inv1)


@gluon.jit
def _epilogue_coords(
    split_k,
    M_pad,
    BLOCK_M: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    THREADS: gl.constexpr,
    SPLIT_D: gl.constexpr,
    IS_M1: gl.constexpr,
    layout: gl.constexpr,
    IS_FALLBACK_M0: gl.constexpr = False,
    SPARSE_GROUP_Q: gl.constexpr = 1,
    FALLBACK_M_PAD: gl.constexpr = 1,
    GQA: gl.constexpr = 1,
    CONTIGUOUS_D: gl.constexpr = False,
    COMPACT_MULTI_BLK: gl.constexpr = False,
    M_BLOCKS_PER_Q: gl.constexpr = 1,
    REAL_BLOCK_M: gl.constexpr = 16,
):
    """Recompute CTA/thread epilogue coordinates via non-CSE'd reads to cut loop live ranges."""
    m_block_e = ctaid_i32(0).to(gl.int64)
    bh_eff_e = ctaid_i32(1).to(gl.int64)
    split_id_e = ctaid_i32(2).to(gl.int64)
    tid_e = tid_i32(gl.zeros([THREADS], gl.int32, layout))
    warp_id_e = tid_e >> 5
    lane_e = tid_e & 31
    gid_e = lane_e >> 2
    tid4_e = lane_e & 3
    if IS_M1:
        d_half_e = (warp_id_e >> 2) if SPLIT_D else gl.zeros([THREADS], gl.int32, layout)
        m_warp_e = (warp_id_e & 3) if SPLIT_D else warp_id_e
        q_row0_e = m_block_e * BLOCK_M + m_warp_e.to(gl.int64) * 16 + gid_e.to(gl.int64)
    else:
        d_half_e = warp_id_e if SPLIT_D else gl.zeros([THREADS], gl.int32, layout)
        if IS_FALLBACK_M0:
            m_row_e = (m_block_e // SPARSE_GROUP_Q) * FALLBACK_M_PAD + (
                m_block_e % SPARSE_GROUP_Q
            ) * GQA
            q_row0_e = m_row_e + gid_e.to(gl.int64)
        elif COMPACT_MULTI_BLK:
            m_row_e = (m_block_e // M_BLOCKS_PER_Q) * GQA + (
                m_block_e % M_BLOCKS_PER_Q
            ) * REAL_BLOCK_M
            q_row0_e = m_row_e + gid_e.to(gl.int64)
        else:
            q_row0_e = m_block_e * BLOCK_M + gid_e.to(gl.int64)
    d_off_a = (tid4_e * 2) if CONTIGUOUS_D else ((tid4_e >> 1) * 8 + (tid4_e & 1) * 2)
    q_row1_e = q_row0_e + 8
    split_base = (bh_eff_e * split_k + split_id_e) * M_pad
    d_col_base = (d_half_e.to(gl.int64) * 128) if SPLIT_D else 0
    out_row0 = (split_base + q_row0_e) * HEAD_DIM + d_col_base
    out_row1 = (split_base + q_row1_e) * HEAD_DIM + d_col_base
    lse_row0 = split_base + q_row0_e
    lse_row1 = split_base + q_row1_e
    return (
        m_block_e,
        warp_id_e,
        lane_e,
        gid_e,
        tid4_e,
        d_half_e,
        d_off_a,
        split_base,
        out_row0,
        out_row1,
        lse_row0,
        lse_row1,
    )


@gluon.jit
def _store_direct_epilogue(
    out_rot_ptr,
    lse_ptr,
    out_row0,
    out_row1,
    lse_row0,
    lse_row1,
    acc0,
    acc1,
    acc2,
    acc3,
    running_max0,
    running_max1,
    running_denom0,
    running_denom1,
    d_half_e,
    tid4_e,
    d_off_a,
    SPLIT_D: gl.constexpr,
    MASK_GQA: gl.constexpr = False,
    GQA=1,
    gid_e=None,
    CONTIGUOUS_D: gl.constexpr = False,
    accs_hi=None,
    FULL_D256: gl.constexpr = False,
):
    """Normalize and store per-warp 128-dim (or full 256-dim) accumulators and base-2 LSE."""
    has0 = running_denom0 > 0.0
    has1 = running_denom1 > 0.0
    inv0 = gl.where(has0, 1.0 / gl.maximum(running_denom0, 1e-30), 0.0)
    inv1 = gl.where(has1, 1.0 / gl.maximum(running_denom1, 1e-30), 0.0)
    lse0 = gl.where(has0, running_max0 + gl.log2(gl.maximum(running_denom0, 1e-30)), -float("inf"))
    lse1 = gl.where(has1, running_max1 + gl.log2(gl.maximum(running_denom1, 1e-30)), -float("inf"))
    m0 = (gid_e < GQA) if (MASK_GQA and gid_e is not None) else None
    m1 = ((gid_e + 8) < GQA) if (MASK_GQA and gid_e is not None) else None
    accs_lo = (acc0, acc1, acc2, acc3)
    for kp in gl.static_range(4):
        _store_acc_kpair_direct(
            out_rot_ptr, out_row0, out_row1, accs_lo[kp], inv0, inv1, d_off_a, kp,
            MASK_GQA, m0, m1, CONTIGUOUS_D,
        )  # fmt: skip
    if FULL_D256 and accs_hi is not None:
        for kp in gl.static_range(4):
            _store_acc_kpair_direct(
                out_rot_ptr, out_row0 + 128, out_row1 + 128, accs_hi[kp], inv0, inv1, d_off_a, kp,
                MASK_GQA, m0, m1, CONTIGUOUS_D,
            )  # fmt: skip
    lse_mask = ((d_half_e == 0) & (tid4_e == 0)) if SPLIT_D else (tid4_e == 0)
    gl.store(lse_ptr + lse_row0, lse0, mask=(lse_mask & m0) if MASK_GQA else lse_mask)
    gl.store(lse_ptr + lse_row1, lse1, mask=(lse_mask & m1) if MASK_GQA else lse_mask)


@gluon.jit
def _update_running_denom(
    running_denom0, running_denom1, old_w0, old_w1, sum0, sum1, cur_w0, cur_w1
):
    """Accumulate quad-reduced softmax probabilities into running denominators."""
    return (
        gl.fma(running_denom0, old_w0, quad_sum_f32(sum0) * cur_w0),
        gl.fma(running_denom1, old_w1, quad_sum_f32(sum1) * cur_w1),
    )


__all__ = [
    "_ID_SHARED",
    "_compute_sparse_window_bounds",
    "_compute_tile_window_bounds",
    "_epilogue_coords",
    "_load_q_chunk",
    "_online_softmax_row",
    "_pack_softmax_subtile",
    "_pv_update_128d",
    "_resolve_eff_max_pages",
    "_resolve_tok8",
    "_scale_mask_qk4",
    "_softmax_pack_tile",
    "_store_direct_epilogue",
    "_store_qk4_smem",
    "_store_swizzled_tok8",
    "_update_running_denom",
]
