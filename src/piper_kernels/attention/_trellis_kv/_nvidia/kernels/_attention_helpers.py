"""Shared NVIDIA SM80+ Gluon device helpers for Trellis KV attention kernels."""

# Gluon JIT helpers use wide pointer signatures, and
# untyped Gluon tensor locals.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false, reportOptionalMemberAccess=false, reportUnboundVariable=false

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from ...kernels._window_bounds import _apply_sparse_window_mask, _log2_pow2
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
    tile_tok: gl.constexpr,
    tile_blks: gl.constexpr,
    page_tok: gl.constexpr,
    blks_per_page: gl.constexpr,
    is_sparse: gl.constexpr,
    has_page_table: gl.constexpr,
    has_sparse_window: gl.constexpr = False,
    has_win_left: gl.constexpr = False,
    has_win_right: gl.constexpr = False,
    block_tokens: gl.constexpr = 1,
):
    """Resolve compact int32 ``(page_id, tok_in_page, tok_valid)`` for one token per ``gid``."""
    log2_pt: gl.constexpr = _log2_pow2(page_tok)
    log2_bt: gl.constexpr = _log2_pow2(block_tokens)
    log2_bpp: gl.constexpr = log2_pt - log2_bt
    if is_sparse:
        blk_slot = tile_idx * tile_blks + (
            tok_in_tile if log2_bt == 0 else (tok_in_tile >> log2_bt)
        )
        in_blks = blk_slot < active_items
        raw_blk = gl.load(
            bt_row + gl.where(in_blks, blk_slot, 0).to(gl.int64), mask=in_blks, other=-1
        ).to(gl.int32)
        blk_ok = in_blks & (raw_blk >= 0)
        blk_nn = gl.where(blk_ok, raw_blk, 0)
        tok_in_blk = 0 if block_tokens == 1 else (tok_in_tile & (block_tokens - 1))
        blk_ok = _apply_sparse_window_mask(
            blk_ok, blk_nn, tok_in_blk, sp_blk_lo, sp_rem_lo, sp_blk_hi, sp_rem_hi,
            has_sparse_window, has_win_left, has_win_right, block_tokens,
        )  # fmt: skip
        logical_p = blk_nn if log2_bpp == 0 else (blk_nn >> log2_bpp)
        if has_page_table:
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
            (blk_nn & (page_tok - 1))
            if block_tokens == 1
            else (
                tok_in_blk
                if blks_per_page == 1
                else (((blk_nn & (blks_per_page - 1)) << log2_bt) | tok_in_blk)
            ),
            0,
        )
    else:
        tok_abs = tile_idx * tile_tok + tok_in_tile
        in_seq = tok_abs < active_items
        logical_p = gl.where(in_seq, tok_abs >> log2_pt, 0)
        if has_page_table:
            raw_page = gl.load(pt_row + logical_p.to(gl.int64) * pt_sp, mask=in_seq, other=-1).to(
                gl.int32
            )
            tok_valid = in_seq & (raw_page >= 0) & (raw_page < num_pool_pages)
            page_id = gl.where(tok_valid, raw_page, 0)
        else:
            tok_valid = in_seq & (logical_p < num_pool_pages)
            page_id = gl.where(tok_valid, logical_p, 0)
        tok_in_page = gl.where(tok_valid, tok_abs & (page_tok - 1), 0)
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
    gqa: gl.constexpr,
    pack_gqa: gl.constexpr,
    is_sparse: gl.constexpr,
    sparse_per_query: gl.constexpr,
    has_window: gl.constexpr,
    has_win_left: gl.constexpr,
    has_win_right: gl.constexpr,
    has_tail_len: gl.constexpr,
    block_m: gl.constexpr,
    tile_tok: gl.constexpr,
    tile_blks: gl.constexpr,
    page_tok: gl.constexpr,
    has_num_blocks: gl.constexpr = True,
):
    """Compute Split-KV tile bounds ``[t_start, t_end)`` and per-row sliding window limits."""
    if is_sparse:
        if has_num_blocks:
            nb_off = b.to(gl.int64) * nb_sb + (
                q_idx.to(gl.int64) * nb_sq if sparse_per_query else 0
            )
            active_items = gl.maximum(
                0, gl.minimum(gl.load(num_blocks_ptr + nb_off).to(gl.int32), max_blocks)
            )
        else:
            active_items = gl.zeros((), dtype=gl.int32) + max_blocks
        active_items = gl.where(max_pages > 0, active_items, 0)
        total_tiles = (active_items + tile_blks - 1) // tile_blks
    else:
        active_pages = gl.maximum(0, gl.minimum(gl.load(num_pages_ptr + b).to(gl.int32), max_pages))
        active_items = active_pages * page_tok
        total_tiles = (active_items + tile_tok - 1) // tile_tok

    if has_window:
        active_tail = (
            gl.maximum(0, gl.minimum(gl.load(tail_len_ptr + b).to(gl.int32), tail_cap)).to(gl.int64)
            if has_tail_len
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

        if pack_gqa:
            q_tile_first = m_block64 * block_m
            q_tile_last = gl.minimum(q_tile_first + block_m, gqa * seq_q64) - 1
            same_head = (q_tile_first // seq_q64) == (q_tile_last // seq_q64)
            q_idx_min = gl.where(same_head, q_tile_first % seq_q64, 0)
            q_idx_max = gl.where(same_head, q_tile_last % seq_q64, seq_q64 - 1)
            q_idx_row0 = q_row0_64 % seq_q64
            q_idx_row1 = q_row1_64 % seq_q64
        else:
            q_idx_min = m_block64 * block_m
            q_idx_max = gl.minimum(q_idx_min + block_m, seq_q64) - 1
            q_idx_row0 = q_row0_64
            q_idx_row1 = q_row1_64

        k_min = gl.maximum(0, global_query_start + q_idx_min - eff_wl) if has_win_left else zero64
        k_max_excl = (
            gl.minimum(frozen_tokens, gl.maximum(0, global_query_start + q_idx_max + eff_wr + 1))
            if has_win_right
            else frozen_tokens
        )
        vis_t_start = gl.minimum(total_tiles.to(gl.int64), k_min // tile_tok).to(gl.int32)
        vis_t_end = gl.maximum(
            vis_t_start,
            gl.minimum(total_tiles.to(gl.int64), (k_max_excl + tile_tok - 1) // tile_tok).to(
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
            if has_win_left
            else zero_i32
        )
        k_lo1 = (
            gl.maximum(0, gl.minimum(frozen_tokens, q_pos1 - eff_wl)).to(gl.int32)
            if has_win_left
            else zero_i32
        )
        k_hi0 = (
            gl.maximum(-1, gl.minimum(frozen_tokens, q_pos0 + eff_wr)).to(gl.int32)
            if has_win_right
            else zero_i32
        )
        k_hi1 = (
            gl.maximum(-1, gl.minimum(frozen_tokens, q_pos1 + eff_wr)).to(gl.int32)
            if has_win_right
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
def _load_q_chunk(q_base_ptr, kp: gl.constexpr, head_dim: gl.constexpr):
    """Load one 16x32 INT8 Q fragment ``(a0, a1, a2, a3)`` from a single per-lane base pointer."""
    row8_bytes: gl.constexpr = 8 * head_dim
    kp_bytes: gl.constexpr = kp * 32
    a0 = ldg_ca_u32(q_base_ptr, kp_bytes)
    a1 = ldg_ca_u32(q_base_ptr, row8_bytes + kp_bytes)
    a2 = ldg_ca_u32(q_base_ptr, kp_bytes + 16)
    a3 = ldg_ca_u32(q_base_ptr, row8_bytes + kp_bytes + 16)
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
    kp_off: gl.constexpr = kp * 1024
    c_even = c_pair * 4 + (gid >> 2) * 2
    t0 = tid4 * 2
    v_rd = v_base + (t0 * 8 + (c_even ^ t0)) * 4
    a0, b0 = lds_v2_u32(v_rd, kp_off + 0)
    b1, a1 = lds_v2_u32(v_rd, kp_off + 32)
    a2, b2 = lds_v2_u32(v_rd, kp_off + 256)
    b3, a3 = lds_v2_u32(v_rd, kp_off + 288)
    ba0 = prmt_pack_4bytes(a0, a1, a2, a3, sel_pair)
    bb0 = prmt_pack_4bytes(b0, b1, b2, b3, sel_pair)
    a4, b4 = lds_v2_u32(v_rd, kp_off + 512)
    b5, a5 = lds_v2_u32(v_rd, kp_off + 544)
    a6, b6 = lds_v2_u32(v_rd, kp_off + 768)
    b7, a7 = lds_v2_u32(v_rd, kp_off + 800)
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
    has_window: gl.constexpr,
    has_left: gl.constexpr,
    has_right: gl.constexpr,
):
    """Scale one ``m16n8k32`` QK output ``(d0, d1, d2, d3)`` and apply optional window mask."""
    s0 = gl.fma(qk[0].to(gl.float32) * q_scale0, ks_e, vb_e)
    s1 = gl.fma(qk[1].to(gl.float32) * q_scale0, ks_o, vb_o)
    s2 = gl.fma(qk[2].to(gl.float32) * q_scale1, ks_e, vb_e)
    s3 = gl.fma(qk[3].to(gl.float32) * q_scale1, ks_o, vb_o)
    if has_window:
        neg_inf = -float("inf")
        tok_odd = tok_even + 1
        if has_left and has_right:
            s0 = gl.where((tok_even >= rel_lo0) & (tok_even <= rel_hi0), s0, neg_inf)
            s1 = gl.where((tok_odd >= rel_lo0) & (tok_odd <= rel_hi0), s1, neg_inf)
            s2 = gl.where((tok_even >= rel_lo1) & (tok_even <= rel_hi1), s2, neg_inf)
            s3 = gl.where((tok_odd >= rel_lo1) & (tok_odd <= rel_hi1), s3, neg_inf)
        elif has_left:
            s0 = gl.where(tok_even >= rel_lo0, s0, neg_inf)
            s1 = gl.where(tok_odd >= rel_lo0, s1, neg_inf)
            s2 = gl.where(tok_even >= rel_lo1, s2, neg_inf)
            s3 = gl.where(tok_odd >= rel_lo1, s3, neg_inf)
        elif has_right:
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
    s0, s1, s2, s3, neg_m0, neg_m1, vs_rd, inv_v_max, vs_off: gl.constexpr = 0
):
    """Pack one 32-token subtile of softmax scores into four ``u32`` UINT8 MMA A-operands."""
    vs0_e, vs0_o = lds_v2_f32(vs_rd, vs_off + 0)
    vs1_e, vs1_o = lds_v2_f32(vs_rd, vs_off + 32)
    vs0_e, vs0_o = vs0_e * inv_v_max, vs0_o * inv_v_max
    vs1_e, vs1_o = vs1_e * inv_v_max, vs1_o * inv_v_max
    p_a0, sum0a = _exp_sum_pack_4(s0[0], s0[1], s1[0], s1[1], neg_m0, vs0_e, vs0_o, vs1_e, vs1_o)
    p_a1, sum1a = _exp_sum_pack_4(s0[2], s0[3], s1[2], s1[3], neg_m1, vs0_e, vs0_o, vs1_e, vs1_o)
    vs2_e, vs2_o = lds_v2_f32(vs_rd, vs_off + 64)
    vs3_e, vs3_o = lds_v2_f32(vs_rd, vs_off + 96)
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
    vs_off: gl.constexpr = 0,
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
        s0, s1, s2, s3, -safe_m0, -safe_m1, vs_rd, inv_v_max, vs_off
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
    mask_gqa: gl.constexpr = False,
    m0=None,
    m1=None,
    contiguous_d: gl.constexpr = False,
):
    """Store normalized 32-dim accumulator slice directly to global ``out_rot``."""
    base_d = kp * 32 + d_off_a
    c1: gl.constexpr = 8 if contiguous_d else 4
    c2: gl.constexpr = 16
    c3: gl.constexpr = 24 if contiguous_d else 20
    if mask_gqa:
        gl.store(out_rot_ptr + out_row0 + base_d + 0, acc_kp[0] * inv0, mask=m0)
        gl.store(out_rot_ptr + out_row0 + base_d + 1, acc_kp[1] * inv0, mask=m0)
        gl.store(out_rot_ptr + out_row1 + base_d + 0, acc_kp[2] * inv1, mask=m1)
        gl.store(out_rot_ptr + out_row1 + base_d + 1, acc_kp[3] * inv1, mask=m1)
        gl.store(out_rot_ptr + out_row0 + base_d + c1, acc_kp[4] * inv0, mask=m0)
        gl.store(out_rot_ptr + out_row0 + base_d + (c1 + 1), acc_kp[5] * inv0, mask=m0)
        gl.store(out_rot_ptr + out_row1 + base_d + c1, acc_kp[6] * inv1, mask=m1)
        gl.store(out_rot_ptr + out_row1 + base_d + (c1 + 1), acc_kp[7] * inv1, mask=m1)
        gl.store(out_rot_ptr + out_row0 + base_d + c2, acc_kp[8] * inv0, mask=m0)
        gl.store(out_rot_ptr + out_row0 + base_d + (c2 + 1), acc_kp[9] * inv0, mask=m0)
        gl.store(out_rot_ptr + out_row1 + base_d + c2, acc_kp[10] * inv1, mask=m1)
        gl.store(out_rot_ptr + out_row1 + base_d + (c2 + 1), acc_kp[11] * inv1, mask=m1)
        gl.store(out_rot_ptr + out_row0 + base_d + c3, acc_kp[12] * inv0, mask=m0)
        gl.store(out_rot_ptr + out_row0 + base_d + (c3 + 1), acc_kp[13] * inv0, mask=m0)
        gl.store(out_rot_ptr + out_row1 + base_d + c3, acc_kp[14] * inv1, mask=m1)
        gl.store(out_rot_ptr + out_row1 + base_d + (c3 + 1), acc_kp[15] * inv1, mask=m1)
    else:
        gl.store(out_rot_ptr + out_row0 + base_d + 0, acc_kp[0] * inv0)
        gl.store(out_rot_ptr + out_row0 + base_d + 1, acc_kp[1] * inv0)
        gl.store(out_rot_ptr + out_row1 + base_d + 0, acc_kp[2] * inv1)
        gl.store(out_rot_ptr + out_row1 + base_d + 1, acc_kp[3] * inv1)
        gl.store(out_rot_ptr + out_row0 + base_d + c1, acc_kp[4] * inv0)
        gl.store(out_rot_ptr + out_row0 + base_d + (c1 + 1), acc_kp[5] * inv0)
        gl.store(out_rot_ptr + out_row1 + base_d + c1, acc_kp[6] * inv1)
        gl.store(out_rot_ptr + out_row1 + base_d + (c1 + 1), acc_kp[7] * inv1)
        gl.store(out_rot_ptr + out_row0 + base_d + c2, acc_kp[8] * inv0)
        gl.store(out_rot_ptr + out_row0 + base_d + (c2 + 1), acc_kp[9] * inv0)
        gl.store(out_rot_ptr + out_row1 + base_d + c2, acc_kp[10] * inv1)
        gl.store(out_rot_ptr + out_row1 + base_d + (c2 + 1), acc_kp[11] * inv1)
        gl.store(out_rot_ptr + out_row0 + base_d + c3, acc_kp[12] * inv0)
        gl.store(out_rot_ptr + out_row0 + base_d + (c3 + 1), acc_kp[13] * inv0)
        gl.store(out_rot_ptr + out_row1 + base_d + c3, acc_kp[14] * inv1)
        gl.store(out_rot_ptr + out_row1 + base_d + (c3 + 1), acc_kp[15] * inv1)


@gluon.jit
def _epilogue_coords(
    split_k,
    m_pad,
    block_m: gl.constexpr,
    head_dim: gl.constexpr,
    threads: gl.constexpr,
    split_d: gl.constexpr,
    is_m1: gl.constexpr,
    layout: gl.constexpr,
    is_fallback_m0: gl.constexpr = False,
    sparse_group_q: gl.constexpr = 1,
    fallback_m_pad: gl.constexpr = 1,
    gqa: gl.constexpr = 1,
    contiguous_d: gl.constexpr = False,
    compact_multi_blk: gl.constexpr = False,
    m_blocks_per_q: gl.constexpr = 1,
    real_block_m: gl.constexpr = 16,
):
    """Recompute CTA/thread epilogue coordinates via non-CSE'd reads to cut loop live ranges."""
    m_block_e = ctaid_i32(0).to(gl.int64)
    bh_eff_e = ctaid_i32(1).to(gl.int64)
    split_id_e = ctaid_i32(2).to(gl.int64)
    tid_e = tid_i32(gl.zeros([threads], gl.int32, layout))
    warp_id_e = tid_e >> 5
    lane_e = tid_e & 31
    gid_e = lane_e >> 2
    tid4_e = lane_e & 3
    if is_m1:
        d_half_e = (warp_id_e >> 2) if split_d else gl.zeros([threads], gl.int32, layout)
        m_warp_e = (warp_id_e & 3) if split_d else warp_id_e
        q_row0_e = m_block_e * block_m + m_warp_e.to(gl.int64) * 16 + gid_e.to(gl.int64)
    else:
        d_half_e = warp_id_e if split_d else gl.zeros([threads], gl.int32, layout)
        if is_fallback_m0:
            m_row_e = (m_block_e // sparse_group_q) * fallback_m_pad + (
                m_block_e % sparse_group_q
            ) * gqa
            q_row0_e = m_row_e + gid_e.to(gl.int64)
        elif compact_multi_blk:
            m_row_e = (m_block_e // m_blocks_per_q) * gqa + (
                m_block_e % m_blocks_per_q
            ) * real_block_m
            q_row0_e = m_row_e + gid_e.to(gl.int64)
        else:
            q_row0_e = m_block_e * block_m + gid_e.to(gl.int64)
    d_off_a = (tid4_e * 2) if contiguous_d else ((tid4_e >> 1) * 8 + (tid4_e & 1) * 2)
    q_row1_e = q_row0_e + 8
    split_base = (bh_eff_e * split_k + split_id_e) * m_pad
    d_col_base = (d_half_e.to(gl.int64) * 128) if split_d else 0
    out_row0 = (split_base + q_row0_e) * head_dim + d_col_base
    out_row1 = (split_base + q_row1_e) * head_dim + d_col_base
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
    split_d: gl.constexpr,
    mask_gqa: gl.constexpr = False,
    gqa=1,
    gid_e=None,
    contiguous_d: gl.constexpr = False,
    accs_hi=None,
    full_d256: gl.constexpr = False,
):
    """Normalize and store per-warp 128-dim (or full 256-dim) accumulators and base-2 LSE."""
    has0 = running_denom0 > 0.0
    has1 = running_denom1 > 0.0
    inv0 = gl.where(has0, 1.0 / gl.maximum(running_denom0, 1e-30), 0.0)
    inv1 = gl.where(has1, 1.0 / gl.maximum(running_denom1, 1e-30), 0.0)
    lse0 = gl.where(has0, running_max0 + gl.log2(gl.maximum(running_denom0, 1e-30)), -float("inf"))
    lse1 = gl.where(has1, running_max1 + gl.log2(gl.maximum(running_denom1, 1e-30)), -float("inf"))
    m0 = (gid_e < gqa) if (mask_gqa and gid_e is not None) else None
    m1 = ((gid_e + 8) < gqa) if (mask_gqa and gid_e is not None) else None
    accs_lo = (acc0, acc1, acc2, acc3)
    for kp in gl.static_range(4):
        _store_acc_kpair_direct(
            out_rot_ptr, out_row0, out_row1, accs_lo[kp], inv0, inv1, d_off_a, kp,
            mask_gqa, m0, m1, contiguous_d,
        )  # fmt: skip
    if full_d256 and accs_hi is not None:
        for kp in gl.static_range(4):
            _store_acc_kpair_direct(
                out_rot_ptr, out_row0 + 128, out_row1 + 128, accs_hi[kp], inv0, inv1, d_off_a, kp,
                mask_gqa, m0, m1, contiguous_d,
            )  # fmt: skip
    lse_mask = ((d_half_e == 0) & (tid4_e == 0)) if split_d else (tid4_e == 0)
    gl.store(lse_ptr + lse_row0, lse0, mask=(lse_mask & m0) if mask_gqa else lse_mask)
    gl.store(lse_ptr + lse_row1, lse1, mask=(lse_mask & m1) if mask_gqa else lse_mask)


@gluon.jit
def _update_running_denom(
    running_denom0, running_denom1, old_w0, old_w1, sum0, sum1, cur_w0, cur_w1
):
    """Accumulate quad-reduced softmax probabilities into running denominators."""
    return (
        gl.fma(running_denom0, old_w0, quad_sum_f32(sum0) * cur_w0),
        gl.fma(running_denom1, old_w1, quad_sum_f32(sum1) * cur_w1),
    )
