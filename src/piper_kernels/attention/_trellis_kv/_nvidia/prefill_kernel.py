"""NVIDIA SM80+ Gluon MODE 1 (cooperative prefill / MTP) Trellis KV attention kernel."""

# Gluon JIT kernels use uppercase constexpr conventions, wide pointer signatures, and
# untyped Gluon tensor locals.
# ruff: noqa: ANN001, ANN202, N803, N806, PLR0912, PLR0913, PLR0915, PLR0917
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false, reportOptionalMemberAccess=false, reportUnboundVariable=false

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from .attention_helpers import (
    _ID_SHARED,
    _compute_sparse_window_bounds,
    _compute_tile_window_bounds,
    _epilogue_coords,
    _load_q_chunk,
    _online_softmax_row,
    _pack_softmax_subtile,
    _resolve_tok8,
    _scale_mask_qk4,
    _store_direct_epilogue,
    _store_qk4_smem,
    _update_running_denom,
)
from .isa import (
    acc4_update_inplace,
    decode_k4_overlap_word,
    decode_k4_pair_local,
    decode_kpair_from_128d,
    gid8_max_f32,
    ldmatrix_x4_shared,
    lds_f32,
    lds_u32,
    lds_v2_f32,
    lds_v2_u32,
    load_128d_quad_burst,
    mma_m16n8k32_s8s8,
    mma_m16n8k32_u8s8,
    sched_barrier,
    shared_address,
    sts_u32,
    sts_v4_u32,
    swizzle_p_u8x4_tid4,
    transpose_4x4_bytes_gid,
)


@gluon.jit
def _sum_qk4_from_smem(own_addr, partner_addr, off_bytes: gl.constexpr):
    """Sum own and partner D-half INT32 QK fragments from SMEM without holding live QK regs."""
    return (
        lds_u32(own_addr, off_bytes + 0).to(gl.int32)
        + lds_u32(partner_addr, off_bytes + 0).to(gl.int32),
        lds_u32(own_addr, off_bytes + 128).to(gl.int32)
        + lds_u32(partner_addr, off_bytes + 128).to(gl.int32),
        lds_u32(own_addr, off_bytes + 256).to(gl.int32)
        + lds_u32(partner_addr, off_bytes + 256).to(gl.int32),
        lds_u32(own_addr, off_bytes + 384).to(gl.int32)
        + lds_u32(partner_addr, off_bytes + 384).to(gl.int32),
    )


@gluon.jit
def _m1_load_kv_burst(
    seed_ptr,
    bs_ptr,
    sd_s0,
    bs_s0,
    p64,
    t64,
    h_kv64,
    h_meta_off,
    val_w,
    d_half,
    is_last_d,
    tid4,
    SPLIT_D: gl.constexpr,
    PAGE_TOK: gl.constexpr,
    WPB: gl.constexpr,
    BPW: gl.constexpr,
):
    """Issue coalesced seed + 128-dim K or V quad-burst global loads for 8 tokens."""
    sd_w = gl.load(seed_ptr + p64 * sd_s0 + h_meta_off + t64, mask=val_w, other=0).to(gl.uint32)
    bs_half = (
        bs_ptr
        + p64 * bs_s0
        + h_kv64 * (PAGE_TOK * WPB)
        + t64 * WPB
        + (d_half.to(gl.int64) * (4 * BPW) if SPLIT_D else 0)
    )
    return load_128d_quad_burst(bs_half, tid4, sd_w, is_last_d, SPLIT_D, BPW)


@gluon.jit
def _m1_decode_store_k_16b_smem(
    burst,
    tid4,
    k_st,
    BPW: gl.constexpr,
):
    """Decode all 4 kpairs of K and store 16B-XOR-swizzled for zero-conflict ``ldmatrix.x4``."""
    if BPW == 4:
        w0, w1, w2, w3, _w4, _w5, w_end = burst
        w4 = decode_k4_overlap_word(w0, w_end, tid4)
        d0, d1 = decode_k4_pair_local(w0, w1)
        d2, d3 = decode_k4_pair_local(w1, w2)
        sts_v4_u32(k_st, d0, d1, d2, d3, 0)
        sched_barrier()
        d4, d5 = decode_k4_pair_local(w2, w3)
        d6, d7 = decode_k4_pair_local(w3, w4)
        sts_v4_u32(k_st ^ 16, d4, d5, d6, d7, 0)
        sched_barrier()
    else:
        k_st_b1 = k_st ^ 16
        for kp in gl.static_range(4):
            b0, b1 = decode_kpair_from_128d(burst, tid4, kp, BPW)
            sts_u32(k_st, b0, kp * 1024)
            sts_u32(k_st_b1, b1, kp * 1024)
            sched_barrier()


@gluon.jit
def _m1_decode_transpose_store_v_smem(
    burst,
    tid4,
    g_lo,
    v_st,
    BPW: gl.constexpr,
):
    """Decode 4 kpairs of V, 4x4-byte transpose, and store dim-major for ``ldmatrix``."""
    sel_tr1 = gl.where((g_lo & 1) == 0, 0x6240, 0x3715).to(gl.uint32)
    sel_tr2 = gl.where(g_lo < 2, 0x5410, 0x3276).to(gl.uint32)
    if BPW == 4:
        w0, w1, w2, w3, _w4, _w5, w_end = burst
        w4 = decode_k4_overlap_word(w0, w_end, tid4)
        v_st1 = v_st ^ 16
        d0, d1 = decode_k4_pair_local(w0, w1)
        sts_u32(v_st, transpose_4x4_bytes_gid(d0, sel_tr1, sel_tr2), 0)
        sts_u32(v_st1, transpose_4x4_bytes_gid(d1, sel_tr1, sel_tr2), 128)
        sched_barrier()
        d2, d3 = decode_k4_pair_local(w1, w2)
        sts_u32(v_st, transpose_4x4_bytes_gid(d2, sel_tr1, sel_tr2), 256)
        sts_u32(v_st1, transpose_4x4_bytes_gid(d3, sel_tr1, sel_tr2), 384)
        sched_barrier()
        d4, d5 = decode_k4_pair_local(w2, w3)
        sts_u32(v_st, transpose_4x4_bytes_gid(d4, sel_tr1, sel_tr2), 512)
        sts_u32(v_st1, transpose_4x4_bytes_gid(d5, sel_tr1, sel_tr2), 640)
        sched_barrier()
        d6, d7 = decode_k4_pair_local(w3, w4)
        sts_u32(v_st, transpose_4x4_bytes_gid(d6, sel_tr1, sel_tr2), 768)
        sts_u32(v_st1, transpose_4x4_bytes_gid(d7, sel_tr1, sel_tr2), 896)
        sched_barrier()
    else:
        for kp in gl.static_range(4):
            b0, b1 = decode_kpair_from_128d(burst, tid4, kp, BPW)
            vt0 = transpose_4x4_bytes_gid(b0, sel_tr1, sel_tr2)
            vt1 = transpose_4x4_bytes_gid(b1, sel_tr1, sel_tr2)
            sts_u32(v_st, vt0, kp * 1024 + 0)
            sts_u32(v_st, vt1, kp * 1024 + 512)
            sched_barrier()


@gluon.jit
def _pack_burst_le4(burst, BPW: gl.constexpr):
    """Strip unused alias slots from a ``BPW <= 4`` burst before carrying across phis."""
    w0, w1, w2, w3, _w4, _w5, w_end = burst
    if BPW == 2:
        return (w0, w1, w_end)
    elif BPW == 3:
        return (w0, w1, w2, w_end)
    else:
        return (w0, w1, w2, w3, w_end)


@gluon.jit
def _unpack_burst_le4(packed, BPW: gl.constexpr):
    """Restore the 7-tuple burst layout expected by K/V decode helpers."""
    if BPW == 2:
        w0, w1, w_end = packed
        return (w0, w1, w0, w0, w0, w0, w_end)
    elif BPW == 3:
        w0, w1, w2, w_end = packed
        return (w0, w1, w2, w0, w0, w0, w_end)
    else:
        w0, w1, w2, w3, w_end = packed
        return (w0, w1, w2, w3, w0, w0, w_end)


@gluon.jit
def _zero_burst_le4(zero_u32, BPW: gl.constexpr):
    """Return a zero-initialized packed burst matching ``_pack_burst_le4``."""
    if BPW == 2:
        return (zero_u32, zero_u32, zero_u32)
    elif BPW == 3:
        return (zero_u32, zero_u32, zero_u32, zero_u32)
    else:
        return (zero_u32, zero_u32, zero_u32, zero_u32, zero_u32)


@gluon.jit
def _m1_prefetch_tok_meta(
    tile_idx,
    tok_w,
    active_items,
    num_pool_pages,
    max_pages,
    pt_row,
    pt_sp,
    bt_row,
    um_row,
    sp_blk_lo,
    sp_rem_lo,
    sp_blk_hi,
    sp_rem_hi,
    zero_u32,
    TILE_TOK: gl.constexpr,
    TILE_BLKS4: gl.constexpr,
    PAGE_TOK: gl.constexpr,
    BLKS4_PER_PAGE: gl.constexpr,
    IS_SPARSE_BLK4: gl.constexpr,
    HAS_PAGE_TABLE: gl.constexpr,
    HAS_SPARSE_WINDOW: gl.constexpr,
    HAS_WIN_LEFT: gl.constexpr,
    HAS_WIN_RIGHT: gl.constexpr,
    HAS_UNION_MASK: gl.constexpr,
    MASK_WORDS: gl.constexpr,
):
    """Hop 1: issue page/block-table resolution and optional union-mask loads for 8 tokens/warp."""
    if HAS_UNION_MASK:
        blk4_slot_w = tile_idx * TILE_BLKS4 + (tok_w >> 2)
        in_blks_w = blk4_slot_w < active_items
        um_word_w = (
            blk4_slot_w * 4 + (tok_w & 3)
            if MASK_WORDS == 4
            else (blk4_slot_w * 2 + ((tok_w >> 1) & 1))
        )
        raw_um_w = gl.load(
            um_row + gl.where(in_blks_w, um_word_w, 0).to(gl.int64),
            mask=in_blks_w,
            other=0,
        ).to(gl.uint32)
    else:
        raw_um_w = zero_u32
    pid_w, tip_w, val_w = _resolve_tok8(
        tile_idx, tok_w, active_items, num_pool_pages, max_pages,
        pt_row, pt_sp, bt_row, sp_blk_lo, sp_rem_lo, sp_blk_hi, sp_rem_hi,
        TILE_TOK, TILE_BLKS4, PAGE_TOK, BLKS4_PER_PAGE,
        IS_SPARSE_BLK4, HAS_PAGE_TABLE, HAS_SPARSE_WINDOW, HAS_WIN_LEFT, HAS_WIN_RIGHT,
    )  # fmt: skip
    return pid_w, tip_w, val_w, raw_um_w


@gluon.jit
def _m1_prefetch_kv_payload(
    pid_w,
    tip_w,
    val_w,
    h_kv,
    k_scale_ptr,
    v_scale_ptr,
    k_seed_ptr,
    v_seed_ptr,
    k_bs_ptr,
    v_bs_ptr,
    k_sc_s0,
    v_sc_s0,
    k_sd_s0,
    v_sd_s0,
    k_bs_s0,
    v_bs_s0,
    d_half,
    tid4,
    PAGE_TOK: gl.constexpr,
    K_WPB: gl.constexpr,
    V_WPB: gl.constexpr,
    K_BPW: gl.constexpr,
    V_BPW: gl.constexpr,
    SPLIT_D: gl.constexpr,
):
    """Hop 2: issue coalesced K/V scale, seed, and bitstream burst global loads for ``BPW <= 4``."""
    is_last_d = d_half == 1
    h_kv64 = h_kv.to(gl.int64)
    h_meta_off = h_kv64 * PAGE_TOK
    p64, t64 = pid_w.to(gl.int64), tip_w.to(gl.int64)
    ks_w = gl.load(k_scale_ptr + p64 * k_sc_s0 + h_meta_off + t64, mask=val_w, other=0.0)
    vs_w = gl.load(v_scale_ptr + p64 * v_sc_s0 + h_meta_off + t64, mask=val_w, other=0.0)
    k_burst = _m1_load_kv_burst(
        k_seed_ptr, k_bs_ptr, k_sd_s0, k_bs_s0, p64, t64, h_kv64, h_meta_off, val_w,
        d_half, is_last_d, tid4, SPLIT_D, PAGE_TOK, K_WPB, K_BPW,
    )  # fmt: skip
    v_burst = _m1_load_kv_burst(
        v_seed_ptr, v_bs_ptr, v_sd_s0, v_bs_s0, p64, t64, h_kv64, h_meta_off, val_w,
        d_half, is_last_d, tid4, SPLIT_D, PAGE_TOK, V_WPB, V_BPW,
    )  # fmt: skip
    return (
        ks_w,
        vs_w,
        _pack_burst_le4(k_burst, K_BPW),
        _pack_burst_le4(v_burst, V_BPW),
    )


@gluon.jit
def _m1_store_stage_meta(
    tok_w,
    val_w,
    raw_um_w,
    ks_w,
    vs_w,
    d_half,
    lane,
    tid4,
    meta_addr,
    SPLIT_D: gl.constexpr,
    HAS_UNION_MASK: gl.constexpr,
    MASK_WORDS: gl.constexpr,
    KS_OFF: gl.constexpr,
    VS_OFF: gl.constexpr,
    VB_OFF: gl.constexpr,
    VM_OFF: gl.constexpr,
    UM_OFF: gl.constexpr,
    SINK_OFF: gl.constexpr,
):
    """Write per-token K/V scale, valid bias, 8-token V-max, and optional union mask to SMEM."""
    vb_w = gl.where(val_w, 0.0, -float("inf"))
    v_wmax = gid8_max_f32(vs_w)

    st_m = meta_addr + tok_w * 4
    m_a_raw = gl.where(
        tid4 == 0,
        st_m + KS_OFF,
        gl.where(
            tid4 == 1,
            st_m + VS_OFF,
            gl.where(tid4 == 2, st_m + VB_OFF, st_m + VM_OFF),
        ),
    )
    m_a = gl.where(d_half == 0, m_a_raw, meta_addr + 1024 + lane * 4) if SPLIT_D else m_a_raw
    m_v = gl.where(
        tid4 == 0,
        ks_w.to(gl.uint32, bitcast=True),
        gl.where(
            tid4 == 1,
            vs_w.to(gl.uint32, bitcast=True),
            gl.where(
                tid4 == 2,
                vb_w.to(gl.uint32, bitcast=True),
                v_wmax.to(gl.uint32, bitcast=True),
            ),
        ),
    )
    sts_u32(m_a, m_v, 0)

    if HAS_UNION_MASK:
        if MASK_WORDS == 4:
            is_rep = ((d_half == 0) & (tid4 == 0)) if SPLIT_D else (tid4 == 0)
            st_um = meta_addr + UM_OFF + tok_w * 4
        else:
            is_rep = (
                (((tok_w & 1) == 0) & (d_half == 0) & (tid4 == 0))
                if SPLIT_D
                else (((tok_w & 1) == 0) & (tid4 == 0))
            )
            st_um = meta_addr + UM_OFF + (tok_w >> 1) * 4
        sp_sink = meta_addr + SINK_OFF + lane * 4
        sts_u32(gl.where(is_rep, st_um, sp_sink), raw_um_w, 0)
        sched_barrier()


@gluon.jit
def _m1_stage_8tok_pass(
    tile_idx,
    tok_w,
    active_items,
    num_pool_pages,
    max_pages,
    pt_row,
    pt_sp,
    bt_row,
    um_row,
    sp_blk_lo,
    sp_rem_lo,
    sp_blk_hi,
    sp_rem_hi,
    h_kv,
    k_scale_ptr,
    v_scale_ptr,
    k_seed_ptr,
    v_seed_ptr,
    k_bs_ptr,
    v_bs_ptr,
    k_sc_s0,
    v_sc_s0,
    k_sd_s0,
    v_sd_s0,
    k_bs_s0,
    v_bs_s0,
    d_half,
    lane,
    tid4,
    meta_addr,
    k_st,
    v_st,
    zero_u32,
    TILE_TOK: gl.constexpr,
    TILE_BLKS4: gl.constexpr,
    PAGE_TOK: gl.constexpr,
    BLKS4_PER_PAGE: gl.constexpr,
    K_WPB: gl.constexpr,
    V_WPB: gl.constexpr,
    K_BPW: gl.constexpr,
    V_BPW: gl.constexpr,
    SPLIT_D: gl.constexpr,
    IS_SPARSE_BLK4: gl.constexpr,
    HAS_PAGE_TABLE: gl.constexpr,
    HAS_SPARSE_WINDOW: gl.constexpr,
    HAS_WIN_LEFT: gl.constexpr,
    HAS_WIN_RIGHT: gl.constexpr,
    HAS_UNION_MASK: gl.constexpr,
    MASK_WORDS: gl.constexpr,
    OVERLAP_V_LOAD: gl.constexpr,
    KS_OFF: gl.constexpr,
    VS_OFF: gl.constexpr,
    VB_OFF: gl.constexpr,
    VM_OFF: gl.constexpr,
    UM_OFF: gl.constexpr,
    SINK_OFF: gl.constexpr,
):
    """Cooperatively load, decode, transpose V, and stage 8 tokens/warp into SMEM."""
    is_last_d = d_half == 1
    g_lo = (lane >> 2) & 3
    pid_w, tip_w, val_w, raw_um_w = _m1_prefetch_tok_meta(
        tile_idx, tok_w, active_items, num_pool_pages, max_pages,
        pt_row, pt_sp, bt_row, um_row, sp_blk_lo, sp_rem_lo, sp_blk_hi, sp_rem_hi, zero_u32,
        TILE_TOK, TILE_BLKS4, PAGE_TOK, BLKS4_PER_PAGE,
        IS_SPARSE_BLK4, HAS_PAGE_TABLE, HAS_SPARSE_WINDOW, HAS_WIN_LEFT, HAS_WIN_RIGHT,
        HAS_UNION_MASK, MASK_WORDS,
    )  # fmt: skip
    h_kv64 = h_kv.to(gl.int64)
    h_meta_off = h_kv64 * PAGE_TOK
    p64, t64 = pid_w.to(gl.int64), tip_w.to(gl.int64)
    ks_w = gl.load(k_scale_ptr + p64 * k_sc_s0 + h_meta_off + t64, mask=val_w, other=0.0)
    vs_w = gl.load(v_scale_ptr + p64 * v_sc_s0 + h_meta_off + t64, mask=val_w, other=0.0)
    k_burst = _m1_load_kv_burst(
        k_seed_ptr, k_bs_ptr, k_sd_s0, k_bs_s0, p64, t64, h_kv64, h_meta_off, val_w,
        d_half, is_last_d, tid4, SPLIT_D, PAGE_TOK, K_WPB, K_BPW,
    )  # fmt: skip
    if OVERLAP_V_LOAD:
        v_burst = _m1_load_kv_burst(
            v_seed_ptr, v_bs_ptr, v_sd_s0, v_bs_s0, p64, t64, h_kv64, h_meta_off, val_w,
            d_half, is_last_d, tid4, SPLIT_D, PAGE_TOK, V_WPB, V_BPW,
        )  # fmt: skip
    _m1_store_stage_meta(
        tok_w, val_w, raw_um_w, ks_w, vs_w, d_half, lane, tid4, meta_addr,
        SPLIT_D, HAS_UNION_MASK, MASK_WORDS, KS_OFF, VS_OFF, VB_OFF, VM_OFF, UM_OFF, SINK_OFF,
    )  # fmt: skip
    _m1_decode_store_k_16b_smem(k_burst, tid4, k_st, K_BPW)
    if not OVERLAP_V_LOAD:
        v_burst = _m1_load_kv_burst(
            v_seed_ptr, v_bs_ptr, v_sd_s0, v_bs_s0, p64, t64, h_kv64, h_meta_off, val_w,
            d_half, is_last_d, tid4, SPLIT_D, PAGE_TOK, V_WPB, V_BPW,
        )  # fmt: skip
    _m1_decode_transpose_store_v_smem(v_burst, tid4, g_lo, v_st, V_BPW)
    sched_barrier()


@gluon.jit
def _m1_qk_subtile(
    q0_0,
    q0_1,
    q0_2,
    q0_3,
    q1_0,
    q1_1,
    q1_2,
    q1_3,
    q2_0,
    q2_1,
    q2_2,
    q2_3,
    q3_0,
    q3_1,
    q3_2,
    q3_3,
    k_ldm_addr,
    zero_i32,
    SUB_OFF: gl.constexpr,
):
    """Compute 16x32 INT32 QK subtile using double-buffered ``ldmatrix.x4`` B-operand loads."""
    qk0 = (zero_i32, zero_i32, zero_i32, zero_i32)
    qk1 = (zero_i32, zero_i32, zero_i32, zero_i32)
    qk2 = (zero_i32, zero_i32, zero_i32, zero_i32)
    qk3 = (zero_i32, zero_i32, zero_i32, zero_i32)
    kb0_0, kb1_0, kb0_1, kb1_1 = ldmatrix_x4_shared(k_ldm_addr, SUB_OFF + 0)
    kb0_2, kb1_2, kb0_3, kb1_3 = ldmatrix_x4_shared(k_ldm_addr, SUB_OFF + 512)
    for kp in gl.static_range(4):
        if kp == 0:
            qa0, qa1, qa2, qa3 = q0_0, q0_1, q0_2, q0_3
        elif kp == 1:
            qa0, qa1, qa2, qa3 = q1_0, q1_1, q1_2, q1_3
        elif kp == 2:
            qa0, qa1, qa2, qa3 = q2_0, q2_1, q2_2, q2_3
        else:
            qa0, qa1, qa2, qa3 = q3_0, q3_1, q3_2, q3_3
        qk0 = mma_m16n8k32_s8s8(qa0, qa1, qa2, qa3, kb0_0, kb1_0, qk0[0], qk0[1], qk0[2], qk0[3])
        qk1 = mma_m16n8k32_s8s8(qa0, qa1, qa2, qa3, kb0_1, kb1_1, qk1[0], qk1[1], qk1[2], qk1[3])
        if kp < 3:
            kb0_0, kb1_0, kb0_1, kb1_1 = ldmatrix_x4_shared(
                k_ldm_addr, SUB_OFF + (kp + 1) * 1024 + 0
            )
        qk2 = mma_m16n8k32_s8s8(qa0, qa1, qa2, qa3, kb0_2, kb1_2, qk2[0], qk2[1], qk2[2], qk2[3])
        qk3 = mma_m16n8k32_s8s8(qa0, qa1, qa2, qa3, kb0_3, kb1_3, qk3[0], qk3[1], qk3[2], qk3[3])
        if kp < 3:
            kb0_2, kb1_2, kb0_3, kb1_3 = ldmatrix_x4_shared(
                k_ldm_addr, SUB_OFF + (kp + 1) * 1024 + 512
            )
    return qk0, qk1, qk2, qk3


@gluon.jit
def _m1_scale_sg(
    qk,
    q_scale0,
    q_scale1,
    ks_rd,
    vb_rd,
    rel_lo0,
    rel_hi0,
    rel_lo1,
    rel_hi1,
    sub: gl.constexpr,
    sg: gl.constexpr,
    HAS_WINDOW: gl.constexpr,
    HAS_WIN_LEFT: gl.constexpr,
    HAS_WIN_RIGHT: gl.constexpr,
):
    """Load subgroup ``sg`` K-scale/valid-bias from MODE 1 meta SMEM and scale+mask QK."""
    ks_e, ks_o = lds_v2_f32(ks_rd, sg * 32)
    vb_e, vb_o = lds_v2_f32(vb_rd, sg * 32)
    # Callers fold ``-tid4 * 2`` into ``rel_lo/rel_hi`` so ``tok_even`` stays a compile-time
    # immediate (eliminating 16 LICM-hoisted ``tid4 * 2 + const`` registers).
    tok_even: gl.constexpr = sub * 32 + sg * 8
    return _scale_mask_qk4(
        qk, q_scale0, q_scale1, ks_e, ks_o, vb_e, vb_o, tok_even,
        rel_lo0, rel_hi0, rel_lo1, rel_hi1, HAS_WINDOW, HAS_WIN_LEFT, HAS_WIN_RIGHT,
    )  # fmt: skip


@gluon.jit
def _m1_mask_union_sg(
    scores, um_rd, row0_bit, row1_bit, sg: gl.constexpr, MASK_WORDS: gl.constexpr
):
    """Apply MODE 1 per-token union+window bitmasks loaded from SMEM to 4 subgroup scores."""
    neg_inf = -float("inf")
    s0, s1, s2, s3 = scores
    if MASK_WORDS == 4:
        um_e, um_o = lds_v2_u32(um_rd, sg * 32)
        s0 = gl.where((um_e & row0_bit) != 0, s0, neg_inf)
        s1 = gl.where((um_o & row0_bit) != 0, s1, neg_inf)
        s2 = gl.where((um_e & row1_bit) != 0, s2, neg_inf)
        s3 = gl.where((um_o & row1_bit) != 0, s3, neg_inf)
    else:
        um = lds_u32(um_rd, sg * 16)
        s0 = gl.where((um & row0_bit) != 0, s0, neg_inf)
        s1 = gl.where((um & (row0_bit << 16)) != 0, s1, neg_inf)
        s2 = gl.where((um & row1_bit) != 0, s2, neg_inf)
        s3 = gl.where((um & (row1_bit << 16)) != 0, s3, neg_inf)
    sched_barrier()
    return s0, s1, s2, s3


@gluon.jit
def _m1_scale_mask_subtile(
    qk0,
    qk1,
    qk2,
    qk3,
    q_scale0,
    q_scale1,
    meta_addr,
    tid4,
    rel_lo0,
    rel_hi0,
    rel_lo1,
    rel_hi1,
    row0_bit,
    row1_bit,
    sub: gl.constexpr,
    KS_OFF: gl.constexpr,
    VB_OFF: gl.constexpr,
    UM_OFF: gl.constexpr,
    HAS_WINDOW: gl.constexpr,
    HAS_WIN_LEFT: gl.constexpr,
    HAS_WIN_RIGHT: gl.constexpr,
    HAS_UNION_MASK: gl.constexpr,
    MASK_WORDS: gl.constexpr,
):
    """Scale, window-mask, and optional union-mask one 32-token subtile of INT32 QK scores."""
    ks_rd = meta_addr + (KS_OFF + sub * 128) + tid4 * 8
    vb_rd = meta_addr + (VB_OFF + sub * 128) + tid4 * 8
    s0 = _m1_scale_sg(
        qk0, q_scale0, q_scale1, ks_rd, vb_rd, rel_lo0, rel_hi0, rel_lo1, rel_hi1,
        sub, 0, HAS_WINDOW, HAS_WIN_LEFT, HAS_WIN_RIGHT,
    )  # fmt: skip
    s1 = _m1_scale_sg(
        qk1, q_scale0, q_scale1, ks_rd, vb_rd, rel_lo0, rel_hi0, rel_lo1, rel_hi1,
        sub, 1, HAS_WINDOW, HAS_WIN_LEFT, HAS_WIN_RIGHT,
    )  # fmt: skip
    s2 = _m1_scale_sg(
        qk2, q_scale0, q_scale1, ks_rd, vb_rd, rel_lo0, rel_hi0, rel_lo1, rel_hi1,
        sub, 2, HAS_WINDOW, HAS_WIN_LEFT, HAS_WIN_RIGHT,
    )  # fmt: skip
    s3 = _m1_scale_sg(
        qk3, q_scale0, q_scale1, ks_rd, vb_rd, rel_lo0, rel_hi0, rel_lo1, rel_hi1,
        sub, 3, HAS_WINDOW, HAS_WIN_LEFT, HAS_WIN_RIGHT,
    )  # fmt: skip
    if HAS_UNION_MASK:
        um_rd = meta_addr + (
            (UM_OFF + sub * 128) + tid4 * 8 if MASK_WORDS == 4 else (UM_OFF + sub * 64) + tid4 * 4
        )
        s0 = _m1_mask_union_sg(s0, um_rd, row0_bit, row1_bit, 0, MASK_WORDS)
        s1 = _m1_mask_union_sg(s1, um_rd, row0_bit, row1_bit, 1, MASK_WORDS)
        s2 = _m1_mask_union_sg(s2, um_rd, row0_bit, row1_bit, 2, MASK_WORDS)
        s3 = _m1_mask_union_sg(s3, um_rd, row0_bit, row1_bit, 3, MASK_WORDS)
    return s0, s1, s2, s3


@gluon.jit
def _m1_subtile_row_max(s0, s1, s2, s3):
    """Return local ``(max_row0, max_row1)`` across one 32-token score subtile."""
    m0 = gl.maximum(
        gl.maximum(gl.maximum(s0[0], s0[1]), gl.maximum(s1[0], s1[1])),
        gl.maximum(gl.maximum(s2[0], s2[1]), gl.maximum(s3[0], s3[1])),
    )
    m1 = gl.maximum(
        gl.maximum(gl.maximum(s0[2], s0[3]), gl.maximum(s1[2], s1[3])),
        gl.maximum(gl.maximum(s2[2], s2[3]), gl.maximum(s3[2], s3[3])),
    )
    return m0, m1


@gluon.jit
def _chain_pv_ldm_addr(addr, acc, zero_mask):
    """Order the next kpair's ``ldmatrix`` after ``acc`` updates using a runtime-zero mask."""
    dep = (
        acc[0].to(gl.int32, bitcast=True)
        ^ acc[4].to(gl.int32, bitcast=True)
        ^ acc[8].to(gl.int32, bitcast=True)
        ^ acc[12].to(gl.int32, bitcast=True)
    )
    return addr ^ (dep & zero_mask)


@gluon.jit
def _m1_pv_update_kpair_64tok(
    acc_kp,
    p_a0,
    p_a1,
    p_a2,
    p_a3,
    p_b0,
    p_b1,
    p_b2,
    p_b3,
    k_ldm_addr,
    old_w0,
    old_w1,
    pv_sc0,
    pv_sc1,
    zero_i32,
    V_SMEM_OFF: gl.constexpr,
    kp: gl.constexpr,
):
    """Accumulate 64-token INT32 PV via ``ldmatrix.x4`` and fuse into 16 FP32 accumulators once."""
    va0, va1, vb0, vb1 = ldmatrix_x4_shared(k_ldm_addr, V_SMEM_OFF + 0 + kp * 1024 + 0)
    pva0 = mma_m16n8k32_u8s8(
        p_a0, p_a1, p_a2, p_a3, va0, va1, zero_i32, zero_i32, zero_i32, zero_i32
    )
    wa0, wa1, wb0, wb1 = ldmatrix_x4_shared(k_ldm_addr, V_SMEM_OFF + 4096 + kp * 1024 + 0)
    pvb0 = mma_m16n8k32_u8s8(
        p_a0, p_a1, p_a2, p_a3, vb0, vb1, zero_i32, zero_i32, zero_i32, zero_i32
    )
    pva0 = mma_m16n8k32_u8s8(p_b0, p_b1, p_b2, p_b3, wa0, wa1, pva0[0], pva0[1], pva0[2], pva0[3])
    pvb0 = mma_m16n8k32_u8s8(p_b0, p_b1, p_b2, p_b3, wb0, wb1, pvb0[0], pvb0[1], pvb0[2], pvb0[3])
    na0, na1, na2, na3 = acc4_update_inplace(
        acc_kp[0], acc_kp[1], acc_kp[2], acc_kp[3],
        pva0[0], pva0[1], pva0[2], pva0[3], old_w0, old_w1, pv_sc0, pv_sc1,
    )  # fmt: skip
    nb0, nb1, nb2, nb3 = acc4_update_inplace(
        acc_kp[4], acc_kp[5], acc_kp[6], acc_kp[7],
        pvb0[0], pvb0[1], pvb0[2], pvb0[3], old_w0, old_w1, pv_sc0, pv_sc1,
    )  # fmt: skip
    sched_barrier()

    va2, va3, vb2, vb3 = ldmatrix_x4_shared(k_ldm_addr, V_SMEM_OFF + 0 + kp * 1024 + 512)
    pva1 = mma_m16n8k32_u8s8(
        p_a0, p_a1, p_a2, p_a3, va2, va3, zero_i32, zero_i32, zero_i32, zero_i32
    )
    wa2, wa3, wb2, wb3 = ldmatrix_x4_shared(k_ldm_addr, V_SMEM_OFF + 4096 + kp * 1024 + 512)
    pvb1 = mma_m16n8k32_u8s8(
        p_a0, p_a1, p_a2, p_a3, vb2, vb3, zero_i32, zero_i32, zero_i32, zero_i32
    )
    pva1 = mma_m16n8k32_u8s8(p_b0, p_b1, p_b2, p_b3, wa2, wa3, pva1[0], pva1[1], pva1[2], pva1[3])
    pvb1 = mma_m16n8k32_u8s8(p_b0, p_b1, p_b2, p_b3, wb2, wb3, pvb1[0], pvb1[1], pvb1[2], pvb1[3])
    nc0, nc1, nc2, nc3 = acc4_update_inplace(
        acc_kp[8], acc_kp[9], acc_kp[10], acc_kp[11],
        pva1[0], pva1[1], pva1[2], pva1[3], old_w0, old_w1, pv_sc0, pv_sc1,
    )  # fmt: skip
    nd0, nd1, nd2, nd3 = acc4_update_inplace(
        acc_kp[12], acc_kp[13], acc_kp[14], acc_kp[15],
        pvb1[0], pvb1[1], pvb1[2], pvb1[3], old_w0, old_w1, pv_sc0, pv_sc1,
    )  # fmt: skip
    sched_barrier()
    return (na0, na1, na2, na3, nb0, nb1, nb2, nb3, nc0, nc1, nc2, nc3, nd0, nd1, nd2, nd3)


@gluon.jit
def _trellis_prefill_m1_nvidia_kernel(
    q_int8_ptr,  # [B, H_eff, M_pad, D] int8
    q_scale_ptr,  # [B, H_eff, M_pad] fp32 (pre-scaled by sm_scale * LOG2E)
    k_bs_ptr,  # [num_pool_pages, Hkv, PAGE_TOK, K_WPB] uint32
    k_seed_ptr,  # [num_pool_pages, Hkv, PAGE_TOK] uint16
    k_scale_ptr,  # [num_pool_pages, Hkv, PAGE_TOK] fp32
    v_bs_ptr,  # [num_pool_pages, Hkv, PAGE_TOK, V_WPB] uint32
    v_seed_ptr,  # [num_pool_pages, Hkv, PAGE_TOK] uint16
    v_scale_ptr,  # [num_pool_pages, Hkv, PAGE_TOK] fp32
    page_table_ptr,  # [B, max_pages] int32 (dummy when not HAS_PAGE_TABLE)
    num_pages_ptr,  # [B] int32
    blk_table_ptr,  # [B, (Hkv,) (Q,) max_blocks] int32 (dummy when not IS_SPARSE_BLK4)
    num_blocks_ptr,  # [B] or [B, Q] or [B, (Hkv,) n_groups] int32
    tail_len_ptr,  # [B] int32 (dummy when not HAS_TAIL_LEN)
    q_offsets_ptr,  # [B] int32 (dummy when not HAS_Q_OFFSETS)
    union_mask_ptr,  # [B, (Hkv,) n_groups, u_cap, MASK_WORDS] int32
    union_cnt_ptr,  # [B, (Hkv,) n_groups] int32 (unused in MODE 1)
    out_rot_ptr,  # [B, H_eff, split_k, M_pad, D] fp32
    lse_ptr,  # [B, H_eff, split_k, M_pad] fp32 (base-2 log)
    k_bs_s0,
    k_sd_s0,
    k_sc_s0,
    v_bs_s0,
    v_sd_s0,
    v_sc_s0,
    pt_sb,
    pt_sp,
    bt_s0,
    bt_s1,
    bt_sq,
    nb_sb,
    nb_sh,
    nb_sq,
    seq_q,
    M_pad,
    num_pool_pages,
    max_pages,
    max_blocks,
    tail_cap,
    window_left,
    window_right,
    q_offset_scalar,
    split_k,
    H_eff,
    n_union_groups,
    GQA: gl.constexpr,
    PACK_GQA: gl.constexpr,
    HAS_PAGE_TABLE: gl.constexpr,
    IS_SPARSE_BLK4: gl.constexpr,
    SPARSE_PER_HEAD: gl.constexpr,
    SPARSE_PER_QUERY: gl.constexpr,
    HAS_Q_OFFSETS: gl.constexpr,
    HAS_WIN_LEFT: gl.constexpr,
    HAS_WIN_RIGHT: gl.constexpr,
    HAS_TAIL_LEN: gl.constexpr,
    BLOCK_M: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    PAGE_TOK: gl.constexpr,
    K_BPW: gl.constexpr,
    V_BPW: gl.constexpr,
    HAS_UNION_MASK: gl.constexpr = False,
    SPARSE_GROUP_Q: gl.constexpr = 1,
    IS_FALLBACK_M0: gl.constexpr = False,
    FALLBACK_M_PAD: gl.constexpr = 1,
):
    """MODE 1 cooperative 64-token kernel with producer V-transpose, ``ldmatrix.x4``, fused PV."""
    _ = (union_cnt_ptr, n_union_groups, IS_FALLBACK_M0, FALLBACK_M_PAD)
    SPLIT_D: gl.constexpr = HEAD_DIM == 256
    MASK_WORDS: gl.constexpr = 4 if SPARSE_GROUP_Q > 16 else 2
    HAS_WINDOW: gl.constexpr = (not IS_SPARSE_BLK4) and (HAS_WIN_LEFT or HAS_WIN_RIGHT)
    HAS_SPARSE_WINDOW: gl.constexpr = (
        (not HAS_UNION_MASK) and IS_SPARSE_BLK4 and (HAS_WIN_LEFT or HAS_WIN_RIGHT)
    )
    M_BLOCKS_PER_Q: gl.constexpr = (GQA + BLOCK_M - 1) // BLOCK_M
    THREADS: gl.constexpr = NUM_WARPS * 32
    TILE_TOK: gl.constexpr = 64
    TILE_BLKS4: gl.constexpr = 16
    N_STAGE_PASSES: gl.constexpr = 1 if ((not SPLIT_D) and (NUM_WARPS == 8)) else 2
    K_WPB: gl.constexpr = (K_BPW * HEAD_DIM) // 32
    V_WPB: gl.constexpr = (V_BPW * HEAD_DIM) // 32
    BLKS4_PER_PAGE: gl.constexpr = PAGE_TOK // 4
    SUB_BYTES: gl.constexpr = 4096
    K_HALF_BYTES: gl.constexpr = 8192
    V_SMEM_OFF: gl.constexpr = 16384 if SPLIT_D else 8192
    QK_EXCH_OFF: gl.constexpr = 32768
    META_SMEM_OFF: gl.constexpr = 49152 if SPLIT_D else 16384

    m_block = gl.program_id(0)
    bh_eff = gl.program_id(1)
    split_id = gl.program_id(2)

    b = bh_eff // H_eff
    h_eff = bh_eff % H_eff
    h_kv = h_eff if PACK_GQA else (h_eff // GQA)
    q_idx = (
        (m_block if M_BLOCKS_PER_Q == 1 else (m_block // M_BLOCKS_PER_Q))
        if (IS_SPARSE_BLK4 and SPARSE_PER_QUERY)
        else 0
    )

    if HAS_UNION_MASK:
        nb_off_u = (
            b.to(gl.int64) * nb_sb
            + (h_kv.to(gl.int64) * nb_sh if SPARSE_PER_HEAD else 0)
            + q_idx.to(gl.int64) * nb_sq
        )
        raw_nb_u = gl.load(num_blocks_ptr + nb_off_u).to(gl.int32)
        if raw_nb_u < 0:
            return

    layout: gl.constexpr = gl.BlockedLayout([1], [32], [NUM_WARPS], [0])
    tid = gl.arange(0, THREADS, layout).to(gl.int32)
    warp_id = tid >> 5
    lane = tid & 31
    gid = lane >> 2
    tid4 = lane & 3
    g_lo = gid & 3
    g_hi = gid >> 2

    zero_i32 = gl.zeros([THREADS], gl.int32, layout)
    zero_u32 = zero_i32.to(gl.uint32)
    zero_f32 = gl.zeros([THREADS], gl.float32, layout)

    d_half = (warp_id >> 2) if SPLIT_D else zero_i32
    m_warp = (warp_id & 3) if SPLIT_D else warp_id

    row_in_blk0 = m_warp * 16 + gid
    row_in_blk1 = row_in_blk0 + 8
    q_row0 = m_block * BLOCK_M + row_in_blk0
    q_row1 = q_row0 + 8

    if HAS_UNION_MASK:
        active_items = gl.maximum(0, gl.minimum(raw_nb_u, max_blocks))
        total_tiles_u = (active_items + TILE_BLKS4 - 1) // TILE_BLKS4
        tiles_per_split_u = (total_tiles_u + split_k - 1) // split_k
        t_start = split_id * tiles_per_split_u
        t_end = gl.minimum(t_start + tiles_per_split_u, total_tiles_u)
        k_lo0, k_lo1, k_hi0, k_hi1 = zero_i32, zero_i32, zero_i32, zero_i32
    else:
        active_items, t_start, t_end, k_lo0, k_lo1, k_hi0, k_hi1 = _compute_tile_window_bounds(
            b, q_idx, m_block, split_id, q_row0, q_row1, zero_i32,
            num_pages_ptr, num_blocks_ptr, tail_len_ptr, nb_sb, nb_sq,
            seq_q, max_pages, max_blocks, tail_cap, window_left, window_right, split_k,
            GQA, PACK_GQA, IS_SPARSE_BLK4, SPARSE_PER_QUERY,
            HAS_WINDOW, HAS_WIN_LEFT, HAS_WIN_RIGHT, HAS_TAIL_LEN,
            BLOCK_M, TILE_TOK, TILE_BLKS4, PAGE_TOK,
        )  # fmt: skip
        if HAS_WINDOW:
            lane_tok_off = tid4 * 2
            if HAS_WIN_LEFT:
                k_lo0 = k_lo0 - lane_tok_off
                k_lo1 = k_lo1 - lane_tok_off
            if HAS_WIN_RIGHT:
                k_hi0 = k_hi0 - lane_tok_off
                k_hi1 = k_hi1 - lane_tok_off

    sp_blk_lo, sp_rem_lo, sp_blk_hi, sp_rem_hi = _compute_sparse_window_bounds(
        b, q_idx, q_offsets_ptr, q_offset_scalar, window_left, window_right,
        HAS_SPARSE_WINDOW, HAS_Q_OFFSETS, HAS_WIN_LEFT, HAS_WIN_RIGHT,
    )  # fmt: skip

    if HAS_UNION_MASK:
        ql0 = row_in_blk0 // GQA
        ql1 = row_in_blk1 // GQA
        row0_bit = gl.where(ql0 < SPARSE_GROUP_Q, (1 << gl.minimum(ql0, 31)).to(gl.uint32), 0)
        row1_bit = gl.where(ql1 < SPARSE_GROUP_Q, (1 << gl.minimum(ql1, 31)).to(gl.uint32), 0)
    else:
        row0_bit = zero_u32
        row1_bit = zero_u32

    META_STRIDE: gl.constexpr = TILE_TOK * 4
    KS_OFF: gl.constexpr = 0
    VS_OFF: gl.constexpr = META_STRIDE
    VB_OFF: gl.constexpr = 2 * META_STRIDE
    VM_OFF: gl.constexpr = 3 * META_STRIDE
    UM_OFF: gl.constexpr = 1152 if SPLIT_D else (4 * META_STRIDE)

    # Single power-of-2 shared-memory allocation (uniform 64-token tiles across all MODE 1 tiers):
    # - D=128 (4w bm=64 & 8w bm=128): 32 KB (8 KB K + 8 KB transposed V + meta/union/sink).
    # - D=256 (8w bm=64 Split-D):     64 KB (16 KB K + 16 KB V + 16 KB QK exch + meta/union/sink).
    SMEM_WORDS: gl.constexpr = 16384 if SPLIT_D else 8192
    smem = gl.allocate_shared_memory(gl.uint32, [SMEM_WORDS], _ID_SHARED)
    smem_addr = shared_address(smem)
    meta_addr = smem_addr + META_SMEM_OFF
    UM_BYTES: gl.constexpr = TILE_TOK * (4 if MASK_WORDS == 4 else 2)
    SINK_OFF: gl.constexpr = UM_OFF + UM_BYTES

    bh_row0 = bh_eff.to(gl.int64) * M_pad + q_row0.to(gl.int64)
    q_scale0 = gl.load(q_scale_ptr + bh_row0)
    q_scale1 = gl.load(q_scale_ptr + bh_row0 + 8)

    q_tile_ptr = q_int8_ptr.to(gl.pointer_type(gl.uint32)) + (
        bh_eff.to(gl.int64) * M_pad + m_block.to(gl.int64) * BLOCK_M
    ) * (HEAD_DIM // 4)
    q_base_ptr = q_tile_ptr + (
        (m_warp * 16 + gid) * (HEAD_DIM // 4) + (d_half * 32 if SPLIT_D else 0) + tid4
    ).to(gl.int64)
    q0_0, q0_1, q0_2, q0_3 = _load_q_chunk(q_base_ptr, 0, HEAD_DIM)
    q1_0, q1_1, q1_2, q1_3 = _load_q_chunk(q_base_ptr, 1, HEAD_DIM)
    q2_0, q2_1, q2_2, q2_3 = _load_q_chunk(q_base_ptr, 2, HEAD_DIM)
    q3_0, q3_1, q3_2, q3_3 = _load_q_chunk(q_base_ptr, 3, HEAD_DIM)

    acc0 = (zero_f32,) * 16
    acc1 = (zero_f32,) * 16
    acc2 = (zero_f32,) * 16
    acc3 = (zero_f32,) * 16

    running_max0 = gl.full([THREADS], -float("inf"), gl.float32, layout)
    running_max1 = gl.full([THREADS], -float("inf"), gl.float32, layout)
    running_denom0 = zero_f32
    running_denom1 = zero_f32

    pt_row = page_table_ptr + b.to(gl.int64) * pt_sb
    bt_row = (
        blk_table_ptr
        + b.to(gl.int64) * bt_s0
        + (h_kv.to(gl.int64) * bt_s1 if (IS_SPARSE_BLK4 and SPARSE_PER_HEAD) else 0)
        + (q_idx.to(gl.int64) * bt_sq if (IS_SPARSE_BLK4 and SPARSE_PER_QUERY) else 0)
    )
    um_row = (
        union_mask_ptr
        + (
            b.to(gl.int64) * bt_s0
            + (h_kv.to(gl.int64) * bt_s1 if (HAS_UNION_MASK and SPARSE_PER_HEAD) else 0)
            + (q_idx.to(gl.int64) * bt_sq if HAS_UNION_MASK else 0)
        )
        * MASK_WORDS
    )

    k_half_off = (d_half * K_HALF_BYTES) if SPLIT_D else zero_i32
    m_idx = lane >> 3
    r_idx = lane & 7
    row_ldm = (m_idx >> 1) * 8 + r_idx
    half_ldm = (m_idx & 1) ^ (r_idx >> 2)
    # One shared ldmatrix.x4 address serves both K (at +0/+4096) and transposed V (+V_SMEM_OFF).
    k_ldm_addr = smem_addr + k_half_off + row_ldm * 32 + half_ldm * 16

    if N_STAGE_PASSES == 1:
        sub_w = warp_id >> 2
        w_sub = warp_id & 3
        tok_w_base = warp_id * 8 + gid
        kv_st_base = smem_addr + sub_w * SUB_BYTES
    else:
        w_sub = m_warp
        tok_w_base = m_warp * 8 + gid
        kv_st_base = smem_addr + k_half_off
    tok_in_sub = w_sub * 8 + gid
    if K_BPW == 4:
        k_st = kv_st_base + tid4 * 1024 + tok_in_sub * 32 + g_hi * 16
    else:
        k_st = kv_st_base + tok_in_sub * 32 + g_hi * 16 + tid4 * 4
    if V_BPW == 4:
        v_st = (
            kv_st_base
            + V_SMEM_OFF
            + tid4 * 1024
            + g_lo * 32
            + (w_sub >> 1) * 16
            + (g_hi * 2 + (w_sub & 1)) * 4
        )
    else:
        v_st = (
            kv_st_base
            + V_SMEM_OFF
            + (tid4 * 4 + g_lo) * 32
            + ((w_sub >> 1) ^ (tid4 & 1)) * 16
            + (g_hi * 2 + (w_sub & 1)) * 4
        )

    OVERLAP_V_LOAD: gl.constexpr = (K_BPW <= 4) and (V_BPW <= 4)
    PREFETCH_NEXT: gl.constexpr = (
        (K_BPW <= 4) and (V_BPW <= 4) and (not (SPLIT_D and HAS_UNION_MASK))
    )

    if PREFETCH_NEXT:
        if t_start < t_end:
            cur_pid, cur_tip, cur_val, cur_um = _m1_prefetch_tok_meta(
                t_start, tok_w_base, active_items, num_pool_pages, max_pages,
                pt_row, pt_sp, bt_row, um_row, sp_blk_lo, sp_rem_lo, sp_blk_hi, sp_rem_hi,
                zero_u32, TILE_TOK, TILE_BLKS4, PAGE_TOK, BLKS4_PER_PAGE,
                IS_SPARSE_BLK4, HAS_PAGE_TABLE, HAS_SPARSE_WINDOW, HAS_WIN_LEFT, HAS_WIN_RIGHT,
                HAS_UNION_MASK, MASK_WORDS,
            )  # fmt: skip
            cur_ks, cur_vs, cur_kb, cur_vb = _m1_prefetch_kv_payload(
                cur_pid, cur_tip, cur_val, h_kv,
                k_scale_ptr, v_scale_ptr, k_seed_ptr, v_seed_ptr, k_bs_ptr, v_bs_ptr,
                k_sc_s0, v_sc_s0, k_sd_s0, v_sd_s0, k_bs_s0, v_bs_s0, d_half, tid4,
                PAGE_TOK, K_WPB, V_WPB, K_BPW, V_BPW, SPLIT_D,
            )  # fmt: skip
        else:
            cur_val = zero_i32 != 0
            cur_um = zero_u32
            cur_ks, cur_vs = zero_f32, zero_f32
            cur_kb = _zero_burst_le4(zero_u32, K_BPW)
            cur_vb = _zero_burst_le4(zero_u32, V_BPW)

    for tile_idx in range(t_start, t_end):
        if PREFETCH_NEXT:
            g_lo_s = (lane >> 2) & 3
            if N_STAGE_PASSES == 1:
                _m1_store_stage_meta(
                    tok_w_base, cur_val, cur_um, cur_ks, cur_vs, d_half, lane, tid4,
                    meta_addr, SPLIT_D, HAS_UNION_MASK, MASK_WORDS,
                    KS_OFF, VS_OFF, VB_OFF, VM_OFF, UM_OFF, SINK_OFF,
                )  # fmt: skip
                _m1_decode_store_k_16b_smem(_unpack_burst_le4(cur_kb, K_BPW), tid4, k_st, K_BPW)
                _m1_decode_transpose_store_v_smem(
                    _unpack_burst_le4(cur_vb, V_BPW), tid4, g_lo_s, v_st, V_BPW
                )
            else:
                # 4-step pipelined 2-pass Stage 1:
                #   Pass 0 K decode hides Pass 1 Hop 1 (page/block table);
                #   Pass 0 V decode hides Pass 1 K scales+burst;
                #   Pass 1 K decode hides Pass 1 V burst (cur_vb & p1_vb stay disjoint -> -5 regs).
                _m1_store_stage_meta(
                    tok_w_base, cur_val, cur_um, cur_ks, cur_vs, d_half, lane, tid4,
                    meta_addr, SPLIT_D, HAS_UNION_MASK, MASK_WORDS,
                    KS_OFF, VS_OFF, VB_OFF, VM_OFF, UM_OFF, SINK_OFF,
                )  # fmt: skip
                p1_pid, p1_tip, p1_val, p1_um = _m1_prefetch_tok_meta(
                    tile_idx, tok_w_base + 32, active_items, num_pool_pages, max_pages,
                    pt_row, pt_sp, bt_row, um_row, sp_blk_lo, sp_rem_lo, sp_blk_hi, sp_rem_hi,
                    zero_u32, TILE_TOK, TILE_BLKS4, PAGE_TOK, BLKS4_PER_PAGE,
                    IS_SPARSE_BLK4, HAS_PAGE_TABLE, HAS_SPARSE_WINDOW, HAS_WIN_LEFT, HAS_WIN_RIGHT,
                    HAS_UNION_MASK, MASK_WORDS,
                )  # fmt: skip
                _m1_decode_store_k_16b_smem(_unpack_burst_le4(cur_kb, K_BPW), tid4, k_st, K_BPW)
                is_last_d_s = d_half == 1
                h_kv64_s = h_kv.to(gl.int64)
                h_meta_s = h_kv64_s * PAGE_TOK
                p1_p64, p1_t64 = p1_pid.to(gl.int64), p1_tip.to(gl.int64)
                p1_ks = gl.load(
                    k_scale_ptr + p1_p64 * k_sc_s0 + h_meta_s + p1_t64, mask=p1_val, other=0.0
                )
                p1_vs = gl.load(
                    v_scale_ptr + p1_p64 * v_sc_s0 + h_meta_s + p1_t64, mask=p1_val, other=0.0
                )
                p1_kb = _m1_load_kv_burst(
                    k_seed_ptr, k_bs_ptr, k_sd_s0, k_bs_s0, p1_p64, p1_t64, h_kv64_s, h_meta_s,
                    p1_val, d_half, is_last_d_s, tid4, SPLIT_D, PAGE_TOK, K_WPB, K_BPW,
                )  # fmt: skip
                _m1_decode_transpose_store_v_smem(
                    _unpack_burst_le4(cur_vb, V_BPW), tid4, g_lo_s, v_st, V_BPW
                )
                p1_vb = _m1_load_kv_burst(
                    v_seed_ptr, v_bs_ptr, v_sd_s0, v_bs_s0, p1_p64, p1_t64, h_kv64_s, h_meta_s,
                    p1_val, d_half, is_last_d_s, tid4, SPLIT_D, PAGE_TOK, V_WPB, V_BPW,
                )  # fmt: skip
                _m1_store_stage_meta(
                    tok_w_base + 32, p1_val, p1_um, p1_ks, p1_vs, d_half, lane, tid4,
                    meta_addr, SPLIT_D, HAS_UNION_MASK, MASK_WORDS,
                    KS_OFF, VS_OFF, VB_OFF, VM_OFF, UM_OFF, SINK_OFF,
                )  # fmt: skip
                _m1_decode_store_k_16b_smem(p1_kb, tid4, k_st + SUB_BYTES, K_BPW)
                _m1_decode_transpose_store_v_smem(p1_vb, tid4, g_lo_s, v_st + SUB_BYTES, V_BPW)
        elif N_STAGE_PASSES == 1:
            _m1_stage_8tok_pass(
                tile_idx, tok_w_base, active_items, num_pool_pages, max_pages,
                pt_row, pt_sp, bt_row, um_row, sp_blk_lo, sp_rem_lo, sp_blk_hi, sp_rem_hi, h_kv,
                k_scale_ptr, v_scale_ptr, k_seed_ptr, v_seed_ptr, k_bs_ptr, v_bs_ptr,
                k_sc_s0, v_sc_s0, k_sd_s0, v_sd_s0, k_bs_s0, v_bs_s0,
                d_half, lane, tid4, meta_addr,
                k_st, v_st, zero_u32,
                TILE_TOK, TILE_BLKS4, PAGE_TOK, BLKS4_PER_PAGE,
                K_WPB, V_WPB, K_BPW, V_BPW, SPLIT_D, IS_SPARSE_BLK4, HAS_PAGE_TABLE,
                HAS_SPARSE_WINDOW, HAS_WIN_LEFT, HAS_WIN_RIGHT, HAS_UNION_MASK, MASK_WORDS,
                OVERLAP_V_LOAD, KS_OFF, VS_OFF, VB_OFF, VM_OFF, UM_OFF, SINK_OFF,
            )  # fmt: skip
        else:
            # Runtime 2-pass loop prevents ptxas from overlapping pass 1 loads across pass 0
            # stores (saving ~50 regs so bm=64 4w and D=256 Split-D compile spill-free).
            for pass_i in range(2):
                p_off = pass_i * SUB_BYTES
                _m1_stage_8tok_pass(
                    tile_idx, tok_w_base + pass_i * 32, active_items, num_pool_pages, max_pages,
                    pt_row, pt_sp, bt_row, um_row, sp_blk_lo, sp_rem_lo, sp_blk_hi, sp_rem_hi, h_kv,
                    k_scale_ptr, v_scale_ptr, k_seed_ptr, v_seed_ptr, k_bs_ptr, v_bs_ptr,
                    k_sc_s0, v_sc_s0, k_sd_s0, v_sd_s0, k_bs_s0, v_bs_s0,
                    d_half, lane, tid4, meta_addr,
                    k_st + p_off, v_st + p_off, zero_u32,
                    TILE_TOK, TILE_BLKS4, PAGE_TOK, BLKS4_PER_PAGE,
                    K_WPB, V_WPB, K_BPW, V_BPW, SPLIT_D, IS_SPARSE_BLK4, HAS_PAGE_TABLE,
                    HAS_SPARSE_WINDOW, HAS_WIN_LEFT, HAS_WIN_RIGHT, HAS_UNION_MASK, MASK_WORDS,
                    OVERLAP_V_LOAD, KS_OFF, VS_OFF, VB_OFF, VM_OFF, UM_OFF, SINK_OFF,
                )  # fmt: skip
        gl.barrier()

        tile_k_base = tile_idx * TILE_TOK
        rel_lo0 = k_lo0 - tile_k_base if HAS_WIN_LEFT else zero_i32
        rel_lo1 = k_lo1 - tile_k_base if HAS_WIN_LEFT else zero_i32
        rel_hi0 = k_hi0 - tile_k_base if HAS_WIN_RIGHT else zero_i32
        rel_hi1 = k_hi1 - tile_k_base if HAS_WIN_RIGHT else zero_i32

        qk0, qk1, qk2, qk3 = _m1_qk_subtile(
            q0_0, q0_1, q0_2, q0_3, q1_0, q1_1, q1_2, q1_3,
            q2_0, q2_1, q2_2, q2_3, q3_0, q3_1, q3_2, q3_3,
            k_ldm_addr, zero_i32, 0,
        )  # fmt: skip
        if SPLIT_D:
            # Store subtile-0 partial QK into disjoint QK_EXCH [32768..49151] so qk0..qk3 die
            # before subtile-1 QK runs; K [0..16383] is then reused for subtile-1 exchange.
            st_qk0 = smem_addr + QK_EXCH_OFF + d_half * 8192 + m_warp * 2048 + lane * 4
            rd_qk0 = smem_addr + QK_EXCH_OFF + (1 - d_half) * 8192 + m_warp * 2048 + lane * 4
            _store_qk4_smem(st_qk0, qk0, 0)
            _store_qk4_smem(st_qk0, qk1, 512)
            _store_qk4_smem(st_qk0, qk2, 1024)
            _store_qk4_smem(st_qk0, qk3, 1536)
            sched_barrier()
            qk4, qk5, qk6, qk7 = _m1_qk_subtile(
                q0_0, q0_1, q0_2, q0_3, q1_0, q1_1, q1_2, q1_3,
                q2_0, q2_1, q2_2, q2_3, q3_0, q3_1, q3_2, q3_3,
                k_ldm_addr, zero_i32, SUB_BYTES,
            )  # fmt: skip
            gl.barrier()
            st_qk1 = st_qk0 - QK_EXCH_OFF
            rd_qk1 = rd_qk0 - QK_EXCH_OFF
            _store_qk4_smem(st_qk1, qk4, 0)
            _store_qk4_smem(st_qk1, qk5, 512)
            _store_qk4_smem(st_qk1, qk6, 1024)
            _store_qk4_smem(st_qk1, qk7, 1536)
            sched_barrier()
            s0, s1, s2, s3 = _m1_scale_mask_subtile(
                _sum_qk4_from_smem(st_qk0, rd_qk0, 0),
                _sum_qk4_from_smem(st_qk0, rd_qk0, 512),
                _sum_qk4_from_smem(st_qk0, rd_qk0, 1024),
                _sum_qk4_from_smem(st_qk0, rd_qk0, 1536),
                q_scale0, q_scale1, meta_addr, tid4,
                rel_lo0, rel_hi0, rel_lo1, rel_hi1, row0_bit, row1_bit,
                0, KS_OFF, VB_OFF, UM_OFF, HAS_WINDOW, HAS_WIN_LEFT, HAS_WIN_RIGHT,
                HAS_UNION_MASK, MASK_WORDS,
            )  # fmt: skip
            gl.barrier()
            s4, s5, s6, s7 = _m1_scale_mask_subtile(
                _sum_qk4_from_smem(st_qk1, rd_qk1, 0),
                _sum_qk4_from_smem(st_qk1, rd_qk1, 512),
                _sum_qk4_from_smem(st_qk1, rd_qk1, 1024),
                _sum_qk4_from_smem(st_qk1, rd_qk1, 1536),
                q_scale0, q_scale1, meta_addr, tid4,
                rel_lo0, rel_hi0, rel_lo1, rel_hi1, row0_bit, row1_bit,
                1, KS_OFF, VB_OFF, UM_OFF, HAS_WINDOW, HAS_WIN_LEFT, HAS_WIN_RIGHT,
                HAS_UNION_MASK, MASK_WORDS,
            )  # fmt: skip
        else:
            s0, s1, s2, s3 = _m1_scale_mask_subtile(
                qk0, qk1, qk2, qk3, q_scale0, q_scale1, meta_addr, tid4,
                rel_lo0, rel_hi0, rel_lo1, rel_hi1, row0_bit, row1_bit,
                0, KS_OFF, VB_OFF, UM_OFF, HAS_WINDOW, HAS_WIN_LEFT, HAS_WIN_RIGHT,
                HAS_UNION_MASK, MASK_WORDS,
            )  # fmt: skip
            qk4, qk5, qk6, qk7 = _m1_qk_subtile(
                q0_0, q0_1, q0_2, q0_3, q1_0, q1_1, q1_2, q1_3,
                q2_0, q2_1, q2_2, q2_3, q3_0, q3_1, q3_2, q3_3,
                k_ldm_addr, zero_i32, SUB_BYTES,
            )  # fmt: skip
            s4, s5, s6, s7 = _m1_scale_mask_subtile(
                qk4, qk5, qk6, qk7, q_scale0, q_scale1, meta_addr, tid4,
                rel_lo0, rel_hi0, rel_lo1, rel_hi1, row0_bit, row1_bit,
                1, KS_OFF, VB_OFF, UM_OFF, HAS_WINDOW, HAS_WIN_LEFT, HAS_WIN_RIGHT,
                HAS_UNION_MASK, MASK_WORDS,
            )  # fmt: skip

        # Runtime-zero data-dependency mask (split_k >= 1 always) keeps Hop 1 out of Stage 2 QK,
        # keeps Hop 2 out of Stage 3 Softmax (so s0..s7 die before 13 prefetch regs go live),
        # and orders each PV kpair's LDSM after the prior kpair's acc update (zero fences/syncs).
        zero_mask = gl.where(split_k < 0, 1, 0).to(gl.int32)

        # Hop 1 next-tile prefetch (page/block-table loads overlapped behind Stage 3 Softmax).
        # Branchless clamp to ``t_end - 1`` avoids two scf.if branches + 12-reg phi MOVs/tile;
        # on the final tile it harmlessly re-reads the already L1/L2-resident last tile.
        if PREFETCH_NEXT:
            next_tile = gl.minimum(tile_idx + 1, t_end - 1) ^ (
                s7[3].to(gl.int32, bitcast=True) & zero_mask
            )
            next_pid, next_tip, cur_val, cur_um = _m1_prefetch_tok_meta(
                next_tile, tok_w_base, active_items, num_pool_pages, max_pages,
                pt_row, pt_sp, bt_row, um_row, sp_blk_lo, sp_rem_lo, sp_blk_hi, sp_rem_hi,
                zero_u32, TILE_TOK, TILE_BLKS4, PAGE_TOK, BLKS4_PER_PAGE,
                IS_SPARSE_BLK4, HAS_PAGE_TABLE, HAS_SPARSE_WINDOW, HAS_WIN_LEFT, HAS_WIN_RIGHT,
                HAS_UNION_MASK, MASK_WORDS,
            )  # fmt: skip

        # Single 64-token online softmax + UINT8 probability packing across both subtiles.
        m_a0, m_a1 = _m1_subtile_row_max(s0, s1, s2, s3)
        m_b0, m_b1 = _m1_subtile_row_max(s4, s5, s6, s7)
        running_max0, old_w0, cur_w0, safe_m0 = _online_softmax_row(
            running_max0, gl.maximum(m_a0, m_b0)
        )
        running_max1, old_w1, cur_w1, safe_m1 = _online_softmax_row(
            running_max1, gl.maximum(m_a1, m_b1)
        )
        vm_rd = meta_addr + VM_OFF
        v_tmax_lo = gl.maximum(
            gl.maximum(lds_f32(vm_rd, 0), lds_f32(vm_rd, 32)),
            gl.maximum(lds_f32(vm_rd, 64), lds_f32(vm_rd, 96)),
        )
        v_tmax_hi = gl.maximum(
            gl.maximum(lds_f32(vm_rd, 128), lds_f32(vm_rd, 160)),
            gl.maximum(lds_f32(vm_rd, 192), lds_f32(vm_rd, 224)),
        )
        v_tmax = gl.maximum(v_tmax_lo, v_tmax_hi)
        inv_v_max = gl.where(v_tmax > 0.0, 255.0 / gl.maximum(v_tmax, 1e-30), 0.0)
        v_ts = v_tmax * (1.0 / 255.0)
        neg_m0 = -safe_m0
        neg_m1 = -safe_m1

        vs_rd = meta_addr + VS_OFF + tid4 * 8
        p_a0, p_a1, p_a2, p_a3, sum0a, sum1a = _pack_softmax_subtile(
            s0, s1, s2, s3, neg_m0, neg_m1, vs_rd, inv_v_max, 0
        )
        sched_barrier()
        p_b0, p_b1, p_b2, p_b3, sum0b, sum1b = _pack_softmax_subtile(
            s4, s5, s6, s7, neg_m0, neg_m1, vs_rd, inv_v_max, 128
        )
        sel_p = gl.where((tid4 & 1) == 0, 0x5410, 0x3276).to(gl.uint32)
        p_a0 = swizzle_p_u8x4_tid4(p_a0, sel_p)
        p_a1 = swizzle_p_u8x4_tid4(p_a1, sel_p)
        p_a2 = swizzle_p_u8x4_tid4(p_a2, sel_p)
        p_a3 = swizzle_p_u8x4_tid4(p_a3, sel_p)
        p_b0 = swizzle_p_u8x4_tid4(p_b0, sel_p)
        p_b1 = swizzle_p_u8x4_tid4(p_b1, sel_p)
        p_b2 = swizzle_p_u8x4_tid4(p_b2, sel_p)
        p_b3 = swizzle_p_u8x4_tid4(p_b3, sel_p)
        running_denom0, running_denom1 = _update_running_denom(
            running_denom0, running_denom1, old_w0, old_w1, sum0a + sum0b, sum1a + sum1b,
            cur_w0, cur_w1,
        )  # fmt: skip
        pv_sc0 = cur_w0 * v_ts
        pv_sc1 = cur_w1 * v_ts
        sched_barrier()

        # Hop 2 next-tile prefetch (scales/seeds/bitstreams overlapped behind Stage 4 PV).
        # Depend on running_denom0/1 so all 32 s0..s7 score regs die before 13 prefetch regs open.
        softmax_done = running_denom0.to(gl.int32, bitcast=True) ^ running_denom1.to(
            gl.int32, bitcast=True
        )
        if PREFETCH_NEXT:
            next_pid_pv = next_pid ^ (softmax_done & zero_mask)
            cur_ks, cur_vs, cur_kb, cur_vb = _m1_prefetch_kv_payload(
                next_pid_pv, next_tip, cur_val, h_kv,
                k_scale_ptr, v_scale_ptr, k_seed_ptr, v_seed_ptr, k_bs_ptr, v_bs_ptr,
                k_sc_s0, v_sc_s0, k_sd_s0, v_sd_s0, k_bs_s0, v_bs_s0, d_half, tid4,
                PAGE_TOK, K_WPB, V_WPB, K_BPW, V_BPW, SPLIT_D,
            )  # fmt: skip

        pv_ldm0 = k_ldm_addr ^ (softmax_done & zero_mask)
        acc0 = _m1_pv_update_kpair_64tok(
            acc0, p_a0, p_a1, p_a2, p_a3, p_b0, p_b1, p_b2, p_b3, pv_ldm0,
            old_w0, old_w1, pv_sc0, pv_sc1, zero_i32, V_SMEM_OFF, 0,
        )  # fmt: skip
        pv_ldm1 = _chain_pv_ldm_addr(pv_ldm0, acc0, zero_mask)
        acc1 = _m1_pv_update_kpair_64tok(
            acc1, p_a0, p_a1, p_a2, p_a3, p_b0, p_b1, p_b2, p_b3, pv_ldm1,
            old_w0, old_w1, pv_sc0, pv_sc1, zero_i32, V_SMEM_OFF, 1,
        )  # fmt: skip
        pv_ldm2 = _chain_pv_ldm_addr(pv_ldm1, acc1, zero_mask)
        acc2 = _m1_pv_update_kpair_64tok(
            acc2, p_a0, p_a1, p_a2, p_a3, p_b0, p_b1, p_b2, p_b3, pv_ldm2,
            old_w0, old_w1, pv_sc0, pv_sc1, zero_i32, V_SMEM_OFF, 2,
        )  # fmt: skip
        pv_ldm3 = _chain_pv_ldm_addr(pv_ldm2, acc2, zero_mask)
        acc3 = _m1_pv_update_kpair_64tok(
            acc3, p_a0, p_a1, p_a2, p_a3, p_b0, p_b1, p_b2, p_b3, pv_ldm3,
            old_w0, old_w1, pv_sc0, pv_sc1, zero_i32, V_SMEM_OFF, 3,
        )  # fmt: skip
        gl.barrier()

    (
        _m_block_e,
        _warp_id_e,
        _lane_e,
        _gid_e,
        tid4_e,
        d_half_e,
        d_off_a,
        _split_base,
        out_row0,
        out_row1,
        lse_row0,
        lse_row1,
    ) = _epilogue_coords(
        split_k, M_pad, BLOCK_M, HEAD_DIM, THREADS, SPLIT_D, True, layout, CONTIGUOUS_D=True
    )
    _store_direct_epilogue(
        out_rot_ptr, lse_ptr, out_row0, out_row1, lse_row0, lse_row1,
        acc0, acc1, acc2, acc3, running_max0, running_max1, running_denom0, running_denom1,
        d_half_e, tid4_e, d_off_a, SPLIT_D, CONTIGUOUS_D=True,
    )  # fmt: skip


__all__ = ["_trellis_prefill_m1_nvidia_kernel"]
