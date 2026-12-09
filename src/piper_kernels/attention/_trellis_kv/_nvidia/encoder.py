"""NVIDIA SM80+ Gluon fused V=1 L=11 (2-6 bpw) Viterbi + paged traceback KV encoder."""

# Gluon/Triton JIT kernels use uppercase constexpr conventions and wide pointer signatures.
# ruff: noqa: ANN001, ANN202, N803, N806, PLR0912, PLR0913, PLR0915, PLR0917
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false, reportOptionalMemberAccess=false, reportUnboundVariable=false

from __future__ import annotations

from functools import partial

import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from piper_kernels._triton.runtime import device_context, device_sm_count
from piper_kernels._triton.targets import AcceleratorTarget

from .._pool import (
    TRELLIS_KV_CIRCULAR_OVERLAP_SPANS,
    TRELLIS_KV_CODE_HASH_MULTIPLIER,
    TRELLIS_KV_INV_CODE_SCALE,
    TRELLIS_KV_STATE_BITS,
)
from ..driver import EncoderPlan
from .isa import (
    dp4a_fix8_rnd,
    lds_f16_to_f32_if,
    lds_u8_if,
    lds_u16_if,
    lds_u32,
    lds_v2_u32,
    lds_v4_u32,
    pack_4pair_bytes,
    redux_min_u32,
    shared_address,
    shfl_bfly_u32,
    shfl_idx_imm_u32,
    stg_u32,
    stg_v2_u32,
    stg_v4_u32,
    sts_u32,
    sts_u32_if,
    sts_v2_u32,
    sts_v4_u32,
    viterbi_h2_first_1pair,
    viterbi_h2_first_4pairs,
    viterbi_h2_step_1pair,
    viterbi_h2_step_4pairs,
    warp_sync,
)
from .policy import TrellisKVEncoderSchedule, select_encoder_schedule

_ID_SHARED = gl.constexpr(gl.SwizzledSharedLayout(1, 1, 1, [0]))
_CODE_HASH_MUL = gl.constexpr(TRELLIS_KV_CODE_HASH_MULTIPLIER)


@gluon.jit
def _pack_1pair_bits_u32(a0, BITS: gl.constexpr):
    """Pack low/high uint16 backpointers from 1 pair (2 tokens) into 2 ``BITS``-bit fields."""
    mask: gl.constexpr = (1 << BITS) - 1
    return (a0 & mask) | (((a0 >> 16) & mask) << BITS)


@gluon.jit
def _pack_4pair_bits_u32(a0, a1, a2, a3, BITS: gl.constexpr):
    """Pack low/high uint16 backpointers from 4 pairs into 8 ``BITS``-bit fields (2 or 4)."""
    mask: gl.constexpr = (1 << BITS) - 1
    return (
        (a0 & mask)
        | (((a0 >> 16) & mask) << BITS)
        | ((a1 & mask) << (2 * BITS))
        | (((a1 >> 16) & mask) << (3 * BITS))
        | ((a2 & mask) << (4 * BITS))
        | (((a2 >> 16) & mask) << (5 * BITS))
        | ((a3 & mask) << (6 * BITS))
        | (((a3 >> 16) & mask) << (7 * BITS))
    )


@gluon.jit
def _pack_cost_idx_8(fc, ju):
    c0, c1, c2, c3 = fc
    return (
        ((c0 & 0xFFFF) << 16) | ju,
        (c0 & 0xFFFF0000) | ju,
        ((c1 & 0xFFFF) << 16) | ju,
        (c1 & 0xFFFF0000) | ju,
        ((c2 & 0xFFFF) << 16) | ju,
        (c2 & 0xFFFF0000) | ju,
        ((c3 & 0xFFFF) << 16) | ju,
        (c3 & 0xFFFF0000) | ju,
    )


@gluon.jit
def _group_sync(GRP_THREADS: gl.constexpr):
    """Synchronize the threads cooperating on one token group (1-warp or full CTA)."""
    if GRP_THREADS == 32:
        warp_sync()
    else:
        gl.barrier()


@gluon.jit
def _load_q_states(q_base, offset: gl.constexpr, STATES: gl.constexpr):
    return (
        lds_v4_u32(q_base, offset)
        if STATES == 4
        else (lds_v2_u32(q_base, offset) if STATES == 2 else (lds_u32(q_base, offset),))
    )


@gluon.jit
def _sts_1pair_states(addr, vals, STATES: gl.constexpr):
    if STATES == 4:
        sts_v4_u32(addr, vals[0], vals[1], vals[2], vals[3], 0)
    elif STATES == 2:
        sts_v2_u32(addr, vals[0], vals[1], 0)
    else:
        sts_u32(addr, vals[0])


@gluon.jit
def _store_bp_1pair_states(
    bp_dst,
    t_bp,
    g_tid,
    as_,
    STATES: gl.constexpr,
    BP_MODE: gl.constexpr,
    BP_STEP_U32: gl.constexpr,
    USE_SMEM_BP: gl.constexpr,
):
    """Bank-conflict-free 32-bit packed BP store for 1 pair (2 tokens) across STATES=1,2,4."""
    BITS: gl.constexpr = 2 if BP_MODE == 0 else (4 if BP_MODE == 1 else 8)
    STATE_BITS: gl.constexpr = 2 * BITS
    LANE_BITS: gl.constexpr = STATES * STATE_BITS  # 8, 16, or 32
    LANES_PER_W: gl.constexpr = 32 // LANE_BITS
    LANE_SHIFT: gl.constexpr = 0 if LANES_PER_W == 1 else (1 if LANES_PER_W == 2 else 2)

    w = _pack_1pair_bits_u32(as_[0], BITS)
    for s in gl.static_range(1, STATES):
        w = w | (_pack_1pair_bits_u32(as_[s], BITS) << (s * STATE_BITS))
    if LANE_BITS <= 16:
        w = w | (shfl_bfly_u32(w, 1) << LANE_BITS)
    if LANE_BITS == 8:
        w = w | (shfl_bfly_u32(w, 2) << 16)

    word_off = t_bp * BP_STEP_U32 + (g_tid >> LANE_SHIFT)
    if LANES_PER_W == 1:
        if USE_SMEM_BP:
            sts_u32(bp_dst + word_off * 4, w)
        else:
            stg_u32(bp_dst + word_off, w)
    else:
        keep = (g_tid & (LANES_PER_W - 1)) == 0
        if USE_SMEM_BP:
            sts_u32_if(bp_dst + word_off * 4, w, keep)
        else:
            gl.store(bp_dst + word_off, w, mask=keep)


@gluon.jit
def _load_bp_action(
    bp_src,
    t_step,
    j,
    mask,
    sub,
    BP_STEP_U32: gl.constexpr,
    BP_MODE: gl.constexpr,
    PAIRS_PER_GRP: gl.constexpr,
    USE_SMEM_BP: gl.constexpr,
):
    """Load and unpack one token's backpointer action from SMEM or global BP storage."""
    BITS: gl.constexpr = 2 if BP_MODE == 0 else (4 if BP_MODE == 1 else 8)
    MASK: gl.constexpr = (1 << BITS) - 1
    if PAIRS_PER_GRP == 1:
        if USE_SMEM_BP:
            step_base = bp_src + t_step * (BP_STEP_U32 * 4)
            if BP_MODE == 0:
                val = lds_u8_if(step_base + (j >> 1), mask)
                shift = (((j & 1) * 4) + (sub * 2)).to(gl.uint32)
            elif BP_MODE == 1:
                val = lds_u8_if(step_base + j, mask)
                shift = (sub * 4).to(gl.uint32)
            else:
                val = lds_u16_if(step_base + j * 2, mask)
                shift = (sub * 8).to(gl.uint32)
            return ((val >> shift) & MASK).to(gl.int32)
        else:
            LOG_SPW: gl.constexpr = 3 if BP_MODE == 0 else (2 if BP_MODE == 1 else 1)
            SPW_MASK: gl.constexpr = (1 << LOG_SPW) - 1
            w = gl.load(
                bp_src + t_step * BP_STEP_U32 + (j >> LOG_SPW).to(gl.int64), mask=mask, other=0
            )
            shift = (((j & SPW_MASK) * (2 * BITS)) + (sub * BITS)).to(gl.uint32)
            return ((w >> shift) & MASK).to(gl.int32)
    else:
        if BP_MODE == 0:
            bp_w = gl.load(
                bp_src + t_step * BP_STEP_U32 + (j >> 1).to(gl.int64), mask=mask, other=0
            )
            shift = (((j & 1) * 16) + (sub * 2)).to(gl.uint32)
            return ((bp_w >> shift) & 0x3).to(gl.int32)
        if BP_MODE == 1:
            bp_w = gl.load(bp_src + t_step * BP_STEP_U32 + j.to(gl.int64), mask=mask, other=0)
            return ((bp_w >> (sub * 4).to(gl.uint32)) & 0xF).to(gl.int32)
        bp_w = gl.load(
            bp_src + t_step * BP_STEP_U32 + j.to(gl.int64) * 2 + (sub >> 2).to(gl.int64),
            mask=mask,
            other=0,
        )
        return ((bp_w >> ((sub & 3) * 8).to(gl.uint32)) & 0xFF).to(gl.int32)


@gluon.jit
def _viterbi_step_1pair(
    w0,
    q_base,
    p_base,
    o_addr,
    bp_dst,
    t_bp,
    g_tid,
    zero_u32,
    write_bp,
    NA: gl.constexpr,
    STATES: gl.constexpr,
    SHARE_P: gl.constexpr,
    Q_STRIDE_BYTES: gl.constexpr,
    P_STRIDE_BYTES: gl.constexpr,
    BP_STEP_U32: gl.constexpr,
    BP_MODE: gl.constexpr,
    DOUBLE_BUF: gl.constexpr,
    GRP_THREADS: gl.constexpr,
    USE_SMEM_BP: gl.constexpr,
):
    """Advance ``STATES`` adjacent states (1, 2, or 4) for 1 ``half2`` pair (2 tokens)."""
    S_IDX: gl.constexpr = (0, 1, 2, 3) if STATES == 4 else ((0, 1) if STATES == 2 else (0,))
    qs = _load_q_states(q_base, 0, STATES)
    p0 = lds_u32(p_base, 0)
    bs = [viterbi_h2_first_1pair(w0, q, p0) for q in qs]
    as_ = [zero_u32 for _ in S_IDX]

    for a_idx in gl.static_range(1, NA):
        qs = _load_q_states(q_base, a_idx * Q_STRIDE_BYTES, STATES)
        if (not SHARE_P) or ((a_idx & 1) == 0):
            p0 = lds_u32(p_base, ((a_idx // 2) if SHARE_P else a_idx) * P_STRIDE_BYTES)
        step = [viterbi_h2_step_1pair(w0, qs[s], p0, bs[s], as_[s], a_idx) for s in S_IDX]
        bs = [step[s][0] for s in S_IDX]
        as_ = [step[s][1] for s in S_IDX]

    if not DOUBLE_BUF:
        _group_sync(GRP_THREADS)
    _sts_1pair_states(o_addr, bs, STATES)
    _group_sync(GRP_THREADS)

    if write_bp:
        _store_bp_1pair_states(bp_dst, t_bp, g_tid, as_, STATES, BP_MODE, BP_STEP_U32, USE_SMEM_BP)


@gluon.jit
def _viterbi_step_4pair(
    w0,
    w1,
    w2,
    w3,
    q_base,
    p_base,
    o_addr,
    bp_slot_base,
    t_bp,
    g_tid,
    zero_u32,
    write_bp,
    NA: gl.constexpr,
    STATES: gl.constexpr,
    SHARE_P: gl.constexpr,
    Q_STRIDE_BYTES: gl.constexpr,
    P_STRIDE_BYTES: gl.constexpr,
    BP_STEP_U32: gl.constexpr,
    BP_MODE: gl.constexpr,
    DOUBLE_BUF: gl.constexpr,
    GRP_THREADS: gl.constexpr,
):
    """Advance ``STATES`` adjacent states (1, 2, or 4) sharing one ``LDS.128`` prev-cost load."""
    S_IDX: gl.constexpr = (0, 1, 2, 3) if STATES == 4 else ((0, 1) if STATES == 2 else (0,))
    qs = _load_q_states(q_base, 0, STATES)
    p0, p1, p2, p3 = lds_v4_u32(p_base, 0)
    bs = [viterbi_h2_first_4pairs(w0, w1, w2, w3, q, p0, p1, p2, p3) for q in qs]
    as_ = [(zero_u32, zero_u32, zero_u32, zero_u32) for _ in S_IDX]

    for a_idx in gl.static_range(1, NA):
        qs = _load_q_states(q_base, a_idx * Q_STRIDE_BYTES, STATES)
        if (not SHARE_P) or ((a_idx & 1) == 0):
            p0, p1, p2, p3 = lds_v4_u32(
                p_base, ((a_idx // 2) if SHARE_P else a_idx) * P_STRIDE_BYTES
            )
        step = [
            viterbi_h2_step_4pairs(
                w0,
                w1,
                w2,
                w3,
                qs[s],
                p0,
                p1,
                p2,
                p3,
                bs[s][0],
                bs[s][1],
                bs[s][2],
                bs[s][3],
                as_[s][0],
                as_[s][1],
                as_[s][2],
                as_[s][3],
                a_idx,
            )
            for s in S_IDX
        ]
        bs = [(step[s][0], step[s][1], step[s][2], step[s][3]) for s in S_IDX]
        as_ = [(step[s][4], step[s][5], step[s][6], step[s][7]) for s in S_IDX]

    if not DOUBLE_BUF:
        _group_sync(GRP_THREADS)
    for s in gl.static_range(STATES):
        sts_v4_u32(o_addr, bs[s][0], bs[s][1], bs[s][2], bs[s][3], s * 16)
    _group_sync(GRP_THREADS)

    if write_bp:
        bp_step_ptr = bp_slot_base + t_bp * BP_STEP_U32
        if BP_MODE == 0:
            u = [_pack_4pair_bits_u32(as_[s][0], as_[s][1], as_[s][2], as_[s][3], 2) for s in S_IDX]
            stg_v2_u32(bp_step_ptr + g_tid * 2, u[0] | (u[1] << 16), u[2] | (u[3] << 16))
        elif BP_MODE == 1:
            n = [_pack_4pair_bits_u32(as_[s][0], as_[s][1], as_[s][2], as_[s][3], 4) for s in S_IDX]
            stg_v4_u32(bp_step_ptr + g_tid * 4, n[0], n[1], n[2], n[3])
        elif STATES == 2:
            p_bp = [pack_4pair_bytes(as_[s][0], as_[s][1], as_[s][2], as_[s][3]) for s in S_IDX]
            stg_v4_u32(bp_step_ptr + g_tid * 4, p_bp[0][0], p_bp[0][1], p_bp[1][0], p_bp[1][1])
        else:
            bp_lo, bp_hi = pack_4pair_bytes(as_[0][0], as_[0][1], as_[0][2], as_[0][3])
            stg_v2_u32(bp_step_ptr + g_tid * 2, bp_lo, bp_hi)


@gluon.jit
def _pass0_argmin_and_pin(
    ws_grp_base,
    o_addr0,
    bp_dst,
    g_tid,
    j_base,
    K: gl.constexpr,
    M: gl.constexpr,
    SPAN: gl.constexpr,
    GRP_THREADS: gl.constexpr,
    STATES_PER_TH: gl.constexpr,
    PAIRS_PER_GRP: gl.constexpr,
    BP_STEP_U32: gl.constexpr,
    BP_MODE: gl.constexpr,
    USE_SMEM_BP: gl.constexpr,
):
    """Find Pass-0 argmin at ``t = SPAN - 1``, mini-trace ``SPAN`` steps, and pin phase-0 costs."""
    W_GRP: gl.constexpr = GRP_THREADS // 32
    TOKS_PER_GRP: gl.constexpr = PAIRS_PER_GRP * 2
    TOKS_PER_WARP: gl.constexpr = TOKS_PER_GRP if W_GRP == 1 else max(1, TOKS_PER_GRP // W_GRP)
    S_IDX: gl.constexpr = (
        (0, 1, 2, 3) if STATES_PER_TH == 4 else ((0, 1) if STATES_PER_TH == 2 else (0,))
    )
    INF16: gl.constexpr = 0x7C00

    g_warp = g_tid // 32
    lane = g_tid & 31
    ju0 = j_base.to(gl.uint32)

    if PAIRS_PER_GRP == 1:
        cs_in = _load_q_states(o_addr0, 0, STATES_PER_TH)
        e0 = ((cs_in[0] & 0xFFFF) << 16) | ju0
        e1 = (cs_in[0] & 0xFFFF0000) | ju0
        for s_i in gl.static_range(1, STATES_PER_TH):
            e0 = gl.minimum(e0, ((cs_in[s_i] & 0xFFFF) << 16) | (ju0 + s_i))
            e1 = gl.minimum(e1, (cs_in[s_i] & 0xFFFF0000) | (ju0 + s_i))
        mine = gl.where((lane & 1) == 0, redux_min_u32(e0), redux_min_u32(e1))
        sub0 = lane & 1
        active0 = (g_tid < 2) if W_GRP > 1 else (lane < 2)
    else:
        sub_all = lane & 7
        sub0 = (g_warp * TOKS_PER_WARP + (lane & (TOKS_PER_WARP - 1))) if W_GRP > 1 else sub_all
        active0 = (lane < TOKS_PER_WARP) if W_GRP > 1 else (lane < 8)
        es = _pack_cost_idx_8(lds_v4_u32(o_addr0, 0), ju0)
        for s_i in gl.static_range(1, STATES_PER_TH):
            ks = _pack_cost_idx_8(lds_v4_u32(o_addr0, s_i * 16), ju0 + s_i)
            es = [gl.minimum(es[i], ks[i]) for i in (0, 1, 2, 3, 4, 5, 6, 7)]
        es = [redux_min_u32(e) for e in es]
        mine = es[7]
        for i in gl.static_range(7):
            mine = gl.where(sub_all == i, es[i], mine)

    # Order Pass-0 BP stores before mini-traceback loads and ws_grp_base reuse.
    _group_sync(GRP_THREADS)
    if W_GRP > 1:
        warp_bytes: gl.constexpr = TOKS_PER_GRP * 4
        sts_u32_if(ws_grp_base + g_warp * warp_bytes + lane * 4, mine, lane < TOKS_PER_GRP)
        _group_sync(GRP_THREADS)
        best = lds_u32(ws_grp_base + sub0 * 4, 0)
        for w_i in gl.static_range(1, W_GRP):
            best = gl.minimum(best, lds_u32(ws_grp_base + sub0 * 4, w_i * warp_bytes))
        mine = best

    j_pin = (mine & 0xFFFF).to(gl.int32)
    for step_tb in range(SPAN):
        t_tb = SPAN - 1 - step_tb
        a_tb = _load_bp_action(
            bp_dst, t_tb, j_pin, active0, sub0, BP_STEP_U32, BP_MODE, PAIRS_PER_GRP, USE_SMEM_BP
        )
        j_pin = ((a_tb << M) | j_pin) >> K

    # Broadcast pinned states across the group and write pinned phase-0 costs.
    if W_GRP > 1:
        _group_sync(GRP_THREADS)
        sts_u32_if(ws_grp_base + sub0 * 4, j_pin.to(gl.uint32), active0)
        _group_sync(GRP_THREADS)
        if PAIRS_PER_GRP == 1:
            jps = lds_v2_u32(ws_grp_base, 0)
        else:
            jp0, jp1, jp2, jp3 = lds_v4_u32(ws_grp_base, 0)
            jp4, jp5, jp6, jp7 = lds_v4_u32(ws_grp_base, 16)
            jps = (jp0, jp1, jp2, jp3, jp4, jp5, jp6, jp7)
        _group_sync(GRP_THREADS)
    else:
        jp_u = j_pin.to(gl.uint32)
        if PAIRS_PER_GRP == 1:
            jps = (shfl_idx_imm_u32(jp_u, 0), shfl_idx_imm_u32(jp_u, 1))
        else:
            jps = (
                shfl_idx_imm_u32(jp_u, 0),
                shfl_idx_imm_u32(jp_u, 1),
                shfl_idx_imm_u32(jp_u, 2),
                shfl_idx_imm_u32(jp_u, 3),
                shfl_idx_imm_u32(jp_u, 4),
                shfl_idx_imm_u32(jp_u, 5),
                shfl_idx_imm_u32(jp_u, 6),
                shfl_idx_imm_u32(jp_u, 7),
            )

    if PAIRS_PER_GRP == 1:
        cs = [
            gl.where((j_base + s_i).to(gl.uint32) == jps[0], 0, INF16).to(gl.uint32)
            | (gl.where((j_base + s_i).to(gl.uint32) == jps[1], 0, INF16).to(gl.uint32) << 16)
            for s_i in S_IDX
        ]
        _sts_1pair_states(o_addr0, cs, STATES_PER_TH)
    else:
        for s_i in gl.static_range(STATES_PER_TH):
            ju_s = (j_base + s_i).to(gl.uint32)
            c0 = gl.where(ju_s == jps[0], 0, INF16).to(gl.uint32) | (
                gl.where(ju_s == jps[1], 0, INF16).to(gl.uint32) << 16
            )
            c1 = gl.where(ju_s == jps[2], 0, INF16).to(gl.uint32) | (
                gl.where(ju_s == jps[3], 0, INF16).to(gl.uint32) << 16
            )
            c2 = gl.where(ju_s == jps[4], 0, INF16).to(gl.uint32) | (
                gl.where(ju_s == jps[5], 0, INF16).to(gl.uint32) << 16
            )
            c3 = gl.where(ju_s == jps[6], 0, INF16).to(gl.uint32) | (
                gl.where(ju_s == jps[7], 0, INF16).to(gl.uint32) << 16
            )
            sts_v4_u32(o_addr0, c0, c1, c2, c3, s_i * 16)
    _group_sync(GRP_THREADS)
    return j_pin


@gluon.jit
def _store_side_value(
    k_ptr,
    v_ptr,
    off,
    k_val,
    v_val,
    active,
    is_v,
    FUSE_KV: gl.constexpr,
    GROUPS_PER_CTA: gl.constexpr,
):
    """Store one K or V element (bitstream word or scale) under fused or single-side dispatch."""
    if FUSE_KV:
        if GROUPS_PER_CTA == 1:
            if is_v:
                gl.store(v_ptr + off, v_val, mask=active)
            else:
                gl.store(k_ptr + off, k_val, mask=active)
        else:
            gl.store(k_ptr + off, k_val, mask=active & (~is_v))
            gl.store(v_ptr + off, v_val, mask=active & is_v)
    else:
        gl.store(k_ptr + off, k_val, mask=active)


@gluon.jit
def _v1_viterbi_encode_paged_nvidia_kernel(  # noqa: C901 - fused Viterbi + traceback kernel
    w_pairs_ptr,  # [(2,) num_grp8, D, 4] u32 (PAIRS_PER_GRP==1) or [(2,) num_grp8, D, 2] u64 (==4)
    q0_h2_ptr,  # [2048] uint32
    bp_u32_ptr,  # [grid_slots, T, BP_STEP_U32] uint32 (unused dummy when USE_SMEM_BP)
    x_rot_t_ptr,  # [(2,) cdiv(toks,64), D, 32] u32 (USE_SMEM_BP) or [..., 64] fp16
    x_rms_ptr,  # [(2,) num_grp8 * 8] fp32
    page_ids_ptr,  # [num_new_pages] int32
    k_bs_ptr,  # [num_pool_pages, kv_heads, PAGE_TOK, WPB] uint32
    k_sc_ptr,  # [num_pool_pages, kv_heads, PAGE_TOK] fp32
    v_bs_ptr,  # [num_pool_pages, kv_heads, PAGE_TOK, WPB] uint32 (aliased when not FUSE_KV)
    v_sc_ptr,  # [num_pool_pages, kv_heads, PAGE_TOK] fp32 (aliased when not FUSE_KV)
    k_bs_s0,
    k_sc_s0,
    v_bs_s0,
    v_sc_s0,
    w_side_stride,
    x_rot_side_stride,
    x_rms_side_stride,
    num_grps_per_side,
    total_tokens,
    grid_slots,
    num_pool_pages,
    kv_heads,
    PAGE_TOK: gl.constexpr,
    T: gl.constexpr,
    L: gl.constexpr,
    K: gl.constexpr,
    CAP: gl.constexpr,
    NA: gl.constexpr,
    SPAN: gl.constexpr,
    WPB: gl.constexpr,
    INV_SCALE: gl.constexpr,
    IS_VALUE: gl.constexpr,
    GROUPS_PER_CTA: gl.constexpr,
    GRP_THREADS: gl.constexpr,
    STATES_PER_TH: gl.constexpr,
    DOUBLE_BUF: gl.constexpr,
    PAIRS_PER_GRP: gl.constexpr = 4,
    USE_SMEM_BP: gl.constexpr = False,
    FUSE_KV: gl.constexpr = False,
):
    """NVIDIA SM80+ shared-codebook circular Viterbi DP + fused paged traceback encoder.

    Supports both low-latency 1-pair (2 tokens/group, in-SMEM or L2 backpointers) and
    high-throughput 4-pair (8 tokens/group, L2 backpointers) schedules, plus fused K+V
    single-launch execution when ``key_bpw == value_bpw``.
    """
    THREADS: gl.constexpr = GROUPS_PER_CTA * GRP_THREADS
    NUM_WARPS: gl.constexpr = THREADS // 32
    W_GRP: gl.constexpr = GRP_THREADS // 32
    TOKS_PER_GRP: gl.constexpr = PAIRS_PER_GRP * 2
    TOKS_PER_WARP: gl.constexpr = TOKS_PER_GRP if W_GRP == 1 else max(1, TOKS_PER_GRP // W_GRP)
    N_STATES: gl.constexpr = 1 << L
    M: gl.constexpr = L - K
    SHARE_P: gl.constexpr = M < K
    BP_MODE: gl.constexpr = 0 if K == 2 else (1 if K <= 4 else 2)
    K_MASK: gl.constexpr = (1 << K) - 1
    Q_STRIDE_BYTES: gl.constexpr = CAP * 4
    PAIR_BYTES: gl.constexpr = PAIRS_PER_GRP * 4
    P_STRIDE_BYTES: gl.constexpr = PAIR_BYTES if SHARE_P else ((1 << (M - K)) * PAIR_BYTES)
    PHASE_BYTES: gl.constexpr = CAP * PAIR_BYTES
    WS_DP_WORDS: gl.constexpr = (2 if DOUBLE_BUF else 1) * CAP * PAIRS_PER_GRP
    WS_GRP_WORDS: gl.constexpr = (
        max(WS_DP_WORDS, T) if (USE_SMEM_BP and PAIRS_PER_GRP == 1) else WS_DP_WORDS
    )
    BP_STEP_U32: gl.constexpr = (
        ((CAP // 8) if BP_MODE == 0 else ((CAP // 4) if BP_MODE == 1 else (CAP // 2)))
        if PAIRS_PER_GRP == 1
        else ((CAP // 2) if BP_MODE == 0 else (CAP if BP_MODE == 1 else CAP * 2))
    )
    UNIFORM_OOB_SKIP: gl.constexpr = (GROUPS_PER_CTA == 1) and (
        (PAIRS_PER_GRP == 1) or (PAGE_TOK >= 8)
    )

    cta_id = gl.program_id(0).to(gl.int64)
    total_grps = (2 * num_grps_per_side) if FUSE_KV else num_grps_per_side
    toks_per_page_blk = kv_heads * PAGE_TOK

    # Fast uniform early-exit before SMEM codebook load for OOB guard pages in 1-shot SMEM-BP mode.
    if USE_SMEM_BP and UNIFORM_OOB_SKIP:
        if cta_id >= total_grps:
            return
        early_side = (
            (cta_id - num_grps_per_side) if (FUSE_KV and (cta_id >= num_grps_per_side)) else cta_id
        )
        early_dst = gl.load(page_ids_ptr + (early_side * TOKS_PER_GRP) // toks_per_page_blk).to(
            gl.int32
        )
        if (early_dst < 0) | (early_dst >= num_pool_pages):
            return

    layout: gl.constexpr = gl.BlockedLayout([1], [32], [NUM_WARPS], [0])
    tid = gl.arange(0, THREADS, layout).to(gl.int32)
    zero_u32 = gl.zeros([THREADS], gl.uint32, layout)

    q_smem = gl.allocate_shared_memory(gl.uint32, [N_STATES], _ID_SHARED)
    q_load_layout: gl.constexpr = gl.BlockedLayout([N_STATES // THREADS], [32], [NUM_WARPS], [0])
    q_smem.store(gl.load(q0_h2_ptr + gl.arange(0, N_STATES, q_load_layout)))
    ws_smem = gl.allocate_shared_memory(gl.uint32, [GROUPS_PER_CTA * WS_GRP_WORDS], _ID_SHARED)
    if USE_SMEM_BP:
        bp_smem = gl.allocate_shared_memory(
            gl.uint32, [GROUPS_PER_CTA * T * BP_STEP_U32], _ID_SHARED
        )
        bp_smem_addr = shared_address(bp_smem)
    else:
        bp_smem_addr = 0
    _group_sync(THREADS)

    q_addr = shared_address(q_smem)
    ws_addr = shared_address(ws_smem)
    g_in_cta = (tid // GRP_THREADS) if GROUPS_PER_CTA > 1 else 0
    g_tid = (tid % GRP_THREADS) if GROUPS_PER_CTA > 1 else tid
    ws_grp_base = (ws_addr + g_in_cta * (WS_GRP_WORDS * 4)) if GROUPS_PER_CTA > 1 else ws_addr
    j_base = g_tid * STATES_PER_TH
    q_base = q_addr + j_base * 4
    p_base0 = ws_grp_base + (0 if SHARE_P else ((j_base >> K) * PAIR_BYTES))
    o_addr0 = ws_grp_base + j_base * PAIR_BYTES

    slot_id = (cta_id * GROUPS_PER_CTA + g_in_cta.to(gl.int64)) if GROUPS_PER_CTA > 1 else cta_id
    if USE_SMEM_BP:
        bp_dst = (
            (bp_smem_addr + g_in_cta * (T * BP_STEP_U32 * 4))
            if GROUPS_PER_CTA > 1
            else bp_smem_addr
        )
    else:
        bp_dst = bp_u32_ptr + slot_id * (T * BP_STEP_U32)

    grp_base = cta_id * GROUPS_PER_CTA
    while grp_base < total_grps:
        grp_combined = (grp_base + g_in_cta.to(gl.int64)) if GROUPS_PER_CTA > 1 else grp_base
        in_bounds_grp = grp_combined < total_grps
        safe_combined = (
            gl.where(in_bounds_grp, grp_combined, 0) if GROUPS_PER_CTA > 1 else grp_combined
        )
        if FUSE_KV:
            is_v = safe_combined >= num_grps_per_side
            grp_side = (
                gl.where(is_v, safe_combined - num_grps_per_side, safe_combined)
                if GROUPS_PER_CTA > 1
                else ((safe_combined - num_grps_per_side) if is_v else safe_combined)
            )
        else:
            is_v = IS_VALUE
            grp_side = safe_combined

        run_grp = True
        if UNIFORM_OOB_SKIP and (not USE_SMEM_BP):
            chk_dst = gl.load(page_ids_ptr + (grp_side * TOKS_PER_GRP) // toks_per_page_blk).to(
                gl.int32
            )
            run_grp = (chk_dst >= 0) & (chk_dst < num_pool_pages)

        if run_grp:
            if PAIRS_PER_GRP == 1:
                _sts_1pair_states(o_addr0, (zero_u32,) * STATES_PER_TH, STATES_PER_TH)
            else:
                for s_i in gl.static_range(STATES_PER_TH):
                    sts_v4_u32(o_addr0, zero_u32, zero_u32, zero_u32, zero_u32, s_i * 16)
            _group_sync(GRP_THREADS)

            w_side_off = gl.where(is_v, w_side_stride, 0) if FUSE_KV else 0
            grp8 = (grp_side >> 2) if PAIRS_PER_GRP == 1 else grp_side
            w_grp_base = (
                (w_pairs_ptr + w_side_off + grp8 * (T * 4) + (grp_side & 3))
                if PAIRS_PER_GRP == 1
                else (w_pairs_ptr + w_side_off + grp8 * (T * 2))
            )

            j_pin = gl.zeros([THREADS], gl.int32, layout)
            for pass_id in gl.static_range(2):
                for step in range((2 * SPAN) if pass_id == 0 else T):
                    t_src = (
                        step
                        if pass_id != 0
                        else ((step - SPAN) if step >= SPAN else (T - SPAN + step))
                    )
                    if DOUBLE_BUF:
                        in_phase = step & 1
                        p_base = p_base0 + in_phase * PHASE_BYTES
                        o_addr = o_addr0 + (in_phase ^ 1) * PHASE_BYTES
                    else:
                        p_base = p_base0
                        o_addr = o_addr0
                    write_bp = True if pass_id != 0 else (step >= SPAN)

                    if PAIRS_PER_GRP == 1:
                        _viterbi_step_1pair(
                            gl.load(w_grp_base + t_src * 4), q_base, p_base, o_addr,
                            bp_dst, t_src, g_tid, zero_u32, write_bp,
                            NA, STATES_PER_TH, SHARE_P, Q_STRIDE_BYTES, P_STRIDE_BYTES,
                            BP_STEP_U32, BP_MODE, DOUBLE_BUF, GRP_THREADS, USE_SMEM_BP,
                        )  # fmt: skip
                    else:
                        w01 = gl.load(w_grp_base + t_src * 2 + 0)
                        w23 = gl.load(w_grp_base + t_src * 2 + 1)
                        _viterbi_step_4pair(
                            w01.to(gl.uint32), (w01 >> 32).to(gl.uint32),
                            w23.to(gl.uint32), (w23 >> 32).to(gl.uint32),
                            q_base, p_base, o_addr, bp_dst, t_src, g_tid, zero_u32, write_bp,
                            NA, STATES_PER_TH, SHARE_P, Q_STRIDE_BYTES, P_STRIDE_BYTES,
                            BP_STEP_U32, BP_MODE, DOUBLE_BUF, GRP_THREADS,
                        )  # fmt: skip

                if pass_id == 0:
                    j_pin = _pass0_argmin_and_pin(
                        ws_grp_base, o_addr0, bp_dst, g_tid, j_base,
                        K, M, SPAN, GRP_THREADS, STATES_PER_TH, PAIRS_PER_GRP,
                        BP_STEP_U32, BP_MODE, USE_SMEM_BP,
                    )  # fmt: skip

            # Order Pass 1 step T-1 BP stores before traceback loads (and ws_grp_base reuse).
            _group_sync(GRP_THREADS)

            x_side_off = gl.where(is_v, x_rot_side_stride, 0) if FUSE_KV else 0
            if USE_SMEM_BP and PAIRS_PER_GRP == 1:
                # Cooperatively preload 2*T fp16 x_rot_t values (as T u32 pairs) into ws_smem.
                # Keeps sequential fp32 reduction bit-exact without 256 serial L2 loads.
                x_pair_u32_base = (
                    x_side_off + (grp8 >> 3) * (T * 32) + (grp8 & 7) * 4 + (grp_side & 3)
                )
                ITERS_X: gl.constexpr = T // GRP_THREADS
                for ci in gl.static_range(ITERS_X):
                    el = ci * GRP_THREADS + g_tid
                    sts_u32(
                        ws_grp_base + el * 4,
                        gl.load(x_rot_t_ptr + x_pair_u32_base + el.to(gl.int64) * 32),
                    )
                _group_sync(GRP_THREADS)

            g_warp = g_tid // 32
            lane = g_tid & 31
            if PAIRS_PER_GRP == 1:
                sub = lane & 1
                active_lane = (g_tid < 2) if W_GRP > 1 else (lane < 2)
            else:
                sub = (
                    (g_warp * TOKS_PER_WARP + (lane & (TOKS_PER_WARP - 1)))
                    if W_GRP > 1
                    else (lane & 7)
                )
                active_lane = (lane < TOKS_PER_WARP) if W_GRP > 1 else (lane < 8)

            tok_global = grp_side * TOKS_PER_GRP + sub.to(gl.int64)
            in_tok = in_bounds_grp & (tok_global < total_tokens)
            safe_tok = gl.where(in_tok, tok_global, 0)
            page_local = safe_tok // toks_per_page_blk
            rem = safe_tok % toks_per_page_blk
            h_kv = rem // PAGE_TOK
            tok_in_page = rem % PAGE_TOK
            dst_page = gl.load(page_ids_ptr + page_local, mask=active_lane & in_tok, other=-1).to(
                gl.int32
            )
            active = active_lane & in_tok & (dst_page >= 0) & (dst_page < num_pool_pages)
            dst_page64 = gl.where(active, dst_page, 0).to(gl.int64)

            rms_side_off = gl.where(is_v, x_rms_side_stride, 0) if FUSE_KV else 0
            bs_s0_use = gl.where(is_v, v_bs_s0, k_bs_s0) if FUSE_KV else k_bs_s0
            sc_s0_use = gl.where(is_v, v_sc_s0, k_sc_s0) if FUSE_KV else k_sc_s0
            bs_tok_base = dst_page64 * bs_s0_use + h_kv * (PAGE_TOK * WPB) + tok_in_page * WPB
            sc_off = dst_page64 * sc_s0_use + h_kv * PAGE_TOK + tok_in_page
            tok_in_grp8 = ((grp_side & 3) * 2 + sub) if PAIRS_PER_GRP == 1 else sub
            x_grp_base = (
                x_side_off + (grp8 >> 3) * (T * 64) + (grp8 & 7) * 8 + tok_in_grp8.to(gl.int64)
            )

            j = gl.where(active, j_pin, 0)
            word_acc = zero_u32
            xq = gl.zeros([THREADS], gl.float32, layout)
            qq = gl.zeros([THREADS], gl.float32, layout)
            bit_pos = 0
            word_idx = 0

            for elem in range(T):
                t_fwd = T - 1 - elem
                a = _load_bp_action(
                    bp_dst, t_fwd, j, active, sub, BP_STEP_U32, BP_MODE, PAIRS_PER_GRP, USE_SMEM_BP
                )
                st = (a << M) | j
                q_val = (dp4a_fix8_rnd(st.to(gl.uint32) * _CODE_HASH_MUL) >> 8).to(
                    gl.float32
                ) * INV_SCALE
                if USE_SMEM_BP and PAIRS_PER_GRP == 1:
                    x_val = lds_f16_to_f32_if(ws_grp_base + elem * 4 + sub * 2, active)
                else:
                    x_val = gl.load(
                        x_rot_t_ptr + x_grp_base + elem * 64, mask=active, other=0.0
                    ).to(gl.float32)
                xq = xq + x_val * q_val
                qq = qq + q_val * q_val

                sym = (st & K_MASK).to(gl.uint32)
                word_acc = word_acc | (sym << bit_pos)
                next_bp = bit_pos + K
                if next_bp >= 32:
                    _store_side_value(
                        k_bs_ptr, v_bs_ptr, bs_tok_base + word_idx, word_acc, word_acc,
                        active, is_v, FUSE_KV, GROUPS_PER_CTA,
                    )  # fmt: skip
                    word_idx = word_idx + 1
                    rem_b = next_bp - 32
                    word_acc = (sym >> (K - rem_b)) if rem_b > 0 else zero_u32
                    bit_pos = rem_b
                else:
                    bit_pos = next_bp
                j = st >> K

            rms = gl.load(x_rms_ptr + rms_side_off + safe_tok, mask=active, other=0.0)
            scale_eff = ((xq / gl.maximum(qq, 1e-8)) * INV_SCALE) * rms
            k_scale_val = gl.maximum(scale_eff, 0.0) if ((not FUSE_KV) and IS_VALUE) else scale_eff
            v_scale_val = gl.maximum(scale_eff, 0.0)
            _store_side_value(
                k_sc_ptr, v_sc_ptr, sc_off, k_scale_val, v_scale_val,
                active, is_v, FUSE_KV, GROUPS_PER_CTA,
            )  # fmt: skip

            if W_GRP > 1:
                _group_sync(GRP_THREADS)

        grp_base += grid_slots

    # Keep shared buffers live across the persistent loop so Triton allocates disjoint SMEM.
    if USE_SMEM_BP:
        gl.inline_asm("", ("r", "r", "r"), [q_smem, ws_smem, bp_smem], (), is_pure=False)
    else:
        gl.inline_asm("", ("r", "r"), [q_smem, ws_smem], (), is_pure=False)


def _launch_fused_nvidia_viterbi(
    target: AcceleratorTarget,
    bpw: int,
    *,
    w_pairs_u64: torch.Tensor,
    q0_h2: torch.Tensor,
    x_rot_t: torch.Tensor,
    x_rms: torch.Tensor,
    page_ids: torch.Tensor,
    bitstreams: torch.Tensor,
    scales: torch.Tensor,
    bs_s0: int,
    sc_s0: int,
    num_groups: int,
    total_tokens: int,
    num_pool_pages: int,
    kv_heads: int,
    page_tokens: int,
    head_dim: int,
    is_value: bool,
    v_bitstreams: torch.Tensor | None = None,
    v_scales: torch.Tensor | None = None,
    v_bs_s0: int = 0,
    v_sc_s0: int = 0,
) -> None:
    """Resolve SM-scaled encoder schedule and launch the fused NVIDIA Viterbi kernel."""
    fuse_kv = v_bitstreams is not None
    v_bs_arg = v_bitstreams if v_bitstreams is not None else bitstreams
    v_sc_arg = v_scales if v_scales is not None else scales
    dev = w_pairs_u64.device
    num_sms = max(1, device_sm_count(dev))
    total_pairs = total_tokens if fuse_kv else (total_tokens // 2)
    schedule: TrellisKVEncoderSchedule = select_encoder_schedule(
        target,
        bpw=bpw,
        head_dim=head_dim,
        total_pairs=total_pairs,
        num_sms=num_sms,
    )

    l_bits = TRELLIS_KV_STATE_BITS
    cap = 1 << (l_bits - bpw)
    pairs_per_grp = schedule.pairs_per_group
    use_smem_bp = schedule.use_smem_bp
    g_cta = schedule.groups_per_cta
    bp_mode = 0 if bpw == 2 else (1 if bpw <= 4 else 2)
    if pairs_per_grp == 1:
        num_grps_per_side = total_tokens // 2
        bp_step_u32 = (cap // 8) if bp_mode == 0 else ((cap // 4) if bp_mode == 1 else (cap // 2))
        w_arg = w_pairs_u64.view(torch.uint32)
    else:
        num_grps_per_side = num_groups
        bp_step_u32 = (cap // 2) if bp_mode == 0 else (cap if bp_mode == 1 else cap * 2)
        w_arg = w_pairs_u64

    total_grps = (2 * num_grps_per_side) if fuse_kv else num_grps_per_side
    needed_ctas = (total_grps + g_cta - 1) // g_cta
    if use_smem_bp:
        grid_ctas = needed_ctas
        grid_slots = grid_ctas * g_cta
        bp_u32 = torch.empty((1,), dtype=torch.uint32, device=dev)
        x_rot_arg = x_rot_t.view(torch.uint32)
    else:
        bp_bytes_per_grp = head_dim * bp_step_u32 * 4
        max_ctas_per_sm_by_mem = (schedule.l2_budget_mb * 1024 * 1024) // max(
            1, num_sms * bp_bytes_per_grp * g_cta
        )
        ctas_per_sm = max(1, min(schedule.target_ctas_per_sm, max_ctas_per_sm_by_mem))
        grid_ctas = min(needed_ctas, num_sms * ctas_per_sm)
        grid_slots = grid_ctas * g_cta
        bp_u32 = torch.empty((grid_slots, head_dim, bp_step_u32), dtype=torch.uint32, device=dev)
        x_rot_arg = x_rot_t

    with device_context(dev):
        _v1_viterbi_encode_paged_nvidia_kernel[(grid_ctas,)](
            w_arg,
            q0_h2,
            bp_u32,
            x_rot_arg,
            x_rms,
            page_ids,
            bitstreams,
            scales,
            v_bs_arg,
            v_sc_arg,
            bs_s0,
            sc_s0,
            v_bs_s0,
            v_sc_s0,
            w_arg.stride(0) if fuse_kv else 0,
            x_rot_arg.stride(0) if fuse_kv else 0,
            x_rms.stride(0) if fuse_kv else 0,
            num_grps_per_side,
            total_tokens,
            grid_slots,
            num_pool_pages,
            kv_heads,
            PAGE_TOK=page_tokens,
            T=head_dim,
            L=l_bits,
            K=bpw,
            CAP=cap,
            NA=1 << bpw,
            SPAN=TRELLIS_KV_CIRCULAR_OVERLAP_SPANS[bpw],
            WPB=(bpw * head_dim) // 32,
            INV_SCALE=TRELLIS_KV_INV_CODE_SCALE,
            IS_VALUE=is_value,
            GROUPS_PER_CTA=g_cta,
            GRP_THREADS=schedule.grp_threads,
            STATES_PER_TH=schedule.states_per_thread,
            DOUBLE_BUF=schedule.double_buf,
            PAIRS_PER_GRP=pairs_per_grp,
            USE_SMEM_BP=use_smem_bp,
            FUSE_KV=fuse_kv,
            num_warps=schedule.threads // 32,
        )


def plan_encoder_nvidia(device: torch.device, bpw: int) -> EncoderPlan:
    """Build the NVIDIA SM8x/SM12x fused encoder plan for ``freeze_trellis_kv_pages_driver``."""
    target = AcceleratorTarget.from_device(device)
    schedule = select_encoder_schedule(target, bpw=bpw)
    return EncoderPlan(
        rht_num_warps=schedule.rht_num_warps,
        run_fused=partial(_launch_fused_nvidia_viterbi, target, bpw),
    )


__all__ = ["_v1_viterbi_encode_paged_nvidia_kernel", "plan_encoder_nvidia"]
