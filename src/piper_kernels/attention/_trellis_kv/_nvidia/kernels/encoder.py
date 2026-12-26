"""NVIDIA SM80+ Gluon fused V=1 L=11 (2-6 bpw) Viterbi + paged traceback KV encoder."""

# Gluon/Triton JIT kernels use wide pointer signatures.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false, reportOptionalMemberAccess=false, reportUnboundVariable=false

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from ...contracts import TRELLIS_KV_CODE_HASH_MULTIPLIER
from ...kernels._window_bounds import _ID_SHARED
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

_CODE_HASH_MUL = gl.constexpr(TRELLIS_KV_CODE_HASH_MULTIPLIER)


@gluon.jit
def _pack_1pair_bits_u32(a0, bits: gl.constexpr):
    """Pack low/high uint16 backpointers from 1 pair (2 tokens) into 2 ``BITS``-bit fields."""
    mask: gl.constexpr = (1 << bits) - 1
    return (a0 & mask) | (((a0 >> 16) & mask) << bits)


@gluon.jit
def _pack_4pair_bits_u32(a0, a1, a2, a3, bits: gl.constexpr):
    """Pack low/high uint16 backpointers from 4 pairs into 8 ``BITS``-bit fields (2 or 4)."""
    mask: gl.constexpr = (1 << bits) - 1
    return (
        (a0 & mask)
        | (((a0 >> 16) & mask) << bits)
        | ((a1 & mask) << (2 * bits))
        | (((a1 >> 16) & mask) << (3 * bits))
        | ((a2 & mask) << (4 * bits))
        | (((a2 >> 16) & mask) << (5 * bits))
        | ((a3 & mask) << (6 * bits))
        | (((a3 >> 16) & mask) << (7 * bits))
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
def _group_sync(grp_threads: gl.constexpr):
    """Synchronize the threads cooperating on one token group (1-warp or full CTA)."""
    if grp_threads == 32:
        warp_sync()
    else:
        gl.barrier()


@gluon.jit
def _load_q_states(q_base, offset: gl.constexpr, states: gl.constexpr):
    return (
        lds_v4_u32(q_base, offset)
        if states == 4
        else (lds_v2_u32(q_base, offset) if states == 2 else (lds_u32(q_base, offset),))
    )


@gluon.jit
def _sts_1pair_states(addr, vals, states: gl.constexpr):
    if states == 4:
        sts_v4_u32(addr, vals[0], vals[1], vals[2], vals[3], 0)
    elif states == 2:
        sts_v2_u32(addr, vals[0], vals[1], 0)
    else:
        sts_u32(addr, vals[0])


@gluon.jit
def _store_bp_1pair_states(
    bp_dst,
    t_bp,
    g_tid,
    as_,
    states: gl.constexpr,
    bp_mode: gl.constexpr,
    bp_step_u32: gl.constexpr,
    use_smem_bp: gl.constexpr,
):
    """Bank-conflict-free 32-bit packed BP store for 1 pair (2 tokens) across STATES=1,2,4."""
    bits: gl.constexpr = 2 if bp_mode == 0 else (4 if bp_mode == 1 else 8)
    state_bits: gl.constexpr = 2 * bits
    lane_bits: gl.constexpr = states * state_bits  # 8, 16, or 32
    lanes_per_w: gl.constexpr = 32 // lane_bits
    lane_shift: gl.constexpr = 0 if lanes_per_w == 1 else (1 if lanes_per_w == 2 else 2)

    w = _pack_1pair_bits_u32(as_[0], bits)
    for s in gl.static_range(1, states):
        w = w | (_pack_1pair_bits_u32(as_[s], bits) << (s * state_bits))
    if lane_bits <= 16:
        w = w | (shfl_bfly_u32(w, 1) << lane_bits)
    if lane_bits == 8:
        w = w | (shfl_bfly_u32(w, 2) << 16)

    word_off = t_bp * bp_step_u32 + (g_tid >> lane_shift)
    if lanes_per_w == 1:
        if use_smem_bp:
            sts_u32(bp_dst + word_off * 4, w)
        else:
            stg_u32(bp_dst + word_off, w)
    else:
        keep = (g_tid & (lanes_per_w - 1)) == 0
        if use_smem_bp:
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
    bp_step_u32: gl.constexpr,
    bp_mode: gl.constexpr,
    pairs_per_grp: gl.constexpr,
    use_smem_bp: gl.constexpr,
):
    """Load and unpack one token's backpointer action from SMEM or global BP storage."""
    bits: gl.constexpr = 2 if bp_mode == 0 else (4 if bp_mode == 1 else 8)
    bp_mask: gl.constexpr = (1 << bits) - 1
    if pairs_per_grp == 1:
        if use_smem_bp:
            step_base = bp_src + t_step * (bp_step_u32 * 4)
            if bp_mode == 0:
                val = lds_u8_if(step_base + (j >> 1), mask)
                shift = (((j & 1) * 4) + (sub * 2)).to(gl.uint32)
            elif bp_mode == 1:
                val = lds_u8_if(step_base + j, mask)
                shift = (sub * 4).to(gl.uint32)
            else:
                val = lds_u16_if(step_base + j * 2, mask)
                shift = (sub * 8).to(gl.uint32)
            return ((val >> shift) & bp_mask).to(gl.int32)
        else:
            log_spw: gl.constexpr = 3 if bp_mode == 0 else (2 if bp_mode == 1 else 1)
            spw_mask: gl.constexpr = (1 << log_spw) - 1
            w = gl.load(
                bp_src + t_step * bp_step_u32 + (j >> log_spw).to(gl.int64), mask=mask, other=0
            )
            shift = (((j & spw_mask) * (2 * bits)) + (sub * bits)).to(gl.uint32)
            return ((w >> shift) & bp_mask).to(gl.int32)
    else:
        if bp_mode == 0:
            bp_w = gl.load(
                bp_src + t_step * bp_step_u32 + (j >> 1).to(gl.int64), mask=mask, other=0
            )
            shift = (((j & 1) * 16) + (sub * 2)).to(gl.uint32)
            return ((bp_w >> shift) & 0x3).to(gl.int32)
        if bp_mode == 1:
            bp_w = gl.load(bp_src + t_step * bp_step_u32 + j.to(gl.int64), mask=mask, other=0)
            return ((bp_w >> (sub * 4).to(gl.uint32)) & 0xF).to(gl.int32)
        bp_w = gl.load(
            bp_src + t_step * bp_step_u32 + j.to(gl.int64) * 2 + (sub >> 2).to(gl.int64),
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
    na: gl.constexpr,
    states: gl.constexpr,
    share_p: gl.constexpr,
    q_stride_bytes: gl.constexpr,
    p_stride_bytes: gl.constexpr,
    bp_step_u32: gl.constexpr,
    bp_mode: gl.constexpr,
    double_buf: gl.constexpr,
    grp_threads: gl.constexpr,
    use_smem_bp: gl.constexpr,
):
    """Advance ``STATES`` adjacent states (1, 2, or 4) for 1 ``half2`` pair (2 tokens)."""
    s_idx: gl.constexpr = (0, 1, 2, 3) if states == 4 else ((0, 1) if states == 2 else (0,))
    qs = _load_q_states(q_base, 0, states)
    p0 = lds_u32(p_base, 0)
    bs = [viterbi_h2_first_1pair(w0, q, p0) for q in qs]
    as_ = [zero_u32 for _ in s_idx]

    for a_idx in gl.static_range(1, na):
        qs = _load_q_states(q_base, a_idx * q_stride_bytes, states)
        if (not share_p) or ((a_idx & 1) == 0):
            p0 = lds_u32(p_base, ((a_idx // 2) if share_p else a_idx) * p_stride_bytes)
        step = [viterbi_h2_step_1pair(w0, qs[s], p0, bs[s], as_[s], a_idx) for s in s_idx]
        bs = [step[s][0] for s in s_idx]
        as_ = [step[s][1] for s in s_idx]

    if not double_buf:
        _group_sync(grp_threads)
    _sts_1pair_states(o_addr, bs, states)
    _group_sync(grp_threads)

    if write_bp:
        _store_bp_1pair_states(bp_dst, t_bp, g_tid, as_, states, bp_mode, bp_step_u32, use_smem_bp)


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
    na: gl.constexpr,
    states: gl.constexpr,
    share_p: gl.constexpr,
    q_stride_bytes: gl.constexpr,
    p_stride_bytes: gl.constexpr,
    bp_step_u32: gl.constexpr,
    bp_mode: gl.constexpr,
    double_buf: gl.constexpr,
    grp_threads: gl.constexpr,
):
    """Advance ``STATES`` adjacent states (1, 2, or 4) sharing one ``LDS.128`` prev-cost load."""
    s_idx: gl.constexpr = (0, 1, 2, 3) if states == 4 else ((0, 1) if states == 2 else (0,))
    qs = _load_q_states(q_base, 0, states)
    p0, p1, p2, p3 = lds_v4_u32(p_base, 0)
    bs = [viterbi_h2_first_4pairs(w0, w1, w2, w3, q, p0, p1, p2, p3) for q in qs]
    as_ = [(zero_u32, zero_u32, zero_u32, zero_u32) for _ in s_idx]

    for a_idx in gl.static_range(1, na):
        qs = _load_q_states(q_base, a_idx * q_stride_bytes, states)
        if (not share_p) or ((a_idx & 1) == 0):
            p0, p1, p2, p3 = lds_v4_u32(
                p_base, ((a_idx // 2) if share_p else a_idx) * p_stride_bytes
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
            for s in s_idx
        ]
        bs = [(step[s][0], step[s][1], step[s][2], step[s][3]) for s in s_idx]
        as_ = [(step[s][4], step[s][5], step[s][6], step[s][7]) for s in s_idx]

    if not double_buf:
        _group_sync(grp_threads)
    for s in gl.static_range(states):
        sts_v4_u32(o_addr, bs[s][0], bs[s][1], bs[s][2], bs[s][3], s * 16)
    _group_sync(grp_threads)

    if write_bp:
        bp_step_ptr = bp_slot_base + t_bp * bp_step_u32
        if bp_mode == 0:
            u = [_pack_4pair_bits_u32(as_[s][0], as_[s][1], as_[s][2], as_[s][3], 2) for s in s_idx]
            stg_v2_u32(bp_step_ptr + g_tid * 2, u[0] | (u[1] << 16), u[2] | (u[3] << 16))
        elif bp_mode == 1:
            n = [_pack_4pair_bits_u32(as_[s][0], as_[s][1], as_[s][2], as_[s][3], 4) for s in s_idx]
            stg_v4_u32(bp_step_ptr + g_tid * 4, n[0], n[1], n[2], n[3])
        elif states == 2:
            p_bp = [pack_4pair_bytes(as_[s][0], as_[s][1], as_[s][2], as_[s][3]) for s in s_idx]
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
    step_bits: gl.constexpr,
    m: gl.constexpr,
    span: gl.constexpr,
    grp_threads: gl.constexpr,
    states_per_th: gl.constexpr,
    pairs_per_grp: gl.constexpr,
    bp_step_u32: gl.constexpr,
    bp_mode: gl.constexpr,
    use_smem_bp: gl.constexpr,
):
    """Find Pass-0 argmin at ``t = SPAN - 1``, mini-trace ``SPAN`` steps, and pin phase-0 costs."""
    w_grp: gl.constexpr = grp_threads // 32
    toks_per_grp: gl.constexpr = pairs_per_grp * 2
    toks_per_warp: gl.constexpr = toks_per_grp if w_grp == 1 else max(1, toks_per_grp // w_grp)
    s_idx: gl.constexpr = (
        (0, 1, 2, 3) if states_per_th == 4 else ((0, 1) if states_per_th == 2 else (0,))
    )
    inf16: gl.constexpr = 0x7C00

    g_warp = g_tid // 32
    lane = g_tid & 31
    ju0 = j_base.to(gl.uint32)

    if pairs_per_grp == 1:
        cs_in = _load_q_states(o_addr0, 0, states_per_th)
        e0 = ((cs_in[0] & 0xFFFF) << 16) | ju0
        e1 = (cs_in[0] & 0xFFFF0000) | ju0
        for s_i in gl.static_range(1, states_per_th):
            e0 = gl.minimum(e0, ((cs_in[s_i] & 0xFFFF) << 16) | (ju0 + s_i))
            e1 = gl.minimum(e1, (cs_in[s_i] & 0xFFFF0000) | (ju0 + s_i))
        mine = gl.where((lane & 1) == 0, redux_min_u32(e0), redux_min_u32(e1))
        sub0 = lane & 1
        active0 = (g_tid < 2) if w_grp > 1 else (lane < 2)
    else:
        sub_all = lane & 7
        sub0 = (g_warp * toks_per_warp + (lane & (toks_per_warp - 1))) if w_grp > 1 else sub_all
        active0 = (lane < toks_per_warp) if w_grp > 1 else (lane < 8)
        es = _pack_cost_idx_8(lds_v4_u32(o_addr0, 0), ju0)
        for s_i in gl.static_range(1, states_per_th):
            ks = _pack_cost_idx_8(lds_v4_u32(o_addr0, s_i * 16), ju0 + s_i)
            es = [gl.minimum(es[i], ks[i]) for i in (0, 1, 2, 3, 4, 5, 6, 7)]
        es = [redux_min_u32(e) for e in es]
        mine = es[7]
        for i in gl.static_range(7):
            mine = gl.where(sub_all == i, es[i], mine)

    # Order Pass-0 BP stores before mini-traceback loads and ws_grp_base reuse.
    _group_sync(grp_threads)
    if w_grp > 1:
        warp_bytes: gl.constexpr = toks_per_grp * 4
        sts_u32_if(ws_grp_base + g_warp * warp_bytes + lane * 4, mine, lane < toks_per_grp)
        _group_sync(grp_threads)
        best = lds_u32(ws_grp_base + sub0 * 4, 0)
        for w_i in gl.static_range(1, w_grp):
            best = gl.minimum(best, lds_u32(ws_grp_base + sub0 * 4, w_i * warp_bytes))
        mine = best

    j_pin = (mine & 0xFFFF).to(gl.int32)
    for step_tb in range(span):
        t_tb = span - 1 - step_tb
        a_tb = _load_bp_action(
            bp_dst, t_tb, j_pin, active0, sub0, bp_step_u32, bp_mode, pairs_per_grp, use_smem_bp
        )
        j_pin = ((a_tb << m) | j_pin) >> step_bits

    # Broadcast pinned states across the group and write pinned phase-0 costs.
    if w_grp > 1:
        _group_sync(grp_threads)
        sts_u32_if(ws_grp_base + sub0 * 4, j_pin.to(gl.uint32), active0)
        _group_sync(grp_threads)
        if pairs_per_grp == 1:
            jps = lds_v2_u32(ws_grp_base, 0)
        else:
            jp0, jp1, jp2, jp3 = lds_v4_u32(ws_grp_base, 0)
            jp4, jp5, jp6, jp7 = lds_v4_u32(ws_grp_base, 16)
            jps = (jp0, jp1, jp2, jp3, jp4, jp5, jp6, jp7)
        _group_sync(grp_threads)
    else:
        jp_u = j_pin.to(gl.uint32)
        if pairs_per_grp == 1:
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

    if pairs_per_grp == 1:
        cs = [
            gl.where((j_base + s_i).to(gl.uint32) == jps[0], 0, inf16).to(gl.uint32)
            | (gl.where((j_base + s_i).to(gl.uint32) == jps[1], 0, inf16).to(gl.uint32) << 16)
            for s_i in s_idx
        ]
        _sts_1pair_states(o_addr0, cs, states_per_th)
    else:
        for s_i in gl.static_range(states_per_th):
            ju_s = (j_base + s_i).to(gl.uint32)
            c0 = gl.where(ju_s == jps[0], 0, inf16).to(gl.uint32) | (
                gl.where(ju_s == jps[1], 0, inf16).to(gl.uint32) << 16
            )
            c1 = gl.where(ju_s == jps[2], 0, inf16).to(gl.uint32) | (
                gl.where(ju_s == jps[3], 0, inf16).to(gl.uint32) << 16
            )
            c2 = gl.where(ju_s == jps[4], 0, inf16).to(gl.uint32) | (
                gl.where(ju_s == jps[5], 0, inf16).to(gl.uint32) << 16
            )
            c3 = gl.where(ju_s == jps[6], 0, inf16).to(gl.uint32) | (
                gl.where(ju_s == jps[7], 0, inf16).to(gl.uint32) << 16
            )
            sts_v4_u32(o_addr0, c0, c1, c2, c3, s_i * 16)
    _group_sync(grp_threads)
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
    fuse_kv: gl.constexpr,
    groups_per_cta: gl.constexpr,
):
    """Store one K or V element (bitstream word or scale) under fused or single-side dispatch."""
    if fuse_kv:
        if groups_per_cta == 1:
            if is_v:
                gl.store(v_ptr + off, v_val, mask=active)
            else:
                gl.store(k_ptr + off, k_val, mask=active)
        else:
            gl.store(k_ptr + off, k_val, mask=active & (~is_v))
            gl.store(v_ptr + off, v_val, mask=active & is_v)
    else:
        gl.store(k_ptr + off, k_val, mask=active)


@gluon.jit(do_not_specialize=["grid_slots", "num_grps_per_side", "total_tokens"])
def trellis_kv_viterbi_encode_paged_nvidia_kernel(  # noqa: C901 - fused Viterbi + traceback kernel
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
    page_tok: gl.constexpr,
    t: gl.constexpr,
    state_bits: gl.constexpr,
    step_bits: gl.constexpr,
    cap: gl.constexpr,
    na: gl.constexpr,
    span: gl.constexpr,
    wpb: gl.constexpr,
    inv_scale: gl.constexpr,
    is_value: gl.constexpr,
    groups_per_cta: gl.constexpr,
    grp_threads: gl.constexpr,
    states_per_th: gl.constexpr,
    double_buf: gl.constexpr,
    pairs_per_grp: gl.constexpr = 4,
    use_smem_bp: gl.constexpr = False,
    fuse_kv: gl.constexpr = False,
):
    """NVIDIA SM80+ shared-codebook circular Viterbi DP + fused paged traceback encoder.

    Supports both low-latency 1-pair (2 tokens/group, in-SMEM or L2 backpointers) and
    high-throughput 4-pair (8 tokens/group, L2 backpointers) schedules, plus fused K+V
    single-launch execution when ``key_bpw == value_bpw``.
    """
    threads: gl.constexpr = groups_per_cta * grp_threads
    n_warps: gl.constexpr = threads // 32
    w_grp: gl.constexpr = grp_threads // 32
    toks_per_grp: gl.constexpr = pairs_per_grp * 2
    toks_per_warp: gl.constexpr = toks_per_grp if w_grp == 1 else max(1, toks_per_grp // w_grp)
    n_states: gl.constexpr = 1 << state_bits
    m: gl.constexpr = state_bits - step_bits
    share_p: gl.constexpr = m < step_bits
    bp_mode: gl.constexpr = 0 if step_bits == 2 else (1 if step_bits <= 4 else 2)
    k_mask: gl.constexpr = (1 << step_bits) - 1
    q_stride_bytes: gl.constexpr = cap * 4
    pair_bytes: gl.constexpr = pairs_per_grp * 4
    p_stride_bytes: gl.constexpr = pair_bytes if share_p else ((1 << (m - step_bits)) * pair_bytes)
    phase_bytes: gl.constexpr = cap * pair_bytes
    ws_dp_words: gl.constexpr = (2 if double_buf else 1) * cap * pairs_per_grp
    ws_grp_words: gl.constexpr = (
        max(ws_dp_words, t) if (use_smem_bp and pairs_per_grp == 1) else ws_dp_words
    )
    bp_step_u32: gl.constexpr = (
        ((cap // 8) if bp_mode == 0 else ((cap // 4) if bp_mode == 1 else (cap // 2)))
        if pairs_per_grp == 1
        else ((cap // 2) if bp_mode == 0 else (cap if bp_mode == 1 else cap * 2))
    )
    uniform_oob_skip: gl.constexpr = (groups_per_cta == 1) and (
        (pairs_per_grp == 1) or (page_tok >= 8)
    )

    cta_id = gl.program_id(0).to(gl.int64)
    total_grps = (2 * num_grps_per_side) if fuse_kv else num_grps_per_side
    toks_per_page_blk = kv_heads * page_tok

    # Fast uniform early-exit before SMEM codebook load for OOB guard pages in 1-shot SMEM-BP mode.
    if use_smem_bp and uniform_oob_skip:
        if cta_id >= total_grps:
            return
        early_side = (
            (cta_id - num_grps_per_side) if (fuse_kv and (cta_id >= num_grps_per_side)) else cta_id
        )
        early_dst = gl.load(page_ids_ptr + (early_side * toks_per_grp) // toks_per_page_blk).to(
            gl.int32
        )
        if (early_dst < 0) | (early_dst >= num_pool_pages):
            return

    layout: gl.constexpr = gl.BlockedLayout([1], [32], [n_warps], [0])
    tid = gl.arange(0, threads, layout).to(gl.int32)
    zero_u32 = gl.zeros([threads], gl.uint32, layout)

    q_smem = gl.allocate_shared_memory(gl.uint32, [n_states], _ID_SHARED)
    q_load_layout: gl.constexpr = gl.BlockedLayout([n_states // threads], [32], [n_warps], [0])
    q_smem.store(gl.load(q0_h2_ptr + gl.arange(0, n_states, q_load_layout)))
    ws_smem = gl.allocate_shared_memory(gl.uint32, [groups_per_cta * ws_grp_words], _ID_SHARED)
    if use_smem_bp:
        bp_smem = gl.allocate_shared_memory(
            gl.uint32, [groups_per_cta * t * bp_step_u32], _ID_SHARED
        )
        bp_smem_addr = shared_address(bp_smem)
    else:
        bp_smem_addr = 0
    _group_sync(threads)

    q_addr = shared_address(q_smem)
    ws_addr = shared_address(ws_smem)
    g_in_cta = (tid // grp_threads) if groups_per_cta > 1 else 0
    g_tid = (tid % grp_threads) if groups_per_cta > 1 else tid
    ws_grp_base = (ws_addr + g_in_cta * (ws_grp_words * 4)) if groups_per_cta > 1 else ws_addr
    j_base = g_tid * states_per_th
    q_base = q_addr + j_base * 4
    p_base0 = ws_grp_base + (0 if share_p else ((j_base >> step_bits) * pair_bytes))
    o_addr0 = ws_grp_base + j_base * pair_bytes

    slot_id = (cta_id * groups_per_cta + g_in_cta.to(gl.int64)) if groups_per_cta > 1 else cta_id
    if use_smem_bp:
        bp_dst = (
            (bp_smem_addr + g_in_cta * (t * bp_step_u32 * 4))
            if groups_per_cta > 1
            else bp_smem_addr
        )
    else:
        bp_dst = bp_u32_ptr + slot_id * (t * bp_step_u32)

    grp_base = cta_id * groups_per_cta
    while grp_base < total_grps:
        grp_combined = (grp_base + g_in_cta.to(gl.int64)) if groups_per_cta > 1 else grp_base
        in_bounds_grp = grp_combined < total_grps
        safe_combined = (
            gl.where(in_bounds_grp, grp_combined, 0) if groups_per_cta > 1 else grp_combined
        )
        if fuse_kv:
            is_v = safe_combined >= num_grps_per_side
            grp_side = (
                gl.where(is_v, safe_combined - num_grps_per_side, safe_combined)
                if groups_per_cta > 1
                else ((safe_combined - num_grps_per_side) if is_v else safe_combined)
            )
        else:
            is_v = is_value
            grp_side = safe_combined

        run_grp = True
        if uniform_oob_skip and (not use_smem_bp):
            chk_dst = gl.load(page_ids_ptr + (grp_side * toks_per_grp) // toks_per_page_blk).to(
                gl.int32
            )
            run_grp = (chk_dst >= 0) & (chk_dst < num_pool_pages)

        if run_grp:
            if pairs_per_grp == 1:
                _sts_1pair_states(o_addr0, (zero_u32,) * states_per_th, states_per_th)
            else:
                for s_i in gl.static_range(states_per_th):
                    sts_v4_u32(o_addr0, zero_u32, zero_u32, zero_u32, zero_u32, s_i * 16)
            _group_sync(grp_threads)

            w_side_off = gl.where(is_v, w_side_stride, 0) if fuse_kv else 0
            grp8 = (grp_side >> 2) if pairs_per_grp == 1 else grp_side
            w_grp_base = (
                (w_pairs_ptr + w_side_off + grp8 * (t * 4) + (grp_side & 3))
                if pairs_per_grp == 1
                else (w_pairs_ptr + w_side_off + grp8 * (t * 2))
            )

            j_pin = gl.zeros([threads], gl.int32, layout)
            for pass_id in gl.static_range(2):
                for step in range((2 * span) if pass_id == 0 else t):
                    t_src = (
                        step
                        if pass_id != 0
                        else ((step - span) if step >= span else (t - span + step))
                    )
                    if double_buf:
                        in_phase = step & 1
                        p_base = p_base0 + in_phase * phase_bytes
                        o_addr = o_addr0 + (in_phase ^ 1) * phase_bytes
                    else:
                        p_base = p_base0
                        o_addr = o_addr0
                    write_bp = True if pass_id != 0 else (step >= span)

                    if pairs_per_grp == 1:
                        _viterbi_step_1pair(
                            gl.load(w_grp_base + t_src * 4), q_base, p_base, o_addr,
                            bp_dst, t_src, g_tid, zero_u32, write_bp,
                            na, states_per_th, share_p, q_stride_bytes, p_stride_bytes,
                            bp_step_u32, bp_mode, double_buf, grp_threads, use_smem_bp,
                        )  # fmt: skip
                    else:
                        w01 = gl.load(w_grp_base + t_src * 2 + 0)
                        w23 = gl.load(w_grp_base + t_src * 2 + 1)
                        _viterbi_step_4pair(
                            w01.to(gl.uint32), (w01 >> 32).to(gl.uint32),
                            w23.to(gl.uint32), (w23 >> 32).to(gl.uint32),
                            q_base, p_base, o_addr, bp_dst, t_src, g_tid, zero_u32, write_bp,
                            na, states_per_th, share_p, q_stride_bytes, p_stride_bytes,
                            bp_step_u32, bp_mode, double_buf, grp_threads,
                        )  # fmt: skip

                if pass_id == 0:
                    j_pin = _pass0_argmin_and_pin(
                        ws_grp_base, o_addr0, bp_dst, g_tid, j_base,
                        step_bits, m, span, grp_threads, states_per_th, pairs_per_grp,
                        bp_step_u32, bp_mode, use_smem_bp,
                    )  # fmt: skip

            # Order Pass 1 step T-1 BP stores before traceback loads (and ws_grp_base reuse).
            _group_sync(grp_threads)

            x_side_off = gl.where(is_v, x_rot_side_stride, 0) if fuse_kv else 0
            if use_smem_bp and pairs_per_grp == 1:
                # Cooperatively preload 2*T fp16 x_rot_t values (as T u32 pairs) into ws_smem.
                # Keeps sequential fp32 reduction bit-exact without 256 serial L2 loads.
                x_pair_u32_base = (
                    x_side_off + (grp8 >> 3) * (t * 32) + (grp8 & 7) * 4 + (grp_side & 3)
                )
                iters_x: gl.constexpr = t // grp_threads
                for ci in gl.static_range(iters_x):
                    el = ci * grp_threads + g_tid
                    sts_u32(
                        ws_grp_base + el * 4,
                        gl.load(x_rot_t_ptr + x_pair_u32_base + el.to(gl.int64) * 32),
                    )
                _group_sync(grp_threads)

            g_warp = g_tid // 32
            lane = g_tid & 31
            if pairs_per_grp == 1:
                sub = lane & 1
                active_lane = (g_tid < 2) if w_grp > 1 else (lane < 2)
            else:
                sub = (
                    (g_warp * toks_per_warp + (lane & (toks_per_warp - 1)))
                    if w_grp > 1
                    else (lane & 7)
                )
                active_lane = (lane < toks_per_warp) if w_grp > 1 else (lane < 8)

            tok_global = grp_side * toks_per_grp + sub.to(gl.int64)
            in_tok = in_bounds_grp & (tok_global < total_tokens)
            safe_tok = gl.where(in_tok, tok_global, 0)
            page_local = safe_tok // toks_per_page_blk
            rem = safe_tok % toks_per_page_blk
            h_kv = rem // page_tok
            tok_in_page = rem % page_tok
            dst_page = gl.load(page_ids_ptr + page_local, mask=active_lane & in_tok, other=-1).to(
                gl.int32
            )
            active = active_lane & in_tok & (dst_page >= 0) & (dst_page < num_pool_pages)
            dst_page64 = gl.where(active, dst_page, 0).to(gl.int64)

            rms_side_off = gl.where(is_v, x_rms_side_stride, 0) if fuse_kv else 0
            bs_s0_use = gl.where(is_v, v_bs_s0, k_bs_s0) if fuse_kv else k_bs_s0
            sc_s0_use = gl.where(is_v, v_sc_s0, k_sc_s0) if fuse_kv else k_sc_s0
            bs_tok_base = dst_page64 * bs_s0_use + h_kv * (page_tok * wpb) + tok_in_page * wpb
            sc_off = dst_page64 * sc_s0_use + h_kv * page_tok + tok_in_page
            tok_in_grp8 = ((grp_side & 3) * 2 + sub) if pairs_per_grp == 1 else sub
            x_grp_base = (
                x_side_off + (grp8 >> 3) * (t * 64) + (grp8 & 7) * 8 + tok_in_grp8.to(gl.int64)
            )

            j = gl.where(active, j_pin, 0)
            word_acc = zero_u32
            xq = gl.zeros([threads], gl.float32, layout)
            qq = gl.zeros([threads], gl.float32, layout)
            bit_pos = 0
            word_idx = 0

            for elem in range(t):
                t_fwd = t - 1 - elem
                a = _load_bp_action(
                    bp_dst, t_fwd, j, active, sub, bp_step_u32, bp_mode, pairs_per_grp, use_smem_bp
                )
                st = (a << m) | j
                q_val = (dp4a_fix8_rnd(st.to(gl.uint32) * _CODE_HASH_MUL) >> 8).to(
                    gl.float32
                ) * inv_scale
                if use_smem_bp and pairs_per_grp == 1:
                    x_val = lds_f16_to_f32_if(ws_grp_base + elem * 4 + sub * 2, active)
                else:
                    x_val = gl.load(
                        x_rot_t_ptr + x_grp_base + elem * 64, mask=active, other=0.0
                    ).to(gl.float32)
                xq = xq + x_val * q_val
                qq = qq + q_val * q_val

                sym = (st & k_mask).to(gl.uint32)
                word_acc = word_acc | (sym << bit_pos)
                next_bp = bit_pos + step_bits
                if next_bp >= 32:
                    _store_side_value(
                        k_bs_ptr, v_bs_ptr, bs_tok_base + word_idx, word_acc, word_acc,
                        active, is_v, fuse_kv, groups_per_cta,
                    )  # fmt: skip
                    word_idx = word_idx + 1
                    rem_b = next_bp - 32
                    word_acc = (sym >> (step_bits - rem_b)) if rem_b > 0 else zero_u32
                    bit_pos = rem_b
                else:
                    bit_pos = next_bp
                j = st >> step_bits

            rms = gl.load(x_rms_ptr + rms_side_off + safe_tok, mask=active, other=0.0)
            scale_eff = ((xq / gl.maximum(qq, 1e-8)) * inv_scale) * rms
            k_scale_val = gl.maximum(scale_eff, 0.0) if ((not fuse_kv) and is_value) else scale_eff
            v_scale_val = gl.maximum(scale_eff, 0.0)
            _store_side_value(
                k_sc_ptr, v_sc_ptr, sc_off, k_scale_val, v_scale_val,
                active, is_v, fuse_kv, groups_per_cta,
            )  # fmt: skip

            if w_grp > 1:
                _group_sync(grp_threads)

        grp_base += grid_slots

    # Keep shared buffers live across the persistent loop so Triton allocates disjoint SMEM.
    if use_smem_bp:
        gl.inline_asm("", ("r", "r", "r"), [q_smem, ws_smem, bp_smem], (), is_pure=False)
    else:
        gl.inline_asm("", ("r", "r"), [q_smem, ws_smem], (), is_pure=False)


__all__ = ["trellis_kv_viterbi_encode_paged_nvidia_kernel"]
