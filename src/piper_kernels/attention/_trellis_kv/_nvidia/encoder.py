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
    lds_u32,
    lds_v2_u32,
    lds_v4_u32,
    pack_4pair_bytes,
    redux_min_u32,
    shared_address,
    shfl_idx_imm_u32,
    stg_v2_u32,
    stg_v4_u32,
    sts_u32_if,
    sts_v4_u32,
    viterbi_h2_first_4pairs,
    viterbi_h2_step_4pairs,
    warp_sync,
)
from .policy import TrellisKVEncoderSchedule, select_encoder_schedule

_ID_SHARED = gl.constexpr(gl.SwizzledSharedLayout(1, 1, 1, [0]))
_CODE_HASH_MUL = gl.constexpr(TRELLIS_KV_CODE_HASH_MULTIPLIER)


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
    """Synchronize the threads cooperating on one 8-token group (1-warp or full CTA)."""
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
def _load_bp_action(
    bp_slot_base,
    t_step,
    j,
    mask,
    sub,
    BP_STEP_U32: gl.constexpr,
    BP_MODE: gl.constexpr,
):
    """Load and unpack one token's backpointer action from packed ``bp_slot_base``."""
    if BP_MODE == 0:
        bp_w = gl.load(
            bp_slot_base + t_step * BP_STEP_U32 + (j >> 1).to(gl.int64),
            mask=mask,
            other=0,
        )
        half_shift = ((j & 1) * 16).to(gl.uint32)
        return ((bp_w >> (half_shift + (sub * 2).to(gl.uint32))) & 0x3).to(gl.int32)
    if BP_MODE == 1:
        bp_w = gl.load(
            bp_slot_base + t_step * BP_STEP_U32 + j.to(gl.int64),
            mask=mask,
            other=0,
        )
        return ((bp_w >> (sub * 4).to(gl.uint32)) & 0xF).to(gl.int32)
    bp_w = gl.load(
        bp_slot_base + t_step * BP_STEP_U32 + j.to(gl.int64) * 2 + (sub >> 2).to(gl.int64),
        mask=mask,
        other=0,
    )
    return ((bp_w >> ((sub & 3) * 8).to(gl.uint32)) & 0xFF).to(gl.int32)


@gluon.jit
def _viterbi_step(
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
def _v1_viterbi_encode_paged_nvidia_kernel(
    w_pairs_u64_ptr,  # [num_groups, D, 2] uint64
    q0_h2_ptr,  # [2048] uint32
    bp_u32_ptr,  # [grid_slots, T, BP_STEP_U32] uint32 (packed for all K=2..6)
    x_rot_t_ptr,  # [cdiv(total_tokens, 64), D, 64] fp16
    x_rms_ptr,  # [num_groups * 8] fp32
    page_ids_ptr,  # [num_new_pages] int32
    bs_out_ptr,  # [num_pool_pages, kv_heads, PAGE_TOK, WPB] uint32
    scale_out_ptr,  # [num_pool_pages, kv_heads, PAGE_TOK] fp32
    bs_s0,
    sc_s0,
    num_groups,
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
):
    """Persistent NVIDIA SM80+ shared-codebook circular Viterbi DP + fused paged traceback encoder.

    Uses fused QTIP Algorithm 4 circular tail-biting seam pinning (``j_start == end_j``):
    Phase 1 runs ``SPAN`` cost-only steps from ``T - SPAN .. T - 1``, Phase 2 runs ``SPAN``
    overlap steps ``0 .. SPAN - 1`` writing temporary backpointers, Phase 3 finds the argmin at
    ``t = SPAN - 1`` and mini-traces back ``SPAN`` steps to pin ``j_pin``, Phase 4 runs the full
    pinned ``T``-step DP, and Phase 5 immediately traces back from ``j_pin`` into the paged pool.
    """
    THREADS: gl.constexpr = GROUPS_PER_CTA * GRP_THREADS
    NUM_WARPS: gl.constexpr = THREADS // 32
    W_GRP: gl.constexpr = GRP_THREADS // 32
    TOKS_PER_WARP: gl.constexpr = 8 // W_GRP
    N_STATES: gl.constexpr = 1 << L
    M: gl.constexpr = L - K
    SHARE_P: gl.constexpr = M < K
    BP_MODE: gl.constexpr = 0 if K == 2 else (1 if K <= 4 else 2)
    K_MASK: gl.constexpr = (1 << K) - 1
    Q_STRIDE_BYTES: gl.constexpr = CAP * 4
    P_STRIDE_BYTES: gl.constexpr = 16 if SHARE_P else ((1 << (M - K)) * 16)
    PHASE_BYTES: gl.constexpr = CAP * 16
    WS_GRP_WORDS: gl.constexpr = (2 if DOUBLE_BUF else 1) * CAP * 4
    BP_STEP_U32: gl.constexpr = (CAP // 2) if BP_MODE == 0 else (CAP if BP_MODE == 1 else CAP * 2)

    layout: gl.constexpr = gl.BlockedLayout([1], [32], [NUM_WARPS], [0])
    tid = gl.arange(0, THREADS, layout).to(gl.int32)
    zero_u32 = gl.zeros([THREADS], gl.uint32, layout)

    q_smem = gl.allocate_shared_memory(gl.uint32, [N_STATES], _ID_SHARED)
    q_load_layout: gl.constexpr = gl.BlockedLayout([N_STATES // THREADS], [32], [NUM_WARPS], [0])
    q_smem.store(gl.load(q0_h2_ptr + gl.arange(0, N_STATES, q_load_layout)))
    ws_smem = gl.allocate_shared_memory(gl.uint32, [GROUPS_PER_CTA * WS_GRP_WORDS], _ID_SHARED)
    gl.barrier()

    q_addr = shared_address(q_smem)
    ws_addr = shared_address(ws_smem)

    g_in_cta = (tid // GRP_THREADS) if GROUPS_PER_CTA > 1 else 0
    g_tid = (tid % GRP_THREADS) if GROUPS_PER_CTA > 1 else tid
    ws_grp_base = (ws_addr + g_in_cta * (WS_GRP_WORDS * 4)) if GROUPS_PER_CTA > 1 else ws_addr
    # Adjacent STATES_PER_TH states per thread: because STATES_PER_TH <= 2^K, all states owned
    # by g_tid share the exact same prev_j = (a << (M - K)) | (j >> K).
    j_base = g_tid * STATES_PER_TH
    q_base = q_addr + j_base * 4
    p_base0 = ws_grp_base + (0 if SHARE_P else ((j_base >> K) * 16))
    o_addr0 = ws_grp_base + j_base * 16

    cta_id = gl.program_id(0).to(gl.int64)
    slot_id = (cta_id * GROUPS_PER_CTA + g_in_cta.to(gl.int64)) if GROUPS_PER_CTA > 1 else cta_id
    bp_slot_base = bp_u32_ptr + slot_id * (T * BP_STEP_U32)

    grp_base = cta_id * GROUPS_PER_CTA
    while grp_base < num_groups:
        grp_global = (grp_base + g_in_cta.to(gl.int64)) if GROUPS_PER_CTA > 1 else grp_base
        in_bounds_grp = grp_global < num_groups
        safe_grp = gl.where(in_bounds_grp, grp_global, 0) if GROUPS_PER_CTA > 1 else grp_global

        for s_i in gl.static_range(STATES_PER_TH):
            sts_v4_u32(o_addr0, zero_u32, zero_u32, zero_u32, zero_u32, s_i * 16)
        _group_sync(GRP_THREADS)

        w_grp_base = w_pairs_u64_ptr + safe_grp * (T * 2)

        # Two-pass circular Viterbi DP (statically unrolled into pass 0 + pass 1 so pass 1
        # compiles with constant write_bp=True and zero pass-selection phis):
        #   pass 0: 2*SPAN circular seam warmup/overlap (t = T-SPAN..T-1, 0..SPAN-1),
        #           then argmin + SPAN-step mini-traceback to pin j_pin into phase-0 costs.
        #   pass 1: Full pinned T-step DP (t = 0..T-1) writing final bp[0..T-1].
        j_pin = gl.zeros([THREADS], gl.int32, layout)
        for pass_id in gl.static_range(2):
            for step in range((2 * SPAN) if pass_id == 0 else T):
                t_src = (
                    step if pass_id != 0 else ((step - SPAN) if step >= SPAN else (T - SPAN + step))
                )
                w01 = gl.load(w_grp_base + t_src * 2 + 0)
                w23 = gl.load(w_grp_base + t_src * 2 + 1)
                if DOUBLE_BUF:
                    in_phase = step & 1
                    p_base = p_base0 + in_phase * PHASE_BYTES
                    o_addr = o_addr0 + (in_phase ^ 1) * PHASE_BYTES
                else:
                    p_base = p_base0
                    o_addr = o_addr0
                write_bp = True if pass_id != 0 else (step >= SPAN)
                _viterbi_step(
                    w01.to(gl.uint32),
                    (w01 >> 32).to(gl.uint32),
                    w23.to(gl.uint32),
                    (w23 >> 32).to(gl.uint32),
                    q_base, p_base, o_addr,
                    bp_slot_base, t_src, g_tid, zero_u32, write_bp,
                    NA, STATES_PER_TH, SHARE_P, Q_STRIDE_BYTES, P_STRIDE_BYTES,
                    BP_STEP_U32, BP_MODE, DOUBLE_BUF, GRP_THREADS,
                )  # fmt: skip

            if pass_id == 0:
                # Argmin at t = SPAN - 1 (phase 0 since 2*SPAN is even) -> mini-traceback SPAN.
                g_warp = g_tid // 32
                lane = g_tid & 31
                sub_all = lane & 7
                sub0 = (
                    (g_warp * TOKS_PER_WARP + (lane & (TOKS_PER_WARP - 1)))
                    if W_GRP > 1
                    else sub_all
                )
                active0 = (lane < TOKS_PER_WARP) if W_GRP > 1 else (lane < 8)
                ju0 = j_base.to(gl.uint32)
                es = _pack_cost_idx_8(lds_v4_u32(o_addr0, 0), ju0)
                for s_i in gl.static_range(1, STATES_PER_TH):
                    ks = _pack_cost_idx_8(lds_v4_u32(o_addr0, s_i * 16), ju0 + s_i)
                    es = [gl.minimum(es[i], ks[i]) for i in (0, 1, 2, 3, 4, 5, 6, 7)]
                es = [redux_min_u32(e) for e in es]

                mine = es[7]
                for i in gl.static_range(7):
                    mine = gl.where(sub_all == i, es[i], mine)

                # Order Pass 0 global BP stores before mini-traceback loads & ws_grp_base reuse.
                _group_sync(GRP_THREADS)
                if W_GRP > 1:
                    sts_u32_if(ws_grp_base + g_warp * 32 + lane * 4, mine, lane < 8)
                    _group_sync(GRP_THREADS)
                    best = lds_u32(ws_grp_base + sub0 * 4, 0)
                    for w_i in gl.static_range(1, W_GRP):
                        best = gl.minimum(best, lds_u32(ws_grp_base + sub0 * 4, w_i * 32))
                    mine = best

                j_pin = (mine & 0xFFFF).to(gl.int32)
                for step_tb in range(SPAN):
                    t_tb = SPAN - 1 - step_tb
                    a_tb = _load_bp_action(
                        bp_slot_base, t_tb, j_pin, active0, sub0, BP_STEP_U32, BP_MODE
                    )
                    j_pin = ((a_tb << M) | j_pin) >> K

                # Broadcast the 8 pinned states across the group and write pinned phase-0 costs.
                if W_GRP > 1:
                    _group_sync(GRP_THREADS)
                    sts_u32_if(ws_grp_base + sub0 * 4, j_pin.to(gl.uint32), active0)
                    _group_sync(GRP_THREADS)
                    jp0, jp1, jp2, jp3 = lds_v4_u32(ws_grp_base, 0)
                    jp4, jp5, jp6, jp7 = lds_v4_u32(ws_grp_base, 16)
                    _group_sync(GRP_THREADS)
                else:
                    jp_u = j_pin.to(gl.uint32)
                    jp0 = shfl_idx_imm_u32(jp_u, 0)
                    jp1 = shfl_idx_imm_u32(jp_u, 1)
                    jp2 = shfl_idx_imm_u32(jp_u, 2)
                    jp3 = shfl_idx_imm_u32(jp_u, 3)
                    jp4 = shfl_idx_imm_u32(jp_u, 4)
                    jp5 = shfl_idx_imm_u32(jp_u, 5)
                    jp6 = shfl_idx_imm_u32(jp_u, 6)
                    jp7 = shfl_idx_imm_u32(jp_u, 7)

                INF16: gl.constexpr = 0x7C00
                for s_i in gl.static_range(STATES_PER_TH):
                    ju_s = (j_base + s_i).to(gl.uint32)
                    c0 = gl.where(ju_s == jp0, 0, INF16).to(gl.uint32) | (
                        gl.where(ju_s == jp1, 0, INF16).to(gl.uint32) << 16
                    )
                    c1 = gl.where(ju_s == jp2, 0, INF16).to(gl.uint32) | (
                        gl.where(ju_s == jp3, 0, INF16).to(gl.uint32) << 16
                    )
                    c2 = gl.where(ju_s == jp4, 0, INF16).to(gl.uint32) | (
                        gl.where(ju_s == jp5, 0, INF16).to(gl.uint32) << 16
                    )
                    c3 = gl.where(ju_s == jp6, 0, INF16).to(gl.uint32) | (
                        gl.where(ju_s == jp7, 0, INF16).to(gl.uint32) << 16
                    )
                    sts_v4_u32(o_addr0, c0, c1, c2, c3, s_i * 16)
                _group_sync(GRP_THREADS)

        # Order Pass 1 step T-1 global BP stores before traceback loads.
        _group_sync(GRP_THREADS)

        # Fused paged traceback starting from exact pinned state j_pin.
        g_warp = g_tid // 32
        lane = g_tid & 31
        sub = (g_warp * TOKS_PER_WARP + (lane & (TOKS_PER_WARP - 1))) if W_GRP > 1 else (lane & 7)
        active_lane = (lane < TOKS_PER_WARP) if W_GRP > 1 else (lane < 8)
        tok_global = safe_grp * 8 + sub.to(gl.int64)
        in_tok = in_bounds_grp & (tok_global < total_tokens)
        safe_tok = gl.where(in_tok, tok_global, 0)
        toks_per_page_blk = kv_heads * PAGE_TOK
        page_local = safe_tok // toks_per_page_blk
        rem = safe_tok % toks_per_page_blk
        h_kv = rem // PAGE_TOK
        tok_in_page = rem % PAGE_TOK
        dst_page = gl.load(page_ids_ptr + page_local, mask=active_lane & in_tok, other=-1).to(
            gl.int32
        )
        active = active_lane & in_tok & (dst_page >= 0) & (dst_page < num_pool_pages)
        dst_page64 = gl.where(active, dst_page, 0).to(gl.int64)

        j = j_pin
        bs_tok_base = dst_page64 * bs_s0 + h_kv * (PAGE_TOK * WPB) + tok_in_page * WPB
        x_grp_base = (safe_grp >> 3) * (T * 64) + (safe_grp & 7) * 8 + sub.to(gl.int64)

        word_acc = zero_u32
        xq = gl.zeros([THREADS], gl.float32, layout)
        qq = gl.zeros([THREADS], gl.float32, layout)
        bit_pos = 0
        word_idx = 0

        for elem in range(T):
            t_fwd = T - 1 - elem
            a = _load_bp_action(bp_slot_base, t_fwd, j, active, sub, BP_STEP_U32, BP_MODE)

            st = (a << M) | j
            q_val = (dp4a_fix8_rnd(st.to(gl.uint32) * _CODE_HASH_MUL) >> 8).to(
                gl.float32
            ) * INV_SCALE
            x_val = gl.load(x_rot_t_ptr + x_grp_base + elem * 64, mask=active, other=0.0).to(
                gl.float32
            )
            xq = xq + x_val * q_val
            qq = qq + q_val * q_val

            sym = (st & K_MASK).to(gl.uint32)
            word_acc = word_acc | (sym << bit_pos)
            next_bp = bit_pos + K
            if next_bp >= 32:
                gl.store(bs_out_ptr + bs_tok_base + word_idx, word_acc, mask=active)
                word_idx = word_idx + 1
                rem_b = next_bp - 32
                word_acc = (sym >> (K - rem_b)) if rem_b > 0 else zero_u32
                bit_pos = rem_b
            else:
                bit_pos = next_bp
            j = st >> K

        sc_off = dst_page64 * sc_s0 + h_kv * PAGE_TOK + tok_in_page
        rms = gl.load(x_rms_ptr + safe_tok, mask=active, other=0.0)
        scale_eff = ((xq / gl.maximum(qq, 1e-8)) * INV_SCALE) * rms
        if IS_VALUE:
            scale_eff = gl.maximum(scale_eff, 0.0)
        gl.store(scale_out_ptr + sc_off, scale_eff, mask=active)

        if W_GRP > 1:
            # Ensure all warps finish reading bp_slot_base and ws_grp_base before the next group.
            _group_sync(GRP_THREADS)

        grp_base += grid_slots

    # Keep both shared buffers live across the persistent loop so Triton allocates disjoint SMEM.
    gl.inline_asm("", ("r", "r"), [q_smem, ws_smem], (), is_pure=False)


def _launch_fused_nvidia_viterbi(
    schedule: TrellisKVEncoderSchedule,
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
) -> None:
    """Size persistent SM-wave scratch slots and launch the fused NVIDIA Viterbi encoder."""
    dev = w_pairs_u64.device
    l_bits = TRELLIS_KV_STATE_BITS
    cap = 1 << (l_bits - bpw)
    bp_step_u32 = (cap // 2) if bpw == 2 else (cap if bpw <= 4 else cap * 2)
    bp_bytes_per_grp = head_dim * bp_step_u32 * 4
    num_sms = max(1, device_sm_count(dev))
    g_cta = schedule.groups_per_cta
    needed_ctas = (num_groups + g_cta - 1) // g_cta
    max_ctas_per_sm_by_mem = (schedule.l2_budget_mb * 1024 * 1024) // max(
        1, num_sms * bp_bytes_per_grp * g_cta
    )
    ctas_per_sm = max(1, min(schedule.target_ctas_per_sm, max_ctas_per_sm_by_mem))
    grid_ctas = min(needed_ctas, num_sms * ctas_per_sm)
    grid_slots = grid_ctas * g_cta
    bp_u32 = torch.empty((grid_slots, head_dim, bp_step_u32), dtype=torch.uint32, device=dev)
    with device_context(dev):
        _v1_viterbi_encode_paged_nvidia_kernel[(grid_ctas,)](
            w_pairs_u64,
            q0_h2,
            bp_u32,
            x_rot_t,
            x_rms,
            page_ids,
            bitstreams,
            scales,
            bs_s0,
            sc_s0,
            num_groups,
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
            num_warps=schedule.threads // 32,
        )


def plan_encoder_nvidia(device: torch.device, bpw: int) -> EncoderPlan:
    """Build the NVIDIA SM8x/SM12x fused encoder plan for ``freeze_trellis_kv_pages_driver``."""
    target = AcceleratorTarget.from_device(device)
    schedule = select_encoder_schedule(target, bpw=bpw)
    return EncoderPlan(
        rht_num_warps=schedule.rht_num_warps,
        run_fused=partial(_launch_fused_nvidia_viterbi, schedule, bpw),
    )


__all__ = ["_v1_viterbi_encode_paged_nvidia_kernel", "plan_encoder_nvidia"]
