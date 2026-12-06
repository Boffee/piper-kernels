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
def _viterbi_step(
    w0,
    w1,
    w2,
    w3,
    q_base,
    p_base,
    o_addr,
    bp_step_ptr,
    g_tid,
    zero_u32,
    NA: gl.constexpr,
    STATES: gl.constexpr,
    SHARE_P: gl.constexpr,
    Q_STRIDE_BYTES: gl.constexpr,
    P_STRIDE_BYTES: gl.constexpr,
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
    w_pairs_u64_ptr,  # [num_groups, D + 1, 2] uint64
    q0_h2_ptr,  # [2048] uint32
    bp_u32_ptr,  # [grid_slots, T, BP_STEP_U32] uint32 (packed for all K=2..6)
    x_rot_t_ptr,  # [cdiv(total_tokens, 64), D, 64] fp16
    x_rms_ptr,  # [total_tokens] fp32
    page_ids_ptr,  # [num_new_pages] int32
    bs_out_ptr,  # [num_pool_pages, kv_heads, PAGE_TOK, WPB] uint32
    seed_out_ptr,  # [num_pool_pages, kv_heads, PAGE_TOK] uint16
    scale_out_ptr,  # [num_pool_pages, kv_heads, PAGE_TOK] fp32
    bs_s0,
    sd_s0,
    sc_s0,
    num_groups,
    grid_slots,
    num_pool_pages,
    kv_heads,
    PAGE_TOK: gl.constexpr,
    T: gl.constexpr,
    L: gl.constexpr,
    K: gl.constexpr,
    CAP: gl.constexpr,
    NA: gl.constexpr,
    WPB: gl.constexpr,
    INV_SCALE: gl.constexpr,
    IS_VALUE: gl.constexpr,
    GROUPS_PER_CTA: gl.constexpr,
    GRP_THREADS: gl.constexpr,
    STATES_PER_TH: gl.constexpr,
    DOUBLE_BUF: gl.constexpr,
):
    """Persistent NVIDIA SM80+ shared-codebook Viterbi DP + fused paged traceback encoder.

    - ``K=4..6`` pack 4 independent 1-warp groups/CTA sharing one 8 KB ``q_smem`` codebook
      with warp-only synchronization (zero CTA barriers) and 10-16 KB SMEM/CTA.
    - ``K=2..3`` run 1 group/CTA (4w/2w) with 4 adjacent states/thread (4x ``LDS.128`` reuse)
      and distribute the 8-token traceback across all ``W_GRP`` warps in parallel.
    - Every rate issues coalesced ``STG.64``/``STG.128`` backpointer stores into persistent
      L2/scratch slots and immediately traces back into the paged pool in the same kernel.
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

    g_in_cta = tid // GRP_THREADS
    g_tid = tid % GRP_THREADS
    ws_grp_base = ws_addr + g_in_cta * (WS_GRP_WORDS * 4)
    # Adjacent STATES_PER_TH states per thread: because STATES_PER_TH <= 2^K, all states owned
    # by g_tid share the exact same prev_j = (a << (M - K)) | (j >> K).
    j_base = g_tid * STATES_PER_TH
    q_base = q_addr + j_base * 4
    p_off = 0 if SHARE_P else ((j_base >> K) * 16)
    o_off = j_base * 16

    cta_id = gl.program_id(0).to(gl.int64)
    slot_id = cta_id * GROUPS_PER_CTA + g_in_cta.to(gl.int64)
    bp_slot_base = bp_u32_ptr + slot_id * (T * BP_STEP_U32)

    grp_base = cta_id * GROUPS_PER_CTA
    while grp_base < num_groups:
        grp_global = grp_base + g_in_cta.to(gl.int64)
        in_bounds_grp = grp_global < num_groups
        safe_grp = gl.where(in_bounds_grp, grp_global, 0)

        for s_i in gl.static_range(STATES_PER_TH):
            sts_v4_u32(ws_grp_base + o_off, zero_u32, zero_u32, zero_u32, zero_u32, s_i * 16)
        _group_sync(GRP_THREADS)

        w_grp_base = w_pairs_u64_ptr + safe_grp * ((T + 1) * 2)
        w01_cur = gl.load(w_grp_base + 0)
        w23_cur = gl.load(w_grp_base + 1)

        for t in range(T):
            w01_nxt = gl.load(w_grp_base + (t + 1) * 2 + 0)
            w23_nxt = gl.load(w_grp_base + (t + 1) * 2 + 1)
            w0 = w01_cur.to(gl.uint32)
            w1 = (w01_cur >> 32).to(gl.uint32)
            w2 = w23_cur.to(gl.uint32)
            w3 = (w23_cur >> 32).to(gl.uint32)

            if DOUBLE_BUF:
                in_phase = t & 1
                p_base = ws_grp_base + in_phase * PHASE_BYTES + p_off
                o_addr = ws_grp_base + (in_phase ^ 1) * PHASE_BYTES + o_off
            else:
                p_base = ws_grp_base + p_off
                o_addr = ws_grp_base + o_off

            _viterbi_step(
                w0, w1, w2, w3, q_base, p_base, o_addr,
                bp_slot_base + t * BP_STEP_U32, g_tid, zero_u32,
                NA, STATES_PER_TH, SHARE_P, Q_STRIDE_BYTES, P_STRIDE_BYTES,
                BP_MODE, DOUBLE_BUF, GRP_THREADS,
            )  # fmt: skip

            w01_cur, w23_cur = w01_nxt, w23_nxt

        # --- Fused end_j argmin via SM80+ redux.sync.min.u32 ---
        ju0 = j_base.to(gl.uint32)
        fin_phase: gl.constexpr = (T & 1) if DOUBLE_BUF else 0
        fin_addr = ws_grp_base + fin_phase * PHASE_BYTES + o_off
        es = _pack_cost_idx_8(lds_v4_u32(fin_addr, 0), ju0)
        for s_i in gl.static_range(1, STATES_PER_TH):
            ks = _pack_cost_idx_8(lds_v4_u32(fin_addr, s_i * 16), ju0 + s_i)
            es = [gl.minimum(es[i], ks[i]) for i in (0, 1, 2, 3, 4, 5, 6, 7)]
        es = [redux_min_u32(e) for e in es]

        g_warp = g_tid // 32
        lane = g_tid & 31
        sub_all = lane & 7
        mine = es[7]
        for i in gl.static_range(7):
            mine = gl.where(sub_all == i, es[i], mine)

        # Rendezvous all group threads before ws_grp_base reuse (W_GRP > 1) and order
        # step T-1's global BP stores before traceback loads (bar.sync implies membar.cta).
        _group_sync(GRP_THREADS)
        if W_GRP > 1:
            sts_u32_if(ws_grp_base + g_warp * 32 + lane * 4, mine, lane < 8)
            _group_sync(GRP_THREADS)
            # Distribute the 8 tokens evenly across all W_GRP warps (TOKS_PER_WARP each).
            sub = g_warp * TOKS_PER_WARP + (lane & (TOKS_PER_WARP - 1))
            best = lds_u32(ws_grp_base + sub * 4, 0)
            for w_i in gl.static_range(1, W_GRP):
                best = gl.minimum(best, lds_u32(ws_grp_base + sub * 4, w_i * 32))
            mine = best
            active_lane = lane < TOKS_PER_WARP
        else:
            sub = sub_all
            active_lane = lane < 8

        # --- Fused paged traceback (coordinates computed post-DP to keep loop regs low) ---
        tok_base = safe_grp * 8
        toks_per_page_blk = kv_heads * PAGE_TOK
        page_local = tok_base // toks_per_page_blk
        rem = tok_base % toks_per_page_blk
        h_kv = rem // PAGE_TOK
        tok_in_page = (rem % PAGE_TOK) + sub.to(gl.int64)
        dst_page = gl.load(page_ids_ptr + page_local, mask=in_bounds_grp, other=-1).to(gl.int32)
        active = active_lane & in_bounds_grp & (dst_page >= 0) & (dst_page < num_pool_pages)
        dst_page64 = gl.where(active, dst_page, 0).to(gl.int64)

        j = (mine & 0xFFFF).to(gl.int32)
        bs_tok_base = dst_page64 * bs_s0 + h_kv * (PAGE_TOK * WPB) + tok_in_page * WPB
        x_grp_base = (safe_grp >> 3) * (T * 64) + (safe_grp & 7) * 8 + sub.to(gl.int64)
        sub_shift2 = (sub * 2).to(gl.uint32)
        sub_shift4 = (sub * 4).to(gl.uint32)
        sub_word = (sub >> 2).to(gl.int64)
        sub_shift8 = ((sub & 3) * 8).to(gl.uint32)

        word_acc = zero_u32
        xq = gl.zeros([THREADS], gl.float32, layout)
        qq = gl.zeros([THREADS], gl.float32, layout)
        bit_pos = gl.zeros([THREADS], gl.int32, layout)
        word_idx = gl.zeros([THREADS], gl.int32, layout)

        for elem in range(T):
            t_fwd = T - 1 - elem
            if BP_MODE == 0:
                bp_w = gl.load(
                    bp_slot_base + t_fwd * BP_STEP_U32 + (j >> 1).to(gl.int64),
                    mask=active,
                    other=0,
                )
                half_shift = ((j & 1) * 16).to(gl.uint32)
                a = ((bp_w >> (half_shift + sub_shift2)) & 0x3).to(gl.int32)
            elif BP_MODE == 1:
                bp_w = gl.load(
                    bp_slot_base + t_fwd * BP_STEP_U32 + j.to(gl.int64),
                    mask=active,
                    other=0,
                )
                a = ((bp_w >> sub_shift4) & 0xF).to(gl.int32)
            else:
                bp_w = gl.load(
                    bp_slot_base + t_fwd * BP_STEP_U32 + j.to(gl.int64) * 2 + sub_word,
                    mask=active,
                    other=0,
                )
                a = ((bp_w >> sub_shift8) & 0xFF).to(gl.int32)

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
            word_acc = word_acc | (sym << bit_pos.to(gl.uint32))
            next_bp = bit_pos + K
            flush = next_bp >= 32
            gl.store(
                bs_out_ptr + bs_tok_base + word_idx.to(gl.int64),
                word_acc,
                mask=active & flush,
            )
            word_idx = word_idx + flush.to(gl.int32)
            rem_b = next_bp - 32
            word_acc = gl.where(
                flush,
                gl.where(rem_b > 0, sym >> ((K - rem_b) & 31).to(gl.uint32), zero_u32),
                word_acc,
            )
            bit_pos = gl.where(flush, rem_b, next_bp)
            j = st >> K

        sd_off = dst_page64 * sd_s0 + h_kv * PAGE_TOK + tok_in_page
        sc_off = dst_page64 * sc_s0 + h_kv * PAGE_TOK + tok_in_page
        gl.store(seed_out_ptr + sd_off, j.to(gl.uint16), mask=active)
        rms = gl.load(x_rms_ptr + tok_base + sub.to(gl.int64), mask=active, other=0.0)
        scale_eff = ((xq / gl.maximum(qq, 1e-8)) * INV_SCALE) * rms
        if IS_VALUE:
            scale_eff = gl.maximum(scale_eff, 0.0)
        gl.store(scale_out_ptr + sc_off, scale_eff, mask=active)

        if W_GRP > 1:
            # Ensure all warps finish reading bp_slot_base and ws_grp_base before the next group.
            _group_sync(GRP_THREADS)

        grp_base += grid_slots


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
    seeds: torch.Tensor,
    scales: torch.Tensor,
    bs_s0: int,
    sd_s0: int,
    sc_s0: int,
    num_groups: int,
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
            seeds,
            scales,
            bs_s0,
            sd_s0,
            sc_s0,
            num_groups,
            grid_slots,
            num_pool_pages,
            kv_heads,
            PAGE_TOK=page_tokens,
            T=head_dim,
            L=l_bits,
            K=bpw,
            CAP=cap,
            NA=1 << bpw,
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
        l2_budget_mb=schedule.l2_budget_mb,
        rht_num_warps=schedule.rht_num_warps,
        run_fused=partial(_launch_fused_nvidia_viterbi, schedule, bpw),
    )


__all__ = ["_v1_viterbi_encode_paged_nvidia_kernel", "plan_encoder_nvidia"]
