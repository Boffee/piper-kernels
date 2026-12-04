"""NVIDIA SM80+ Gluon V=1 L=11 (2-6 bpw) uncentered paged KV encoder with token-major scatter."""

# Gluon/Triton JIT kernels use uppercase constexpr conventions and wide pointer signatures.
# ruff: noqa: ANN001, ANN202, N803, N806, PLR0912, PLR0913, PLR0915, PLR0917
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false, reportOptionalMemberAccess=false, reportUnboundVariable=false

from __future__ import annotations

import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from piper_kernels._triton.targets import AcceleratorTarget

from ..driver import EncoderPlan
from .isa import (
    lds_u32,
    lds_v4_u32,
    pack_4pair_bytes,
    shared_address,
    shfl_idx_imm_u32,
    sts_v4_u32,
    viterbi_h2_first_4pairs,
    viterbi_h2_step_4pairs,
)
from .policy import select_encoder_schedule

_ID_SHARED = gl.constexpr(gl.SwizzledSharedLayout(1, 1, 1, [0]))


@gluon.jit
def _pack_4pair_2bits_u16(a0, a1, a2, a3):
    out = (
        (a0 & 3)
        | (((a0 >> 16) & 3) << 2)
        | ((a1 & 3) << 4)
        | (((a1 >> 16) & 3) << 6)
        | ((a2 & 3) << 8)
        | (((a2 >> 16) & 3) << 10)
        | ((a3 & 3) << 12)
        | (((a3 >> 16) & 3) << 14)
    )
    return out.to(gl.uint16)


@gluon.jit
def _pack_4pair_nibbles_u32(a0, a1, a2, a3):
    return (
        (a0 & 15)
        | (((a0 >> 16) & 15) << 4)
        | ((a1 & 15) << 8)
        | (((a1 >> 16) & 15) << 12)
        | ((a2 & 15) << 16)
        | (((a2 >> 16) & 15) << 20)
        | ((a3 & 15) << 24)
        | (((a3 >> 16) & 15) << 28)
    )


@gluon.jit
def _pack_cost_idx_8(c0, c1, c2, c3, ju):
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
def _v1_viterbi_fwd_nvidia_kernel(
    w_pairs_u64_ptr,  # [TOTAL_CTAS, D + 1, 2] uint64
    q0_h2_ptr,  # [2048] uint32
    bp_ptr,  # slice-local BP: u16 (K=2), u32 (K=3,4), or 2*u32 (K=5,6)
    end_j_ptr,  # [TOTAL_TOKENS] uint16
    cta_offset,
    T: gl.constexpr,
    L: gl.constexpr,
    K: gl.constexpr,
    CAP: gl.constexpr,
    NA: gl.constexpr,
    THREADS: gl.constexpr,
    STATES_PER_TH: gl.constexpr,
    USE_SHFL: gl.constexpr,
):
    """NVIDIA SM80+ Gluon half2 Viterbi forward DP + fused end_j argmin (8 tokens/CTA)."""
    local_cta = gl.program_id(0).to(gl.int64)
    global_cta = local_cta + cta_offset
    layout: gl.constexpr = gl.BlockedLayout([1], [32], [THREADS // 32], [0])
    tid = gl.arange(0, THREADS, layout).to(gl.int32)
    zero_u32 = gl.zeros([THREADS], gl.uint32, layout)

    N_STATES: gl.constexpr = 1 << L
    M: gl.constexpr = L - K
    BP_MODE: gl.constexpr = 0 if K == 2 else (1 if K <= 4 else 2)
    Q_STRIDE_BYTES: gl.constexpr = CAP * 4

    q_smem = gl.allocate_shared_memory(gl.uint32, [N_STATES], _ID_SHARED)
    q_load_layout: gl.constexpr = gl.BlockedLayout(
        [N_STATES // THREADS], [32], [THREADS // 32], [0]
    )
    q_smem.store(gl.load(q0_h2_ptr + gl.arange(0, N_STATES, q_load_layout)))

    if not USE_SHFL:
        WS_WORDS: gl.constexpr = 2 * CAP * 4
        ws_smem = gl.allocate_shared_memory(gl.uint32, [WS_WORDS], _ID_SHARED)
        ws_init_layout: gl.constexpr = gl.BlockedLayout(
            [WS_WORDS // THREADS], [32], [THREADS // 32], [0]
        )
        ws_smem.store(gl.zeros([WS_WORDS], gl.uint32, ws_init_layout))
        ws_addr = shared_address(ws_smem)
    else:
        c0_reg = zero_u32
        c1_reg = zero_u32
        c2_reg = zero_u32
        c3_reg = zero_u32

    if THREADS > 32:
        gl.barrier()

    q_addr = shared_address(q_smem)
    PHASE_BYTES: gl.constexpr = CAP * 16
    P_STRIDE_BYTES: gl.constexpr = 0 if USE_SHFL else ((1 << (M - K)) * 16)

    w_cta_base = w_pairs_u64_ptr + global_cta * ((T + 1) * 2)
    bp_step_stride: gl.constexpr = CAP * (2 if BP_MODE == 2 else 1)
    bp_cta_base = bp_ptr + local_cta * (T * bp_step_stride)

    q_base_0 = q_addr + tid * 4
    p_off_0 = 0 if USE_SHFL else ((tid >> K) * 16)
    o_off_0 = tid * 16

    w01_cur = gl.load(w_cta_base + 0)
    w23_cur = gl.load(w_cta_base + 1)

    for t in range(T):
        w01_nxt = gl.load(w_cta_base + (t + 1) * 2 + 0)
        w23_nxt = gl.load(w_cta_base + (t + 1) * 2 + 1)
        w0 = w01_cur.to(gl.uint32)
        w1 = (w01_cur >> 32).to(gl.uint32)
        w2 = w23_cur.to(gl.uint32)
        w3 = (w23_cur >> 32).to(gl.uint32)

        bp_step_base = bp_cta_base + t * bp_step_stride

        if USE_SHFL:
            j = tid
            b0 = zero_u32
            b1 = zero_u32
            b2 = zero_u32
            b3 = zero_u32
            a0 = zero_u32
            a1 = zero_u32
            a2 = zero_u32
            a3 = zero_u32
            for a_idx in gl.static_range(0, NA, 2):
                p0 = shfl_idx_imm_u32(c0_reg, a_idx // 2)
                p1 = shfl_idx_imm_u32(c1_reg, a_idx // 2)
                p2 = shfl_idx_imm_u32(c2_reg, a_idx // 2)
                p3 = shfl_idx_imm_u32(c3_reg, a_idx // 2)
                qa = lds_u32(q_base_0, a_idx * Q_STRIDE_BYTES)
                qb = lds_u32(q_base_0, (a_idx + 1) * Q_STRIDE_BYTES)
                if a_idx == 0:
                    b0, b1, b2, b3 = viterbi_h2_first_4pairs(w0, w1, w2, w3, qa, p0, p1, p2, p3)
                else:
                    b0, b1, b2, b3, a0, a1, a2, a3 = viterbi_h2_step_4pairs(
                        w0, w1, w2, w3, qa, p0, p1, p2, p3, b0, b1, b2, b3, a0, a1, a2, a3, a_idx
                    )
                b0, b1, b2, b3, a0, a1, a2, a3 = viterbi_h2_step_4pairs(
                    w0, w1, w2, w3, qb, p0, p1, p2, p3, b0, b1, b2, b3, a0, a1, a2, a3, a_idx + 1
                )

            c0_reg, c1_reg, c2_reg, c3_reg = b0, b1, b2, b3
            bp_lo, bp_hi = pack_4pair_bytes(a0, a1, a2, a3)
            gl.store(bp_step_base + j * 2 + 0, bp_lo)
            gl.store(bp_step_base + j * 2 + 1, bp_hi)
        else:
            in_phase = t & 1
            out_phase = in_phase ^ 1
            in_base = ws_addr + in_phase * PHASE_BYTES
            out_base = ws_addr + out_phase * PHASE_BYTES

            for s_i in gl.static_range(STATES_PER_TH):
                j = tid + s_i * THREADS
                q_base = q_base_0 + s_i * (THREADS * 4)
                p_base = in_base + (p_off_0 + s_i * ((THREADS >> K) * 16))
                o_addr = out_base + (o_off_0 + s_i * (THREADS * 16))

                q0 = lds_u32(q_base, 0)
                p0, p1, p2, p3 = lds_v4_u32(p_base, 0)
                b0, b1, b2, b3 = viterbi_h2_first_4pairs(w0, w1, w2, w3, q0, p0, p1, p2, p3)
                a0 = zero_u32
                a1 = zero_u32
                a2 = zero_u32
                a3 = zero_u32

                for a_idx in gl.static_range(1, NA):
                    q_cur = lds_u32(q_base, a_idx * Q_STRIDE_BYTES)
                    p0, p1, p2, p3 = lds_v4_u32(p_base, a_idx * P_STRIDE_BYTES)
                    b0, b1, b2, b3, a0, a1, a2, a3 = viterbi_h2_step_4pairs(
                        w0, w1, w2, w3, q_cur, p0, p1, p2, p3, b0, b1, b2, b3, a0, a1, a2, a3, a_idx
                    )

                sts_v4_u32(o_addr, b0, b1, b2, b3, 0)

                if BP_MODE == 0:
                    gl.store(bp_step_base + j, _pack_4pair_2bits_u16(a0, a1, a2, a3))
                elif BP_MODE == 1:
                    gl.store(bp_step_base + j, _pack_4pair_nibbles_u32(a0, a1, a2, a3))
                else:
                    bp_lo, bp_hi = pack_4pair_bytes(a0, a1, a2, a3)
                    gl.store(bp_step_base + j * 2 + 0, bp_lo)
                    gl.store(bp_step_base + j * 2 + 1, bp_hi)

            if THREADS > 32:
                gl.barrier()

        w01_cur, w23_cur = w01_nxt, w23_nxt

    if USE_SHFL:
        e0, e1, e2, e3, e4, e5, e6, e7 = _pack_cost_idx_8(
            c0_reg, c1_reg, c2_reg, c3_reg, tid.to(gl.uint32)
        )
    else:
        final_phase = T & 1
        fin_base = ws_addr + final_phase * PHASE_BYTES
        e0, e1, e2, e3, e4, e5, e6, e7 = (zero_u32,) * 8
        for s_i in gl.static_range(STATES_PER_TH):
            ju = (tid + s_i * THREADS).to(gl.uint32)
            f_addr = fin_base + (o_off_0 + s_i * (THREADS * 16))
            fc0, fc1, fc2, fc3 = lds_v4_u32(f_addr, 0)
            k0, k1, k2, k3, k4, k5, k6, k7 = _pack_cost_idx_8(fc0, fc1, fc2, fc3, ju)
            if s_i == 0:
                e0, e1, e2, e3, e4, e5, e6, e7 = k0, k1, k2, k3, k4, k5, k6, k7
            else:
                e0 = gl.minimum(e0, k0)
                e1 = gl.minimum(e1, k1)
                e2 = gl.minimum(e2, k2)
                e3 = gl.minimum(e3, k3)
                e4 = gl.minimum(e4, k4)
                e5 = gl.minimum(e5, k5)
                e6 = gl.minimum(e6, k6)
                e7 = gl.minimum(e7, k7)

    m0 = (gl.min(e0, axis=0) & 0xFFFF).to(gl.uint16)
    m1 = (gl.min(e1, axis=0) & 0xFFFF).to(gl.uint16)
    m2 = (gl.min(e2, axis=0) & 0xFFFF).to(gl.uint16)
    m3 = (gl.min(e3, axis=0) & 0xFFFF).to(gl.uint16)
    m4 = (gl.min(e4, axis=0) & 0xFFFF).to(gl.uint16)
    m5 = (gl.min(e5, axis=0) & 0xFFFF).to(gl.uint16)
    m6 = (gl.min(e6, axis=0) & 0xFFFF).to(gl.uint16)
    m7 = (gl.min(e7, axis=0) & 0xFFFF).to(gl.uint16)

    end_val = gl.where(tid == 0, m0, m7)
    end_val = gl.where(tid == 1, m1, end_val)
    end_val = gl.where(tid == 2, m2, end_val)
    end_val = gl.where(tid == 3, m3, end_val)
    end_val = gl.where(tid == 4, m4, end_val)
    end_val = gl.where(tid == 5, m5, end_val)
    end_val = gl.where(tid == 6, m6, end_val)
    gl.store(end_j_ptr + global_cta * 8 + tid, end_val, mask=tid < 8)


def plan_encoder_nvidia(device: torch.device, bpw: int) -> EncoderPlan:
    """Build the NVIDIA SM8x/SM12x encoder plan for ``driver.freeze_trellis_kv_pages_driver``."""
    target = AcceleratorTarget.from_device(device)
    schedule = select_encoder_schedule(target, bpw=bpw)
    return EncoderPlan(
        l2_budget_mb=schedule.l2_budget_mb,
        rht_num_warps=schedule.rht_num_warps,
        traceback_num_warps=schedule.traceback_num_warps,
        is_nvidia=True,
        viterbi_kernel=_v1_viterbi_fwd_nvidia_kernel,
        viterbi_kwargs={
            "THREADS": schedule.threads,
            "STATES_PER_TH": schedule.states_per_thread,
            "USE_SHFL": schedule.use_shfl,
            "num_warps": schedule.threads // 32,
        },
    )


__all__ = ["_v1_viterbi_fwd_nvidia_kernel", "plan_encoder_nvidia"]
