"""RDNA4 Gluon V=1 L=11 (2-6 bpw) uncentered paged KV encoder with token-major scatter."""

# Gluon/Triton JIT kernels use uppercase constexpr conventions and wide pointer signatures.
# ruff: noqa: ANN001, ANN202, N803, N806, PLR0912, PLR0913, PLR0915, PLR0917, SIM108
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false, reportOptionalMemberAccess=false, reportUnboundVariable=false

from __future__ import annotations

from functools import cache

import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.runtime import device_context

from .._pool import (
    TRELLIS_KV_CODE_OFFSET,
    TRELLIS_KV_INV_CODE_SCALE,
    TRELLIS_KV_LCG_M1,
    TRELLIS_KV_MB_FIXED,
    TRELLIS_KV_STATE_BITS,
)
from ..triton import _rht_uncentered_pack_kernel

_CSCALE = 0.5
_ID_SHARED = gl.constexpr(gl.SwizzledSharedLayout(1, 1, 1, [0]))


def _scale_mult_for_bpw(bpw: int) -> float:
    return {2: 1.05, 3: 1.10, 4: 1.15, 5: 1.20, 6: 1.25}[bpw]


@cache
def _get_v1_l11_codebook_h2(device: torch.device) -> torch.Tensor:
    """Build and cache the 2048-entry Fix8+Rnd half2 codebook table (8 KB) on ``device``."""
    with torch.inference_mode(False), torch.no_grad():
        st = torch.arange(1 << TRELLIS_KV_STATE_BITS, dtype=torch.int64, device="cpu")
        h0 = (st * TRELLIS_KV_LCG_M1) & 0xFFFFFFFF
        bsum = (h0 & 0xFF) + ((h0 >> 8) & 0xFF) + ((h0 >> 16) & 0xFF) + ((h0 >> 24) & 0xFF)
        q_int = ((bsum - TRELLIS_KV_CODE_OFFSET) * TRELLIS_KV_MB_FIXED + 128) >> 8
        q_f = q_int.to(torch.float32) * (TRELLIS_KV_INV_CODE_SCALE * _CSCALE)
        q_h = q_f.to(torch.float16).view(torch.uint16).to(torch.int64)
        q_h2 = (q_h | (q_h << 16)).to(torch.uint32)
        return q_h2.to(device=device)


def _v1_threads(cap: int) -> int:
    return min(max(32, cap), 256)


def _compute_slice_ctas(
    num_ctas: int, head_dim: int, cap: int, bpw: int, l2_budget_mb: int = 24
) -> int:
    """Slice Viterbi backpointers to fit Infinity Cache (aligned to 8 CTAs = 64 tokens)."""
    bp_bytes = 2 if bpw == 2 else (4 if bpw <= 4 else 8)
    bytes_per_cta = head_dim * cap * bp_bytes
    if num_ctas * bytes_per_cta <= l2_budget_mb * 1024 * 1024:
        return num_ctas
    max_ctas = (l2_budget_mb * 1024 * 1024) // bytes_per_cta
    max_ctas = max(512, (max_ctas // 8) * 8)
    return min(num_ctas, max_ctas)


@gluon.jit
def _lds_issue_qp(q_base, p_base, q_off: gl.constexpr, p_off: gl.constexpr):
    return gl.inline_asm_elementwise(
        asm=(
            f"ds_load_b32 $0, $3 offset:{q_off};\n\t"
            f"ds_load_b64 $1, $4 offset:{p_off};\n\t"
            f"ds_load_b64 $2, $4 offset:{p_off + 8};"
        ),
        constraints="=&v,=&v,=&v,v,v",
        args=[q_base, p_base],
        dtype=(gl.uint32, gl.uint64, gl.uint64),
        is_pure=False,
        pack=1,
    )


@gluon.jit
def _lds_issue_q2(q_base, qa_off: gl.constexpr, qb_off: gl.constexpr):
    return gl.inline_asm_elementwise(
        asm=(f"ds_load_b32 $0, $2 offset:{qa_off};\n\tds_load_b32 $1, $2 offset:{qb_off};"),
        constraints="=&v,=&v,v",
        args=[q_base],
        dtype=(gl.uint32, gl.uint32),
        is_pure=False,
        pack=1,
    )


@gluon.jit
def _rdna4_4pair_cost_lds(w0, w1, w2, w3, q_h2, p0, p1, p2, p3, wait_cnt: gl.constexpr):
    return gl.inline_asm_elementwise(
        asm=(
            f"s_wait_dscnt 0x{wait_cnt:x};\n\t"
            "v_pk_add_f16 $0, $4, $8 neg_lo:[0,1] neg_hi:[0,1];\n\t"
            "v_pk_add_f16 $1, $5, $8 neg_lo:[0,1] neg_hi:[0,1];\n\t"
            "v_pk_add_f16 $2, $6, $8 neg_lo:[0,1] neg_hi:[0,1];\n\t"
            "v_pk_add_f16 $3, $7, $8 neg_lo:[0,1] neg_hi:[0,1];\n\t"
            "v_pk_fma_f16 $0, $0, $0, $9;\n\t"
            "v_pk_fma_f16 $1, $1, $1, $10;\n\t"
            "v_pk_fma_f16 $2, $2, $2, $11;\n\t"
            "v_pk_fma_f16 $3, $3, $3, $12;"
        ),
        constraints="=&v,=&v,=&v,=&v,v,v,v,v,v,v,v,v,v",
        args=[w0, w1, w2, w3, q_h2, p0, p1, p2, p3],
        dtype=(gl.uint32, gl.uint32, gl.uint32, gl.uint32),
        is_pure=False,
        pack=1,
    )


@gluon.jit
def _rdna4_4pair_cost_readlane_pair(
    w0, w1, w2, w3, qa, qb, c0, c1, c2, c3, lane_imm: gl.constexpr, wait_cnt: gl.constexpr
):
    """L=11, K=6 (CAP=32, M<K): 1x readlane into SGPRs shared across both (2k, 2k+1)."""
    da0, da1, da2, da3, db0, db1, db2, db3, _s0, _s1, _s2, _s3 = gl.inline_asm_elementwise(
        asm=(
            f"v_readlane_b32 $8,  $18, {lane_imm};\n\t"
            f"v_readlane_b32 $9,  $19, {lane_imm};\n\t"
            f"v_readlane_b32 $10, $20, {lane_imm};\n\t"
            f"v_readlane_b32 $11, $21, {lane_imm};\n\t"
            f"s_wait_dscnt 0x{wait_cnt:x};\n\t"
            "v_pk_add_f16 $0, $12, $16 neg_lo:[0,1] neg_hi:[0,1];\n\t"
            "v_pk_add_f16 $1, $13, $16 neg_lo:[0,1] neg_hi:[0,1];\n\t"
            "v_pk_add_f16 $2, $14, $16 neg_lo:[0,1] neg_hi:[0,1];\n\t"
            "v_pk_add_f16 $3, $15, $16 neg_lo:[0,1] neg_hi:[0,1];\n\t"
            "v_pk_add_f16 $4, $12, $17 neg_lo:[0,1] neg_hi:[0,1];\n\t"
            "v_pk_add_f16 $5, $13, $17 neg_lo:[0,1] neg_hi:[0,1];\n\t"
            "v_pk_add_f16 $6, $14, $17 neg_lo:[0,1] neg_hi:[0,1];\n\t"
            "v_pk_add_f16 $7, $15, $17 neg_lo:[0,1] neg_hi:[0,1];\n\t"
            "v_pk_fma_f16 $0, $0, $0, $8;\n\t"
            "v_pk_fma_f16 $1, $1, $1, $9;\n\t"
            "v_pk_fma_f16 $2, $2, $2, $10;\n\t"
            "v_pk_fma_f16 $3, $3, $3, $11;\n\t"
            "v_pk_fma_f16 $4, $4, $4, $8;\n\t"
            "v_pk_fma_f16 $5, $5, $5, $9;\n\t"
            "v_pk_fma_f16 $6, $6, $6, $10;\n\t"
            "v_pk_fma_f16 $7, $7, $7, $11;"
        ),
        constraints="=&v,=&v,=&v,=&v,=&v,=&v,=&v,=&v,=&s,=&s,=&s,=&s,v,v,v,v,v,v,v,v,v,v",
        args=[w0, w1, w2, w3, qa, qb, c0, c1, c2, c3],
        dtype=(gl.uint32,) * 12,
        is_pure=False,
        pack=1,
    )
    return da0, da1, da2, da3, db0, db1, db2, db3


@gluon.jit
def _rdna4_tag_8(d0, d1, d2, d3, a_const: gl.constexpr):
    if a_const == 0:
        asm_str: gl.constexpr = (
            "v_lshlrev_b32 $0, 16, $8;\n\tv_lshlrev_b32 $2, 16, $9;\n\t"
            "v_lshlrev_b32 $4, 16, $10;\n\tv_lshlrev_b32 $6, 16, $11;\n\t"
            "v_and_b32 $1, 0xffff0000, $8;\n\tv_and_b32 $3, 0xffff0000, $9;\n\t"
            "v_and_b32 $5, 0xffff0000, $10;\n\tv_and_b32 $7, 0xffff0000, $11;"
        )
    else:
        asm_str: gl.constexpr = (
            f"v_lshl_or_b32 $0, $8, 16, {a_const};\n\t"
            f"v_lshl_or_b32 $2, $9, 16, {a_const};\n\t"
            f"v_lshl_or_b32 $4, $10, 16, {a_const};\n\t"
            f"v_lshl_or_b32 $6, $11, 16, {a_const};\n\t"
            f"v_and_or_b32 $1, $8, 0xffff0000, {a_const};\n\t"
            f"v_and_or_b32 $3, $9, 0xffff0000, {a_const};\n\t"
            f"v_and_or_b32 $5, $10, 0xffff0000, {a_const};\n\t"
            f"v_and_or_b32 $7, $11, 0xffff0000, {a_const};"
        )
    return gl.inline_asm_elementwise(
        asm=asm_str,
        constraints="=&v,=&v,=&v,=&v,=&v,=&v,=&v,=&v,v,v,v,v",
        args=[d0, d1, d2, d3],
        dtype=(gl.uint32,) * 8,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def _rdna4_tag_min2_4(d0, d1, k0, k1, k2, k3, a_const: gl.constexpr):
    return gl.inline_asm_elementwise(
        asm=(
            f"v_lshl_or_b32 $0, $4, 16, {a_const};\n\t"
            f"v_and_or_b32  $1, $4, 0xffff0000, {a_const};\n\t"
            f"v_lshl_or_b32 $2, $5, 16, {a_const};\n\t"
            f"v_and_or_b32  $3, $5, 0xffff0000, {a_const};\n\t"
            "v_min_u32 $0, $6, $0;\n\tv_min_u32 $1, $7, $1;\n\t"
            "v_min_u32 $2, $8, $2;\n\tv_min_u32 $3, $9, $3;"
        ),
        constraints="=&v,=&v,=&v,=&v,v,v,v,v,v,v",
        args=[d0, d1, k0, k1, k2, k3],
        dtype=(gl.uint32,) * 4,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def _rdna4_tag_min3_4(d0, d1, b0, b1, b2, b3, k0, k1, k2, k3, a_const: gl.constexpr):
    return gl.inline_asm_elementwise(
        asm=(
            f"v_lshl_or_b32 $0, $4, 16, {a_const};\n\t"
            f"v_and_or_b32  $1, $4, 0xffff0000, {a_const};\n\t"
            f"v_lshl_or_b32 $2, $5, 16, {a_const};\n\t"
            f"v_and_or_b32  $3, $5, 0xffff0000, {a_const};\n\t"
            "v_min3_u32 $0, $6, $10, $0;\n\tv_min3_u32 $1, $7, $11, $1;\n\t"
            "v_min3_u32 $2, $8, $12, $2;\n\tv_min3_u32 $3, $9, $13, $3;"
        ),
        constraints="=&v,=&v,=&v,=&v,v,v,v,v,v,v,v,v,v,v",
        args=[d0, d1, b0, b1, b2, b3, k0, k1, k2, k3],
        dtype=(gl.uint32,) * 4,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def _pack_4_costs_h2(b0, b1, b2, b3, b4, b5, b6, b7):
    return (
        (b0 >> 16) | (b1 & 0xFFFF0000),
        (b2 >> 16) | (b3 & 0xFFFF0000),
        (b4 >> 16) | (b5 & 0xFFFF0000),
        (b6 >> 16) | (b7 & 0xFFFF0000),
    )


@gluon.jit
def _pack_8_2bits_u16(b0, b1, b2, b3, b4, b5, b6, b7):
    out = (
        (b0 & 3)
        | ((b1 & 3) << 2)
        | ((b2 & 3) << 4)
        | ((b3 & 3) << 6)
        | ((b4 & 3) << 8)
        | ((b5 & 3) << 10)
        | ((b6 & 3) << 12)
        | ((b7 & 3) << 14)
    )
    return out.to(gl.uint16)


@gluon.jit
def _pack_8_nibbles_u32(b0, b1, b2, b3, b4, b5, b6, b7):
    return (
        (b0 & 15)
        | ((b1 & 15) << 4)
        | ((b2 & 15) << 8)
        | ((b3 & 15) << 12)
        | ((b4 & 15) << 16)
        | ((b5 & 15) << 20)
        | ((b6 & 15) << 24)
        | ((b7 & 15) << 28)
    )


@gluon.jit
def _pack_8_bytes_u64(b0, b1, b2, b3, b4, b5, b6, b7):
    lo = (b0 & 0xFF) | ((b1 & 0xFF) << 8) | ((b2 & 0xFF) << 16) | ((b3 & 0xFF) << 24)
    hi = (b4 & 0xFF) | ((b5 & 0xFF) << 8) | ((b6 & 0xFF) << 16) | ((b7 & 0xFF) << 24)
    return lo, hi


@gluon.jit
def _v1_viterbi_fwd_rdna4_kernel(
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
    USE_READLANE: gl.constexpr,
):
    """32-op-hidden 2-slot v_min3_u32 RDNA4 Gluon Viterbi forward DP + fused end_j argmin."""
    local_cta = gl.program_id(0).to(gl.int64)
    global_cta = local_cta + cta_offset
    layout: gl.constexpr = gl.BlockedLayout([1], [32], [THREADS // 32], [0])
    tid = gl.arange(0, THREADS, layout).to(gl.int32)

    N_STATES: gl.constexpr = 1 << L
    M: gl.constexpr = L - K
    BP_MODE: gl.constexpr = 0 if K == 2 else (1 if K <= 4 else 2)
    Q_STRIDE_BYTES: gl.constexpr = CAP * 4

    q_lds = gl.allocate_shared_memory(gl.uint32, [N_STATES], _ID_SHARED)
    q_load_layout: gl.constexpr = gl.BlockedLayout(
        [N_STATES // THREADS], [32], [THREADS // 32], [0]
    )
    q_lds.store(gl.load(q0_h2_ptr + gl.arange(0, N_STATES, q_load_layout)))

    if not USE_READLANE:
        WS_WORDS: gl.constexpr = 2 * CAP * 4
        ws_lds = gl.allocate_shared_memory(gl.uint32, [WS_WORDS], _ID_SHARED)
        ws_init_layout: gl.constexpr = gl.BlockedLayout(
            [WS_WORDS // THREADS], [32], [THREADS // 32], [0]
        )
        ws_lds.store(gl.zeros([WS_WORDS], gl.uint32, ws_init_layout))
        ws_addr = gl.inline_asm("v_mov_b32 $0, $1;", ("=v", "v"), [ws_lds], gl.int32, is_pure=False)
    else:
        c0_reg = gl.zeros([THREADS], gl.uint32, layout)
        c1_reg = gl.zeros([THREADS], gl.uint32, layout)
        c2_reg = gl.zeros([THREADS], gl.uint32, layout)
        c3_reg = gl.zeros([THREADS], gl.uint32, layout)

    if THREADS > 32:
        gl.barrier()

    q_addr = gl.inline_asm("v_mov_b32 $0, $1;", ("=v", "v"), [q_lds], gl.int32, is_pure=False)

    PHASE_BYTES: gl.constexpr = CAP * 16
    P_STRIDE_BYTES: gl.constexpr = 0 if USE_READLANE else ((1 << (M - K)) * 16)

    w_cta_base = w_pairs_u64_ptr + global_cta * ((T + 1) * 2)
    bp_step_stride: gl.constexpr = CAP * (2 if BP_MODE == 2 else 1)
    bp_cta_base = bp_ptr + local_cta * (T * bp_step_stride)

    q_base_0 = q_addr + tid * 4
    p_off_0 = 0 if USE_READLANE else ((tid >> K) * 16)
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

        if USE_READLANE:
            j = tid
            qa_cur, qb_cur = _lds_issue_q2(q_base_0, 0, Q_STRIDE_BYTES)
            b0 = gl.zeros([THREADS], gl.uint32, layout)
            b1 = gl.zeros([THREADS], gl.uint32, layout)
            b2 = gl.zeros([THREADS], gl.uint32, layout)
            b3 = gl.zeros([THREADS], gl.uint32, layout)
            b4 = gl.zeros([THREADS], gl.uint32, layout)
            b5 = gl.zeros([THREADS], gl.uint32, layout)
            b6 = gl.zeros([THREADS], gl.uint32, layout)
            b7 = gl.zeros([THREADS], gl.uint32, layout)
            for a0 in gl.static_range(0, NA, 2):
                if a0 < NA - 2:
                    qa_nxt, qb_nxt = _lds_issue_q2(
                        q_base_0, (a0 + 2) * Q_STRIDE_BYTES, (a0 + 3) * Q_STRIDE_BYTES
                    )
                da0, da1, da2, da3, db0, db1, db2, db3 = _rdna4_4pair_cost_readlane_pair(
                    w0,
                    w1,
                    w2,
                    w3,
                    qa_cur,
                    qb_cur,
                    c0_reg,
                    c1_reg,
                    c2_reg,
                    c3_reg,
                    a0 // 2,
                    2 if a0 < NA - 2 else 0,
                )
                k0, k1, k2, k3, k4, k5, k6, k7 = _rdna4_tag_8(da0, da1, da2, da3, a0)
                if a0 == 0:
                    b0, b1, b2, b3 = _rdna4_tag_min2_4(db0, db1, k0, k1, k2, k3, a0 + 1)
                    b4, b5, b6, b7 = _rdna4_tag_min2_4(db2, db3, k4, k5, k6, k7, a0 + 1)
                else:
                    b0, b1, b2, b3 = _rdna4_tag_min3_4(
                        db0, db1, b0, b1, b2, b3, k0, k1, k2, k3, a0 + 1
                    )
                    b4, b5, b6, b7 = _rdna4_tag_min3_4(
                        db2, db3, b4, b5, b6, b7, k4, k5, k6, k7, a0 + 1
                    )
                if a0 < NA - 2:
                    qa_cur, qb_cur = qa_nxt, qb_nxt

            c0_reg, c1_reg, c2_reg, c3_reg = _pack_4_costs_h2(b0, b1, b2, b3, b4, b5, b6, b7)
            bp_lo, bp_hi = _pack_8_bytes_u64(b0, b1, b2, b3, b4, b5, b6, b7)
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

                b0 = gl.zeros([THREADS], gl.uint32, layout)
                b1 = gl.zeros([THREADS], gl.uint32, layout)
                b2 = gl.zeros([THREADS], gl.uint32, layout)
                b3 = gl.zeros([THREADS], gl.uint32, layout)
                b4 = gl.zeros([THREADS], gl.uint32, layout)
                b5 = gl.zeros([THREADS], gl.uint32, layout)
                b6 = gl.zeros([THREADS], gl.uint32, layout)
                b7 = gl.zeros([THREADS], gl.uint32, layout)

                q_e, p01_e, p23_e = _lds_issue_qp(q_base, p_base, 0, 0)
                q_o, p01_o, p23_o = _lds_issue_qp(q_base, p_base, Q_STRIDE_BYTES, P_STRIDE_BYTES)
                for a0 in gl.static_range(0, NA, 2):
                    p0 = p01_e.to(gl.uint32)
                    p1 = (p01_e >> 32).to(gl.uint32)
                    p2 = p23_e.to(gl.uint32)
                    p3 = (p23_e >> 32).to(gl.uint32)
                    da0, da1, da2, da3 = _rdna4_4pair_cost_lds(
                        w0, w1, w2, w3, q_e, p0, p1, p2, p3, 3
                    )
                    if a0 < NA - 2:
                        q_e, p01_e, p23_e = _lds_issue_qp(
                            q_base,
                            p_base,
                            (a0 + 2) * Q_STRIDE_BYTES,
                            (a0 + 2) * P_STRIDE_BYTES,
                        )
                    k0, k1, k2, k3, k4, k5, k6, k7 = _rdna4_tag_8(da0, da1, da2, da3, a0)

                    po0 = p01_o.to(gl.uint32)
                    po1 = (p01_o >> 32).to(gl.uint32)
                    po2 = p23_o.to(gl.uint32)
                    po3 = (p23_o >> 32).to(gl.uint32)
                    db0, db1, db2, db3 = _rdna4_4pair_cost_lds(
                        w0, w1, w2, w3, q_o, po0, po1, po2, po3, 3 if a0 < NA - 2 else 0
                    )
                    if a0 < NA - 2:
                        q_o, p01_o, p23_o = _lds_issue_qp(
                            q_base,
                            p_base,
                            (a0 + 3) * Q_STRIDE_BYTES,
                            (a0 + 3) * P_STRIDE_BYTES,
                        )
                    if a0 == 0:
                        b0, b1, b2, b3 = _rdna4_tag_min2_4(db0, db1, k0, k1, k2, k3, a0 + 1)
                        b4, b5, b6, b7 = _rdna4_tag_min2_4(db2, db3, k4, k5, k6, k7, a0 + 1)
                    else:
                        b0, b1, b2, b3 = _rdna4_tag_min3_4(
                            db0, db1, b0, b1, b2, b3, k0, k1, k2, k3, a0 + 1
                        )
                        b4, b5, b6, b7 = _rdna4_tag_min3_4(
                            db2, db3, b4, b5, b6, b7, k4, k5, k6, k7, a0 + 1
                        )

                c0, c1, c2, c3 = _pack_4_costs_h2(b0, b1, b2, b3, b4, b5, b6, b7)
                c01 = c0.to(gl.uint64) | (c1.to(gl.uint64) << 32)
                c23 = c2.to(gl.uint64) | (c3.to(gl.uint64) << 32)
                gl.inline_asm(
                    "ds_store_b64 $0, $1 offset:0;\n\tds_store_b64 $0, $2 offset:8;",
                    ("v", "v", "v"),
                    [o_addr, c01, c23],
                    (),
                    is_pure=False,
                )

                if BP_MODE == 0:
                    gl.store(bp_step_base + j, _pack_8_2bits_u16(b0, b1, b2, b3, b4, b5, b6, b7))
                elif BP_MODE == 1:
                    gl.store(bp_step_base + j, _pack_8_nibbles_u32(b0, b1, b2, b3, b4, b5, b6, b7))
                else:
                    bp_lo, bp_hi = _pack_8_bytes_u64(b0, b1, b2, b3, b4, b5, b6, b7)
                    gl.store(bp_step_base + j * 2 + 0, bp_lo)
                    gl.store(bp_step_base + j * 2 + 1, bp_hi)

            gl.inline_asm("s_wait_dscnt 0x0;", (), [], (), is_pure=False)
            if THREADS > 32:
                gl.barrier()

        w01_cur, w23_cur = w01_nxt, w23_nxt

    if USE_READLANE:
        ju = tid.to(gl.uint32)
        e0 = ((c0_reg & 0xFFFF) << 16) | ju
        e1 = (c0_reg & 0xFFFF0000) | ju
        e2 = ((c1_reg & 0xFFFF) << 16) | ju
        e3 = (c1_reg & 0xFFFF0000) | ju
        e4 = ((c2_reg & 0xFFFF) << 16) | ju
        e5 = (c2_reg & 0xFFFF0000) | ju
        e6 = ((c3_reg & 0xFFFF) << 16) | ju
        e7 = (c3_reg & 0xFFFF0000) | ju
    else:
        final_phase = T & 1
        fin_base = ws_addr + final_phase * PHASE_BYTES
        e0 = gl.zeros([THREADS], gl.uint32, layout)
        e1 = gl.zeros([THREADS], gl.uint32, layout)
        e2 = gl.zeros([THREADS], gl.uint32, layout)
        e3 = gl.zeros([THREADS], gl.uint32, layout)
        e4 = gl.zeros([THREADS], gl.uint32, layout)
        e5 = gl.zeros([THREADS], gl.uint32, layout)
        e6 = gl.zeros([THREADS], gl.uint32, layout)
        e7 = gl.zeros([THREADS], gl.uint32, layout)
        for s_i in gl.static_range(STATES_PER_TH):
            ju = (tid + s_i * THREADS).to(gl.uint32)
            f_addr = fin_base + (o_off_0 + s_i * (THREADS * 16))
            f01, f23 = gl.inline_asm_elementwise(
                "ds_load_b64 $0, $2 offset:0;\n\tds_load_b64 $1, $2 offset:8;\n\ts_wait_dscnt 0x0;",
                "=&v,=&v,v",
                [f_addr],
                dtype=(gl.uint64, gl.uint64),
                is_pure=False,
                pack=1,
            )
            fc0 = f01.to(gl.uint32)
            fc1 = (f01 >> 32).to(gl.uint32)
            fc2 = f23.to(gl.uint32)
            fc3 = (f23 >> 32).to(gl.uint32)
            k0 = ((fc0 & 0xFFFF) << 16) | ju
            k1 = (fc0 & 0xFFFF0000) | ju
            k2 = ((fc1 & 0xFFFF) << 16) | ju
            k3 = (fc1 & 0xFFFF0000) | ju
            k4 = ((fc2 & 0xFFFF) << 16) | ju
            k5 = (fc2 & 0xFFFF0000) | ju
            k6 = ((fc3 & 0xFFFF) << 16) | ju
            k7 = (fc3 & 0xFFFF0000) | ju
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


@triton.jit
def _v1_traceback_scatter_paged_kernel(
    x_rot_t_ptr,  # [cdiv(total_tokens, 64), D, 64] fp16 (RMS-normalized 64-tok groups)
    x_rms_ptr,  # [total_tokens] fp32 (per-token rotated RMS scale)
    bp_ptr,  # slice-local BP
    end_j_ptr,  # [total_tokens] uint16
    page_ids_ptr,  # [num_new_pages] int32
    bs_out_ptr,  # [num_pool_pages, kv_heads, PAGE_TOK, WPB] uint32 (strided dim 0)
    seed_out_ptr,  # [num_pool_pages, kv_heads, PAGE_TOK] uint16 (strided dim 0)
    scale_out_ptr,  # [num_pool_pages, kv_heads, PAGE_TOK] fp32 (strided dim 0)
    bs_s0,
    sd_s0,
    sc_s0,
    grp_offset,
    cur_ctas,
    total_tokens,
    num_pool_pages,
    kv_heads,
    PAGE_TOK: tl.constexpr,
    T: tl.constexpr,
    L: tl.constexpr,
    K: tl.constexpr,
    CAP: tl.constexpr,
    WPB: tl.constexpr,
    INV_SCALE: tl.constexpr,
    IS_VALUE: tl.constexpr,
):
    """64-thread coalesced traceback scattering directly into token-major paged pool slots."""
    local_grp = tl.program_id(0).to(tl.int64)
    global_grp = local_grp + grp_offset
    lane = tl.arange(0, 64)
    lane64 = lane.to(tl.int64)

    local_tok = local_grp * 64 + lane64
    global_tok = global_grp * 64 + lane64
    in_bounds = (global_tok < total_tokens) & ((local_tok >> 3) < cur_ctas)
    safe_global_tok = tl.where(in_bounds, global_tok, 0)
    safe_local_cta = tl.where(in_bounds, local_tok >> 3, 0)

    page_local = safe_global_tok // (kv_heads * PAGE_TOK)
    rem = safe_global_tok % (kv_heads * PAGE_TOK)
    h_kv = rem // PAGE_TOK
    tok_in_page = rem % PAGE_TOK

    dst_page = tl.load(page_ids_ptr + page_local, mask=in_bounds, other=-1).to(tl.int32)
    valid = in_bounds & (dst_page >= 0) & (dst_page < num_pool_pages)
    if tl.sum(valid.to(tl.int32), axis=0) == 0:
        return
    dst_page64 = tl.where(valid, dst_page, 0).to(tl.int64)

    sub = (lane & 7).to(tl.int32)
    j = tl.load(end_j_ptr + safe_global_tok, mask=valid, other=0).to(tl.int32)

    M: tl.constexpr = L - K
    BP_MODE: tl.constexpr = 0 if K == 2 else (1 if K <= 4 else 2)
    K_MASK: tl.constexpr = (1 << K) - 1
    bp_step_stride: tl.constexpr = CAP * (2 if BP_MODE == 2 else 1)
    bp_cta_base = safe_local_cta * (T * bp_step_stride)
    sub_shift2 = (sub * 2).to(tl.uint32)
    sub_shift4 = (sub * 4).to(tl.uint32)
    sub_word = (sub >> 2).to(tl.int64)
    sub_shift8 = ((sub & 3) * 8).to(tl.uint32)

    x_grp_base = global_grp * (T * 64) + lane64
    bs_tok_base = dst_page64 * bs_s0 + h_kv * (PAGE_TOK * WPB) + tok_in_page * WPB

    word_acc = tl.zeros((64,), dtype=tl.uint32)
    xq = tl.zeros((64,), dtype=tl.float32)
    qq = tl.zeros((64,), dtype=tl.float32)
    bit_pos = 0
    word_idx = 0

    for elem in range(T):
        t_fwd = T - 1 - elem
        if BP_MODE == 0:
            bp_w = tl.load(bp_ptr + bp_cta_base + t_fwd * CAP + j.to(tl.int64)).to(tl.uint32)
            a = ((bp_w >> sub_shift2) & 0x3).to(tl.int32)
        elif BP_MODE == 1:
            bp_w = tl.load(bp_ptr + bp_cta_base + t_fwd * CAP + j.to(tl.int64))
            a = ((bp_w >> sub_shift4) & 0xF).to(tl.int32)
        else:
            bp_w = tl.load(bp_ptr + bp_cta_base + (t_fwd * CAP + j.to(tl.int64)) * 2 + sub_word)
            a = ((bp_w >> sub_shift8) & 0xFF).to(tl.int32)

        st = (a << M) | j
        h0 = st.to(tl.uint32) * 0x009E3779
        bsum = tl.inline_asm_elementwise(
            "v_sad_u8 $0, $1, 0, 0;",
            "=v,v",
            [h0],
            dtype=tl.uint32,
            is_pure=True,
            pack=1,
        )
        q_int = ((bsum.to(tl.int32) - 510) * 63 + 128) >> 8
        q_val = q_int.to(tl.float32) * INV_SCALE

        x_val = tl.load(x_rot_t_ptr + x_grp_base + elem * 64, mask=in_bounds, other=0.0).to(
            tl.float32
        )
        xq += x_val * q_val
        qq += q_val * q_val

        sym = (st & K_MASK).to(tl.uint32)
        word_acc = word_acc | (sym << bit_pos)
        next_bp = bit_pos + K
        if next_bp >= 32:
            tl.store(bs_out_ptr + bs_tok_base + word_idx, word_acc, mask=valid)
            word_idx += 1
            rem_b = next_bp - 32
            if rem_b > 0:
                word_acc = sym >> (K - rem_b)
            else:
                word_acc = tl.zeros((64,), dtype=tl.uint32)
            bit_pos = rem_b
        else:
            bit_pos = next_bp

        j = st >> K

    sd_off = dst_page64 * sd_s0 + h_kv * PAGE_TOK + tok_in_page
    sc_off = dst_page64 * sc_s0 + h_kv * PAGE_TOK + tok_in_page
    tl.store(seed_out_ptr + sd_off, j.to(tl.uint16), mask=valid)
    rms = tl.load(x_rms_ptr + safe_global_tok, mask=valid, other=0.0)
    scale_eff = ((xq / tl.maximum(qq, 1e-8)) * INV_SCALE) * rms
    if IS_VALUE:
        scale_eff = tl.maximum(scale_eff, 0.0)
    tl.store(scale_out_ptr + sc_off, scale_eff, mask=valid)


def _encode_side_rdna4(
    raw: torch.Tensor,
    page_ids: torch.Tensor,
    bitstreams: torch.Tensor,
    seeds: torch.Tensor,
    scales: torch.Tensor,
    *,
    bpw: int,
    is_value: bool,
) -> None:
    num_new_pages, kv_heads, page_tokens, head_dim = raw.shape
    num_pool_pages = bitstreams.shape[0]
    dev = raw.device
    total_tokens = num_new_pages * kv_heads * page_tokens
    l_bits = TRELLIS_KV_STATE_BITS
    m_bits = l_bits - bpw
    cap = 1 << m_bits
    na = 1 << bpw
    threads = _v1_threads(cap)
    states_per_th = cap // threads
    wpb = (bpw * head_dim) // 32
    num_ctas = total_tokens // 8
    num_grps64 = (total_tokens + 63) // 64
    scale_mult = _scale_mult_for_bpw(bpw)
    use_readlane = (m_bits < bpw) and (cap == 32)
    slice_ctas = _compute_slice_ctas(num_ctas, head_dim, cap, bpw)
    bp_dtype = torch.uint16 if bpw == 2 else torch.uint32
    bp_words = 2 if bpw > 4 else 1
    opts = lds_only_fence_options(True)
    q0_h2 = _get_v1_l11_codebook_h2(dev)

    x_rot_t = torch.empty((num_grps64, head_dim, 64), dtype=torch.float16, device=dev)
    x_rms = torch.zeros((total_tokens,), dtype=torch.float32, device=dev)
    w_pairs = torch.zeros((num_ctas, head_dim + 1, 4), dtype=torch.uint32, device=dev)
    w_pairs_u64 = w_pairs.view(torch.uint64)
    end_j = torch.empty((total_tokens,), dtype=torch.uint16, device=dev)
    bp = torch.empty((slice_ctas, head_dim, cap * bp_words), dtype=bp_dtype, device=dev)

    bs_s0 = bitstreams.stride(0) if num_pool_pages > 1 else 0
    sd_s0 = seeds.stride(0) if num_pool_pages > 1 else 0
    sc_s0 = scales.stride(0) if num_pool_pages > 1 else 0

    with device_context(dev):
        _rht_uncentered_pack_kernel[(num_ctas,)](
            raw,
            page_ids,
            x_rot_t,
            x_rms,
            w_pairs,
            raw.stride(0) if num_new_pages > 1 else 0,
            raw.stride(1) if kv_heads > 1 else 0,
            raw.stride(2),
            num_pool_pages,
            kv_heads,
            PAGE_TOK=page_tokens,
            D=head_dim,
            CSCALE_VAL=_CSCALE,
            SCALE_MULT=scale_mult,
            num_warps=4,
        )
        for cta0 in range(0, num_ctas, slice_ctas):
            cur_ctas = min(slice_ctas, num_ctas - cta0)
            cur_grps = (cur_ctas + 7) // 8
            _v1_viterbi_fwd_rdna4_kernel[(cur_ctas,)](
                w_pairs_u64,
                q0_h2,
                bp,
                end_j,
                cta0,
                T=head_dim,
                L=l_bits,
                K=bpw,
                CAP=cap,
                NA=na,
                THREADS=threads,
                STATES_PER_TH=states_per_th,
                USE_READLANE=use_readlane,
                num_warps=threads // 32,
                **opts,
            )
            _v1_traceback_scatter_paged_kernel[(cur_grps,)](
                x_rot_t,
                x_rms,
                bp,
                end_j,
                page_ids,
                bitstreams,
                seeds,
                scales,
                bs_s0,
                sd_s0,
                sc_s0,
                cta0 // 8,
                cur_ctas,
                total_tokens,
                num_pool_pages,
                kv_heads,
                PAGE_TOK=page_tokens,
                T=head_dim,
                L=l_bits,
                K=bpw,
                CAP=cap,
                WPB=wpb,
                INV_SCALE=TRELLIS_KV_INV_CODE_SCALE,
                IS_VALUE=is_value,
                num_warps=2,
            )


def freeze_trellis_kv_pages_rdna4(
    key: torch.Tensor,
    value: torch.Tensor,
    page_ids: torch.Tensor,
    key_bitstreams: torch.Tensor,
    key_seeds: torch.Tensor,
    key_scale: torch.Tensor,
    value_bitstreams: torch.Tensor,
    value_seeds: torch.Tensor,
    value_scale: torch.Tensor,
    *,
    key_bpw: int,
    value_bpw: int,
) -> None:
    """Freeze finalized K/V pages into RDNA4 TrellisKVPagePool slots in place (uncentered)."""
    _encode_side_rdna4(
        key,
        page_ids,
        key_bitstreams,
        key_seeds,
        key_scale,
        bpw=key_bpw,
        is_value=False,
    )
    _encode_side_rdna4(
        value,
        page_ids,
        value_bitstreams,
        value_seeds,
        value_scale,
        bpw=value_bpw,
        is_value=True,
    )
