"""AMD gfx1200/gfx1201 Gluon fused V=1 L=11 (2-6 bpw) circular Viterbi + paged traceback kernel."""

# Gluon/Triton JIT kernels use wide pointer signatures.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false, reportOptionalMemberAccess=false, reportUnboundVariable=false

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from ...contracts import TRELLIS_KV_CODE_HASH_MULTIPLIER
from ...kernels._window_bounds import _ID_SHARED

_CODE_HASH_MUL = gl.constexpr(TRELLIS_KV_CODE_HASH_MULTIPLIER)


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
        asm=f"ds_load_b32 $0, $2 offset:{qa_off};\n\tds_load_b32 $1, $2 offset:{qb_off};",
        constraints="=&v,=&v,v",
        args=[q_base],
        dtype=(gl.uint32, gl.uint32),
        is_pure=False,
        pack=1,
    )


@gluon.jit
def _amd_4pair_cost_lds(w0, w1, w2, w3, q_h2, p0, p1, p2, p3, wait_cnt: gl.constexpr):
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
def _amd_4pair_cost_readlane_pair(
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
def _amd_tag_8(d0, d1, d2, d3, a_const: gl.constexpr):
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
def _amd_tag_min2_4(d0, d1, k0, k1, k2, k3, a_const: gl.constexpr):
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
def _amd_tag_min3_4(d0, d1, b0, b1, b2, b3, k0, k1, k2, k3, a_const: gl.constexpr):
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
def _pack_pinned_costs_4(j, jp0, jp1, jp2, jp3, jp4, jp5, jp6, jp7):
    inf16: gl.constexpr = 0x7C00
    c0 = gl.where(j == jp0, 0, inf16).to(gl.uint32) | (
        gl.where(j == jp1, 0, inf16).to(gl.uint32) << 16
    )
    c1 = gl.where(j == jp2, 0, inf16).to(gl.uint32) | (
        gl.where(j == jp3, 0, inf16).to(gl.uint32) << 16
    )
    c2 = gl.where(j == jp4, 0, inf16).to(gl.uint32) | (
        gl.where(j == jp5, 0, inf16).to(gl.uint32) << 16
    )
    c3 = gl.where(j == jp6, 0, inf16).to(gl.uint32) | (
        gl.where(j == jp7, 0, inf16).to(gl.uint32) << 16
    )
    return c0, c1, c2, c3


@gluon.jit
def _swizzle_min_u32_4(a, b, c, d, mask_hex: gl.constexpr):
    return gl.inline_asm_elementwise(
        f"ds_swizzle_b32 $0, $4 offset:{mask_hex};\n\t"
        f"ds_swizzle_b32 $1, $5 offset:{mask_hex};\n\t"
        f"ds_swizzle_b32 $2, $6 offset:{mask_hex};\n\t"
        f"ds_swizzle_b32 $3, $7 offset:{mask_hex};\n\t"
        "s_wait_dscnt 0x0;\n\t"
        "v_min_u32 $0, $0, $4;\n\t"
        "v_min_u32 $1, $1, $5;\n\t"
        "v_min_u32 $2, $2, $6;\n\t"
        "v_min_u32 $3, $3, $7;",
        "=&v,=&v,=&v,=&v,v,v,v,v",
        [a, b, c, d],
        dtype=(gl.uint32,) * 4,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def _wave32_min_u32_4(a, b, c, d):
    """Full Wave32 XOR-butterfly uint32 min for 4 values (zero LDS, zero barriers)."""
    a, b, c, d = _swizzle_min_u32_4(a, b, c, d, "0x041f")
    a, b, c, d = _swizzle_min_u32_4(a, b, c, d, "0x081f")
    a, b, c, d = _swizzle_min_u32_4(a, b, c, d, "0x101f")
    a, b, c, d = _swizzle_min_u32_4(a, b, c, d, "0x201f")
    return _swizzle_min_u32_4(a, b, c, d, "0x401f")


@gluon.jit
def _sync_global_bp_amd(threads: gl.constexpr, wait_lds: gl.constexpr = False):
    """Order global BP stores (and optional LDS stores) across all waves under LDS-only fences."""
    if threads > 32:
        prefix: gl.constexpr = "s_wait_dscnt 0x0;\n\t" if wait_lds else ""
        gl.inline_asm(
            f"{prefix}"
            "s_wait_storecnt 0x0;\n\t"
            "s_barrier_signal -1;\n\t"
            "s_barrier_wait -1;\n\t"
            "global_inv scope:SCOPE_SE;",
            (),
            [],
            (),
            is_pure=False,
        )
    else:
        gl.inline_asm("s_wait_storecnt 0x0;", (), [], (), is_pure=False)


@gluon.jit
def _load_bp_action_amd(
    bp_slot_base,
    t_step,
    j,
    mask,
    sub_shift2,
    sub_shift4,
    sub_word,
    sub_shift8,
    cap: gl.constexpr,
    bp_mode: gl.constexpr,
):
    """Load and unpack one token's backpointer action from packed ``bp_slot_base``."""
    safe_j = gl.where(mask, j, 0).to(gl.int64)
    if bp_mode == 0:
        bp_w = gl.load(bp_slot_base + t_step * cap + safe_j, mask=mask, other=0).to(gl.uint32)
        return ((bp_w >> sub_shift2) & 0x3).to(gl.int32)
    if bp_mode == 1:
        bp_w = gl.load(bp_slot_base + t_step * cap + safe_j, mask=mask, other=0)
        return ((bp_w >> sub_shift4) & 0xF).to(gl.int32)
    bp_w = gl.load(bp_slot_base + (t_step * cap + safe_j) * 2 + sub_word, mask=mask, other=0)
    return ((bp_w >> sub_shift8) & 0xFF).to(gl.int32)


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
def _viterbi_step_amd(
    w0,
    w1,
    w2,
    w3,
    q_base_0,
    ws_addr,
    in_phase,
    bp_step_base,
    tid,
    c0_reg,
    c1_reg,
    c2_reg,
    c3_reg,
    write_bp,
    layout: gl.constexpr,
    state_bits: gl.constexpr,
    step_bits: gl.constexpr,
    cap: gl.constexpr,
    na: gl.constexpr,
    threads: gl.constexpr,
    states_per_th: gl.constexpr,
    use_readlane: gl.constexpr,
):
    bp_mode: gl.constexpr = 0 if step_bits == 2 else (1 if step_bits <= 4 else 2)
    m: gl.constexpr = state_bits - step_bits
    q_stride_bytes: gl.constexpr = cap * 4
    phase_bytes: gl.constexpr = cap * 16
    p_stride_bytes: gl.constexpr = 0 if use_readlane else ((1 << (m - step_bits)) * 16)
    p_off_0 = 0 if use_readlane else ((tid >> step_bits) * 16)
    o_off_0 = tid * 16

    if use_readlane:
        j = tid
        qa_cur, qb_cur = _lds_issue_q2(q_base_0, 0, q_stride_bytes)
        b0 = gl.zeros([threads], gl.uint32, layout)
        b1 = gl.zeros([threads], gl.uint32, layout)
        b2 = gl.zeros([threads], gl.uint32, layout)
        b3 = gl.zeros([threads], gl.uint32, layout)
        b4 = gl.zeros([threads], gl.uint32, layout)
        b5 = gl.zeros([threads], gl.uint32, layout)
        b6 = gl.zeros([threads], gl.uint32, layout)
        b7 = gl.zeros([threads], gl.uint32, layout)
        for a0 in gl.static_range(0, na, 2):
            if a0 < na - 2:
                qa_nxt, qb_nxt = _lds_issue_q2(
                    q_base_0, (a0 + 2) * q_stride_bytes, (a0 + 3) * q_stride_bytes
                )
            da0, da1, da2, da3, db0, db1, db2, db3 = _amd_4pair_cost_readlane_pair(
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
                2 if a0 < na - 2 else 0,
            )
            k0, k1, k2, k3, k4, k5, k6, k7 = _amd_tag_8(da0, da1, da2, da3, a0)
            if a0 == 0:
                b0, b1, b2, b3 = _amd_tag_min2_4(db0, db1, k0, k1, k2, k3, a0 + 1)
                b4, b5, b6, b7 = _amd_tag_min2_4(db2, db3, k4, k5, k6, k7, a0 + 1)
            else:
                b0, b1, b2, b3 = _amd_tag_min3_4(db0, db1, b0, b1, b2, b3, k0, k1, k2, k3, a0 + 1)
                b4, b5, b6, b7 = _amd_tag_min3_4(db2, db3, b4, b5, b6, b7, k4, k5, k6, k7, a0 + 1)
            if a0 < na - 2:
                qa_cur, qb_cur = qa_nxt, qb_nxt

        c0_reg, c1_reg, c2_reg, c3_reg = _pack_4_costs_h2(b0, b1, b2, b3, b4, b5, b6, b7)
        if write_bp:
            bp_lo, bp_hi = _pack_8_bytes_u64(b0, b1, b2, b3, b4, b5, b6, b7)
            gl.store(bp_step_base + j * 2 + 0, bp_lo)
            gl.store(bp_step_base + j * 2 + 1, bp_hi)
    else:
        out_phase = in_phase ^ 1
        in_base = ws_addr + in_phase * phase_bytes
        out_base = ws_addr + out_phase * phase_bytes

        for s_i in gl.static_range(states_per_th):
            j = tid + s_i * threads
            q_base = q_base_0 + s_i * (threads * 4)
            p_base = in_base + (p_off_0 + s_i * ((threads >> step_bits) * 16))
            o_addr = out_base + (o_off_0 + s_i * (threads * 16))

            b0 = gl.zeros([threads], gl.uint32, layout)
            b1 = gl.zeros([threads], gl.uint32, layout)
            b2 = gl.zeros([threads], gl.uint32, layout)
            b3 = gl.zeros([threads], gl.uint32, layout)
            b4 = gl.zeros([threads], gl.uint32, layout)
            b5 = gl.zeros([threads], gl.uint32, layout)
            b6 = gl.zeros([threads], gl.uint32, layout)
            b7 = gl.zeros([threads], gl.uint32, layout)

            q_e, p01_e, p23_e = _lds_issue_qp(q_base, p_base, 0, 0)
            q_o, p01_o, p23_o = _lds_issue_qp(q_base, p_base, q_stride_bytes, p_stride_bytes)
            for a0 in gl.static_range(0, na, 2):
                p0 = p01_e.to(gl.uint32)
                p1 = (p01_e >> 32).to(gl.uint32)
                p2 = p23_e.to(gl.uint32)
                p3 = (p23_e >> 32).to(gl.uint32)
                da0, da1, da2, da3 = _amd_4pair_cost_lds(w0, w1, w2, w3, q_e, p0, p1, p2, p3, 3)
                if a0 < na - 2:
                    q_e, p01_e, p23_e = _lds_issue_qp(
                        q_base,
                        p_base,
                        (a0 + 2) * q_stride_bytes,
                        (a0 + 2) * p_stride_bytes,
                    )
                k0, k1, k2, k3, k4, k5, k6, k7 = _amd_tag_8(da0, da1, da2, da3, a0)

                po0 = p01_o.to(gl.uint32)
                po1 = (p01_o >> 32).to(gl.uint32)
                po2 = p23_o.to(gl.uint32)
                po3 = (p23_o >> 32).to(gl.uint32)
                db0, db1, db2, db3 = _amd_4pair_cost_lds(
                    w0, w1, w2, w3, q_o, po0, po1, po2, po3, 3 if a0 < na - 2 else 0
                )
                if a0 < na - 2:
                    q_o, p01_o, p23_o = _lds_issue_qp(
                        q_base,
                        p_base,
                        (a0 + 3) * q_stride_bytes,
                        (a0 + 3) * p_stride_bytes,
                    )
                if a0 == 0:
                    b0, b1, b2, b3 = _amd_tag_min2_4(db0, db1, k0, k1, k2, k3, a0 + 1)
                    b4, b5, b6, b7 = _amd_tag_min2_4(db2, db3, k4, k5, k6, k7, a0 + 1)
                else:
                    b0, b1, b2, b3 = _amd_tag_min3_4(
                        db0, db1, b0, b1, b2, b3, k0, k1, k2, k3, a0 + 1
                    )
                    b4, b5, b6, b7 = _amd_tag_min3_4(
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

            if write_bp:
                if bp_mode == 0:
                    gl.store(bp_step_base + j, _pack_8_2bits_u16(b0, b1, b2, b3, b4, b5, b6, b7))
                elif bp_mode == 1:
                    gl.store(bp_step_base + j, _pack_8_nibbles_u32(b0, b1, b2, b3, b4, b5, b6, b7))
                else:
                    bp_lo, bp_hi = _pack_8_bytes_u64(b0, b1, b2, b3, b4, b5, b6, b7)
                    gl.store(bp_step_base + j * 2 + 0, bp_lo)
                    gl.store(bp_step_base + j * 2 + 1, bp_hi)

        gl.inline_asm("s_wait_dscnt 0x0;", (), [], (), is_pure=False)
        if threads > 32:
            gl.barrier()

    return c0_reg, c1_reg, c2_reg, c3_reg


@gluon.jit
def trellis_kv_viterbi_encode_paged_amd_kernel(  # noqa: C901 - fused Viterbi + traceback kernel
    w_pairs_u64_ptr,  # [(2,) num_groups, D, 2] uint64
    q0_h2_ptr,  # [2048] uint32
    bp_ptr,  # [grid_slots, T, BP_STEP_STRIDE] u16 (K=2) or u32 (K=3..6)
    x_rot_t_ptr,  # [(2,) cdiv(total_tokens, 64), D, 64] fp16
    x_rms_ptr,  # [(2,) num_groups * 8] fp32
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
    num_groups_per_side,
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
    threads: gl.constexpr,
    states_per_th: gl.constexpr,
    use_readlane: gl.constexpr,
    fuse_kv: gl.constexpr = False,
):
    """Persistent AMD gfx1200/gfx1201 circular tail-biting Viterbi DP + fused paged traceback."""
    cta_id = gl.program_id(0).to(gl.int64)
    w_grp: gl.constexpr = threads // 32
    toks_per_warp: gl.constexpr = 8 // w_grp
    n_states: gl.constexpr = 1 << state_bits
    m: gl.constexpr = state_bits - step_bits
    bp_mode: gl.constexpr = 0 if step_bits == 2 else (1 if step_bits <= 4 else 2)
    k_mask: gl.constexpr = (1 << step_bits) - 1
    phase_bytes: gl.constexpr = cap * 16
    bp_step_stride: gl.constexpr = cap * (2 if bp_mode == 2 else 1)

    layout: gl.constexpr = gl.BlockedLayout([1], [32], [w_grp], [0])
    tid = gl.arange(0, threads, layout).to(gl.int32)
    zero_u32 = gl.zeros([threads], gl.uint32, layout)
    zero_u64 = gl.zeros([threads], gl.uint64, layout)

    q_lds = gl.allocate_shared_memory(gl.uint32, [n_states], _ID_SHARED)
    q_load_layout: gl.constexpr = gl.BlockedLayout([n_states // threads], [32], [w_grp], [0])
    q_lds.store(gl.load(q0_h2_ptr + gl.arange(0, n_states, q_load_layout)))

    if not use_readlane:
        ws_lds = gl.allocate_shared_memory(gl.uint32, [2 * cap * 4], _ID_SHARED)
        ws_addr = gl.inline_asm("v_mov_b32 $0, $1;", ("=v", "v"), [ws_lds], gl.int32, is_pure=False)
    else:
        ws_addr = gl.zeros([threads], gl.int32, layout)

    if threads > 32:
        gl.barrier()

    q_addr = gl.inline_asm("v_mov_b32 $0, $1;", ("=v", "v"), [q_lds], gl.int32, is_pure=False)
    q_base_0 = q_addr + tid * 4
    o_off_0 = tid * 16
    bp_slot_base = bp_ptr + cta_id * (t * bp_step_stride)

    lane = tid & 31
    warp_id = tid >> 5
    sub_all = lane & 7
    sub = (warp_id * toks_per_warp + (lane & (toks_per_warp - 1))) if w_grp > 1 else sub_all
    active_lane = (lane < toks_per_warp) if w_grp > 1 else (lane < 8)
    sub_shift2 = (sub * 2).to(gl.uint32)
    sub_shift4 = (sub * 4).to(gl.uint32)
    sub_word = (sub >> 2).to(gl.int64)
    sub_shift8 = ((sub & 3) * 8).to(gl.uint32)
    toks_per_page_blk = kv_heads * page_tok

    total_groups = (2 * num_groups_per_side) if fuse_kv else num_groups_per_side
    grp_combined = cta_id
    while grp_combined < total_groups:
        if fuse_kv:
            is_v = grp_combined >= num_groups_per_side
            grp_idx = (grp_combined - num_groups_per_side) if is_v else grp_combined
        else:
            is_v = is_value
            grp_idx = grp_combined

        c0_reg = zero_u32
        c1_reg = zero_u32
        c2_reg = zero_u32
        c3_reg = zero_u32
        if not use_readlane:
            for s_i in gl.static_range(states_per_th):
                o_addr = ws_addr + (o_off_0 + s_i * (threads * 16))
                gl.inline_asm(
                    "ds_store_b64 $0, $1 offset:0;\n\tds_store_b64 $0, $1 offset:8;",
                    ("v", "v"),
                    [o_addr, zero_u64],
                    (),
                    is_pure=False,
                )
            gl.inline_asm("s_wait_dscnt 0x0;", (), [], (), is_pure=False)
            if threads > 32:
                gl.barrier()

        w_side_off = gl.where(is_v, w_side_stride, 0) if fuse_kv else 0
        w_grp_base = w_pairs_u64_ptr + w_side_off + grp_idx * (t * 2)

        # Single compiled Viterbi DP loop executed across two passes:
        #   pass 0: 2*SPAN circular seam warmup/overlap (t = T-SPAN..T-1, 0..SPAN-1),
        #           then 1-barrier argmin + parallel SPAN-step mini-traceback to pin j_pin.
        #   pass 1: Full pinned T-step DP (t = 0..T-1) writing final bp[0..T-1].
        j_pin = gl.zeros([threads], gl.int32, layout)
        for pass_id in range(2):
            n_steps = (2 * span) if pass_id == 0 else t
            t_src = (t - span) if pass_id == 0 else 0
            w01_cur = gl.load(w_grp_base + t_src * 2 + 0)
            w23_cur = gl.load(w_grp_base + t_src * 2 + 1)
            for step in range(n_steps):
                t_nxt = t_src + 1
                if t_nxt == t:
                    t_nxt = 0
                w01_nxt = gl.load(w_grp_base + t_nxt * 2 + 0)
                w23_nxt = gl.load(w_grp_base + t_nxt * 2 + 1)
                write_bp = (pass_id != 0) | (step >= span)
                c0_reg, c1_reg, c2_reg, c3_reg = _viterbi_step_amd(
                    w01_cur.to(gl.uint32),
                    (w01_cur >> 32).to(gl.uint32),
                    w23_cur.to(gl.uint32),
                    (w23_cur >> 32).to(gl.uint32),
                    q_base_0,
                    ws_addr,
                    step & 1,
                    bp_slot_base + t_src * bp_step_stride,
                    tid,
                    c0_reg,
                    c1_reg,
                    c2_reg,
                    c3_reg,
                    write_bp,
                    layout,
                    state_bits,
                    step_bits,
                    cap,
                    na,
                    threads,
                    states_per_th,
                    use_readlane,
                )
                w01_cur, w23_cur, t_src = w01_nxt, w23_nxt, t_nxt

            if pass_id == 0:
                if use_readlane:
                    es = _pack_cost_idx_8(c0_reg, c1_reg, c2_reg, c3_reg, tid.to(gl.uint32))
                else:
                    # 2*SPAN is even, so finished Pass 0 costs always reside in phase 0 (ws_addr).
                    es = (zero_u32,) * 8
                    for s_i in gl.static_range(states_per_th):
                        ju = (tid + s_i * threads).to(gl.uint32)
                        f_addr = ws_addr + (o_off_0 + s_i * (threads * 16))
                        f01, f23 = gl.inline_asm_elementwise(
                            "ds_load_b64 $0, $2 offset:0;\n\t"
                            "ds_load_b64 $1, $2 offset:8;\n\t"
                            "s_wait_dscnt 0x0;",
                            "=&v,=&v,v",
                            [f_addr],
                            dtype=(gl.uint64, gl.uint64),
                            is_pure=False,
                            pack=1,
                        )
                        ks = _pack_cost_idx_8(
                            f01.to(gl.uint32),
                            (f01 >> 32).to(gl.uint32),
                            f23.to(gl.uint32),
                            (f23 >> 32).to(gl.uint32),
                            ju,
                        )
                        if s_i == 0:
                            es = ks
                        else:
                            es = [gl.minimum(es[i], ks[i]) for i in (0, 1, 2, 3, 4, 5, 6, 7)]

                e0, e1, e2, e3 = _wave32_min_u32_4(es[0], es[1], es[2], es[3])
                e4, e5, e6, e7 = _wave32_min_u32_4(es[4], es[5], es[6], es[7])
                ew = (e0, e1, e2, e3, e4, e5, e6, e7)
                mine = ew[7]
                for i in gl.static_range(7):
                    mine = gl.where(sub_all == i, ew[i], mine)

                if w_grp > 1:
                    # Fuse cross-wave argmin LDS write with Pass 0 global BP visibility barrier.
                    # Stage in unused phase 1 (+64..+323) so fast waves never clobber Wave 0's
                    # phase-0 cost reads above (WAR race) and stay disjoint from j_pin (+0..+35).
                    min_base = ws_addr + (phase_bytes + 64)
                    st_min = min_base + gl.where(lane < 8, warp_id * 32 + lane * 4, 256)
                    gl.inline_asm(
                        "ds_store_b32 $0, $1 offset:0;",
                        ("v", "v"),
                        [st_min, mine],
                        (),
                        is_pure=False,
                    )
                    _sync_global_bp_amd(threads, True)
                    best = gl.inline_asm_elementwise(
                        "ds_load_b32 $0, $1 offset:0;\n\ts_wait_dscnt 0x0;",
                        "=v,v",
                        [min_base + sub * 4],
                        dtype=gl.uint32,
                        is_pure=False,
                        pack=1,
                    )
                    for w_i in gl.static_range(1, w_grp):
                        cand = gl.inline_asm_elementwise(
                            f"ds_load_b32 $0, $1 offset:{w_i * 32};\n\ts_wait_dscnt 0x0;",
                            "=v,v",
                            [min_base + sub * 4],
                            dtype=gl.uint32,
                            is_pure=False,
                            pack=1,
                        )
                        best = gl.minimum(best, cand)
                    mine = best
                else:
                    _sync_global_bp_amd(threads, False)

                j_pin = (mine & 0xFFFF).to(gl.int32)
                for step_tb in range(span):
                    t_tb = span - 1 - step_tb
                    a_tb = _load_bp_action_amd(
                        bp_slot_base,
                        t_tb,
                        j_pin,
                        active_lane,
                        sub_shift2,
                        sub_shift4,
                        sub_word,
                        sub_shift8,
                        cap,
                        bp_mode,
                    )
                    j_pin = ((a_tb << m) | j_pin) >> step_bits

                if use_readlane:
                    jp0 = gl.inline_asm(
                        "v_readlane_b32 $0, $1, 0;", ("=s", "v"), [j_pin], gl.int32, is_pure=True
                    )
                    jp1 = gl.inline_asm(
                        "v_readlane_b32 $0, $1, 1;", ("=s", "v"), [j_pin], gl.int32, is_pure=True
                    )
                    jp2 = gl.inline_asm(
                        "v_readlane_b32 $0, $1, 2;", ("=s", "v"), [j_pin], gl.int32, is_pure=True
                    )
                    jp3 = gl.inline_asm(
                        "v_readlane_b32 $0, $1, 3;", ("=s", "v"), [j_pin], gl.int32, is_pure=True
                    )
                    jp4 = gl.inline_asm(
                        "v_readlane_b32 $0, $1, 4;", ("=s", "v"), [j_pin], gl.int32, is_pure=True
                    )
                    jp5 = gl.inline_asm(
                        "v_readlane_b32 $0, $1, 5;", ("=s", "v"), [j_pin], gl.int32, is_pure=True
                    )
                    jp6 = gl.inline_asm(
                        "v_readlane_b32 $0, $1, 6;", ("=s", "v"), [j_pin], gl.int32, is_pure=True
                    )
                    jp7 = gl.inline_asm(
                        "v_readlane_b32 $0, $1, 7;", ("=s", "v"), [j_pin], gl.int32, is_pure=True
                    )
                    c0_reg, c1_reg, c2_reg, c3_reg = _pack_pinned_costs_4(
                        tid, jp0, jp1, jp2, jp3, jp4, jp5, jp6, jp7
                    )
                else:
                    # Broadcast j_pin via phase 1 (disjoint from phase 0), then pin phase 0.
                    tmp_base = ws_addr + phase_bytes
                    gl.inline_asm(
                        "ds_store_b32 $0, $1 offset:0;",
                        ("v", "v"),
                        [gl.where(active_lane, tmp_base + sub * 4, tmp_base + 32), j_pin],
                        (),
                        is_pure=False,
                    )
                    gl.inline_asm("s_wait_dscnt 0x0;", (), [], (), is_pure=False)
                    if threads > 32:
                        gl.barrier()
                    jp0, jp1, jp2, jp3 = gl.inline_asm_elementwise(
                        "ds_load_b32 $0, $4 offset:0;\n\t"
                        "ds_load_b32 $1, $4 offset:4;\n\t"
                        "ds_load_b32 $2, $4 offset:8;\n\t"
                        "ds_load_b32 $3, $4 offset:12;\n\t"
                        "s_wait_dscnt 0x0;",
                        "=&v,=&v,=&v,=&v,v",
                        [tmp_base],
                        dtype=(gl.int32,) * 4,
                        is_pure=False,
                        pack=1,
                    )
                    jp4, jp5, jp6, jp7 = gl.inline_asm_elementwise(
                        "ds_load_b32 $0, $4 offset:16;\n\t"
                        "ds_load_b32 $1, $4 offset:20;\n\t"
                        "ds_load_b32 $2, $4 offset:24;\n\t"
                        "ds_load_b32 $3, $4 offset:28;\n\t"
                        "s_wait_dscnt 0x0;",
                        "=&v,=&v,=&v,=&v,v",
                        [tmp_base],
                        dtype=(gl.int32,) * 4,
                        is_pure=False,
                        pack=1,
                    )
                    for s_i in gl.static_range(states_per_th):
                        j_s = tid + s_i * threads
                        o_addr = ws_addr + (o_off_0 + s_i * (threads * 16))
                        p0, p1, p2, p3 = _pack_pinned_costs_4(
                            j_s, jp0, jp1, jp2, jp3, jp4, jp5, jp6, jp7
                        )
                        c01 = p0.to(gl.uint64) | (p1.to(gl.uint64) << 32)
                        c23 = p2.to(gl.uint64) | (p3.to(gl.uint64) << 32)
                        gl.inline_asm(
                            "ds_store_b64 $0, $1 offset:0;\n\tds_store_b64 $0, $2 offset:8;",
                            ("v", "v", "v"),
                            [o_addr, c01, c23],
                            (),
                            is_pure=False,
                        )
                    gl.inline_asm("s_wait_dscnt 0x0;", (), [], (), is_pure=False)
                    if threads > 32:
                        gl.barrier()

        # Order Pass 1 global BP stores before parallel-wave paged traceback loads.
        _sync_global_bp_amd(threads, False)

        tok_global = grp_idx * 8 + sub.to(gl.int64)
        in_tok = tok_global < total_tokens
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

        j = j_pin
        bs_s0_use = gl.where(is_v, v_bs_s0, k_bs_s0) if fuse_kv else k_bs_s0
        sc_s0_use = gl.where(is_v, v_sc_s0, k_sc_s0) if fuse_kv else k_sc_s0
        x_side_off = gl.where(is_v, x_rot_side_stride, 0) if fuse_kv else 0
        rms_side_off = gl.where(is_v, x_rms_side_stride, 0) if fuse_kv else 0
        bs_tok_base = dst_page64 * bs_s0_use + h_kv * (page_tok * wpb) + tok_in_page * wpb
        x_grp_base = x_side_off + (grp_idx >> 3) * (t * 64) + (grp_idx & 7) * 8 + sub.to(gl.int64)

        word_acc = zero_u32
        xq = gl.zeros([threads], gl.float32, layout)
        qq = gl.zeros([threads], gl.float32, layout)
        bit_pos = 0
        word_idx = 0

        for elem in range(t):
            t_fwd = t - 1 - elem
            x_val = gl.load(x_rot_t_ptr + x_grp_base + elem * 64, mask=active, other=0.0).to(
                gl.float32
            )
            a = _load_bp_action_amd(
                bp_slot_base,
                t_fwd,
                j,
                active,
                sub_shift2,
                sub_shift4,
                sub_word,
                sub_shift8,
                cap,
                bp_mode,
            )
            st = (a << m) | j
            h0 = st.to(gl.uint32) * _CODE_HASH_MUL
            bsum = gl.inline_asm_elementwise(
                "v_sad_u8 $0, $1, 0, 0;",
                "=v,v",
                [h0],
                dtype=gl.uint32,
                is_pure=True,
                pack=1,
            )
            q_val = (((bsum.to(gl.int32) - 510) * 63 + 128) >> 8).to(gl.float32) * inv_scale
            xq = xq + x_val * q_val
            qq = qq + q_val * q_val

            sym = (st & k_mask).to(gl.uint32)
            word_acc = word_acc | (sym << bit_pos)
            next_bp = bit_pos + step_bits
            if next_bp >= 32:
                if fuse_kv:
                    if is_v:
                        gl.store(v_bs_ptr + bs_tok_base + word_idx, word_acc, mask=active)
                    else:
                        gl.store(k_bs_ptr + bs_tok_base + word_idx, word_acc, mask=active)
                else:
                    gl.store(k_bs_ptr + bs_tok_base + word_idx, word_acc, mask=active)
                word_idx = word_idx + 1
                rem_b = next_bp - 32
                word_acc = (sym >> (step_bits - rem_b)) if rem_b > 0 else zero_u32
                bit_pos = rem_b
            else:
                bit_pos = next_bp
            j = st >> step_bits

        sc_off = dst_page64 * sc_s0_use + h_kv * page_tok + tok_in_page
        rms = gl.load(x_rms_ptr + rms_side_off + safe_tok, mask=active, other=0.0)
        scale_eff = ((xq / gl.maximum(qq, 1e-8)) * inv_scale) * rms
        if fuse_kv:
            if is_v:
                gl.store(v_sc_ptr + sc_off, gl.maximum(scale_eff, 0.0), mask=active)
            else:
                gl.store(k_sc_ptr + sc_off, scale_eff, mask=active)
        else:
            if is_value:
                scale_eff = gl.maximum(scale_eff, 0.0)
            gl.store(k_sc_ptr + sc_off, scale_eff, mask=active)

        if threads > 32 and (grp_combined + grid_slots < total_groups):
            gl.barrier()
        grp_combined += grid_slots

    # Keep shared buffers live across the persistent loop so Triton allocates disjoint LDS.
    if not use_readlane:
        gl.inline_asm("", ("v", "v"), [q_lds, ws_lds], (), is_pure=False)
    else:
        gl.inline_asm("", ("v",), [q_lds], (), is_pure=False)


__all__ = ["trellis_kv_viterbi_encode_paged_amd_kernel"]
