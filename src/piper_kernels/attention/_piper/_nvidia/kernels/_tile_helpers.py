"""NVIDIA SM80+ direct-MMA Gluon helpers for dense Piper Attention (D=64/128/256).

Bank-conflict-free SMEM layouts: 64B swizzle for V and D=64 K; 128B swizzle for
D=128/256 K; 1 KB per-stage metadata holding per-token ``key_scale``,
``multiplier``, and exact ``log2(value_scale)``.
"""

# Gluon JIT helpers use inline-PTX signatures and untyped Gluon tensor locals.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false
# pyright: reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false
# pyright: reportOperatorIssue=false

from __future__ import annotations

import math

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from piper_kernels.attention._kernels.piper._nvidia.isa import (
    acc4_update_inplace,
    ctaid_i32,
    ldg_ca_u32,
    ldmatrix_x4_shared,
    lds_v2_f32,
    mma_m16n8k32_s8s8,
    mma_m16n8k32_u8s8,
    pack_4f32_to_u8x4_rni,
    quad_max_f32,
    quad_sum_f32,
    sched_barrier,
    shfl_bfly_f32,
    sts_u32,
    sts_u32_if,
    tid_i32,
    warp_sync,
)
from piper_kernels.attention._kernels.piper.kernels import (
    advance_tile_max,
    advance_tile_max_safe,
    fold_attention_sink_log2,
    max_propagate_nan,
)

# Per-stage metadata SMEM offsets (bytes) within a 1024-byte metadata slot.
META_KS_OFF = gl.constexpr(0)
META_MULT_OFF = gl.constexpr(256)
META_LOG_OFF = gl.constexpr(512)
META_STAGE_BYTES = gl.constexpr(1024)
ID_SHARED = gl.constexpr(gl.SwizzledSharedLayout(1, 1, 1, [0]))

_GL_LN2 = gl.constexpr(math.log(2.0))
_GL_INV_255 = gl.constexpr(1.0 / 255.0)
_GL_LOG2_SCALE_EPSILON = gl.constexpr(math.log2(1e-7))


@gluon.jit
def _acc4_fma_inplace(a0, a1, a2, a3, vm_e, vm_o, w0, w1):
    """In-place tied FP32 FMA ``a += w * vm`` for 4 accumulator lanes (prevents reg cloning)."""
    return gl.inline_asm_elementwise(
        asm=(
            "{\n\t"
            "fma.rn.f32 $0, $10, $8, $4;\n\t"
            "fma.rn.f32 $1, $10, $9, $5;\n\t"
            "fma.rn.f32 $2, $11, $8, $6;\n\t"
            "fma.rn.f32 $3, $11, $9, $7;\n\t"
            "}"
        ),
        constraints="=f,=f,=f,=f,0,1,2,3,f,f,f,f",
        args=[a0, a1, a2, a3, vm_e, vm_o, w0, w1],
        dtype=(gl.float32, gl.float32, gl.float32, gl.float32),
        is_pure=True,
        pack=1,
    )


@gluon.jit
def _quad_max_propagate_nan_f32(v):
    """Reduce max across ``tid4 = 0..3`` while propagating NaN deterministically."""
    peer1 = shfl_bfly_f32(v, 1)
    v = gl.where((v != v) | (peer1 != peer1), float("nan"), gl.maximum(v, peer1))  # noqa: PLR0124
    peer2 = shfl_bfly_f32(v, 2)
    return gl.where((v != v) | (peer2 != peer2), float("nan"), gl.maximum(v, peer2))  # noqa: PLR0124


@gluon.jit
def _swizzle_p_u8x4_linear(x, sel, quad_src):
    """Repack ``m16n8k32`` QK byte quads into linear 4-token MMA-A order across ``tid4 = 0..3``."""
    return gl.inline_asm_elementwise(
        asm=(
            "{\n\t"
            ".reg .b32 t, y;\n\t"
            "shfl.sync.bfly.b32 t, $1, 1, 31, 0xffffffff;\n\t"
            "prmt.b32 y, $1, t, $2;\n\t"
            "shfl.sync.idx.b32 $0, y, $3, 0x1c03, 0xffffffff;\n\t"
            "}"
        ),
        constraints="=&r,r,r,r",
        args=[x.to(gl.uint32), sel.to(gl.uint32), quad_src.to(gl.int32)],
        dtype=gl.uint32,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def _pack_2f32(v0, v1, is_bf16: gl.constexpr):
    """Convert two FP32 values to one packed ``bf16x2`` or ``f16x2`` ``u32``."""
    op: gl.constexpr = "bf16x2" if is_bf16 else "f16x2"
    return gl.inline_asm_elementwise(
        asm=f"cvt.rn.{op}.f32 $0, $2, $1;",
        constraints="=r,f,f",
        args=[v0, v1],
        dtype=gl.uint32,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def _stg_if(ptr, val, pred, is_f32: gl.constexpr):
    """Predicated 32-bit global store (``f32`` for LSE or packed ``b32`` for output pairs)."""
    if is_f32:
        gl.inline_asm(
            "{ .reg .pred p; setp.ne.b32 p, $2, 0; @p st.global.f32 [$0], $1; }",
            ("l", "f", "r"),
            [ptr, val, pred.to(gl.int32)],
            (),
            is_pure=False,
        )
    else:
        gl.inline_asm(
            "{ .reg .pred p; setp.ne.b32 p, $2, 0; @p st.global.b32 [$0], $1; }",
            ("l", "r", "r"),
            [ptr, val.to(gl.uint32), pred.to(gl.int32)],
            (),
            is_pure=False,
        )


@gluon.jit
def _max2(a, b, safe_softmax: gl.constexpr):
    if safe_softmax:
        return max_propagate_nan(a, b)
    return gl.maximum(a, b)


@gluon.jit
def stage_tile_meta(meta_addr, key_scale_base, multiplier_base, tile_tok_base, key_length, tid):
    """Load 64 per-token K scales, V multipliers, and exact log2(V scales) into SMEM."""
    active = tid < 64
    lane64 = tid & 63
    tok = tile_tok_base + lane64.to(gl.int64)
    in_len = active & (tok < key_length)
    ks = gl.load(key_scale_base + tok, mask=in_len, other=0.0)
    mult = gl.load(multiplier_base + tok, mask=in_len, other=0.0)
    raw_vs = mult * _GL_INV_255
    lg = gl.where(raw_vs > 0.0, gl.log2(raw_vs), _GL_LOG2_SCALE_EPSILON)
    byte_off = lane64 * 4
    sts_u32_if(meta_addr + byte_off + META_KS_OFF, ks.to(gl.uint32, bitcast=True), active)
    sts_u32_if(meta_addr + byte_off + META_MULT_OFF, mult.to(gl.uint32, bitcast=True), active)
    sts_u32_if(meta_addr + byte_off + META_LOG_OFF, lg.to(gl.uint32, bitcast=True), active)


@gluon.jit
def _load_q_chunk(q_base_ptr, kp: gl.constexpr, head_dim: gl.constexpr):
    """Load one 16x32 INT8 Q fragment ``(a0, a1, a2, a3)`` matching ``m16n8k32`` A-operand."""
    row8_bytes: gl.constexpr = 8 * head_dim
    kp_bytes: gl.constexpr = kp * 32
    return (
        ldg_ca_u32(q_base_ptr, kp_bytes),
        ldg_ca_u32(q_base_ptr, row8_bytes + kp_bytes),
        ldg_ca_u32(q_base_ptr, kp_bytes + 16),
        ldg_ca_u32(q_base_ptr, row8_bytes + kp_bytes + 16),
    )


@gluon.jit
def load_q_tile(
    q_ptr,
    q_scale_ptr,
    aux_smem_addr,
    batch_head,
    query_start,
    query_storage,
    query_block,
    m_warp,
    lane,
    gid,
    tid4,
    zero_i32,
    block_m: gl.constexpr,
    head_dim: gl.constexpr,
):
    """Load per-row Q scales and INT8 Q fragments (warp-private SMEM for D=256, regs for D<=128)."""
    raw_warp_row = (
        query_start.to(gl.int64) + query_block.to(gl.int64) * block_m + (m_warp * 16).to(gl.int64)
    )
    # Prepared Q is padded to multiples of 64 rows; clamp warps 4..7 on odd Q64 tails.
    warp_row = (
        gl.minimum(raw_warp_row, (query_storage - 16).to(gl.int64))
        if block_m > 64
        else raw_warp_row
    )
    q_row0 = warp_row + gid.to(gl.int64)
    qs_base = q_scale_ptr + batch_head * query_storage + q_row0
    q_scales = (gl.load(qs_base), gl.load(qs_base + 8))

    q_base_ptr = (
        q_ptr.to(gl.pointer_type(gl.uint32))
        + (batch_head * query_storage + q_row0) * (head_dim // 4)
        + tid4.to(gl.int64)
    )
    n_kp: gl.constexpr = head_dim // 32
    if head_dim == 256:
        # Stage all 8 kpairs once into warp-private 16B-XOR-swizzled SMEM (4 KB/warp)
        # so D=256 keeps zero Q fragments live in registers.
        q_warp_addr = aux_smem_addr + m_warp * 4096
        h0_off = gid * 32 + (gid >> 2) * 16 + tid4 * 4
        h1_off = gid * 32 + (1 ^ (gid >> 2)) * 16 + tid4 * 4
        for kp in gl.static_range(8):
            a0, a1, a2, a3 = _load_q_chunk(q_base_ptr, kp, 256)
            sts_u32(q_warp_addr + h0_off, a0, kp * 512 + 0)
            sts_u32(q_warp_addr + h0_off, a1, kp * 512 + 256)
            sts_u32(q_warp_addr + h1_off, a2, kp * 512 + 0)
            sts_u32(q_warp_addr + h1_off, a3, kp * 512 + 256)
        warp_sync()
        m_idx = lane >> 3
        r_idx = lane & 7
        q_ldm_addr = (
            q_warp_addr + ((m_idx & 1) * 8 + r_idx) * 32 + ((m_idx >> 1) ^ (r_idx >> 2)) * 16
        )
        zero_u32 = zero_i32.to(gl.uint32)
        z4 = (zero_u32, zero_u32, zero_u32, zero_u32)
        return q_scales, (z4, z4), q_ldm_addr
    else:
        q_frags = ()
        for kp in gl.static_range(n_kp):
            q_frags += (_load_q_chunk(q_base_ptr, kp, head_dim),)
        return q_scales, q_frags, zero_i32


@gluon.jit
def _dot_q_chunk_with_center(qa0, qa1, qa2, qa3, kc_ptr, dot0, dot1):
    """Accumulate ``q_int8[row0/1, 32] . key_center[32]`` across one lane's 8 columns."""
    for b in gl.static_range(4):
        c_lo = gl.load(kc_ptr + b)
        c_hi = gl.load(kc_ptr + 16 + b)
        dot0 = gl.fma((qa0 >> (b * 8)).to(gl.int8).to(gl.float32), c_lo, dot0)
        dot1 = gl.fma((qa1 >> (b * 8)).to(gl.int8).to(gl.float32), c_lo, dot1)
        dot0 = gl.fma((qa2 >> (b * 8)).to(gl.int8).to(gl.float32), c_hi, dot0)
        dot1 = gl.fma((qa3 >> (b * 8)).to(gl.int8).to(gl.float32), c_hi, dot1)
    return dot0, dot1


@gluon.jit
def compute_chunk_k_bias(
    q_frags, q_ldm_addr, q_scales, key_center_base, chunk, tid4, zero_f32, head_dim: gl.constexpr
):
    """Compute per-chunk ``(Q_int8 * q_scale) @ key_center[chunk]`` in FP32 from Q fragments."""
    kc_base = key_center_base + chunk.to(gl.int64) * head_dim + (tid4 * 4).to(gl.int64)
    dot0 = zero_f32
    dot1 = zero_f32
    for kp in gl.static_range(head_dim // 32):
        if head_dim == 256:
            a0, a1, a2, a3 = ldmatrix_x4_shared(q_ldm_addr, kp * 512)
            dot0, dot1 = _dot_q_chunk_with_center(a0, a1, a2, a3, kc_base + kp * 32, dot0, dot1)
            sched_barrier()
        else:
            a0, a1, a2, a3 = q_frags[kp]
            dot0, dot1 = _dot_q_chunk_with_center(a0, a1, a2, a3, kc_base + kp * 32, dot0, dot1)
    return quad_sum_f32(dot0) * q_scales[0], quad_sum_f32(dot1) * q_scales[1]


@gluon.jit
def kv_ldm_offsets(lane, head_dim: gl.constexpr):
    """Return lane-specific byte offsets ``(k_off0, v_off)`` matching swizzled SMEM."""
    r_idx = lane & 7
    m_idx = lane >> 3
    v_off = r_idx * 64 + (((r_idx >> 1) & 3) ^ m_idx) * 16
    if head_dim == 64:
        return v_off, v_off
    else:
        return r_idx * 128 + (r_idx ^ m_idx) * 16, v_off


@gluon.jit
def _qk_subtile_32tok(
    q_frags, q_ldm_addr, k_base, k_off0, zero_i32, sub: gl.constexpr, head_dim: gl.constexpr
):
    """Compute 16x32 INT32 QK subtile (4 ``m16n8k32`` N-blocks) with bounded register pressure."""
    z4 = (zero_i32, zero_i32, zero_i32, zero_i32)
    qks = (z4, z4, z4, z4)
    if head_dim == 64:
        qa0, qa1, qa2, qa3 = q_frags[0]
        qb0, qb1, qb2, qb3 = q_frags[1]
        k_ldm0 = k_base + k_off0
        base: gl.constexpr = sub * 2048
        k0a, k0b, k0c, k0d = ldmatrix_x4_shared(k_ldm0, base + 0)
        k1a, k1b, k1c, k1d = ldmatrix_x4_shared(k_ldm0, base + 512)
        qk0 = mma_m16n8k32_s8s8(qa0, qa1, qa2, qa3, k0a, k0b, *z4)
        qk0 = mma_m16n8k32_s8s8(qb0, qb1, qb2, qb3, k0c, k0d, *qk0)
        k2a, k2b, k2c, k2d = ldmatrix_x4_shared(k_ldm0, base + 1024)
        qk1 = mma_m16n8k32_s8s8(qa0, qa1, qa2, qa3, k1a, k1b, *z4)
        qk1 = mma_m16n8k32_s8s8(qb0, qb1, qb2, qb3, k1c, k1d, *qk1)
        k3a, k3b, k3c, k3d = ldmatrix_x4_shared(k_ldm0, base + 1536)
        qk2 = mma_m16n8k32_s8s8(qa0, qa1, qa2, qa3, k2a, k2b, *z4)
        qk2 = mma_m16n8k32_s8s8(qb0, qb1, qb2, qb3, k2c, k2d, *qk2)
        qk3 = mma_m16n8k32_s8s8(qa0, qa1, qa2, qa3, k3a, k3b, *z4)
        qk3 = mma_m16n8k32_s8s8(qb0, qb1, qb2, qb3, k3c, k3d, *qk3)
        return qk0, qk1, qk2, qk3
    else:
        n_pairs: gl.constexpr = head_dim // 64
        sub_off: gl.constexpr = sub * 4096
        for p in gl.static_range(n_pairs):
            if head_dim == 256:
                qa0, qa1, qa2, qa3 = ldmatrix_x4_shared(q_ldm_addr, (2 * p) * 512)
                qb0, qb1, qb2, qb3 = ldmatrix_x4_shared(q_ldm_addr, (2 * p + 1) * 512)
            else:
                qa0, qa1, qa2, qa3 = q_frags[2 * p]
                qb0, qb1, qb2, qb3 = q_frags[2 * p + 1]
            k_addr = k_base + (k_off0 if ((p & 1) == 0) else (k_off0 ^ 64))
            next_qks = ()
            for sg in gl.static_range(4):
                ka, kb, kc, kd = ldmatrix_x4_shared(
                    k_addr, (8192 if p >= 2 else 0) + sub_off + sg * 1024
                )
                acc = mma_m16n8k32_s8s8(qa0, qa1, qa2, qa3, ka, kb, *qks[sg])
                acc = mma_m16n8k32_s8s8(qb0, qb1, qb2, qb3, kc, kd, *acc)
                next_qks += (acc,)
            qks = next_qks
            sched_barrier()
        return qks


@gluon.jit
def _scale_mask_subtile(
    qks,
    q_scales,
    meta_addr,
    tid4,
    k_lo0,
    k_hi0,
    k_lo1,
    k_hi1,
    tile_k,
    is_boundary,
    sub: gl.constexpr,
    has_left: gl.constexpr,
    safe_softmax: gl.constexpr,
):
    """Scale, mask, and shift-reduce one 32-token QK subtile."""
    neg_inf: gl.constexpr = -float("inf")
    rel_lo0 = (k_lo0 - tile_k) if has_left else k_lo0
    rel_hi0 = k_hi0 - tile_k
    rel_lo1 = (k_lo1 - tile_k) if has_left else k_lo1
    rel_hi1 = k_hi1 - tile_k
    ks_rd = meta_addr + (META_KS_OFF + sub * 128) + tid4 * 8
    lg_rd = meta_addr + (META_LOG_OFF + sub * 128) + tid4 * 8
    q_s0, q_s1 = q_scales

    scores = ()
    m0s = ()
    m1s = ()
    for sg in gl.static_range(4):
        qk = qks[sg]
        ks_e, ks_o = lds_v2_f32(ks_rd, sg * 32)
        lg_e, lg_o = lds_v2_f32(lg_rd, sg * 32)
        s0 = (qk[0].to(gl.float32) * q_s0) * ks_e
        s1 = (qk[1].to(gl.float32) * q_s0) * ks_o
        s2 = (qk[2].to(gl.float32) * q_s1) * ks_e
        s3 = (qk[3].to(gl.float32) * q_s1) * ks_o
        tok_e = sub * 32 + sg * 8
        tok_o = tok_e + 1
        if has_left:
            s0 = gl.where((~is_boundary) | ((tok_e >= rel_lo0) & (tok_e <= rel_hi0)), s0, neg_inf)
            s1 = gl.where((~is_boundary) | ((tok_o >= rel_lo0) & (tok_o <= rel_hi0)), s1, neg_inf)
            s2 = gl.where((~is_boundary) | ((tok_e >= rel_lo1) & (tok_e <= rel_hi1)), s2, neg_inf)
            s3 = gl.where((~is_boundary) | ((tok_o >= rel_lo1) & (tok_o <= rel_hi1)), s3, neg_inf)
        else:
            s0 = gl.where((~is_boundary) | (tok_e <= rel_hi0), s0, neg_inf)
            s1 = gl.where((~is_boundary) | (tok_o <= rel_hi0), s1, neg_inf)
            s2 = gl.where((~is_boundary) | (tok_e <= rel_hi1), s2, neg_inf)
            s3 = gl.where((~is_boundary) | (tok_o <= rel_hi1), s3, neg_inf)
        if safe_softmax:
            sh0 = gl.where(s0 != neg_inf, s0 + lg_e, neg_inf)
            sh1 = gl.where(s1 != neg_inf, s1 + lg_o, neg_inf)
            sh2 = gl.where(s2 != neg_inf, s2 + lg_e, neg_inf)
            sh3 = gl.where(s3 != neg_inf, s3 + lg_o, neg_inf)
        else:
            sh0, sh1, sh2, sh3 = s0 + lg_e, s1 + lg_o, s2 + lg_e, s3 + lg_o
        scores += ((s0, s1, s2, s3),)
        m0s += (_max2(sh0, sh1, safe_softmax),)
        m1s += (_max2(sh2, sh3, safe_softmax),)
    m0 = _max2(
        _max2(m0s[0], m0s[1], safe_softmax), _max2(m0s[2], m0s[3], safe_softmax), safe_softmax
    )
    m1 = _max2(
        _max2(m1s[0], m1s[1], safe_softmax), _max2(m1s[2], m1s[3], safe_softmax), safe_softmax
    )
    return scores, m0, m1


@gluon.jit
def _exp_pack_4(scores4, neg_m, has_block, mults4, logs4, safe_softmax: gl.constexpr):
    """Exponentiate 4 scores, accumulate row sum, and pack UINT8 probabilities."""
    neg_inf: gl.constexpr = -float("inf")
    ps = ()
    for i in gl.static_range(4):
        e = scores4[i] + neg_m
        if safe_softmax:
            cap = gl.minimum(-logs4[i], 100.0)
            e = gl.where(has_block, gl.where(e > cap, cap, e), neg_inf)
        ps += (gl.exp2(e),)
    s_sum = (ps[0] + ps[1]) + (ps[2] + ps[3])
    packed = pack_4f32_to_u8x4_rni(
        ps[0] * mults4[0], ps[1] * mults4[1], ps[2] * mults4[2], ps[3] * mults4[3]
    )
    return packed, s_sum


@gluon.jit
def _pack_subtile_32tok(
    scores,
    neg_m0,
    neg_m1,
    has_b0,
    has_b1,
    meta_addr,
    tid4,
    sel_p,
    quad_src,
    sub: gl.constexpr,
    safe_softmax: gl.constexpr,
):
    """Pack one 32-token subtile of probabilities into linear-order ``m16n8k32`` A-operands."""
    mult_rd = meta_addr + (META_MULT_OFF + sub * 128) + tid4 * 8
    lg_rd = meta_addr + (META_LOG_OFF + sub * 128) + tid4 * 8
    ps_out = ()
    sum0s = ()
    sum1s = ()
    for h in gl.static_range(2):
        ma_e, ma_o = lds_v2_f32(mult_rd, h * 64)
        mb_e, mb_o = lds_v2_f32(mult_rd, h * 64 + 32)
        mults = (ma_e, ma_o, mb_e, mb_o)
        if safe_softmax:
            la_e, la_o = lds_v2_f32(lg_rd, h * 64)
            lb_e, lb_o = lds_v2_f32(lg_rd, h * 64 + 32)
            logs = (la_e, la_o, lb_e, lb_o)
        else:
            logs = mults
        sa = scores[2 * h]
        sb = scores[2 * h + 1]
        pa, s0 = _exp_pack_4(
            (sa[0], sa[1], sb[0], sb[1]), neg_m0, has_b0, mults, logs, safe_softmax
        )
        pb, s1 = _exp_pack_4(
            (sa[2], sa[3], sb[2], sb[3]), neg_m1, has_b1, mults, logs, safe_softmax
        )
        ps_out += (
            _swizzle_p_u8x4_linear(pa, sel_p, quad_src),
            _swizzle_p_u8x4_linear(pb, sel_p, quad_src),
        )
        sum0s += (s0,)
        sum1s += (s1,)
        if h == 0:
            sched_barrier()
    return ps_out[0], ps_out[1], ps_out[2], ps_out[3], sum0s[0] + sum0s[1], sum1s[0] + sum1s[1]


@gluon.jit
def _chain_pv_addr(addr, acc, zero_mask):
    """Order the next kpair's ``ldmatrix`` strictly after all 16 ``acc`` updates retire."""
    dep = acc[0].to(gl.int32, bitcast=True)
    for i in gl.static_range(1, 16):
        dep = dep ^ acc[i].to(gl.int32, bitcast=True)
    return addr ^ (dep & zero_mask)


@gluon.jit
def _pv_kpair_32ch(
    acc_kp,
    p_frags,
    v_ldm,
    old_w0,
    old_w1,
    cur_w0,
    cur_w1,
    zero_i32,
    kp: gl.constexpr,
    compact_regs: gl.constexpr,
):
    """Run 64-token UINT8xINT8 PV for 32 output channels and fuse in-place into 16 FP32 accs."""
    p_a0, p_a1, p_a2, p_a3, p_b0, p_b1, p_b2, p_b3 = p_frags
    base: gl.constexpr = kp * 2048
    out = ()
    if compact_regs:
        for n8 in gl.static_range(4):
            va, vb, vc, vd = ldmatrix_x4_shared(v_ldm, base + n8 * 512)
            pv = mma_m16n8k32_u8s8(
                p_a0, p_a1, p_a2, p_a3, va, vb, zero_i32, zero_i32, zero_i32, zero_i32
            )
            pv = mma_m16n8k32_u8s8(p_b0, p_b1, p_b2, p_b3, vc, vd, *pv)
            na0, na1, na2, na3 = acc4_update_inplace(
                acc_kp[n8 * 4 + 0], acc_kp[n8 * 4 + 1], acc_kp[n8 * 4 + 2], acc_kp[n8 * 4 + 3],
                *pv, old_w0, old_w1, cur_w0, cur_w1,
            )  # fmt: skip
            sched_barrier()
            out += (na0, na1, na2, na3)
    else:
        for pair in gl.static_range(2):
            va0, va1, vb0, vb1 = ldmatrix_x4_shared(v_ldm, base + pair * 1024)
            vc0, vc1, vd0, vd1 = ldmatrix_x4_shared(v_ldm, base + pair * 1024 + 512)
            pv0 = mma_m16n8k32_u8s8(
                p_a0, p_a1, p_a2, p_a3, va0, va1, zero_i32, zero_i32, zero_i32, zero_i32
            )
            pv1 = mma_m16n8k32_u8s8(
                p_a0, p_a1, p_a2, p_a3, vc0, vc1, zero_i32, zero_i32, zero_i32, zero_i32
            )
            pv0 = mma_m16n8k32_u8s8(p_b0, p_b1, p_b2, p_b3, vb0, vb1, *pv0)
            pv1 = mma_m16n8k32_u8s8(p_b0, p_b1, p_b2, p_b3, vd0, vd1, *pv1)
            na0, na1, na2, na3 = acc4_update_inplace(
                acc_kp[pair * 8 + 0], acc_kp[pair * 8 + 1], acc_kp[pair * 8 + 2],
                acc_kp[pair * 8 + 3], *pv0, old_w0, old_w1, cur_w0, cur_w1,
            )  # fmt: skip
            nb0, nb1, nb2, nb3 = acc4_update_inplace(
                acc_kp[pair * 8 + 4], acc_kp[pair * 8 + 5], acc_kp[pair * 8 + 6],
                acc_kp[pair * 8 + 7], *pv1, old_w0, old_w1, cur_w0, cur_w1,
            )  # fmt: skip
            sched_barrier()
            out += (na0, na1, na2, na3, nb0, nb1, nb2, nb3)
    return out


@gluon.jit
def run_dense_tile_step(
    q_frags,
    q_ldm_addr,
    q_scales,
    k_base,
    v_base,
    k_off0,
    v_off,
    meta_addr,
    k_bias0,
    k_bias1,
    tile,
    tid4,
    zero_i32,
    zero_mask,
    k_lo0,
    k_hi0,
    k_lo1,
    k_hi1,
    is_boundary,
    sm_state,
    accs,
    head_dim: gl.constexpr,
    has_left: gl.constexpr,
    safe_softmax: gl.constexpr,
):
    """Run QK MMA, shifted-scale online softmax + UINT8 packing, and in-place PV for 1 K64 tile."""
    chain_pv: gl.constexpr = head_dim >= 128
    compact_pv: gl.constexpr = head_dim == 256
    run_max0, run_max1, run_bias0, run_bias1, denom0, denom1, cdenom0, cdenom1 = sm_state
    tile_k = tile * 64

    qks0 = _qk_subtile_32tok(q_frags, q_ldm_addr, k_base, k_off0, zero_i32, 0, head_dim)
    sc0, m_a0, m_a1 = _scale_mask_subtile(
        qks0, q_scales, meta_addr, tid4, k_lo0, k_hi0, k_lo1, k_hi1, tile_k, is_boundary,
        0, has_left, safe_softmax,
    )  # fmt: skip
    sched_barrier()
    qks1 = _qk_subtile_32tok(q_frags, q_ldm_addr, k_base, k_off0, zero_i32, 1, head_dim)
    sc1, m_b0, m_b1 = _scale_mask_subtile(
        qks1, q_scales, meta_addr, tid4, k_lo0, k_hi0, k_lo1, k_hi1, tile_k, is_boundary,
        1, has_left, safe_softmax,
    )  # fmt: skip
    sched_barrier()

    m_loc0 = _max2(m_a0, m_b0, safe_softmax)
    m_loc1 = _max2(m_a1, m_b1, safe_softmax)
    if safe_softmax:
        block_max0 = _quad_max_propagate_nan_f32(m_loc0)
        block_max1 = _quad_max_propagate_nan_f32(m_loc1)
        tb0 = gl.where(block_max0 != -float("inf"), k_bias0, 0.0)
        tb1 = gl.where(block_max1 != -float("inf"), k_bias1, 0.0)
        next_max0, next_bias0, old_w0, cur_w0, has_b0, safe_m0 = advance_tile_max_safe(
            run_max0, run_bias0, block_max0, tb0
        )
        next_max1, next_bias1, old_w1, cur_w1, has_b1, safe_m1 = advance_tile_max_safe(
            run_max1, run_bias1, block_max1, tb1
        )
        neg_m0, neg_m1 = -safe_m0, -safe_m1
    else:
        block_max0 = quad_max_f32(m_loc0)
        block_max1 = quad_max_f32(m_loc1)
        next_max0, next_bias0, old_w0, cur_w0 = advance_tile_max(
            run_max0, run_bias0, block_max0, k_bias0
        )
        next_max1, next_bias1, old_w1, cur_w1 = advance_tile_max(
            run_max1, run_bias1, block_max1, k_bias1
        )
        has_b0 = block_max0 != -float("inf")
        has_b1 = block_max1 != -float("inf")
        neg_m0 = gl.where(has_b0, -block_max0, 0.0)
        neg_m1 = gl.where(has_b1, -block_max1, 0.0)

    sel_p = gl.where((tid4 & 1) == 0, 0x5410, 0x3276).to(gl.uint32)
    quad_src = ((tid4 & 1) << 1) | (tid4 >> 1)
    pa0, pa1, pa2, pa3, sum0a, sum1a = _pack_subtile_32tok(
        sc0, neg_m0, neg_m1, has_b0, has_b1, meta_addr, tid4, sel_p, quad_src, 0, safe_softmax
    )
    sched_barrier()
    pb0, pb1, pb2, pb3, sum0b, sum1b = _pack_subtile_32tok(
        sc1, neg_m0, neg_m1, has_b0, has_b1, meta_addr, tid4, sel_p, quad_src, 1, safe_softmax
    )

    tot0 = quad_sum_f32(sum0a + sum0b)
    tot1 = quad_sum_f32(sum1a + sum1b)
    rsum0 = gl.where(has_b0, tot0 * cur_w0, 0.0) if safe_softmax else (tot0 * cur_w0)
    rsum1 = gl.where(has_b1, tot1 * cur_w1, 0.0) if safe_softmax else (tot1 * cur_w1)
    denom0 = gl.fma(denom0, old_w0, rsum0)
    denom1 = gl.fma(denom1, old_w1, rsum1)
    cdenom0 = gl.fma(cdenom0, old_w0, rsum0)
    cdenom1 = gl.fma(cdenom1, old_w1, rsum1)
    sched_barrier()

    p_frags = (pa0, pa1, pa2, pa3, pb0, pb1, pb2, pb3)
    softmax_done = denom0.to(gl.int32, bitcast=True) ^ denom1.to(gl.int32, bitcast=True)
    pv_addr = ((v_base + v_off) ^ (softmax_done & zero_mask)) if chain_pv else (v_base + v_off)
    n_kp: gl.constexpr = head_dim // 32
    new_accs = ()
    for kp in gl.static_range(n_kp):
        acc_kp = _pv_kpair_32ch(
            accs[kp], p_frags, pv_addr, old_w0, old_w1, cur_w0, cur_w1, zero_i32, kp, compact_pv
        )
        new_accs += (acc_kp,)
        if chain_pv and (kp + 1 < n_kp):
            pv_addr = _chain_pv_addr(pv_addr, acc_kp, zero_mask)

    new_sm = (next_max0, next_max1, next_bias0, next_bias1, denom0, denom1, cdenom0, cdenom1)
    return new_sm, new_accs


@gluon.jit
def fold_value_mean_chunk(
    accs,
    value_mean_base,
    chunk,
    cdenom0,
    cdenom1,
    tid4,
    head_dim: gl.constexpr,
    safe_softmax: gl.constexpr,
):
    """Fold one 1024-token chunk's ``value_mean`` into all FP32 output accumulators."""
    w0 = gl.where(cdenom0 > 0.0, cdenom0 * 255.0, 0.0) if safe_softmax else (cdenom0 * 255.0)
    w1 = gl.where(cdenom1 > 0.0, cdenom1 * 255.0, 0.0) if safe_softmax else (cdenom1 * 255.0)
    vm_ptr = value_mean_base + chunk.to(gl.int64) * head_dim + (tid4 * 2).to(gl.int64)
    new_accs = ()
    for kp in gl.static_range(head_dim // 32):
        acc_kp = accs[kp]
        folded = ()
        for n8 in gl.static_range(4):
            off = kp * 32 + n8 * 8
            vme, vmo = gl.load(vm_ptr + off), gl.load(vm_ptr + off + 1)
            a0, a1, a2, a3 = _acc4_fma_inplace(
                acc_kp[n8 * 4 + 0], acc_kp[n8 * 4 + 1], acc_kp[n8 * 4 + 2], acc_kp[n8 * 4 + 3],
                vme, vmo, w0, w1,
            )  # fmt: skip
            folded += (a0, a1, a2, a3)
        sched_barrier()
        new_accs += (folded,)
    return new_accs


@gluon.jit
def compute_window_bounds(
    query_block,
    global_query_start,
    query_rows,
    key_length,
    window_left,
    window_right,
    m_warp,
    gid,
    tid4,
    zero_i32,
    block_m: gl.constexpr,
    window_mode: gl.constexpr,
):
    """Compute CTA tile range and per-lane inclusive ``[k_lo, k_hi]`` bounds in one pass."""
    is_causal: gl.constexpr = window_mode == "causal"
    is_windowed: gl.constexpr = window_mode == "windowed"
    first_tile = gl.zeros((), dtype=gl.int32)
    tile_count = gl.cdiv(key_length, 64).to(gl.int32)
    boundary_lo = gl.zeros((), dtype=gl.int32)
    boundary_hi = tile_count
    key_len_i64 = key_length.to(gl.int64)
    lane_tok = tid4 * 2
    k_lo0 = zero_i32 - lane_tok
    k_lo1 = k_lo0
    k_hi0 = (zero_i32 + (key_length - 1)) - lane_tok
    k_hi1 = k_hi0

    if is_causal or is_windowed:
        global_row_start = global_query_start.to(gl.int64) + query_block.to(gl.int64) * block_m
        global_row0 = global_row_start + (m_warp * 16 + gid).to(gl.int64)
        if is_causal:
            first_causal_tile = (gl.maximum(global_row_start, 0) // 64).to(gl.int32)
            causal_end = gl.maximum(global_row_start + block_m, 0)
            tile_count = gl.minimum(tile_count, gl.cdiv(causal_end, 64).to(gl.int32))
            boundary_hi = gl.minimum((key_length // 64).to(gl.int32), first_causal_tile)
            k_hi0 = gl.minimum(key_len_i64 - 1, global_row0).to(gl.int32) - lane_tok
            k_hi1 = gl.minimum(key_len_i64 - 1, global_row0 + 8).to(gl.int32) - lane_tok
        else:
            q_end_i64 = global_query_start.to(gl.int64) + query_rows.to(gl.int64)
            eff_wl = gl.minimum(window_left.to(gl.int64), gl.maximum(0, q_end_i64))
            eff_wr = gl.minimum(window_right.to(gl.int64), key_len_i64 + query_rows.to(gl.int64))
            global_row_end = gl.minimum(global_row_start + block_m, q_end_i64) - 1
            vis_k_start = (
                gl.maximum(0, global_row_start - eff_wl)
                if window_left >= 0
                else gl.zeros((), dtype=gl.int64)
            )
            vis_k_end = (
                gl.minimum(key_len_i64, global_row_end + eff_wr + 1)
                if window_right >= 0
                else key_len_i64
            )
            if vis_k_start >= vis_k_end:
                first_tile = gl.zeros((), dtype=gl.int32)
                tile_count = gl.zeros((), dtype=gl.int32)
            else:
                first_tile = (vis_k_start // 64).to(gl.int32)
                tile_count = gl.minimum(tile_count, gl.cdiv(vis_k_end, 64).to(gl.int32))
            boundary_lo = (
                gl.cdiv(gl.maximum(0, global_row_end - eff_wl), 64).to(gl.int32)
                if window_left >= 0
                else gl.zeros((), dtype=gl.int32)
            )
            boundary_hi = (
                gl.minimum(tile_count, ((global_row_start + eff_wr) // 64).to(gl.int32))
                if window_right >= 0
                else tile_count
            )
            if window_left >= 0:
                k_lo0 = (
                    gl.minimum(key_len_i64, gl.maximum(0, global_row0 - eff_wl)).to(gl.int32)
                    - lane_tok
                )
                k_lo1 = (
                    gl.minimum(key_len_i64, gl.maximum(0, global_row0 + 8 - eff_wl)).to(gl.int32)
                    - lane_tok
                )
            if window_right >= 0:
                k_hi0 = gl.minimum(key_len_i64 - 1, global_row0 + eff_wr).to(gl.int32) - lane_tok
                k_hi1 = (
                    gl.minimum(key_len_i64 - 1, global_row0 + 8 + eff_wr).to(gl.int32) - lane_tok
                )
    return first_tile, tile_count, boundary_lo, boundary_hi, k_lo0, k_hi0, k_lo1, k_hi1


@gluon.jit
def store_epilogue(
    output_ptr,
    lse_ptr,
    sinks_ptr,
    accs,
    sm_state,
    query_rows,
    stride_ob,
    stride_oh,
    stride_om,
    stride_lb,
    stride_lh,
    stride_lm,
    stride_s,
    block_m: gl.constexpr,
    head_dim: gl.constexpr,
    window_mode: gl.constexpr,
    aligned_output: gl.constexpr,
    safe_softmax: gl.constexpr,
    store_lse: gl.constexpr,
    has_sink: gl.constexpr,
):
    """Normalize accumulators, fold optional sinks, and write output using fresh epilogue coords."""
    is_causal_mode: gl.constexpr = window_mode == "causal"
    out_dtype: gl.constexpr = output_ptr.dtype.element_ty
    is_bf16: gl.constexpr = out_dtype == gl.bfloat16
    run_max0, run_max1, run_bias0, run_bias1, denom0, denom1, _cd0, _cd1 = sm_state

    # Re-read %ctaid / %tid in the epilogue so output coords stay dead across the hot loop.
    tid_e = tid_i32(denom0.to(gl.int32, bitcast=True))
    m_warp = tid_e >> 5
    lane = tid_e & 31
    gid = lane >> 2
    tid4 = lane & 3
    pid0 = ctaid_i32(0)
    query_block = (gl.num_programs(0) - 1 - pid0) if is_causal_mode else pid0
    head = ctaid_i32(1)
    batch = ctaid_i32(2)

    row0 = (query_block * block_m + m_warp * 16 + gid).to(gl.int64)
    row1 = row0 + 8
    row0_ok = row0 < query_rows
    row1_ok = row1 < query_rows

    if safe_softmax or has_sink:
        has0 = run_max0 != -float("inf")
        has1 = run_max1 != -float("inf")
        safe_d0 = gl.where(has0 & (denom0 != 0.0), denom0, 1.0)
        safe_d1 = gl.where(has1 & (denom1 != 0.0), denom1, 1.0)
        inv_d0 = 1.0 / (safe_d0 * 255.0)
        inv_d1 = 1.0 / (safe_d1 * 255.0)
        if has_sink:
            lse_kv0 = (run_max0 + run_bias0) + gl.log2(safe_d0)
            lse_kv1 = (run_max1 + run_bias1) + gl.log2(safe_d1)
            sink_ln = gl.load(sinks_ptr + head.to(gl.int64) * stride_s).to(gl.float32)
            os0, lse0 = fold_attention_sink_log2(lse_kv0, has0, sink_ln)
            os1, lse1 = fold_attention_sink_log2(lse_kv1, has1, sink_ln)
            sc0, sc1 = os0 * inv_d0, os1 * inv_d1
        else:
            sc0 = gl.where(has0, inv_d0, 0.0)
            sc1 = gl.where(has1, inv_d1, 0.0)
            lse0 = gl.where(
                has0, ((run_max0 + run_bias0) + gl.log2(safe_d0)) * _GL_LN2, -float("inf")
            )
            lse1 = gl.where(
                has1, ((run_max1 + run_bias1) + gl.log2(safe_d1)) * _GL_LN2, -float("inf")
            )
        if store_lse:
            lse_bh = lse_ptr + batch.to(gl.int64) * stride_lb + head.to(gl.int64) * stride_lh
            is_rep = tid4 == 0
            _stg_if(lse_bh + row0 * stride_lm, lse0, is_rep & row0_ok, True)
            _stg_if(lse_bh + row1 * stride_lm, lse1, is_rep & row1_ok, True)
    else:
        sc0 = 1.0 / (gl.maximum(denom0, 1e-30) * 255.0)
        sc1 = 1.0 / (gl.maximum(denom1, 1e-30) * 255.0)

    out_bh = output_ptr + batch.to(gl.int64) * stride_ob + head.to(gl.int64) * stride_oh
    out_r0 = out_bh + row0 * stride_om
    out_r1 = out_bh + row1 * stride_om
    col_off = (tid4 * 2).to(gl.int64)
    n_kp: gl.constexpr = head_dim // 32
    for kp in gl.static_range(n_kp):
        acc_kp = accs[kp]
        for n8 in gl.static_range(4):
            v0 = acc_kp[n8 * 4 + 0] * sc0
            v1 = acc_kp[n8 * 4 + 1] * sc0
            v2 = acc_kp[n8 * 4 + 2] * sc1
            v3 = acc_kp[n8 * 4 + 3] * sc1
            base_col = kp * 32 + n8 * 8
            if aligned_output:
                _stg_if(out_r0 + base_col + col_off, _pack_2f32(v0, v1, is_bf16), row0_ok, False)
                _stg_if(out_r1 + base_col + col_off, _pack_2f32(v2, v3, is_bf16), row1_ok, False)
            else:
                gl.store(out_r0 + base_col + col_off + 0, v0.to(out_dtype), mask=row0_ok)
                gl.store(out_r0 + base_col + col_off + 1, v1.to(out_dtype), mask=row0_ok)
                gl.store(out_r1 + base_col + col_off + 0, v2.to(out_dtype), mask=row1_ok)
                gl.store(out_r1 + base_col + col_off + 1, v3.to(out_dtype), mask=row1_ok)
        if kp + 1 < n_kp:
            sched_barrier()
