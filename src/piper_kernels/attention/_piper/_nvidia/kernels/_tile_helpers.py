"""Shared NVIDIA SM80+ direct-MMA Gluon helpers for dense Piper Attention (D=64/128/256).

Both the synchronous multi-stage ``cp.async`` kernel (``attention.py``) and the
SM12x TMA ``warp_specialize`` ring kernel (``attention_ws.py``) share the same
bank-conflict-free SMEM layouts (64B swizzle for V and D=64 K; 128B swizzle for
D=128/256 K; 1 KB per-stage metadata holding per-token ``key_scale``,
``multiplier``, and exact ``log2(value_scale)``) and call these helpers directly.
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
    acc4_fma_inplace,
    acc4_update_inplace,
    ctaid_i32,
    ldg_ca_u32,
    ldmatrix_x4_shared,
    lds_v2_f32,
    mma_m16n8k32_s8s8,
    mma_m16n8k32_u8s8,
    pack_2f32_to_bf16x2,
    pack_2f32_to_f16x2,
    pack_4f32_to_u8x4_rni,
    quad_max_f32,
    quad_max_propagate_nan_f32,
    quad_sum_f32,
    sched_barrier,
    stg_b32_if,
    stg_f32_if,
    sts_u32,
    sts_u32_if,
    swizzle_p_u8x4_linear,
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
    a0 = ldg_ca_u32(q_base_ptr, kp_bytes)
    a1 = ldg_ca_u32(q_base_ptr, row8_bytes + kp_bytes)
    a2 = ldg_ca_u32(q_base_ptr, kp_bytes + 16)
    a3 = ldg_ca_u32(q_base_ptr, row8_bytes + kp_bytes + 16)
    return a0, a1, a2, a3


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
    q_all_smem: gl.constexpr = False,
):
    """Load per-row Q scales and INT8 Q fragments (full warp-private SMEM when ``q_all_smem``)."""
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
    if q_all_smem:
        # Stage all kpairs once into warp-private 16B-XOR-swizzled SMEM (512 B/kpair/warp)
        # so D=256 (or high-pressure D=128) keeps zero Q fragments live in registers (-16 regs).
        n_kp: gl.constexpr = head_dim // 32
        q_warp_addr = aux_smem_addr + m_warp * (n_kp * 512)
        h0_off = gid * 32 + (gid >> 2) * 16 + tid4 * 4
        h1_off = gid * 32 + (1 ^ (gid >> 2)) * 16 + tid4 * 4
        for kp in gl.static_range(n_kp):
            a0, a1, a2, a3 = _load_q_chunk(q_base_ptr, kp, head_dim)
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
    elif head_dim == 64:
        q_frags = (
            _load_q_chunk(q_base_ptr, 0, 64),
            _load_q_chunk(q_base_ptr, 1, 64),
        )
        return q_scales, q_frags, zero_i32
    else:
        q_frags = (
            _load_q_chunk(q_base_ptr, 0, head_dim),
            _load_q_chunk(q_base_ptr, 1, head_dim),
            _load_q_chunk(q_base_ptr, 2, head_dim),
            _load_q_chunk(q_base_ptr, 3, head_dim),
        )
        if head_dim == 256:
            q_warp_addr = aux_smem_addr + m_warp * 2048
            h0_off = gid * 32 + (gid >> 2) * 16 + tid4 * 4
            h1_off = gid * 32 + (1 ^ (gid >> 2)) * 16 + tid4 * 4
            for kp in gl.static_range(4):
                a0, a1, a2, a3 = _load_q_chunk(q_base_ptr, 4 + kp, 256)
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
            return q_scales, q_frags, q_ldm_addr
        return q_scales, q_frags, zero_i32


@gluon.jit
def _dot_q_chunk_with_center(qa0, qa1, qa2, qa3, kc_ptr, dot0, dot1):
    """Accumulate ``q_int8[row0/1, 32] . key_center[32]`` across one lane's 8 columns."""
    for b in gl.static_range(4):
        c_lo = gl.load(kc_ptr + b)
        c_hi = gl.load(kc_ptr + 16 + b)
        q0_lo = (qa0 >> (b * 8)).to(gl.int8).to(gl.float32)
        q1_lo = (qa1 >> (b * 8)).to(gl.int8).to(gl.float32)
        q0_hi = (qa2 >> (b * 8)).to(gl.int8).to(gl.float32)
        q1_hi = (qa3 >> (b * 8)).to(gl.int8).to(gl.float32)
        dot0 = gl.fma(q0_lo, c_lo, dot0)
        dot1 = gl.fma(q1_lo, c_lo, dot1)
        dot0 = gl.fma(q0_hi, c_hi, dot0)
        dot1 = gl.fma(q1_hi, c_hi, dot1)
    return dot0, dot1


@gluon.jit
def compute_chunk_k_bias(
    q_frags,
    q_ldm_addr,
    q_scales,
    key_center_base,
    chunk,
    tid4,
    zero_f32,
    head_dim: gl.constexpr,
    q_all_smem: gl.constexpr = False,
):
    """Compute per-chunk ``(Q_int8 * q_scale) @ key_center[chunk]`` in FP32 from Q fragments."""
    kc_base = key_center_base + chunk.to(gl.int64) * head_dim + (tid4 * 4).to(gl.int64)
    dot0 = zero_f32
    dot1 = zero_f32
    if q_all_smem:
        n_kp: gl.constexpr = head_dim // 32
        for kp in gl.static_range(n_kp):
            a0, a1, a2, a3 = ldmatrix_x4_shared(q_ldm_addr, kp * 512)
            dot0, dot1 = _dot_q_chunk_with_center(a0, a1, a2, a3, kc_base + kp * 32, dot0, dot1)
            sched_barrier()
    else:
        n_reg_kp: gl.constexpr = 2 if head_dim == 64 else 4
        for kp in gl.static_range(n_reg_kp):
            a0, a1, a2, a3 = q_frags[kp]
            dot0, dot1 = _dot_q_chunk_with_center(a0, a1, a2, a3, kc_base + kp * 32, dot0, dot1)
        if head_dim == 256:
            for kp in gl.static_range(4):
                a0, a1, a2, a3 = ldmatrix_x4_shared(q_ldm_addr, kp * 512)
                dot0, dot1 = _dot_q_chunk_with_center(
                    a0, a1, a2, a3, kc_base + (4 + kp) * 32, dot0, dot1
                )
    k_bias0 = quad_sum_f32(dot0) * q_scales[0]
    k_bias1 = quad_sum_f32(dot1) * q_scales[1]
    return k_bias0, k_bias1


@gluon.jit
def kv_ldm_offsets(lane, head_dim: gl.constexpr):
    """Return lane-specific byte offsets ``(k_off0, v_off)`` matching NVMMASharedLayout."""
    r_idx = lane & 7
    m_idx = lane >> 3
    v_off = r_idx * 64 + (((r_idx >> 1) & 3) ^ m_idx) * 16
    if head_dim == 64:
        return v_off, v_off
    k_off0 = r_idx * 128 + (r_idx ^ m_idx) * 16
    return k_off0, v_off


@gluon.jit
def _qk_subtile_32tok(
    q_frags,
    q_ldm_addr,
    k_base,
    k_off0,
    zero_i32,
    sub: gl.constexpr,
    head_dim: gl.constexpr,
    q_all_smem: gl.constexpr = False,
):
    """Compute 16x32 INT32 QK subtile (4 ``m16n8k32`` N-blocks) with bounded register pressure."""
    z4 = (zero_i32, zero_i32, zero_i32, zero_i32)
    qk0, qk1, qk2, qk3 = z4, z4, z4, z4
    if head_dim == 64:
        qa0, qa1, qa2, qa3 = q_frags[0]
        qb0, qb1, qb2, qb3 = q_frags[1]
        k_ldm0 = k_base + k_off0
        base: gl.constexpr = sub * 2048
        k0a, k0b, k0c, k0d = ldmatrix_x4_shared(k_ldm0, base + 0)
        k1a, k1b, k1c, k1d = ldmatrix_x4_shared(k_ldm0, base + 512)
        qk0 = mma_m16n8k32_s8s8(qa0, qa1, qa2, qa3, k0a, k0b, *qk0)
        qk0 = mma_m16n8k32_s8s8(qb0, qb1, qb2, qb3, k0c, k0d, *qk0)
        k2a, k2b, k2c, k2d = ldmatrix_x4_shared(k_ldm0, base + 1024)
        qk1 = mma_m16n8k32_s8s8(qa0, qa1, qa2, qa3, k1a, k1b, *qk1)
        qk1 = mma_m16n8k32_s8s8(qb0, qb1, qb2, qb3, k1c, k1d, *qk1)
        k3a, k3b, k3c, k3d = ldmatrix_x4_shared(k_ldm0, base + 1536)
        qk2 = mma_m16n8k32_s8s8(qa0, qa1, qa2, qa3, k2a, k2b, *qk2)
        qk2 = mma_m16n8k32_s8s8(qb0, qb1, qb2, qb3, k2c, k2d, *qk2)
        qk3 = mma_m16n8k32_s8s8(qa0, qa1, qa2, qa3, k3a, k3b, *qk3)
        qk3 = mma_m16n8k32_s8s8(qb0, qb1, qb2, qb3, k3c, k3d, *qk3)
        return qk0, qk1, qk2, qk3
    else:
        n_pairs: gl.constexpr = 4 if head_dim == 256 else 2
        sub_off: gl.constexpr = sub * 4096
        for p in gl.static_range(n_pairs):
            if q_all_smem:
                qa0, qa1, qa2, qa3 = ldmatrix_x4_shared(q_ldm_addr, (2 * p) * 512)
                qb0, qb1, qb2, qb3 = ldmatrix_x4_shared(q_ldm_addr, (2 * p + 1) * 512)
                k_addr = k_base + (k_off0 if ((p & 1) == 0) else (k_off0 ^ 64))
            elif p == 0:
                qa0, qa1, qa2, qa3 = q_frags[0]
                qb0, qb1, qb2, qb3 = q_frags[1]
                k_addr = k_base + k_off0
            elif p == 1:
                qa0, qa1, qa2, qa3 = q_frags[2]
                qb0, qb1, qb2, qb3 = q_frags[3]
                k_addr = k_base + (k_off0 ^ 64)
            elif p == 2:
                qa0, qa1, qa2, qa3 = ldmatrix_x4_shared(q_ldm_addr, 0)
                qb0, qb1, qb2, qb3 = ldmatrix_x4_shared(q_ldm_addr, 512)
                k_addr = k_base + k_off0
            else:
                qa0, qa1, qa2, qa3 = ldmatrix_x4_shared(q_ldm_addr, 1024)
                qb0, qb1, qb2, qb3 = ldmatrix_x4_shared(q_ldm_addr, 1536)
                k_addr = k_base + (k_off0 ^ 64)
            ka, kb, kc, kd = ldmatrix_x4_shared(k_addr, (8192 if p >= 2 else 0) + sub_off + 0)
            qk0 = mma_m16n8k32_s8s8(qa0, qa1, qa2, qa3, ka, kb, *qk0)
            qk0 = mma_m16n8k32_s8s8(qb0, qb1, qb2, qb3, kc, kd, *qk0)
            ka, kb, kc, kd = ldmatrix_x4_shared(k_addr, (8192 if p >= 2 else 0) + sub_off + 1024)
            qk1 = mma_m16n8k32_s8s8(qa0, qa1, qa2, qa3, ka, kb, *qk1)
            qk1 = mma_m16n8k32_s8s8(qb0, qb1, qb2, qb3, kc, kd, *qk1)
            ka, kb, kc, kd = ldmatrix_x4_shared(k_addr, (8192 if p >= 2 else 0) + sub_off + 2048)
            qk2 = mma_m16n8k32_s8s8(qa0, qa1, qa2, qa3, ka, kb, *qk2)
            qk2 = mma_m16n8k32_s8s8(qb0, qb1, qb2, qb3, kc, kd, *qk2)
            ka, kb, kc, kd = ldmatrix_x4_shared(k_addr, (8192 if p >= 2 else 0) + sub_off + 3072)
            qk3 = mma_m16n8k32_s8s8(qa0, qa1, qa2, qa3, ka, kb, *qk3)
            qk3 = mma_m16n8k32_s8s8(qb0, qb1, qb2, qb3, kc, kd, *qk3)
            sched_barrier()
        return qk0, qk1, qk2, qk3


@gluon.jit
def _scale_mask_shift_sg(
    qk,
    q_scale0,
    q_scale1,
    ks_rd,
    lg_rd,
    rel_lo0,
    rel_hi0,
    rel_lo1,
    rel_hi1,
    is_boundary,
    sub: gl.constexpr,
    sg: gl.constexpr,
    boundary_mode: gl.constexpr,
    has_left: gl.constexpr,
    safe_softmax: gl.constexpr,
):
    """Scale one 8-key subgroup, apply optional window/tail mask, and compute shifted max."""
    neg_inf: gl.constexpr = -float("inf")
    ks_e, ks_o = lds_v2_f32(ks_rd, sg * 32)
    lg_e, lg_o = lds_v2_f32(lg_rd, sg * 32)
    s0 = (qk[0].to(gl.float32) * q_scale0) * ks_e
    s1 = (qk[1].to(gl.float32) * q_scale0) * ks_o
    s2 = (qk[2].to(gl.float32) * q_scale1) * ks_e
    s3 = (qk[3].to(gl.float32) * q_scale1) * ks_o

    if boundary_mode != "none":
        tok_e: gl.constexpr = sub * 32 + sg * 8
        tok_o: gl.constexpr = tok_e + 1
        if boundary_mode == "always":
            if has_left:
                s0 = gl.where((tok_e >= rel_lo0) & (tok_e <= rel_hi0), s0, neg_inf)
                s1 = gl.where((tok_o >= rel_lo0) & (tok_o <= rel_hi0), s1, neg_inf)
                s2 = gl.where((tok_e >= rel_lo1) & (tok_e <= rel_hi1), s2, neg_inf)
                s3 = gl.where((tok_o >= rel_lo1) & (tok_o <= rel_hi1), s3, neg_inf)
            else:
                s0 = gl.where(tok_e <= rel_hi0, s0, neg_inf)
                s1 = gl.where(tok_o <= rel_hi0, s1, neg_inf)
                s2 = gl.where(tok_e <= rel_hi1, s2, neg_inf)
                s3 = gl.where(tok_o <= rel_hi1, s3, neg_inf)
        elif has_left:
            s0 = gl.where((~is_boundary) | ((tok_e >= rel_lo0) & (tok_e <= rel_hi0)), s0, neg_inf)
            s1 = gl.where((~is_boundary) | ((tok_o >= rel_lo0) & (tok_o <= rel_hi0)), s1, neg_inf)
            s2 = gl.where((~is_boundary) | ((tok_e >= rel_lo1) & (tok_e <= rel_hi1)), s2, neg_inf)
            s3 = gl.where((~is_boundary) | ((tok_o >= rel_lo1) & (tok_o <= rel_hi1)), s3, neg_inf)
        else:
            s0 = gl.where((~is_boundary) | (tok_e <= rel_hi0), s0, neg_inf)
            s1 = gl.where((~is_boundary) | (tok_o <= rel_hi0), s1, neg_inf)
            s2 = gl.where((~is_boundary) | (tok_e <= rel_hi1), s2, neg_inf)
            s3 = gl.where((~is_boundary) | (tok_o <= rel_hi1), s3, neg_inf)

    if safe_softmax and boundary_mode != "none":
        sh0 = gl.where(s0 != neg_inf, s0 + lg_e, neg_inf)
        sh1 = gl.where(s1 != neg_inf, s1 + lg_o, neg_inf)
        sh2 = gl.where(s2 != neg_inf, s2 + lg_e, neg_inf)
        sh3 = gl.where(s3 != neg_inf, s3 + lg_o, neg_inf)
    else:
        sh0 = s0 + lg_e
        sh1 = s1 + lg_o
        sh2 = s2 + lg_e
        sh3 = s3 + lg_o
    m0 = _max2(sh0, sh1, safe_softmax)
    m1 = _max2(sh2, sh3, safe_softmax)
    return (s0, s1, s2, s3), m0, m1


@gluon.jit
def _scale_mask_subtile(
    qk0,
    qk1,
    qk2,
    qk3,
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
    boundary_mode: gl.constexpr,
    has_left: gl.constexpr,
    safe_softmax: gl.constexpr,
):
    """Scale, mask, and shift-reduce one 32-token QK subtile."""
    if boundary_mode != "none":
        rel_lo0 = (k_lo0 - tile_k) if has_left else k_lo0
        rel_hi0 = k_hi0 - tile_k
        rel_lo1 = (k_lo1 - tile_k) if has_left else k_lo1
        rel_hi1 = k_hi1 - tile_k
    else:
        rel_lo0, rel_hi0, rel_lo1, rel_hi1 = k_lo0, k_hi0, k_lo1, k_hi1
    ks_rd = meta_addr + (META_KS_OFF + sub * 128) + tid4 * 8
    lg_rd = meta_addr + (META_LOG_OFF + sub * 128) + tid4 * 8
    q_s0, q_s1 = q_scales
    s0, m00, m10 = _scale_mask_shift_sg(
        qk0, q_s0, q_s1, ks_rd, lg_rd, rel_lo0, rel_hi0, rel_lo1, rel_hi1,
        is_boundary, sub, 0, boundary_mode, has_left, safe_softmax,
    )  # fmt: skip
    s1, m01, m11 = _scale_mask_shift_sg(
        qk1, q_s0, q_s1, ks_rd, lg_rd, rel_lo0, rel_hi0, rel_lo1, rel_hi1,
        is_boundary, sub, 1, boundary_mode, has_left, safe_softmax,
    )  # fmt: skip
    s2, m02, m12 = _scale_mask_shift_sg(
        qk2, q_s0, q_s1, ks_rd, lg_rd, rel_lo0, rel_hi0, rel_lo1, rel_hi1,
        is_boundary, sub, 2, boundary_mode, has_left, safe_softmax,
    )  # fmt: skip
    s3, m03, m13 = _scale_mask_shift_sg(
        qk3, q_s0, q_s1, ks_rd, lg_rd, rel_lo0, rel_hi0, rel_lo1, rel_hi1,
        is_boundary, sub, 3, boundary_mode, has_left, safe_softmax,
    )  # fmt: skip
    m0 = _max2(_max2(m00, m01, safe_softmax), _max2(m02, m03, safe_softmax), safe_softmax)
    m1 = _max2(_max2(m10, m11, safe_softmax), _max2(m12, m13, safe_softmax), safe_softmax)
    return s0, s1, s2, s3, m0, m1


@gluon.jit
def _exp_pack_4(
    s0,
    s1,
    s2,
    s3,
    neg_m,
    has_block,
    m0,
    m1,
    m2,
    m3,
    lg0,
    lg1,
    lg2,
    lg3,
    safe_softmax: gl.constexpr,
):
    """Exponentiate 4 scores, accumulate row sum, and pack UINT8 probabilities."""
    if safe_softmax:
        neg_inf: gl.constexpr = -float("inf")
        e0 = s0 + neg_m
        e1 = s1 + neg_m
        e2 = s2 + neg_m
        e3 = s3 + neg_m
        c0 = gl.minimum(-lg0, 100.0)
        c1 = gl.minimum(-lg1, 100.0)
        c2 = gl.minimum(-lg2, 100.0)
        c3 = gl.minimum(-lg3, 100.0)
        e0 = gl.where(has_block, gl.where(e0 > c0, c0, e0), neg_inf)
        e1 = gl.where(has_block, gl.where(e1 > c1, c1, e1), neg_inf)
        e2 = gl.where(has_block, gl.where(e2 > c2, c2, e2), neg_inf)
        e3 = gl.where(has_block, gl.where(e3 > c3, c3, e3), neg_inf)
        p0, p1, p2, p3 = gl.exp2(e0), gl.exp2(e1), gl.exp2(e2), gl.exp2(e3)
    else:
        p0 = gl.exp2(s0 + neg_m)
        p1 = gl.exp2(s1 + neg_m)
        p2 = gl.exp2(s2 + neg_m)
        p3 = gl.exp2(s3 + neg_m)
    s_sum = (p0 + p1) + (p2 + p3)
    packed = pack_4f32_to_u8x4_rni(p0 * m0, p1 * m1, p2 * m2, p3 * m3)
    return packed, s_sum


@gluon.jit
def _pack_subtile_32tok(
    s0,
    s1,
    s2,
    s3,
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
    m0e, m0o = lds_v2_f32(mult_rd, 0)
    m1e, m1o = lds_v2_f32(mult_rd, 32)
    if safe_softmax:
        l0e, l0o = lds_v2_f32(lg_rd, 0)
        l1e, l1o = lds_v2_f32(lg_rd, 32)
    else:
        l0e, l0o, l1e, l1o = m0e, m0o, m1e, m1o
    p0, sum0a = _exp_pack_4(
        s0[0], s0[1], s1[0], s1[1], neg_m0, has_b0, m0e, m0o, m1e, m1o,
        l0e, l0o, l1e, l1o, safe_softmax,
    )  # fmt: skip
    p1, sum1a = _exp_pack_4(
        s0[2], s0[3], s1[2], s1[3], neg_m1, has_b1, m0e, m0o, m1e, m1o,
        l0e, l0o, l1e, l1o, safe_softmax,
    )  # fmt: skip
    p0 = swizzle_p_u8x4_linear(p0, sel_p, quad_src)
    p1 = swizzle_p_u8x4_linear(p1, sel_p, quad_src)
    sched_barrier()

    m2e, m2o = lds_v2_f32(mult_rd, 64)
    m3e, m3o = lds_v2_f32(mult_rd, 96)
    if safe_softmax:
        l2e, l2o = lds_v2_f32(lg_rd, 64)
        l3e, l3o = lds_v2_f32(lg_rd, 96)
    else:
        l2e, l2o, l3e, l3o = m2e, m2o, m3e, m3o
    p2, sum0b = _exp_pack_4(
        s2[0], s2[1], s3[0], s3[1], neg_m0, has_b0, m2e, m2o, m3e, m3o,
        l2e, l2o, l3e, l3o, safe_softmax,
    )  # fmt: skip
    p3, sum1b = _exp_pack_4(
        s2[2], s2[3], s3[2], s3[3], neg_m1, has_b1, m2e, m2o, m3e, m3o,
        l2e, l2o, l3e, l3o, safe_softmax,
    )  # fmt: skip
    p2 = swizzle_p_u8x4_linear(p2, sel_p, quad_src)
    p3 = swizzle_p_u8x4_linear(p3, sel_p, quad_src)
    return p0, p1, p2, p3, sum0a + sum0b, sum1a + sum1b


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

    if compact_regs:
        va0, va1, vb0, vb1 = ldmatrix_x4_shared(v_ldm, base + 0)
        pv0 = mma_m16n8k32_u8s8(
            p_a0, p_a1, p_a2, p_a3, va0, va1, zero_i32, zero_i32, zero_i32, zero_i32
        )
        pv0 = mma_m16n8k32_u8s8(p_b0, p_b1, p_b2, p_b3, vb0, vb1, *pv0)
        na0, na1, na2, na3 = acc4_update_inplace(
            acc_kp[0], acc_kp[1], acc_kp[2], acc_kp[3], *pv0, old_w0, old_w1, cur_w0, cur_w1
        )
        sched_barrier()

        va1, vb1, vc1, vd1 = ldmatrix_x4_shared(v_ldm, base + 512)
        pv1 = mma_m16n8k32_u8s8(
            p_a0, p_a1, p_a2, p_a3, va1, vb1, zero_i32, zero_i32, zero_i32, zero_i32
        )
        pv1 = mma_m16n8k32_u8s8(p_b0, p_b1, p_b2, p_b3, vc1, vd1, *pv1)
        nb0, nb1, nb2, nb3 = acc4_update_inplace(
            acc_kp[4], acc_kp[5], acc_kp[6], acc_kp[7], *pv1, old_w0, old_w1, cur_w0, cur_w1
        )
        sched_barrier()

        va2, vb2, vc2, vd2 = ldmatrix_x4_shared(v_ldm, base + 1024)
        pv2 = mma_m16n8k32_u8s8(
            p_a0, p_a1, p_a2, p_a3, va2, vb2, zero_i32, zero_i32, zero_i32, zero_i32
        )
        pv2 = mma_m16n8k32_u8s8(p_b0, p_b1, p_b2, p_b3, vc2, vd2, *pv2)
        nc0, nc1, nc2, nc3 = acc4_update_inplace(
            acc_kp[8], acc_kp[9], acc_kp[10], acc_kp[11], *pv2, old_w0, old_w1, cur_w0, cur_w1
        )
        sched_barrier()

        va3, vb3, vc3, vd3 = ldmatrix_x4_shared(v_ldm, base + 1536)
        pv3 = mma_m16n8k32_u8s8(
            p_a0, p_a1, p_a2, p_a3, va3, vb3, zero_i32, zero_i32, zero_i32, zero_i32
        )
        pv3 = mma_m16n8k32_u8s8(p_b0, p_b1, p_b2, p_b3, vc3, vd3, *pv3)
        nd0, nd1, nd2, nd3 = acc4_update_inplace(
            acc_kp[12], acc_kp[13], acc_kp[14], acc_kp[15], *pv3, old_w0, old_w1, cur_w0, cur_w1
        )
        sched_barrier()
        return (na0, na1, na2, na3, nb0, nb1, nb2, nb3, nc0, nc1, nc2, nc3, nd0, nd1, nd2, nd3)

    va0, va1, vb0, vb1 = ldmatrix_x4_shared(v_ldm, base + 0)
    vc0, vc1, vd0, vd1 = ldmatrix_x4_shared(v_ldm, base + 512)
    pv0 = mma_m16n8k32_u8s8(
        p_a0, p_a1, p_a2, p_a3, va0, va1, zero_i32, zero_i32, zero_i32, zero_i32
    )
    pv1 = mma_m16n8k32_u8s8(
        p_a0, p_a1, p_a2, p_a3, vc0, vc1, zero_i32, zero_i32, zero_i32, zero_i32
    )
    pv0 = mma_m16n8k32_u8s8(p_b0, p_b1, p_b2, p_b3, vb0, vb1, *pv0)
    pv1 = mma_m16n8k32_u8s8(p_b0, p_b1, p_b2, p_b3, vd0, vd1, *pv1)
    na0, na1, na2, na3 = acc4_update_inplace(
        acc_kp[0], acc_kp[1], acc_kp[2], acc_kp[3], *pv0, old_w0, old_w1, cur_w0, cur_w1
    )
    nb0, nb1, nb2, nb3 = acc4_update_inplace(
        acc_kp[4], acc_kp[5], acc_kp[6], acc_kp[7], *pv1, old_w0, old_w1, cur_w0, cur_w1
    )
    sched_barrier()

    va2, va3, vb2, vb3 = ldmatrix_x4_shared(v_ldm, base + 1024)
    vc2, vc3, vd2, vd3 = ldmatrix_x4_shared(v_ldm, base + 1536)
    pv2 = mma_m16n8k32_u8s8(
        p_a0, p_a1, p_a2, p_a3, va2, va3, zero_i32, zero_i32, zero_i32, zero_i32
    )
    pv3 = mma_m16n8k32_u8s8(
        p_a0, p_a1, p_a2, p_a3, vc2, vc3, zero_i32, zero_i32, zero_i32, zero_i32
    )
    pv2 = mma_m16n8k32_u8s8(p_b0, p_b1, p_b2, p_b3, vb2, vb3, *pv2)
    pv3 = mma_m16n8k32_u8s8(p_b0, p_b1, p_b2, p_b3, vd2, vd3, *pv3)
    nc0, nc1, nc2, nc3 = acc4_update_inplace(
        acc_kp[8], acc_kp[9], acc_kp[10], acc_kp[11], *pv2, old_w0, old_w1, cur_w0, cur_w1
    )
    nd0, nd1, nd2, nd3 = acc4_update_inplace(
        acc_kp[12], acc_kp[13], acc_kp[14], acc_kp[15], *pv3, old_w0, old_w1, cur_w0, cur_w1
    )
    sched_barrier()
    return (na0, na1, na2, na3, nb0, nb1, nb2, nb3, nc0, nc1, nc2, nc3, nd0, nd1, nd2, nd3)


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
    accs_hi,
    head_dim: gl.constexpr,
    boundary_mode: gl.constexpr,
    has_left: gl.constexpr,
    safe_softmax: gl.constexpr,
    q_all_smem: gl.constexpr = False,
):
    """Run QK MMA, shifted-scale online softmax + UINT8 packing, and in-place PV for 1 K64 tile."""
    chain_pv: gl.constexpr = head_dim >= 128
    compact_pv: gl.constexpr = head_dim == 256
    run_max0, run_max1, run_bias0, run_bias1, denom0, denom1, cdenom0, cdenom1 = sm_state
    tile_k = tile * 64

    qk0, qk1, qk2, qk3 = _qk_subtile_32tok(
        q_frags, q_ldm_addr, k_base, k_off0, zero_i32, 0, head_dim, q_all_smem
    )
    s0, s1, s2, s3, m_a0, m_a1 = _scale_mask_subtile(
        qk0, qk1, qk2, qk3, q_scales, meta_addr, tid4,
        k_lo0, k_hi0, k_lo1, k_hi1, tile_k, is_boundary,
        0, boundary_mode, has_left, safe_softmax,
    )  # fmt: skip
    sched_barrier()
    qk4, qk5, qk6, qk7 = _qk_subtile_32tok(
        q_frags, q_ldm_addr, k_base, k_off0, zero_i32, 1, head_dim, q_all_smem
    )
    s4, s5, s6, s7, m_b0, m_b1 = _scale_mask_subtile(
        qk4, qk5, qk6, qk7, q_scales, meta_addr, tid4,
        k_lo0, k_hi0, k_lo1, k_hi1, tile_k, is_boundary,
        1, boundary_mode, has_left, safe_softmax,
    )  # fmt: skip
    sched_barrier()

    m_loc0 = _max2(m_a0, m_b0, safe_softmax)
    m_loc1 = _max2(m_a1, m_b1, safe_softmax)
    if safe_softmax:
        block_max0 = quad_max_propagate_nan_f32(m_loc0)
        block_max1 = quad_max_propagate_nan_f32(m_loc1)
        tb0 = (
            gl.where(block_max0 != -float("inf"), k_bias0, 0.0)
            if (boundary_mode != "none")
            else k_bias0
        )
        tb1 = (
            gl.where(block_max1 != -float("inf"), k_bias1, 0.0)
            if (boundary_mode != "none")
            else k_bias1
        )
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
        neg_m0 = gl.where(has_b0, -block_max0, 0.0) if (boundary_mode != "none") else -block_max0
        neg_m1 = gl.where(has_b1, -block_max1, 0.0) if (boundary_mode != "none") else -block_max1

    sel_p = gl.where((tid4 & 1) == 0, 0x5410, 0x3276).to(gl.uint32)
    quad_src = ((tid4 & 1) << 1) | (tid4 >> 1)
    pa0, pa1, pa2, pa3, sum0a, sum1a = _pack_subtile_32tok(
        s0, s1, s2, s3, neg_m0, neg_m1, has_b0, has_b1,
        meta_addr, tid4, sel_p, quad_src, 0, safe_softmax,
    )  # fmt: skip
    sched_barrier()
    pb0, pb1, pb2, pb3, sum0b, sum1b = _pack_subtile_32tok(
        s4, s5, s6, s7, neg_m0, neg_m1, has_b0, has_b1,
        meta_addr, tid4, sel_p, quad_src, 1, safe_softmax,
    )  # fmt: skip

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
    v_ldm = v_base + v_off
    pv0 = (v_ldm ^ (softmax_done & zero_mask)) if chain_pv else v_ldm
    acc0 = _pv_kpair_32ch(
        accs[0], p_frags, pv0, old_w0, old_w1, cur_w0, cur_w1, zero_i32, 0, compact_pv
    )
    pv1 = _chain_pv_addr(pv0, acc0, zero_mask) if chain_pv else pv0
    acc1 = _pv_kpair_32ch(
        accs[1], p_frags, pv1, old_w0, old_w1, cur_w0, cur_w1, zero_i32, 1, compact_pv
    )
    if head_dim >= 128:
        pv2 = _chain_pv_addr(pv1, acc1, zero_mask)
        acc2 = _pv_kpair_32ch(
            accs[2], p_frags, pv2, old_w0, old_w1, cur_w0, cur_w1, zero_i32, 2, compact_pv
        )
        pv3 = _chain_pv_addr(pv2, acc2, zero_mask)
        acc3 = _pv_kpair_32ch(
            accs[3], p_frags, pv3, old_w0, old_w1, cur_w0, cur_w1, zero_i32, 3, compact_pv
        )
        new_accs = (acc0, acc1, acc2, acc3)
        pv4 = _chain_pv_addr(pv3, acc3, zero_mask)
    else:
        new_accs = (acc0, acc1)
        pv4 = pv1
    if head_dim == 256:
        ah0 = _pv_kpair_32ch(
            accs_hi[0], p_frags, pv4, old_w0, old_w1, cur_w0, cur_w1, zero_i32, 4, compact_pv
        )
        pv5 = _chain_pv_addr(pv4, ah0, zero_mask)
        ah1 = _pv_kpair_32ch(
            accs_hi[1], p_frags, pv5, old_w0, old_w1, cur_w0, cur_w1, zero_i32, 5, compact_pv
        )
        pv6 = _chain_pv_addr(pv5, ah1, zero_mask)
        ah2 = _pv_kpair_32ch(
            accs_hi[2], p_frags, pv6, old_w0, old_w1, cur_w0, cur_w1, zero_i32, 6, compact_pv
        )
        pv7 = _chain_pv_addr(pv6, ah2, zero_mask)
        ah3 = _pv_kpair_32ch(
            accs_hi[3], p_frags, pv7, old_w0, old_w1, cur_w0, cur_w1, zero_i32, 7, compact_pv
        )
        new_accs_hi = (ah0, ah1, ah2, ah3)
    else:
        new_accs_hi = accs_hi

    new_sm = (next_max0, next_max1, next_bias0, next_bias1, denom0, denom1, cdenom0, cdenom1)
    return new_sm, new_accs, new_accs_hi


@gluon.jit
def _fold_value_mean_32ch(acc_kp, vm_ptr, w0, w1, kp: gl.constexpr):
    """Fold one 32-channel slice of per-chunk ``value_mean`` in-place into 16 FP32 accumulators."""
    base: gl.constexpr = kp * 32
    vm0e, vm0o = gl.load(vm_ptr + base + 0), gl.load(vm_ptr + base + 1)
    a0, a1, a2, a3 = acc4_fma_inplace(
        acc_kp[0], acc_kp[1], acc_kp[2], acc_kp[3], vm0e, vm0o, w0, w1
    )
    vm1e, vm1o = gl.load(vm_ptr + base + 8), gl.load(vm_ptr + base + 9)
    a4, a5, a6, a7 = acc4_fma_inplace(
        acc_kp[4], acc_kp[5], acc_kp[6], acc_kp[7], vm1e, vm1o, w0, w1
    )
    vm2e, vm2o = gl.load(vm_ptr + base + 16), gl.load(vm_ptr + base + 17)
    a8, a9, a10, a11 = acc4_fma_inplace(
        acc_kp[8], acc_kp[9], acc_kp[10], acc_kp[11], vm2e, vm2o, w0, w1
    )
    vm3e, vm3o = gl.load(vm_ptr + base + 24), gl.load(vm_ptr + base + 25)
    a12, a13, a14, a15 = acc4_fma_inplace(
        acc_kp[12], acc_kp[13], acc_kp[14], acc_kp[15], vm3e, vm3o, w0, w1
    )
    sched_barrier()
    return (a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15)


@gluon.jit
def fold_value_mean_chunk(
    accs,
    accs_hi,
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
    a0 = _fold_value_mean_32ch(accs[0], vm_ptr, w0, w1, 0)
    a1 = _fold_value_mean_32ch(accs[1], vm_ptr, w0, w1, 1)
    if head_dim >= 128:
        a2 = _fold_value_mean_32ch(accs[2], vm_ptr, w0, w1, 2)
        a3 = _fold_value_mean_32ch(accs[3], vm_ptr, w0, w1, 3)
        new_accs = (a0, a1, a2, a3)
    else:
        new_accs = (a0, a1)
    if head_dim == 256:
        h0 = _fold_value_mean_32ch(accs_hi[0], vm_ptr, w0, w1, 4)
        h1 = _fold_value_mean_32ch(accs_hi[1], vm_ptr, w0, w1, 5)
        h2 = _fold_value_mean_32ch(accs_hi[2], vm_ptr, w0, w1, 6)
        h3 = _fold_value_mean_32ch(accs_hi[3], vm_ptr, w0, w1, 7)
        new_accs_hi = (h0, h1, h2, h3)
    else:
        new_accs_hi = accs_hi
    return new_accs, new_accs_hi


@gluon.jit
def compute_cta_tile_range(
    query_block,
    global_query_start,
    query_rows,
    key_length,
    window_left,
    window_right,
    block_m: gl.constexpr,
    window_mode: gl.constexpr,
):
    """Compute scalar K64 tile bounds ``(first_tile, tile_count, full_tile_end, b_lo, b_hi)``."""
    is_causal: gl.constexpr = window_mode == "causal"
    is_windowed: gl.constexpr = window_mode == "windowed"
    first_tile = gl.zeros((), dtype=gl.int32)
    tile_count = gl.cdiv(key_length, 64).to(gl.int32)
    full_tile_end = (key_length // 64).to(gl.int32)
    boundary_lo = gl.zeros((), dtype=gl.int32)
    boundary_hi = tile_count
    key_len_i64 = key_length.to(gl.int64)
    global_row_start = global_query_start.to(gl.int64) + query_block.to(gl.int64) * block_m

    if is_causal:
        first_causal_tile = (gl.maximum(global_row_start, 0) // 64).to(gl.int32)
        causal_end = gl.maximum(global_row_start + block_m, 0)
        tile_count = gl.minimum(tile_count, gl.cdiv(causal_end, 64).to(gl.int32))
        full_tile_end = gl.minimum(full_tile_end, first_causal_tile)
        boundary_hi = full_tile_end
    elif is_windowed:
        eff_wl = gl.minimum(
            window_left.to(gl.int64),
            gl.maximum(0, global_query_start.to(gl.int64) + query_rows.to(gl.int64)),
        )
        eff_wr = gl.minimum(window_right.to(gl.int64), key_len_i64 + query_rows.to(gl.int64))
        global_row_end = (
            gl.minimum(
                global_row_start + block_m,
                global_query_start.to(gl.int64) + query_rows.to(gl.int64),
            )
            - 1
        )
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
    return first_tile, tile_count, full_tile_end, boundary_lo, boundary_hi


@gluon.jit
def compute_lane_window_bounds(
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
    """Compute per-lane ``(k_lo0, k_hi0, k_lo1, k_hi1)`` with ``-tid4 * 2`` folded in."""
    is_causal: gl.constexpr = window_mode == "causal"
    is_windowed: gl.constexpr = window_mode == "windowed"
    lane_tok = tid4 * 2
    key_len_i64 = key_length.to(gl.int64)
    k_lo0 = zero_i32 - lane_tok
    k_lo1 = k_lo0
    k_hi0 = (zero_i32 + (key_length - 1)) - lane_tok
    k_hi1 = k_hi0

    if is_causal:
        global_row0 = (
            global_query_start.to(gl.int64)
            + query_block.to(gl.int64) * block_m
            + (m_warp * 16 + gid).to(gl.int64)
        )
        k_hi0 = gl.minimum(key_len_i64 - 1, global_row0).to(gl.int32) - lane_tok
        k_hi1 = gl.minimum(key_len_i64 - 1, global_row0 + 8).to(gl.int32) - lane_tok
    elif is_windowed:
        global_row0 = (
            global_query_start.to(gl.int64)
            + query_block.to(gl.int64) * block_m
            + (m_warp * 16 + gid).to(gl.int64)
        )
        eff_wl = gl.minimum(
            window_left.to(gl.int64),
            gl.maximum(0, global_query_start.to(gl.int64) + query_rows.to(gl.int64)),
        )
        eff_wr = gl.minimum(window_right.to(gl.int64), key_len_i64 + query_rows.to(gl.int64))
        if window_left >= 0:
            k_lo0 = (
                gl.minimum(key_len_i64, gl.maximum(0, global_row0 - eff_wl)).to(gl.int32) - lane_tok
            )
            k_lo1 = (
                gl.minimum(key_len_i64, gl.maximum(0, global_row0 + 8 - eff_wl)).to(gl.int32)
                - lane_tok
            )
        if window_right >= 0:
            k_hi0 = gl.minimum(key_len_i64 - 1, global_row0 + eff_wr).to(gl.int32) - lane_tok
            k_hi1 = gl.minimum(key_len_i64 - 1, global_row0 + 8 + eff_wr).to(gl.int32) - lane_tok
    return k_lo0, k_hi0, k_lo1, k_hi1


@gluon.jit
def _store_acc_32ch(
    out_row0,
    out_row1,
    acc_kp,
    sc0,
    sc1,
    row0_ok,
    row1_ok,
    tid4,
    kp: gl.constexpr,
    aligned_output: gl.constexpr,
):
    """Scale, convert, and store 32 output channels (2 rows x 4 N8 groups) per lane."""
    out_dtype: gl.constexpr = out_row0.dtype.element_ty
    is_bf16: gl.constexpr = out_dtype == gl.bfloat16
    col_off = (tid4 * 2).to(gl.int64)
    for n8 in gl.static_range(4):
        v0 = acc_kp[n8 * 4 + 0] * sc0
        v1 = acc_kp[n8 * 4 + 1] * sc0
        v2 = acc_kp[n8 * 4 + 2] * sc1
        v3 = acc_kp[n8 * 4 + 3] * sc1
        if aligned_output:
            p0 = pack_2f32_to_bf16x2(v0, v1) if is_bf16 else pack_2f32_to_f16x2(v0, v1)
            p1 = pack_2f32_to_bf16x2(v2, v3) if is_bf16 else pack_2f32_to_f16x2(v2, v3)
            stg_b32_if(out_row0 + (kp * 32 + n8 * 8) + col_off, p0, row0_ok)
            stg_b32_if(out_row1 + (kp * 32 + n8 * 8) + col_off, p1, row1_ok)
        else:
            gl.store(out_row0 + (kp * 32 + n8 * 8) + col_off + 0, v0.to(out_dtype), mask=row0_ok)
            gl.store(out_row0 + (kp * 32 + n8 * 8) + col_off + 1, v1.to(out_dtype), mask=row0_ok)
            gl.store(out_row1 + (kp * 32 + n8 * 8) + col_off + 0, v2.to(out_dtype), mask=row1_ok)
            gl.store(out_row1 + (kp * 32 + n8 * 8) + col_off + 1, v3.to(out_dtype), mask=row1_ok)


@gluon.jit
def store_epilogue(
    output_ptr,
    lse_ptr,
    sinks_ptr,
    accs,
    accs_hi,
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
            stg_f32_if(lse_bh + row0 * stride_lm, lse0, is_rep & row0_ok)
            stg_f32_if(lse_bh + row1 * stride_lm, lse1, is_rep & row1_ok)
    else:
        sc0 = 1.0 / (gl.maximum(denom0, 1e-30) * 255.0)
        sc1 = 1.0 / (gl.maximum(denom1, 1e-30) * 255.0)

    out_bh = output_ptr + batch.to(gl.int64) * stride_ob + head.to(gl.int64) * stride_oh
    out_r0 = out_bh + row0 * stride_om
    out_r1 = out_bh + row1 * stride_om
    _store_acc_32ch(out_r0, out_r1, accs[0], sc0, sc1, row0_ok, row1_ok, tid4, 0, aligned_output)
    sched_barrier()
    _store_acc_32ch(out_r0, out_r1, accs[1], sc0, sc1, row0_ok, row1_ok, tid4, 1, aligned_output)
    sched_barrier()
    if head_dim >= 128:
        _store_acc_32ch(
            out_r0, out_r1, accs[2], sc0, sc1, row0_ok, row1_ok, tid4, 2, aligned_output
        )
        sched_barrier()
        _store_acc_32ch(
            out_r0, out_r1, accs[3], sc0, sc1, row0_ok, row1_ok, tid4, 3, aligned_output
        )
        sched_barrier()
    if head_dim == 256:
        _store_acc_32ch(
            out_r0, out_r1, accs_hi[0], sc0, sc1, row0_ok, row1_ok, tid4, 4, aligned_output
        )
        sched_barrier()
        _store_acc_32ch(
            out_r0, out_r1, accs_hi[1], sc0, sc1, row0_ok, row1_ok, tid4, 5, aligned_output
        )
        sched_barrier()
        _store_acc_32ch(
            out_r0, out_r1, accs_hi[2], sc0, sc1, row0_ok, row1_ok, tid4, 6, aligned_output
        )
        sched_barrier()
        _store_acc_32ch(
            out_r0, out_r1, accs_hi[3], sc0, sc1, row0_ok, row1_ok, tid4, 7, aligned_output
        )
