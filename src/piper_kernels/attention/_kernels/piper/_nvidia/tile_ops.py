"""Shared NVIDIA SM80+ direct-MMA Gluon tile primitives for dense and sparse Piper Attention.

Bank-conflict-free SMEM layouts: 64B swizzle for V and D=64 K; 128B swizzle for
D=128/256 K; 512 B per-stage metadata holding per-token ``key_scale`` and
``multiplier`` loaded asynchronously via ``cp.async.cg``.
"""

# Gluon device helpers use inline-PTX signatures and untyped Gluon tensor locals.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false
# pyright: reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false
# pyright: reportOperatorIssue=false

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from piper_kernels.attention._kernels.piper.kernels import (
    conservative_value_log_scale_bound,
    max_propagate_nan,
)

from .isa import (
    acc4_update_inplace,
    acc4_update_skipmul,
    cp_async_cg_16,
    cp_async_cg_16_if,
    ldg_ca_u32,
    ldmatrix_x4_shared,
    lds_v2_f32,
    mma_m16n8k32_s8s8,
    mma_m16n8k32_u8s8,
    pack_4f32_to_u8x4_rni,
    sched_barrier,
    sts_u32,
    swizzle_p_u8x4_linear,
    warp_sync,
)

# Per-stage metadata SMEM offsets (bytes) within a 512-byte metadata slot.
META_KS_OFF = gl.constexpr(0)
META_MULT_OFF = gl.constexpr(256)
META_STAGE_BYTES = gl.constexpr(512)
ID_SHARED = gl.constexpr(gl.SwizzledSharedLayout(1, 1, 1, [0]))

_GL_MIN_MULT = gl.constexpr(255.0 * 1e-7)


@gluon.jit
def max2(a, b, safe_softmax: gl.constexpr):
    """Elementwise max with optional deterministic NaN propagation."""
    if safe_softmax:
        return max_propagate_nan(a, b)
    return gl.maximum(a, b)


@gluon.jit
def log2_v_scale(mult):
    """Conservative upper bound on ``log2(mult / 255)`` via IEEE-754 bit math (zero SFU)."""
    return conservative_value_log_scale_bound(gl.maximum(mult, _GL_MIN_MULT))


@gluon.jit
def cp_async_k_tile(
    key_ptr,
    key_scale_ptr,
    kv_tok_base,
    k_slot_addr,
    ks_slot_addr,
    tile,
    tid,
    zero_mask,
    threads: gl.constexpr,
    head_dim: gl.constexpr,
):
    """Issue 16B ``cp.async.cg`` for one K64 tile and its 64 FP32 ``key_scale`` entries."""
    tid_c = tid ^ (tile & zero_mask)
    tile64 = tile.to(gl.int64)
    k_tile_ptr = key_ptr + (kv_tok_base + tile64 * 64) * head_dim
    if head_dim == 64:
        for s in gl.static_range(256 // threads):
            idx = s * threads + tid_c
            row = idx >> 2
            c = idx & 3
            cp_async_cg_16(
                k_slot_addr + row * 64 + (c ^ ((row >> 1) & 3)) * 16,
                k_tile_ptr + (idx * 16).to(gl.int64),
            )
    else:
        for s in gl.static_range(512 // threads):
            idx = s * threads + tid_c
            row = idx >> 3
            c = idx & 7
            sw_off = row * 128 + (c ^ (row & 7)) * 16
            g_off = (row * head_dim + c * 16).to(gl.int64)
            cp_async_cg_16(k_slot_addr + sw_off, k_tile_ptr + g_off)
            if head_dim == 256:
                cp_async_cg_16(k_slot_addr + 8192 + sw_off, k_tile_ptr + g_off + 128)
    vec_idx = tid_c & 15
    tok = kv_tok_base + tile64 * 64 + (vec_idx * 4).to(gl.int64)
    cp_async_cg_16_if(ks_slot_addr + vec_idx * 16, key_scale_ptr + tok, tid_c < 16)


@gluon.jit
def cp_async_v_tile(
    value_ptr,
    kv_tok_base,
    v_slot_addr,
    tile,
    tid,
    zero_mask,
    threads: gl.constexpr,
    head_dim: gl.constexpr,
):
    """Issue 16B ``cp.async.cg`` for one 5-D tile-packed ``[D, 64]`` V tile (64B swizzle)."""
    tid_c = tid ^ (tile & zero_mask)
    tile64 = tile.to(gl.int64)
    v_tile_ptr = value_ptr + (kv_tok_base + tile64 * 64) * head_dim
    for s in gl.static_range((head_dim * 4) // threads):
        idx = s * threads + tid_c
        d = idx >> 2
        c = idx & 3
        cp_async_cg_16(
            v_slot_addr + d * 64 + (c ^ ((d >> 1) & 3)) * 16,
            v_tile_ptr + (idx * 16).to(gl.int64),
        )


@gluon.jit
def cp_async_kv_tile(
    key_ptr,
    value_ptr,
    key_scale_ptr,
    multiplier_ptr,
    kv_batch_head,
    key_storage,
    k_slot_addr,
    v_slot_addr,
    meta_slot_addr,
    tile,
    tid,
    zero_mask,
    threads: gl.constexpr,
    head_dim: gl.constexpr,
):
    """Issue 16B ``cp.async.cg`` for K, tile-packed V, and per-token K/V scale metadata."""
    # Anchor tid to tile so LLVM LICM cannot hoist swizzled copy offsets across QK/Softmax/PV.
    tid_c = tid ^ (tile & zero_mask)
    kv_tok_base = kv_batch_head * key_storage.to(gl.int64)
    tile64 = tile.to(gl.int64)
    k_tile_ptr = key_ptr + (kv_tok_base + tile64 * 64) * head_dim
    v_tile_ptr = value_ptr + (kv_tok_base + tile64 * 64) * head_dim

    # K copy: 64B swizzle for D=64, 128B swizzle for D=128 and each half of D=256.
    if head_dim == 64:
        for s in range(256 // threads):
            idx = s * threads + tid_c
            row = idx >> 2
            c = idx & 3
            cp_async_cg_16(
                k_slot_addr + row * 64 + (c ^ ((row >> 1) & 3)) * 16,
                k_tile_ptr + (idx * 16).to(gl.int64),
            )
    else:
        for s in range(512 // threads):
            idx = s * threads + tid_c
            row = idx >> 3
            c = idx & 7
            sw_off = row * 128 + (c ^ (row & 7)) * 16
            g_off = (row * head_dim + c * 16).to(gl.int64)
            cp_async_cg_16(k_slot_addr + sw_off, k_tile_ptr + g_off)
            if head_dim == 256:
                cp_async_cg_16(k_slot_addr + 8192 + sw_off, k_tile_ptr + g_off + 128)

    # V copy: 5-D tile-packed [D, 64] -> 64B swizzle for all head dimensions.
    for s in range((head_dim * 4) // threads):
        idx = s * threads + tid_c
        d = idx >> 2
        c = idx & 3
        cp_async_cg_16(
            v_slot_addr + d * 64 + (c ^ ((d >> 1) & 3)) * 16,
            v_tile_ptr + (idx * 16).to(gl.int64),
        )

    # Async copy 64 FP32 key_scales (lanes 0..15) and 64 FP32 multipliers (lanes 16..31).
    lane32 = tid_c & 31
    is_mult = lane32 >= 16
    vec_idx = lane32 & 15
    tok_base = kv_tok_base + tile64 * 64 + (vec_idx * 4).to(gl.int64)
    g_meta = gl.where(is_mult, multiplier_ptr + tok_base, key_scale_ptr + tok_base)
    s_meta = meta_slot_addr + gl.where(is_mult, META_MULT_OFF, META_KS_OFF) + vec_idx * 16
    cp_async_cg_16_if(s_meta, g_meta, tid_c < 32)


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
    hybrid_d256: gl.constexpr = False,
):
    """Load per-row Q scales and INT8 Q fragments (regs for D<=128; SMEM or hybrid for D=256)."""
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
    if head_dim == 256 and hybrid_d256:
        # Hybrid D=256: keep D0..127 in 16 registers and stage D128..255 in 2 KB/warp
        # 16B-XOR-swizzled SMEM (8 KB for BM=64 -> fits 2 CTAs/SM with zero spills).
        q_frags = ()
        for kp in gl.static_range(4):
            q_frags += (_load_q_chunk(q_base_ptr, kp, 256),)
        q_warp_addr = aux_smem_addr + m_warp * 2048
        h0_off = gid * 32 + (gid >> 2) * 16 + tid4 * 4
        h1_off = gid * 32 + (1 ^ (gid >> 2)) * 16 + tid4 * 4
        for ch in gl.static_range(4):
            a0, a1, a2, a3 = _load_q_chunk(q_base_ptr, 4 + ch, 256)
            sts_u32(q_warp_addr + h0_off, a0, ch * 512 + 0)
            sts_u32(q_warp_addr + h0_off, a1, ch * 512 + 256)
            sts_u32(q_warp_addr + h1_off, a2, ch * 512 + 0)
            sts_u32(q_warp_addr + h1_off, a3, ch * 512 + 256)
        warp_sync()
        m_idx = lane >> 3
        r_idx = lane & 7
        q_ldm_addr = (
            q_warp_addr + ((m_idx & 1) * 8 + r_idx) * 32 + ((m_idx >> 1) ^ (r_idx >> 2)) * 16
        )
        return q_scales, q_frags, q_ldm_addr
    elif head_dim == 256:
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
def qk_subtile_32tok(
    q_frags,
    q_ldm_addr,
    k_base,
    k_off0,
    zero_i32,
    sub: gl.constexpr,
    head_dim: gl.constexpr,
    hybrid_d256: gl.constexpr = False,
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
            if head_dim == 256 and hybrid_d256 and p >= 2:
                qa0, qa1, qa2, qa3 = ldmatrix_x4_shared(q_ldm_addr, (2 * (p - 2)) * 512)
                qb0, qb1, qb2, qb3 = ldmatrix_x4_shared(q_ldm_addr, (2 * (p - 2) + 1) * 512)
            elif head_dim == 256 and not hybrid_d256:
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
def scale_mask_subtile(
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
    boundary_mode: gl.constexpr,
    has_left: gl.constexpr,
    safe_softmax: gl.constexpr,
    fused_q_scale: gl.constexpr,
    ks_off: gl.constexpr = META_KS_OFF,
    lg_off: gl.constexpr = META_MULT_OFF,
    precomputed_lg: gl.constexpr = False,
):
    """Scale, optionally mask, and shift-reduce one 32-token QK subtile."""
    neg_inf: gl.constexpr = -float("inf")
    rel_lo0 = (k_lo0 - tile_k) if (boundary_mode != "none" and has_left) else k_lo0
    rel_hi0 = (k_hi0 - tile_k) if boundary_mode != "none" else k_hi0
    rel_lo1 = (k_lo1 - tile_k) if (boundary_mode != "none" and has_left) else k_lo1
    rel_hi1 = (k_hi1 - tile_k) if boundary_mode != "none" else k_hi1
    ks_rd = meta_addr + (ks_off + sub * 128) + tid4 * 8
    lg_rd = meta_addr + (lg_off + sub * 128) + tid4 * 8
    q_s0, q_s1 = q_scales

    scores = ()
    m0s = ()
    m1s = ()
    for sg in gl.static_range(4):
        qk = qks[sg]
        ks_e, ks_o = lds_v2_f32(ks_rd, sg * 32)
        if precomputed_lg:
            lg_e, lg_o = lds_v2_f32(lg_rd, sg * 32)
        else:
            m_e, m_o = lds_v2_f32(lg_rd, sg * 32)
            lg_e, lg_o = log2_v_scale(m_e), log2_v_scale(m_o)
        if fused_q_scale:
            s0 = qk[0].to(gl.float32) * ks_e
            s1 = qk[1].to(gl.float32) * ks_o
            s2 = qk[2].to(gl.float32) * ks_e
            s3 = qk[3].to(gl.float32) * ks_o
            sh0 = gl.fma(s0, q_s0, lg_e)
            sh1 = gl.fma(s1, q_s0, lg_o)
            sh2 = gl.fma(s2, q_s1, lg_e)
            sh3 = gl.fma(s3, q_s1, lg_o)
        else:
            s0 = (qk[0].to(gl.float32) * q_s0) * ks_e
            s1 = (qk[1].to(gl.float32) * q_s0) * ks_o
            s2 = (qk[2].to(gl.float32) * q_s1) * ks_e
            s3 = (qk[3].to(gl.float32) * q_s1) * ks_o
            if boundary_mode != "none":
                tok_e = sub * 32 + sg * 8
                tok_o = tok_e + 1
                if has_left:
                    in0 = (tok_e >= rel_lo0) & (tok_e <= rel_hi0)
                    in1 = (tok_o >= rel_lo0) & (tok_o <= rel_hi0)
                    in2 = (tok_e >= rel_lo1) & (tok_e <= rel_hi1)
                    in3 = (tok_o >= rel_lo1) & (tok_o <= rel_hi1)
                else:
                    in0 = tok_e <= rel_hi0
                    in1 = tok_o <= rel_hi0
                    in2 = tok_e <= rel_hi1
                    in3 = tok_o <= rel_hi1
                if boundary_mode == "dynamic":
                    in0 = (~is_boundary) | in0
                    in1 = (~is_boundary) | in1
                    in2 = (~is_boundary) | in2
                    in3 = (~is_boundary) | in3
                s0 = gl.where(in0, s0, neg_inf)
                s1 = gl.where(in1, s1, neg_inf)
                s2 = gl.where(in2, s2, neg_inf)
                s3 = gl.where(in3, s3, neg_inf)
            if safe_softmax:
                sh0 = gl.where(s0 != neg_inf, s0 + lg_e, neg_inf)
                sh1 = gl.where(s1 != neg_inf, s1 + lg_o, neg_inf)
                sh2 = gl.where(s2 != neg_inf, s2 + lg_e, neg_inf)
                sh3 = gl.where(s3 != neg_inf, s3 + lg_o, neg_inf)
            else:
                sh0, sh1, sh2, sh3 = s0 + lg_e, s1 + lg_o, s2 + lg_e, s3 + lg_o
        scores += ((s0, s1, s2, s3),)
        m0s += (max2(sh0, sh1, safe_softmax),)
        m1s += (max2(sh2, sh3, safe_softmax),)
    m0 = max2(max2(m0s[0], m0s[1], safe_softmax), max2(m0s[2], m0s[3], safe_softmax), safe_softmax)
    m1 = max2(max2(m1s[0], m1s[1], safe_softmax), max2(m1s[2], m1s[3], safe_softmax), safe_softmax)
    return scores, m0, m1


@gluon.jit
def _exp_pack_4(
    scores4,
    q_s,
    neg_m,
    has_block,
    mults4,
    safe_softmax: gl.constexpr,
    fused_q_scale: gl.constexpr,
):
    """Exponentiate 4 scores, accumulate row sum, and pack UINT8 probabilities."""
    neg_inf: gl.constexpr = -float("inf")
    ps = ()
    for i in gl.static_range(4):
        e = gl.fma(scores4[i], q_s, neg_m) if fused_q_scale else (scores4[i] + neg_m)
        if safe_softmax:
            cap = gl.minimum(-log2_v_scale(mults4[i]), 100.0)
            e = gl.where(has_block, gl.where(e > cap, cap, e), neg_inf)
        ps += (gl.exp2(e),)
    s_sum = (ps[0] + ps[1]) + (ps[2] + ps[3])
    packed = pack_4f32_to_u8x4_rni(
        ps[0] * mults4[0], ps[1] * mults4[1], ps[2] * mults4[2], ps[3] * mults4[3]
    )
    return packed, s_sum


@gluon.jit
def pack_subtile_32tok(
    scores,
    q_scales,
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
    fused_q_scale: gl.constexpr,
    mult_off: gl.constexpr = META_MULT_OFF,
):
    """Pack one 32-token subtile of probabilities into linear-order ``m16n8k32`` A-operands."""
    q_s0, q_s1 = q_scales
    mult_rd = meta_addr + (mult_off + sub * 128) + tid4 * 8
    ps_out = ()
    sum0s = ()
    sum1s = ()
    for h in gl.static_range(2):
        ma_e, ma_o = lds_v2_f32(mult_rd, h * 64)
        mb_e, mb_o = lds_v2_f32(mult_rd, h * 64 + 32)
        mults = (ma_e, ma_o, mb_e, mb_o)
        sa = scores[2 * h]
        sb = scores[2 * h + 1]
        pa, s0 = _exp_pack_4(
            (sa[0], sa[1], sb[0], sb[1]),
            q_s0,
            neg_m0,
            has_b0,
            mults,
            safe_softmax,
            fused_q_scale,
        )
        pb, s1 = _exp_pack_4(
            (sa[2], sa[3], sb[2], sb[3]),
            q_s1,
            neg_m1,
            has_b1,
            mults,
            safe_softmax,
            fused_q_scale,
        )
        ps_out += (
            swizzle_p_u8x4_linear(pa, sel_p, quad_src),
            swizzle_p_u8x4_linear(pb, sel_p, quad_src),
        )
        sum0s += (s0,)
        sum1s += (s1,)
        if h == 0:
            sched_barrier()
    return ps_out[0], ps_out[1], ps_out[2], ps_out[3], sum0s[0] + sum0s[1], sum1s[0] + sum1s[1]


@gluon.jit
def chain_pv_addr(addr, acc, zero_mask):
    """Order the next kpair's ``ldmatrix`` strictly after all 16 ``acc`` updates retire."""
    dep = acc[0].to(gl.int32, bitcast=True)
    for i in gl.static_range(1, 16):
        dep = dep ^ acc[i].to(gl.int32, bitcast=True)
    return addr ^ (dep & zero_mask)


@gluon.jit
def pv_kpair_32ch(
    acc_kp,
    p_frags,
    v_ldm,
    old_w0,
    old_w1,
    cur_w0,
    cur_w1,
    zero_i32,
    kp: gl.constexpr,
    skip_mul: gl.constexpr = False,
):
    """Run 64-token UINT8xINT8 PV for 32 output channels and fuse in-place into 16 FP32 accs."""
    p_a0, p_a1, p_a2, p_a3, p_b0, p_b1, p_b2, p_b3 = p_frags
    base: gl.constexpr = kp * 2048
    out = ()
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
        if skip_mul:
            na0, na1, na2, na3 = acc4_update_skipmul(
                acc_kp[pair * 8 + 0], acc_kp[pair * 8 + 1], acc_kp[pair * 8 + 2],
                acc_kp[pair * 8 + 3], *pv0, old_w0, old_w1, cur_w0, cur_w1,
            )  # fmt: skip
            nb0, nb1, nb2, nb3 = acc4_update_skipmul(
                acc_kp[pair * 8 + 4], acc_kp[pair * 8 + 5], acc_kp[pair * 8 + 6],
                acc_kp[pair * 8 + 7], *pv1, old_w0, old_w1, cur_w0, cur_w1,
            )  # fmt: skip
        else:
            na0, na1, na2, na3 = acc4_update_inplace(
                acc_kp[pair * 8 + 0], acc_kp[pair * 8 + 1], acc_kp[pair * 8 + 2],
                acc_kp[pair * 8 + 3], *pv0, old_w0, old_w1, cur_w0, cur_w1,
            )  # fmt: skip
            nb0, nb1, nb2, nb3 = acc4_update_inplace(
                acc_kp[pair * 8 + 4], acc_kp[pair * 8 + 5], acc_kp[pair * 8 + 6],
                acc_kp[pair * 8 + 7], *pv1, old_w0, old_w1, cur_w0, cur_w1,
            )  # fmt: skip
        out += (na0, na1, na2, na3, nb0, nb1, nb2, nb3)
    return out


@gluon.jit
def pv_kpair_paired_k128(
    acc_kp,
    p0_frags,
    p1_frags,
    v0_ldm,
    v1_ldm,
    old_w0,
    old_w1,
    cur_w0,
    cur_w1,
    zero_i32,
    kp: gl.constexpr,
    skip_mul: gl.constexpr = True,
):
    """Run paired 128-token UINT8xINT8 PV for 32 output channels with a single FP32 rescale."""
    p0_a0, p0_a1, p0_a2, p0_a3, p0_b0, p0_b1, p0_b2, p0_b3 = p0_frags
    p1_a0, p1_a1, p1_a2, p1_a3, p1_b0, p1_b1, p1_b2, p1_b3 = p1_frags
    base: gl.constexpr = kp * 2048
    out = ()
    for pair in gl.static_range(2):
        va0, va1, vb0, vb1 = ldmatrix_x4_shared(v0_ldm, base + pair * 1024)
        vc0, vc1, vd0, vd1 = ldmatrix_x4_shared(v0_ldm, base + pair * 1024 + 512)
        pv0 = mma_m16n8k32_u8s8(
            p0_a0, p0_a1, p0_a2, p0_a3, va0, va1, zero_i32, zero_i32, zero_i32, zero_i32
        )
        pv1 = mma_m16n8k32_u8s8(
            p0_a0, p0_a1, p0_a2, p0_a3, vc0, vc1, zero_i32, zero_i32, zero_i32, zero_i32
        )
        pv0 = mma_m16n8k32_u8s8(p0_b0, p0_b1, p0_b2, p0_b3, vb0, vb1, *pv0)
        pv1 = mma_m16n8k32_u8s8(p0_b0, p0_b1, p0_b2, p0_b3, vd0, vd1, *pv1)
        va0, va1, vb0, vb1 = ldmatrix_x4_shared(v1_ldm, base + pair * 1024)
        vc0, vc1, vd0, vd1 = ldmatrix_x4_shared(v1_ldm, base + pair * 1024 + 512)
        pv0 = mma_m16n8k32_u8s8(p1_a0, p1_a1, p1_a2, p1_a3, va0, va1, *pv0)
        pv1 = mma_m16n8k32_u8s8(p1_a0, p1_a1, p1_a2, p1_a3, vc0, vc1, *pv1)
        pv0 = mma_m16n8k32_u8s8(p1_b0, p1_b1, p1_b2, p1_b3, vb0, vb1, *pv0)
        pv1 = mma_m16n8k32_u8s8(p1_b0, p1_b1, p1_b2, p1_b3, vd0, vd1, *pv1)
        if skip_mul:
            na0, na1, na2, na3 = acc4_update_skipmul(
                acc_kp[pair * 8 + 0], acc_kp[pair * 8 + 1], acc_kp[pair * 8 + 2],
                acc_kp[pair * 8 + 3], *pv0, old_w0, old_w1, cur_w0, cur_w1,
            )  # fmt: skip
            nb0, nb1, nb2, nb3 = acc4_update_skipmul(
                acc_kp[pair * 8 + 4], acc_kp[pair * 8 + 5], acc_kp[pair * 8 + 6],
                acc_kp[pair * 8 + 7], *pv1, old_w0, old_w1, cur_w0, cur_w1,
            )  # fmt: skip
        else:
            na0, na1, na2, na3 = acc4_update_inplace(
                acc_kp[pair * 8 + 0], acc_kp[pair * 8 + 1], acc_kp[pair * 8 + 2],
                acc_kp[pair * 8 + 3], *pv0, old_w0, old_w1, cur_w0, cur_w1,
            )  # fmt: skip
            nb0, nb1, nb2, nb3 = acc4_update_inplace(
                acc_kp[pair * 8 + 4], acc_kp[pair * 8 + 5], acc_kp[pair * 8 + 6],
                acc_kp[pair * 8 + 7], *pv1, old_w0, old_w1, cur_w0, cur_w1,
            )  # fmt: skip
        out += (na0, na1, na2, na3, nb0, nb1, nb2, nb3)
    return out


__all__ = [
    "ID_SHARED",
    "META_KS_OFF",
    "META_MULT_OFF",
    "META_STAGE_BYTES",
    "chain_pv_addr",
    "cp_async_k_tile",
    "cp_async_kv_tile",
    "cp_async_v_tile",
    "kv_ldm_offsets",
    "load_q_tile",
    "log2_v_scale",
    "max2",
    "pack_subtile_32tok",
    "pv_kpair_32ch",
    "pv_kpair_paired_k128",
    "qk_subtile_32tok",
    "scale_mask_subtile",
]
