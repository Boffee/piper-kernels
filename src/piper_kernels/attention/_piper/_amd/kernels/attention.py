"""Pure AMD RDNA4 Gluon kernel for dense Piper Attention (D=64/128/256, Q64/K64, pinned VOPD).

Architecture and codegen behavior:
- Four wave32 warps (128 threads) per Q64 tile, with 1-D lane-explicit fragments
  (`BlockedLayout([1], [32], [4], [0])`) and zero layout conversions in the hot loop.
- Accumulators stay pinned in even/odd VGPR banks `v[16:47]` (D=64), `v[16:79]` (D=128),
  or `v[16:143]` (D=256), updated in 12 VOPD cycles per 8 channels via `upd_acc8_vopd`
  over `uint8_int8_wmma(..., biased_init=True)` for all head dimensions.
- QK uses `int8_wmma(..., biased_init=True)` + `debias_scale_acc8_vopd` for D=64/128
  (exact within the `0x3e22f983` FP32 binade) and `biased_init=False` +
  `cvt_scale_acc8_vopd` for D=256 (where max dot sum ±4.13M exceeds the biased binade).
- Q stays in registers for D<=128 and streams through L1 cache for D=256 to avoid
  spills and preserve high wave occupancy.
- Per-token `key_scale`, `value_scale * 255.0`, and `log2(value_scale)` are staged per
  512-token (8-tile) half-chunk into 8 KB LDS (`smem`), preserving full occupancy across
  D=64/128/256 with fused `q_scale` VOPD FMAC softmax on interior tiles.
- `gfx1201` has live hardware coverage on RX 9070 XT; `gfx1200` has offline compile
  coverage only.
"""

# Gluon device types and layouts are not Python runtime values.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportCallIssue=false
# pyright: reportGeneralTypeIssues=false, reportIndexIssue=false, reportAttributeAccessIssue=false

from __future__ import annotations

import math

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from piper_kernels.attention._kernels.piper._amd._wmma import int8_wmma, uint8_int8_wmma
from piper_kernels.attention._kernels.piper._amd.isa import (
    cvt_acc8_vopd,
    cvt_scale_acc8_vopd,
    debias_acc8_vopd,
    debias_scale_acc8_vopd,
    f32_hi,
    f32_lo,
    fmac_acc8_pinned,
    init_acc8_pinned,
    lds_load_2b128_pinned,
    lds_load_2b128_pinned_dep,
    lds_store_b32_nowait,
    pack_u32x2,
    sched_barrier,
    swizzle_xor16_f32,
    upd_acc8_vopd,
    vopd_fmac_max8_pinned,
    vopd_mul_pinned8,
    wait_dscnt0,
    wait_dscnt_pinned8,
    wait_dscnt_pinned8_dep,
)
from piper_kernels.attention._kernels.piper.kernels import (
    advance_tile_max,
    advance_tile_max_safe,
    fold_attention_sink_log2,
    max_propagate_nan,
)

from ...kernels import TILES_PER_CHUNK

_GL_TILES_PER_CHUNK = gl.constexpr(TILES_PER_CHUNK)
_GL_LN2 = gl.constexpr(math.log(2.0))
_GL_LOG2_SCALE_EPSILON = gl.constexpr(math.log2(1e-7))
_GL_INV_255 = gl.constexpr(1.0 / 255.0)
_GL_SCALE_2P26 = gl.constexpr(67108864.0)
_GL_MAGIC_ROUND_ZERO = gl.constexpr(8388608.0)
_GL_MAGIC_ROUND_MAX = gl.constexpr(8388863.0)
_SMEM_MULT_OFF = gl.constexpr(2048)
_SMEM_LOG_OFF = gl.constexpr(4096)
_ID_SHARED = gl.constexpr(gl.SwizzledSharedLayout(1, 1, 1, [0]))


@gluon.jit
def _hoist_piper_consts():
    """Hoist permute and de-bias constants into SGPRs once per CTA."""
    s_p400 = gl.inline_asm("s_mov_b32 $0, 0x00000400;", ("=s",), [], gl.uint32, is_pure=True)
    s_p5410 = gl.inline_asm("s_mov_b32 $0, 0x05040100;", ("=s",), [], gl.uint32, is_pure=True)
    s_neg_bias = gl.inline_asm("s_mov_b32 $0, 0xbe22f983;", ("=s",), [], gl.float32, is_pure=True)
    return s_p400, s_p5410, s_neg_bias


@gluon.jit
def _max2(a, b, safe_softmax: gl.constexpr):
    if safe_softmax:
        return max_propagate_nan(a, b)
    return gl.maximum(a, b)


@gluon.jit
def _max8(s0, s1, s2, s3, s4, s5, s6, s7, safe_softmax: gl.constexpr):
    m01 = _max2(s0, s1, safe_softmax)
    m23 = _max2(s2, s3, safe_softmax)
    m45 = _max2(s4, s5, safe_softmax)
    m67 = _max2(s6, s7, safe_softmax)
    return _max2(_max2(m01, m23, safe_softmax), _max2(m45, m67, safe_softmax), safe_softmax)


@gluon.jit
def _load_q_regs(q_u64_ptr, q_row_u64, head_dim: gl.constexpr):
    """Preload Q int8 fragments into VGPRs for D=64 (4 u64) or D=128 (8 u64)."""
    qa0 = gl.load(q_u64_ptr + q_row_u64 + 0)
    qb0 = gl.load(q_u64_ptr + q_row_u64 + 1)
    qa1 = gl.load(q_u64_ptr + q_row_u64 + 4)
    qb1 = gl.load(q_u64_ptr + q_row_u64 + 5)
    if head_dim == 64:
        return (qa0, qb0, qa1, qb1)
    qa2 = gl.load(q_u64_ptr + q_row_u64 + 8)
    qb2 = gl.load(q_u64_ptr + q_row_u64 + 9)
    qa3 = gl.load(q_u64_ptr + q_row_u64 + 12)
    qb3 = gl.load(q_u64_ptr + q_row_u64 + 13)
    return (qa0, qb0, qa1, qb1, qa2, qb2, qa3, qb3)


@gluon.jit
def _qk_fp32_center_bias_1d(
    q_u32_ptr,
    q_row_u32,
    key_center_ptr,
    q_scale,
    half,
    head_dim: gl.constexpr,
):
    """Compute per-chunk ``(Q_int8 * q_scale) @ key_center`` split across both half-waves."""
    half_words: gl.constexpr = head_dim // 8
    d_word_start = half * half_words
    acc = gl.zeros(q_scale.shape, gl.float32, q_scale.type.layout)
    for idx in range(half_words):
        d_word = d_word_start + idx
        word32 = gl.load(q_u32_ptr + q_row_u32 + d_word)
        d_base = d_word * 4
        for byte in gl.static_range(4):
            q_val = (word32 >> (byte * 8)).to(gl.int8).to(gl.float32) * q_scale
            acc = gl.fma(q_val, gl.load(key_center_ptr + d_base + byte), acc)
    return acc + swizzle_xor16_f32(acc)


@gluon.jit
def _qk_pair_wmma(
    q_regs,
    q_u64_ptr,
    q_row_u64,
    key_base_ptr,
    tile,
    lane16,
    half,
    col_base: gl.constexpr,
    head_dim: gl.constexpr,
    wide_context_offsets: gl.constexpr,
    q_in_reg: gl.constexpr,
    qk_biased: gl.constexpr,
):
    """Compute two adjacent 16-column QK WMMA banks (32 keys) for one K64 tile."""
    offset_type: gl.constexpr = gl.int64 if wide_context_offsets else gl.uint32
    n_kpairs: gl.constexpr = head_dim // 32
    row0 = (tile.to(offset_type) * 64 + (col_base + lane16).to(offset_type)) * head_dim + (
        half * 16
    ).to(offset_type)
    row1 = (tile.to(offset_type) * 64 + (col_base + 16 + lane16).to(offset_type)) * head_dim + (
        half * 16
    ).to(offset_type)
    k0_u64 = (key_base_ptr + row0).to(gl.pointer_type(gl.uint64))
    k1_u64 = (key_base_ptr + row1).to(gl.pointer_type(gl.uint64))
    a0 = None
    a1 = None
    for kp in gl.static_range(n_kpairs):
        if q_in_reg:
            qa = q_regs[2 * kp]
            qb = q_regs[2 * kp + 1]
        else:
            qa = gl.load(q_u64_ptr + q_row_u64 + kp * 4 + 0)
            qb = gl.load(q_u64_ptr + q_row_u64 + kp * 4 + 1)
        k0a = gl.load(k0_u64 + kp * 4 + 0)
        k0b = gl.load(k0_u64 + kp * 4 + 1)
        k1a = gl.load(k1_u64 + kp * 4 + 0)
        k1b = gl.load(k1_u64 + kp * 4 + 1)
        a0 = int8_wmma(qa, k0a, a0, 0, biased_init=qk_biased)
        a0 = int8_wmma(qb, k0b, a0, 0, biased_init=False)
        a1 = int8_wmma(qa, k1a, a1, 1, biased_init=qk_biased)
        a1 = int8_wmma(qb, k1b, a1, 1, biased_init=False)
    return a0, a1


@gluon.jit
def _mask_8_scores(
    s,
    tok_base: gl.constexpr,
    rel_lo,
    rel_hi,
    is_boundary,
    boundary_mode: gl.constexpr,
    has_left: gl.constexpr,
):
    """Apply boundary/window mask to an 8-score tuple."""
    neg_inf: gl.constexpr = -float("inf")
    s0, s1, s2, s3, s4, s5, s6, s7 = s
    if boundary_mode == "always":
        if has_left:
            s0 = gl.where(((tok_base + 0) >= rel_lo) & ((tok_base + 0) <= rel_hi), s0, neg_inf)
            s1 = gl.where(((tok_base + 1) >= rel_lo) & ((tok_base + 1) <= rel_hi), s1, neg_inf)
            s2 = gl.where(((tok_base + 2) >= rel_lo) & ((tok_base + 2) <= rel_hi), s2, neg_inf)
            s3 = gl.where(((tok_base + 3) >= rel_lo) & ((tok_base + 3) <= rel_hi), s3, neg_inf)
            s4 = gl.where(((tok_base + 4) >= rel_lo) & ((tok_base + 4) <= rel_hi), s4, neg_inf)
            s5 = gl.where(((tok_base + 5) >= rel_lo) & ((tok_base + 5) <= rel_hi), s5, neg_inf)
            s6 = gl.where(((tok_base + 6) >= rel_lo) & ((tok_base + 6) <= rel_hi), s6, neg_inf)
            s7 = gl.where(((tok_base + 7) >= rel_lo) & ((tok_base + 7) <= rel_hi), s7, neg_inf)
        else:
            s0 = gl.where((tok_base + 0) <= rel_hi, s0, neg_inf)
            s1 = gl.where((tok_base + 1) <= rel_hi, s1, neg_inf)
            s2 = gl.where((tok_base + 2) <= rel_hi, s2, neg_inf)
            s3 = gl.where((tok_base + 3) <= rel_hi, s3, neg_inf)
            s4 = gl.where((tok_base + 4) <= rel_hi, s4, neg_inf)
            s5 = gl.where((tok_base + 5) <= rel_hi, s5, neg_inf)
            s6 = gl.where((tok_base + 6) <= rel_hi, s6, neg_inf)
            s7 = gl.where((tok_base + 7) <= rel_hi, s7, neg_inf)
    elif has_left:
        s0 = gl.where(
            (~is_boundary) | (((tok_base + 0) >= rel_lo) & ((tok_base + 0) <= rel_hi)),
            s0,
            neg_inf,
        )
        s1 = gl.where(
            (~is_boundary) | (((tok_base + 1) >= rel_lo) & ((tok_base + 1) <= rel_hi)),
            s1,
            neg_inf,
        )
        s2 = gl.where(
            (~is_boundary) | (((tok_base + 2) >= rel_lo) & ((tok_base + 2) <= rel_hi)),
            s2,
            neg_inf,
        )
        s3 = gl.where(
            (~is_boundary) | (((tok_base + 3) >= rel_lo) & ((tok_base + 3) <= rel_hi)),
            s3,
            neg_inf,
        )
        s4 = gl.where(
            (~is_boundary) | (((tok_base + 4) >= rel_lo) & ((tok_base + 4) <= rel_hi)),
            s4,
            neg_inf,
        )
        s5 = gl.where(
            (~is_boundary) | (((tok_base + 5) >= rel_lo) & ((tok_base + 5) <= rel_hi)),
            s5,
            neg_inf,
        )
        s6 = gl.where(
            (~is_boundary) | (((tok_base + 6) >= rel_lo) & ((tok_base + 6) <= rel_hi)),
            s6,
            neg_inf,
        )
        s7 = gl.where(
            (~is_boundary) | (((tok_base + 7) >= rel_lo) & ((tok_base + 7) <= rel_hi)),
            s7,
            neg_inf,
        )
    else:
        s0 = gl.where((~is_boundary) | ((tok_base + 0) <= rel_hi), s0, neg_inf)
        s1 = gl.where((~is_boundary) | ((tok_base + 1) <= rel_hi), s1, neg_inf)
        s2 = gl.where((~is_boundary) | ((tok_base + 2) <= rel_hi), s2, neg_inf)
        s3 = gl.where((~is_boundary) | ((tok_base + 3) <= rel_hi), s3, neg_inf)
        s4 = gl.where((~is_boundary) | ((tok_base + 4) <= rel_hi), s4, neg_inf)
        s5 = gl.where((~is_boundary) | ((tok_base + 5) <= rel_hi), s5, neg_inf)
        s6 = gl.where((~is_boundary) | ((tok_base + 6) <= rel_hi), s6, neg_inf)
        s7 = gl.where((~is_boundary) | ((tok_base + 7) <= rel_hi), s7, neg_inf)
    return (s0, s1, s2, s3, s4, s5, s6, s7)


@gluon.jit
def _add_log_and_max_8(
    s,
    lg,
    safe_softmax: gl.constexpr,
):
    """Add ``log2(v_scale)`` to scores and return 8-element max for boundary/safe paths."""
    if safe_softmax:
        neg_inf: gl.constexpr = -float("inf")
        sh0 = gl.where(s[0] != neg_inf, s[0] + lg[0], neg_inf)
        sh1 = gl.where(s[1] != neg_inf, s[1] + lg[1], neg_inf)
        sh2 = gl.where(s[2] != neg_inf, s[2] + lg[2], neg_inf)
        sh3 = gl.where(s[3] != neg_inf, s[3] + lg[3], neg_inf)
        sh4 = gl.where(s[4] != neg_inf, s[4] + lg[4], neg_inf)
        sh5 = gl.where(s[5] != neg_inf, s[5] + lg[5], neg_inf)
        sh6 = gl.where(s[6] != neg_inf, s[6] + lg[6], neg_inf)
        sh7 = gl.where(s[7] != neg_inf, s[7] + lg[7], neg_inf)
        return _max8(sh0, sh1, sh2, sh3, sh4, sh5, sh6, sh7, True)
    return _max8(
        s[0] + lg[0],
        s[1] + lg[1],
        s[2] + lg[2],
        s[3] + lg[3],
        s[4] + lg[4],
        s[5] + lg[5],
        s[6] + lg[6],
        s[7] + lg[7],
        False,
    )


@gluon.jit
def _scale_pair_shift_mask_16(
    qk0,
    qk1,
    q_scale_qk,
    s_neg_bias,
    tile_lds_base,
    off0: gl.constexpr,
    off1: gl.constexpr,
    tok0: gl.constexpr,
    tok1: gl.constexpr,
    rel_lo,
    rel_hi,
    is_boundary,
    scratch_slot: gl.constexpr,
    qk_biased: gl.constexpr,
    boundary_mode: gl.constexpr,
    has_left: gl.constexpr,
    safe_softmax: gl.constexpr,
    fused_q_scale: gl.constexpr,
):
    """Overlap ``ds_load_b128`` of per-token K/log scales with VOPD debias/scale across 2 banks."""
    ks0 = lds_load_2b128_pinned(tile_lds_base, off0, off0 + 16, scratch_slot)
    if fused_q_scale:
        d0 = debias_acc8_vopd(qk0, s_neg_bias, 0) if qk_biased else cvt_acc8_vopd(qk0, 0)
    else:
        d0 = (
            debias_scale_acc8_vopd(qk0, q_scale_qk, s_neg_bias, 0)
            if qk_biased
            else cvt_scale_acc8_vopd(qk0, q_scale_qk, 0)
        )
    ks0 = wait_dscnt_pinned8(ks0, scratch_slot, 0)
    s0 = vopd_mul_pinned8(d0, ks0, 0, scratch_slot)

    lg0 = lds_load_2b128_pinned(
        tile_lds_base, _SMEM_LOG_OFF + off0, _SMEM_LOG_OFF + off0 + 16, scratch_slot
    )
    if fused_q_scale:
        d1 = debias_acc8_vopd(qk1, s_neg_bias, 1) if qk_biased else cvt_acc8_vopd(qk1, 1)
    else:
        d1 = (
            debias_scale_acc8_vopd(qk1, q_scale_qk, s_neg_bias, 1)
            if qk_biased
            else cvt_scale_acc8_vopd(qk1, q_scale_qk, 1)
        )
    lg0 = wait_dscnt_pinned8(lg0, scratch_slot, 0)
    if fused_q_scale:
        m0 = vopd_fmac_max8_pinned(lg0, s0, q_scale_qk, 0, scratch_slot)
    else:
        if boundary_mode != "none":
            s0 = _mask_8_scores(s0, tok0, rel_lo, rel_hi, is_boundary, boundary_mode, has_left)
        m0 = _add_log_and_max_8(s0, lg0, safe_softmax)

    # Bank 0 (v[0:7]) is now free after saving s0; load ks1 into v[0:7] and lg1 into scratch_slot.
    ks1 = lds_load_2b128_pinned(tile_lds_base, off1, off1 + 16, 0)
    lg1 = lds_load_2b128_pinned(
        tile_lds_base, _SMEM_LOG_OFF + off1, _SMEM_LOG_OFF + off1 + 16, scratch_slot
    )
    ks1 = wait_dscnt_pinned8(ks1, 0, 2)
    s1 = vopd_mul_pinned8(d1, ks1, 1, 0)
    lg1 = wait_dscnt_pinned8(lg1, scratch_slot, 0)
    if fused_q_scale:
        m1 = vopd_fmac_max8_pinned(lg1, s1, q_scale_qk, 1, scratch_slot)
    else:
        if boundary_mode != "none":
            s1 = _mask_8_scores(s1, tok1, rel_lo, rel_hi, is_boundary, boundary_mode, has_left)
        m1 = _add_log_and_max_8(s1, lg1, safe_softmax)
    sched_barrier()
    return s0, m0, s1, m1


@gluon.jit
def _exp_sum_pack_8_piper_lds(
    scores,
    q_scale_qk,
    neg_block_max,
    tile_lds_base,
    off_base: gl.constexpr,
    s_p400,
    s_p5410,
    fused_q_scale: gl.constexpr,
):
    """Pre-issued ``2x ds_load_b128`` into ``v[0:7]`` hidden behind 8 ``v_exp_f32`` ops."""
    m8, neg_dep = lds_load_2b128_pinned_dep(
        tile_lds_base,
        _SMEM_MULT_OFF + off_base,
        _SMEM_MULT_OFF + off_base + 16,
        0,
        neg_block_max,
    )
    if fused_q_scale:
        p0 = gl.exp2(gl.fma(scores[0], q_scale_qk, neg_dep))
        p1 = gl.exp2(gl.fma(scores[1], q_scale_qk, neg_dep))
        p2 = gl.exp2(gl.fma(scores[2], q_scale_qk, neg_dep))
        p3 = gl.exp2(gl.fma(scores[3], q_scale_qk, neg_dep))
        p4 = gl.exp2(gl.fma(scores[4], q_scale_qk, neg_dep))
        p5 = gl.exp2(gl.fma(scores[5], q_scale_qk, neg_dep))
        p6 = gl.exp2(gl.fma(scores[6], q_scale_qk, neg_dep))
        p7 = gl.exp2(gl.fma(scores[7], q_scale_qk, neg_dep))
    else:
        p0 = gl.exp2(scores[0] + neg_dep)
        p1 = gl.exp2(scores[1] + neg_dep)
        p2 = gl.exp2(scores[2] + neg_dep)
        p3 = gl.exp2(scores[3] + neg_dep)
        p4 = gl.exp2(scores[4] + neg_dep)
        p5 = gl.exp2(scores[5] + neg_dep)
        p6 = gl.exp2(scores[6] + neg_dep)
        p7 = gl.exp2(scores[7] + neg_dep)
    s_loc = ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7))
    m8, s_loc = wait_dscnt_pinned8_dep(m8, 0, s_loc, 0)
    r0 = gl.minimum(gl.fma(p0, m8[0], _GL_MAGIC_ROUND_ZERO), _GL_MAGIC_ROUND_MAX).to(
        gl.uint32, bitcast=True
    )
    r1 = gl.minimum(gl.fma(p1, m8[1], _GL_MAGIC_ROUND_ZERO), _GL_MAGIC_ROUND_MAX).to(
        gl.uint32, bitcast=True
    )
    r2 = gl.minimum(gl.fma(p2, m8[2], _GL_MAGIC_ROUND_ZERO), _GL_MAGIC_ROUND_MAX).to(
        gl.uint32, bitcast=True
    )
    r3 = gl.minimum(gl.fma(p3, m8[3], _GL_MAGIC_ROUND_ZERO), _GL_MAGIC_ROUND_MAX).to(
        gl.uint32, bitcast=True
    )
    r4 = gl.minimum(gl.fma(p4, m8[4], _GL_MAGIC_ROUND_ZERO), _GL_MAGIC_ROUND_MAX).to(
        gl.uint32, bitcast=True
    )
    r5 = gl.minimum(gl.fma(p5, m8[5], _GL_MAGIC_ROUND_ZERO), _GL_MAGIC_ROUND_MAX).to(
        gl.uint32, bitcast=True
    )
    r6 = gl.minimum(gl.fma(p6, m8[6], _GL_MAGIC_ROUND_ZERO), _GL_MAGIC_ROUND_MAX).to(
        gl.uint32, bitcast=True
    )
    r7 = gl.minimum(gl.fma(p7, m8[7], _GL_MAGIC_ROUND_ZERO), _GL_MAGIC_ROUND_MAX).to(
        gl.uint32, bitcast=True
    )
    lo, hi, _, _ = gl.inline_asm_elementwise(
        "v_perm_b32 $0, $5, $4, $12;\n\t"
        "v_perm_b32 $2, $7, $6, $12;\n\t"
        "v_perm_b32 $1, $9, $8, $12;\n\t"
        "v_perm_b32 $3, $11, $10, $12;\n\t"
        "v_perm_b32 $0, $2, $0, $13;\n\t"
        "v_perm_b32 $1, $3, $1, $13;",
        "=&v,=&v,=&v,=&v,v,v,v,v,v,v,v,v,s,s",
        [r0, r1, r2, r3, r4, r5, r6, r7, s_p400, s_p5410],
        dtype=(gl.uint32,) * 4,
        is_pure=True,
        pack=1,
    )
    sched_barrier()
    return pack_u32x2(lo, hi), s_loc


@gluon.jit
def _load_v_half_pair(v_tile_u64, lane16, half, kp: gl.constexpr, hi_tok: gl.constexpr):
    """Load 4 u64 V words (2x global_load_b128) for 32 output channels and 32 tokens."""
    tok_u64: gl.constexpr = 4 if hi_tok else 0
    v_row0 = v_tile_u64 + (kp * 32 + lane16) * 8 + half * 2
    v_row1 = v_tile_u64 + (kp * 32 + 16 + lane16) * 8 + half * 2
    return (
        gl.load(v_row0 + tok_u64 + 0),
        gl.load(v_row0 + tok_u64 + 1),
        gl.load(v_row1 + tok_u64 + 0),
        gl.load(v_row1 + tok_u64 + 1),
    )


@gluon.jit
def _pv_pair_pipelined(
    p0,
    p1,
    p2,
    p3,
    v0a,
    v1a,
    v0b,
    v1b,
    v_tile_u64,
    lane16,
    half,
    acc_lo,
    acc_hi,
    old_weight,
    pv_s_mul,
    s_neg_bias,
    kp: gl.constexpr,
    has_next: gl.constexpr,
):
    """Run pipelined PV WMMAs + pinned VOPD update while prefetching next ``kp``'s V loads."""
    v2a, v3a, v2b, v3b = _load_v_half_pair(v_tile_u64, lane16, half, kp, True)
    pv0 = uint8_int8_wmma(p0, v0a, None, 0, biased_init=True)
    pv1 = uint8_int8_wmma(p0, v0b, None, 1, biased_init=True)
    pv0 = uint8_int8_wmma(p1, v1a, pv0, 0, biased_init=False)
    pv1 = uint8_int8_wmma(p1, v1b, pv1, 1, biased_init=False)
    if has_next:
        nv0a, nv1a, nv0b, nv1b = _load_v_half_pair(v_tile_u64, lane16, half, kp + 1, False)
    else:
        nv0a, nv1a, nv0b, nv1b = v0a, v1a, v0b, v1b
    pv0 = uint8_int8_wmma(p2, v2a, pv0, 0, biased_init=False)
    pv1 = uint8_int8_wmma(p2, v2b, pv1, 1, biased_init=False)
    pv0 = uint8_int8_wmma(p3, v3a, pv0, 0, biased_init=False)
    pv1 = uint8_int8_wmma(p3, v3b, pv1, 1, biased_init=False)
    acc_lo = upd_acc8_vopd(acc_lo, pv0, old_weight, pv_s_mul, s_neg_bias, 2 * kp)
    acc_hi = upd_acc8_vopd(acc_hi, pv1, old_weight, pv_s_mul, s_neg_bias, 2 * kp + 1)
    with gl.amd.warp_pipeline_stage("pv", priority=3):
        pass
    return acc_lo, acc_hi, nv0a, nv1a, nv0b, nv1b


@gluon.jit
def _fold_value_mean_bank(acc8, vm_u64_ptr, half, weight, idx: gl.constexpr):
    """Load 8 FP32 ``value_mean`` channels via 4 u64 loads and fold into pinned ``acc8``."""
    base = vm_u64_ptr + idx * 8 + half * 4
    w01 = gl.load(base + 0)
    w23 = gl.load(base + 1)
    w45 = gl.load(base + 2)
    w67 = gl.load(base + 3)
    return fmac_acc8_pinned(
        acc8,
        f32_lo(w01),
        f32_hi(w01),
        f32_lo(w23),
        f32_hi(w23),
        f32_lo(w45),
        f32_hi(w45),
        f32_lo(w67),
        f32_hi(w67),
        weight,
        idx,
    )


@gluon.jit
def _store_acc8_bank(
    out_row_ptr,
    acc8,
    row_scale,
    half,
    row_ok,
    idx: gl.constexpr,
    aligned_out: gl.constexpr,
):
    """Scale and cast one 8-channel pinned accumulator bank to FP16/BF16 output."""
    out_dtype: gl.constexpr = out_row_ptr.dtype.element_ty
    col_base = idx * 16 + half * 8
    v0 = (acc8[0] * row_scale).to(out_dtype)
    v1 = (acc8[1] * row_scale).to(out_dtype)
    v2 = (acc8[2] * row_scale).to(out_dtype)
    v3 = (acc8[3] * row_scale).to(out_dtype)
    v4 = (acc8[4] * row_scale).to(out_dtype)
    v5 = (acc8[5] * row_scale).to(out_dtype)
    v6 = (acc8[6] * row_scale).to(out_dtype)
    v7 = (acc8[7] * row_scale).to(out_dtype)
    if aligned_out:
        p01 = v0.to(gl.uint16, bitcast=True).to(gl.uint32) | (
            v1.to(gl.uint16, bitcast=True).to(gl.uint32) << 16
        )
        p23 = v2.to(gl.uint16, bitcast=True).to(gl.uint32) | (
            v3.to(gl.uint16, bitcast=True).to(gl.uint32) << 16
        )
        p45 = v4.to(gl.uint16, bitcast=True).to(gl.uint32) | (
            v5.to(gl.uint16, bitcast=True).to(gl.uint32) << 16
        )
        p67 = v6.to(gl.uint16, bitcast=True).to(gl.uint32) | (
            v7.to(gl.uint16, bitcast=True).to(gl.uint32) << 16
        )
        out_u64 = (out_row_ptr + col_base).to(gl.pointer_type(gl.uint64))
        gl.store(out_u64 + 0, pack_u32x2(p01, p23), mask=row_ok)
        gl.store(out_u64 + 1, pack_u32x2(p45, p67), mask=row_ok)
    else:
        gl.store(out_row_ptr + col_base + 0, v0, mask=row_ok)
        gl.store(out_row_ptr + col_base + 1, v1, mask=row_ok)
        gl.store(out_row_ptr + col_base + 2, v2, mask=row_ok)
        gl.store(out_row_ptr + col_base + 3, v3, mask=row_ok)
        gl.store(out_row_ptr + col_base + 4, v4, mask=row_ok)
        gl.store(out_row_ptr + col_base + 5, v5, mask=row_ok)
        gl.store(out_row_ptr + col_base + 6, v6, mask=row_ok)
        gl.store(out_row_ptr + col_base + 7, v7, mask=row_ok)


@gluon.jit
def _fold_value_mean_all(
    vm_u64_ptr,
    half,
    chunk_denom,
    a00,
    a01,
    a10,
    a11,
    a20,
    a21,
    a30,
    a31,
    a40,
    a41,
    a50,
    a51,
    a60,
    a61,
    a70,
    a71,
    head_dim: gl.constexpr,
    safe_softmax: gl.constexpr,
):
    """Fold one V1024 chunk's FP32 ``value_mean`` into all active pinned accumulator banks."""
    vm_weight = (
        gl.where(chunk_denom > 0.0, chunk_denom * 255.0, 0.0)
        if safe_softmax
        else (chunk_denom * 255.0)
    )
    a00 = _fold_value_mean_bank(a00, vm_u64_ptr, half, vm_weight, 0)
    a01 = _fold_value_mean_bank(a01, vm_u64_ptr, half, vm_weight, 1)
    a10 = _fold_value_mean_bank(a10, vm_u64_ptr, half, vm_weight, 2)
    a11 = _fold_value_mean_bank(a11, vm_u64_ptr, half, vm_weight, 3)
    if head_dim >= 128:
        a20 = _fold_value_mean_bank(a20, vm_u64_ptr, half, vm_weight, 4)
        a21 = _fold_value_mean_bank(a21, vm_u64_ptr, half, vm_weight, 5)
        a30 = _fold_value_mean_bank(a30, vm_u64_ptr, half, vm_weight, 6)
        a31 = _fold_value_mean_bank(a31, vm_u64_ptr, half, vm_weight, 7)
    if head_dim == 256:
        a40 = _fold_value_mean_bank(a40, vm_u64_ptr, half, vm_weight, 8)
        a41 = _fold_value_mean_bank(a41, vm_u64_ptr, half, vm_weight, 9)
        a50 = _fold_value_mean_bank(a50, vm_u64_ptr, half, vm_weight, 10)
        a51 = _fold_value_mean_bank(a51, vm_u64_ptr, half, vm_weight, 11)
        a60 = _fold_value_mean_bank(a60, vm_u64_ptr, half, vm_weight, 12)
        a61 = _fold_value_mean_bank(a61, vm_u64_ptr, half, vm_weight, 13)
        a70 = _fold_value_mean_bank(a70, vm_u64_ptr, half, vm_weight, 14)
        a71 = _fold_value_mean_bank(a71, vm_u64_ptr, half, vm_weight, 15)
    return a00, a01, a10, a11, a20, a21, a30, a31, a40, a41, a50, a51, a60, a61, a70, a71


@gluon.jit
def _finalize_and_store_output(
    output_ptr,
    lse_ptr,
    sinks_ptr,
    batch,
    head,
    output_row,
    query_rows,
    half,
    stride_ob,
    stride_oh,
    stride_om,
    stride_lb,
    stride_lh,
    stride_lm,
    stride_s,
    running_max,
    running_bias,
    denominator,
    a00,
    a01,
    a10,
    a11,
    a20,
    a21,
    a30,
    a31,
    a40,
    a41,
    a50,
    a51,
    a60,
    a61,
    a70,
    a71,
    head_dim: gl.constexpr,
    safe_softmax: gl.constexpr,
    store_lse: gl.constexpr,
    has_sink: gl.constexpr,
    aligned_output: gl.constexpr,
):
    """Fold optional sink + LSE, divide pinned accumulators, and store output."""
    row_ok = output_row < query_rows
    if safe_softmax or has_sink:
        has_any = running_max != -float("inf")
        safe_denom = gl.where(has_any & (denominator != 0.0), denominator, 1.0)
        inv_denom = 1.0 / (safe_denom * 255.0)
        if has_sink:
            lse_kv_log2 = (running_max + running_bias) + gl.log2(safe_denom)
            sink_ln = gl.load(sinks_ptr + head * stride_s).to(gl.float32)
            out_scale, lse = fold_attention_sink_log2(lse_kv_log2, has_any, sink_ln)
            row_scale = out_scale * inv_denom
        else:
            row_scale = gl.where(has_any, inv_denom, 0.0)
            lse = gl.where(
                has_any,
                ((running_max + running_bias) + gl.log2(safe_denom)) * _GL_LN2,
                -float("inf"),
            )
        if store_lse:
            gl.store(
                lse_ptr
                + batch * stride_lb
                + head * stride_lh
                + output_row.to(gl.int64) * stride_lm,
                lse,
                mask=(half == 0) & row_ok,
            )
    else:
        row_scale = 1.0 / (gl.maximum(denominator, 1e-30) * 255.0)

    out_row_ptr = (
        output_ptr + batch * stride_ob + head * stride_oh + output_row.to(gl.int64) * stride_om
    )
    _store_acc8_bank(out_row_ptr, a00, row_scale, half, row_ok, 0, aligned_output)
    _store_acc8_bank(out_row_ptr, a01, row_scale, half, row_ok, 1, aligned_output)
    _store_acc8_bank(out_row_ptr, a10, row_scale, half, row_ok, 2, aligned_output)
    _store_acc8_bank(out_row_ptr, a11, row_scale, half, row_ok, 3, aligned_output)
    if head_dim >= 128:
        _store_acc8_bank(out_row_ptr, a20, row_scale, half, row_ok, 4, aligned_output)
        _store_acc8_bank(out_row_ptr, a21, row_scale, half, row_ok, 5, aligned_output)
        _store_acc8_bank(out_row_ptr, a30, row_scale, half, row_ok, 6, aligned_output)
        _store_acc8_bank(out_row_ptr, a31, row_scale, half, row_ok, 7, aligned_output)
    if head_dim == 256:
        _store_acc8_bank(out_row_ptr, a40, row_scale, half, row_ok, 8, aligned_output)
        _store_acc8_bank(out_row_ptr, a41, row_scale, half, row_ok, 9, aligned_output)
        _store_acc8_bank(out_row_ptr, a50, row_scale, half, row_ok, 10, aligned_output)
        _store_acc8_bank(out_row_ptr, a51, row_scale, half, row_ok, 11, aligned_output)
        _store_acc8_bank(out_row_ptr, a60, row_scale, half, row_ok, 12, aligned_output)
        _store_acc8_bank(out_row_ptr, a61, row_scale, half, row_ok, 13, aligned_output)
        _store_acc8_bank(out_row_ptr, a70, row_scale, half, row_ok, 14, aligned_output)
        _store_acc8_bank(out_row_ptr, a71, row_scale, half, row_ok, 15, aligned_output)


@gluon.jit
def _dense_tile_step(
    q_regs,
    q_u64_ptr,
    q_row_u64,
    key_base_ptr,
    value_base_ptr,
    smem_addr,
    q_scale_qk,
    k_bias,
    tile,
    local_tile,
    lane16,
    half,
    k_lo_row,
    k_hi_row,
    running_max,
    running_bias,
    denominator,
    chunk_denom,
    a00,
    a01,
    a10,
    a11,
    a20,
    a21,
    a30,
    a31,
    a40,
    a41,
    a50,
    a51,
    a60,
    a61,
    a70,
    a71,
    s_p400,
    s_p5410,
    s_neg_bias,
    is_boundary,
    head_dim: gl.constexpr,
    wide_context_offsets: gl.constexpr,
    q_in_reg: gl.constexpr,
    qk_biased: gl.constexpr,
    has_left: gl.constexpr,
    safe_softmax: gl.constexpr,
    boundary_mode: gl.constexpr,
):
    """Run QK WMMA, hidden-LDS shifted softmax + packing, and pinned-VOPD PV for one K64 tile."""
    offset_type: gl.constexpr = gl.int64 if wide_context_offsets else gl.int32
    scratch_slot: gl.constexpr = 1 if head_dim == 64 else (2 if head_dim == 128 else 3)
    fused_q_scale: gl.constexpr = (boundary_mode == "none") and (not safe_softmax)
    tile_lds_base = smem_addr + local_tile * 256 + half * 32

    if boundary_mode != "none":
        tile_k_base = tile.to(offset_type) * 64 + (half * 8).to(offset_type)
        rel_lo = k_lo_row - tile_k_base
        rel_hi = k_hi_row - tile_k_base
    else:
        rel_lo = k_lo_row
        rel_hi = k_hi_row

    # Pass 1: keys 0..31
    qk0, qk1 = _qk_pair_wmma(
        q_regs,
        q_u64_ptr,
        q_row_u64,
        key_base_ptr,
        tile,
        lane16,
        half,
        0,
        head_dim,
        wide_context_offsets,
        q_in_reg,
        qk_biased,
    )
    with gl.amd.warp_pipeline_stage("qk", priority=3):
        pass
    sa, m0, sb, m1 = _scale_pair_shift_mask_16(
        qk0, qk1, q_scale_qk, s_neg_bias, tile_lds_base, 0, 64, 0, 16,
        rel_lo, rel_hi, is_boundary, scratch_slot, qk_biased, boundary_mode,
        has_left, safe_softmax, fused_q_scale,
    )  # fmt: skip

    # Prevent LLVM from keeping q_row_u64 live across pass 1 when streaming Q from L1.
    q_row_p2 = (
        q_row_u64
        if q_in_reg
        else gl.inline_asm_elementwise(
            "", "=v,0", [q_row_u64], dtype=q_row_u64.dtype, is_pure=False, pack=1
        )
    )

    # Pass 2: keys 32..63
    qk2, qk3 = _qk_pair_wmma(
        q_regs,
        q_u64_ptr,
        q_row_p2,
        key_base_ptr,
        tile,
        lane16,
        half,
        32,
        head_dim,
        wide_context_offsets,
        q_in_reg,
        qk_biased,
    )
    with gl.amd.warp_pipeline_stage("qk", priority=3):
        pass
    sc, m2, sd, m3 = _scale_pair_shift_mask_16(
        qk2, qk3, q_scale_qk, s_neg_bias, tile_lds_base, 128, 192, 32, 48,
        rel_lo, rel_hi, is_boundary, scratch_slot, qk_biased, boundary_mode,
        has_left, safe_softmax, fused_q_scale,
    )  # fmt: skip

    m_loc = _max2(_max2(m0, m1, safe_softmax), _max2(m2, m3, safe_softmax), safe_softmax)
    block_max = _max2(m_loc, swizzle_xor16_f32(m_loc), safe_softmax)

    if safe_softmax:
        tile_k_bias = (
            gl.where(block_max != -float("inf"), k_bias, 0.0)
            if (boundary_mode != "none")
            else k_bias
        )
        next_max, next_bias, old_weight, current_weight, has_block, safe_block_max = (
            advance_tile_max_safe(running_max, running_bias, block_max, tile_k_bias)
        )
        neg_block_max = -safe_block_max
    else:
        next_max, next_bias, old_weight, current_weight = advance_tile_max(
            running_max, running_bias, block_max, k_bias
        )
        has_block = block_max != -float("inf")
        neg_block_max = (
            gl.where(has_block, -block_max, 0.0) if (boundary_mode != "none") else -block_max
        )

    p0, sl0 = _exp_sum_pack_8_piper_lds(
        sa, q_scale_qk, neg_block_max, tile_lds_base, 0, s_p400, s_p5410, fused_q_scale
    )
    with gl.amd.warp_pipeline_stage("softmax", priority=0):
        pass
    p1, sl1 = _exp_sum_pack_8_piper_lds(
        sb, q_scale_qk, neg_block_max, tile_lds_base, 64, s_p400, s_p5410, fused_q_scale
    )
    with gl.amd.warp_pipeline_stage("softmax", priority=0):
        pass
    p2, sl2 = _exp_sum_pack_8_piper_lds(
        sc, q_scale_qk, neg_block_max, tile_lds_base, 128, s_p400, s_p5410, fused_q_scale
    )
    with gl.amd.warp_pipeline_stage("softmax", priority=0):
        pass
    p3, sl3 = _exp_sum_pack_8_piper_lds(
        sd, q_scale_qk, neg_block_max, tile_lds_base, 192, s_p400, s_p5410, fused_q_scale
    )
    with gl.amd.warp_pipeline_stage("softmax", priority=0):
        pass

    sum_loc = (sl0 + sl1) + (sl2 + sl3)
    total = sum_loc + swizzle_xor16_f32(sum_loc)
    row_sum = (
        gl.where(has_block, total * current_weight, 0.0)
        if safe_softmax
        else (total * current_weight)
    )
    denominator = gl.fma(denominator, old_weight, row_sum)
    chunk_denom = gl.fma(chunk_denom, old_weight, row_sum)

    # Software-pipelined PV WMMA + 12-cycle pinned-VOPD accumulator update (priority 3).
    v_tile_off = tile.to(gl.int64 if wide_context_offsets else gl.uint32) * (head_dim * 64)
    v_tile_u64 = (value_base_ptr + v_tile_off).to(gl.pointer_type(gl.uint64))
    pv_s_mul = current_weight * _GL_SCALE_2P26
    v0a, v1a, v0b, v1b = _load_v_half_pair(v_tile_u64, lane16, half, 0, False)
    sched_barrier()
    a00, a01, v0a, v1a, v0b, v1b = _pv_pair_pipelined(
        p0, p1, p2, p3, v0a, v1a, v0b, v1b, v_tile_u64, lane16, half,
        a00, a01, old_weight, pv_s_mul, s_neg_bias, 0, True,
    )  # fmt: skip
    a10, a11, v0a, v1a, v0b, v1b = _pv_pair_pipelined(
        p0, p1, p2, p3, v0a, v1a, v0b, v1b, v_tile_u64, lane16, half,
        a10, a11, old_weight, pv_s_mul, s_neg_bias, 1, head_dim >= 128,
    )  # fmt: skip
    if head_dim >= 128:
        a20, a21, v0a, v1a, v0b, v1b = _pv_pair_pipelined(
            p0, p1, p2, p3, v0a, v1a, v0b, v1b, v_tile_u64, lane16, half,
            a20, a21, old_weight, pv_s_mul, s_neg_bias, 2, True,
        )  # fmt: skip
        a30, a31, v0a, v1a, v0b, v1b = _pv_pair_pipelined(
            p0, p1, p2, p3, v0a, v1a, v0b, v1b, v_tile_u64, lane16, half,
            a30, a31, old_weight, pv_s_mul, s_neg_bias, 3, head_dim == 256,
        )  # fmt: skip
    if head_dim == 256:
        a40, a41, v0a, v1a, v0b, v1b = _pv_pair_pipelined(
            p0, p1, p2, p3, v0a, v1a, v0b, v1b, v_tile_u64, lane16, half,
            a40, a41, old_weight, pv_s_mul, s_neg_bias, 4, True,
        )  # fmt: skip
        a50, a51, v0a, v1a, v0b, v1b = _pv_pair_pipelined(
            p0, p1, p2, p3, v0a, v1a, v0b, v1b, v_tile_u64, lane16, half,
            a50, a51, old_weight, pv_s_mul, s_neg_bias, 5, True,
        )  # fmt: skip
        a60, a61, v0a, v1a, v0b, v1b = _pv_pair_pipelined(
            p0, p1, p2, p3, v0a, v1a, v0b, v1b, v_tile_u64, lane16, half,
            a60, a61, old_weight, pv_s_mul, s_neg_bias, 6, True,
        )  # fmt: skip
        a70, a71, v0a, v1a, v0b, v1b = _pv_pair_pipelined(
            p0, p1, p2, p3, v0a, v1a, v0b, v1b, v_tile_u64, lane16, half,
            a70, a71, old_weight, pv_s_mul, s_neg_bias, 7, False,
        )  # fmt: skip

    return (
        next_max,
        next_bias,
        denominator,
        chunk_denom,
        a00,
        a01,
        a10,
        a11,
        a20,
        a21,
        a30,
        a31,
        a40,
        a41,
        a50,
        a51,
        a60,
        a61,
        a70,
        a71,
    )


@gluon.jit(
    do_not_specialize=[
        "query_start",
        "query_rows",
        "global_query_start",
        "key_length",
        "query_storage",
        "key_storage",
        "heads",
        "key_chunks",
        "stride_ob",
        "stride_oh",
        "stride_om",
        "stride_lb",
        "stride_lh",
        "stride_lm",
        "stride_s",
        "window_left",
        "window_right",
    ]
)
def piper_attention_amd_kernel(
    query_ptr,
    key_ptr,
    value_ptr,
    query_scale_ptr,
    key_scale_ptr,
    key_center_ptr,
    multiplier_ptr,
    value_mean_ptr,
    output_ptr,
    query_start,
    query_rows,
    global_query_start,
    key_length,
    query_storage,
    key_storage,
    heads,
    key_chunks,
    stride_ob,
    stride_oh,
    stride_om,
    query_heads_per_kv_head: gl.constexpr,
    head_dim: gl.constexpr,
    window_mode: gl.constexpr,
    wide_query_offsets: gl.constexpr,
    wide_context_offsets: gl.constexpr,
    lse_ptr=None,
    stride_lb=0,
    stride_lh=0,
    stride_lm=1,
    store_lse: gl.constexpr = False,
    window_left=-1,
    window_right=-1,
    sinks_ptr=None,
    stride_s=0,
    has_sink: gl.constexpr = False,
    peel_boundary: gl.constexpr = False,
    aligned_output: gl.constexpr = False,
):
    """Fused UINT8-P/INT8-V RDNA4 online attention with per-token Q/K scales and D=64/128/256."""
    is_causal_mode: gl.constexpr = window_mode == "causal"
    is_windowed_mode: gl.constexpr = window_mode == "windowed"
    safe_softmax: gl.constexpr = store_lse or is_windowed_mode
    q_in_reg: gl.constexpr = head_dim <= 128
    qk_biased: gl.constexpr = head_dim <= 128
    offset_type: gl.constexpr = gl.int64 if wide_context_offsets else gl.int32
    q_off_type: gl.constexpr = gl.int64 if wide_query_offsets else gl.int32

    head = gl.program_id(1).to(gl.int64)
    batch = gl.program_id(2).to(gl.int64)
    batch_head = batch * heads + head
    kv_batch_head = batch * (heads // query_heads_per_kv_head) + head // query_heads_per_kv_head
    # Launch causal query blocks longest-prefix-first to prevent tail-wave imbalance.
    query_block = (
        (gl.num_programs(0) - 1 - gl.program_id(0)) if is_causal_mode else gl.program_id(0)
    )

    layout: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0])
    tid = gl.arange(0, 128, layout).to(gl.int32)
    warp_id = tid >> 5
    lane = tid & 31
    lane16 = lane & 15
    half = lane >> 4
    q_row_local = warp_id * 16 + lane16

    query_base_ptr = query_ptr + batch_head * query_storage * head_dim
    q_row_stored = (
        query_start.to(q_off_type) + query_block.to(q_off_type) * 64 + q_row_local.to(q_off_type)
    )
    q_scale = gl.load(query_scale_ptr + batch_head * query_storage + q_row_stored.to(gl.int64))
    q_scale_qk = (q_scale * _GL_SCALE_2P26) if qk_biased else q_scale

    q_u64_ptr = query_base_ptr.to(gl.pointer_type(gl.uint64))
    q_row_u64 = q_row_stored * (head_dim // 8) + (half * 2).to(q_off_type)
    if q_in_reg:
        q_regs = _load_q_regs(q_u64_ptr, q_row_u64, head_dim)
    else:
        q_regs = (gl.zeros([128], gl.uint64, layout),)

    s_p400, s_p5410, s_neg_bias = _hoist_piper_consts()

    # Pinned FP32 accumulators in v[16:47] (D=64), v[16:79] (D=128), v[16:143] (D=256).
    a00 = init_acc8_pinned(0, tid)
    a01 = init_acc8_pinned(1, tid)
    a10 = init_acc8_pinned(2, tid)
    a11 = init_acc8_pinned(3, tid)
    if head_dim >= 128:
        a20 = init_acc8_pinned(4, tid)
        a21 = init_acc8_pinned(5, tid)
        a30 = init_acc8_pinned(6, tid)
        a31 = init_acc8_pinned(7, tid)
    else:
        a20 = a00
        a21 = a01
        a30 = a10
        a31 = a11
    if head_dim == 256:
        a40 = init_acc8_pinned(8, tid)
        a41 = init_acc8_pinned(9, tid)
        a50 = init_acc8_pinned(10, tid)
        a51 = init_acc8_pinned(11, tid)
        a60 = init_acc8_pinned(12, tid)
        a61 = init_acc8_pinned(13, tid)
        a70 = init_acc8_pinned(14, tid)
        a71 = init_acc8_pinned(15, tid)
    else:
        a40 = a00
        a41 = a01
        a50 = a10
        a51 = a11
        a60 = a00
        a61 = a01
        a70 = a10
        a71 = a11

    denominator = gl.zeros([128], gl.float32, layout)
    running_max = gl.full([128], -float("inf"), gl.float32, layout)
    running_bias = gl.zeros([128], gl.float32, layout)

    first_tile = 0
    tile_count = gl.cdiv(key_length, 64)
    full_tile_end = key_length // 64
    first_causal_tile = 0
    boundary_tile_lo = 0
    boundary_tile_hi = tile_count
    key_len_i64 = key_length.to(gl.int64)
    k_lo_row = gl.zeros([128], offset_type, layout)
    k_hi_row = gl.full([128], 0, offset_type, layout) + (key_len_i64 - 1).to(offset_type)

    if is_causal_mode:
        global_row_start = global_query_start.to(gl.int64) + query_block.to(gl.int64) * 64
        global_query_row = global_row_start + q_row_local.to(gl.int64)
        k_hi_row = gl.minimum(key_len_i64 - 1, global_query_row).to(offset_type)
        first_causal_tile = (gl.maximum(global_row_start, 0) // 64).to(gl.int32)
        causal_end = gl.maximum(global_row_start + 64, 0)
        tile_count = gl.minimum(tile_count, gl.cdiv(causal_end, 64).to(gl.int32))
        if peel_boundary:
            full_tile_end = gl.minimum(full_tile_end, first_causal_tile)
    elif is_windowed_mode:
        global_row_start = global_query_start.to(gl.int64) + query_block.to(gl.int64) * 64
        global_query_row = global_row_start + q_row_local.to(gl.int64)
        eff_wl = gl.minimum(
            window_left.to(gl.int64),
            gl.maximum(0, global_query_start.to(gl.int64) + query_rows.to(gl.int64)),
        )
        eff_wr = gl.minimum(window_right.to(gl.int64), key_len_i64 + query_rows.to(gl.int64))
        if window_left >= 0:
            k_lo_row = gl.minimum(key_len_i64, gl.maximum(0, global_query_row - eff_wl)).to(
                offset_type
            )
        if window_right >= 0:
            k_hi_row = gl.minimum(key_len_i64 - 1, global_query_row + eff_wr).to(offset_type)
        global_row_end = (
            gl.minimum(
                global_row_start + 64,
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
            first_tile = 0
            tile_count = 0
        else:
            first_tile = (vis_k_start // 64).to(gl.int32)
            tile_count = gl.minimum(tile_count, gl.cdiv(vis_k_end, 64).to(gl.int32))
        boundary_tile_lo = (
            gl.cdiv(gl.maximum(0, global_row_end - eff_wl), 64).to(gl.int32)
            if window_left >= 0
            else 0
        )
        boundary_tile_hi = (
            gl.minimum(tile_count, ((global_row_start + eff_wr) // 64).to(gl.int32))
            if window_right >= 0
            else tile_count
        )

    key_base_ptr = key_ptr + kv_batch_head * key_storage * head_dim
    value_base_ptr = value_ptr + kv_batch_head * key_storage * head_dim
    key_scale_base_ptr = key_scale_ptr + kv_batch_head * key_storage
    multiplier_base_ptr = multiplier_ptr + kv_batch_head * key_storage

    # 8 KB LDS (single power-of-2 buffer staged per 512-token / 8-tile half-chunk):
    # preserves full 10 waves/SIMD on D=64 (8 KB x 5 WGs <= 64 KB CU / 10 WGs <= 128 KB WGP):
    # [0..511]=key_scale, [512..1023]=v_mult, [1024..1535]=log2(v_scale).
    smem = gl.allocate_shared_memory(gl.uint32, [2048], _ID_SHARED)
    smem_addr = gl.inline_asm("v_mov_b32 $0, $1;", ("=v", "v"), [smem], gl.int32, is_pure=False)

    first_chunk = first_tile // _GL_TILES_PER_CHUNK
    chunk_count = gl.cdiv(tile_count, _GL_TILES_PER_CHUNK)
    for chunk in range(first_chunk, chunk_count):
        k_bias = _qk_fp32_center_bias_1d(
            query_base_ptr.to(gl.pointer_type(gl.uint32)),
            q_row_stored * (head_dim // 4),
            key_center_ptr + (kv_batch_head * key_chunks + chunk) * head_dim,
            q_scale,
            half,
            head_dim,
        )
        chunk_denom = gl.zeros([128], gl.float32, layout)
        chunk_tile_base = chunk * _GL_TILES_PER_CHUNK
        tile_start = gl.maximum(chunk_tile_base, first_tile)
        tile_stop = gl.minimum(chunk_tile_base + _GL_TILES_PER_CHUNK, tile_count)
        sub_start = (tile_start - chunk_tile_base) // 8
        sub_stop = gl.cdiv(tile_stop - chunk_tile_base, 8)
        st_addr = smem_addr + tid * 4
        for sub in range(sub_start, sub_stop):
            sub_tile_base = chunk_tile_base + sub * 8
            sub_tok_base = sub_tile_base.to(offset_type) * 64
            for step in gl.static_range(4):
                tok_off = sub_tok_base + (step * 128 + tid).to(offset_type)
                in_storage = tok_off < key_storage
                ks_val = gl.load(key_scale_base_ptr + tok_off, mask=in_storage, other=0.0)
                mult_val = gl.load(multiplier_base_ptr + tok_off, mask=in_storage, other=0.0)
                raw_v_scale = mult_val * _GL_INV_255
                log_val = gl.where(raw_v_scale == 0.0, _GL_LOG2_SCALE_EPSILON, gl.log2(raw_v_scale))
                lds_store_b32_nowait(st_addr, ks_val.to(gl.uint32, bitcast=True), step * 512)
                lds_store_b32_nowait(
                    st_addr, mult_val.to(gl.uint32, bitcast=True), _SMEM_MULT_OFF + step * 512
                )
                lds_store_b32_nowait(
                    st_addr, log_val.to(gl.uint32, bitcast=True), _SMEM_LOG_OFF + step * 512
                )
            wait_dscnt0()
            gl.barrier()

            sub_t_start = gl.maximum(sub_tile_base, tile_start)
            sub_t_stop = gl.minimum(sub_tile_base + 8, tile_stop)
            if peel_boundary:
                interior_stop = gl.maximum(sub_t_start, gl.minimum(sub_t_stop, full_tile_end))
                for tile in range(sub_t_start, interior_stop):
                    (
                        running_max,
                        running_bias,
                        denominator,
                        chunk_denom,
                        a00,
                        a01,
                        a10,
                        a11,
                        a20,
                        a21,
                        a30,
                        a31,
                        a40,
                        a41,
                        a50,
                        a51,
                        a60,
                        a61,
                        a70,
                        a71,
                    ) = _dense_tile_step(
                        q_regs,
                        q_u64_ptr,
                        q_row_u64,
                        key_base_ptr,
                        value_base_ptr,
                        smem_addr,
                        q_scale_qk,
                        k_bias,
                        tile,
                        tile - sub_tile_base,
                        lane16,
                        half,
                        k_lo_row,
                        k_hi_row,
                        running_max,
                        running_bias,
                        denominator,
                        chunk_denom,
                        a00,
                        a01,
                        a10,
                        a11,
                        a20,
                        a21,
                        a30,
                        a31,
                        a40,
                        a41,
                        a50,
                        a51,
                        a60,
                        a61,
                        a70,
                        a71,
                        s_p400,
                        s_p5410,
                        s_neg_bias,
                        False,
                        head_dim,
                        wide_context_offsets,
                        q_in_reg,
                        qk_biased,
                        False,
                        safe_softmax,
                        "none",
                    )
                for tile in range(interior_stop, sub_t_stop):
                    (
                        running_max,
                        running_bias,
                        denominator,
                        chunk_denom,
                        a00,
                        a01,
                        a10,
                        a11,
                        a20,
                        a21,
                        a30,
                        a31,
                        a40,
                        a41,
                        a50,
                        a51,
                        a60,
                        a61,
                        a70,
                        a71,
                    ) = _dense_tile_step(
                        q_regs,
                        q_u64_ptr,
                        q_row_u64,
                        key_base_ptr,
                        value_base_ptr,
                        smem_addr,
                        q_scale_qk,
                        k_bias,
                        tile,
                        tile - sub_tile_base,
                        lane16,
                        half,
                        k_lo_row,
                        k_hi_row,
                        running_max,
                        running_bias,
                        denominator,
                        chunk_denom,
                        a00,
                        a01,
                        a10,
                        a11,
                        a20,
                        a21,
                        a30,
                        a31,
                        a40,
                        a41,
                        a50,
                        a51,
                        a60,
                        a61,
                        a70,
                        a71,
                        s_p400,
                        s_p5410,
                        s_neg_bias,
                        True,
                        head_dim,
                        wide_context_offsets,
                        q_in_reg,
                        qk_biased,
                        False,
                        safe_softmax,
                        "always",
                    )
            else:
                for tile in range(sub_t_start, sub_t_stop):
                    is_boundary = (tile + 1) * 64 > key_length
                    if is_causal_mode:
                        is_boundary = is_boundary | (tile >= first_causal_tile)
                    elif is_windowed_mode:
                        is_boundary = (
                            is_boundary | (tile < boundary_tile_lo) | (tile >= boundary_tile_hi)
                        )
                    (
                        running_max,
                        running_bias,
                        denominator,
                        chunk_denom,
                        a00,
                        a01,
                        a10,
                        a11,
                        a20,
                        a21,
                        a30,
                        a31,
                        a40,
                        a41,
                        a50,
                        a51,
                        a60,
                        a61,
                        a70,
                        a71,
                    ) = _dense_tile_step(
                        q_regs,
                        q_u64_ptr,
                        q_row_u64,
                        key_base_ptr,
                        value_base_ptr,
                        smem_addr,
                        q_scale_qk,
                        k_bias,
                        tile,
                        tile - sub_tile_base,
                        lane16,
                        half,
                        k_lo_row,
                        k_hi_row,
                        running_max,
                        running_bias,
                        denominator,
                        chunk_denom,
                        a00,
                        a01,
                        a10,
                        a11,
                        a20,
                        a21,
                        a30,
                        a31,
                        a40,
                        a41,
                        a50,
                        a51,
                        a60,
                        a61,
                        a70,
                        a71,
                        s_p400,
                        s_p5410,
                        s_neg_bias,
                        is_boundary,
                        head_dim,
                        wide_context_offsets,
                        q_in_reg,
                        qk_biased,
                        is_windowed_mode,
                        safe_softmax,
                        "dynamic",
                    )
            gl.barrier()

        # Fold per-chunk value_mean into pinned accumulators.
        vm_u64_ptr = (value_mean_ptr + (kv_batch_head * key_chunks + chunk) * head_dim).to(
            gl.pointer_type(gl.uint64)
        )
        (
            a00,
            a01,
            a10,
            a11,
            a20,
            a21,
            a30,
            a31,
            a40,
            a41,
            a50,
            a51,
            a60,
            a61,
            a70,
            a71,
        ) = _fold_value_mean_all(
            vm_u64_ptr,
            half,
            chunk_denom,
            a00,
            a01,
            a10,
            a11,
            a20,
            a21,
            a30,
            a31,
            a40,
            a41,
            a50,
            a51,
            a60,
            a61,
            a70,
            a71,
            head_dim,
            safe_softmax,
        )

    output_row = (
        query_block.to(gl.int64) * 64 + q_row_local.to(gl.int64)
        if wide_query_offsets
        else query_block * 64 + q_row_local
    )
    _finalize_and_store_output(
        output_ptr,
        lse_ptr,
        sinks_ptr,
        batch,
        head,
        output_row,
        query_rows,
        half,
        stride_ob,
        stride_oh,
        stride_om,
        stride_lb,
        stride_lh,
        stride_lm,
        stride_s,
        running_max,
        running_bias,
        denominator,
        a00,
        a01,
        a10,
        a11,
        a20,
        a21,
        a30,
        a31,
        a40,
        a41,
        a50,
        a51,
        a60,
        a61,
        a70,
        a71,
        head_dim,
        safe_softmax,
        store_lse,
        has_sink,
        aligned_output,
    )


__all__ = ["piper_attention_amd_kernel"]
