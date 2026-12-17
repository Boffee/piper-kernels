"""Shared AMD RDNA4 pinned-VOPD Gluon tile primitives for dense and sparse Piper Attention."""

# Gluon device types and layouts are not Python runtime values.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false
# pyright: reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false
# pyright: reportOperatorIssue=false

from __future__ import annotations

import math

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from piper_kernels.attention._kernels.piper._amd._wmma import int8_wmma, uint8_int8_wmma
from piper_kernels.attention._kernels.piper._amd.isa import (
    cvt_pk_u8_8,
    lds_load_2b128_pinned,
    lds_store_b32_nowait,
    pack_u32x2,
    prepare_qk_bank_vopd,
    rescale_acc32_vopd,
    sched_barrier,
    swizzle_xor16_f32,
    upd_acc8_cvt_vopd,
    upd_acc8_debias_vopd,
    vopd_fmac_keep_max8_pinned,
    vopd_mul_pinned8,
    wait_dscnt_pinned8,
)
from piper_kernels.attention._kernels.piper.kernels import (
    advance_tile_max,
    advance_tile_max_safe,
    fold_attention_sink_log2,
    max_propagate_nan,
)

GL_SCALE_2P26 = gl.constexpr(67108864.0)
GL_INV_255 = gl.constexpr(1.0 / 255.0)
GL_LOG2_255 = gl.constexpr(math.log2(255.0))
GL_LN2 = gl.constexpr(math.log(2.0))
GL_LOG2_SCALE_EPSILON = gl.constexpr(math.log2(1e-7))
GL_INV_MULT_EPSILON = gl.constexpr(1.0 / (255.0 * 1e-7))
ID_SHARED = gl.constexpr(gl.SwizzledSharedLayout(1, 1, 1, [0]))


@gluon.jit
def log2_v_scale(mult):
    """Exact ``log2(mult / 255)`` with epsilon floor for zero-scale padded rows."""
    raw_v_scale = mult * GL_INV_255
    return gl.where(raw_v_scale == 0.0, GL_LOG2_SCALE_EPSILON, gl.log2(raw_v_scale))


@gluon.jit
def inv_v_scale_mult(mult):
    """Reciprocal of ``value_scale_multiplier`` matching ``log2_v_scale``'s epsilon floor."""
    return gl.where(mult == 0.0, GL_INV_MULT_EPSILON, 1.0 / mult)


@gluon.jit
def stage_scale_slot_lds(
    key_scale_base_ptr,
    multiplier_base_ptr,
    tok_off,
    st_addr,
    ks_off: gl.constexpr,
    log_off: gl.constexpr,
    inv_mult_off: gl.constexpr,
    mask=None,
):
    """Load one token's K/V scales and issue three non-blocking LDS stores."""
    if mask is None:
        ks_val = gl.load(key_scale_base_ptr + tok_off)
        mult_val = gl.load(multiplier_base_ptr + tok_off)
    else:
        ks_val = gl.load(key_scale_base_ptr + tok_off, mask=mask, other=0.0)
        mult_val = gl.load(multiplier_base_ptr + tok_off, mask=mask, other=0.0)
    log_val = log2_v_scale(mult_val)
    inv_mult_val = inv_v_scale_mult(mult_val)
    lds_store_b32_nowait(st_addr, ks_val.to(gl.uint32, bitcast=True), ks_off)
    lds_store_b32_nowait(st_addr, log_val.to(gl.uint32, bitcast=True), log_off)
    lds_store_b32_nowait(st_addr, inv_mult_val.to(gl.uint32, bitcast=True), inv_mult_off)


@gluon.jit
def max2(a, b, safe_softmax: gl.constexpr):
    """Elementwise max with optional deterministic NaN propagation."""
    if safe_softmax:
        return max_propagate_nan(a, b)
    return gl.maximum(a, b)


@gluon.jit
def max8(vals, safe_softmax: gl.constexpr):
    """Tree-reduce an 8-element FP32 tuple to its maximum."""
    m01 = max2(vals[0], vals[1], safe_softmax)
    m23 = max2(vals[2], vals[3], safe_softmax)
    m45 = max2(vals[4], vals[5], safe_softmax)
    m67 = max2(vals[6], vals[7], safe_softmax)
    return max2(max2(m01, m23, safe_softmax), max2(m45, m67, safe_softmax), safe_softmax)


@gluon.jit
def load_q_regs(q_u64_ptr, q_row_u64, head_dim: gl.constexpr):
    """Preload Q int8 fragments into VGPRs for D=64 (4 u64), D=128 (8 u64), or D=256 (16 u64)."""
    out = ()
    for kp in gl.static_range(head_dim // 32):
        out += (
            gl.load(q_u64_ptr + q_row_u64 + kp * 4 + 0),
            gl.load(q_u64_ptr + q_row_u64 + kp * 4 + 1),
        )
    return out


@gluon.jit
def qk_pair_wmma(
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
    row_base = (tile.to(offset_type) * 64 + lane16.to(offset_type)) * head_dim + (half * 16).to(
        offset_type
    )
    k_base_u64 = (key_base_ptr + row_base).to(gl.pointer_type(gl.uint64))
    k0_u64 = k_base_u64 + col_base * (head_dim // 8)
    k1_u64 = k_base_u64 + (col_base + 16) * (head_dim // 8)
    a0 = None
    a1 = None
    for kp in gl.static_range(head_dim // 32):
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
def mask_8_scores(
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
    out = ()
    for i in gl.static_range(8):
        pos = tok_base + i
        in_win = ((pos >= rel_lo) & (pos <= rel_hi)) if has_left else (pos <= rel_hi)
        keep = in_win if boundary_mode == "always" else ((~is_boundary) | in_win)
        out += (gl.where(keep, s[i], neg_inf),)
    return out


@gluon.jit
def add_log_and_max_8(s, lg, safe_softmax: gl.constexpr):
    """Add ``log2(v_scale)`` to scores and return ``(shifted_scores, max8)``."""
    neg_inf: gl.constexpr = -float("inf")
    shifted = ()
    for i in gl.static_range(8):
        val = gl.where(s[i] != neg_inf, s[i] + lg[i], neg_inf) if safe_softmax else (s[i] + lg[i])
        shifted += (val,)
    return shifted, max8(shifted, safe_softmax)


@gluon.jit
def scale_pair_shift_mask_16(
    qk0,
    qk1,
    q_scale_qk,
    s_neg_bias,
    tile_lds_base,
    off0: gl.constexpr,
    off1: gl.constexpr,
    log_off: gl.constexpr,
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
    """Overlap ``ds_load_b128`` of K/log scales with VOPD debias/scale and return shifted scores."""
    ks0 = lds_load_2b128_pinned(tile_lds_base, off0, off0 + 16, scratch_slot)
    d0 = prepare_qk_bank_vopd(qk0, q_scale_qk, s_neg_bias, 0, qk_biased, fused_q_scale)
    ks0 = wait_dscnt_pinned8(ks0, scratch_slot, 0)
    s0 = vopd_mul_pinned8(d0, ks0, 0, scratch_slot)

    lg0 = lds_load_2b128_pinned(tile_lds_base, log_off + off0, log_off + off0 + 16, scratch_slot)
    d1 = prepare_qk_bank_vopd(qk1, q_scale_qk, s_neg_bias, 1, qk_biased, fused_q_scale)
    lg0 = wait_dscnt_pinned8(lg0, scratch_slot, 0)
    if fused_q_scale:
        y0, m0 = vopd_fmac_keep_max8_pinned(lg0, s0, q_scale_qk, 0, scratch_slot)
    else:
        if boundary_mode != "none":
            s0 = mask_8_scores(s0, tok0, rel_lo, rel_hi, is_boundary, boundary_mode, has_left)
        y0, m0 = add_log_and_max_8(s0, lg0, safe_softmax)

    # Bank 0 (v[0:7]) is free after s0; load ks1 into v[0:7] and lg1 into scratch_slot.
    ks1 = lds_load_2b128_pinned(tile_lds_base, off1, off1 + 16, 0)
    lg1 = lds_load_2b128_pinned(tile_lds_base, log_off + off1, log_off + off1 + 16, scratch_slot)
    ks1 = wait_dscnt_pinned8(ks1, 0, 2)
    s1 = vopd_mul_pinned8(d1, ks1, 1, 0)
    lg1 = wait_dscnt_pinned8(lg1, scratch_slot, 0)
    if fused_q_scale:
        y1, m1 = vopd_fmac_keep_max8_pinned(lg1, s1, q_scale_qk, 1, scratch_slot)
    else:
        if boundary_mode != "none":
            s1 = mask_8_scores(s1, tok1, rel_lo, rel_hi, is_boundary, boundary_mode, has_left)
        y1, m1 = add_log_and_max_8(s1, lg1, safe_softmax)
    sched_barrier()
    return y0, m0, y1, m1


@gluon.jit
def qk_scale_tile64(
    q_regs,
    q_u64_ptr,
    q_row_u64,
    key_base_ptr,
    tile_lds_base,
    q_scale_qk,
    s_neg_bias,
    tile,
    lane16,
    half,
    rel_lo,
    rel_hi,
    is_boundary,
    log_off: gl.constexpr,
    head_dim: gl.constexpr,
    wide_context_offsets: gl.constexpr,
    q_in_reg: gl.constexpr,
    qk_biased: gl.constexpr,
    has_left: gl.constexpr,
    safe_softmax: gl.constexpr,
    boundary_mode: gl.constexpr,
    fused_q_scale: gl.constexpr,
):
    """Run two 32-key QK WMMA passes + hidden-LDS scale/mask and return shifted scores + max."""
    scratch_slot: gl.constexpr = 1 if head_dim == 64 else (2 if head_dim == 128 else 3)
    qk0, qk1 = qk_pair_wmma(
        q_regs, q_u64_ptr, q_row_u64, key_base_ptr, tile, lane16, half, 0,
        head_dim, wide_context_offsets, q_in_reg, qk_biased,
    )  # fmt: skip
    with gl.amd.warp_pipeline_stage("qk", priority=3):
        pass
    sa, m0, sb, m1 = scale_pair_shift_mask_16(
        qk0, qk1, q_scale_qk, s_neg_bias, tile_lds_base, 0, 64, log_off, 0, 16,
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

    qk2, qk3 = qk_pair_wmma(
        q_regs, q_u64_ptr, q_row_p2, key_base_ptr, tile, lane16, half, 32,
        head_dim, wide_context_offsets, q_in_reg, qk_biased,
    )  # fmt: skip
    with gl.amd.warp_pipeline_stage("qk", priority=3):
        pass
    sc, m2, sd, m3 = scale_pair_shift_mask_16(
        qk2, qk3, q_scale_qk, s_neg_bias, tile_lds_base, 128, 192, log_off, 32, 48,
        rel_lo, rel_hi, is_boundary, scratch_slot, qk_biased, boundary_mode,
        has_left, safe_softmax, fused_q_scale,
    )  # fmt: skip

    m_loc = max2(max2(m0, m1, safe_softmax), max2(m2, m3, safe_softmax), safe_softmax)
    block_max = max2(m_loc, swizzle_xor16_f32(m_loc), safe_softmax)
    return (sa, sb, sc, sd), block_max


@gluon.jit
def softmax_pack_tile64(
    score_groups,
    block_max,
    k_bias,
    running_max,
    running_bias,
    tile_lds_base,
    inv_mult_off: gl.constexpr,
    safe_softmax: gl.constexpr,
    boundary_mode: gl.constexpr,
    stage_all_groups: gl.constexpr = True,
):
    """Advance online softmax state and pack 4x8 shifted scores via hidden-LDS ``inv_mult``."""
    if safe_softmax:
        tile_k_bias = (
            gl.where(block_max != -float("inf"), k_bias, 0.0)
            if (boundary_mode != "none")
            else k_bias
        )
        next_max, next_bias, old_weight, current_weight, has_block, safe_block_max = (
            advance_tile_max_safe(running_max, running_bias, block_max, tile_k_bias)
        )
        shift = GL_LOG2_255 - safe_block_max
    else:
        next_max, next_bias, old_weight, current_weight = advance_tile_max(
            running_max, running_bias, block_max, k_bias
        )
        has_block = block_max != -float("inf")
        shift = (
            gl.where(has_block, GL_LOG2_255 - block_max, 0.0)
            if (boundary_mode != "none")
            else (GL_LOG2_255 - block_max)
        )

    ps_packed = ()
    sum_even = gl.zeros(block_max.shape, gl.float32, block_max.type.layout)
    sum_odd = sum_even
    for g in gl.static_range(4):
        pg, sum_even, sum_odd = exp_sum_pack_8_piper_lds(
            score_groups[g], shift, tile_lds_base, inv_mult_off, g * 64, sum_even, sum_odd
        )
        if stage_all_groups or g == 1 or g == 3:  # noqa: PLR1714
            with gl.amd.warp_pipeline_stage("softmax", priority=0):
                pass
        ps_packed += (pg,)

    sum_loc = sum_even + sum_odd
    total = sum_loc + swizzle_xor16_f32(sum_loc)
    return next_max, next_bias, old_weight, current_weight, has_block, total, ps_packed


@gluon.jit
def exp_sum_pack_8_piper_lds(
    shifted_scores,
    shift,
    tile_lds_base,
    inv_mult_off: gl.constexpr,
    off_base: gl.constexpr,
    sum_even,
    sum_odd,
):
    """Exp2 shifted scores -> RNE u8 pack, then FMA-accumulate unweighted sum via inv_mult."""
    im8, shift_dep = lds_load_2b128_pinned(
        tile_lds_base,
        inv_mult_off + off_base,
        inv_mult_off + off_base + 16,
        0,
        shift,
    )
    qs = ()
    for i in gl.static_range(8):
        qs += (gl.exp2(shifted_scores[i] + shift_dep),)
    packed = cvt_pk_u8_8(qs)
    im8, packed_lo = wait_dscnt_pinned8(
        im8, 0, 0, packed.to(gl.uint32).to(gl.float32, bitcast=True)
    )
    for i in gl.static_range(4):
        sum_even = gl.fma(qs[2 * i], im8[2 * i], sum_even)
        sum_odd = gl.fma(qs[2 * i + 1], im8[2 * i + 1], sum_odd)
    sched_barrier()
    return (
        pack_u32x2(packed_lo.to(gl.uint32, bitcast=True), (packed >> 32).to(gl.uint32)),
        sum_even,
        sum_odd,
    )


@gluon.jit
def load_v_half_pair(v_tile_u64, lane16, half, kp: gl.constexpr, hi_tok: gl.constexpr):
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
def rescale_accs_vopd(accs, old_weight, head_dim: gl.constexpr):
    """Wave-uniform skip-when-1.0 rescale across all pinned FP32 accumulator banks."""
    n_blocks: gl.constexpr = head_dim // 64
    out = ()
    for blk in gl.static_range(n_blocks):
        a0, a1, a2, a3 = rescale_acc32_vopd(
            accs[blk * 4 + 0],
            accs[blk * 4 + 1],
            accs[blk * 4 + 2],
            accs[blk * 4 + 3],
            old_weight,
            blk,
        )
        out += (a0, a1, a2, a3)
    return out


@gluon.jit
def pv_pair_pipelined(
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
    pv_s_mul,
    s_neg_bias,
    kp: gl.constexpr,
    has_next: gl.constexpr,
):
    """Run pipelined single-K64 PV WMMAs + 8-cycle pinned VOPD update with V prefetch."""
    v2a, v3a, v2b, v3b = load_v_half_pair(v_tile_u64, lane16, half, kp, True)
    pv0 = uint8_int8_wmma(p0, v0a, None, 0, biased_init=True)
    pv1 = uint8_int8_wmma(p0, v0b, None, 1, biased_init=True)
    pv0 = uint8_int8_wmma(p1, v1a, pv0, 0, biased_init=False)
    pv1 = uint8_int8_wmma(p1, v1b, pv1, 1, biased_init=False)
    if has_next:
        nv0a, nv1a, nv0b, nv1b = load_v_half_pair(v_tile_u64, lane16, half, kp + 1, False)
    else:
        nv0a, nv1a, nv0b, nv1b = v0a, v1a, v0b, v1b
    pv0 = uint8_int8_wmma(p2, v2a, pv0, 0, biased_init=False)
    pv1 = uint8_int8_wmma(p2, v2b, pv1, 1, biased_init=False)
    pv0 = uint8_int8_wmma(p3, v3a, pv0, 0, biased_init=False)
    pv1 = uint8_int8_wmma(p3, v3b, pv1, 1, biased_init=False)
    acc_lo = upd_acc8_debias_vopd(acc_lo, pv0, pv_s_mul, s_neg_bias, 2 * kp)
    acc_hi = upd_acc8_debias_vopd(acc_hi, pv1, pv_s_mul, s_neg_bias, 2 * kp + 1)
    with gl.amd.warp_pipeline_stage("pv", priority=3):
        pass
    return acc_lo, acc_hi, nv0a, nv1a, nv0b, nv1b


@gluon.jit
def pv_pair_paired_k128(
    p0_frags,
    p1_frags,
    v0a,
    v1a,
    v0b,
    v1b,
    v0_tile_u64,
    v1_tile_u64,
    lane16,
    half,
    acc_lo,
    acc_hi,
    current_weight,
    kp: gl.constexpr,
    has_next: gl.constexpr,
):
    """Run pipelined paired-K128 PV WMMAs (16 WMMAs -> 1 cvt+VOPD update) across 32 channels."""
    v0_2a, v0_3a, v0_2b, v0_3b = load_v_half_pair(v0_tile_u64, lane16, half, kp, True)
    pv0 = uint8_int8_wmma(p0_frags[0], v0a, None, 0, biased_init=False)
    pv1 = uint8_int8_wmma(p0_frags[0], v0b, None, 1, biased_init=False)
    pv0 = uint8_int8_wmma(p0_frags[1], v1a, pv0, 0, biased_init=False)
    pv1 = uint8_int8_wmma(p0_frags[1], v1b, pv1, 1, biased_init=False)

    v1_0a, v1_1a, v1_0b, v1_1b = load_v_half_pair(v1_tile_u64, lane16, half, kp, False)
    pv0 = uint8_int8_wmma(p0_frags[2], v0_2a, pv0, 0, biased_init=False)
    pv1 = uint8_int8_wmma(p0_frags[2], v0_2b, pv1, 1, biased_init=False)
    pv0 = uint8_int8_wmma(p0_frags[3], v0_3a, pv0, 0, biased_init=False)
    pv1 = uint8_int8_wmma(p0_frags[3], v0_3b, pv1, 1, biased_init=False)

    v1_2a, v1_3a, v1_2b, v1_3b = load_v_half_pair(v1_tile_u64, lane16, half, kp, True)
    pv0 = uint8_int8_wmma(p1_frags[0], v1_0a, pv0, 0, biased_init=False)
    pv1 = uint8_int8_wmma(p1_frags[0], v1_0b, pv1, 1, biased_init=False)
    pv0 = uint8_int8_wmma(p1_frags[1], v1_1a, pv0, 0, biased_init=False)
    pv1 = uint8_int8_wmma(p1_frags[1], v1_1b, pv1, 1, biased_init=False)

    if has_next:
        nv0a, nv1a, nv0b, nv1b = load_v_half_pair(v0_tile_u64, lane16, half, kp + 1, False)
    else:
        nv0a, nv1a, nv0b, nv1b = v0a, v1a, v0b, v1b

    pv0 = uint8_int8_wmma(p1_frags[2], v1_2a, pv0, 0, biased_init=False)
    pv1 = uint8_int8_wmma(p1_frags[2], v1_2b, pv1, 1, biased_init=False)
    pv0 = uint8_int8_wmma(p1_frags[3], v1_3a, pv0, 0, biased_init=False)
    pv1 = uint8_int8_wmma(p1_frags[3], v1_3b, pv1, 1, biased_init=False)

    acc_lo = upd_acc8_cvt_vopd(acc_lo, pv0, current_weight, 2 * kp)
    acc_hi = upd_acc8_cvt_vopd(acc_hi, pv1, current_weight, 2 * kp + 1)
    with gl.amd.warp_pipeline_stage("pv", priority=3):
        pass
    return acc_lo, acc_hi, nv0a, nv1a, nv0b, nv1b


@gluon.jit
def pv_single_tile64(
    ps_packed,
    value_base_ptr,
    tile,
    lane16,
    half,
    accs,
    old_weight,
    current_weight,
    s_neg_bias,
    head_dim: gl.constexpr,
    wide_context_offsets: gl.constexpr,
):
    """Rescale accumulators and run pipelined Single-K64 PV across all output channel pairs."""
    v_tile_off = tile.to(gl.int64 if wide_context_offsets else gl.uint32) * (head_dim * 64)
    v_tile_u64 = (value_base_ptr + v_tile_off).to(gl.pointer_type(gl.uint64))
    pv_s_mul = current_weight * GL_SCALE_2P26
    v0a, v1a, v0b, v1b = load_v_half_pair(v_tile_u64, lane16, half, 0, False)
    accs = rescale_accs_vopd(accs, old_weight, head_dim)
    sched_barrier()
    n_kpairs: gl.constexpr = head_dim // 32
    new_accs = ()
    for kp in gl.static_range(n_kpairs):
        alo, ahi, v0a, v1a, v0b, v1b = pv_pair_pipelined(
            ps_packed[0], ps_packed[1], ps_packed[2], ps_packed[3],
            v0a, v1a, v0b, v1b, v_tile_u64, lane16, half,
            accs[2 * kp], accs[2 * kp + 1], pv_s_mul, s_neg_bias,
            kp, kp + 1 < n_kpairs,
        )  # fmt: skip
        new_accs += (alo, ahi)
    return new_accs


@gluon.jit
def compute_output_row_scale(
    running_max,
    running_bias,
    denominator,
    sinks_ptr,
    head,
    stride_s,
    safe_empty: gl.constexpr,
    has_sink: gl.constexpr,
    compute_lse: gl.constexpr = False,
):
    """Compute final output normalization factor and optional natural-log LSE."""
    if safe_empty or has_sink:
        has_any = running_max != -float("inf")
        safe_denom = gl.where(has_any & (denominator != 0.0), denominator, 1.0)
        inv_denom = 1.0 / (safe_denom * 255.0)
        if has_sink:
            lse_kv_log2 = (running_max + running_bias) + gl.log2(safe_denom)
            sink_ln = gl.load(sinks_ptr + head * stride_s).to(gl.float32)
            out_scale, lse_val = fold_attention_sink_log2(lse_kv_log2, has_any, sink_ln)
            row_scale = out_scale * inv_denom
            lse = lse_val if compute_lse else row_scale
        else:
            row_scale = gl.where(has_any, inv_denom, 0.0)
            lse = (
                gl.where(
                    has_any,
                    ((running_max + running_bias) + gl.log2(safe_denom)) * GL_LN2,
                    -float("inf"),
                )
                if compute_lse
                else row_scale
            )
    else:
        row_scale = 1.0 / (gl.maximum(denominator, 1e-30) * 255.0)
        lse = row_scale
    return row_scale, lse


@gluon.jit
def store_acc8_bank(
    out_row_ptr,
    acc8,
    row_scale,
    half,
    row_ok,
    idx: gl.constexpr,
    aligned_out: gl.constexpr,
    coarse_row_ptr=None,
    gate_row_ptr=None,
    apply_coarse_residual: gl.constexpr = False,
):
    """Scale, optionally fold coarse residual, and store 8 channels as FP16, BF16, or FP32."""
    out_dtype: gl.constexpr = out_row_ptr.dtype.element_ty
    is_fp32: gl.constexpr = out_dtype == gl.float32
    col_base = idx * 16 + half * 8
    vs = ()
    for i in gl.static_range(8):
        v = acc8[i] * row_scale
        if apply_coarse_residual:
            c = gl.load(coarse_row_ptr + col_base + i)
            g = gl.load(gate_row_ptr + col_base + i, mask=row_ok, other=0.0).to(gl.float32)
            v = gl.fma(g, c, v)
        vs += (v,)
    if is_fp32:
        if aligned_out:
            out_u64 = (out_row_ptr + col_base).to(gl.pointer_type(gl.uint64))
            for j in gl.static_range(4):
                lo = vs[2 * j].to(gl.uint32, bitcast=True)
                hi = vs[2 * j + 1].to(gl.uint32, bitcast=True)
                gl.store(out_u64 + j, pack_u32x2(lo, hi), mask=row_ok)
        else:
            for i in gl.static_range(8):
                gl.store(out_row_ptr + col_base + i, vs[i], mask=row_ok)
    elif aligned_out:
        ps = ()
        for j in gl.static_range(4):
            lo = vs[2 * j].to(out_dtype).to(gl.uint16, bitcast=True).to(gl.uint32)
            hi = vs[2 * j + 1].to(out_dtype).to(gl.uint16, bitcast=True).to(gl.uint32)
            ps += (lo | (hi << 16),)
        out_u64 = (out_row_ptr + col_base).to(gl.pointer_type(gl.uint64))
        gl.store(out_u64 + 0, pack_u32x2(ps[0], ps[1]), mask=row_ok)
        gl.store(out_u64 + 1, pack_u32x2(ps[2], ps[3]), mask=row_ok)
    else:
        for i in gl.static_range(8):
            gl.store(out_row_ptr + col_base + i, vs[i].to(out_dtype), mask=row_ok)


__all__ = [
    "GL_INV_255",
    "GL_INV_MULT_EPSILON",
    "GL_LN2",
    "GL_LOG2_255",
    "GL_LOG2_SCALE_EPSILON",
    "GL_SCALE_2P26",
    "ID_SHARED",
    "add_log_and_max_8",
    "compute_output_row_scale",
    "exp_sum_pack_8_piper_lds",
    "inv_v_scale_mult",
    "load_q_regs",
    "load_v_half_pair",
    "log2_v_scale",
    "mask_8_scores",
    "max2",
    "max8",
    "pv_pair_paired_k128",
    "pv_pair_pipelined",
    "pv_single_tile64",
    "qk_pair_wmma",
    "qk_scale_tile64",
    "rescale_accs_vopd",
    "scale_pair_shift_mask_16",
    "softmax_pack_tile64",
    "stage_scale_slot_lds",
    "store_acc8_bank",
]
