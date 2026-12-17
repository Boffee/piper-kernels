"""Pure AMD RDNA4 Gluon kernel for Unified K64 Sparse Piper Attention (D=64/128/256, pinned VOPD).

Architecture:
- Four wave32 warps (128 threads) per Q64 tile using 1-D lane-explicit fragments
  (``BlockedLayout([1], [32], [4], [0])``) and pinned VGPR accumulators ``v[16:47]``
  (D=64), ``v[16:79]`` (D=128), or ``v[16:143]`` (D=256).
- 8 KB LDS (``smem[2048]``) stages 8 routed K64 tiles of per-token ``key_scale``
  (``[0..511]``), ``value_scale_multiplier`` (``[512..1023]``), ``log2(value_scale)``
  (``[1024..1535]``), plus the 8 tiles' FP32 ``k_bias[64, 8]`` (``[1536..2047]``)
  computed in one 16x16 ``int8_wmma`` pass over the 2-term INT8 ``key_center``.
- Per-tile BF16 ``value_mean`` is folded straight into pinned VGPR accumulators via
  ``fmac_acc8_pinned`` right after PV (zero rebase, zero extra LDS).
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
    fmac_acc8_pinned,
    init_acc8_pinned,
    lds_load_2b128_pinned,
    lds_load_b32,
    lds_load_i32,
    lds_store_b32_nowait,
    pack_u32x2,
    prepare_qk_bank_vopd,
    sched_barrier,
    swizzle_xor16_f32,
    upd_acc8_vopd,
    vopd_fmac_max8_pinned,
    vopd_mul_pinned8,
    wait_dscnt0,
    wait_dscnt_pinned8,
)
from piper_kernels.attention._kernels.piper.kernels import (
    advance_tile_max,
    advance_tile_max_safe,
    fold_attention_sink_log2,
    max_propagate_nan,
)
from piper_kernels.attention._kernels.sparse_piper.kernels import tile_offset

from ...contracts import TILE_ROWS
from ...kernels import ATTENTION_DO_NOT_SPECIALIZE

_GL_BLOCK_N = gl.constexpr(TILE_ROWS)
_GL_LOG2_SCALE_EPSILON = gl.constexpr(math.log2(1e-7))
_GL_INV_255 = gl.constexpr(1.0 / 255.0)
_GL_SCALE_2P26 = gl.constexpr(67108864.0)
_GL_MAGIC_ROUND_ZERO = gl.constexpr(8388608.0)
_GL_MAGIC_ROUND_MAX = gl.constexpr(8388863.0)
_SMEM_MULT_OFF = gl.constexpr(2048)
_SMEM_LOG_OFF = gl.constexpr(4096)
_SMEM_KBIAS_OFF = gl.constexpr(6144)
_ID_SHARED = gl.constexpr(gl.SwizzledSharedLayout(1, 1, 1, [0]))

_AMD_DO_NOT_SPECIALIZE: tuple[str, ...] = (
    *ATTENTION_DO_NOT_SPECIALIZE,
    "query_storage_sequence_length",
    "storage_sequence_length",
    "output_sequence_length",
    "heads",
)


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
def _max8(vals, safe_softmax: gl.constexpr):
    m01 = _max2(vals[0], vals[1], safe_softmax)
    m23 = _max2(vals[2], vals[3], safe_softmax)
    m45 = _max2(vals[4], vals[5], safe_softmax)
    m67 = _max2(vals[6], vals[7], safe_softmax)
    return _max2(_max2(m01, m23, safe_softmax), _max2(m45, m67, safe_softmax), safe_softmax)


@gluon.jit
def _load_q_regs(q_u64_ptr, q_row_u64, head_dim: gl.constexpr):
    """Preload Q int8 fragments into VGPRs for D=64 (4 u64), D=128 (8 u64), or D=256 (16 u64)."""
    out = ()
    for kp in gl.static_range(head_dim // 32):
        out += (
            gl.load(q_u64_ptr + q_row_u64 + kp * 4 + 0),
            gl.load(q_u64_ptr + q_row_u64 + kp * 4 + 1),
        )
    return out


@gluon.jit
def _compute_kbias_chunk8(
    q_regs,
    q_u64_ptr,
    q_row_u64,
    key_center_ptr,
    q_scale_qk,
    s_neg_bias,
    smem_addr,
    tiles_addr,
    kv_tile_base,
    chunk_base,
    sequence_tiles,
    q_row_local,
    lane16,
    half,
    head_dim: gl.constexpr,
    q_in_reg: gl.constexpr,
    qk_biased: gl.constexpr,
    skip_dense_routing: gl.constexpr,
):
    """Compute 2-term INT8 ``k_bias[64, 8]`` in one 16x16 ``int8_wmma`` pass into LDS."""
    t_loc = lane16 & 7
    term = lane16 >> 3
    if skip_dense_routing:
        t_id = gl.minimum(chunk_base + t_loc, sequence_tiles - 1).to(gl.int64)
    else:
        t_id = lds_load_i32(tiles_addr + t_loc * 4).to(gl.int64)
    kc_row = ((kv_tile_base + t_id) * 2 + term.to(gl.int64)) * head_dim + (half * 16).to(gl.int64)
    kc_u64 = (key_center_ptr + kc_row).to(gl.pointer_type(gl.uint64))
    acc = None
    for kp in gl.static_range(head_dim // 32):
        if q_in_reg:
            qa = q_regs[2 * kp]
            qb = q_regs[2 * kp + 1]
        else:
            qa = gl.load(q_u64_ptr + q_row_u64 + kp * 4 + 0)
            qb = gl.load(q_u64_ptr + q_row_u64 + kp * 4 + 1)
        kca = gl.load(kc_u64 + kp * 4 + 0)
        kcb = gl.load(kc_u64 + kp * 4 + 1)
        acc = int8_wmma(qa, kca, acc, 0, biased_init=qk_biased)
        acc = int8_wmma(qb, kcb, acc, 0, biased_init=False)

    sc_base = tiles_addr + 64 + half * 32
    kb_dst = smem_addr + _SMEM_KBIAS_OFF + q_row_local * 32
    for t in gl.static_range(8):
        raw = (
            (
                acc[t].to(gl.float32, bitcast=True) + s_neg_bias  # pyright: ignore[reportOptionalSubscript]
            )
            if qk_biased
            else acc[t].to(gl.float32)  # pyright: ignore[reportOptionalSubscript]
        )
        term_val = raw * lds_load_b32(sc_base, t * 4)
        kb = (term_val + swizzle_xor16_f32(term_val)) * q_scale_qk
        lds_store_b32_nowait(kb_dst, kb.to(gl.uint32, bitcast=True), t * 4)
    wait_dscnt0()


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
def _mask_8_scores(
    s,
    tok_base: gl.constexpr,
    rel_hi,
    is_boundary,
    boundary_mode: gl.constexpr,
):
    """Apply upper-bound tile length or ragged-tail mask to an 8-score tuple."""
    neg_inf: gl.constexpr = -float("inf")
    out = ()
    for i in gl.static_range(8):
        in_win = (tok_base + i) <= rel_hi
        keep = in_win if boundary_mode == "always" else ((~is_boundary) | in_win)
        out += (gl.where(keep, s[i], neg_inf),)
    return out


@gluon.jit
def _add_log_and_max_8(s, lg, safe_softmax: gl.constexpr):
    """Add ``log2(v_scale)`` to scores and return 8-element max for masked/safe paths."""
    neg_inf: gl.constexpr = -float("inf")
    shifted = ()
    for i in gl.static_range(8):
        val = gl.where(s[i] != neg_inf, s[i] + lg[i], neg_inf) if safe_softmax else (s[i] + lg[i])
        shifted += (val,)
    return _max8(shifted, safe_softmax)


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
    rel_hi,
    is_boundary,
    scratch_slot: gl.constexpr,
    qk_biased: gl.constexpr,
    boundary_mode: gl.constexpr,
    safe_softmax: gl.constexpr,
    fused_q_scale: gl.constexpr,
):
    """Overlap ``ds_load_b128`` of per-token K/log scales with VOPD debias/scale across 2 banks."""
    ks0 = lds_load_2b128_pinned(tile_lds_base, off0, off0 + 16, scratch_slot)
    d0 = prepare_qk_bank_vopd(qk0, q_scale_qk, s_neg_bias, 0, qk_biased, fused_q_scale)
    ks0 = wait_dscnt_pinned8(ks0, scratch_slot, 0)
    s0 = vopd_mul_pinned8(d0, ks0, 0, scratch_slot)

    lg0 = lds_load_2b128_pinned(
        tile_lds_base, _SMEM_LOG_OFF + off0, _SMEM_LOG_OFF + off0 + 16, scratch_slot
    )
    d1 = prepare_qk_bank_vopd(qk1, q_scale_qk, s_neg_bias, 1, qk_biased, fused_q_scale)
    lg0 = wait_dscnt_pinned8(lg0, scratch_slot, 0)
    if fused_q_scale:
        m0 = vopd_fmac_max8_pinned(lg0, s0, q_scale_qk, 0, scratch_slot)
    else:
        if boundary_mode != "none":
            s0 = _mask_8_scores(s0, tok0, rel_hi, is_boundary, boundary_mode)
        m0 = _add_log_and_max_8(s0, lg0, safe_softmax)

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
            s1 = _mask_8_scores(s1, tok1, rel_hi, is_boundary, boundary_mode)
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
    m8, neg_dep = lds_load_2b128_pinned(
        tile_lds_base,
        _SMEM_MULT_OFF + off_base,
        _SMEM_MULT_OFF + off_base + 16,
        0,
        neg_block_max,
    )
    ps = ()
    for i in gl.static_range(8):
        arg = gl.fma(scores[i], q_scale_qk, neg_dep) if fused_q_scale else (scores[i] + neg_dep)
        ps += (gl.exp2(arg),)
    s_loc = ((ps[0] + ps[1]) + (ps[2] + ps[3])) + ((ps[4] + ps[5]) + (ps[6] + ps[7]))
    m8, s_loc = wait_dscnt_pinned8(m8, 0, 0, s_loc)
    rs = ()
    for i in gl.static_range(8):
        r = gl.minimum(gl.fma(ps[i], m8[i], _GL_MAGIC_ROUND_ZERO), _GL_MAGIC_ROUND_MAX).to(
            gl.uint32, bitcast=True
        )
        rs += (r,)
    lo, hi, _, _ = gl.inline_asm_elementwise(
        "v_perm_b32 $0, $5, $4, $12;\n\t"
        "v_perm_b32 $2, $7, $6, $12;\n\t"
        "v_perm_b32 $1, $9, $8, $12;\n\t"
        "v_perm_b32 $3, $11, $10, $12;\n\t"
        "v_perm_b32 $0, $2, $0, $13;\n\t"
        "v_perm_b32 $1, $3, $1, $13;",
        "=&v,=&v,=&v,=&v,v,v,v,v,v,v,v,v,s,s",
        [rs[0], rs[1], rs[2], rs[3], rs[4], rs[5], rs[6], rs[7], s_p400, s_p5410],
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
def _fold_tile_value_mean_bf16(
    vm_tile_u32, half, row_sum, accs, head_dim: gl.constexpr, safe_softmax: gl.constexpr
):
    """Fold one K64 tile's BF16 ``value_mean`` into all pinned FP32 accumulator banks."""
    vm_weight = gl.where(row_sum > 0.0, row_sum * 255.0, 0.0) if safe_softmax else (row_sum * 255.0)
    out = ()
    for idx in gl.static_range(head_dim // 16):
        base = vm_tile_u32 + idx * 8 + half * 4
        vm8 = ()
        for w in gl.static_range(4):
            u32 = gl.load(base + w)
            lo_f32 = (u32 << 16).to(gl.float32, bitcast=True)
            hi_f32 = (u32 & 0xFFFF0000).to(gl.float32, bitcast=True)
            vm8 += (lo_f32, hi_f32)
        out += (fmac_acc8_pinned(accs[idx], vm8, vm_weight, idx),)
    return out


@gluon.jit
def _sparse_tile_step(
    q_regs,
    q_u64_ptr,
    q_row_u64,
    key_base_ptr,
    value_base_ptr,
    vm_base_ptr,
    smem_addr,
    q_scale_qk,
    q_row_local,
    tile,
    local_tile,
    lane16,
    half,
    rel_hi,
    sm_state,
    accs,
    s_p400,
    s_p5410,
    s_neg_bias,
    is_boundary,
    head_dim: gl.constexpr,
    wide_context_offsets: gl.constexpr,
    q_in_reg: gl.constexpr,
    qk_biased: gl.constexpr,
    safe_softmax: gl.constexpr,
    boundary_mode: gl.constexpr,
):
    """Run QK WMMA, hidden-LDS shifted softmax + packing, pinned PV, and BF16 V-mean fold."""
    running_max, running_bias, denominator = sm_state
    scratch_slot: gl.constexpr = 1 if head_dim == 64 else (2 if head_dim == 128 else 3)
    fused_q_scale: gl.constexpr = (boundary_mode == "none") and (not safe_softmax)
    tile_lds_base = smem_addr + local_tile * 256 + half * 32

    qk0, qk1 = _qk_pair_wmma(
        q_regs, q_u64_ptr, q_row_u64, key_base_ptr, tile, lane16, half, 0,
        head_dim, wide_context_offsets, q_in_reg, qk_biased,
    )  # fmt: skip
    with gl.amd.warp_pipeline_stage("qk", priority=3):
        pass
    sa, m0, sb, m1 = _scale_pair_shift_mask_16(
        qk0, qk1, q_scale_qk, s_neg_bias, tile_lds_base, 0, 64, 0, 16,
        rel_hi, is_boundary, scratch_slot, qk_biased, boundary_mode, safe_softmax, fused_q_scale,
    )  # fmt: skip

    q_row_p2 = (
        q_row_u64
        if q_in_reg
        else gl.inline_asm_elementwise(
            "", "=v,0", [q_row_u64], dtype=q_row_u64.dtype, is_pure=False, pack=1
        )
    )

    qk2, qk3 = _qk_pair_wmma(
        q_regs, q_u64_ptr, q_row_p2, key_base_ptr, tile, lane16, half, 32,
        head_dim, wide_context_offsets, q_in_reg, qk_biased,
    )  # fmt: skip
    with gl.amd.warp_pipeline_stage("qk", priority=3):
        pass
    sc, m2, sd, m3 = _scale_pair_shift_mask_16(
        qk2, qk3, q_scale_qk, s_neg_bias, tile_lds_base, 128, 192, 32, 48,
        rel_hi, is_boundary, scratch_slot, qk_biased, boundary_mode, safe_softmax, fused_q_scale,
    )  # fmt: skip

    m_loc = _max2(_max2(m0, m1, safe_softmax), _max2(m2, m3, safe_softmax), safe_softmax)
    block_max = _max2(m_loc, swizzle_xor16_f32(m_loc), safe_softmax)
    k_bias = lds_load_b32(smem_addr + _SMEM_KBIAS_OFF + q_row_local * 32 + local_tile * 4)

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

    score_groups = (sa, sb, sc, sd)
    ps_packed = ()
    sum_locs = ()
    for g in gl.static_range(4):
        pg, sg = _exp_sum_pack_8_piper_lds(
            score_groups[g], q_scale_qk, neg_block_max, tile_lds_base, g * 64,
            s_p400, s_p5410, fused_q_scale,
        )  # fmt: skip
        with gl.amd.warp_pipeline_stage("softmax", priority=0):
            pass
        ps_packed += (pg,)
        sum_locs += (sg,)

    sum_loc = (sum_locs[0] + sum_locs[1]) + (sum_locs[2] + sum_locs[3])
    total = sum_loc + swizzle_xor16_f32(sum_loc)
    row_sum = (
        gl.where(has_block, total * current_weight, 0.0)
        if safe_softmax
        else (total * current_weight)
    )
    denominator = gl.fma(denominator, old_weight, row_sum)

    v_tile_off = tile.to(gl.int64 if wide_context_offsets else gl.uint32) * (head_dim * 64)
    v_tile_u64 = (value_base_ptr + v_tile_off).to(gl.pointer_type(gl.uint64))
    pv_s_mul = current_weight * _GL_SCALE_2P26
    v0a, v1a, v0b, v1b = _load_v_half_pair(v_tile_u64, lane16, half, 0, False)
    sched_barrier()
    n_kpairs: gl.constexpr = head_dim // 32
    new_accs = ()
    for kp in gl.static_range(n_kpairs):
        alo, ahi, v0a, v1a, v0b, v1b = _pv_pair_pipelined(
            ps_packed[0], ps_packed[1], ps_packed[2], ps_packed[3],
            v0a, v1a, v0b, v1b, v_tile_u64, lane16, half,
            accs[2 * kp], accs[2 * kp + 1], old_weight, pv_s_mul, s_neg_bias,
            kp, kp + 1 < n_kpairs,
        )  # fmt: skip
        new_accs += (alo, ahi)

    vm_tile_u32 = (vm_base_ptr + tile.to(gl.int64) * head_dim).to(gl.pointer_type(gl.uint32))
    new_accs = _fold_tile_value_mean_bf16(
        vm_tile_u32, half, row_sum, new_accs, head_dim, safe_softmax
    )

    return (next_max, next_bias, denominator), new_accs


@gluon.jit
def _store_acc8_bank_sparse(
    out_row_ptr,
    coarse_row_ptr,
    gate_row_ptr,
    acc8,
    row_scale,
    half,
    row_ok,
    idx: gl.constexpr,
    aligned_out: gl.constexpr,
    apply_coarse_residual: gl.constexpr,
):
    """Scale, fold optional coarse residual, and store 8 channels as FP16, BF16, or FP32."""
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


@gluon.jit
def _finalize_and_store_sparse_output(
    output_ptr,
    coarse_output_ptr,
    coarse_gate_ptr,
    sinks_ptr,
    batch,
    head,
    query_block,
    output_row,
    output_sequence_length,
    half,
    stride_ob,
    stride_oh,
    stride_on,
    stride_cb,
    stride_ch,
    stride_cq,
    stride_gb,
    stride_gh,
    stride_gn,
    stride_s,
    sm_state,
    accs,
    head_dim: gl.constexpr,
    safe_empty: gl.constexpr,
    apply_coarse_residual: gl.constexpr,
    has_sink: gl.constexpr,
    aligned_output: gl.constexpr,
):
    """Fold optional sink + coarse residual, divide pinned accumulators, and store output."""
    running_max, running_bias, denominator = sm_state
    row_ok = output_row < output_sequence_length
    if safe_empty or has_sink:
        has_any = running_max != -float("inf")
        safe_denom = gl.where(has_any & (denominator != 0.0), denominator, 1.0)
        inv_denom = 1.0 / (safe_denom * 255.0)
        if has_sink:
            lse_kv_log2 = (running_max + running_bias) + gl.log2(safe_denom)
            sink_ln = gl.load(sinks_ptr + head * stride_s).to(gl.float32)
            out_scale, _ = fold_attention_sink_log2(lse_kv_log2, has_any, sink_ln)
            row_scale = out_scale * inv_denom
        else:
            row_scale = gl.where(has_any, inv_denom, 0.0)
    else:
        row_scale = 1.0 / (gl.maximum(denominator, 1e-30) * 255.0)

    out_row_ptr = (
        output_ptr + batch * stride_ob + head * stride_oh + output_row.to(gl.int64) * stride_on
    )
    if apply_coarse_residual:
        coarse_row_ptr = (
            coarse_output_ptr
            + batch * stride_cb
            + head * stride_ch
            + query_block.to(gl.int64) * stride_cq
        )
        gate_row_ptr = (
            coarse_gate_ptr
            + batch * stride_gb
            + head * stride_gh
            + output_row.to(gl.int64) * stride_gn
        )
    else:
        coarse_row_ptr = coarse_output_ptr
        gate_row_ptr = coarse_gate_ptr
    for idx in gl.static_range(head_dim // 16):
        _store_acc8_bank_sparse(
            out_row_ptr,
            coarse_row_ptr,
            gate_row_ptr,
            accs[idx],
            row_scale,
            half,
            row_ok,
            idx,
            aligned_output,
            apply_coarse_residual,
        )


@gluon.jit(do_not_specialize=_AMD_DO_NOT_SPECIALIZE)
def sparse_piper_attention_amd_kernel(
    query_ptr,
    key_ptr,
    value_ptr,
    query_scale_ptr,
    key_scale_ptr,
    key_center_ptr,
    key_center_scale_ptr,
    value_scale_multiplier_ptr,
    value_mean_ptr,
    coarse_output_ptr,
    coarse_gate_ptr,
    block_lengths_ptr,
    routes_ptr,
    head_keep_blocks_ptr,
    route_head_offsets_ptr,
    output_ptr,
    query_block_offset,
    global_query_block_offset,
    query_storage_sequence_length,
    storage_sequence_length,
    logical_sequence_length,
    output_sequence_length,
    sparse_key_blocks,
    sparse_query_blocks,
    stride_rb,
    stride_rq,
    stride_rr,
    stride_ob,
    stride_oh,
    stride_on,
    stride_cb,
    stride_ch,
    stride_cq,
    stride_gb,
    stride_gh,
    stride_gn,
    heads,
    query_heads_per_kv_head: gl.constexpr,
    head_dim: gl.constexpr,
    wide_query_offsets: gl.constexpr,
    wide_context_offsets: gl.constexpr,
    mask_block_lengths: gl.constexpr,
    mask_ragged_tail: gl.constexpr,
    has_dense_query_suffix: gl.constexpr,
    apply_coarse_residual: gl.constexpr,
    skip_dense_routing: gl.constexpr,
    aligned_output: gl.constexpr,
    sinks_ptr=None,
    stride_s=0,
    has_sink: gl.constexpr = False,
    route_counts_ptr=None,
    stride_rh=0,
    stride_cnt_b=0,
    stride_cnt_h=0,
    stride_cnt_q=0,
    route_head_group_size: gl.constexpr = 1,
    per_query_routes: gl.constexpr = False,
):
    """Run Unified K64 Sparse Piper Attention on AMD RDNA4 via pinned-VOPD WMMA."""
    gl.static_assert(
        head_dim == 64 or head_dim == 128 or head_dim == 256  # noqa: PLR1714
    )
    q_in_reg: gl.constexpr = (head_dim <= 128) or (
        (not wide_query_offsets) and (not wide_context_offsets)
    )
    qk_biased: gl.constexpr = head_dim <= 128
    boundary_mode: gl.constexpr = (
        "always" if mask_block_lengths else ("dynamic" if mask_ragged_tail else "none")
    )
    safe_softmax: gl.constexpr = mask_block_lengths or mask_ragged_tail or per_query_routes
    offset_type: gl.constexpr = gl.int64 if wide_context_offsets else gl.int32
    q_off_type: gl.constexpr = gl.int64 if wide_query_offsets else gl.int32

    local_query_block = gl.program_id(0)
    head = gl.program_id(1).to(gl.int64)
    batch = gl.program_id(2).to(gl.int64)
    query_block = query_block_offset + local_query_block
    global_query_block = global_query_block_offset + local_query_block
    batch_head = batch * heads + head
    kv_batch_head = batch * (heads // query_heads_per_kv_head) + head // query_heads_per_kv_head

    if per_query_routes:
        route_head = head // route_head_group_size
        route_base = (
            routes_ptr
            + batch * stride_rb
            + route_head * stride_rh
            + query_block.to(gl.int64) * stride_rq
        )
        routed_sparse_tile_count = gl.load(
            route_counts_ptr
            + batch * stride_cnt_b
            + route_head * stride_cnt_h
            + query_block.to(gl.int64) * stride_cnt_q
        )
        if has_dense_query_suffix:
            use_sparse_routes = global_query_block < sparse_query_blocks
            selected_sparse_tile_count = gl.where(
                use_sparse_routes,
                routed_sparse_tile_count,
                sparse_key_blocks,
            )
        else:
            use_sparse_routes = True
            selected_sparse_tile_count = routed_sparse_tile_count
    elif skip_dense_routing:
        route_base = routes_ptr
        routed_sparse_tile_count = sparse_key_blocks
        selected_sparse_tile_count = sparse_key_blocks
        use_sparse_routes = False
    else:
        route_head_offset = gl.load(route_head_offsets_ptr + head)
        route_base = (
            routes_ptr
            + batch * stride_rb
            + query_block.to(gl.int64) * stride_rq
            + route_head_offset.to(gl.int64) * stride_rr
        )
        routed_sparse_tile_count = gl.load(head_keep_blocks_ptr + head)
        if has_dense_query_suffix:
            use_sparse_routes = global_query_block < sparse_query_blocks
            selected_sparse_tile_count = gl.where(
                use_sparse_routes,
                routed_sparse_tile_count,
                sparse_key_blocks,
            )
        else:
            use_sparse_routes = True
            selected_sparse_tile_count = routed_sparse_tile_count

    sequence_tiles = storage_sequence_length // _GL_BLOCK_N
    dense_tile_count = sequence_tiles - sparse_key_blocks
    tile_count = selected_sparse_tile_count + dense_tile_count

    layout: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0])
    tid = gl.arange(0, 128, layout).to(gl.int32)
    warp_id = tid >> 5
    lane = tid & 31
    lane16 = lane & 15
    half = lane >> 4
    q_row_local = warp_id * 16 + lane16

    s_p400, s_p5410, s_neg_bias = _hoist_piper_consts()

    accs = ()
    for idx in gl.static_range(head_dim // 16):
        accs += (init_acc8_pinned(idx, tid),)

    zero_f32 = gl.zeros([128], gl.float32, layout)
    sm_state = (gl.full([128], -float("inf"), gl.float32, layout), zero_f32, zero_f32)

    if tile_count > 0:
        query_base_ptr = query_ptr + batch_head * query_storage_sequence_length * head_dim
        q_row_stored = query_block.to(q_off_type) * 64 + q_row_local.to(q_off_type)
        q_scale = gl.load(
            query_scale_ptr + batch_head * query_storage_sequence_length + q_row_stored.to(gl.int64)
        )
        q_scale_qk = (q_scale * _GL_SCALE_2P26) if qk_biased else q_scale
        q_u64_ptr = query_base_ptr.to(gl.pointer_type(gl.uint64))
        q_row_u64 = q_row_stored * (head_dim // 8) + (half * 2).to(q_off_type)
        q_regs = (
            _load_q_regs(q_u64_ptr, q_row_u64, head_dim)
            if q_in_reg
            else (gl.zeros([128], gl.uint64, layout),)
        )

        key_base_ptr = key_ptr + kv_batch_head * storage_sequence_length * head_dim
        value_base_ptr = value_ptr + kv_batch_head * storage_sequence_length * head_dim
        key_scale_base_ptr = key_scale_ptr + kv_batch_head * storage_sequence_length
        multiplier_base_ptr = value_scale_multiplier_ptr + kv_batch_head * storage_sequence_length
        kv_tile_base = kv_batch_head * sequence_tiles.to(gl.int64)
        vm_base_ptr = value_mean_ptr + kv_tile_base * head_dim

        # 8 KB LDS: [0..511]=key_scale, [512..1023]=v_mult, [1024..1535]=log2(v_scale),
        #           [1536..2047]=k_bias[64, 8].
        smem = gl.allocate_shared_memory(gl.uint32, [2048], _ID_SHARED)
        smem_addr = gl.inline_asm("v_mov_b32 $0, $1;", ("=v", "v"), [smem], gl.int32, is_pure=False)
        # 512 B conflict-free chunk scratch: [0..7]=tile_ids, [8..15]=block_lengths,
        # [16..23]=kcs_term0, [24..31]=kcs_term1.
        tiles_smem = gl.allocate_shared_memory(gl.uint32, [128], _ID_SHARED)
        tiles_addr = gl.inline_asm(
            "v_mov_b32 $0, $1;", ("=v", "v"), [tiles_smem], gl.int32, is_pure=False
        )

        t_slot = tid & 7
        t_group = tid >> 3
        st_addr = smem_addr + tid * 4
        tail_hi = (
            (logical_sequence_length - (sequence_tiles - 1) * _GL_BLOCK_N - 1) - half * 8
            if mask_ragged_tail
            else gl.zeros([128], gl.int32, layout)
        )

        num_chunks = gl.cdiv(tile_count, 8)
        for chunk in range(num_chunks):
            chunk_base = chunk * 8
            pos_c = gl.minimum(chunk_base + t_slot, tile_count - 1)
            if skip_dense_routing:
                t_id = pos_c
            else:
                t_id = tile_offset(
                    route_base,
                    pos_c,
                    routed_sparse_tile_count,
                    selected_sparse_tile_count,
                    sparse_key_blocks,
                    stride_rr,
                    use_sparse_routes,
                    per_query_routes,
                )
            val_u32 = t_id.to(gl.uint32)
            if mask_block_lengths:
                bl = gl.load(block_lengths_ptr + t_id.to(gl.int64), mask=t_group == 1, other=64)
                val_u32 = gl.where(t_group == 1, (bl - 1).to(gl.uint32), val_u32)
            kcs0 = gl.load(
                key_center_scale_ptr + (kv_tile_base + t_id.to(gl.int64)) * 2 + 0,
                mask=t_group == 2,
                other=0.0,
            ).to(gl.uint32, bitcast=True)
            kcs1 = gl.load(
                key_center_scale_ptr + (kv_tile_base + t_id.to(gl.int64)) * 2 + 1,
                mask=t_group == 3,
                other=0.0,
            ).to(gl.uint32, bitcast=True)
            val_u32 = gl.where(t_group == 2, kcs0, val_u32)
            val_u32 = gl.where(t_group == 3, kcs1, val_u32)
            lds_store_b32_nowait(tiles_addr + tid * 4, val_u32, 0)
            wait_dscnt0()
            gl.barrier()

            # Stage 8 tiles x 64 tokens of per-token key_scale, v_mult, and log2(v_scale).
            tok_in_tile = tid & 63
            tile_half = tid >> 6
            for step in gl.static_range(4):
                loc_t = step * 2 + tile_half
                if skip_dense_routing:
                    st_tile = gl.minimum(chunk_base + loc_t, sequence_tiles - 1)
                else:
                    st_tile = lds_load_i32(tiles_addr + loc_t * 4)
                tok_off = st_tile.to(offset_type) * 64 + tok_in_tile.to(offset_type)
                ks_val = gl.load(key_scale_base_ptr + tok_off)
                mult_val = gl.load(multiplier_base_ptr + tok_off)
                raw_v_scale = mult_val * _GL_INV_255
                log_val = gl.where(raw_v_scale == 0.0, _GL_LOG2_SCALE_EPSILON, gl.log2(raw_v_scale))
                lds_store_b32_nowait(st_addr, ks_val.to(gl.uint32, bitcast=True), step * 512)
                lds_store_b32_nowait(
                    st_addr, mult_val.to(gl.uint32, bitcast=True), _SMEM_MULT_OFF + step * 512
                )
                lds_store_b32_nowait(
                    st_addr, log_val.to(gl.uint32, bitcast=True), _SMEM_LOG_OFF + step * 512
                )

            _compute_kbias_chunk8(
                q_regs,
                q_u64_ptr,
                q_row_u64,
                key_center_ptr,
                q_scale_qk,
                s_neg_bias,
                smem_addr,
                tiles_addr,
                kv_tile_base,
                chunk_base,
                sequence_tiles,
                q_row_local,
                lane16,
                half,
                head_dim,
                q_in_reg,
                qk_biased,
                skip_dense_routing,
            )
            gl.barrier()

            chunk_end = gl.minimum(chunk_base + 8, tile_count)
            for pos in range(chunk_base, chunk_end):
                loc = pos - chunk_base
                cur_tile = pos if skip_dense_routing else lds_load_i32(tiles_addr + loc * 4)
                if mask_block_lengths:
                    rel_hi = lds_load_i32(tiles_addr + 32 + loc * 4) - half * 8
                    is_boundary = False
                elif mask_ragged_tail:
                    rel_hi = tail_hi
                    is_boundary = cur_tile == (sequence_tiles - 1)
                else:
                    rel_hi = tail_hi
                    is_boundary = False
                sm_state, accs = _sparse_tile_step(
                    q_regs,
                    q_u64_ptr,
                    q_row_u64,
                    key_base_ptr,
                    value_base_ptr,
                    vm_base_ptr,
                    smem_addr,
                    q_scale_qk,
                    q_row_local,
                    cur_tile,
                    loc,
                    lane16,
                    half,
                    rel_hi,
                    sm_state,
                    accs,
                    s_p400,
                    s_p5410,
                    s_neg_bias,
                    is_boundary,
                    head_dim,
                    wide_context_offsets,
                    q_in_reg,
                    qk_biased,
                    safe_softmax,
                    boundary_mode,
                )
            gl.barrier()

        gl.inline_asm("", ("v", "v"), [smem, tiles_smem], (), is_pure=False)

    output_row = (
        local_query_block.to(gl.int64) * 64 + q_row_local.to(gl.int64)
        if wide_query_offsets
        else local_query_block * 64 + q_row_local
    )
    _finalize_and_store_sparse_output(
        output_ptr,
        coarse_output_ptr,
        coarse_gate_ptr,
        sinks_ptr,
        batch,
        head,
        query_block,
        output_row,
        output_sequence_length,
        half,
        stride_ob,
        stride_oh,
        stride_on,
        stride_cb,
        stride_ch,
        stride_cq,
        stride_gb,
        stride_gh,
        stride_gn,
        stride_s,
        sm_state,
        accs,
        head_dim,
        per_query_routes,
        apply_coarse_residual,
        has_sink,
        aligned_output,
    )


__all__ = ["sparse_piper_attention_amd_kernel"]
