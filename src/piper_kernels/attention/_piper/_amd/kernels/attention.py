"""Pure AMD RDNA4 Gluon kernel for dense Piper Attention (D=64/128/256, Q64/K64, pinned VOPD).

Architecture and codegen behavior:
- Four wave32 warps (128 threads) per Q64 tile, with 1-D lane-explicit fragments
  (`BlockedLayout([1], [32], [4], [0])`) and zero layout conversions in the hot loop.
- Accumulators stay pinned in even/odd VGPR banks `v[16:47]` (D=64), `v[16:79]` (D=128),
  or `v[16:143]` (D=256), updated in 12 VOPD cycles per 8 channels via `upd_acc8_vopd`
  over `uint8_int8_wmma(..., biased_init=True)` for all head dimensions.
- QK uses `int8_wmma(..., biased_init=True)` + VOPD de-bias for D=64/128 (exact within
  the `0x3e22f983` FP32 binade) and `biased_init=False` + int32->f32 for D=256 (where max
  dot sum +/-4.13M exceeds the biased binade).
- Q stays in registers across D=64/128/256 for standard 32-bit offsets and streams through
  L1 cache only for wide 64-bit D=256 contexts to avoid spills and preserve wave occupancy.
- Per-token `key_scale`, `value_scale * 255.0`, and `log2(value_scale)` are staged per
  512-token (8-tile) half-chunk into 8 KB LDS (`smem`), preserving full occupancy across
  D=64/128/256 with peeled interior tiles and fused `q_scale` VOPD FMAC softmax whenever
  `safe_softmax` is disabled (`window_mode in {"none", "causal"}` without LSE).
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
    f32_hi,
    f32_lo,
    init_acc8_pinned,
    lds_store_b32_nowait,
    pack_u32x2,
    sched_barrier,
    swizzle_xor16_f32,
    upd_acc8_vopd,
    wait_dscnt0,
)
from piper_kernels.attention._kernels.piper.kernels import (
    advance_tile_max,
    advance_tile_max_safe,
    fold_attention_sink_log2,
    max_propagate_nan,
)

from ...kernels import TILES_PER_CHUNK
from ._isa import (
    fmac_acc8_pinned,
    lds_load_2b128_pinned,
    prepare_qk_bank_vopd,
    vopd_fmac_max8_pinned,
    vopd_mul_pinned8,
    wait_dscnt_pinned8,
)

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
def _qk_fp32_center_bias_1d(
    q_u32_ptr, q_row_u32, key_center_ptr, q_scale, half, head_dim: gl.constexpr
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
def _add_log_and_max_8(s, lg, safe_softmax: gl.constexpr):
    """Add ``log2(v_scale)`` to scores and return 8-element max for boundary/safe paths."""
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
def _fold_value_mean_all(
    vm_u64_ptr, half, chunk_denom, accs, head_dim: gl.constexpr, safe_softmax: gl.constexpr
):
    """Fold one V1024 chunk's FP32 ``value_mean`` into all active pinned accumulator banks."""
    vm_weight = (
        gl.where(chunk_denom > 0.0, chunk_denom * 255.0, 0.0)
        if safe_softmax
        else (chunk_denom * 255.0)
    )
    out = ()
    for idx in gl.static_range(head_dim // 16):
        base = vm_u64_ptr + idx * 8 + half * 4
        vm8 = ()
        for w in gl.static_range(4):
            u64 = gl.load(base + w)
            vm8 += (f32_lo(u64), f32_hi(u64))
        out += (fmac_acc8_pinned(accs[idx], vm8, vm_weight, idx),)
    return out


@gluon.jit
def _store_acc8_bank(
    out_row_ptr, acc8, row_scale, half, row_ok, idx: gl.constexpr, aligned_out: gl.constexpr
):
    """Scale and cast one 8-channel pinned accumulator bank to FP16/BF16 output."""
    out_dtype: gl.constexpr = out_row_ptr.dtype.element_ty
    col_base = idx * 16 + half * 8
    vals = ()
    for i in gl.static_range(8):
        vals += ((acc8[i] * row_scale).to(out_dtype),)
    if aligned_out:
        ps = ()
        for j in gl.static_range(4):
            lo = vals[2 * j].to(gl.uint16, bitcast=True).to(gl.uint32)
            hi = vals[2 * j + 1].to(gl.uint16, bitcast=True).to(gl.uint32)
            ps += (lo | hi << 16,)
        out_u64 = (out_row_ptr + col_base).to(gl.pointer_type(gl.uint64))
        gl.store(out_u64 + 0, pack_u32x2(ps[0], ps[1]), mask=row_ok)
        gl.store(out_u64 + 1, pack_u32x2(ps[2], ps[3]), mask=row_ok)
    else:
        for i in gl.static_range(8):
            gl.store(out_row_ptr + col_base + i, vals[i], mask=row_ok)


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
    sm_state,
    accs,
    head_dim: gl.constexpr,
    safe_softmax: gl.constexpr,
    store_lse: gl.constexpr,
    has_sink: gl.constexpr,
    aligned_output: gl.constexpr,
):
    """Fold optional sink + LSE, divide pinned accumulators, and store output."""
    running_max, running_bias, denominator, _chunk_denom = sm_state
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
    for idx in gl.static_range(head_dim // 16):
        _store_acc8_bank(out_row_ptr, accs[idx], row_scale, half, row_ok, idx, aligned_output)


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
    has_left: gl.constexpr,
    safe_softmax: gl.constexpr,
    boundary_mode: gl.constexpr,
):
    """Run QK WMMA, hidden-LDS shifted softmax + packing, and pinned-VOPD PV for one K64 tile."""
    running_max, running_bias, denominator, chunk_denom = sm_state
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
        q_regs, q_u64_ptr, q_row_u64, key_base_ptr, tile, lane16, half, 0,
        head_dim, wide_context_offsets, q_in_reg, qk_biased,
    )  # fmt: skip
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
        q_regs, q_u64_ptr, q_row_p2, key_base_ptr, tile, lane16, half, 32,
        head_dim, wide_context_offsets, q_in_reg, qk_biased,
    )  # fmt: skip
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
    chunk_denom = gl.fma(chunk_denom, old_weight, row_sum)

    # Software-pipelined PV WMMA + 12-cycle pinned-VOPD accumulator update (priority 3).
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

    return (next_max, next_bias, denominator, chunk_denom), new_accs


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
    aligned_output: gl.constexpr = False,
):
    """Fused UINT8-P/INT8-V RDNA4 online attention with per-token Q/K scales and D=64/128/256."""
    is_causal_mode: gl.constexpr = window_mode == "causal"
    is_windowed_mode: gl.constexpr = window_mode == "windowed"
    safe_softmax: gl.constexpr = store_lse or is_windowed_mode
    peel_boundary: gl.constexpr = not safe_softmax
    q_in_reg: gl.constexpr = (head_dim <= 128) or (
        (not wide_query_offsets) and (not wide_context_offsets)
    )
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
    q_regs = (
        _load_q_regs(q_u64_ptr, q_row_u64, head_dim)
        if q_in_reg
        else (gl.zeros([128], gl.uint64, layout),)
    )

    s_p400, s_p5410, s_neg_bias = _hoist_piper_consts()

    # Pinned FP32 accumulators in v[16:47] (D=64), v[16:79] (D=128), v[16:143] (D=256).
    accs = ()
    for idx in gl.static_range(head_dim // 16):
        accs += (init_acc8_pinned(idx, tid),)

    zero_f32 = gl.zeros([128], gl.float32, layout)
    sm_state = (gl.full([128], -float("inf"), gl.float32, layout), zero_f32, zero_f32, zero_f32)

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
        sm_state = (sm_state[0], sm_state[1], sm_state[2], zero_f32)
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
                    sm_state, accs = _dense_tile_step(
                        q_regs, q_u64_ptr, q_row_u64, key_base_ptr, value_base_ptr,
                        smem_addr, q_scale_qk, k_bias, tile, tile - sub_tile_base,
                        lane16, half, k_lo_row, k_hi_row, sm_state, accs,
                        s_p400, s_p5410, s_neg_bias, False,
                        head_dim, wide_context_offsets, q_in_reg, qk_biased, False,
                        safe_softmax, "none",
                    )  # fmt: skip
                for tile in range(interior_stop, sub_t_stop):
                    sm_state, accs = _dense_tile_step(
                        q_regs, q_u64_ptr, q_row_u64, key_base_ptr, value_base_ptr,
                        smem_addr, q_scale_qk, k_bias, tile, tile - sub_tile_base,
                        lane16, half, k_lo_row, k_hi_row, sm_state, accs,
                        s_p400, s_p5410, s_neg_bias, True,
                        head_dim, wide_context_offsets, q_in_reg, qk_biased, False,
                        safe_softmax, "always",
                    )  # fmt: skip
            else:
                for tile in range(sub_t_start, sub_t_stop):
                    is_boundary = (tile + 1) * 64 > key_length
                    if is_causal_mode:
                        is_boundary = is_boundary | (tile >= first_causal_tile)
                    elif is_windowed_mode:
                        is_boundary = (
                            is_boundary | (tile < boundary_tile_lo) | (tile >= boundary_tile_hi)
                        )
                    sm_state, accs = _dense_tile_step(
                        q_regs, q_u64_ptr, q_row_u64, key_base_ptr, value_base_ptr,
                        smem_addr, q_scale_qk, k_bias, tile, tile - sub_tile_base,
                        lane16, half, k_lo_row, k_hi_row, sm_state, accs,
                        s_p400, s_p5410, s_neg_bias, is_boundary,
                        head_dim, wide_context_offsets, q_in_reg, qk_biased, is_windowed_mode,
                        safe_softmax, "dynamic",
                    )  # fmt: skip
            gl.barrier()

        vm_u64_ptr = (value_mean_ptr + (kv_batch_head * key_chunks + chunk) * head_dim).to(
            gl.pointer_type(gl.uint64)
        )
        accs = _fold_value_mean_all(vm_u64_ptr, half, sm_state[3], accs, head_dim, safe_softmax)

    output_row = (
        query_block.to(gl.int64) * 64 + q_row_local.to(gl.int64)
        if wide_query_offsets
        else query_block * 64 + q_row_local
    )
    _finalize_and_store_output(
        output_ptr, lse_ptr, sinks_ptr, batch, head, output_row, query_rows, half,
        stride_ob, stride_oh, stride_om, stride_lb, stride_lh, stride_lm, stride_s,
        sm_state, accs, head_dim, safe_softmax, store_lse, has_sink, aligned_output,
    )  # fmt: skip


__all__ = ["piper_attention_amd_kernel"]
