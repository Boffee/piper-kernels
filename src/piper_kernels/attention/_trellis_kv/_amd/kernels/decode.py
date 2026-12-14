"""AMD gfx1200/gfx1201 Gluon MODE 0 (1w D=128 / 2w Split-D D=256) Trellis V=1 L=11 decode."""

# Gluon JIT kernels use uppercase constexpr conventions, wide pointer signatures, and
# untyped Gluon tensor locals.
# ruff: noqa: ARG001, N803, N806, PLR0912, PLR0915
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false, reportOptionalMemberAccess=false, reportUnboundVariable=false

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from piper_kernels.attention._kernels.piper._amd._wmma import int8_wmma, uint8_int8_wmma

from ...kernels._window_bounds import (
    _ID_SHARED,
    _compute_sparse_window_bounds,
    _resolve_eff_max_pages,
)
from ._attention_helpers import (
    _add_qk8_pinned,
    _barrier_signal,
    _barrier_wait,
    _compute_dense_window_tile_bounds,
    _decode_raw_16elems_tokmajor,
    _exp_sum_pack_8_lds,
    _hoist_amd_consts,
    _init_acc8_pinned,
    _lds_load_2u64,
    _lds_load_4u64,
    _lds_store_4u64,
    _lds_store_b32_nowait,
    _load_raw_16elems_tokmajor,
    _mask_8_scores,
    _online_softmax_update,
    _pack_u32x2,
    _resolve_tile_tokens_amd,
    _scale_mask_8_vopd,
    _swizzle_xor16_f32,
    _transpose_4x4_inreg_pair,
    _upd_acc8_vopd,
    _v_transpose_coords,
    _wait_dscnt0,
    _wait_dscnt_2u64,
    _warp16_max_f32,
    _xor4_pack_store_pair,
)


@gluon.jit
def _qk_128d_batched(
    k_tok_bs,
    half,
    half_u,
    kp_base,
    is_last_half,
    q0a,
    q0b,
    q1a,
    q1b,
    q2a,
    q2b,
    q3a,
    q3b,
    K_BPW: gl.constexpr,
    L_BITS: gl.constexpr,
    s_mask,
    s_mul,
    s_3f,
    s_m32002,
    s_p0,
    s_p1,
    BANK: gl.constexpr = 0,
):
    """Issue all 4 kpair K bitstream loads upfront, then decode and accumulate 128-dim QK WMMA."""
    rk0 = _load_raw_16elems_tokmajor(k_tok_bs, half, kp_base + 0, False, K_BPW)
    rk1 = _load_raw_16elems_tokmajor(k_tok_bs, half, kp_base + 1, False, K_BPW)
    rk2 = _load_raw_16elems_tokmajor(k_tok_bs, half, kp_base + 2, False, K_BPW)
    rk3 = _load_raw_16elems_tokmajor(k_tok_bs, half, kp_base + 3, True, K_BPW, is_last_half)

    k0, k1, k2, k3 = _decode_raw_16elems_tokmajor(
        rk0, half, half_u, K_BPW, L_BITS, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1
    )
    qk = int8_wmma(q0a, _pack_u32x2(k0, k1), None, BANK, False, True)
    qk = int8_wmma(q0b, _pack_u32x2(k2, k3), qk, BANK, False, True)

    k0, k1, k2, k3 = _decode_raw_16elems_tokmajor(
        rk1, half, half_u, K_BPW, L_BITS, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1
    )
    qk = int8_wmma(q1a, _pack_u32x2(k0, k1), qk, BANK, False, True)
    qk = int8_wmma(q1b, _pack_u32x2(k2, k3), qk, BANK, False, True)

    k0, k1, k2, k3 = _decode_raw_16elems_tokmajor(
        rk2, half, half_u, K_BPW, L_BITS, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1
    )
    qk = int8_wmma(q2a, _pack_u32x2(k0, k1), qk, BANK, False, True)
    qk = int8_wmma(q2b, _pack_u32x2(k2, k3), qk, BANK, False, True)

    k0, k1, k2, k3 = _decode_raw_16elems_tokmajor(
        rk3, half, half_u, K_BPW, L_BITS, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1
    )
    qk = int8_wmma(q3a, _pack_u32x2(k0, k1), qk, BANK, False, True)
    return int8_wmma(q3b, _pack_u32x2(k2, k3), qk, BANK, False, True)


@gluon.jit
def _pv_128d_batched_pair(
    v_tok_bs,
    half,
    half_u,
    kp_base,
    is_last_half,
    p_u64,
    old_w,
    pv_s_mul,
    s_neg_bias,
    t_word,
    sel_tr1,
    sel_tr2,
    v_st_split,
    v_ld_lane_base,
    a00,
    a01,
    a10,
    a11,
    a20,
    a21,
    a30,
    a31,
    V_BPW: gl.constexpr,
    L_BITS: gl.constexpr,
    s_mask,
    s_mul,
    s_3f,
    s_m32002,
    s_p0,
    s_p1,
):
    """Batched 4-kp V load + interleaved pair 4x4 transpose + pipelined LDS PV WMMA."""
    rv0 = _load_raw_16elems_tokmajor(v_tok_bs, half, kp_base + 0, False, V_BPW)
    rv1 = _load_raw_16elems_tokmajor(v_tok_bs, half, kp_base + 1, False, V_BPW)
    rv2 = _load_raw_16elems_tokmajor(v_tok_bs, half, kp_base + 2, False, V_BPW)
    rv3 = _load_raw_16elems_tokmajor(v_tok_bs, half, kp_base + 3, True, V_BPW, is_last_half)

    va0, va1, va2, va3 = _decode_raw_16elems_tokmajor(
        rv0, half, half_u, V_BPW, L_BITS, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1
    )
    vb0, vb1, vb2, vb3 = _decode_raw_16elems_tokmajor(
        rv1, half, half_u, V_BPW, L_BITS, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1
    )
    va0, va1, va2, va3, vb0, vb1, vb2, vb3 = _transpose_4x4_inreg_pair(
        va0, va1, va2, va3, vb0, vb1, vb2, vb3, sel_tr1, sel_tr2
    )
    _xor4_pack_store_pair(va0, va1, va2, va3, vb0, vb1, vb2, vb3, t_word, v_st_split, 0, 512)

    va0, va1, va2, va3 = _decode_raw_16elems_tokmajor(
        rv2, half, half_u, V_BPW, L_BITS, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1
    )
    vb0, vb1, vb2, vb3 = _decode_raw_16elems_tokmajor(
        rv3, half, half_u, V_BPW, L_BITS, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1
    )
    va0, va1, va2, va3, vb0, vb1, vb2, vb3 = _transpose_4x4_inreg_pair(
        va0, va1, va2, va3, vb0, vb1, vb2, vb3, sel_tr1, sel_tr2
    )
    _xor4_pack_store_pair(va0, va1, va2, va3, vb0, vb1, vb2, vb3, t_word, v_st_split, 1024, 1536)
    _wait_dscnt0()

    vt0, vt1 = _lds_load_2u64(v_ld_lane_base, 0, 256, True)
    pv0 = uint8_int8_wmma(p_u64, vt0, None, 0, biased_init=True)
    pv1 = uint8_int8_wmma(p_u64, vt1, None, 1, biased_init=True)
    vt0, vt1 = _lds_load_2u64(v_ld_lane_base, 512, 768, False)
    a00 = _upd_acc8_vopd(a00, pv0, old_w, pv_s_mul, s_neg_bias, 0)
    a01 = _upd_acc8_vopd(a01, pv1, old_w, pv_s_mul, s_neg_bias, 1)

    vt0, vt1 = _wait_dscnt_2u64(vt0, vt1, 0)
    pv0 = uint8_int8_wmma(p_u64, vt0, None, 0, biased_init=True)
    pv1 = uint8_int8_wmma(p_u64, vt1, None, 1, biased_init=True)
    vt0, vt1 = _lds_load_2u64(v_ld_lane_base, 1024, 1280, False)
    a10 = _upd_acc8_vopd(a10, pv0, old_w, pv_s_mul, s_neg_bias, 2)
    a11 = _upd_acc8_vopd(a11, pv1, old_w, pv_s_mul, s_neg_bias, 3)

    vt0, vt1 = _wait_dscnt_2u64(vt0, vt1, 0)
    pv0 = uint8_int8_wmma(p_u64, vt0, None, 0, biased_init=True)
    pv1 = uint8_int8_wmma(p_u64, vt1, None, 1, biased_init=True)
    vt0, vt1 = _lds_load_2u64(v_ld_lane_base, 1536, 1792, False)
    a20 = _upd_acc8_vopd(a20, pv0, old_w, pv_s_mul, s_neg_bias, 4)
    a21 = _upd_acc8_vopd(a21, pv1, old_w, pv_s_mul, s_neg_bias, 5)

    vt0, vt1 = _wait_dscnt_2u64(vt0, vt1, 0)
    pv0 = uint8_int8_wmma(p_u64, vt0, None, 0, biased_init=True)
    pv1 = uint8_int8_wmma(p_u64, vt1, None, 1, biased_init=True)
    a30 = _upd_acc8_vopd(a30, pv0, old_w, pv_s_mul, s_neg_bias, 6)
    a31 = _upd_acc8_vopd(a31, pv1, old_w, pv_s_mul, s_neg_bias, 7)
    return a00, a01, a10, a11, a20, a21, a30, a31


@gluon.jit
def _stash_meta_16(ks, vs, tok_valid, half, st_kv_addr, st_vb_addr, META_OFF: gl.constexpr):
    """Stash pre-loaded K/V scales and validity bias into LDS, returning 16-token V max."""
    vb = gl.where(tok_valid, 0.0, -float("inf"))
    vm = _warp16_max_f32(vs)
    _lds_store_b32_nowait(
        st_kv_addr, gl.where(half == 0, ks, vs).to(gl.uint32, bitcast=True), META_OFF
    )
    _lds_store_b32_nowait(st_vb_addr, vb.to(gl.uint32, bitcast=True), META_OFF)
    return vm


@gluon.jit
def _softmax_16_step(
    qk,
    q_scale,
    ld_m0,
    zu32,
    s_neginf,
    s_p400,
    s_p1,
    half,
    rel_lo,
    rel_hi,
    vm,
    running_max,
    running_denom,
    BANK: gl.constexpr,
    META_OFF: gl.constexpr,
    TOK_OFF: gl.constexpr,
    HAS_WINDOW: gl.constexpr,
    HAS_WIN_LEFT: gl.constexpr,
    HAS_WIN_RIGHT: gl.constexpr,
):
    """Scale, optionally window-mask, update online softmax, and pack uint8 P for 16 tokens."""
    sc, ml = _scale_mask_8_vopd(
        qk, q_scale, ld_m0, ld_m0 + 128, META_OFF, 0, zu32, zu32, s_neginf, BANK, False, 2
    )
    if HAS_WINDOW:
        sc, ml = _mask_8_scores(sc, TOK_OFF + half * 8, rel_lo, rel_hi, HAS_WIN_LEFT, HAS_WIN_RIGHT)
    running_max, old_w, cur_w, safe_m = _online_softmax_update(running_max, ml)
    inv_vm = gl.where(vm > 0.0, 255.0 / gl.maximum(vm, 1e-30), 0.0)
    p_u64, sum_loc = _exp_sum_pack_8_lds(sc, -safe_m, ld_m0 + 64, META_OFF, inv_vm, s_p400, s_p1)
    running_denom = gl.fma(running_denom, old_w, (sum_loc + _swizzle_xor16_f32(sum_loc)) * cur_w)
    pv_s = (cur_w * (vm * (1.0 / 255.0))) * 67108864.0
    return running_max, running_denom, p_u64, old_w, pv_s


@gluon.jit
def _store_direct_acc8_pair(
    out_rot_ptr,
    out_row_base,
    d_base,
    kp: gl.constexpr,
    half,
    acc_lo,
    acc_hi,
    inv_den,
    m_ok,
):
    """Zero-barrier direct global_store_b128 epilogue for one 32-dim accumulator pair."""
    d_lo = d_base + kp * 32 + half * 8
    d_hi = d_lo + 16
    base_lo = out_rot_ptr + out_row_base + d_lo
    base_hi = out_rot_ptr + out_row_base + d_hi
    gl.store(base_lo + 0, acc_lo[0] * inv_den, mask=m_ok)
    gl.store(base_lo + 1, acc_lo[1] * inv_den, mask=m_ok)
    gl.store(base_lo + 2, acc_lo[2] * inv_den, mask=m_ok)
    gl.store(base_lo + 3, acc_lo[3] * inv_den, mask=m_ok)
    gl.store(base_lo + 4, acc_lo[4] * inv_den, mask=m_ok)
    gl.store(base_lo + 5, acc_lo[5] * inv_den, mask=m_ok)
    gl.store(base_lo + 6, acc_lo[6] * inv_den, mask=m_ok)
    gl.store(base_lo + 7, acc_lo[7] * inv_den, mask=m_ok)
    gl.store(base_hi + 0, acc_hi[0] * inv_den, mask=m_ok)
    gl.store(base_hi + 1, acc_hi[1] * inv_den, mask=m_ok)
    gl.store(base_hi + 2, acc_hi[2] * inv_den, mask=m_ok)
    gl.store(base_hi + 3, acc_hi[3] * inv_den, mask=m_ok)
    gl.store(base_hi + 4, acc_hi[4] * inv_den, mask=m_ok)
    gl.store(base_hi + 5, acc_hi[5] * inv_den, mask=m_ok)
    gl.store(base_hi + 6, acc_hi[6] * inv_den, mask=m_ok)
    gl.store(base_hi + 7, acc_hi[7] * inv_den, mask=m_ok)


@gluon.jit
def trellis_kv_decode_m0_amd_kernel(
    q_int8_ptr,  # [B, H_eff, M_pad, D] int8
    q_scale_ptr,  # [B, H_eff, M_pad] fp32 (pre-scaled by sm_scale * LOG2E)
    k_bs_ptr,  # [num_pool_pages, Hkv, PAGE_TOK, K_WPB] uint32
    k_scale_ptr,  # [num_pool_pages, Hkv, PAGE_TOK] fp32
    v_bs_ptr,  # [num_pool_pages, Hkv, PAGE_TOK, V_WPB] uint32
    v_scale_ptr,  # [num_pool_pages, Hkv, PAGE_TOK] fp32
    page_table_ptr,  # [B, max_pages] int32 (dummy when not HAS_PAGE_TABLE)
    num_pages_ptr,  # [B] int32
    blk_table_ptr,  # [B, (Hkv,) (Q,) max_blocks] int32 (dummy when not IS_SPARSE_BLK4)
    num_blocks_ptr,  # [B] or [B, Q] int32 (dummy when not IS_SPARSE_BLK4)
    tail_len_ptr,  # [B] int32 (dummy when not HAS_TAIL_LEN)
    q_offsets_ptr,  # [B] int32 (dummy when not HAS_Q_OFFSETS)
    union_mask_ptr,  # unused in MODE 0
    union_cnt_ptr,  # [B, (Hkv,) n_groups] int32 (dummy when not IS_FALLBACK_M0)
    out_rot_ptr,  # [B, H_eff, split_k, M_out, D] fp32 (M_out=M_pad if IS_FALLBACK_M0 else compact)
    lse_ptr,  # [B, H_eff, split_k, M_out] fp32 (base-2 log)
    k_bs_s0,
    k_sc_s0,
    v_bs_s0,
    v_sc_s0,
    pt_sb,
    pt_sp,
    bt_s0,
    bt_s1,
    bt_sq,
    nb_sb,
    nb_sh,
    nb_sq,
    seq_q,
    M_pad,
    num_pool_pages,
    max_pages,
    max_blocks,
    tail_cap,
    window_left,
    window_right,
    q_offset_scalar,
    split_k,
    H_eff,
    n_union_groups,
    GQA: gl.constexpr,
    PACK_GQA: gl.constexpr,
    HAS_PAGE_TABLE: gl.constexpr,
    IS_SPARSE_BLK4: gl.constexpr,
    SPARSE_PER_HEAD: gl.constexpr,
    SPARSE_PER_QUERY: gl.constexpr,
    HAS_Q_OFFSETS: gl.constexpr,
    HAS_WIN_LEFT: gl.constexpr,
    HAS_WIN_RIGHT: gl.constexpr,
    HAS_TAIL_LEN: gl.constexpr,
    BLOCK_M: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    PAGE_TOK: gl.constexpr,
    K_BPW: gl.constexpr,
    V_BPW: gl.constexpr,
    L_BITS: gl.constexpr,
    HAS_UNION_MASK: gl.constexpr = False,
    SPARSE_GROUP_Q: gl.constexpr = 1,
    IS_FALLBACK_M0: gl.constexpr = False,
    FALLBACK_M_PAD: gl.constexpr = 1,
    HAS_FROZEN_PAGE_CAP: gl.constexpr = False,
):
    """Unified gfx1200/gfx1201 MODE 0 decode/MTP/fallback: 1w D=128 (2 KB LDS) & 2w D=256."""
    SPLIT_D: gl.constexpr = HEAD_DIM == 256
    NUM_WARPS: gl.constexpr = 2 if SPLIT_D else 1
    THREADS: gl.constexpr = NUM_WARPS * 32
    TILE_TOK: gl.constexpr = 32
    TILE_BLKS4: gl.constexpr = 8
    HAS_WINDOW: gl.constexpr = (not IS_SPARSE_BLK4) and (HAS_WIN_LEFT or HAS_WIN_RIGHT)
    HAS_SPARSE_WINDOW: gl.constexpr = IS_SPARSE_BLK4 and (HAS_WIN_LEFT or HAS_WIN_RIGHT)
    M_BLOCKS_PER_Q: gl.constexpr = (GQA + BLOCK_M - 1) // BLOCK_M
    K_WPB: gl.constexpr = (K_BPW * HEAD_DIM) // 32
    V_WPB: gl.constexpr = (V_BPW * HEAD_DIM) // 32
    BLKS4_PER_PAGE: gl.constexpr = PAGE_TOK // 4
    LOG2_PT: gl.constexpr = (
        2 if PAGE_TOK == 4 else (4 if PAGE_TOK == 16 else (5 if PAGE_TOK == 32 else 6))
    )
    LOG2_B4: gl.constexpr = LOG2_PT - 2

    m_block = gl.program_id(0).to(gl.int64)
    bh_eff = gl.program_id(1).to(gl.int64)
    split_id = gl.program_id(2).to(gl.int64)

    b = bh_eff // H_eff
    h_eff = bh_eff % H_eff
    h_kv = h_eff if PACK_GQA else (h_eff // GQA)

    if IS_FALLBACK_M0:
        grp_fb = m_block // SPARSE_GROUP_Q
        q_loc_fb = m_block % SPARSE_GROUP_Q
        uc_off = (bh_eff if SPARSE_PER_HEAD else b) * n_union_groups + grp_fb
        if gl.load(union_cnt_ptr + uc_off).to(gl.int32) >= 0:
            return

    q_idx = (
        (m_block if (IS_FALLBACK_M0 or M_BLOCKS_PER_Q == 1) else (m_block // M_BLOCKS_PER_Q))
        if (IS_SPARSE_BLK4 and SPARSE_PER_QUERY)
        else gl.zeros((), dtype=gl.int64)
    )

    layout: gl.constexpr = gl.BlockedLayout([1], [32], [NUM_WARPS], [0])
    tid = gl.arange(0, THREADS, layout).to(gl.int32)
    warp_id = tid >> 5
    lane = tid & 31
    lane16 = lane & 15
    half = lane >> 4
    half_u = half.to(gl.uint32)
    t4 = lane16 & 3
    g4 = lane16 >> 2

    if IS_FALLBACK_M0:
        q_row_base = grp_fb * FALLBACK_M_PAD + q_loc_fb * GQA + lane16.to(gl.int64)
    else:
        q_row_base = m_block * 16 + lane16.to(gl.int64)

    if IS_SPARSE_BLK4:
        nb_off = b * nb_sb + (q_idx * nb_sq if SPARSE_PER_QUERY else 0)
        raw_nb = gl.load(num_blocks_ptr + nb_off).to(gl.int32)
        active_items = gl.maximum(0, gl.minimum(raw_nb, max_blocks))
        if HAS_PAGE_TABLE:
            active_items = gl.where(max_pages > 0, active_items, 0)
        total_tiles = (active_items + TILE_BLKS4 - 1) // TILE_BLKS4
    else:
        active_pages = gl.maximum(0, gl.minimum(gl.load(num_pages_ptr + b).to(gl.int32), max_pages))
        active_items = active_pages * PAGE_TOK
        total_tiles = (active_items + TILE_TOK - 1) // TILE_TOK

    sp_blk_lo, sp_rem_lo, sp_blk_hi, sp_rem_hi = _compute_sparse_window_bounds(
        b, q_idx, q_offsets_ptr, q_offset_scalar, window_left, window_right,
        HAS_SPARSE_WINDOW, HAS_Q_OFFSETS, HAS_WIN_LEFT, HAS_WIN_RIGHT,
    )  # fmt: skip
    t_start, t_end, k_lo_clamped, k_hi_clamped = _compute_dense_window_tile_bounds(
        b, m_block, split_id, split_k, seq_q, active_items, total_tiles,
        tail_len_ptr, tail_cap, window_left, window_right, q_row_base,
        layout, THREADS, BLOCK_M, GQA, PACK_GQA, HAS_WINDOW, HAS_TAIL_LEN,
        HAS_WIN_LEFT, HAS_WIN_RIGHT, TILE_TOK,
    )  # fmt: skip

    s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1, s_p400, s_neginf, s_neg_bias = _hoist_amd_consts(
        L_BITS
    )

    bh_row_base = bh_eff * M_pad + q_row_base
    q_scale = gl.load(q_scale_ptr + bh_row_base)
    q_u64_ptr = q_int8_ptr.to(gl.pointer_type(gl.uint64))
    # Each warp owns 128 head dims (1w for D=128, 2w Split-D for D=256), keeping Q resident.
    q_row_u64 = (
        bh_row_base * (HEAD_DIM // 8)
        + (warp_id.to(gl.int64) * 16 if SPLIT_D else 0)
        + half.to(gl.int64) * 2
    )
    q0a = gl.load(q_u64_ptr + q_row_u64 + 0)
    q0b = gl.load(q_u64_ptr + q_row_u64 + 1)
    q1a = gl.load(q_u64_ptr + q_row_u64 + 4)
    q1b = gl.load(q_u64_ptr + q_row_u64 + 5)
    q2a = gl.load(q_u64_ptr + q_row_u64 + 8)
    q2b = gl.load(q_u64_ptr + q_row_u64 + 9)
    q3a = gl.load(q_u64_ptr + q_row_u64 + 12)
    q3b = gl.load(q_u64_ptr + q_row_u64 + 13)

    # LDS layout:
    # - D=128 (1w, 2 KB): [0..2047] per-warp meta + V-transpose (zero barriers).
    # - D=256 (2w, 8 KB): [0..4095] 2x 2 KB per-warp meta + V-transpose;
    #                     [4096..8191] bank-free SoA cross-warp QK exchange for 2x 16 tokens.
    SMEM_U32: gl.constexpr = 2048 if SPLIT_D else 512
    smem = gl.allocate_shared_memory(gl.uint32, [SMEM_U32], _ID_SHARED)
    smem_addr = gl.inline_asm("v_mov_b32 $0, $1;", ("=v", "v"), [smem], gl.int32, is_pure=False)
    warp_lds_base = smem_addr + (warp_id * 2048 if SPLIT_D else 0)
    v_ld_lane_base = warp_lds_base + lane * 8
    qk_st_my = smem_addr + 4096 + warp_id * 1024 + lane * 8
    qk_ld_other = smem_addr + 4096 + (1 - warp_id) * 1024 + lane * 8

    a00 = _init_acc8_pinned(0, tid)
    a01 = _init_acc8_pinned(1, tid)
    a10 = _init_acc8_pinned(2, tid)
    a11 = _init_acc8_pinned(3, tid)
    a20 = _init_acc8_pinned(4, tid)
    a21 = _init_acc8_pinned(5, tid)
    a30 = _init_acc8_pinned(6, tid)
    a31 = _init_acc8_pinned(7, tid)

    running_max = gl.full([THREADS], -float("inf"), gl.float32, layout)
    running_denom = gl.zeros([THREADS], gl.float32, layout)

    h_k_bs_off = h_kv * (PAGE_TOK * K_WPB)
    h_v_bs_off = h_kv * (PAGE_TOK * V_WPB)
    h_meta_off = h_kv * PAGE_TOK
    pt_row = page_table_ptr + b * pt_sb
    eff_max_pages = _resolve_eff_max_pages(
        num_pages_ptr, b, max_pages, IS_SPARSE_BLK4, HAS_FROZEN_PAGE_CAP
    )
    bt_row = (
        blk_table_ptr
        + b * bt_s0
        + (h_kv * bt_s1 if (IS_SPARSE_BLK4 and SPARSE_PER_HEAD) else 0)
        + (q_idx * bt_sq if (IS_SPARSE_BLK4 and SPARSE_PER_QUERY) else 0)
    )
    zu32 = gl.zeros([THREADS], gl.uint32, layout)
    z_i32 = gl.zeros([THREADS], gl.int32, layout)
    o_i32 = gl.full([THREADS], 1, gl.int32, layout)
    t_word, sel_tr1, sel_tr2, _v_st_pair, v_st_split = _v_transpose_coords(
        t4, g4, half, warp_lds_base
    )
    kp_base = warp_id * 4 if SPLIT_D else 0
    is_last_half = (warp_id == 1) if SPLIT_D else None
    st_m0 = warp_lds_base + lane16 * 4
    st_kv_addr = gl.where(half == 0, st_m0, st_m0 + 64)
    st_vb_addr = gl.where(half == 0, st_m0 + 128, st_m0 + 192)
    ld_m0 = warp_lds_base + (half * 8) * 4

    for tile_idx in range(t_start, t_end):
        tv0, pid0, tip0, _um0 = _resolve_tile_tokens_amd(
            tile_idx, z_i32, lane16, active_items, eff_max_pages, num_pool_pages,
            bt_row, pt_row, pt_sp, bt_row, sp_blk_lo, sp_rem_lo, sp_blk_hi, sp_rem_hi,
            IS_SPARSE_BLK4, HAS_PAGE_TABLE, HAS_SPARSE_WINDOW, HAS_WIN_LEFT, HAS_WIN_RIGHT,
            False, 2, PAGE_TOK, LOG2_PT, LOG2_B4, BLKS4_PER_PAGE, TILE_TOK,
        )  # fmt: skip
        tv1, pid1, tip1, _um1 = _resolve_tile_tokens_amd(
            tile_idx, o_i32, lane16, active_items, eff_max_pages, num_pool_pages,
            bt_row, pt_row, pt_sp, bt_row, sp_blk_lo, sp_rem_lo, sp_blk_hi, sp_rem_hi,
            IS_SPARSE_BLK4, HAS_PAGE_TABLE, HAS_SPARSE_WINDOW, HAS_WIN_LEFT, HAS_WIN_RIGHT,
            False, 2, PAGE_TOK, LOG2_PT, LOG2_B4, BLKS4_PER_PAGE, TILE_TOK,
        )  # fmt: skip
        p64_0, t64_0 = pid0.to(gl.int64), tip0.to(gl.int64)
        p64_1, t64_1 = pid1.to(gl.int64), tip1.to(gl.int64)

        ks0 = gl.where(tv0, gl.load(k_scale_ptr + p64_0 * k_sc_s0 + h_meta_off + t64_0), 0.0)
        vs0 = gl.where(tv0, gl.load(v_scale_ptr + p64_0 * v_sc_s0 + h_meta_off + t64_0), 0.0)
        ks1 = gl.where(tv1, gl.load(k_scale_ptr + p64_1 * k_sc_s0 + h_meta_off + t64_1), 0.0)
        vs1 = gl.where(tv1, gl.load(v_scale_ptr + p64_1 * v_sc_s0 + h_meta_off + t64_1), 0.0)

        tile_k_base = tile_idx * TILE_TOK
        rel_lo = (k_lo_clamped - tile_k_base) if (HAS_WINDOW and HAS_WIN_LEFT) else z_i32
        rel_hi = (k_hi_clamped - tile_k_base) if (HAS_WINDOW and HAS_WIN_RIGHT) else z_i32

        k_bs0 = k_bs_ptr + p64_0 * k_bs_s0 + h_k_bs_off + t64_0 * K_WPB
        k_bs1 = k_bs_ptr + p64_1 * k_bs_s0 + h_k_bs_off + t64_1 * K_WPB
        qk0 = _qk_128d_batched(
            k_bs0, half, half_u, kp_base, is_last_half,
            q0a, q0b, q1a, q1b, q2a, q2b, q3a, q3b,
            K_BPW, L_BITS, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1, BANK=0,
        )  # fmt: skip
        if SPLIT_D:
            _lds_store_4u64(
                qk_st_my,
                _pack_u32x2(qk0[0].to(gl.uint32), qk0[1].to(gl.uint32)),
                _pack_u32x2(qk0[2].to(gl.uint32), qk0[3].to(gl.uint32)),
                _pack_u32x2(qk0[4].to(gl.uint32), qk0[5].to(gl.uint32)),
                _pack_u32x2(qk0[6].to(gl.uint32), qk0[7].to(gl.uint32)),
                0, 256, 512, 768, False,
            )  # fmt: skip
        vm0 = _stash_meta_16(ks0, vs0, tv0, half, st_kv_addr, st_vb_addr, 0)
        vm1 = _stash_meta_16(ks1, vs1, tv1, half, st_kv_addr, st_vb_addr, 256)
        qk1 = _qk_128d_batched(
            k_bs1, half, half_u, kp_base, is_last_half,
            q0a, q0b, q1a, q1b, q2a, q2b, q3a, q3b,
            K_BPW, L_BITS, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1, BANK=1,
        )  # fmt: skip
        if SPLIT_D:
            _lds_store_4u64(
                qk_st_my,
                _pack_u32x2(qk1[0].to(gl.uint32), qk1[1].to(gl.uint32)),
                _pack_u32x2(qk1[2].to(gl.uint32), qk1[3].to(gl.uint32)),
                _pack_u32x2(qk1[4].to(gl.uint32), qk1[5].to(gl.uint32)),
                _pack_u32x2(qk1[6].to(gl.uint32), qk1[7].to(gl.uint32)),
                2048, 2304, 2560, 2816, True,
            )  # fmt: skip
            gl.barrier()
            o0_01, o0_23, o0_45, o0_67 = _lds_load_4u64(qk_ld_other, 0, 256, 512, 768, False)
            o1_01, o1_23, o1_45, o1_67 = _lds_load_4u64(qk_ld_other, 2048, 2304, 2560, 2816, True)
            _barrier_signal()
            qk0 = _add_qk8_pinned(qk0, o0_01, o0_23, o0_45, o0_67, 0)
            qk1 = _add_qk8_pinned(qk1, o1_01, o1_23, o1_45, o1_67, 1)
        else:
            _wait_dscnt0()

        running_max, running_denom, p0_u64, old_w0, pv_s0 = _softmax_16_step(
            qk0, q_scale, ld_m0, zu32, s_neginf, s_p400, s_p1, half, rel_lo, rel_hi,
            vm0, running_max, running_denom, 0, 0, 0, HAS_WINDOW, HAS_WIN_LEFT, HAS_WIN_RIGHT,
        )  # fmt: skip
        running_max, running_denom, p1_u64, old_w1, pv_s1 = _softmax_16_step(
            qk1, q_scale, ld_m0, zu32, s_neginf, s_p400, s_p1, half, rel_lo, rel_hi,
            vm1, running_max, running_denom, 1, 256, 16, HAS_WINDOW, HAS_WIN_LEFT, HAS_WIN_RIGHT,
        )  # fmt: skip

        v_bs0 = v_bs_ptr + p64_0 * v_bs_s0 + h_v_bs_off + t64_0 * V_WPB
        a00, a01, a10, a11, a20, a21, a30, a31 = _pv_128d_batched_pair(
            v_bs0, half, half_u, kp_base, is_last_half,
            p0_u64, old_w0, pv_s0, s_neg_bias,
            t_word, sel_tr1, sel_tr2, v_st_split, v_ld_lane_base,
            a00, a01, a10, a11, a20, a21, a30, a31,
            V_BPW, L_BITS, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1,
        )  # fmt: skip
        v_bs1 = v_bs_ptr + p64_1 * v_bs_s0 + h_v_bs_off + t64_1 * V_WPB
        a00, a01, a10, a11, a20, a21, a30, a31 = _pv_128d_batched_pair(
            v_bs1, half, half_u, kp_base, is_last_half,
            p1_u64, old_w1, pv_s1, s_neg_bias,
            t_word, sel_tr1, sel_tr2, v_st_split, v_ld_lane_base,
            a00, a01, a10, a11, a20, a21, a30, a31,
            V_BPW, L_BITS, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1,
        )  # fmt: skip
        if SPLIT_D:
            _barrier_wait()

    COMPACT_PER_Q: gl.constexpr = (not IS_FALLBACK_M0) and IS_SPARSE_BLK4 and SPARSE_PER_QUERY
    OUT_M_STEP: gl.constexpr = GQA if COMPACT_PER_Q else BLOCK_M
    m_out_stride = M_pad if IS_FALLBACK_M0 else ((GQA * seq_q) if PACK_GQA else seq_q)
    if IS_FALLBACK_M0:
        out_m_row = q_row_base
        m_limit = GQA
    elif COMPACT_PER_Q and (M_BLOCKS_PER_Q > 1):
        sub_blk = m_block % M_BLOCKS_PER_Q
        out_m_row = (m_block // M_BLOCKS_PER_Q) * GQA + sub_blk * BLOCK_M + lane16.to(gl.int64)
        m_limit = GQA - sub_blk.to(gl.int32) * BLOCK_M
    elif COMPACT_PER_Q:
        out_m_row = m_block * OUT_M_STEP + lane16.to(gl.int64)
        m_limit = GQA
    else:
        out_m_row = m_block * OUT_M_STEP + lane16.to(gl.int64)
        m_limit = m_out_stride - m_block.to(gl.int32) * BLOCK_M
    m_ok = lane16 < m_limit

    out_row_base = ((bh_eff * split_k + split_id) * m_out_stride + out_m_row) * HEAD_DIM
    lse_split_base = (bh_eff * split_k + split_id) * m_out_stride + out_m_row

    # Zero-barrier direct store: each warp owns 128 disjoint dims (1w D=128 or 2w Split-D D=256).
    has_any = running_denom > 0.0
    inv_den = gl.where(has_any, 1.0 / gl.maximum(running_denom, 1e-30), 0.0)
    lse_val = gl.where(
        has_any, running_max + gl.log2(gl.maximum(running_denom, 1e-30)), -float("inf")
    )
    d_base = warp_id * 128 if SPLIT_D else 0
    _store_direct_acc8_pair(out_rot_ptr, out_row_base, d_base, 0, half, a00, a01, inv_den, m_ok)
    _store_direct_acc8_pair(out_rot_ptr, out_row_base, d_base, 1, half, a10, a11, inv_den, m_ok)
    _store_direct_acc8_pair(out_rot_ptr, out_row_base, d_base, 2, half, a20, a21, inv_den, m_ok)
    _store_direct_acc8_pair(out_rot_ptr, out_row_base, d_base, 3, half, a30, a31, inv_den, m_ok)
    lse_mask = ((warp_id == 0) & (half == 0) & m_ok) if SPLIT_D else ((half == 0) & m_ok)
    gl.store(lse_ptr + lse_split_base, lse_val, mask=lse_mask)


__all__ = ["trellis_kv_decode_m0_amd_kernel"]
