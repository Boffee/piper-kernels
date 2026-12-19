"""AMD gfx1200/gfx1201 Gluon MODE 0 (1w D=128 / 2w Split-D D=256) Trellis V=1 L=11 decode."""

# Gluon JIT kernels use wide pointer signatures, and
# untyped Gluon tensor locals.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false, reportOptionalMemberAccess=false, reportUnboundVariable=false

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from piper_kernels.attention._kernels.piper._amd._wmma import int8_wmma, uint8_int8_wmma

from ...kernels._window_bounds import (
    _ID_SHARED,
    _compute_sparse_window_bounds,
    _log2_pow2,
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
    k_bpw: gl.constexpr,
    l_bits: gl.constexpr,
    s_mask,
    s_mul,
    s_3f,
    s_m32002,
    s_p0,
    s_p1,
    bank: gl.constexpr = 0,
):
    """Issue all 4 kpair K bitstream loads upfront, then decode and accumulate 128-dim QK WMMA."""
    rk0 = _load_raw_16elems_tokmajor(k_tok_bs, half, kp_base + 0, False, k_bpw)
    rk1 = _load_raw_16elems_tokmajor(k_tok_bs, half, kp_base + 1, False, k_bpw)
    rk2 = _load_raw_16elems_tokmajor(k_tok_bs, half, kp_base + 2, False, k_bpw)
    rk3 = _load_raw_16elems_tokmajor(k_tok_bs, half, kp_base + 3, True, k_bpw, is_last_half)

    k0, k1, k2, k3 = _decode_raw_16elems_tokmajor(
        rk0, half, half_u, k_bpw, l_bits, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1
    )
    qk = int8_wmma(q0a, _pack_u32x2(k0, k1), None, bank, False, True)
    qk = int8_wmma(q0b, _pack_u32x2(k2, k3), qk, bank, False, True)

    k0, k1, k2, k3 = _decode_raw_16elems_tokmajor(
        rk1, half, half_u, k_bpw, l_bits, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1
    )
    qk = int8_wmma(q1a, _pack_u32x2(k0, k1), qk, bank, False, True)
    qk = int8_wmma(q1b, _pack_u32x2(k2, k3), qk, bank, False, True)

    k0, k1, k2, k3 = _decode_raw_16elems_tokmajor(
        rk2, half, half_u, k_bpw, l_bits, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1
    )
    qk = int8_wmma(q2a, _pack_u32x2(k0, k1), qk, bank, False, True)
    qk = int8_wmma(q2b, _pack_u32x2(k2, k3), qk, bank, False, True)

    k0, k1, k2, k3 = _decode_raw_16elems_tokmajor(
        rk3, half, half_u, k_bpw, l_bits, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1
    )
    qk = int8_wmma(q3a, _pack_u32x2(k0, k1), qk, bank, False, True)
    return int8_wmma(q3b, _pack_u32x2(k2, k3), qk, bank, False, True)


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
    v_bpw: gl.constexpr,
    l_bits: gl.constexpr,
    s_mask,
    s_mul,
    s_3f,
    s_m32002,
    s_p0,
    s_p1,
):
    """Batched 4-kp V load + interleaved pair 4x4 transpose + pipelined LDS PV WMMA."""
    rv0 = _load_raw_16elems_tokmajor(v_tok_bs, half, kp_base + 0, False, v_bpw)
    rv1 = _load_raw_16elems_tokmajor(v_tok_bs, half, kp_base + 1, False, v_bpw)
    rv2 = _load_raw_16elems_tokmajor(v_tok_bs, half, kp_base + 2, False, v_bpw)
    rv3 = _load_raw_16elems_tokmajor(v_tok_bs, half, kp_base + 3, True, v_bpw, is_last_half)

    va0, va1, va2, va3 = _decode_raw_16elems_tokmajor(
        rv0, half, half_u, v_bpw, l_bits, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1
    )
    vb0, vb1, vb2, vb3 = _decode_raw_16elems_tokmajor(
        rv1, half, half_u, v_bpw, l_bits, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1
    )
    va0, va1, va2, va3, vb0, vb1, vb2, vb3 = _transpose_4x4_inreg_pair(
        va0, va1, va2, va3, vb0, vb1, vb2, vb3, sel_tr1, sel_tr2
    )
    _xor4_pack_store_pair(va0, va1, va2, va3, vb0, vb1, vb2, vb3, t_word, v_st_split, 0, 512)

    va0, va1, va2, va3 = _decode_raw_16elems_tokmajor(
        rv2, half, half_u, v_bpw, l_bits, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1
    )
    vb0, vb1, vb2, vb3 = _decode_raw_16elems_tokmajor(
        rv3, half, half_u, v_bpw, l_bits, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1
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
def _stash_meta_16(ks, vs, tok_valid, half, st_kv_addr, st_vb_addr, meta_off: gl.constexpr):
    """Stash pre-loaded K/V scales and validity bias into LDS, returning 16-token V max."""
    vb = gl.where(tok_valid, 0.0, -float("inf"))
    vm = _warp16_max_f32(vs)
    _lds_store_b32_nowait(
        st_kv_addr, gl.where(half == 0, ks, vs).to(gl.uint32, bitcast=True), meta_off
    )
    _lds_store_b32_nowait(st_vb_addr, vb.to(gl.uint32, bitcast=True), meta_off)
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
    bank: gl.constexpr,
    meta_off: gl.constexpr,
    tok_off: gl.constexpr,
    has_window: gl.constexpr,
    has_win_left: gl.constexpr,
    has_win_right: gl.constexpr,
):
    """Scale, optionally window-mask, update online softmax, and pack uint8 P for 16 tokens."""
    sc, ml = _scale_mask_8_vopd(
        qk, q_scale, ld_m0, ld_m0 + 128, meta_off, zu32, s_neginf, bank, False
    )
    if has_window:
        sc, ml = _mask_8_scores(sc, tok_off + half * 8, rel_lo, rel_hi, has_win_left, has_win_right)
    running_max, old_w, cur_w, safe_m = _online_softmax_update(running_max, ml)
    inv_vm = gl.where(vm > 0.0, 255.0 / gl.maximum(vm, 1e-30), 0.0)
    p_u64, sum_loc = _exp_sum_pack_8_lds(sc, -safe_m, ld_m0 + 64, meta_off, inv_vm, s_p400, s_p1)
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
    blk_table_ptr,  # [B, (Q,) (Hkv,) max_blocks] int32 (dummy when not is_sparse)
    num_blocks_ptr,  # [B, Q_or_1] int32 (dummy when not is_sparse or not has_num_blocks)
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
    m_pad,
    num_pool_pages,
    max_pages,
    max_blocks,
    tail_cap,
    window_left,
    window_right,
    q_offset_scalar,
    split_k,
    num_eff_heads,
    n_union_groups,
    gqa: gl.constexpr,
    pack_gqa: gl.constexpr,
    has_page_table: gl.constexpr,
    is_sparse: gl.constexpr,
    sparse_per_head: gl.constexpr,
    sparse_per_query: gl.constexpr,
    has_q_offsets: gl.constexpr,
    has_win_left: gl.constexpr,
    has_win_right: gl.constexpr,
    has_tail_len: gl.constexpr,
    block_m: gl.constexpr,
    head_dim: gl.constexpr,
    page_tok: gl.constexpr,
    k_bpw: gl.constexpr,
    v_bpw: gl.constexpr,
    l_bits: gl.constexpr,
    block_tokens: gl.constexpr = 1,
    has_num_blocks: gl.constexpr = True,
    has_union_mask: gl.constexpr = False,
    sparse_group_q: gl.constexpr = 1,
    is_fallback_m0: gl.constexpr = False,
    fallback_m_pad: gl.constexpr = 1,
    has_frozen_page_cap: gl.constexpr = False,
):
    """Unified gfx1200/gfx1201 MODE 0 decode/MTP/fallback: 1w D=128 (2 KB LDS) & 2w D=256."""
    _ = (union_mask_ptr, nb_sh, has_union_mask)
    split_d: gl.constexpr = head_dim == 256
    n_warps: gl.constexpr = 2 if split_d else 1
    threads: gl.constexpr = n_warps * 32
    tile_tok: gl.constexpr = 32
    tile_blks: gl.constexpr = tile_tok // block_tokens
    has_window: gl.constexpr = (not is_sparse) and (has_win_left or has_win_right)
    has_sparse_window: gl.constexpr = is_sparse and (has_win_left or has_win_right)
    m_blocks_per_q: gl.constexpr = (gqa + block_m - 1) // block_m
    k_wpb: gl.constexpr = (k_bpw * head_dim) // 32
    v_wpb: gl.constexpr = (v_bpw * head_dim) // 32
    blks_per_page: gl.constexpr = page_tok // block_tokens
    log2_pt: gl.constexpr = _log2_pow2(page_tok)
    log2_bt: gl.constexpr = _log2_pow2(block_tokens)
    log2_bpp: gl.constexpr = log2_pt - log2_bt

    m_block = gl.program_id(0).to(gl.int64)
    bh_eff = gl.program_id(1).to(gl.int64)
    split_id = gl.program_id(2).to(gl.int64)

    b = bh_eff // num_eff_heads
    h_eff = bh_eff % num_eff_heads
    h_kv = h_eff if pack_gqa else (h_eff // gqa)

    if is_fallback_m0:
        grp_fb = m_block // sparse_group_q
        q_loc_fb = m_block % sparse_group_q
        uc_off = (bh_eff if sparse_per_head else b) * n_union_groups + grp_fb
        if gl.load(union_cnt_ptr + uc_off).to(gl.int32) >= 0:
            return

    q_idx = (
        (m_block if (is_fallback_m0 or m_blocks_per_q == 1) else (m_block // m_blocks_per_q))
        if (is_sparse and sparse_per_query)
        else gl.zeros((), dtype=gl.int64)
    )

    layout: gl.constexpr = gl.BlockedLayout([1], [32], [n_warps], [0])
    tid = gl.arange(0, threads, layout).to(gl.int32)
    warp_id = tid >> 5
    lane = tid & 31
    lane16 = lane & 15
    half = lane >> 4
    half_u = half.to(gl.uint32)
    t4 = lane16 & 3
    g4 = lane16 >> 2

    if is_fallback_m0:
        q_row_base = grp_fb * fallback_m_pad + q_loc_fb * gqa + lane16.to(gl.int64)
    else:
        q_row_base = m_block * 16 + lane16.to(gl.int64)

    eff_max_pages = _resolve_eff_max_pages(
        num_pages_ptr, b, max_pages, is_sparse, has_frozen_page_cap
    )
    if is_sparse:
        if has_num_blocks:
            nb_off = b * nb_sb + (q_idx * nb_sq if sparse_per_query else 0)
            raw_nb = gl.load(num_blocks_ptr + nb_off).to(gl.int32)
            active_items = gl.maximum(0, gl.minimum(raw_nb, max_blocks))
        else:
            active_items = gl.zeros((), dtype=gl.int32) + max_blocks
        if has_page_table:
            active_items = gl.where(max_pages > 0, active_items, 0)
        if has_frozen_page_cap:
            active_items = gl.where(eff_max_pages > 0, active_items, 0)
        total_tiles = (active_items + tile_blks - 1) // tile_blks
    else:
        active_pages = gl.maximum(0, gl.minimum(gl.load(num_pages_ptr + b).to(gl.int32), max_pages))
        active_items = active_pages * page_tok
        total_tiles = (active_items + tile_tok - 1) // tile_tok

    sp_blk_lo, sp_rem_lo, sp_blk_hi, sp_rem_hi = _compute_sparse_window_bounds(
        b, q_idx, q_offsets_ptr, q_offset_scalar, window_left, window_right,
        has_sparse_window, has_q_offsets, has_win_left, has_win_right, block_tokens,
    )  # fmt: skip
    t_start, t_end, k_lo_clamped, k_hi_clamped = _compute_dense_window_tile_bounds(
        b, m_block, split_id, split_k, seq_q, active_items, total_tiles,
        tail_len_ptr, tail_cap, window_left, window_right, q_row_base,
        layout, threads, block_m, gqa, pack_gqa, has_window, has_tail_len,
        has_win_left, has_win_right, tile_tok,
    )  # fmt: skip

    compact_per_q: gl.constexpr = (not is_fallback_m0) and is_sparse and sparse_per_query
    out_m_step: gl.constexpr = gqa if compact_per_q else block_m
    m_out_stride = m_pad if is_fallback_m0 else ((gqa * seq_q) if pack_gqa else seq_q)
    if is_fallback_m0:
        out_m_row = q_row_base
        m_limit = gqa
    elif compact_per_q and (m_blocks_per_q > 1):
        sub_blk = m_block % m_blocks_per_q
        out_m_row = (m_block // m_blocks_per_q) * gqa + sub_blk * block_m + lane16.to(gl.int64)
        m_limit = gqa - sub_blk.to(gl.int32) * block_m
    elif compact_per_q:
        out_m_row = m_block * out_m_step + lane16.to(gl.int64)
        m_limit = gqa
    else:
        out_m_row = m_block * out_m_step + lane16.to(gl.int64)
        m_limit = m_out_stride - m_block.to(gl.int32) * block_m
    m_ok = lane16 < m_limit
    lse_split_base = (bh_eff * split_k + split_id) * m_out_stride + out_m_row
    lse_mask = ((warp_id == 0) & (half == 0) & m_ok) if split_d else ((half == 0) & m_ok)
    if t_start >= t_end:
        gl.store(
            lse_ptr + lse_split_base,
            gl.full([threads], -float("inf"), gl.float32, layout),
            mask=lse_mask,
        )
        return

    s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1, s_p400, s_neginf, s_neg_bias = _hoist_amd_consts(
        l_bits
    )

    bh_row_base = bh_eff * m_pad + q_row_base
    q_scale = gl.load(q_scale_ptr + bh_row_base)
    q_u64_ptr = q_int8_ptr.to(gl.pointer_type(gl.uint64))
    # Each warp owns 128 head dims (1w for D=128, 2w Split-D for D=256), keeping Q resident.
    q_row_u64 = (
        bh_row_base * (head_dim // 8)
        + (warp_id.to(gl.int64) * 16 if split_d else 0)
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
    smem_u32: gl.constexpr = 2048 if split_d else 512
    smem = gl.allocate_shared_memory(gl.uint32, [smem_u32], _ID_SHARED)
    smem_addr = gl.inline_asm("v_mov_b32 $0, $1;", ("=v", "v"), [smem], gl.int32, is_pure=False)
    warp_lds_base = smem_addr + (warp_id * 2048 if split_d else 0)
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

    running_max = gl.full([threads], -float("inf"), gl.float32, layout)
    running_denom = gl.zeros([threads], gl.float32, layout)

    h_k_bs_off = h_kv * (page_tok * k_wpb)
    h_v_bs_off = h_kv * (page_tok * v_wpb)
    h_meta_off = h_kv * page_tok
    pt_row = page_table_ptr + b * pt_sb
    bt_row = (
        blk_table_ptr
        + b * bt_s0
        + (h_kv * bt_s1 if (is_sparse and sparse_per_head) else 0)
        + (q_idx * bt_sq if (is_sparse and sparse_per_query) else 0)
    )
    zu32 = gl.zeros([threads], gl.uint32, layout)
    z_i32 = gl.zeros([threads], gl.int32, layout)
    o_i32 = gl.full([threads], 1, gl.int32, layout)
    t_word, sel_tr1, sel_tr2, _v_st_pair, v_st_split = _v_transpose_coords(
        t4, g4, half, warp_lds_base
    )
    kp_base = warp_id * 4 if split_d else 0
    is_last_half = (warp_id == 1) if split_d else None
    st_m0 = warp_lds_base + lane16 * 4
    st_kv_addr = gl.where(half == 0, st_m0, st_m0 + 64)
    st_vb_addr = gl.where(half == 0, st_m0 + 128, st_m0 + 192)
    ld_m0 = warp_lds_base + (half * 8) * 4

    for tile_idx in range(t_start, t_end):
        tv0, pid0, tip0, _um0 = _resolve_tile_tokens_amd(
            tile_idx, z_i32, lane16, active_items, eff_max_pages, num_pool_pages,
            bt_row, pt_row, pt_sp, bt_row, sp_blk_lo, sp_rem_lo, sp_blk_hi, sp_rem_hi,
            is_sparse, has_page_table, has_sparse_window, has_win_left, has_win_right,
            False, page_tok, log2_pt, log2_bpp, blks_per_page, tile_tok, block_tokens,
        )  # fmt: skip
        tv1, pid1, tip1, _um1 = _resolve_tile_tokens_amd(
            tile_idx, o_i32, lane16, active_items, eff_max_pages, num_pool_pages,
            bt_row, pt_row, pt_sp, bt_row, sp_blk_lo, sp_rem_lo, sp_blk_hi, sp_rem_hi,
            is_sparse, has_page_table, has_sparse_window, has_win_left, has_win_right,
            False, page_tok, log2_pt, log2_bpp, blks_per_page, tile_tok, block_tokens,
        )  # fmt: skip
        p64_0, t64_0 = pid0.to(gl.int64), tip0.to(gl.int64)
        p64_1, t64_1 = pid1.to(gl.int64), tip1.to(gl.int64)

        ks0 = gl.where(tv0, gl.load(k_scale_ptr + p64_0 * k_sc_s0 + h_meta_off + t64_0), 0.0)
        vs0 = gl.where(tv0, gl.load(v_scale_ptr + p64_0 * v_sc_s0 + h_meta_off + t64_0), 0.0)
        ks1 = gl.where(tv1, gl.load(k_scale_ptr + p64_1 * k_sc_s0 + h_meta_off + t64_1), 0.0)
        vs1 = gl.where(tv1, gl.load(v_scale_ptr + p64_1 * v_sc_s0 + h_meta_off + t64_1), 0.0)

        tile_k_base = tile_idx * tile_tok
        rel_lo = (k_lo_clamped - tile_k_base) if (has_window and has_win_left) else z_i32
        rel_hi = (k_hi_clamped - tile_k_base) if (has_window and has_win_right) else z_i32

        k_bs0 = k_bs_ptr + p64_0 * k_bs_s0 + h_k_bs_off + t64_0 * k_wpb
        k_bs1 = k_bs_ptr + p64_1 * k_bs_s0 + h_k_bs_off + t64_1 * k_wpb
        qk0 = _qk_128d_batched(
            k_bs0, half, half_u, kp_base, is_last_half,
            q0a, q0b, q1a, q1b, q2a, q2b, q3a, q3b,
            k_bpw, l_bits, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1, bank=0,
        )  # fmt: skip
        if split_d:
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
            k_bpw, l_bits, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1, bank=1,
        )  # fmt: skip
        if split_d:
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
            vm0, running_max, running_denom, 0, 0, 0, has_window, has_win_left, has_win_right,
        )  # fmt: skip
        running_max, running_denom, p1_u64, old_w1, pv_s1 = _softmax_16_step(
            qk1, q_scale, ld_m0, zu32, s_neginf, s_p400, s_p1, half, rel_lo, rel_hi,
            vm1, running_max, running_denom, 1, 256, 16, has_window, has_win_left, has_win_right,
        )  # fmt: skip

        v_bs0 = v_bs_ptr + p64_0 * v_bs_s0 + h_v_bs_off + t64_0 * v_wpb
        a00, a01, a10, a11, a20, a21, a30, a31 = _pv_128d_batched_pair(
            v_bs0, half, half_u, kp_base, is_last_half,
            p0_u64, old_w0, pv_s0, s_neg_bias,
            t_word, sel_tr1, sel_tr2, v_st_split, v_ld_lane_base,
            a00, a01, a10, a11, a20, a21, a30, a31,
            v_bpw, l_bits, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1,
        )  # fmt: skip
        v_bs1 = v_bs_ptr + p64_1 * v_bs_s0 + h_v_bs_off + t64_1 * v_wpb
        a00, a01, a10, a11, a20, a21, a30, a31 = _pv_128d_batched_pair(
            v_bs1, half, half_u, kp_base, is_last_half,
            p1_u64, old_w1, pv_s1, s_neg_bias,
            t_word, sel_tr1, sel_tr2, v_st_split, v_ld_lane_base,
            a00, a01, a10, a11, a20, a21, a30, a31,
            v_bpw, l_bits, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1,
        )  # fmt: skip
        if split_d:
            _barrier_wait()

    out_row_base = ((bh_eff * split_k + split_id) * m_out_stride + out_m_row) * head_dim

    # Zero-barrier direct store: each warp owns 128 disjoint dims (1w D=128 or 2w Split-D D=256).
    has_any = running_denom > 0.0
    inv_den = gl.where(has_any, 1.0 / gl.maximum(running_denom, 1e-30), 0.0)
    lse_val = gl.where(
        has_any, running_max + gl.log2(gl.maximum(running_denom, 1e-30)), -float("inf")
    )
    d_base = warp_id * 128 if split_d else 0
    _store_direct_acc8_pair(out_rot_ptr, out_row_base, d_base, 0, half, a00, a01, inv_den, m_ok)
    _store_direct_acc8_pair(out_rot_ptr, out_row_base, d_base, 1, half, a10, a11, inv_den, m_ok)
    _store_direct_acc8_pair(out_rot_ptr, out_row_base, d_base, 2, half, a20, a21, inv_den, m_ok)
    _store_direct_acc8_pair(out_rot_ptr, out_row_base, d_base, 3, half, a30, a31, inv_den, m_ok)
    gl.store(lse_ptr + lse_split_base, lse_val, mask=lse_mask)


__all__ = ["trellis_kv_decode_m0_amd_kernel"]
