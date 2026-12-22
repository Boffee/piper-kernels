"""AMD gfx1200/gfx1201 Gluon MODE 1 (cooperative multi-warp) Trellis V=1 L=11 prefill kernel."""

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
    _barrier_signal,
    _barrier_wait,
    _compute_dense_window_tile_bounds,
    _decode_k4_16_dot4,
    _exp_sum_pack_8_lds,
    _gload_b128_u32x4,
    _hoist_amd_consts,
    _init_acc8_pinned,
    _lds_load_4u32,
    _lds_load_quad_256,
    _lds_store_b32_nowait,
    _lds_store_pair_256_nowait,
    _load_decode_16elems_tokmajor,
    _mask_8_scores,
    _online_softmax_update,
    _pack_f32x2,
    _pack_u32x2,
    _resolve_tile_tokens_amd,
    _scale_mask_8_vopd,
    _sched_barrier,
    _swizzle4_nowait,
    _swizzle_xor16_f32,
    _swizzle_xor16_u32,
    _transpose_4x4_inreg_single,
    _upd_acc8_vopd,
    _v_transpose_coords,
    _wait_dscnt0,
    _wait_dscnt_4u64,
    _wait_perm4,
    _warp16_max_f32,
    _xor4_pack_store_pair,
    _xor4_pack_store_single,
)

_VS_LDS_OFF = gl.constexpr(256)
_AUX_LDS_OFF = gl.constexpr(512)
_UM_LDS_OFF = gl.constexpr(768)


@gluon.jit
def _store_tile_meta_m1(st_m1, st_um, half, k_sc_tok, v_sc_tok, um_or_vb, v_wmax):
    """Stage k_scale, v_scale, union-mask/valid-bias, and warp v_max into disjoint META LDS."""
    _lds_store_b32_nowait(
        gl.where(half == 0, st_m1, st_m1 + _VS_LDS_OFF),
        gl.where(half == 0, k_sc_tok, v_sc_tok).to(gl.uint32, bitcast=True),
    )
    _lds_store_b32_nowait(
        gl.where(half == 0, st_um, st_m1 + _AUX_LDS_OFF),
        gl.where(half == 0, um_or_vb, v_wmax.to(gl.uint32, bitcast=True)),
    )


@gluon.jit
def _load_b128_pair_k4(
    tok_bs,
    w_kp,
    half,
    pair_i: gl.constexpr,
    n_w_kp: gl.constexpr,
    n_kp_per_warp: gl.constexpr,
):
    """Load 2 kps of 4-bpw bitstream via ONE global_load_b128 + 1 masked overlap/wrap load."""
    kp0_w = (w_kp * n_kp_per_warp + pair_i * 2) * 4
    r0, r1, r2, r3 = _gload_b128_u32x4(tok_bs, kp0_w + half * 4)
    if pair_i == (n_kp_per_warp // 2) - 1:
        if n_w_kp == 1:
            wn = gl.load(tok_bs, mask=half == 1, other=0)
        else:
            is_last_half = (w_kp == (n_w_kp - 1)) & (half == 1)
            wrap_off = gl.where(is_last_half, 0, kp0_w + 8)
            wn = gl.load(tok_bs + wrap_off, mask=half == 1, other=0)
    else:
        wn = gl.load(tok_bs + kp0_w + 8, mask=half == 1, other=0)
    return r0, r1, r2, r3, wn


@gluon.jit
def _decode_k_pair_k4(
    kr0, kr1, kr2, kr3, k_wn, half, l_bits: gl.constexpr, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1
):
    kp00, kp01, kp02, kp03 = _decode_k4_16_dot4(
        kr0, kr1, kr2, l_bits, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1
    )
    kr4 = gl.where(half == 0, _swizzle_xor16_u32(kr0), k_wn)
    kp10, kp11, kp12, kp13 = _decode_k4_16_dot4(
        kr2, kr3, kr4, l_bits, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1
    )
    return kp00, kp01, kp02, kp03, kp10, kp11, kp12, kp13


@gluon.jit
def _decode_transpose_v_pair_k4(
    vr0,
    vr1,
    vr2,
    vr3,
    v_wn,
    half,
    sel_tr1,
    sel_tr2,
    l_bits: gl.constexpr,
    s_mask,
    s_mul,
    s_3f,
    s_m32002,
    s_p0,
    s_p1,
):
    """Decode & interleaved 4x4 in-register transpose for a 2-kp 4-bpw V slice."""
    vr4 = gl.where(half == 0, _swizzle_xor16_u32(vr0), v_wn)
    va0, va1, va2, va3 = _decode_k4_16_dot4(
        vr0, vr1, vr2, l_bits, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1
    )
    ta0, ta1, ta2, ta3 = _swizzle4_nowait(va0, va1, va2, va3, "0x041f")
    vb0, vb1, vb2, vb3 = _decode_k4_16_dot4(
        vr2, vr3, vr4, l_bits, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1
    )
    tb0, tb1, tb2, tb3 = _swizzle4_nowait(vb0, vb1, vb2, vb3, "0x041f")
    va0, va1, va2, va3 = _wait_perm4(ta0, ta1, ta2, ta3, va0, va1, va2, va3, sel_tr1, 4)
    ta0, ta1, ta2, ta3 = _swizzle4_nowait(va0, va1, va2, va3, "0x081f")
    vb0, vb1, vb2, vb3 = _wait_perm4(tb0, tb1, tb2, tb3, vb0, vb1, vb2, vb3, sel_tr1, 4)
    tb0, tb1, tb2, tb3 = _swizzle4_nowait(vb0, vb1, vb2, vb3, "0x081f")
    va0, va1, va2, va3 = _wait_perm4(ta0, ta1, ta2, ta3, va0, va1, va2, va3, sel_tr2, 4)
    vb0, vb1, vb2, vb3 = _wait_perm4(tb0, tb1, tb2, tb3, vb0, vb1, vb2, vb3, sel_tr2, 0)
    return va0, va1, va2, va3, vb0, vb1, vb2, vb3


@gluon.jit
def _qk_pass_m1(
    k_ld_lane_base,
    q_u64_ptr,
    q_row_u64,
    lds_off: gl.constexpr,
    signal_after_load: gl.constexpr,
    n_kpairs: gl.constexpr,
    q_in_reg: gl.constexpr,
    q_regs,
):
    """Zero-copy 2-bank QK WMMA pass over D=128 or D=256 with double-buffered LDS pipelining."""
    ka, kb, kc, kd = _lds_load_quad_256(k_ld_lane_base, lds_off)
    a0 = None
    a1 = None
    for kp in gl.static_range(n_kpairs):
        if q_in_reg:
            qa = q_regs[kp * 2]
            qb = q_regs[kp * 2 + 1]
        else:
            qa = gl.load(q_u64_ptr + q_row_u64 + kp * 4 + 0)
            qb = gl.load(q_u64_ptr + q_row_u64 + kp * 4 + 1)
        if kp < n_kpairs - 1:
            nka, nkb, nkc, nkd = _lds_load_quad_256(k_ld_lane_base, lds_off + (kp + 1) * 2048)
            ka, kb, kc, kd = _wait_dscnt_4u64(ka, kb, kc, kd, 4)
        else:
            ka, kb, kc, kd = _wait_dscnt_4u64(ka, kb, kc, kd)
            if signal_after_load:
                _barrier_signal()
        a0 = int8_wmma(qa, ka, a0, 0, False, True)
        a0 = int8_wmma(qb, kb, a0, 0, False, True)
        a1 = int8_wmma(qa, kc, a1, 1, False, True)
        a1 = int8_wmma(qb, kd, a1, 1, False, True)
        if kp < n_kpairs - 1:
            ka, kb, kc, kd = nka, nkb, nkc, nkd
    return a0, a1


@gluon.jit
def _stage_k_generic_m1(
    k_tok_bs,
    k_st_split,
    w_kp,
    half,
    half_u,
    n_w_kp: gl.constexpr,
    n_kp_per_warp: gl.constexpr,
    k_bpw: gl.constexpr,
    l_bits: gl.constexpr,
    s_mask,
    s_mul,
    s_3f,
    s_m32002,
    s_p0,
    s_p1,
):
    """Cooperatively decode and stage K slices into LDS for generic (non-b128) rates."""
    for loc in gl.static_range(n_kp_per_warp):
        kp_i = w_kp * n_kp_per_warp + loc
        last_m = (w_kp == (n_w_kp - 1)) if ((loc == n_kp_per_warp - 1) and n_w_kp > 1) else None
        kp0, kp1, kp2, kp3 = _load_decode_16elems_tokmajor(
            k_tok_bs, half, half_u, kp_i, loc == n_kp_per_warp - 1,
            k_bpw, l_bits, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1,
            last_lane_mask=last_m,
        )  # fmt: skip
        _lds_store_pair_256_nowait(
            k_st_split, _pack_u32x2(kp0, kp1), _pack_u32x2(kp2, kp3), loc * 2048
        )
        _sched_barrier()


@gluon.jit
def _stage_v_generic_m1(
    v_tok_bs,
    v_st_split,
    w_kp,
    half,
    half_u,
    t_word,
    sel_tr1,
    sel_tr2,
    wait_before_first_store: gl.constexpr,
    n_w_kp: gl.constexpr,
    n_kp_per_warp: gl.constexpr,
    v_bpw: gl.constexpr,
    l_bits: gl.constexpr,
    s_mask,
    s_mul,
    s_3f,
    s_m32002,
    s_p0,
    s_p1,
):
    """Cooperatively decode, 4x4 transpose, and stage V slices into LDS for generic rates."""
    for loc in gl.static_range(n_kp_per_warp):
        kp_v = w_kp * n_kp_per_warp + loc
        last_m = (w_kp == (n_w_kp - 1)) if ((loc == n_kp_per_warp - 1) and n_w_kp > 1) else None
        va0, va1, va2, va3 = _load_decode_16elems_tokmajor(
            v_tok_bs, half, half_u, kp_v, loc == n_kp_per_warp - 1,
            v_bpw, l_bits, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1,
            last_lane_mask=last_m,
        )  # fmt: skip
        va0, va1, va2, va3 = _transpose_4x4_inreg_single(va0, va1, va2, va3, sel_tr1, sel_tr2)
        if wait_before_first_store and (loc == 0):
            _barrier_wait()
        _xor4_pack_store_single(va0, va1, va2, va3, t_word, v_st_split, loc * 2048)
        _sched_barrier()


@gluon.jit
def _prefetch_sparse_bt_um(
    tile_idx,
    tok_in_tile,
    active_items,
    blk_lim,
    bt_row,
    um_row,
    has_union_mask: gl.constexpr,
    block_tokens: gl.constexpr,
):
    """Issue sparse block-table (and optional union-mask) loads for ``tile_idx``."""
    tile_blks: gl.constexpr = 64 // block_tokens
    log2_bt: gl.constexpr = _log2_pow2(block_tokens)
    blk_slot = tile_idx * tile_blks + (tok_in_tile if log2_bt == 0 else (tok_in_tile >> log2_bt))
    in_blks = blk_slot < active_items
    safe_slot = gl.minimum(blk_slot, blk_lim)
    raw_blk = gl.load(bt_row + safe_slot.to(gl.int64)).to(gl.int32)
    if has_union_mask:
        tok_in_blk = 0 if block_tokens == 1 else (tok_in_tile & (block_tokens - 1))
        um_word_idx = safe_slot * block_tokens + tok_in_blk
        raw_um = gl.load(um_row + um_word_idx.to(gl.int64)).to(gl.uint32)
    else:
        raw_um = gl.zeros(tok_in_tile.shape, gl.uint32, tok_in_tile.type.layout)
    return in_blks, raw_blk, raw_um


@gluon.jit
def _prefetch_sparse_pt(
    in_blks,
    raw_blk,
    max_pages,
    pg_lim,
    pt_row,
    pt_sp,
    log2_bpp: gl.constexpr,
):
    """Resolve logical page and issue page-table load for a prefetched sparse block."""
    blk_ok = in_blks & (raw_blk >= 0)
    blk_nn = gl.where(blk_ok, raw_blk, 0)
    logical_p = blk_nn if log2_bpp == 0 else (blk_nn >> log2_bpp)
    lp_ok = blk_ok & (logical_p < max_pages)
    raw_page = gl.load(pt_row + gl.minimum(logical_p, pg_lim).to(gl.int64) * pt_sp).to(gl.int32)
    return blk_nn, lp_ok, raw_page


@gluon.jit
def _store_acc8_tuple_out(
    out_rot_ptr, out_row_base, acc_lo, acc_hi, inv_den, half, kp: gl.constexpr
):
    """Store 2x8 pinned acc tuples via packed 64-bit global stores."""
    out_u64 = (
        out_rot_ptr.to(gl.pointer_type(gl.uint64))
        + (out_row_base >> 1)
        + kp * 16
        + half.to(gl.int64) * 4
    )
    gl.store(out_u64 + 0, _pack_f32x2(acc_lo[0] * inv_den, acc_lo[1] * inv_den))
    gl.store(out_u64 + 1, _pack_f32x2(acc_lo[2] * inv_den, acc_lo[3] * inv_den))
    gl.store(out_u64 + 2, _pack_f32x2(acc_lo[4] * inv_den, acc_lo[5] * inv_den))
    gl.store(out_u64 + 3, _pack_f32x2(acc_lo[6] * inv_den, acc_lo[7] * inv_den))
    gl.store(out_u64 + 8, _pack_f32x2(acc_hi[0] * inv_den, acc_hi[1] * inv_den))
    gl.store(out_u64 + 9, _pack_f32x2(acc_hi[2] * inv_den, acc_hi[3] * inv_den))
    gl.store(out_u64 + 10, _pack_f32x2(acc_hi[4] * inv_den, acc_hi[5] * inv_den))
    gl.store(out_u64 + 11, _pack_f32x2(acc_hi[6] * inv_den, acc_hi[7] * inv_den))
    _sched_barrier()


@gluon.jit
def trellis_kv_prefill_m1_amd_kernel(  # noqa: C901 - multi-mode Gluon prefill kernel
    q_int8_ptr,  # [B, H_eff, M_pad, D] int8
    q_scale_ptr,  # [B, H_eff, M_pad] fp32 (pre-scaled by sm_scale * LOG2E)
    k_bs_ptr,  # [num_pool_pages, Hkv, PAGE_TOK, K_WPB] uint32
    k_scale_ptr,  # [num_pool_pages, Hkv, PAGE_TOK] fp32
    v_bs_ptr,  # [num_pool_pages, Hkv, PAGE_TOK, V_WPB] uint32
    v_scale_ptr,  # [num_pool_pages, Hkv, PAGE_TOK] fp32
    page_table_ptr,  # [B, max_pages] int32 (dummy when not HAS_PAGE_TABLE)
    num_pages_ptr,  # [B] int32
    blk_table_ptr,  # [B, (Q,) (Hkv,) max_blocks] int32 (dummy when not is_sparse)
    num_blocks_ptr,  # [B, Q_or_1] or [B, (Hkv,) n_groups] int32
    tail_len_ptr,  # [B] int32 (dummy when not HAS_TAIL_LEN)
    q_offsets_ptr,  # [B] int32 (dummy when not HAS_Q_OFFSETS)
    union_mask_ptr,  # [B, (Hkv,) n_groups, u_cap, block_tokens] int32
    union_cnt_ptr,  # unused in MODE 1
    out_rot_ptr,  # [B, H_eff, split_k, M_pad, D] fp32
    lse_ptr,  # [B, H_eff, split_k, M_pad] fp32 (base-2 log)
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
    """AMD gfx1200/gfx1201 cooperative multi-warp prefill kernel (BLOCK_M = 64 / 128 / 256)."""
    _ = (union_cnt_ptr, n_union_groups, sparse_group_q, is_fallback_m0, fallback_m_pad)
    has_window: gl.constexpr = (not is_sparse) and (has_win_left or has_win_right)
    has_sparse_window: gl.constexpr = (
        (not has_union_mask) and is_sparse and (has_win_left or has_win_right)
    )
    tile_blks: gl.constexpr = 64 // block_tokens
    m_blocks_per_q: gl.constexpr = (gqa + block_m - 1) // block_m
    n_warps: gl.constexpr = block_m // 16
    threads: gl.constexpr = n_warps * 32
    k_wpb: gl.constexpr = (k_bpw * head_dim) // 32
    v_wpb: gl.constexpr = (v_bpw * head_dim) // 32
    n_kpairs: gl.constexpr = head_dim // 32
    blks_per_page: gl.constexpr = page_tok // block_tokens
    log2_pt: gl.constexpr = _log2_pow2(page_tok)
    log2_bt: gl.constexpr = _log2_pow2(block_tokens)
    log2_bpp: gl.constexpr = log2_pt - log2_bt

    n_w_kp: gl.constexpr = n_warps // 4
    n_kp_per_warp: gl.constexpr = n_kpairs // n_w_kp
    n_kp_pairs: gl.constexpr = n_kp_per_warp // 2
    disjoint_kv: gl.constexpr = n_kp_per_warp <= 2
    kv_bytes: gl.constexpr = 8192 if head_dim == 128 else 16384
    v_lds_off: gl.constexpr = kv_bytes if disjoint_kv else 0
    meta_base_off: gl.constexpr = (kv_bytes * 2) if disjoint_kv else kv_bytes
    smem_words: gl.constexpr = 16384 if (head_dim == 256 and disjoint_kv) else 8192
    q_in_reg: gl.constexpr = (head_dim == 128) or (
        (block_m == 256) and (not has_window) and (k_bpw == 4) and (v_bpw == 4)
    )
    use_b128_k4: gl.constexpr = (k_bpw == 4) and (n_kp_per_warp >= 2)
    use_b128_v4: gl.constexpr = (v_bpw == 4) and (n_kp_per_warp >= 2)
    fast_prefetch: gl.constexpr = is_sparse and has_page_table and (not has_sparse_window)
    pref_bt_kp: gl.constexpr = 1 if head_dim == 128 else 3
    pref_pt_kp: gl.constexpr = 2 if head_dim == 128 else 6

    m_block = gl.program_id(0).to(gl.int64)
    bh_eff = gl.program_id(1).to(gl.int64)
    split_id = gl.program_id(2).to(gl.int64)

    b = bh_eff // num_eff_heads
    h_eff = bh_eff % num_eff_heads
    h_kv = h_eff if pack_gqa else (h_eff // gqa)
    q_idx = (
        (m_block if m_blocks_per_q == 1 else (m_block // m_blocks_per_q))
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
    w_tok = warp_id & 3
    w_kp = warp_id >> 2
    is_wkp0 = w_kp == 0
    t4 = lane16 & 3
    g4 = lane16 >> 2

    m_row_scalar = m_block * block_m
    q_row_local = warp_id * 16 + lane16
    q_row_base = m_row_scalar + q_row_local.to(gl.int64)

    eff_max_pages = _resolve_eff_max_pages(
        num_pages_ptr, b, max_pages, is_sparse, has_frozen_page_cap
    )
    if is_sparse:
        if has_union_mask:
            nb_off = b * nb_sb + (h_kv * nb_sh if sparse_per_head else 0) + q_idx * nb_sq
            raw_nb = gl.load(num_blocks_ptr + nb_off).to(gl.int32)
            if raw_nb < 0:
                return
            active_items = gl.maximum(0, gl.minimum(raw_nb, max_blocks))
        elif has_num_blocks:
            nb_off = b * nb_sb + (q_idx * nb_sq if sparse_per_query else 0)
            raw_nb = gl.load(num_blocks_ptr + nb_off).to(gl.int32)
            active_items = gl.maximum(0, gl.minimum(raw_nb, max_blocks))
        else:
            active_items = gl.zeros((), dtype=gl.int32) + max_blocks
        active_items = gl.where(eff_max_pages > 0, active_items, 0)
        total_tiles = (active_items + tile_blks - 1) // tile_blks
    else:
        active_pages = gl.maximum(0, gl.minimum(gl.load(num_pages_ptr + b).to(gl.int32), max_pages))
        active_items = active_pages * page_tok
        total_tiles = (active_items + 63) // 64

    sp_blk_lo, sp_rem_lo, sp_blk_hi, sp_rem_hi = _compute_sparse_window_bounds(
        b, q_idx, q_offsets_ptr, q_offset_scalar, window_left, window_right,
        has_sparse_window, has_q_offsets, has_win_left, has_win_right, block_tokens,
    )  # fmt: skip
    t_start, t_end, k_lo_clamped, k_hi_clamped = _compute_dense_window_tile_bounds(
        b, m_block, split_id, split_k, seq_q, active_items, total_tiles,
        tail_len_ptr, tail_cap, window_left, window_right, q_row_base,
        layout, threads, block_m, gqa, pack_gqa, has_window, has_tail_len,
        has_win_left, has_win_right,
    )  # fmt: skip
    if t_start >= t_end:
        lse_early = (bh_eff * split_k + split_id) * m_pad + q_row_base
        gl.store(
            lse_ptr + lse_early,
            gl.full([threads], -float("inf"), gl.float32, layout),
            mask=half == 0,
        )
        return
    if has_window:
        k_lo_clamped = k_lo_clamped - half * 8
        k_hi_clamped = k_hi_clamped - half * 8

    s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1, s_p400, s_neginf, s_neg_bias = _hoist_amd_consts(
        l_bits
    )

    if has_union_mask:
        q_loc_row = q_row_local // gqa
        q_sh = gl.minimum(q_loc_row, 31).to(gl.uint32)
    else:
        q_sh = gl.zeros([threads], gl.uint32, layout)

    bh_m_scalar = bh_eff * m_pad + m_row_scalar
    q_scale = gl.load(q_scale_ptr + bh_m_scalar + q_row_local)
    q_u64_ptr = q_int8_ptr.to(gl.pointer_type(gl.uint64)) + bh_m_scalar * (head_dim // 8)
    q_row_u64 = q_row_local * (head_dim // 8) + half * 2
    zu64 = gl.zeros([threads], gl.uint64, layout)
    if q_in_reg:
        qa0 = gl.load(q_u64_ptr + q_row_u64 + 0)
        qb0 = gl.load(q_u64_ptr + q_row_u64 + 1)
        qa1 = gl.load(q_u64_ptr + q_row_u64 + 4)
        qb1 = gl.load(q_u64_ptr + q_row_u64 + 5)
        qa2 = gl.load(q_u64_ptr + q_row_u64 + 8)
        qb2 = gl.load(q_u64_ptr + q_row_u64 + 9)
        qa3 = gl.load(q_u64_ptr + q_row_u64 + 12)
        qb3 = gl.load(q_u64_ptr + q_row_u64 + 13)
        if head_dim == 256:
            qa4 = gl.load(q_u64_ptr + q_row_u64 + 16)
            qb4 = gl.load(q_u64_ptr + q_row_u64 + 17)
            qa5 = gl.load(q_u64_ptr + q_row_u64 + 20)
            qb5 = gl.load(q_u64_ptr + q_row_u64 + 21)
            qa6 = gl.load(q_u64_ptr + q_row_u64 + 24)
            qb6 = gl.load(q_u64_ptr + q_row_u64 + 25)
            qa7 = gl.load(q_u64_ptr + q_row_u64 + 28)
            qb7 = gl.load(q_u64_ptr + q_row_u64 + 29)
            q_regs = (
                qa0, qb0, qa1, qb1, qa2, qb2, qa3, qb3,
                qa4, qb4, qa5, qb5, qa6, qb6, qa7, qb7,
            )  # fmt: skip
        else:
            q_regs = (qa0, qb0, qa1, qb1, qa2, qb2, qa3, qb3)
    else:
        q_regs = (zu64,)

    smem = gl.allocate_shared_memory(gl.uint32, [smem_words], _ID_SHARED)
    smem_addr = gl.inline_asm("v_mov_b32 $0, $1;", ("=v", "v"), [smem], gl.int32, is_pure=False)

    a00 = _init_acc8_pinned(0, tid)
    a01 = _init_acc8_pinned(1, tid)
    a10 = _init_acc8_pinned(2, tid)
    a11 = _init_acc8_pinned(3, tid)
    a20 = _init_acc8_pinned(4, tid)
    a21 = _init_acc8_pinned(5, tid)
    a30 = _init_acc8_pinned(6, tid)
    a31 = _init_acc8_pinned(7, tid)
    if head_dim == 256:
        a40 = _init_acc8_pinned(8, tid)
        a41 = _init_acc8_pinned(9, tid)
        a50 = _init_acc8_pinned(10, tid)
        a51 = _init_acc8_pinned(11, tid)
        a60 = _init_acc8_pinned(12, tid)
        a61 = _init_acc8_pinned(13, tid)
        a70 = _init_acc8_pinned(14, tid)
        a71 = _init_acc8_pinned(15, tid)

    running_max = gl.full([threads], -float("inf"), gl.float32, layout)
    running_denom = gl.zeros([threads], gl.float32, layout)

    warp_k_base = smem_addr + w_kp * (n_kp_per_warp * 2048) + w_tok * 512
    k_st_pair = warp_k_base + half * 2048 + lane16 * 8
    k_st_split = warp_k_base + lane * 8
    k_ld_lane_base = smem_addr + lane * 8
    ld_m1 = smem_addr + meta_base_off + (half * 8) * 4
    ld_um = smem_addr + meta_base_off + _UM_LDS_OFF + half * 32
    st_m1 = smem_addr + meta_base_off + w_kp * 1024 + (w_tok * 16 + lane16) * 4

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
    um_row = (
        union_mask_ptr
        + (
            b * bt_s0
            + (h_kv * bt_s1 if (has_union_mask and sparse_per_head) else 0)
            + (q_idx * bt_sq if has_union_mask else 0)
        )
        * block_tokens
    )

    blk_lim = gl.maximum(active_items - 1, 0)
    pg_lim = gl.maximum(eff_max_pages - 1, 0)
    tok_in_tile = w_tok * 16 + lane16
    tok_in_blk = 0 if block_tokens == 1 else (tok_in_tile & (block_tokens - 1))
    if fast_prefetch:
        if t_start < t_end:
            in_blks, raw_blk, raw_um = _prefetch_sparse_bt_um(
                t_start, tok_in_tile, active_items, blk_lim, bt_row, um_row,
                has_union_mask, block_tokens,
            )  # fmt: skip
            blk_nn, lp_ok, raw_page = _prefetch_sparse_pt(
                in_blks, raw_blk, eff_max_pages, pg_lim, pt_row, pt_sp, log2_bpp
            )
            tok_valid = lp_ok & (raw_page >= 0) & (raw_page < num_pool_pages)
            page_id = gl.where(tok_valid, raw_page, 0)
            tok_in_page = gl.where(
                tok_valid,
                (blk_nn & (page_tok - 1))
                if block_tokens == 1
                else (
                    tok_in_blk
                    if blks_per_page == 1
                    else (((blk_nn & (blks_per_page - 1)) << log2_bt) | tok_in_blk)
                ),
                0,
            )
        else:
            tok_valid = gl.zeros([threads], gl.int1, layout)
            page_id = gl.zeros([threads], gl.int32, layout)
            tok_in_page = gl.zeros([threads], gl.int32, layout)
            raw_um = gl.zeros([threads], gl.uint32, layout)

    for tile_idx in range(t_start, t_end):
        if not fast_prefetch:
            tok_valid, page_id, tok_in_page, raw_um = _resolve_tile_tokens_amd(
                tile_idx, w_tok, lane16, active_items, eff_max_pages, num_pool_pages,
                bt_row, pt_row, pt_sp, um_row, sp_blk_lo, sp_rem_lo, sp_blk_hi, sp_rem_hi,
                is_sparse, has_page_table, has_sparse_window, has_win_left, has_win_right,
                has_union_mask, page_tok, log2_pt, log2_bpp, blks_per_page, 64, block_tokens,
            )  # fmt: skip

        page_id64 = page_id.to(gl.int64)
        tok_in_p64 = tok_in_page.to(gl.int64)
        k_tok_bs = k_bs_ptr + page_id64 * k_bs_s0 + h_k_bs_off + tok_in_p64 * k_wpb

        k_sc_tok = gl.load(
            k_scale_ptr + page_id64 * k_sc_s0 + h_meta_off + tok_in_p64,
            mask=tok_valid & is_wkp0 & (half == 0),
            other=0.0,
        )
        v_sc_tok = gl.load(
            v_scale_ptr + page_id64 * v_sc_s0 + h_meta_off + tok_in_p64,
            mask=tok_valid & is_wkp0 & (half == 1),
            other=0.0,
        )
        v_wmax = _warp16_max_f32(v_sc_tok)
        um_or_vb = (
            gl.where(tok_valid, raw_um ^ 0xFFFFFFFF, 0xFFFFFFFF)
            if has_union_mask
            else gl.where(tok_valid, 0.0, -float("inf")).to(gl.uint32, bitcast=True)
        )
        st_um = st_m1 + _UM_LDS_OFF

        # Stage 1: Cooperative K (+ V together when DISJOINT_KV: <=2 kps/warp -> 2 barriers/tile).
        if disjoint_kv:
            t_word, sel_tr1, sel_tr2, v_st_pair, v_st_split = _v_transpose_coords(
                t4, g4, half, warp_k_base + v_lds_off
            )
            v_tok_bs = v_bs_ptr + page_id64 * v_bs_s0 + h_v_bs_off + tok_in_p64 * v_wpb
            if use_b128_k4 and use_b128_v4:
                # Hot path (D=256 bm=256, D=128 bm=128, K4V4): issue K+V b128 together before wait!
                kr0, kr1, kr2, kr3, k_wn = _load_b128_pair_k4(
                    k_tok_bs, w_kp, half, 0, n_w_kp, n_kp_per_warp
                )
                vr0, vr1, vr2, vr3, v_wn = _load_b128_pair_k4(
                    v_tok_bs, w_kp, half, 0, n_w_kp, n_kp_per_warp
                )
                kp00, kp01, kp02, kp03, kp10, kp11, kp12, kp13 = _decode_k_pair_k4(
                    kr0, kr1, kr2, kr3, k_wn, half, l_bits,
                    s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1,
                )  # fmt: skip
                if tile_idx > t_start:
                    _barrier_wait()
                _store_tile_meta_m1(st_m1, st_um, half, k_sc_tok, v_sc_tok, um_or_vb, v_wmax)
                _lds_store_pair_256_nowait(
                    k_st_pair, _pack_u32x2(kp00, kp01), _pack_u32x2(kp02, kp03), 0
                )
                _lds_store_pair_256_nowait(
                    k_st_pair, _pack_u32x2(kp10, kp11), _pack_u32x2(kp12, kp13), 128
                )
                _sched_barrier()
                va0, va1, va2, va3, vb0, vb1, vb2, vb3 = _decode_transpose_v_pair_k4(
                    vr0, vr1, vr2, vr3, v_wn, half, sel_tr1, sel_tr2,
                    l_bits, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1,
                )  # fmt: skip
                _xor4_pack_store_pair(
                    va0, va1, va2, va3, vb0, vb1, vb2, vb3, t_word, v_st_pair, 0, 256
                )
            else:
                if tile_idx > t_start:
                    _barrier_wait()
                _store_tile_meta_m1(st_m1, st_um, half, k_sc_tok, v_sc_tok, um_or_vb, v_wmax)
                _stage_k_generic_m1(
                    k_tok_bs, k_st_split, w_kp, half, half_u,
                    n_w_kp, n_kp_per_warp, k_bpw, l_bits,
                    s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1,
                )  # fmt: skip
                _stage_v_generic_m1(
                    v_tok_bs, v_st_split, w_kp, half, half_u,
                    t_word, sel_tr1, sel_tr2, False, n_w_kp, n_kp_per_warp, v_bpw, l_bits,
                    s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1,
                )  # fmt: skip
        elif use_b128_k4:
            for pair_i in gl.static_range(n_kp_pairs):
                kr0, kr1, kr2, kr3, k_wn = _load_b128_pair_k4(
                    k_tok_bs, w_kp, half, pair_i, n_w_kp, n_kp_per_warp
                )
                kp00, kp01, kp02, kp03, kp10, kp11, kp12, kp13 = _decode_k_pair_k4(
                    kr0, kr1, kr2, kr3, k_wn, half, l_bits,
                    s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1,
                )  # fmt: skip
                if pair_i == 0:
                    if tile_idx > t_start:
                        _barrier_wait()
                    _store_tile_meta_m1(st_m1, st_um, half, k_sc_tok, v_sc_tok, um_or_vb, v_wmax)
                _lds_store_pair_256_nowait(
                    k_st_pair, _pack_u32x2(kp00, kp01), _pack_u32x2(kp02, kp03), pair_i * 4096
                )
                _lds_store_pair_256_nowait(
                    k_st_pair,
                    _pack_u32x2(kp10, kp11),
                    _pack_u32x2(kp12, kp13),
                    pair_i * 4096 + 128,
                )
                _sched_barrier()
        else:
            if tile_idx > t_start:
                _barrier_wait()
            _store_tile_meta_m1(st_m1, st_um, half, k_sc_tok, v_sc_tok, um_or_vb, v_wmax)
            _stage_k_generic_m1(
                k_tok_bs, k_st_split, w_kp, half, half_u,
                n_w_kp, n_kp_per_warp, k_bpw, l_bits,
                s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1,
            )  # fmt: skip

        _wait_dscnt0()
        gl.barrier()

        if has_window:
            tile_k_base = tile_idx * 64
            rel_lo = (
                k_lo_clamped - tile_k_base
                if has_win_left
                else gl.zeros([threads], gl.int32, layout)
            )
            rel_hi = (
                k_hi_clamped - tile_k_base
                if has_win_right
                else gl.zeros([threads], gl.int32, layout)
            )

        # Stage 2: 2-pass QK WMMA + hidden-LDS VOPD Scale & Mask.
        qk0, qk1 = _qk_pass_m1(
            k_ld_lane_base, q_u64_ptr, q_row_u64, 0, False, n_kpairs, q_in_reg, q_regs
        )
        sa, m0 = _scale_mask_8_vopd(
            qk0, q_scale, ld_m1, ld_um, 0, q_sh, s_neginf, 0, has_union_mask
        )
        sb, m1 = _scale_mask_8_vopd(
            qk1, q_scale, ld_m1, ld_um, 64, q_sh, s_neginf, 1, has_union_mask
        )
        if has_window:
            sa, m0 = _mask_8_scores(sa, 0, rel_lo, rel_hi, has_win_left, has_win_right)
            sb, m1 = _mask_8_scores(sb, 16, rel_lo, rel_hi, has_win_left, has_win_right)
        q_row_p2 = (
            q_row_u64
            if q_in_reg
            else gl.inline_asm_elementwise(
                "", "=v,0", [q_row_u64], dtype=gl.int32, is_pure=False, pack=1
            )
        )

        qk2, qk3 = _qk_pass_m1(
            k_ld_lane_base, q_u64_ptr, q_row_p2, 1024, not disjoint_kv, n_kpairs, q_in_reg, q_regs
        )
        sc, m2 = _scale_mask_8_vopd(
            qk2, q_scale, ld_m1, ld_um, 128, q_sh, s_neginf, 0, has_union_mask
        )
        sd, m3 = _scale_mask_8_vopd(
            qk3, q_scale, ld_m1, ld_um, 192, q_sh, s_neginf, 1, has_union_mask
        )
        if has_window:
            sc, m2 = _mask_8_scores(sc, 32, rel_lo, rel_hi, has_win_left, has_win_right)
            sd, m3 = _mask_8_scores(sd, 48, rel_lo, rel_hi, has_win_left, has_win_right)

        # Stage 3: Online softmax + pre-issued LDS v_scale + exp2 + UINT8 packing.
        m_loc = gl.maximum(gl.maximum(m0, m1), gl.maximum(m2, m3))
        running_max, old_w, cur_w, safe_tile_max = _online_softmax_update(running_max, m_loc)
        neg_tile_max = -safe_tile_max

        vm0_u, vm1_u, vm2_u, vm3_u = _lds_load_4u32(
            smem_addr + meta_base_off + _AUX_LDS_OFF, 0, 64, 128, 192
        )
        v_tmax = gl.maximum(
            gl.maximum(vm0_u.to(gl.float32, bitcast=True), vm1_u.to(gl.float32, bitcast=True)),
            gl.maximum(vm2_u.to(gl.float32, bitcast=True), vm3_u.to(gl.float32, bitcast=True)),
        )
        inv_v_max = gl.where(v_tmax > 0.0, 255.0 / gl.maximum(v_tmax, 1e-30), 0.0)
        v_ts = v_tmax * (1.0 / 255.0)

        vs_ld_m1 = ld_m1 + _VS_LDS_OFF
        p_u64_0, sl0 = _exp_sum_pack_8_lds(sa, neg_tile_max, vs_ld_m1, 0, inv_v_max, s_p400, s_p1)
        p_u64_1, sl1 = _exp_sum_pack_8_lds(sb, neg_tile_max, vs_ld_m1, 64, inv_v_max, s_p400, s_p1)
        p_u64_2, sl2 = _exp_sum_pack_8_lds(sc, neg_tile_max, vs_ld_m1, 128, inv_v_max, s_p400, s_p1)
        p_u64_3, sl3 = _exp_sum_pack_8_lds(sd, neg_tile_max, vs_ld_m1, 192, inv_v_max, s_p400, s_p1)

        sum_loc = (sl0 + sl1) + (sl2 + sl3)
        row_sum = (sum_loc + _swizzle_xor16_f32(sum_loc)) * cur_w
        running_denom = gl.fma(running_denom, old_w, row_sum)
        pv_s_mul = (cur_w * v_ts) * 67108864.0

        # Stage 4 (only when K/V share 32 KB LDS): Decode + bank-free transpose V.
        if not disjoint_kv:
            _sched_barrier()
            t_word, sel_tr1, sel_tr2, v_st_pair, v_st_split = _v_transpose_coords(
                t4, g4, half, warp_k_base
            )
            vp_id64 = page_id.to(gl.int64)
            vt_in64 = tok_in_page.to(gl.int64)
            v_tok_bs = v_bs_ptr + vp_id64 * v_bs_s0 + h_v_bs_off + vt_in64 * v_wpb
            if use_b128_v4:
                for pair_i in gl.static_range(n_kp_pairs):
                    vr0, vr1, vr2, vr3, v_wn = _load_b128_pair_k4(
                        v_tok_bs, w_kp, half, pair_i, n_w_kp, n_kp_per_warp
                    )
                    va0, va1, va2, va3, vb0, vb1, vb2, vb3 = _decode_transpose_v_pair_k4(
                        vr0, vr1, vr2, vr3, v_wn, half, sel_tr1, sel_tr2,
                        l_bits, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1,
                    )  # fmt: skip
                    if pair_i == 0:
                        _barrier_wait()
                    _xor4_pack_store_pair(
                        va0, va1, va2, va3, vb0, vb1, vb2, vb3,
                        t_word, v_st_pair, pair_i * 4096, pair_i * 4096 + 256,
                    )  # fmt: skip
                    _sched_barrier()
            else:
                _stage_v_generic_m1(
                    v_tok_bs, v_st_split, w_kp, half, half_u,
                    t_word, sel_tr1, sel_tr2, True, n_w_kp, n_kp_per_warp, v_bpw, l_bits,
                    s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1,
                )  # fmt: skip
            _wait_dscnt0()
            gl.barrier()

        # Stage 5: PV WMMA + 12-cycle mul-first pinned-VOPD Acc + staggered next-tile prefetch.
        v0a, v0b, v1a, v1b = _lds_load_quad_256(k_ld_lane_base, v_lds_off)
        for kp in gl.static_range(n_kpairs):
            v2a, v2b, v3a, v3b = _lds_load_quad_256(k_ld_lane_base, v_lds_off + kp * 2048 + 1024)
            v0a, v0b, v1a, v1b = _wait_dscnt_4u64(v0a, v0b, v1a, v1b, 4)
            if fast_prefetch and (kp == pref_bt_kp):
                in_blks, raw_blk, raw_um = _prefetch_sparse_bt_um(
                    tile_idx + 1, tok_in_tile, active_items, blk_lim, bt_row, um_row,
                    has_union_mask, block_tokens,
                )  # fmt: skip
            pv0 = uint8_int8_wmma(p_u64_0, v0a, None, 0, biased_init=True)
            pv1 = uint8_int8_wmma(p_u64_0, v0b, None, 1, biased_init=True)
            pv0 = uint8_int8_wmma(p_u64_1, v1a, pv0, 0, biased_init=False)
            pv1 = uint8_int8_wmma(p_u64_1, v1b, pv1, 1, biased_init=False)
            if kp < n_kpairs - 1:
                v0a, v0b, v1a, v1b = _lds_load_quad_256(k_ld_lane_base, v_lds_off + (kp + 1) * 2048)
                v2a, v2b, v3a, v3b = _wait_dscnt_4u64(v2a, v2b, v3a, v3b, 4)
            else:
                v2a, v2b, v3a, v3b = _wait_dscnt_4u64(v2a, v2b, v3a, v3b)
                if tile_idx + 1 < t_end:
                    _barrier_signal()
            if fast_prefetch and (kp == pref_pt_kp):
                blk_nn, lp_ok, raw_page = _prefetch_sparse_pt(
                    in_blks, raw_blk, eff_max_pages, pg_lim, pt_row, pt_sp, log2_bpp
                )
            pv0 = uint8_int8_wmma(p_u64_2, v2a, pv0, 0, biased_init=False)
            pv1 = uint8_int8_wmma(p_u64_2, v2b, pv1, 1, biased_init=False)
            pv0 = uint8_int8_wmma(p_u64_3, v3a, pv0, 0, biased_init=False)
            pv1 = uint8_int8_wmma(p_u64_3, v3b, pv1, 1, biased_init=False)
            if kp == 0:
                a00 = _upd_acc8_vopd(a00, pv0, old_w, pv_s_mul, s_neg_bias, 0)
                a01 = _upd_acc8_vopd(a01, pv1, old_w, pv_s_mul, s_neg_bias, 1)
            elif kp == 1:
                a10 = _upd_acc8_vopd(a10, pv0, old_w, pv_s_mul, s_neg_bias, 2)
                a11 = _upd_acc8_vopd(a11, pv1, old_w, pv_s_mul, s_neg_bias, 3)
            elif kp == 2:
                a20 = _upd_acc8_vopd(a20, pv0, old_w, pv_s_mul, s_neg_bias, 4)
                a21 = _upd_acc8_vopd(a21, pv1, old_w, pv_s_mul, s_neg_bias, 5)
            elif kp == 3:
                a30 = _upd_acc8_vopd(a30, pv0, old_w, pv_s_mul, s_neg_bias, 6)
                a31 = _upd_acc8_vopd(a31, pv1, old_w, pv_s_mul, s_neg_bias, 7)
            elif kp == 4:
                a40 = _upd_acc8_vopd(a40, pv0, old_w, pv_s_mul, s_neg_bias, 8)
                a41 = _upd_acc8_vopd(a41, pv1, old_w, pv_s_mul, s_neg_bias, 9)
            elif kp == 5:
                a50 = _upd_acc8_vopd(a50, pv0, old_w, pv_s_mul, s_neg_bias, 10)
                a51 = _upd_acc8_vopd(a51, pv1, old_w, pv_s_mul, s_neg_bias, 11)
            elif kp == 6:
                a60 = _upd_acc8_vopd(a60, pv0, old_w, pv_s_mul, s_neg_bias, 12)
                a61 = _upd_acc8_vopd(a61, pv1, old_w, pv_s_mul, s_neg_bias, 13)
            else:
                a70 = _upd_acc8_vopd(a70, pv0, old_w, pv_s_mul, s_neg_bias, 14)
                a71 = _upd_acc8_vopd(a71, pv1, old_w, pv_s_mul, s_neg_bias, 15)
        if fast_prefetch:
            tok_valid = lp_ok & (raw_page >= 0) & (raw_page < num_pool_pages)
            page_id = gl.where(tok_valid, raw_page, 0)
            tok_in_page = gl.where(
                tok_valid,
                (blk_nn & (page_tok - 1))
                if block_tokens == 1
                else (
                    tok_in_blk
                    if blks_per_page == 1
                    else (((blk_nn & (blks_per_page - 1)) << log2_bt) | tok_in_blk)
                ),
                0,
            )

    has_work = running_denom > 0.0
    inv_den = gl.where(has_work, 1.0 / gl.maximum(running_denom, 1e-30), 0.0)
    lse_val = gl.where(
        has_work, running_max + gl.log2(gl.maximum(running_denom, 1e-30)), -float("inf")
    )
    lse_split_scalar = (bh_eff * split_k + split_id) * m_pad + m_row_scalar
    out_rot_base = out_rot_ptr + lse_split_scalar * head_dim
    out_row_base = q_row_local.to(gl.int64) * head_dim
    lse_split_base = lse_split_scalar + q_row_local.to(gl.int64)
    _store_acc8_tuple_out(out_rot_base, out_row_base, a00, a01, inv_den, half, 0)
    _store_acc8_tuple_out(out_rot_base, out_row_base, a10, a11, inv_den, half, 1)
    _store_acc8_tuple_out(out_rot_base, out_row_base, a20, a21, inv_den, half, 2)
    _store_acc8_tuple_out(out_rot_base, out_row_base, a30, a31, inv_den, half, 3)
    if head_dim == 256:
        _store_acc8_tuple_out(out_rot_base, out_row_base, a40, a41, inv_den, half, 4)
        _store_acc8_tuple_out(out_rot_base, out_row_base, a50, a51, inv_den, half, 5)
        _store_acc8_tuple_out(out_rot_base, out_row_base, a60, a61, inv_den, half, 6)
        _store_acc8_tuple_out(out_rot_base, out_row_base, a70, a71, inv_den, half, 7)
    gl.store(lse_ptr + lse_split_base, lse_val, mask=half == 0)


__all__ = ["trellis_kv_prefill_m1_amd_kernel"]
