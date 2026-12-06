"""RDNA4 Gluon MODE 0 (Split-N 4-warp) Trellis V=1 L=11 paged & sparse decode kernel."""

# Gluon JIT kernels use uppercase constexpr conventions, wide pointer signatures, and
# untyped Gluon tensor locals.
# ruff: noqa: ANN001, ANN202, ARG001, N803, N806, PLR0912, PLR0913, PLR0915, PLR0917
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false, reportOptionalMemberAccess=false, reportUnboundVariable=false

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from piper_kernels.attention._kernels.piper._amd._wmma import int8_wmma, uint8_int8_wmma

from .attention_helpers import (
    _ID_SHARED,
    _compute_dense_window_tile_bounds,
    _compute_sparse_window_bounds_rdna4,
    _exp_sum_pack_8_lds,
    _f32_hi,
    _f32_lo,
    _hoist_rdna4_consts,
    _init_acc8_pinned,
    _lds_load_2u64,
    _lds_load_4u32,
    _lds_load_4u64,
    _lds_store_4u64,
    _lds_store_b32_nowait,
    _load_decode_16elems_tokmajor,
    _mask_8_scores,
    _online_softmax_update,
    _pack_f32x2,
    _pack_u32x2,
    _resolve_tile_tokens_rdna4,
    _scale_mask_8_vopd,
    _swizzle_xor16_f32,
    _transpose_4x4_inreg_single,
    _upd_acc8_vopd,
    _v_transpose_coords,
    _wait_dscnt0,
    _warp16_max_f32,
    _xor4_pack_store_single,
)


@gluon.jit
def _merge_store_4warp_kp(
    smem_addr,
    acc_lo,
    acc_hi,
    my_scale,
    out_rot_ptr,
    out_row_base,
    warp_id,
    lane,
    half,
    kp: gl.constexpr,
    m_ok,
):
    """Merge 4 warps' scaled pinned 2x8 acc tuples in 8 KB LDS and write active out_rot rows."""
    st_base = smem_addr + (warp_id * 512 + lane * 16) * 4
    _lds_store_4u64(
        st_base,
        _pack_f32x2(acc_lo[0] * my_scale, acc_lo[1] * my_scale),
        _pack_f32x2(acc_lo[2] * my_scale, acc_lo[3] * my_scale),
        _pack_f32x2(acc_lo[4] * my_scale, acc_lo[5] * my_scale),
        _pack_f32x2(acc_lo[6] * my_scale, acc_lo[7] * my_scale),
        0,
        8,
        16,
        24,
        False,
    )
    _lds_store_4u64(
        st_base,
        _pack_f32x2(acc_hi[0] * my_scale, acc_hi[1] * my_scale),
        _pack_f32x2(acc_hi[2] * my_scale, acc_hi[3] * my_scale),
        _pack_f32x2(acc_hi[4] * my_scale, acc_hi[5] * my_scale),
        _pack_f32x2(acc_hi[6] * my_scale, acc_hi[7] * my_scale),
        32,
        40,
        48,
        56,
        True,
    )
    gl.barrier()

    base_g = smem_addr + (lane * 16 + warp_id * 4) * 4
    w0a, w0b, w1a, w1b = _lds_load_4u64(base_g, 0, 8, 2048, 2056, True)
    w2a, w2b, w3a, w3b = _lds_load_4u64(base_g, 4096, 4104, 6144, 6152, True)
    gl.barrier()
    d0 = kp * 32 + (warp_id >> 1) * 16 + half * 8 + (warp_id & 1) * 4
    v0 = _f32_lo(w0a) + _f32_lo(w1a) + _f32_lo(w2a) + _f32_lo(w3a)
    v1 = _f32_hi(w0a) + _f32_hi(w1a) + _f32_hi(w2a) + _f32_hi(w3a)
    v2 = _f32_lo(w0b) + _f32_lo(w1b) + _f32_lo(w2b) + _f32_lo(w3b)
    v3 = _f32_hi(w0b) + _f32_hi(w1b) + _f32_hi(w2b) + _f32_hi(w3b)
    gl.store(out_rot_ptr + out_row_base + d0 + 0, v0, mask=m_ok)
    gl.store(out_rot_ptr + out_row_base + d0 + 1, v1, mask=m_ok)
    gl.store(out_rot_ptr + out_row_base + d0 + 2, v2, mask=m_ok)
    gl.store(out_rot_ptr + out_row_base + d0 + 3, v3, mask=m_ok)


@gluon.jit
def _trellis_decode_m0_rdna4_kernel(
    q_int8_ptr,  # [B, H_eff, M_pad, D] int8
    q_scale_ptr,  # [B, H_eff, M_pad] fp32 (pre-scaled by sm_scale * LOG2E)
    k_bs_ptr,  # [num_pool_pages, Hkv, PAGE_TOK, K_WPB] uint32
    k_seed_ptr,  # [num_pool_pages, Hkv, PAGE_TOK] uint16
    k_scale_ptr,  # [num_pool_pages, Hkv, PAGE_TOK] fp32
    v_bs_ptr,  # [num_pool_pages, Hkv, PAGE_TOK, V_WPB] uint32
    v_seed_ptr,  # [num_pool_pages, Hkv, PAGE_TOK] uint16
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
    k_sd_s0,
    k_sc_s0,
    v_bs_s0,
    v_sd_s0,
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
):
    """RDNA4 Split-N 4-warp decode/MTP/overflow-fallback kernel (BLOCK_M=16, 8 KB LDS)."""
    HAS_WINDOW: gl.constexpr = (not IS_SPARSE_BLK4) and (HAS_WIN_LEFT or HAS_WIN_RIGHT)
    HAS_SPARSE_WINDOW: gl.constexpr = IS_SPARSE_BLK4 and (HAS_WIN_LEFT or HAS_WIN_RIGHT)
    M_BLOCKS_PER_Q: gl.constexpr = (GQA + BLOCK_M - 1) // BLOCK_M
    THREADS: gl.constexpr = 128
    K_WPB: gl.constexpr = (K_BPW * HEAD_DIM) // 32
    V_WPB: gl.constexpr = (V_BPW * HEAD_DIM) // 32
    N_KPAIRS: gl.constexpr = HEAD_DIM // 32
    N_VHALVES: gl.constexpr = 1 if HEAD_DIM == 128 else 2
    BLKS4_PER_PAGE: gl.constexpr = PAGE_TOK // 4
    LOG2_PT: gl.constexpr = 4 if PAGE_TOK == 16 else (5 if PAGE_TOK == 32 else 6)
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

    layout: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0])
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
        total_tiles = (active_items + 15) // 16
    else:
        active_pages = gl.maximum(0, gl.minimum(gl.load(num_pages_ptr + b).to(gl.int32), max_pages))
        active_items = active_pages * PAGE_TOK
        total_tiles = (active_items + 63) // 64

    sp_blk_lo, sp_rem_lo, sp_blk_hi, sp_rem_hi = _compute_sparse_window_bounds_rdna4(
        b, q_idx, q_offsets_ptr, q_offset_scalar, window_left, window_right,
        HAS_SPARSE_WINDOW, HAS_Q_OFFSETS, HAS_WIN_LEFT, HAS_WIN_RIGHT,
    )  # fmt: skip
    t_start, t_end, k_lo_clamped, k_hi_clamped = _compute_dense_window_tile_bounds(
        b, m_block, split_id, split_k, seq_q, active_items, total_tiles,
        tail_len_ptr, tail_cap, window_left, window_right, q_row_base,
        layout, THREADS, BLOCK_M, GQA, PACK_GQA, HAS_WINDOW, HAS_TAIL_LEN,
        HAS_WIN_LEFT, HAS_WIN_RIGHT,
    )  # fmt: skip

    s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1, s_p400, s_neginf, s_neg_bias = _hoist_rdna4_consts(
        L_BITS
    )

    bh_row_base = bh_eff * M_pad + q_row_base
    q_scale = gl.load(q_scale_ptr + bh_row_base)
    q_u64_ptr = q_int8_ptr.to(gl.pointer_type(gl.uint64))
    q_row_u64 = bh_row_base * (HEAD_DIM // 8) + half.to(gl.int64) * 2
    Q_IN_REG: gl.constexpr = HEAD_DIM == 128
    if Q_IN_REG:
        q0a = gl.load(q_u64_ptr + q_row_u64 + 0)
        q0b = gl.load(q_u64_ptr + q_row_u64 + 1)
        q1a = gl.load(q_u64_ptr + q_row_u64 + 4)
        q1b = gl.load(q_u64_ptr + q_row_u64 + 5)
        q2a = gl.load(q_u64_ptr + q_row_u64 + 8)
        q2b = gl.load(q_u64_ptr + q_row_u64 + 9)
        q3a = gl.load(q_u64_ptr + q_row_u64 + 12)
        q3b = gl.load(q_u64_ptr + q_row_u64 + 13)

    smem = gl.allocate_shared_memory(gl.uint32, [2048], _ID_SHARED)
    smem_addr = gl.inline_asm("v_mov_b32 $0, $1;", ("=v", "v"), [smem], gl.int32, is_pure=False)
    warp_lds_base = smem_addr + warp_id * 2048
    v_ld_lane_base = warp_lds_base + lane * 8

    a00 = _init_acc8_pinned(0, tid)
    a01 = _init_acc8_pinned(1, tid)
    a10 = _init_acc8_pinned(2, tid)
    a11 = _init_acc8_pinned(3, tid)
    a20 = _init_acc8_pinned(4, tid)
    a21 = _init_acc8_pinned(5, tid)
    a30 = _init_acc8_pinned(6, tid)
    a31 = _init_acc8_pinned(7, tid)
    if HEAD_DIM == 256:
        a40 = _init_acc8_pinned(8, tid)
        a41 = _init_acc8_pinned(9, tid)
        a50 = _init_acc8_pinned(10, tid)
        a51 = _init_acc8_pinned(11, tid)
        a60 = _init_acc8_pinned(12, tid)
        a61 = _init_acc8_pinned(13, tid)
        a70 = _init_acc8_pinned(14, tid)
        a71 = _init_acc8_pinned(15, tid)

    running_max = gl.full([THREADS], -float("inf"), gl.float32, layout)
    running_denom = gl.zeros([THREADS], gl.float32, layout)

    h_k_bs_off = h_kv * (PAGE_TOK * K_WPB)
    h_v_bs_off = h_kv * (PAGE_TOK * V_WPB)
    h_meta_off = h_kv * PAGE_TOK
    pt_row = page_table_ptr + b * pt_sb
    bt_row = (
        blk_table_ptr
        + b * bt_s0
        + (h_kv * bt_s1 if (IS_SPARSE_BLK4 and SPARSE_PER_HEAD) else 0)
        + (q_idx * bt_sq if (IS_SPARSE_BLK4 and SPARSE_PER_QUERY) else 0)
    )
    zu32 = gl.zeros([THREADS], gl.uint32, layout)

    for tile_idx in range(t_start, t_end):
        tok_valid, page_id, tok_in_page, _ = _resolve_tile_tokens_rdna4(
            tile_idx, warp_id, lane16, active_items, max_pages, num_pool_pages,
            bt_row, pt_row, pt_sp, bt_row, sp_blk_lo, sp_rem_lo, sp_blk_hi, sp_rem_hi,
            IS_SPARSE_BLK4, HAS_PAGE_TABLE, HAS_SPARSE_WINDOW, HAS_WIN_LEFT, HAS_WIN_RIGHT,
            False, 2, PAGE_TOK, LOG2_PT, LOG2_B4, BLKS4_PER_PAGE,
        )  # fmt: skip
        page_id64 = page_id.to(gl.int64)
        tok_in_p64 = tok_in_page.to(gl.int64)
        k_sc_tok = gl.load(
            k_scale_ptr + page_id64 * k_sc_s0 + h_meta_off + tok_in_p64, mask=tok_valid, other=0.0
        )
        v_sc_tok = gl.load(
            v_scale_ptr + page_id64 * v_sc_s0 + h_meta_off + tok_in_p64, mask=tok_valid, other=0.0
        )
        valid_bias = gl.where(tok_valid, 0.0, -float("inf"))
        v_wmax = _warp16_max_f32(v_sc_tok)

        if HAS_WINDOW:
            tile_k_base = tile_idx * 64
            rel_lo = (
                k_lo_clamped - tile_k_base
                if HAS_WIN_LEFT
                else gl.zeros([THREADS], gl.int32, layout)
            )
            rel_hi = (
                k_hi_clamped - tile_k_base
                if HAS_WIN_RIGHT
                else gl.zeros([THREADS], gl.int32, layout)
            )

        st_m0 = warp_lds_base + lane16 * 4
        _lds_store_b32_nowait(
            gl.where(half == 0, st_m0, st_m0 + 64),
            gl.where(half == 0, k_sc_tok, v_sc_tok).to(gl.uint32, bitcast=True),
        )
        _lds_store_b32_nowait(
            gl.where(half == 0, st_m0 + 128, st_m0 + 192),
            valid_bias.to(gl.uint32, bitcast=True),
        )
        inv_v_max = gl.where(v_wmax > 0.0, 255.0 / gl.maximum(v_wmax, 1e-30), 0.0)
        v_ts = v_wmax * (1.0 / 255.0)

        k_seed_u32 = gl.load(k_seed_ptr + page_id64 * k_sd_s0 + h_meta_off + tok_in_p64).to(
            gl.uint32
        )
        k_tok_bs = k_bs_ptr + page_id64 * k_bs_s0 + h_k_bs_off + tok_in_p64 * K_WPB
        qk_acc = None
        for kp in gl.static_range(N_KPAIRS):
            kp0, kp1, kp2, kp3 = _load_decode_16elems_tokmajor(
                k_tok_bs, half, half_u, k_seed_u32, kp, kp == N_KPAIRS - 1, K_BPW, L_BITS,
                s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1,
            )  # fmt: skip
            if Q_IN_REG:
                if kp == 0:
                    qa, qb = q0a, q0b
                elif kp == 1:
                    qa, qb = q1a, q1b
                elif kp == 2:
                    qa, qb = q2a, q2b
                else:
                    qa, qb = q3a, q3b
            else:
                qa = gl.load(q_u64_ptr + q_row_u64 + kp * 4 + 0)
                qb = gl.load(q_u64_ptr + q_row_u64 + kp * 4 + 1)
            qk_acc = int8_wmma(qa, _pack_u32x2(kp0, kp1), qk_acc, 0, False, True)
            qk_acc = int8_wmma(qb, _pack_u32x2(kp2, kp3), qk_acc, 0, False, True)

        _wait_dscnt0()
        ld_m0 = warp_lds_base + (half * 8) * 4
        scores, m_loc = _scale_mask_8_vopd(
            qk_acc, q_scale, ld_m0, ld_m0 + 128, 0, 0, zu32, zu32, s_neginf, 0, False, 2
        )
        if HAS_WINDOW:
            scores, m_loc = _mask_8_scores(
                scores, warp_id * 16 + half * 8, rel_lo, rel_hi, HAS_WIN_LEFT, HAS_WIN_RIGHT
            )
        running_max, old_w, cur_w, safe_tile_max = _online_softmax_update(running_max, m_loc)
        p_u64, sum_loc = _exp_sum_pack_8_lds(
            scores, -safe_tile_max, ld_m0 + 64, 0, inv_v_max, s_p400, s_p1
        )
        row_sum = (sum_loc + _swizzle_xor16_f32(sum_loc)) * cur_w
        running_denom = gl.fma(running_denom, old_w, row_sum)
        pv_s_mul = (cur_w * v_ts) * 67108864.0

        t_word, sel_tr1, sel_tr2, _, v_st_split = _v_transpose_coords(t4, g4, half, warp_lds_base)
        vp_id64 = page_id.to(gl.int64)
        vt_in64 = tok_in_page.to(gl.int64)
        v_seed_u32 = gl.load(v_seed_ptr + vp_id64 * v_sd_s0 + h_meta_off + vt_in64).to(gl.uint32)
        v_tok_bs = v_bs_ptr + vp_id64 * v_bs_s0 + h_v_bs_off + vt_in64 * V_WPB
        for vh in gl.static_range(N_VHALVES):
            for kl in gl.static_range(4):
                vp0, vp1, vp2, vp3 = _load_decode_16elems_tokmajor(
                    v_tok_bs, half, half_u, v_seed_u32, vh * 4 + kl,
                    (vh * 4 + kl) == N_KPAIRS - 1, V_BPW, L_BITS,
                    s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1,
                )  # fmt: skip
                vp0, vp1, vp2, vp3 = _transpose_4x4_inreg_single(
                    vp0, vp1, vp2, vp3, sel_tr1, sel_tr2
                )
                _xor4_pack_store_single(vp0, vp1, vp2, vp3, t_word, v_st_split, kl * 512)
            _wait_dscnt0()
            for kl in gl.static_range(4):
                vt0, vt1 = _lds_load_2u64(v_ld_lane_base, kl * 512, kl * 512 + 256, True)
                pv0 = uint8_int8_wmma(p_u64, vt0, None, 0, biased_init=True)
                pv1 = uint8_int8_wmma(p_u64, vt1, None, 1, biased_init=True)
                if vh * 4 + kl == 0:
                    a00 = _upd_acc8_vopd(a00, pv0, old_w, pv_s_mul, s_neg_bias, 0)
                    a01 = _upd_acc8_vopd(a01, pv1, old_w, pv_s_mul, s_neg_bias, 1)
                elif vh * 4 + kl == 1:
                    a10 = _upd_acc8_vopd(a10, pv0, old_w, pv_s_mul, s_neg_bias, 2)
                    a11 = _upd_acc8_vopd(a11, pv1, old_w, pv_s_mul, s_neg_bias, 3)
                elif vh * 4 + kl == 2:
                    a20 = _upd_acc8_vopd(a20, pv0, old_w, pv_s_mul, s_neg_bias, 4)
                    a21 = _upd_acc8_vopd(a21, pv1, old_w, pv_s_mul, s_neg_bias, 5)
                elif vh * 4 + kl == 3:
                    a30 = _upd_acc8_vopd(a30, pv0, old_w, pv_s_mul, s_neg_bias, 6)
                    a31 = _upd_acc8_vopd(a31, pv1, old_w, pv_s_mul, s_neg_bias, 7)
                elif vh * 4 + kl == 4:
                    a40 = _upd_acc8_vopd(a40, pv0, old_w, pv_s_mul, s_neg_bias, 8)
                    a41 = _upd_acc8_vopd(a41, pv1, old_w, pv_s_mul, s_neg_bias, 9)
                elif vh * 4 + kl == 5:
                    a50 = _upd_acc8_vopd(a50, pv0, old_w, pv_s_mul, s_neg_bias, 10)
                    a51 = _upd_acc8_vopd(a51, pv1, old_w, pv_s_mul, s_neg_bias, 11)
                elif vh * 4 + kl == 6:
                    a60 = _upd_acc8_vopd(a60, pv0, old_w, pv_s_mul, s_neg_bias, 12)
                    a61 = _upd_acc8_vopd(a61, pv1, old_w, pv_s_mul, s_neg_bias, 13)
                else:
                    a70 = _upd_acc8_vopd(a70, pv0, old_w, pv_s_mul, s_neg_bias, 14)
                    a71 = _upd_acc8_vopd(a71, pv1, old_w, pv_s_mul, s_neg_bias, 15)

    gl.barrier()
    md_val = gl.where(half == 0, running_max, running_denom).to(gl.uint32, bitcast=True)
    md_st_addr = smem_addr + (half * 64 + warp_id * 16 + lane16) * 4
    gl.inline_asm(
        "ds_store_b32 $0, $1 offset:0;\n\ts_wait_dscnt 0x0;",
        ("v", "v"),
        [md_st_addr, md_val],
        (),
        is_pure=False,
    )
    gl.barrier()

    row_md_addr = smem_addr + lane16 * 4
    m0_u, m1_u, m2_u, m3_u = _lds_load_4u32(row_md_addr, 0, 64, 128, 192)
    d0_u, d1_u, d2_u, d3_u = _lds_load_4u32(row_md_addr, 256, 320, 384, 448)
    m0, m1 = m0_u.to(gl.float32, bitcast=True), m1_u.to(gl.float32, bitcast=True)
    m2, m3 = m2_u.to(gl.float32, bitcast=True), m3_u.to(gl.float32, bitcast=True)
    d0, d1 = d0_u.to(gl.float32, bitcast=True), d1_u.to(gl.float32, bitcast=True)
    d2, d3 = d2_u.to(gl.float32, bitcast=True), d3_u.to(gl.float32, bitcast=True)
    has0, has1, has2, has3 = d0 > 0.0, d1 > 0.0, d2 > 0.0, d3 > 0.0
    m_glob = gl.maximum(
        gl.maximum(gl.where(has0, m0, -float("inf")), gl.where(has1, m1, -float("inf"))),
        gl.maximum(gl.where(has2, m2, -float("inf")), gl.where(has3, m3, -float("inf"))),
    )
    safe_m_glob = gl.where(m_glob > -float("inf"), m_glob, 0.0)
    w0 = gl.where(has0, gl.exp2(m0 - safe_m_glob), 0.0)
    w1 = gl.where(has1, gl.exp2(m1 - safe_m_glob), 0.0)
    w2 = gl.where(has2, gl.exp2(m2 - safe_m_glob), 0.0)
    w3 = gl.where(has3, gl.exp2(m3 - safe_m_glob), 0.0)
    den_glob = d0 * w0 + d1 * w1 + d2 * w2 + d3 * w3
    has_any = den_glob > 0.0
    inv_den_glob = gl.where(has_any, 1.0 / gl.maximum(den_glob, 1e-30), 0.0)
    lse_val = gl.where(has_any, m_glob + gl.log2(gl.maximum(den_glob, 1e-30)), -float("inf"))
    my_w = gl.where(warp_id == 0, w0, gl.where(warp_id == 1, w1, gl.where(warp_id == 2, w2, w3)))
    my_scale = my_w * inv_den_glob
    gl.barrier()

    COMPACT_PER_Q: gl.constexpr = (not IS_FALLBACK_M0) and IS_SPARSE_BLK4 and SPARSE_PER_QUERY
    OUT_M_STEP: gl.constexpr = GQA if COMPACT_PER_Q else BLOCK_M
    m_out_stride = M_pad if IS_FALLBACK_M0 else ((GQA * seq_q) if PACK_GQA else seq_q)
    out_m_row = q_row_base if IS_FALLBACK_M0 else (m_block * OUT_M_STEP + lane16.to(gl.int64))
    m_limit = (
        GQA
        if (IS_FALLBACK_M0 or COMPACT_PER_Q)
        else (m_out_stride - m_block.to(gl.int32) * BLOCK_M)
    )
    m_ok = lane16 < m_limit

    out_row_base = ((bh_eff * split_k + split_id) * m_out_stride + out_m_row) * HEAD_DIM
    lse_split_base = (bh_eff * split_k + split_id) * m_out_stride + out_m_row
    _merge_store_4warp_kp(
        smem_addr, a00, a01, my_scale, out_rot_ptr, out_row_base,
        warp_id, lane, half, 0, m_ok,
    )  # fmt: skip
    _merge_store_4warp_kp(
        smem_addr, a10, a11, my_scale, out_rot_ptr, out_row_base,
        warp_id, lane, half, 1, m_ok,
    )  # fmt: skip
    _merge_store_4warp_kp(
        smem_addr, a20, a21, my_scale, out_rot_ptr, out_row_base,
        warp_id, lane, half, 2, m_ok,
    )  # fmt: skip
    _merge_store_4warp_kp(
        smem_addr, a30, a31, my_scale, out_rot_ptr, out_row_base,
        warp_id, lane, half, 3, m_ok,
    )  # fmt: skip
    if HEAD_DIM == 256:
        _merge_store_4warp_kp(
            smem_addr, a40, a41, my_scale, out_rot_ptr, out_row_base,
            warp_id, lane, half, 4, m_ok,
        )  # fmt: skip
        _merge_store_4warp_kp(
            smem_addr, a50, a51, my_scale, out_rot_ptr, out_row_base,
            warp_id, lane, half, 5, m_ok,
        )  # fmt: skip
        _merge_store_4warp_kp(
            smem_addr, a60, a61, my_scale, out_rot_ptr, out_row_base,
            warp_id, lane, half, 6, m_ok,
        )  # fmt: skip
        _merge_store_4warp_kp(
            smem_addr, a70, a71, my_scale, out_rot_ptr, out_row_base,
            warp_id, lane, half, 7, m_ok,
        )  # fmt: skip
    lse_mask_m0 = (warp_id == 0) & (half == 0) & m_ok
    gl.store(lse_ptr + lse_split_base, lse_val, mask=lse_mask_m0)


__all__ = ["_trellis_decode_m0_rdna4_kernel"]
