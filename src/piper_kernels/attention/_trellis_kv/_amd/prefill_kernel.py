"""RDNA4 Gluon MODE 1 (cooperative multi-warp) Trellis V=1 L=11 prefill kernel."""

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
    _barrier_signal,
    _barrier_wait,
    _compute_dense_window_tile_bounds,
    _compute_sparse_window_bounds_rdna4,
    _decode_k4_16_dot4,
    _exp_sum_pack_8_lds,
    _gload_b128_u32x4,
    _hoist_rdna4_consts,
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
    _resolve_tile_tokens_rdna4,
    _scale_mask_8_vopd,
    _sched_barrier,
    _swizzle4_nowait,
    _swizzle_xor16_f32,
    _swizzle_xor16_u32,
    _transpose_4x4_inreg_single,
    _upd_acc8_vopd,
    _v_transpose_coords,
    _wait_dscnt0,
    _wait_dscnt4_4u64,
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
    seed_addr,
    w_kp,
    half,
    pair_i: gl.constexpr,
    N_W_KP: gl.constexpr,
    N_KP_PER_WARP: gl.constexpr,
):
    """Load 2 kps of 4-bpw bitstream via ONE global_load_b128 + 1 masked overlap/seed load."""
    kp0_w = (w_kp * N_KP_PER_WARP + pair_i * 2) * 4
    r0, r1, r2, r3 = _gload_b128_u32x4(tok_bs, kp0_w + half * 4)
    if pair_i == (N_KP_PER_WARP // 2) - 1:
        is_last_half = (w_kp == (N_W_KP - 1)) & (half == 1)
        need_next = (half == 1) & (~is_last_half)
        wn = gl.where(
            is_last_half,
            gl.load(seed_addr, mask=is_last_half, other=0).to(gl.uint32),
            gl.load(tok_bs + kp0_w + 8, mask=need_next, other=0),
        )
    else:
        wn = gl.load(tok_bs + kp0_w + 8, mask=half == 1, other=0)
    return r0, r1, r2, r3, wn


@gluon.jit
def _decode_k_pair_k4(
    kr0, kr1, kr2, kr3, k_wn, half, L_BITS: gl.constexpr, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1
):
    kp00, kp01, kp02, kp03 = _decode_k4_16_dot4(
        kr0, kr1, kr2, L_BITS, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1
    )
    kr4 = gl.where(half == 0, _swizzle_xor16_u32(kr0), k_wn)
    kp10, kp11, kp12, kp13 = _decode_k4_16_dot4(
        kr2, kr3, kr4, L_BITS, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1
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
    L_BITS: gl.constexpr,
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
        vr0, vr1, vr2, L_BITS, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1
    )
    ta0, ta1, ta2, ta3 = _swizzle4_nowait(va0, va1, va2, va3, "0x041f")
    vb0, vb1, vb2, vb3 = _decode_k4_16_dot4(
        vr2, vr3, vr4, L_BITS, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1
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
    SIGNAL_AFTER_LOAD: gl.constexpr,
    N_KPAIRS: gl.constexpr,
    Q_IN_REG: gl.constexpr,
    q_regs,
):
    """Zero-copy 2-bank QK WMMA pass over D=128 or D=256 with double-buffered LDS pipelining."""
    ka, kb, kc, kd = _lds_load_quad_256(k_ld_lane_base, lds_off)
    a0 = None
    a1 = None
    for kp in gl.static_range(N_KPAIRS):
        if Q_IN_REG:
            qa = q_regs[kp * 2]
            qb = q_regs[kp * 2 + 1]
        else:
            qa = gl.load(q_u64_ptr + q_row_u64 + kp * 4 + 0)
            qb = gl.load(q_u64_ptr + q_row_u64 + kp * 4 + 1)
        if kp < N_KPAIRS - 1:
            nka, nkb, nkc, nkd = _lds_load_quad_256(k_ld_lane_base, lds_off + (kp + 1) * 2048)
            ka, kb, kc, kd = _wait_dscnt4_4u64(ka, kb, kc, kd)
        else:
            ka, kb, kc, kd = _wait_dscnt_4u64(ka, kb, kc, kd)
            if SIGNAL_AFTER_LOAD:
                _barrier_signal()
        a0 = int8_wmma(qa, ka, a0, 0, False, True)
        a0 = int8_wmma(qb, kb, a0, 0, False, True)
        a1 = int8_wmma(qa, kc, a1, 1, False, True)
        a1 = int8_wmma(qb, kd, a1, 1, False, True)
        if kp < N_KPAIRS - 1:
            ka, kb, kc, kd = nka, nkb, nkc, nkd
    return a0, a1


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
def _trellis_prefill_m1_rdna4_kernel(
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
    num_blocks_ptr,  # [B] or [B, Q] or [B, (Hkv,) n_groups] int32
    tail_len_ptr,  # [B] int32 (dummy when not HAS_TAIL_LEN)
    q_offsets_ptr,  # [B] int32 (dummy when not HAS_Q_OFFSETS)
    union_mask_ptr,  # [B, (Hkv,) n_groups, u_cap, MASK_WORDS] int32
    union_cnt_ptr,  # unused in MODE 1
    out_rot_ptr,  # [B, H_eff, split_k, M_pad, D] fp32
    lse_ptr,  # [B, H_eff, split_k, M_pad] fp32 (base-2 log)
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
    """RDNA4 cooperative multi-warp prefill kernel (BLOCK_M = 64 / 128 / 256)."""
    HAS_WINDOW: gl.constexpr = (not IS_SPARSE_BLK4) and (HAS_WIN_LEFT or HAS_WIN_RIGHT)
    HAS_SPARSE_WINDOW: gl.constexpr = (
        (not HAS_UNION_MASK) and IS_SPARSE_BLK4 and (HAS_WIN_LEFT or HAS_WIN_RIGHT)
    )
    MASK_WORDS: gl.constexpr = 4 if SPARSE_GROUP_Q > 16 else 2
    M_BLOCKS_PER_Q: gl.constexpr = (GQA + BLOCK_M - 1) // BLOCK_M
    NUM_WARPS: gl.constexpr = BLOCK_M // 16
    THREADS: gl.constexpr = NUM_WARPS * 32
    K_WPB: gl.constexpr = (K_BPW * HEAD_DIM) // 32
    V_WPB: gl.constexpr = (V_BPW * HEAD_DIM) // 32
    N_KPAIRS: gl.constexpr = HEAD_DIM // 32
    BLKS4_PER_PAGE: gl.constexpr = PAGE_TOK // 4
    LOG2_PT: gl.constexpr = 4 if PAGE_TOK == 16 else (5 if PAGE_TOK == 32 else 6)
    LOG2_B4: gl.constexpr = LOG2_PT - 2

    N_W_KP: gl.constexpr = NUM_WARPS // 4
    N_KP_PER_WARP: gl.constexpr = N_KPAIRS // N_W_KP
    N_KP_PAIRS: gl.constexpr = N_KP_PER_WARP // 2
    DISJOINT_KV: gl.constexpr = N_KP_PER_WARP <= 2
    KV_BYTES: gl.constexpr = 8192 if HEAD_DIM == 128 else 16384
    V_LDS_OFF: gl.constexpr = KV_BYTES if DISJOINT_KV else 0
    META_BASE_OFF: gl.constexpr = (KV_BYTES * 2) if DISJOINT_KV else KV_BYTES
    SMEM_WORDS: gl.constexpr = 16384 if (HEAD_DIM == 256 and DISJOINT_KV) else 8192
    Q_IN_REG: gl.constexpr = (HEAD_DIM == 128) or ((BLOCK_M == 256) and (not HAS_WINDOW))
    USE_B128_K4: gl.constexpr = (K_BPW == 4) and (N_KP_PER_WARP >= 2)
    USE_B128_V4: gl.constexpr = (V_BPW == 4) and (N_KP_PER_WARP >= 2)
    FAST_PREFETCH: gl.constexpr = IS_SPARSE_BLK4 and HAS_PAGE_TABLE and (not HAS_SPARSE_WINDOW)
    PREF_BT_KP: gl.constexpr = 1 if HEAD_DIM == 128 else 3
    PREF_PT_KP: gl.constexpr = 2 if HEAD_DIM == 128 else 6

    m_block = gl.program_id(0).to(gl.int64)
    bh_eff = gl.program_id(1).to(gl.int64)
    split_id = gl.program_id(2).to(gl.int64)

    b = bh_eff // H_eff
    h_eff = bh_eff % H_eff
    h_kv = h_eff if PACK_GQA else (h_eff // GQA)
    q_idx = (
        (m_block if M_BLOCKS_PER_Q == 1 else (m_block // M_BLOCKS_PER_Q))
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
    w_tok = warp_id & 3
    w_kp = warp_id >> 2
    is_wkp0 = w_kp == 0
    t4 = lane16 & 3
    g4 = lane16 >> 2

    m_row_scalar = m_block * BLOCK_M
    q_row_local = warp_id * 16 + lane16
    q_row_base = m_row_scalar + q_row_local.to(gl.int64)

    if IS_SPARSE_BLK4:
        nb_off = (
            b * nb_sb
            + (h_kv * nb_sh if (SPARSE_PER_HEAD and HAS_UNION_MASK) else 0)
            + (q_idx * nb_sq if SPARSE_PER_QUERY else 0)
        )
        raw_nb = gl.load(num_blocks_ptr + nb_off).to(gl.int32)
        if HAS_UNION_MASK:  # noqa: SIM102
            if raw_nb < 0:
                return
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
    if HAS_WINDOW:
        k_lo_clamped = k_lo_clamped - half * 8
        k_hi_clamped = k_hi_clamped - half * 8

    s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1, s_p400, s_neginf, s_neg_bias = _hoist_rdna4_consts(
        L_BITS
    )

    if HAS_UNION_MASK:
        q_loc_row = q_row_local // GQA
        q_sh_lo = gl.minimum(q_loc_row, 31 if MASK_WORDS == 4 else 15).to(gl.uint32)
    else:
        q_sh_lo = gl.zeros([THREADS], gl.uint32, layout)

    bh_m_scalar = bh_eff * M_pad + m_row_scalar
    q_scale = gl.load(q_scale_ptr + bh_m_scalar + q_row_local)
    q_u64_ptr = q_int8_ptr.to(gl.pointer_type(gl.uint64)) + bh_m_scalar * (HEAD_DIM // 8)
    q_row_u64 = q_row_local * (HEAD_DIM // 8) + half * 2
    zu64 = gl.zeros([THREADS], gl.uint64, layout)
    if Q_IN_REG:
        qa0 = gl.load(q_u64_ptr + q_row_u64 + 0)
        qb0 = gl.load(q_u64_ptr + q_row_u64 + 1)
        qa1 = gl.load(q_u64_ptr + q_row_u64 + 4)
        qb1 = gl.load(q_u64_ptr + q_row_u64 + 5)
        qa2 = gl.load(q_u64_ptr + q_row_u64 + 8)
        qb2 = gl.load(q_u64_ptr + q_row_u64 + 9)
        qa3 = gl.load(q_u64_ptr + q_row_u64 + 12)
        qb3 = gl.load(q_u64_ptr + q_row_u64 + 13)
        if HEAD_DIM == 256:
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

    smem = gl.allocate_shared_memory(gl.uint32, [SMEM_WORDS], _ID_SHARED)
    smem_addr = gl.inline_asm("v_mov_b32 $0, $1;", ("=v", "v"), [smem], gl.int32, is_pure=False)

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

    warp_k_base = smem_addr + w_kp * (N_KP_PER_WARP * 2048) + w_tok * 512
    k_st_pair = warp_k_base + half * 2048 + lane16 * 8
    k_st_split = warp_k_base + lane * 8
    k_ld_lane_base = smem_addr + lane * 8
    ld_m1 = smem_addr + META_BASE_OFF + (half * 8) * 4
    ld_um = (
        smem_addr
        + META_BASE_OFF
        + _UM_LDS_OFF
        + (half * 16 if (HAS_UNION_MASK and MASK_WORDS == 2) else half * 32)
    )
    st_m1 = smem_addr + META_BASE_OFF + w_kp * 1024 + (w_tok * 16 + lane16) * 4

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
    um_row = (
        union_mask_ptr
        + (
            b * bt_s0
            + (h_kv * bt_s1 if (HAS_UNION_MASK and SPARSE_PER_HEAD) else 0)
            + (q_idx * bt_sq if HAS_UNION_MASK else 0)
        )
        * MASK_WORDS
    )

    blk_lim = gl.maximum(active_items - 1, 0)
    pg_lim = gl.maximum(max_pages - 1, 0)
    if FAST_PREFETCH:
        if t_start < t_end:
            blk4_slot = t_start * 16 + w_tok * 4 + g4
            in_blks = blk4_slot < active_items
            raw_blk4 = gl.load(bt_row + gl.minimum(blk4_slot, blk_lim).to(gl.int64)).to(gl.int32)
            blk_ok = in_blks & (raw_blk4 >= 0)
            blk_nn = gl.where(blk_ok, raw_blk4, 0)
            if HAS_UNION_MASK:
                um_word_idx = (
                    (gl.minimum(blk4_slot, blk_lim) * 2 + (t4 >> 1))
                    if MASK_WORDS == 2
                    else (gl.minimum(blk4_slot, blk_lim) * 4 + t4)
                )
                raw_um = gl.load(um_row + um_word_idx.to(gl.int64)).to(gl.uint32)
            else:
                raw_um = gl.zeros([THREADS], gl.uint32, layout)
            logical_p = blk_nn >> LOG2_B4
            lp_ok = blk_ok & (logical_p < max_pages)
            raw_page = gl.load(pt_row + gl.minimum(logical_p, pg_lim).to(gl.int64) * pt_sp).to(
                gl.int32
            )
            tok_valid = lp_ok & (raw_page >= 0) & (raw_page < num_pool_pages)
            page_id = gl.where(tok_valid, raw_page, 0)
            tok_in_page = gl.where(tok_valid, ((blk_nn & (BLKS4_PER_PAGE - 1)) << 2) | t4, 0)
        else:
            tok_valid = gl.zeros([THREADS], gl.int1, layout)
            page_id = gl.zeros([THREADS], gl.int32, layout)
            tok_in_page = gl.zeros([THREADS], gl.int32, layout)
            raw_um = gl.zeros([THREADS], gl.uint32, layout)

    for tile_idx in range(t_start, t_end):
        if not FAST_PREFETCH:
            tok_valid, page_id, tok_in_page, raw_um = _resolve_tile_tokens_rdna4(
                tile_idx, w_tok, lane16, active_items, max_pages, num_pool_pages,
                bt_row, pt_row, pt_sp, um_row, sp_blk_lo, sp_rem_lo, sp_blk_hi, sp_rem_hi,
                IS_SPARSE_BLK4, HAS_PAGE_TABLE, HAS_SPARSE_WINDOW, HAS_WIN_LEFT, HAS_WIN_RIGHT,
                HAS_UNION_MASK, MASK_WORDS, PAGE_TOK, LOG2_PT, LOG2_B4, BLKS4_PER_PAGE,
            )  # fmt: skip

        page_id64 = page_id.to(gl.int64)
        tok_in_p64 = tok_in_page.to(gl.int64)
        k_tok_bs = k_bs_ptr + page_id64 * k_bs_s0 + h_k_bs_off + tok_in_p64 * K_WPB
        k_seed_addr = k_seed_ptr + page_id64 * k_sd_s0 + h_meta_off + tok_in_p64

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
            if HAS_UNION_MASK
            else gl.where(tok_valid, 0.0, -float("inf")).to(gl.uint32, bitcast=True)
        )
        st_um = (
            (
                smem_addr
                + META_BASE_OFF
                + w_kp * 1024
                + _UM_LDS_OFF
                + (w_tok * 8 + (lane16 >> 1)) * 4
            )
            if (HAS_UNION_MASK and MASK_WORDS == 2)
            else (st_m1 + _UM_LDS_OFF)
        )
        last_wkp_h1 = (half == 1) if N_W_KP == 1 else ((w_kp == (N_W_KP - 1)) & (half == 1))

        # Stage 1: Cooperative K (+ V together when DISJOINT_KV: <=2 kps/warp -> 2 barriers/tile).
        if DISJOINT_KV:
            t_word, sel_tr1, sel_tr2, v_st_pair, v_st_split = _v_transpose_coords(
                t4, g4, half, warp_k_base + V_LDS_OFF
            )
            v_tok_bs = v_bs_ptr + page_id64 * v_bs_s0 + h_v_bs_off + tok_in_p64 * V_WPB
            v_seed_addr = v_seed_ptr + page_id64 * v_sd_s0 + h_meta_off + tok_in_p64
            if USE_B128_K4 and USE_B128_V4:
                # Hot path (D=256 bm=256, D=128 bm=128, K4V4): issue K+V b128 together before wait!
                kr0, kr1, kr2, kr3, k_wn = _load_b128_pair_k4(
                    k_tok_bs, k_seed_addr, w_kp, half, 0, N_W_KP, N_KP_PER_WARP
                )
                vr0, vr1, vr2, vr3, v_wn = _load_b128_pair_k4(
                    v_tok_bs, v_seed_addr, w_kp, half, 0, N_W_KP, N_KP_PER_WARP
                )
                kp00, kp01, kp02, kp03, kp10, kp11, kp12, kp13 = _decode_k_pair_k4(
                    kr0, kr1, kr2, kr3, k_wn, half, L_BITS,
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
                    L_BITS, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1,
                )  # fmt: skip
                _xor4_pack_store_pair(
                    va0, va1, va2, va3, vb0, vb1, vb2, vb3, t_word, v_st_pair, 0, 256
                )
            else:
                if tile_idx > t_start:
                    _barrier_wait()
                _store_tile_meta_m1(st_m1, st_um, half, k_sc_tok, v_sc_tok, um_or_vb, v_wmax)
                k_seed_w = gl.load(k_seed_addr, mask=last_wkp_h1, other=0).to(gl.uint32)
                for loc in gl.static_range(N_KP_PER_WARP):
                    kp_i = w_kp * N_KP_PER_WARP + loc
                    last_m = (
                        (w_kp == (N_W_KP - 1))
                        if ((loc == N_KP_PER_WARP - 1) and N_W_KP > 1)
                        else None
                    )
                    kp0, kp1, kp2, kp3 = _load_decode_16elems_tokmajor(
                        k_tok_bs, half, half_u, k_seed_w, kp_i, loc == N_KP_PER_WARP - 1,
                        K_BPW, L_BITS, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1,
                        LAST_LANE_MASK=last_m,
                    )  # fmt: skip
                    _lds_store_pair_256_nowait(
                        k_st_split, _pack_u32x2(kp0, kp1), _pack_u32x2(kp2, kp3), loc * 2048
                    )
                    _sched_barrier()
                v_seed_w = gl.load(v_seed_addr, mask=last_wkp_h1, other=0).to(gl.uint32)
                for loc in gl.static_range(N_KP_PER_WARP):
                    kp_i = w_kp * N_KP_PER_WARP + loc
                    last_m = (
                        (w_kp == (N_W_KP - 1))
                        if ((loc == N_KP_PER_WARP - 1) and N_W_KP > 1)
                        else None
                    )
                    va0, va1, va2, va3 = _load_decode_16elems_tokmajor(
                        v_tok_bs, half, half_u, v_seed_w, kp_i, loc == N_KP_PER_WARP - 1,
                        V_BPW, L_BITS, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1,
                        LAST_LANE_MASK=last_m,
                    )  # fmt: skip
                    va0, va1, va2, va3 = _transpose_4x4_inreg_single(
                        va0, va1, va2, va3, sel_tr1, sel_tr2
                    )
                    _xor4_pack_store_single(va0, va1, va2, va3, t_word, v_st_split, loc * 2048)
                    _sched_barrier()
        elif USE_B128_K4:
            for pair_i in gl.static_range(N_KP_PAIRS):
                kr0, kr1, kr2, kr3, k_wn = _load_b128_pair_k4(
                    k_tok_bs, k_seed_addr, w_kp, half, pair_i, N_W_KP, N_KP_PER_WARP
                )
                kp00, kp01, kp02, kp03, kp10, kp11, kp12, kp13 = _decode_k_pair_k4(
                    kr0, kr1, kr2, kr3, k_wn, half, L_BITS,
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
            k_seed_w = gl.load(k_seed_addr, mask=last_wkp_h1, other=0).to(gl.uint32)
            for loc in gl.static_range(N_KP_PER_WARP):
                kp_i = w_kp * N_KP_PER_WARP + loc
                last_m = (
                    (w_kp == (N_W_KP - 1)) if ((loc == N_KP_PER_WARP - 1) and N_W_KP > 1) else None
                )
                kp0, kp1, kp2, kp3 = _load_decode_16elems_tokmajor(
                    k_tok_bs, half, half_u, k_seed_w, kp_i, loc == N_KP_PER_WARP - 1,
                    K_BPW, L_BITS, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1,
                    LAST_LANE_MASK=last_m,
                )  # fmt: skip
                _lds_store_pair_256_nowait(
                    k_st_split, _pack_u32x2(kp0, kp1), _pack_u32x2(kp2, kp3), loc * 2048
                )
                _sched_barrier()

        _wait_dscnt0()
        gl.barrier()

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

        # Stage 2: 2-pass QK WMMA + hidden-LDS VOPD Scale & Mask.
        q_sh_hi = (q_sh_lo + 16) if (HAS_UNION_MASK and MASK_WORDS == 2) else q_sh_lo
        qk0, qk1 = _qk_pass_m1(
            k_ld_lane_base, q_u64_ptr, q_row_u64, 0, False, N_KPAIRS, Q_IN_REG, q_regs
        )
        sa, m0 = _scale_mask_8_vopd(
            qk0, q_scale, ld_m1, ld_um, 0, 0, q_sh_lo, q_sh_hi, s_neginf, 0,
            HAS_UNION_MASK, MASK_WORDS,
        )  # fmt: skip
        sb, m1 = _scale_mask_8_vopd(
            qk1, q_scale, ld_m1, ld_um, 64, 32, q_sh_lo, q_sh_hi, s_neginf, 1,
            HAS_UNION_MASK, MASK_WORDS,
        )  # fmt: skip
        if HAS_WINDOW:
            sa, m0 = _mask_8_scores(sa, 0, rel_lo, rel_hi, HAS_WIN_LEFT, HAS_WIN_RIGHT)
            sb, m1 = _mask_8_scores(sb, 16, rel_lo, rel_hi, HAS_WIN_LEFT, HAS_WIN_RIGHT)
        q_row_p2 = (
            q_row_u64
            if Q_IN_REG
            else gl.inline_asm_elementwise(
                "", "=v,0", [q_row_u64], dtype=gl.int32, is_pure=False, pack=1
            )
        )

        qk2, qk3 = _qk_pass_m1(
            k_ld_lane_base, q_u64_ptr, q_row_p2, 1024, not DISJOINT_KV, N_KPAIRS, Q_IN_REG, q_regs
        )
        sc, m2 = _scale_mask_8_vopd(
            qk2, q_scale, ld_m1, ld_um, 128, 64, q_sh_lo, q_sh_hi, s_neginf, 0,
            HAS_UNION_MASK, MASK_WORDS,
        )  # fmt: skip
        sd, m3 = _scale_mask_8_vopd(
            qk3, q_scale, ld_m1, ld_um, 192, 96, q_sh_lo, q_sh_hi, s_neginf, 1,
            HAS_UNION_MASK, MASK_WORDS,
        )  # fmt: skip
        if HAS_WINDOW:
            sc, m2 = _mask_8_scores(sc, 32, rel_lo, rel_hi, HAS_WIN_LEFT, HAS_WIN_RIGHT)
            sd, m3 = _mask_8_scores(sd, 48, rel_lo, rel_hi, HAS_WIN_LEFT, HAS_WIN_RIGHT)

        # Stage 3: Online softmax + pre-issued LDS v_scale + exp2 + UINT8 packing.
        m_loc = gl.maximum(gl.maximum(m0, m1), gl.maximum(m2, m3))
        running_max, old_w, cur_w, safe_tile_max = _online_softmax_update(running_max, m_loc)
        neg_tile_max = -safe_tile_max

        vm0_u, vm1_u, vm2_u, vm3_u = _lds_load_4u32(
            smem_addr + META_BASE_OFF + _AUX_LDS_OFF, 0, 64, 128, 192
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
        if not DISJOINT_KV:
            _sched_barrier()
            t_word, sel_tr1, sel_tr2, v_st_pair, v_st_split = _v_transpose_coords(
                t4, g4, half, warp_k_base
            )
            vp_id64 = page_id.to(gl.int64)
            vt_in64 = tok_in_page.to(gl.int64)
            v_tok_bs = v_bs_ptr + vp_id64 * v_bs_s0 + h_v_bs_off + vt_in64 * V_WPB
            v_seed_addr = v_seed_ptr + vp_id64 * v_sd_s0 + h_meta_off + vt_in64
            if USE_B128_V4:
                for pair_i in gl.static_range(N_KP_PAIRS):
                    vr0, vr1, vr2, vr3, v_wn = _load_b128_pair_k4(
                        v_tok_bs, v_seed_addr, w_kp, half, pair_i, N_W_KP, N_KP_PER_WARP
                    )
                    va0, va1, va2, va3, vb0, vb1, vb2, vb3 = _decode_transpose_v_pair_k4(
                        vr0, vr1, vr2, vr3, v_wn, half, sel_tr1, sel_tr2,
                        L_BITS, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1,
                    )  # fmt: skip
                    if pair_i == 0:
                        _barrier_wait()
                    _xor4_pack_store_pair(
                        va0, va1, va2, va3, vb0, vb1, vb2, vb3,
                        t_word, v_st_pair, pair_i * 4096, pair_i * 4096 + 256,
                    )  # fmt: skip
                    _sched_barrier()
            else:
                v_seed_w = gl.load(v_seed_addr, mask=last_wkp_h1, other=0).to(gl.uint32)
                for loc in gl.static_range(N_KP_PER_WARP):
                    kp_v = w_kp * N_KP_PER_WARP + loc
                    last_m = (
                        (w_kp == (N_W_KP - 1))
                        if ((loc == N_KP_PER_WARP - 1) and N_W_KP > 1)
                        else None
                    )
                    va0, va1, va2, va3 = _load_decode_16elems_tokmajor(
                        v_tok_bs, half, half_u, v_seed_w, kp_v, loc == N_KP_PER_WARP - 1,
                        V_BPW, L_BITS, s_mask, s_mul, s_3f, s_m32002, s_p0, s_p1,
                        LAST_LANE_MASK=last_m,
                    )  # fmt: skip
                    va0, va1, va2, va3 = _transpose_4x4_inreg_single(
                        va0, va1, va2, va3, sel_tr1, sel_tr2
                    )
                    if loc == 0:
                        _barrier_wait()
                    _xor4_pack_store_single(va0, va1, va2, va3, t_word, v_st_split, loc * 2048)
                    _sched_barrier()
            _wait_dscnt0()
            gl.barrier()

        # Stage 5: PV WMMA + 12-cycle mul-first pinned-VOPD Acc + staggered next-tile prefetch.
        v0a, v0b, v1a, v1b = _lds_load_quad_256(k_ld_lane_base, V_LDS_OFF)
        for kp in gl.static_range(N_KPAIRS):
            v2a, v2b, v3a, v3b = _lds_load_quad_256(k_ld_lane_base, V_LDS_OFF + kp * 2048 + 1024)
            v0a, v0b, v1a, v1b = _wait_dscnt4_4u64(v0a, v0b, v1a, v1b)
            if FAST_PREFETCH and (kp == PREF_BT_KP):
                nxt_tile = tile_idx + 1
                blk4_slot = nxt_tile * 16 + w_tok * 4 + g4
                in_blks = blk4_slot < active_items
                raw_blk4 = gl.load(bt_row + gl.minimum(blk4_slot, blk_lim).to(gl.int64)).to(
                    gl.int32
                )
                if HAS_UNION_MASK:
                    um_word_idx = (
                        (gl.minimum(blk4_slot, blk_lim) * 2 + (t4 >> 1))
                        if MASK_WORDS == 2
                        else (gl.minimum(blk4_slot, blk_lim) * 4 + t4)
                    )
                    raw_um = gl.load(um_row + um_word_idx.to(gl.int64)).to(gl.uint32)
            pv0 = uint8_int8_wmma(p_u64_0, v0a, None, 0, biased_init=True)
            pv1 = uint8_int8_wmma(p_u64_0, v0b, None, 1, biased_init=True)
            pv0 = uint8_int8_wmma(p_u64_1, v1a, pv0, 0, biased_init=False)
            pv1 = uint8_int8_wmma(p_u64_1, v1b, pv1, 1, biased_init=False)
            if kp < N_KPAIRS - 1:
                v0a, v0b, v1a, v1b = _lds_load_quad_256(k_ld_lane_base, V_LDS_OFF + (kp + 1) * 2048)
                v2a, v2b, v3a, v3b = _wait_dscnt4_4u64(v2a, v2b, v3a, v3b)
            else:
                v2a, v2b, v3a, v3b = _wait_dscnt_4u64(v2a, v2b, v3a, v3b)
                if tile_idx + 1 < t_end:
                    _barrier_signal()
            if FAST_PREFETCH and (kp == PREF_PT_KP):
                blk_ok = in_blks & (raw_blk4 >= 0)
                blk_nn = gl.where(blk_ok, raw_blk4, 0)
                logical_p = blk_nn >> LOG2_B4
                lp_ok = blk_ok & (logical_p < max_pages)
                raw_page = gl.load(pt_row + gl.minimum(logical_p, pg_lim).to(gl.int64) * pt_sp).to(
                    gl.int32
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
        if FAST_PREFETCH:
            tok_valid = lp_ok & (raw_page >= 0) & (raw_page < num_pool_pages)
            page_id = gl.where(tok_valid, raw_page, 0)
            tok_in_page = gl.where(tok_valid, ((blk_nn & (BLKS4_PER_PAGE - 1)) << 2) | t4, 0)

    has_work = running_denom > 0.0
    inv_den = gl.where(has_work, 1.0 / gl.maximum(running_denom, 1e-30), 0.0)
    lse_val = gl.where(
        has_work, running_max + gl.log2(gl.maximum(running_denom, 1e-30)), -float("inf")
    )
    lse_split_scalar = (bh_eff * split_k + split_id) * M_pad + m_row_scalar
    out_rot_base = out_rot_ptr + lse_split_scalar * HEAD_DIM
    out_row_base = q_row_local.to(gl.int64) * HEAD_DIM
    lse_split_base = lse_split_scalar + q_row_local.to(gl.int64)
    _store_acc8_tuple_out(out_rot_base, out_row_base, a00, a01, inv_den, half, 0)
    _store_acc8_tuple_out(out_rot_base, out_row_base, a10, a11, inv_den, half, 1)
    _store_acc8_tuple_out(out_rot_base, out_row_base, a20, a21, inv_den, half, 2)
    _store_acc8_tuple_out(out_rot_base, out_row_base, a30, a31, inv_den, half, 3)
    if HEAD_DIM == 256:
        _store_acc8_tuple_out(out_rot_base, out_row_base, a40, a41, inv_den, half, 4)
        _store_acc8_tuple_out(out_rot_base, out_row_base, a50, a51, inv_den, half, 5)
        _store_acc8_tuple_out(out_rot_base, out_row_base, a60, a61, inv_den, half, 6)
        _store_acc8_tuple_out(out_rot_base, out_row_base, a70, a71, inv_den, half, 7)
    gl.store(lse_ptr + lse_split_base, lse_val, mask=half == 0)


__all__ = ["_trellis_prefill_m1_rdna4_kernel"]
