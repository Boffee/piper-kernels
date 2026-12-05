"""NVIDIA SM12x warp-specialized ping-pong MODE 1 Trellis KV prefill kernel.

Uses Triton Gluon ``gl.warp_specialize`` with dynamic ``setmaxnreg`` reallocation and
``mbarrier`` ring synchronization to overlap INT32 Trellis KV decoding + 4x4 V-transpose
on producer warps directly against Tensor Core QK/PV MMAs and SFU softmax on consumer warps:
- ``HEAD_DIM == 128, BLOCK_M == 128``: 4 producer warps (64/80/88 regs by BPW)
  + 8 consumer warps (216/208/200 regs), 3-stage SMEM ring (68 KB dense / 72 KB union <= 99 KB).
- ``HEAD_DIM == 256, BLOCK_M == 128``: 4 producer warps (88 regs) + 8 consumer warps (208 regs),
  2-stage SMEM ring + hybrid Q staging (q_lo in regs, q_hi in 16/20 KB warp-private SMEM,
  82-86 KB <= 99 KB; zero Split-D QK exchange or consumer barriers).
- ``HEAD_DIM == 256, BLOCK_M == 64``:  8 producer warps (64 regs) + 8 consumer warps (192 regs),
  2-stage SMEM ring (84 KB <= 99 KB, Split-D for small-M / per-query sparse union).
"""

# Gluon JIT kernels use uppercase constexpr conventions, wide pointer signatures, and
# untyped Gluon tensor locals.
# ruff: noqa: ANN001, ANN202, N803, N806, PLR0913, PLR0915, PLR0917
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false, reportOptionalMemberAccess=false, reportUnboundVariable=false

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.hopper import mbarrier

from .attention_helpers import (
    _ID_SHARED,
    _compute_sparse_window_bounds,
    _compute_tile_window_bounds,
    _epilogue_coords,
)
from .isa import shared_address
from .prefill_helpers import (
    _M1_SUB_BYTES,
    _M1_TILE_BLKS4,
    _M1_TILE_TOK,
    _m1_adjust_window_bounds,
    _m1_decode_store_k_16b_smem,
    _m1_decode_transpose_store_v_smem,
    _m1_k_ldm_base,
    _m1_kv_smem_store_addrs,
    _m1_load_k_and_scales,
    _m1_load_kv_burst,
    _m1_load_q_tile,
    _m1_load_q_tile_hybrid,
    _m1_load_v_burst,
    _m1_prefetch_tok_meta,
    _m1_pv_tile_64tok,
    _m1_pv_tile_64tok_full_d256,
    _m1_qk_tile_64tok,
    _m1_qk_tile_64tok_full_d256,
    _m1_softmax_pack_64tok,
    _m1_sparse_row_ptrs,
    _m1_stage_8tok_pass,
    _m1_store_epilogue,
    _m1_store_stage_meta,
    _m1_union_row_bits,
)


@gluon.jit
def _m1_ws_produce_full_d256_tile(
    empty_bar,
    it,
    tile_idx,
    slot,
    phase,
    stage_off,
    meta_addr,
    tok_w0,
    tok_w1,
    k_st0,
    v_st0,
    tbl,
    sp_win,
    h_kv64,
    h_meta_off,
    kv_ptrs,
    lane,
    tid4,
    g_lo,
    zero_i32,
    zero_u32,
    one_i32,
    false_v,
    true_v,
    N_STAGES: gl.constexpr,
    PAGE_TOK: gl.constexpr,
    K_WPB: gl.constexpr,
    V_WPB: gl.constexpr,
    K_BPW: gl.constexpr,
    V_BPW: gl.constexpr,
    IS_SPARSE_BLK4: gl.constexpr,
    HAS_PAGE_TABLE: gl.constexpr,
    HAS_SPARSE_WINDOW: gl.constexpr,
    HAS_WIN_LEFT: gl.constexpr,
    HAS_WIN_RIGHT: gl.constexpr,
    HAS_UNION_MASK: gl.constexpr,
    MASK_WORDS: gl.constexpr,
):
    """4-warp full-D=256 producer tile: load scales once and overlap bursts against decodes."""
    (
        _k_sc, _v_sc, k_seed_ptr, _v_sd, k_bs_ptr, _v_bs,
        _k_scs, _v_scs, k_sd_s0, _v_sds, k_bs_s0, _v_bss,
    ) = kv_ptrs  # fmt: skip
    p0_pid, p0_tip, p0_val, p0_um = _m1_prefetch_tok_meta(
        tile_idx, tok_w0, tbl, sp_win, zero_u32, PAGE_TOK,
        IS_SPARSE_BLK4, HAS_PAGE_TABLE, HAS_SPARSE_WINDOW, HAS_WIN_LEFT, HAS_WIN_RIGHT,
        HAS_UNION_MASK, MASK_WORDS,
    )  # fmt: skip
    p0_p64, p0_t64, p0_ks, p0_vs, p0_kb0 = _m1_load_k_and_scales(
        p0_pid, p0_tip, p0_val, h_kv64, h_meta_off, kv_ptrs, zero_i32, false_v, tid4,
        True, PAGE_TOK, K_WPB, K_BPW,
    )  # fmt: skip
    p0_vb0 = _m1_load_v_burst(
        p0_p64, p0_t64, p0_val, h_kv64, h_meta_off, kv_ptrs, zero_i32, false_v, tid4,
        True, PAGE_TOK, V_WPB, V_BPW,
    )  # fmt: skip
    p0_kb1 = _m1_load_kv_burst(
        k_seed_ptr, k_bs_ptr, k_sd_s0, k_bs_s0, p0_p64, p0_t64, h_kv64, h_meta_off,
        p0_val, one_i32, true_v, tid4, True, PAGE_TOK, K_WPB, K_BPW,
    )  # fmt: skip
    p1_pid, p1_tip, p1_val, p1_um = _m1_prefetch_tok_meta(
        tile_idx, tok_w1, tbl, sp_win, zero_u32, PAGE_TOK,
        IS_SPARSE_BLK4, HAS_PAGE_TABLE, HAS_SPARSE_WINDOW, HAS_WIN_LEFT, HAS_WIN_RIGHT,
        HAS_UNION_MASK, MASK_WORDS,
    )  # fmt: skip
    if it >= N_STAGES:
        mbarrier.wait(empty_bar.index(slot), phase ^ 1)
    _m1_store_stage_meta(
        tok_w0, p0_val, p0_um, p0_ks, p0_vs, zero_i32, lane, tid4, meta_addr,
        False, HAS_UNION_MASK, MASK_WORDS,
    )  # fmt: skip
    _m1_decode_store_k_16b_smem(p0_kb0, tid4, k_st0 + stage_off, K_BPW)
    _m1_decode_transpose_store_v_smem(p0_vb0, tid4, g_lo, v_st0 + stage_off, V_BPW)
    p0_vb1 = _m1_load_v_burst(
        p0_p64, p0_t64, p0_val, h_kv64, h_meta_off, kv_ptrs, one_i32, true_v, tid4,
        True, PAGE_TOK, V_WPB, V_BPW,
    )  # fmt: skip
    _m1_decode_store_k_16b_smem(p0_kb1, tid4, k_st0 + stage_off + 8192, K_BPW)
    p1_p64, p1_t64, p1_ks, p1_vs, p1_kb0 = _m1_load_k_and_scales(
        p1_pid, p1_tip, p1_val, h_kv64, h_meta_off, kv_ptrs, zero_i32, false_v, tid4,
        True, PAGE_TOK, K_WPB, K_BPW,
    )  # fmt: skip
    _m1_decode_transpose_store_v_smem(p0_vb1, tid4, g_lo, v_st0 + stage_off + 8192, V_BPW)
    p1_vb0 = _m1_load_v_burst(
        p1_p64, p1_t64, p1_val, h_kv64, h_meta_off, kv_ptrs, zero_i32, false_v, tid4,
        True, PAGE_TOK, V_WPB, V_BPW,
    )  # fmt: skip
    _m1_store_stage_meta(
        tok_w1, p1_val, p1_um, p1_ks, p1_vs, zero_i32, lane, tid4, meta_addr,
        False, HAS_UNION_MASK, MASK_WORDS,
    )  # fmt: skip
    _m1_decode_store_k_16b_smem(p1_kb0, tid4, k_st0 + stage_off + _M1_SUB_BYTES, K_BPW)
    p1_kb1 = _m1_load_kv_burst(
        k_seed_ptr, k_bs_ptr, k_sd_s0, k_bs_s0, p1_p64, p1_t64, h_kv64, h_meta_off,
        p1_val, one_i32, true_v, tid4, True, PAGE_TOK, K_WPB, K_BPW,
    )  # fmt: skip
    _m1_decode_transpose_store_v_smem(p1_vb0, tid4, g_lo, v_st0 + stage_off + _M1_SUB_BYTES, V_BPW)
    p1_vb1 = _m1_load_v_burst(
        p1_p64, p1_t64, p1_val, h_kv64, h_meta_off, kv_ptrs, one_i32, true_v, tid4,
        True, PAGE_TOK, V_WPB, V_BPW,
    )  # fmt: skip
    _m1_decode_store_k_16b_smem(p1_kb1, tid4, k_st0 + stage_off + _M1_SUB_BYTES + 8192, K_BPW)
    _m1_decode_transpose_store_v_smem(
        p1_vb1, tid4, g_lo, v_st0 + stage_off + _M1_SUB_BYTES + 8192, V_BPW
    )


@gluon.jit
def _m1_ws_producer(
    kv_smem,
    meta_smem,
    full_bar,
    empty_bar,
    t_start,
    t_end,
    active_items,
    num_pool_pages,
    max_pages,
    pt_row,
    pt_sp,
    bt_row,
    um_row,
    b,
    q_idx,
    h_kv,
    q_offsets_ptr,
    q_offset_scalar,
    window_left,
    window_right,
    k_scale_ptr,
    v_scale_ptr,
    k_seed_ptr,
    v_seed_ptr,
    k_bs_ptr,
    v_bs_ptr,
    k_sc_s0,
    v_sc_s0,
    k_sd_s0,
    v_sd_s0,
    k_bs_s0,
    v_bs_s0,
    BLOCK_M: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    PAGE_TOK: gl.constexpr,
    K_BPW: gl.constexpr,
    V_BPW: gl.constexpr,
    IS_SPARSE_BLK4: gl.constexpr,
    HAS_PAGE_TABLE: gl.constexpr,
    HAS_Q_OFFSETS: gl.constexpr,
    HAS_WIN_LEFT: gl.constexpr,
    HAS_WIN_RIGHT: gl.constexpr,
    HAS_UNION_MASK: gl.constexpr,
    SPARSE_GROUP_Q: gl.constexpr,
):
    """Producer partition: decode K/V + transpose V into ring SMEM slots for consumer warps."""
    IS_D256: gl.constexpr = HEAD_DIM == 256
    FULL_D256: gl.constexpr = IS_D256 and (BLOCK_M == 128)
    SPLIT_D: gl.constexpr = IS_D256 and (BLOCK_M == 64)
    MASK_WORDS: gl.constexpr = 4 if SPARSE_GROUP_Q > 16 else 2
    HAS_SPARSE_WINDOW: gl.constexpr = (
        (not HAS_UNION_MASK) and IS_SPARSE_BLK4 and (HAS_WIN_LEFT or HAS_WIN_RIGHT)
    )
    PROD_WARPS: gl.constexpr = 8 if SPLIT_D else 4
    PROD_THREADS: gl.constexpr = PROD_WARPS * 32
    N_STAGES: gl.constexpr = 2 if IS_D256 else 3
    V_SMEM_OFF: gl.constexpr = 16384 if IS_D256 else 8192
    STAGE_BYTES: gl.constexpr = 32768 if IS_D256 else 16384
    META_STAGE_BYTES: gl.constexpr = 2048 if (SPLIT_D or HAS_UNION_MASK) else 1024
    K_WPB: gl.constexpr = (K_BPW * HEAD_DIM) // 32
    V_WPB: gl.constexpr = (V_BPW * HEAD_DIM) // 32

    layout: gl.constexpr = gl.BlockedLayout([1], [32], [PROD_WARPS], [0])
    tid_raw = gl.arange(0, PROD_THREADS, layout).to(gl.int32)
    if HAS_UNION_MASK or (IS_D256 and (HAS_WIN_LEFT or HAS_WIN_RIGHT)):
        # Anchor producer thread IDs to t_start (loaded after setmaxnreg) so LLVM/ptxas
        # never hoists derived indices across the 24-reg wait region and spills them.
        tid = tid_raw ^ gl.where(t_start < 0, 1, 0).to(gl.int32)
    else:
        tid = tid_raw
    warp_id, lane = tid >> 5, tid & 31
    gid, tid4 = lane >> 2, lane & 3
    g_lo, g_hi = gid & 3, gid >> 2
    zero_i32 = gl.zeros([PROD_THREADS], gl.int32, layout)
    zero_u32 = zero_i32.to(gl.uint32)
    one_i32 = zero_i32 + 1
    false_v = zero_i32 == 1
    true_v = zero_i32 == 0

    d_half = (warp_id >> 2) if SPLIT_D else zero_i32
    w_sub = (warp_id & 3) if SPLIT_D else warp_id
    is_last_d = d_half == 1

    sp_win = _compute_sparse_window_bounds(
        b, q_idx, q_offsets_ptr, q_offset_scalar, window_left, window_right,
        HAS_SPARSE_WINDOW, HAS_Q_OFFSETS, HAS_WIN_LEFT, HAS_WIN_RIGHT,
    )  # fmt: skip
    tbl = (active_items, num_pool_pages, max_pages, pt_row, pt_sp, bt_row, um_row)
    kv_ptrs = (
        k_scale_ptr, v_scale_ptr, k_seed_ptr, v_seed_ptr, k_bs_ptr, v_bs_ptr,
        k_sc_s0, v_sc_s0, k_sd_s0, v_sd_s0, k_bs_s0, v_bs_s0,
    )  # fmt: skip

    kv_addr = shared_address(kv_smem)
    meta_base = shared_address(meta_smem)
    kv_st_base = kv_addr + ((d_half * 8192) if SPLIT_D else zero_i32)
    tok_w0, tok_w1 = w_sub * 8 + gid, w_sub * 8 + gid + 32
    k_st0, v_st0 = _m1_kv_smem_store_addrs(kv_st_base, w_sub, gid, g_lo, g_hi, tid4, V_SMEM_OFF)

    h_kv64 = h_kv.to(gl.int64)
    h_meta_off = h_kv64 * PAGE_TOK
    # Overlapped global prefetch before mbarrier.wait fits inside PROD_REGS (64/80/88) across
    # all K2..K6 / V2..V6 rates (except D=256 union-mask, which uses the 2-pass runtime loop).
    OVERLAP_LOADS: gl.constexpr = not (SPLIT_D and HAS_UNION_MASK)
    PREFETCH_BOTH_PASSES: gl.constexpr = (
        (not SPLIT_D) and (not HAS_UNION_MASK) and (not HAS_SPARSE_WINDOW)
    )

    n_tiles = t_end - t_start
    for it in range(n_tiles):
        tile_idx = t_start + it
        slot = (it & 1) if N_STAGES == 2 else (it % N_STAGES)
        phase = ((it >> 1) & 1) if N_STAGES == 2 else ((it // N_STAGES) & 1)
        stage_off = slot * STAGE_BYTES
        meta_addr = meta_base + slot * META_STAGE_BYTES

        if FULL_D256:
            _m1_ws_produce_full_d256_tile(
                empty_bar, it, tile_idx, slot, phase, stage_off, meta_addr,
                tok_w0, tok_w1, k_st0, v_st0, tbl, sp_win, h_kv64, h_meta_off, kv_ptrs,
                lane, tid4, g_lo, zero_i32, zero_u32, one_i32, false_v, true_v,
                N_STAGES, PAGE_TOK, K_WPB, V_WPB, K_BPW, V_BPW, IS_SPARSE_BLK4, HAS_PAGE_TABLE,
                HAS_SPARSE_WINDOW, HAS_WIN_LEFT, HAS_WIN_RIGHT, HAS_UNION_MASK, MASK_WORDS,
            )  # fmt: skip
        elif OVERLAP_LOADS:
            p0_pid, p0_tip, p0_val, p0_um = _m1_prefetch_tok_meta(
                tile_idx, tok_w0, tbl, sp_win, zero_u32, PAGE_TOK,
                IS_SPARSE_BLK4, HAS_PAGE_TABLE, HAS_SPARSE_WINDOW, HAS_WIN_LEFT, HAS_WIN_RIGHT,
                HAS_UNION_MASK, MASK_WORDS,
            )  # fmt: skip
            p1_pid, p1_tip, p1_val, p1_um = _m1_prefetch_tok_meta(
                tile_idx, tok_w1, tbl, sp_win, zero_u32, PAGE_TOK,
                IS_SPARSE_BLK4, HAS_PAGE_TABLE, HAS_SPARSE_WINDOW, HAS_WIN_LEFT, HAS_WIN_RIGHT,
                HAS_UNION_MASK, MASK_WORDS,
            )  # fmt: skip
            p0_p64, p0_t64, p0_ks, p0_vs, p0_kb = _m1_load_k_and_scales(
                p0_pid, p0_tip, p0_val, h_kv64, h_meta_off, kv_ptrs, d_half, is_last_d, tid4,
                SPLIT_D, PAGE_TOK, K_WPB, K_BPW,
            )  # fmt: skip
            p0_vb = _m1_load_v_burst(
                p0_p64, p0_t64, p0_val, h_kv64, h_meta_off, kv_ptrs, d_half, is_last_d, tid4,
                SPLIT_D, PAGE_TOK, V_WPB, V_BPW,
            )  # fmt: skip

            if PREFETCH_BOTH_PASSES:
                # D=128 dense/windowed has enough producer reg headroom to prefetch Pass 1 too.
                p1_p64, p1_t64, p1_ks, p1_vs, p1_kb = _m1_load_k_and_scales(
                    p1_pid, p1_tip, p1_val, h_kv64, h_meta_off, kv_ptrs, d_half, is_last_d, tid4,
                    SPLIT_D, PAGE_TOK, K_WPB, K_BPW,
                )  # fmt: skip
                p1_vb = _m1_load_v_burst(
                    p1_p64, p1_t64, p1_val, h_kv64, h_meta_off, kv_ptrs, d_half, is_last_d, tid4,
                    SPLIT_D, PAGE_TOK, V_WPB, V_BPW,
                )  # fmt: skip
                if it >= N_STAGES:
                    mbarrier.wait(empty_bar.index(slot), phase ^ 1)
                _m1_store_stage_meta(
                    tok_w0, p0_val, p0_um, p0_ks, p0_vs, d_half, lane, tid4, meta_addr,
                    SPLIT_D, HAS_UNION_MASK, MASK_WORDS,
                )  # fmt: skip
                _m1_decode_store_k_16b_smem(p0_kb, tid4, k_st0 + stage_off, K_BPW)
                _m1_decode_transpose_store_v_smem(p0_vb, tid4, g_lo, v_st0 + stage_off, V_BPW)
            else:
                if it >= N_STAGES:
                    mbarrier.wait(empty_bar.index(slot), phase ^ 1)
                _m1_store_stage_meta(
                    tok_w0, p0_val, p0_um, p0_ks, p0_vs, d_half, lane, tid4, meta_addr,
                    SPLIT_D, HAS_UNION_MASK, MASK_WORDS,
                )  # fmt: skip
                _m1_decode_store_k_16b_smem(p0_kb, tid4, k_st0 + stage_off, K_BPW)
                p1_p64, p1_t64, p1_ks, p1_vs, p1_kb = _m1_load_k_and_scales(
                    p1_pid, p1_tip, p1_val, h_kv64, h_meta_off, kv_ptrs, d_half, is_last_d, tid4,
                    SPLIT_D, PAGE_TOK, K_WPB, K_BPW,
                )  # fmt: skip
                _m1_decode_transpose_store_v_smem(p0_vb, tid4, g_lo, v_st0 + stage_off, V_BPW)
                p1_vb = _m1_load_v_burst(
                    p1_p64, p1_t64, p1_val, h_kv64, h_meta_off, kv_ptrs, d_half, is_last_d, tid4,
                    SPLIT_D, PAGE_TOK, V_WPB, V_BPW,
                )  # fmt: skip

            _m1_store_stage_meta(
                tok_w1, p1_val, p1_um, p1_ks, p1_vs, d_half, lane, tid4, meta_addr,
                SPLIT_D, HAS_UNION_MASK, MASK_WORDS,
            )  # fmt: skip
            _m1_decode_store_k_16b_smem(p1_kb, tid4, k_st0 + stage_off + _M1_SUB_BYTES, K_BPW)
            _m1_decode_transpose_store_v_smem(
                p1_vb, tid4, g_lo, v_st0 + stage_off + _M1_SUB_BYTES, V_BPW
            )
        else:
            if it >= N_STAGES:
                mbarrier.wait(empty_bar.index(slot), phase ^ 1)
            for pass_i in range(2):
                p_off = stage_off + pass_i * _M1_SUB_BYTES
                _m1_stage_8tok_pass(
                    tile_idx, tok_w0 + pass_i * 32, tbl, sp_win, h_kv, kv_ptrs,
                    d_half, lane, tid4, meta_addr, k_st0 + p_off, v_st0 + p_off, zero_u32,
                    PAGE_TOK, K_WPB, V_WPB, K_BPW, V_BPW, SPLIT_D, IS_SPARSE_BLK4, HAS_PAGE_TABLE,
                    HAS_SPARSE_WINDOW, HAS_WIN_LEFT, HAS_WIN_RIGHT, HAS_UNION_MASK, MASK_WORDS,
                    False,
                )  # fmt: skip

        mbarrier.arrive(full_bar.index(slot), count=1)


@gluon.jit
def _m1_ws_consumer(
    kv_smem,
    aux_smem,
    q3_smem,
    meta_smem,
    full_bar,
    empty_bar,
    q_int8_ptr,
    q_scale_ptr,
    num_pages_ptr,
    num_blocks_ptr,
    tail_len_ptr,
    out_rot_ptr,
    lse_ptr,
    nb_sb,
    nb_sq,
    seq_q,
    M_pad,
    max_pages,
    max_blocks,
    tail_cap,
    window_left,
    window_right,
    split_k,
    b,
    q_idx,
    m_block,
    bh_eff,
    split_id,
    t_start,
    t_end,
    skip_cta,
    BLOCK_M: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    PAGE_TOK: gl.constexpr,
    GQA: gl.constexpr,
    PACK_GQA: gl.constexpr,
    IS_SPARSE_BLK4: gl.constexpr,
    SPARSE_PER_QUERY: gl.constexpr,
    HAS_WIN_LEFT: gl.constexpr,
    HAS_WIN_RIGHT: gl.constexpr,
    HAS_TAIL_LEN: gl.constexpr,
    HAS_UNION_MASK: gl.constexpr,
    SPARSE_GROUP_Q: gl.constexpr,
):
    """8-warp (256-thread) consumer partition running QK + Softmax + PV from ring SMEM."""
    IS_D256: gl.constexpr = HEAD_DIM == 256
    FULL_D256: gl.constexpr = IS_D256 and (BLOCK_M == 128)
    SPLIT_D: gl.constexpr = IS_D256 and (BLOCK_M == 64)
    MASK_WORDS: gl.constexpr = 4 if SPARSE_GROUP_Q > 16 else 2
    HAS_WINDOW: gl.constexpr = (not IS_SPARSE_BLK4) and (HAS_WIN_LEFT or HAS_WIN_RIGHT)
    Q_REG_KP: gl.constexpr = (
        3 if (FULL_D256 and HAS_WINDOW and HAS_WIN_LEFT and HAS_WIN_RIGHT) else 4
    )
    N_STAGES: gl.constexpr = 2 if IS_D256 else 3
    V_SMEM_OFF: gl.constexpr = 16384 if IS_D256 else 8192
    STAGE_BYTES: gl.constexpr = 32768 if IS_D256 else 16384
    META_STAGE_BYTES: gl.constexpr = 2048 if (SPLIT_D or HAS_UNION_MASK) else 1024

    layout: gl.constexpr = gl.BlockedLayout([1], [32], [8], [0])
    tid = gl.arange(0, 256, layout).to(gl.int32)
    warp_id, lane = tid >> 5, tid & 31
    gid, tid4 = lane >> 2, lane & 3
    zero_i32 = gl.zeros([256], gl.int32, layout)
    zero_u32 = zero_i32.to(gl.uint32)
    zero_f32 = gl.zeros([256], gl.float32, layout)

    d_half = (warp_id >> 2) if SPLIT_D else zero_i32
    m_warp = (warp_id & 3) if SPLIT_D else warp_id
    row_in_blk0 = m_warp * 16 + gid
    q_row0 = m_block * BLOCK_M + row_in_blk0

    if HAS_WINDOW:
        _ai, _ts, _te, k_lo0, k_lo1, k_hi0, k_hi1 = _compute_tile_window_bounds(
            b, q_idx, m_block, split_id, q_row0, q_row0 + 8, zero_i32,
            num_pages_ptr, num_blocks_ptr, tail_len_ptr, nb_sb, nb_sq,
            seq_q, max_pages, max_blocks, tail_cap, window_left, window_right, split_k,
            GQA, PACK_GQA, IS_SPARSE_BLK4, SPARSE_PER_QUERY,
            HAS_WINDOW, HAS_WIN_LEFT, HAS_WIN_RIGHT, HAS_TAIL_LEN,
            BLOCK_M, _M1_TILE_TOK, _M1_TILE_BLKS4, PAGE_TOK,
        )  # fmt: skip
        k_lo0, k_lo1, k_hi0, k_hi1 = _m1_adjust_window_bounds(
            k_lo0, k_lo1, k_hi0, k_hi1, tid4, HAS_WINDOW, HAS_WIN_LEFT, HAS_WIN_RIGHT
        )
    else:
        k_lo0, k_lo1, k_hi0, k_hi1 = zero_i32, zero_i32, zero_i32, zero_i32

    row_bits = _m1_union_row_bits(
        row_in_blk0, row_in_blk0 + 8, zero_u32, GQA, HAS_UNION_MASK, SPARSE_GROUP_Q
    )
    if FULL_D256:
        q_scales, q_frags, q_ldm_addr, q3_ldm_addr = _m1_load_q_tile_hybrid(
            q_int8_ptr, q_scale_ptr, shared_address(aux_smem), shared_address(q3_smem),
            bh_eff, m_block, M_pad, warp_id, lane, gid, tid4, q_row0, zero_i32, Q_REG_KP,
        )  # fmt: skip
    else:
        q_scales, q_frags = _m1_load_q_tile(
            q_int8_ptr, q_scale_ptr, bh_eff, m_block, M_pad, m_warp, gid, tid4, d_half, q_row0,
            BLOCK_M, HEAD_DIM, SPLIT_D,
        )  # fmt: skip
        q_ldm_addr, q3_ldm_addr = zero_i32, zero_i32
    accs = ((zero_f32,) * 16, (zero_f32,) * 16, (zero_f32,) * 16, (zero_f32,) * 16)
    accs_hi = ((zero_f32,) * 16, (zero_f32,) * 16, (zero_f32,) * 16, (zero_f32,) * 16)
    neg_inf = gl.full([256], -float("inf"), gl.float32, layout)
    sm_state = (neg_inf, neg_inf, zero_f32, zero_f32)

    kv_addr = shared_address(kv_smem)
    meta_base = shared_address(meta_smem)
    k_ldm_base = _m1_k_ldm_base(kv_addr, d_half, lane, zero_i32, SPLIT_D)
    if SPLIT_D:
        qk_addr = shared_address(aux_smem)
        st_qk0 = qk_addr + d_half * 8192 + m_warp * 2048 + lane * 4
        rd_qk0 = qk_addr + (1 - d_half) * 8192 + m_warp * 2048 + lane * 4
        st_qk1_base = kv_addr + d_half * 8192 + m_warp * 2048 + lane * 4
        rd_qk1_base = kv_addr + (1 - d_half) * 8192 + m_warp * 2048 + lane * 4
    else:
        st_qk0, rd_qk0, st_qk1_base, rd_qk1_base = zero_i32, zero_i32, zero_i32, zero_i32
    sel_p = gl.where((tid4 & 1) == 0, 0x5410, 0x3276).to(gl.uint32)
    zero_mask = gl.where(split_k < 0, 1, 0).to(gl.int32)

    n_tiles = t_end - t_start
    for it in range(n_tiles):
        tile_idx = t_start + it
        slot = (it & 1) if N_STAGES == 2 else (it % N_STAGES)
        phase = ((it >> 1) & 1) if N_STAGES == 2 else ((it // N_STAGES) & 1)
        stage_off = slot * STAGE_BYTES
        k_ldm_addr = k_ldm_base + stage_off
        meta_addr = meta_base + slot * META_STAGE_BYTES
        tile_k_base = tile_idx * _M1_TILE_TOK
        win = (
            k_lo0 - tile_k_base if HAS_WIN_LEFT else zero_i32,
            k_hi0 - tile_k_base if HAS_WIN_RIGHT else zero_i32,
            k_lo1 - tile_k_base if HAS_WIN_LEFT else zero_i32,
            k_hi1 - tile_k_base if HAS_WIN_RIGHT else zero_i32,
        )

        mbarrier.wait(full_bar.index(slot), phase)
        if FULL_D256:
            scores = _m1_qk_tile_64tok_full_d256(
                q_frags, q_ldm_addr, q3_ldm_addr, q_scales, k_ldm_addr, meta_addr,
                tid4, zero_i32, win, row_bits, Q_REG_KP, False,
                HAS_WINDOW, HAS_WIN_LEFT, HAS_WIN_RIGHT, HAS_UNION_MASK, MASK_WORDS,
            )  # fmt: skip
        else:
            scores = _m1_qk_tile_64tok(
                q_frags, q_scales, k_ldm_addr, meta_addr,
                (st_qk0, rd_qk0, st_qk1_base + stage_off, rd_qk1_base + stage_off),
                tid4, zero_i32, win, row_bits,
                SPLIT_D, HAS_WINDOW, HAS_WIN_LEFT, HAS_WIN_RIGHT, HAS_UNION_MASK, MASK_WORDS,
            )  # fmt: skip
        p_frags, sm_state, pv_weights = _m1_softmax_pack_64tok(
            scores, sm_state, meta_addr, tid4, sel_p
        )
        softmax_done = sm_state[2].to(gl.int32, bitcast=True) ^ sm_state[3].to(
            gl.int32, bitcast=True
        )
        if FULL_D256:
            accs, accs_hi = _m1_pv_tile_64tok_full_d256(
                accs, accs_hi, p_frags, k_ldm_addr, pv_weights, zero_i32,
                softmax_done, zero_mask, V_SMEM_OFF,
            )  # fmt: skip
        else:
            accs = _m1_pv_tile_64tok(
                accs, p_frags, k_ldm_addr, pv_weights, zero_i32, softmax_done, zero_mask,
                V_SMEM_OFF, SPLIT_D,
            )  # fmt: skip
        mbarrier.arrive(empty_bar.index(slot), count=1)

    if not skip_cta:
        (
            _m_block_e, _warp_id_e, _lane_e, _gid_e, tid4_e, d_half_e, d_off_a,
            _split_base, out_row0, out_row1, lse_row0, lse_row1,
        ) = _epilogue_coords(
            split_k, M_pad, BLOCK_M, HEAD_DIM, 256, SPLIT_D, True, layout, CONTIGUOUS_D=True
        )  # fmt: skip
        _m1_store_epilogue(
            out_rot_ptr, lse_ptr, out_row0, out_row1, lse_row0, lse_row1,
            accs, accs_hi, sm_state, d_half_e, tid4_e, d_off_a, FULL_D256, SPLIT_D,
        )  # fmt: skip


@gluon.jit
def _trellis_prefill_m1_ws_sm12x_nvidia_kernel(
    q_int8_ptr,
    q_scale_ptr,
    k_bs_ptr,
    k_seed_ptr,
    k_scale_ptr,
    v_bs_ptr,
    v_seed_ptr,
    v_scale_ptr,
    page_table_ptr,
    num_pages_ptr,
    blk_table_ptr,
    num_blocks_ptr,
    tail_len_ptr,
    q_offsets_ptr,
    union_mask_ptr,
    union_cnt_ptr,
    out_rot_ptr,
    lse_ptr,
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
    NUM_WARPS: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    PAGE_TOK: gl.constexpr,
    K_BPW: gl.constexpr,
    V_BPW: gl.constexpr,
    HAS_UNION_MASK: gl.constexpr = False,
    SPARSE_GROUP_Q: gl.constexpr = 1,
    IS_FALLBACK_M0: gl.constexpr = False,
    FALLBACK_M_PAD: gl.constexpr = 1,
):
    """SM12x warp-specialized MODE 1 prefill kernel (12w BM=128 D=128/256, 16w BM=64 D=256)."""
    _ = (union_cnt_ptr, n_union_groups, NUM_WARPS, IS_FALLBACK_M0, FALLBACK_M_PAD)
    IS_D256: gl.constexpr = HEAD_DIM == 256
    FULL_D256: gl.constexpr = IS_D256 and (BLOCK_M == 128)
    SPLIT_D: gl.constexpr = IS_D256 and (BLOCK_M == 64)
    MASK_WORDS: gl.constexpr = 4 if SPARSE_GROUP_Q > 16 else 2
    HAS_WINDOW: gl.constexpr = (not IS_SPARSE_BLK4) and (HAS_WIN_LEFT or HAS_WIN_RIGHT)
    Q_REG_KP: gl.constexpr = (
        3 if (FULL_D256 and HAS_WINDOW and HAS_WIN_LEFT and HAS_WIN_RIGHT) else 4
    )
    M_BLOCKS_PER_Q: gl.constexpr = (GQA + BLOCK_M - 1) // BLOCK_M
    STAGE_BYTES: gl.constexpr = 32768 if IS_D256 else 16384
    META_STAGE_BYTES: gl.constexpr = 2048 if (SPLIT_D or HAS_UNION_MASK) else 1024
    N_STAGES: gl.constexpr = 2 if IS_D256 else 3
    PROD_WARPS: gl.constexpr = 8 if SPLIT_D else 4
    PROD_REGS: gl.constexpr = (
        88
        if (FULL_D256 or ((not SPLIT_D) and (K_BPW == 5 or V_BPW == 5)))
        else (80 if ((not SPLIT_D) and (K_BPW == 6 or V_BPW == 6)) else 64)
    )
    KV_ALLOC_STAGES: gl.constexpr = 2 if IS_D256 else 4

    m_block = gl.program_id(0)
    bh_eff = gl.program_id(1)
    split_id = gl.program_id(2)
    b = bh_eff // H_eff
    h_eff = bh_eff % H_eff
    h_kv = h_eff if PACK_GQA else (h_eff // GQA)
    q_idx = (
        (m_block if M_BLOCKS_PER_Q == 1 else (m_block // M_BLOCKS_PER_Q))
        if (IS_SPARSE_BLK4 and SPARSE_PER_QUERY)
        else 0
    )

    zero_s = gl.zeros((), gl.int32)
    if HAS_UNION_MASK:
        nb_off_u = (
            b.to(gl.int64) * nb_sb
            + (h_kv.to(gl.int64) * nb_sh if SPARSE_PER_HEAD else 0)
            + q_idx.to(gl.int64) * nb_sq
        )
        raw_nb_u = gl.load(num_blocks_ptr + nb_off_u).to(gl.int32)
        skip_cta = raw_nb_u < 0
        active_items = gl.maximum(0, gl.minimum(raw_nb_u, max_blocks))
        total_tiles_u = (active_items + _M1_TILE_BLKS4 - 1) // _M1_TILE_BLKS4
        tiles_per_split_u = (total_tiles_u + split_k - 1) // split_k
        t_start = split_id * tiles_per_split_u
        t_end = gl.where(skip_cta, t_start, gl.minimum(t_start + tiles_per_split_u, total_tiles_u))
    else:
        skip_cta = zero_s != 0
        active_items, t_start, t_end, _k0, _k1, _k2, _k3 = _compute_tile_window_bounds(
            b, q_idx, m_block, split_id, zero_s, zero_s, zero_s,
            num_pages_ptr, num_blocks_ptr, tail_len_ptr, nb_sb, nb_sq,
            seq_q, max_pages, max_blocks, tail_cap, window_left, window_right, split_k,
            GQA, PACK_GQA, IS_SPARSE_BLK4, SPARSE_PER_QUERY,
            HAS_WINDOW, HAS_WIN_LEFT, HAS_WIN_RIGHT, HAS_TAIL_LEN,
            BLOCK_M, _M1_TILE_TOK, _M1_TILE_BLKS4, PAGE_TOK,
        )  # fmt: skip

    pt_row, bt_row, um_row = _m1_sparse_row_ptrs(
        page_table_ptr, blk_table_ptr, union_mask_ptr, b, h_kv, q_idx,
        pt_sb, bt_s0, bt_s1, bt_sq,
        IS_SPARSE_BLK4, SPARSE_PER_HEAD, SPARSE_PER_QUERY, HAS_UNION_MASK, MASK_WORDS,
    )  # fmt: skip

    kv_smem = gl.allocate_shared_memory(
        gl.uint32, [KV_ALLOC_STAGES * (STAGE_BYTES // 4)], _ID_SHARED
    )
    aux_smem = gl.allocate_shared_memory(gl.uint32, [4096 if IS_D256 else 4], _ID_SHARED)
    q3_smem = gl.allocate_shared_memory(
        gl.uint32, [1024 if (FULL_D256 and Q_REG_KP == 3) else 4], _ID_SHARED
    )
    meta_smem = gl.allocate_shared_memory(
        gl.uint32, [KV_ALLOC_STAGES * (META_STAGE_BYTES // 4)], _ID_SHARED
    )
    full_bar = gl.allocate_shared_memory(gl.int64, [N_STAGES, 1], mbarrier.MBarrierLayout())
    empty_bar = gl.allocate_shared_memory(gl.int64, [N_STAGES, 1], mbarrier.MBarrierLayout())
    for s in gl.static_range(N_STAGES):
        mbarrier.init(full_bar.index(s), count=1)
        mbarrier.init(empty_bar.index(s), count=1)

    gl.warp_specialize(
        [
            (
                _m1_ws_consumer,
                (
                    kv_smem, aux_smem, q3_smem, meta_smem, full_bar, empty_bar,
                    q_int8_ptr, q_scale_ptr, num_pages_ptr, num_blocks_ptr, tail_len_ptr,
                    out_rot_ptr, lse_ptr, nb_sb, nb_sq, seq_q, M_pad, max_pages, max_blocks,
                    tail_cap, window_left, window_right, split_k, b, q_idx, m_block, bh_eff,
                    split_id, t_start, t_end, skip_cta,
                    BLOCK_M, HEAD_DIM, PAGE_TOK, GQA, PACK_GQA,
                    IS_SPARSE_BLK4, SPARSE_PER_QUERY, HAS_WIN_LEFT, HAS_WIN_RIGHT, HAS_TAIL_LEN,
                    HAS_UNION_MASK, SPARSE_GROUP_Q,
                ),
            ),
            (
                _m1_ws_producer,
                (
                    kv_smem, meta_smem, full_bar, empty_bar,
                    t_start, t_end, active_items, num_pool_pages, max_pages,
                    pt_row, pt_sp, bt_row, um_row, b, q_idx, h_kv,
                    q_offsets_ptr, q_offset_scalar, window_left, window_right,
                    k_scale_ptr, v_scale_ptr, k_seed_ptr, v_seed_ptr, k_bs_ptr, v_bs_ptr,
                    k_sc_s0, v_sc_s0, k_sd_s0, v_sd_s0, k_bs_s0, v_bs_s0,
                    BLOCK_M, HEAD_DIM, PAGE_TOK, K_BPW, V_BPW, IS_SPARSE_BLK4, HAS_PAGE_TABLE,
                    HAS_Q_OFFSETS, HAS_WIN_LEFT, HAS_WIN_RIGHT, HAS_UNION_MASK, SPARSE_GROUP_Q,
                ),
            ),
        ],
        worker_num_warps=[PROD_WARPS],
        worker_num_regs=[PROD_REGS],
    )  # fmt: skip

    for s in gl.static_range(N_STAGES):
        mbarrier.invalidate(full_bar.index(s))
        mbarrier.invalidate(empty_bar.index(s))


__all__ = ["_trellis_prefill_m1_ws_sm12x_nvidia_kernel"]
