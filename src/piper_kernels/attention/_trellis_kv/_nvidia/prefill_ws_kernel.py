"""NVIDIA SM12x warp-specialized ping-pong MODE 1 Trellis KV prefill kernel.

Uses Triton Gluon ``gl.warp_specialize`` with dynamic ``setmaxnreg`` reallocation and
``mbarrier`` ring synchronization to overlap INT32 Trellis KV decoding + 4x4 V-transpose
on producer warps directly against Tensor Core QK/PV MMAs and SFU softmax on consumer warps:
- ``HEAD_DIM == 128, BLOCK_M == 128``: 4 producer warps (64 regs) + 8 consumer warps (216 regs),
  3-stage SMEM ring (64 KB KV + 8 KB meta = 72 KB <= 99 KB).
- ``HEAD_DIM == 256, BLOCK_M == 64``:  8 producer warps (64 regs) + 8 consumer warps (192 regs),
  2-stage SMEM ring (64 KB KV + 16 KB QK exch + 4 KB meta = 84 KB <= 99 KB).
"""

# Gluon JIT kernels use uppercase constexpr conventions, wide pointer signatures, and
# untyped Gluon tensor locals.
# ruff: noqa: ANN001, ANN202, N803, N806, PLR0912, PLR0913, PLR0915, PLR0917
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
    _load_q_chunk,
    _online_softmax_row,
    _pack_softmax_subtile,
    _store_direct_epilogue,
    _store_qk4_smem,
    _update_running_denom,
)
from .isa import (
    lds_f32,
    sched_barrier,
    shared_address,
    swizzle_p_u8x4_tid4,
)
from .prefill_kernel import (
    _chain_pv_ldm_addr,
    _m1_decode_store_k_16b_smem,
    _m1_decode_transpose_store_v_smem,
    _m1_load_kv_burst,
    _m1_prefetch_tok_meta,
    _m1_pv_update_kpair_64tok,
    _m1_qk_subtile,
    _m1_scale_mask_subtile,
    _m1_stage_8tok_pass,
    _m1_store_stage_meta,
    _m1_subtile_row_max,
    _sum_qk4_from_smem,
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
    PROD_WARPS: gl.constexpr,
    N_STAGES: gl.constexpr,
    STAGE_BYTES: gl.constexpr,
    META_STAGE_BYTES: gl.constexpr,
    SUB_BYTES: gl.constexpr,
    V_SMEM_OFF: gl.constexpr,
    TILE_TOK: gl.constexpr,
    TILE_BLKS4: gl.constexpr,
    PAGE_TOK: gl.constexpr,
    BLKS4_PER_PAGE: gl.constexpr,
    K_WPB: gl.constexpr,
    V_WPB: gl.constexpr,
    K_BPW: gl.constexpr,
    V_BPW: gl.constexpr,
    SPLIT_D: gl.constexpr,
    IS_SPARSE_BLK4: gl.constexpr,
    HAS_PAGE_TABLE: gl.constexpr,
    HAS_SPARSE_WINDOW: gl.constexpr,
    HAS_Q_OFFSETS: gl.constexpr,
    HAS_WIN_LEFT: gl.constexpr,
    HAS_WIN_RIGHT: gl.constexpr,
    HAS_UNION_MASK: gl.constexpr,
    MASK_WORDS: gl.constexpr,
    KS_OFF: gl.constexpr,
    VS_OFF: gl.constexpr,
    VB_OFF: gl.constexpr,
    VM_OFF: gl.constexpr,
    UM_OFF: gl.constexpr,
    SINK_OFF: gl.constexpr,
):
    """Producer partition: decode K/V + transpose V into ring SMEM slots for consumer warps."""
    PROD_THREADS: gl.constexpr = PROD_WARPS * 32
    layout: gl.constexpr = gl.BlockedLayout([1], [32], [PROD_WARPS], [0])
    tid_raw = gl.arange(0, PROD_THREADS, layout).to(gl.int32)
    if HAS_UNION_MASK or (SPLIT_D and (HAS_WIN_LEFT or HAS_WIN_RIGHT)):
        # Anchor producer thread IDs to t_start (loaded after setmaxnreg.inc 64) so LLVM/ptxas
        # never hoists derived indices across the 24-reg wait region and spills them.
        prod_zero = gl.where(t_start < 0, 1, 0).to(gl.int32)
        tid = tid_raw ^ prod_zero
    else:
        tid = tid_raw
    warp_id = tid >> 5
    lane = tid & 31
    gid = lane >> 2
    tid4 = lane & 3
    g_lo = gid & 3
    g_hi = gid >> 2
    zero_i32 = gl.zeros([PROD_THREADS], gl.int32, layout)
    zero_u32 = zero_i32.to(gl.uint32)

    d_half = (warp_id >> 2) if SPLIT_D else zero_i32
    w_sub = (warp_id & 3) if SPLIT_D else warp_id
    is_last_d = d_half == 1

    sp_blk_lo, sp_rem_lo, sp_blk_hi, sp_rem_hi = _compute_sparse_window_bounds(
        b, q_idx, q_offsets_ptr, q_offset_scalar, window_left, window_right,
        HAS_SPARSE_WINDOW, HAS_Q_OFFSETS, HAS_WIN_LEFT, HAS_WIN_RIGHT,
    )  # fmt: skip

    kv_addr = shared_address(kv_smem)
    meta_base = shared_address(meta_smem)
    k_half_off = (d_half * 8192) if SPLIT_D else zero_i32
    tok_w0 = w_sub * 8 + gid
    tok_w1 = tok_w0 + 32

    if K_BPW == 4:
        k_st0 = kv_addr + k_half_off + tid4 * 1024 + tok_w0 * 32 + g_hi * 16
    else:
        k_st0 = kv_addr + k_half_off + tok_w0 * 32 + g_hi * 16 + tid4 * 4
    if V_BPW == 4:
        v_st0 = (
            kv_addr
            + k_half_off
            + V_SMEM_OFF
            + tid4 * 1024
            + g_lo * 32
            + (w_sub >> 1) * 16
            + (g_hi * 2 + (w_sub & 1)) * 4
        )
    else:
        v_st0 = (
            kv_addr
            + k_half_off
            + V_SMEM_OFF
            + (tid4 * 4 + g_lo) * 32
            + ((w_sub >> 1) ^ (tid4 & 1)) * 16
            + (g_hi * 2 + (w_sub & 1)) * 4
        )

    h_kv64 = h_kv.to(gl.int64)
    h_meta_off = h_kv64 * PAGE_TOK
    # BPW <= 4 fits overlapped global prefetch before mbarrier.wait inside 64 producer regs
    # (except D=256 union-mask, which uses the 2-pass loop like BPW 5/6 to stay zero-spill).
    OVERLAP_LOADS: gl.constexpr = (
        (K_BPW <= 4) and (V_BPW <= 4) and (not (SPLIT_D and HAS_UNION_MASK))
    )

    n_tiles = t_end - t_start
    for it in range(n_tiles):
        tile_idx = t_start + it
        slot = (it & 1) if N_STAGES == 2 else (it % N_STAGES)
        phase = ((it >> 1) & 1) if N_STAGES == 2 else ((it // N_STAGES) & 1)
        stage_off = slot * STAGE_BYTES
        meta_addr = meta_base + slot * META_STAGE_BYTES

        if OVERLAP_LOADS:
            p0_pid, p0_tip, p0_val, p0_um = _m1_prefetch_tok_meta(
                tile_idx, tok_w0, active_items, num_pool_pages, max_pages,
                pt_row, pt_sp, bt_row, um_row, sp_blk_lo, sp_rem_lo, sp_blk_hi, sp_rem_hi,
                zero_u32, TILE_TOK, TILE_BLKS4, PAGE_TOK, BLKS4_PER_PAGE,
                IS_SPARSE_BLK4, HAS_PAGE_TABLE, HAS_SPARSE_WINDOW, HAS_WIN_LEFT, HAS_WIN_RIGHT,
                HAS_UNION_MASK, MASK_WORDS,
            )  # fmt: skip
            p1_pid, p1_tip, p1_val, p1_um = _m1_prefetch_tok_meta(
                tile_idx, tok_w1, active_items, num_pool_pages, max_pages,
                pt_row, pt_sp, bt_row, um_row, sp_blk_lo, sp_rem_lo, sp_blk_hi, sp_rem_hi,
                zero_u32, TILE_TOK, TILE_BLKS4, PAGE_TOK, BLKS4_PER_PAGE,
                IS_SPARSE_BLK4, HAS_PAGE_TABLE, HAS_SPARSE_WINDOW, HAS_WIN_LEFT, HAS_WIN_RIGHT,
                HAS_UNION_MASK, MASK_WORDS,
            )  # fmt: skip
            p0_p64, p0_t64 = p0_pid.to(gl.int64), p0_tip.to(gl.int64)
            p0_ks = gl.load(
                k_scale_ptr + p0_p64 * k_sc_s0 + h_meta_off + p0_t64, mask=p0_val, other=0.0
            )
            p0_vs = gl.load(
                v_scale_ptr + p0_p64 * v_sc_s0 + h_meta_off + p0_t64, mask=p0_val, other=0.0
            )
            p0_kb = _m1_load_kv_burst(
                k_seed_ptr, k_bs_ptr, k_sd_s0, k_bs_s0, p0_p64, p0_t64, h_kv64, h_meta_off,
                p0_val, d_half, is_last_d, tid4, SPLIT_D, PAGE_TOK, K_WPB, K_BPW,
            )  # fmt: skip
            p0_vb = _m1_load_kv_burst(
                v_seed_ptr, v_bs_ptr, v_sd_s0, v_bs_s0, p0_p64, p0_t64, h_kv64, h_meta_off,
                p0_val, d_half, is_last_d, tid4, SPLIT_D, PAGE_TOK, V_WPB, V_BPW,
            )  # fmt: skip

            if not SPLIT_D and not HAS_UNION_MASK and not HAS_SPARSE_WINDOW:
                # D=128 dense/windowed has enough producer reg headroom to prefetch Pass 1 too.
                p1_p64, p1_t64 = p1_pid.to(gl.int64), p1_tip.to(gl.int64)
                p1_ks = gl.load(
                    k_scale_ptr + p1_p64 * k_sc_s0 + h_meta_off + p1_t64, mask=p1_val, other=0.0
                )
                p1_vs = gl.load(
                    v_scale_ptr + p1_p64 * v_sc_s0 + h_meta_off + p1_t64, mask=p1_val, other=0.0
                )
                p1_kb = _m1_load_kv_burst(
                    k_seed_ptr, k_bs_ptr, k_sd_s0, k_bs_s0, p1_p64, p1_t64, h_kv64, h_meta_off,
                    p1_val, d_half, is_last_d, tid4, SPLIT_D, PAGE_TOK, K_WPB, K_BPW,
                )  # fmt: skip
                p1_vb = _m1_load_kv_burst(
                    v_seed_ptr, v_bs_ptr, v_sd_s0, v_bs_s0, p1_p64, p1_t64, h_kv64, h_meta_off,
                    p1_val, d_half, is_last_d, tid4, SPLIT_D, PAGE_TOK, V_WPB, V_BPW,
                )  # fmt: skip
                if it >= N_STAGES:
                    mbarrier.wait(empty_bar.index(slot), phase ^ 1)
                _m1_store_stage_meta(
                    tok_w0, p0_val, p0_um, p0_ks, p0_vs, d_half, lane, tid4, meta_addr,
                    SPLIT_D, HAS_UNION_MASK, MASK_WORDS,
                    KS_OFF, VS_OFF, VB_OFF, VM_OFF, UM_OFF, SINK_OFF,
                )  # fmt: skip
                _m1_decode_store_k_16b_smem(p0_kb, tid4, k_st0 + stage_off, K_BPW)
                _m1_decode_transpose_store_v_smem(p0_vb, tid4, g_lo, v_st0 + stage_off, V_BPW)
                _m1_store_stage_meta(
                    tok_w1, p1_val, p1_um, p1_ks, p1_vs, d_half, lane, tid4, meta_addr,
                    SPLIT_D, HAS_UNION_MASK, MASK_WORDS,
                    KS_OFF, VS_OFF, VB_OFF, VM_OFF, UM_OFF, SINK_OFF,
                )  # fmt: skip
                _m1_decode_store_k_16b_smem(p1_kb, tid4, k_st0 + stage_off + SUB_BYTES, K_BPW)
                _m1_decode_transpose_store_v_smem(
                    p1_vb, tid4, g_lo, v_st0 + stage_off + SUB_BYTES, V_BPW
                )
            else:
                if it >= N_STAGES:
                    mbarrier.wait(empty_bar.index(slot), phase ^ 1)
                _m1_store_stage_meta(
                    tok_w0, p0_val, p0_um, p0_ks, p0_vs, d_half, lane, tid4, meta_addr,
                    SPLIT_D, HAS_UNION_MASK, MASK_WORDS,
                    KS_OFF, VS_OFF, VB_OFF, VM_OFF, UM_OFF, SINK_OFF,
                )  # fmt: skip
                _m1_decode_store_k_16b_smem(p0_kb, tid4, k_st0 + stage_off, K_BPW)
                p1_p64, p1_t64 = p1_pid.to(gl.int64), p1_tip.to(gl.int64)
                p1_ks = gl.load(
                    k_scale_ptr + p1_p64 * k_sc_s0 + h_meta_off + p1_t64, mask=p1_val, other=0.0
                )
                p1_vs = gl.load(
                    v_scale_ptr + p1_p64 * v_sc_s0 + h_meta_off + p1_t64, mask=p1_val, other=0.0
                )
                p1_kb = _m1_load_kv_burst(
                    k_seed_ptr, k_bs_ptr, k_sd_s0, k_bs_s0, p1_p64, p1_t64, h_kv64, h_meta_off,
                    p1_val, d_half, is_last_d, tid4, SPLIT_D, PAGE_TOK, K_WPB, K_BPW,
                )  # fmt: skip
                _m1_decode_transpose_store_v_smem(p0_vb, tid4, g_lo, v_st0 + stage_off, V_BPW)
                p1_vb = _m1_load_kv_burst(
                    v_seed_ptr, v_bs_ptr, v_sd_s0, v_bs_s0, p1_p64, p1_t64, h_kv64, h_meta_off,
                    p1_val, d_half, is_last_d, tid4, SPLIT_D, PAGE_TOK, V_WPB, V_BPW,
                )  # fmt: skip
                _m1_store_stage_meta(
                    tok_w1, p1_val, p1_um, p1_ks, p1_vs, d_half, lane, tid4, meta_addr,
                    SPLIT_D, HAS_UNION_MASK, MASK_WORDS,
                    KS_OFF, VS_OFF, VB_OFF, VM_OFF, UM_OFF, SINK_OFF,
                )  # fmt: skip
                _m1_decode_store_k_16b_smem(p1_kb, tid4, k_st0 + stage_off + SUB_BYTES, K_BPW)
                _m1_decode_transpose_store_v_smem(
                    p1_vb, tid4, g_lo, v_st0 + stage_off + SUB_BYTES, V_BPW
                )
        else:
            if it >= N_STAGES:
                mbarrier.wait(empty_bar.index(slot), phase ^ 1)
            for pass_i in range(2):
                p_off = stage_off + pass_i * SUB_BYTES
                _m1_stage_8tok_pass(
                    tile_idx, tok_w0 + pass_i * 32, active_items, num_pool_pages, max_pages,
                    pt_row, pt_sp, bt_row, um_row, sp_blk_lo, sp_rem_lo, sp_blk_hi, sp_rem_hi,
                    h_kv, k_scale_ptr, v_scale_ptr, k_seed_ptr, v_seed_ptr, k_bs_ptr, v_bs_ptr,
                    k_sc_s0, v_sc_s0, k_sd_s0, v_sd_s0, k_bs_s0, v_bs_s0,
                    d_half, lane, tid4, meta_addr, k_st0 + p_off, v_st0 + p_off, zero_u32,
                    TILE_TOK, TILE_BLKS4, PAGE_TOK, BLKS4_PER_PAGE,
                    K_WPB, V_WPB, K_BPW, V_BPW, SPLIT_D, IS_SPARSE_BLK4, HAS_PAGE_TABLE,
                    HAS_SPARSE_WINDOW, HAS_WIN_LEFT, HAS_WIN_RIGHT, HAS_UNION_MASK, MASK_WORDS,
                    False, KS_OFF, VS_OFF, VB_OFF, VM_OFF, UM_OFF, SINK_OFF,
                )  # fmt: skip

        mbarrier.arrive(full_bar.index(slot), count=1)


@gluon.jit
def _m1_ws_consumer(
    kv_smem,
    qk_smem,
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
    N_STAGES: gl.constexpr,
    STAGE_BYTES: gl.constexpr,
    META_STAGE_BYTES: gl.constexpr,
    SUB_BYTES: gl.constexpr,
    V_SMEM_OFF: gl.constexpr,
    BLOCK_M: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    TILE_TOK: gl.constexpr,
    TILE_BLKS4: gl.constexpr,
    PAGE_TOK: gl.constexpr,
    GQA: gl.constexpr,
    PACK_GQA: gl.constexpr,
    SPLIT_D: gl.constexpr,
    IS_SPARSE_BLK4: gl.constexpr,
    SPARSE_PER_QUERY: gl.constexpr,
    HAS_WINDOW: gl.constexpr,
    HAS_WIN_LEFT: gl.constexpr,
    HAS_WIN_RIGHT: gl.constexpr,
    HAS_TAIL_LEN: gl.constexpr,
    HAS_UNION_MASK: gl.constexpr,
    SPARSE_GROUP_Q: gl.constexpr,
    MASK_WORDS: gl.constexpr,
    KS_OFF: gl.constexpr,
    VS_OFF: gl.constexpr,
    VB_OFF: gl.constexpr,
    VM_OFF: gl.constexpr,
    UM_OFF: gl.constexpr,
):
    """8-warp (256-thread) consumer partition running QK + Softmax + PV from ring SMEM."""
    layout: gl.constexpr = gl.BlockedLayout([1], [32], [8], [0])
    tid = gl.arange(0, 256, layout).to(gl.int32)
    warp_id = tid >> 5
    lane = tid & 31
    gid = lane >> 2
    tid4 = lane & 3
    zero_i32 = gl.zeros([256], gl.int32, layout)
    zero_u32 = zero_i32.to(gl.uint32)
    zero_f32 = gl.zeros([256], gl.float32, layout)

    d_half = (warp_id >> 2) if SPLIT_D else zero_i32
    m_warp = (warp_id & 3) if SPLIT_D else warp_id
    row_in_blk0 = m_warp * 16 + gid
    row_in_blk1 = row_in_blk0 + 8
    q_row0 = m_block * BLOCK_M + row_in_blk0
    q_row1 = q_row0 + 8

    if HAS_WINDOW:
        _ai, _ts, _te, k_lo0, k_lo1, k_hi0, k_hi1 = _compute_tile_window_bounds(
            b, q_idx, m_block, split_id, q_row0, q_row1, zero_i32,
            num_pages_ptr, num_blocks_ptr, tail_len_ptr, nb_sb, nb_sq,
            seq_q, max_pages, max_blocks, tail_cap, window_left, window_right, split_k,
            GQA, PACK_GQA, IS_SPARSE_BLK4, SPARSE_PER_QUERY,
            HAS_WINDOW, HAS_WIN_LEFT, HAS_WIN_RIGHT, HAS_TAIL_LEN,
            BLOCK_M, TILE_TOK, TILE_BLKS4, PAGE_TOK,
        )  # fmt: skip
        lane_tok_off = tid4 * 2
        if HAS_WIN_LEFT:
            k_lo0 = k_lo0 - lane_tok_off
            k_lo1 = k_lo1 - lane_tok_off
        if HAS_WIN_RIGHT:
            k_hi0 = k_hi0 - lane_tok_off
            k_hi1 = k_hi1 - lane_tok_off
    else:
        k_lo0, k_lo1, k_hi0, k_hi1 = zero_i32, zero_i32, zero_i32, zero_i32

    if HAS_UNION_MASK:
        ql0 = row_in_blk0 // GQA
        ql1 = row_in_blk1 // GQA
        row0_bit = gl.where(ql0 < SPARSE_GROUP_Q, (1 << gl.minimum(ql0, 31)).to(gl.uint32), 0)
        row1_bit = gl.where(ql1 < SPARSE_GROUP_Q, (1 << gl.minimum(ql1, 31)).to(gl.uint32), 0)
    else:
        row0_bit = zero_u32
        row1_bit = zero_u32

    bh_row0 = bh_eff.to(gl.int64) * M_pad + q_row0.to(gl.int64)
    q_scale0 = gl.load(q_scale_ptr + bh_row0)
    q_scale1 = gl.load(q_scale_ptr + bh_row0 + 8)
    q_tile_ptr = q_int8_ptr.to(gl.pointer_type(gl.uint32)) + (
        bh_eff.to(gl.int64) * M_pad + m_block.to(gl.int64) * BLOCK_M
    ) * (HEAD_DIM // 4)
    q_base_ptr = q_tile_ptr + (
        (m_warp * 16 + gid) * (HEAD_DIM // 4) + (d_half * 32 if SPLIT_D else 0) + tid4
    ).to(gl.int64)
    q0_0, q0_1, q0_2, q0_3 = _load_q_chunk(q_base_ptr, 0, HEAD_DIM)
    q1_0, q1_1, q1_2, q1_3 = _load_q_chunk(q_base_ptr, 1, HEAD_DIM)
    q2_0, q2_1, q2_2, q2_3 = _load_q_chunk(q_base_ptr, 2, HEAD_DIM)
    q3_0, q3_1, q3_2, q3_3 = _load_q_chunk(q_base_ptr, 3, HEAD_DIM)

    acc0 = (zero_f32,) * 16
    acc1 = (zero_f32,) * 16
    acc2 = (zero_f32,) * 16
    acc3 = (zero_f32,) * 16
    running_max0 = gl.full([256], -float("inf"), gl.float32, layout)
    running_max1 = gl.full([256], -float("inf"), gl.float32, layout)
    running_denom0 = zero_f32
    running_denom1 = zero_f32

    kv_addr = shared_address(kv_smem)
    meta_base = shared_address(meta_smem)
    k_half_off = (d_half * 8192) if SPLIT_D else zero_i32
    m_idx = lane >> 3
    r_idx = lane & 7
    row_ldm = (m_idx >> 1) * 8 + r_idx
    half_ldm = (m_idx & 1) ^ (r_idx >> 2)
    k_ldm_base = kv_addr + k_half_off + row_ldm * 32 + half_ldm * 16
    if SPLIT_D:
        qk_addr = shared_address(qk_smem)
        st_qk0 = qk_addr + d_half * 8192 + m_warp * 2048 + lane * 4
        rd_qk0 = qk_addr + (1 - d_half) * 8192 + m_warp * 2048 + lane * 4
        st_qk1_base = kv_addr + d_half * 8192 + m_warp * 2048 + lane * 4
        rd_qk1_base = kv_addr + (1 - d_half) * 8192 + m_warp * 2048 + lane * 4
    sel_p = gl.where((tid4 & 1) == 0, 0x5410, 0x3276).to(gl.uint32)
    zero_mask = gl.where(split_k < 0, 1, 0).to(gl.int32)
    CHAIN_PV: gl.constexpr = SPLIT_D or HAS_WINDOW or HAS_UNION_MASK

    n_tiles = t_end - t_start
    for it in range(n_tiles):
        tile_idx = t_start + it
        slot = (it & 1) if N_STAGES == 2 else (it % N_STAGES)
        phase = ((it >> 1) & 1) if N_STAGES == 2 else ((it // N_STAGES) & 1)
        stage_off = slot * STAGE_BYTES
        k_ldm_addr = k_ldm_base + stage_off
        meta_addr = meta_base + slot * META_STAGE_BYTES

        tile_k_base = tile_idx * TILE_TOK
        rel_lo0 = k_lo0 - tile_k_base if HAS_WIN_LEFT else zero_i32
        rel_lo1 = k_lo1 - tile_k_base if HAS_WIN_LEFT else zero_i32
        rel_hi0 = k_hi0 - tile_k_base if HAS_WIN_RIGHT else zero_i32
        rel_hi1 = k_hi1 - tile_k_base if HAS_WIN_RIGHT else zero_i32

        mbarrier.wait(full_bar.index(slot), phase)

        qk0, qk1, qk2, qk3 = _m1_qk_subtile(
            q0_0, q0_1, q0_2, q0_3, q1_0, q1_1, q1_2, q1_3,
            q2_0, q2_1, q2_2, q2_3, q3_0, q3_1, q3_2, q3_3,
            k_ldm_addr, zero_i32, 0,
        )  # fmt: skip
        if SPLIT_D:
            st_qk1 = st_qk1_base + stage_off
            rd_qk1 = rd_qk1_base + stage_off
            _store_qk4_smem(st_qk0, qk0, 0)
            _store_qk4_smem(st_qk0, qk1, 512)
            _store_qk4_smem(st_qk0, qk2, 1024)
            _store_qk4_smem(st_qk0, qk3, 1536)
            sched_barrier()
            qk4, qk5, qk6, qk7 = _m1_qk_subtile(
                q0_0, q0_1, q0_2, q0_3, q1_0, q1_1, q1_2, q1_3,
                q2_0, q2_1, q2_2, q2_3, q3_0, q3_1, q3_2, q3_3,
                k_ldm_addr, zero_i32, SUB_BYTES,
            )  # fmt: skip
            gl.barrier()  # partition-local consumer bar.sync (producers keep running!)
            _store_qk4_smem(st_qk1, qk4, 0)
            _store_qk4_smem(st_qk1, qk5, 512)
            _store_qk4_smem(st_qk1, qk6, 1024)
            _store_qk4_smem(st_qk1, qk7, 1536)
            sched_barrier()
            s0, s1, s2, s3 = _m1_scale_mask_subtile(
                _sum_qk4_from_smem(st_qk0, rd_qk0, 0),
                _sum_qk4_from_smem(st_qk0, rd_qk0, 512),
                _sum_qk4_from_smem(st_qk0, rd_qk0, 1024),
                _sum_qk4_from_smem(st_qk0, rd_qk0, 1536),
                q_scale0, q_scale1, meta_addr, tid4,
                rel_lo0, rel_hi0, rel_lo1, rel_hi1, row0_bit, row1_bit,
                0, KS_OFF, VB_OFF, UM_OFF, HAS_WINDOW, HAS_WIN_LEFT, HAS_WIN_RIGHT,
                HAS_UNION_MASK, MASK_WORDS,
            )  # fmt: skip
            gl.barrier()  # partition-local consumer bar.sync
            s4, s5, s6, s7 = _m1_scale_mask_subtile(
                _sum_qk4_from_smem(st_qk1, rd_qk1, 0),
                _sum_qk4_from_smem(st_qk1, rd_qk1, 512),
                _sum_qk4_from_smem(st_qk1, rd_qk1, 1024),
                _sum_qk4_from_smem(st_qk1, rd_qk1, 1536),
                q_scale0, q_scale1, meta_addr, tid4,
                rel_lo0, rel_hi0, rel_lo1, rel_hi1, row0_bit, row1_bit,
                1, KS_OFF, VB_OFF, UM_OFF, HAS_WINDOW, HAS_WIN_LEFT, HAS_WIN_RIGHT,
                HAS_UNION_MASK, MASK_WORDS,
            )  # fmt: skip
        else:
            s0, s1, s2, s3 = _m1_scale_mask_subtile(
                qk0, qk1, qk2, qk3, q_scale0, q_scale1, meta_addr, tid4,
                rel_lo0, rel_hi0, rel_lo1, rel_hi1, row0_bit, row1_bit,
                0, KS_OFF, VB_OFF, UM_OFF, HAS_WINDOW, HAS_WIN_LEFT, HAS_WIN_RIGHT,
                HAS_UNION_MASK, MASK_WORDS,
            )  # fmt: skip
            qk4, qk5, qk6, qk7 = _m1_qk_subtile(
                q0_0, q0_1, q0_2, q0_3, q1_0, q1_1, q1_2, q1_3,
                q2_0, q2_1, q2_2, q2_3, q3_0, q3_1, q3_2, q3_3,
                k_ldm_addr, zero_i32, SUB_BYTES,
            )  # fmt: skip
            s4, s5, s6, s7 = _m1_scale_mask_subtile(
                qk4, qk5, qk6, qk7, q_scale0, q_scale1, meta_addr, tid4,
                rel_lo0, rel_hi0, rel_lo1, rel_hi1, row0_bit, row1_bit,
                1, KS_OFF, VB_OFF, UM_OFF, HAS_WINDOW, HAS_WIN_LEFT, HAS_WIN_RIGHT,
                HAS_UNION_MASK, MASK_WORDS,
            )  # fmt: skip

        m_a0, m_a1 = _m1_subtile_row_max(s0, s1, s2, s3)
        m_b0, m_b1 = _m1_subtile_row_max(s4, s5, s6, s7)
        running_max0, old_w0, cur_w0, safe_m0 = _online_softmax_row(
            running_max0, gl.maximum(m_a0, m_b0)
        )
        running_max1, old_w1, cur_w1, safe_m1 = _online_softmax_row(
            running_max1, gl.maximum(m_a1, m_b1)
        )
        vm_rd = meta_addr + VM_OFF
        v_tmax_lo = gl.maximum(
            gl.maximum(lds_f32(vm_rd, 0), lds_f32(vm_rd, 32)),
            gl.maximum(lds_f32(vm_rd, 64), lds_f32(vm_rd, 96)),
        )
        v_tmax_hi = gl.maximum(
            gl.maximum(lds_f32(vm_rd, 128), lds_f32(vm_rd, 160)),
            gl.maximum(lds_f32(vm_rd, 192), lds_f32(vm_rd, 224)),
        )
        v_tmax = gl.maximum(v_tmax_lo, v_tmax_hi)
        inv_v_max = gl.where(v_tmax > 0.0, 255.0 / gl.maximum(v_tmax, 1e-30), 0.0)
        v_ts = v_tmax * (1.0 / 255.0)
        neg_m0 = -safe_m0
        neg_m1 = -safe_m1

        vs_rd = meta_addr + VS_OFF + tid4 * 8
        p_a0, p_a1, p_a2, p_a3, sum0a, sum1a = _pack_softmax_subtile(
            s0, s1, s2, s3, neg_m0, neg_m1, vs_rd, inv_v_max, 0
        )
        sched_barrier()
        p_b0, p_b1, p_b2, p_b3, sum0b, sum1b = _pack_softmax_subtile(
            s4, s5, s6, s7, neg_m0, neg_m1, vs_rd, inv_v_max, 128
        )
        p_a0 = swizzle_p_u8x4_tid4(p_a0, sel_p)
        p_a1 = swizzle_p_u8x4_tid4(p_a1, sel_p)
        p_a2 = swizzle_p_u8x4_tid4(p_a2, sel_p)
        p_a3 = swizzle_p_u8x4_tid4(p_a3, sel_p)
        p_b0 = swizzle_p_u8x4_tid4(p_b0, sel_p)
        p_b1 = swizzle_p_u8x4_tid4(p_b1, sel_p)
        p_b2 = swizzle_p_u8x4_tid4(p_b2, sel_p)
        p_b3 = swizzle_p_u8x4_tid4(p_b3, sel_p)
        running_denom0, running_denom1 = _update_running_denom(
            running_denom0, running_denom1, old_w0, old_w1, sum0a + sum0b, sum1a + sum1b,
            cur_w0, cur_w1,
        )  # fmt: skip
        pv_sc0 = cur_w0 * v_ts
        pv_sc1 = cur_w1 * v_ts

        if CHAIN_PV:
            softmax_done = running_denom0.to(gl.int32, bitcast=True) ^ running_denom1.to(
                gl.int32, bitcast=True
            )
            pv_ldm0 = k_ldm_addr ^ (softmax_done & zero_mask)
            acc0 = _m1_pv_update_kpair_64tok(
                acc0, p_a0, p_a1, p_a2, p_a3, p_b0, p_b1, p_b2, p_b3, pv_ldm0,
                old_w0, old_w1, pv_sc0, pv_sc1, zero_i32, V_SMEM_OFF, 0,
            )  # fmt: skip
            pv_ldm1 = _chain_pv_ldm_addr(pv_ldm0, acc0, zero_mask)
            acc1 = _m1_pv_update_kpair_64tok(
                acc1, p_a0, p_a1, p_a2, p_a3, p_b0, p_b1, p_b2, p_b3, pv_ldm1,
                old_w0, old_w1, pv_sc0, pv_sc1, zero_i32, V_SMEM_OFF, 1,
            )  # fmt: skip
            pv_ldm2 = _chain_pv_ldm_addr(pv_ldm1, acc1, zero_mask)
            acc2 = _m1_pv_update_kpair_64tok(
                acc2, p_a0, p_a1, p_a2, p_a3, p_b0, p_b1, p_b2, p_b3, pv_ldm2,
                old_w0, old_w1, pv_sc0, pv_sc1, zero_i32, V_SMEM_OFF, 2,
            )  # fmt: skip
            pv_ldm3 = _chain_pv_ldm_addr(pv_ldm2, acc2, zero_mask)
            acc3 = _m1_pv_update_kpair_64tok(
                acc3, p_a0, p_a1, p_a2, p_a3, p_b0, p_b1, p_b2, p_b3, pv_ldm3,
                old_w0, old_w1, pv_sc0, pv_sc1, zero_i32, V_SMEM_OFF, 3,
            )  # fmt: skip
        else:
            acc0 = _m1_pv_update_kpair_64tok(
                acc0, p_a0, p_a1, p_a2, p_a3, p_b0, p_b1, p_b2, p_b3, k_ldm_addr,
                old_w0, old_w1, pv_sc0, pv_sc1, zero_i32, V_SMEM_OFF, 0,
            )  # fmt: skip
            acc1 = _m1_pv_update_kpair_64tok(
                acc1, p_a0, p_a1, p_a2, p_a3, p_b0, p_b1, p_b2, p_b3, k_ldm_addr,
                old_w0, old_w1, pv_sc0, pv_sc1, zero_i32, V_SMEM_OFF, 1,
            )  # fmt: skip
            acc2 = _m1_pv_update_kpair_64tok(
                acc2, p_a0, p_a1, p_a2, p_a3, p_b0, p_b1, p_b2, p_b3, k_ldm_addr,
                old_w0, old_w1, pv_sc0, pv_sc1, zero_i32, V_SMEM_OFF, 2,
            )  # fmt: skip
            acc3 = _m1_pv_update_kpair_64tok(
                acc3, p_a0, p_a1, p_a2, p_a3, p_b0, p_b1, p_b2, p_b3, k_ldm_addr,
                old_w0, old_w1, pv_sc0, pv_sc1, zero_i32, V_SMEM_OFF, 3,
            )  # fmt: skip

        mbarrier.arrive(empty_bar.index(slot), count=1)

    if not skip_cta:
        (
            _m_block_e,
            _warp_id_e,
            _lane_e,
            _gid_e,
            tid4_e,
            d_half_e,
            d_off_a,
            _split_base,
            out_row0,
            out_row1,
            lse_row0,
            lse_row1,
        ) = _epilogue_coords(
            split_k, M_pad, BLOCK_M, HEAD_DIM, 256, SPLIT_D, True, layout, CONTIGUOUS_D=True
        )
        _store_direct_epilogue(
            out_rot_ptr, lse_ptr, out_row0, out_row1, lse_row0, lse_row1,
            acc0, acc1, acc2, acc3, running_max0, running_max1, running_denom0, running_denom1,
            d_half_e, tid4_e, d_off_a, SPLIT_D, CONTIGUOUS_D=True,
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
    """SM12x warp-specialized MODE 1 prefill kernel (12w D=128, 16w D=256)."""
    _ = (union_cnt_ptr, n_union_groups, NUM_WARPS, IS_FALLBACK_M0, FALLBACK_M_PAD)
    SPLIT_D: gl.constexpr = HEAD_DIM == 256
    MASK_WORDS: gl.constexpr = 4 if SPARSE_GROUP_Q > 16 else 2
    HAS_WINDOW: gl.constexpr = (not IS_SPARSE_BLK4) and (HAS_WIN_LEFT or HAS_WIN_RIGHT)
    HAS_SPARSE_WINDOW: gl.constexpr = (
        (not HAS_UNION_MASK) and IS_SPARSE_BLK4 and (HAS_WIN_LEFT or HAS_WIN_RIGHT)
    )
    M_BLOCKS_PER_Q: gl.constexpr = (GQA + BLOCK_M - 1) // BLOCK_M
    TILE_TOK: gl.constexpr = 64
    TILE_BLKS4: gl.constexpr = 16
    K_WPB: gl.constexpr = (K_BPW * HEAD_DIM) // 32
    V_WPB: gl.constexpr = (V_BPW * HEAD_DIM) // 32
    BLKS4_PER_PAGE: gl.constexpr = PAGE_TOK // 4
    SUB_BYTES: gl.constexpr = 4096
    V_SMEM_OFF: gl.constexpr = 16384 if SPLIT_D else 8192
    STAGE_BYTES: gl.constexpr = 32768 if SPLIT_D else 16384
    META_STAGE_BYTES: gl.constexpr = 2048 if (SPLIT_D or HAS_UNION_MASK) else 1024
    N_STAGES: gl.constexpr = 2 if SPLIT_D else 3
    PROD_WARPS: gl.constexpr = 8 if SPLIT_D else 4
    PROD_REGS: gl.constexpr = 64
    KV_ALLOC_STAGES: gl.constexpr = 2 if SPLIT_D else 4
    KV_WORDS: gl.constexpr = KV_ALLOC_STAGES * (STAGE_BYTES // 4)
    META_WORDS: gl.constexpr = KV_ALLOC_STAGES * (META_STAGE_BYTES // 4)
    QK_WORDS: gl.constexpr = 4096 if SPLIT_D else 4

    META_STRIDE: gl.constexpr = TILE_TOK * 4
    KS_OFF: gl.constexpr = 0
    VS_OFF: gl.constexpr = META_STRIDE
    VB_OFF: gl.constexpr = 2 * META_STRIDE
    VM_OFF: gl.constexpr = 3 * META_STRIDE
    UM_OFF: gl.constexpr = 1152 if SPLIT_D else (4 * META_STRIDE)
    UM_BYTES: gl.constexpr = TILE_TOK * (4 if MASK_WORDS == 4 else 2)
    SINK_OFF: gl.constexpr = UM_OFF + UM_BYTES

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
        total_tiles_u = (active_items + TILE_BLKS4 - 1) // TILE_BLKS4
        tiles_per_split_u = (total_tiles_u + split_k - 1) // split_k
        t_start = split_id * tiles_per_split_u
        t_end_raw = gl.minimum(t_start + tiles_per_split_u, total_tiles_u)
        t_end = gl.where(skip_cta, t_start, t_end_raw)
    else:
        skip_cta = zero_s != 0
        active_items, t_start, t_end, _k0, _k1, _k2, _k3 = _compute_tile_window_bounds(
            b, q_idx, m_block, split_id, zero_s, zero_s, zero_s,
            num_pages_ptr, num_blocks_ptr, tail_len_ptr, nb_sb, nb_sq,
            seq_q, max_pages, max_blocks, tail_cap, window_left, window_right, split_k,
            GQA, PACK_GQA, IS_SPARSE_BLK4, SPARSE_PER_QUERY,
            HAS_WINDOW, HAS_WIN_LEFT, HAS_WIN_RIGHT, HAS_TAIL_LEN,
            BLOCK_M, TILE_TOK, TILE_BLKS4, PAGE_TOK,
        )  # fmt: skip

    pt_row = page_table_ptr + b.to(gl.int64) * pt_sb
    bt_row = (
        blk_table_ptr
        + b.to(gl.int64) * bt_s0
        + (h_kv.to(gl.int64) * bt_s1 if (IS_SPARSE_BLK4 and SPARSE_PER_HEAD) else 0)
        + (q_idx.to(gl.int64) * bt_sq if (IS_SPARSE_BLK4 and SPARSE_PER_QUERY) else 0)
    )
    um_row = (
        union_mask_ptr
        + (
            b.to(gl.int64) * bt_s0
            + (h_kv.to(gl.int64) * bt_s1 if (HAS_UNION_MASK and SPARSE_PER_HEAD) else 0)
            + (q_idx.to(gl.int64) * bt_sq if HAS_UNION_MASK else 0)
        )
        * MASK_WORDS
    )

    kv_smem = gl.allocate_shared_memory(gl.uint32, [KV_WORDS], _ID_SHARED)
    qk_smem = gl.allocate_shared_memory(gl.uint32, [QK_WORDS], _ID_SHARED)
    meta_smem = gl.allocate_shared_memory(gl.uint32, [META_WORDS], _ID_SHARED)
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
                    kv_smem, qk_smem, meta_smem, full_bar, empty_bar,
                    q_int8_ptr, q_scale_ptr, num_pages_ptr, num_blocks_ptr, tail_len_ptr,
                    out_rot_ptr, lse_ptr, nb_sb, nb_sq, seq_q, M_pad, max_pages, max_blocks,
                    tail_cap, window_left, window_right, split_k, b, q_idx, m_block, bh_eff,
                    split_id, t_start, t_end, skip_cta,
                    N_STAGES, STAGE_BYTES, META_STAGE_BYTES, SUB_BYTES, V_SMEM_OFF,
                    BLOCK_M, HEAD_DIM, TILE_TOK, TILE_BLKS4, PAGE_TOK,
                    GQA, PACK_GQA, SPLIT_D, IS_SPARSE_BLK4, SPARSE_PER_QUERY,
                    HAS_WINDOW, HAS_WIN_LEFT, HAS_WIN_RIGHT, HAS_TAIL_LEN,
                    HAS_UNION_MASK, SPARSE_GROUP_Q, MASK_WORDS,
                    KS_OFF, VS_OFF, VB_OFF, VM_OFF, UM_OFF,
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
                    PROD_WARPS, N_STAGES, STAGE_BYTES, META_STAGE_BYTES, SUB_BYTES, V_SMEM_OFF,
                    TILE_TOK, TILE_BLKS4, PAGE_TOK, BLKS4_PER_PAGE,
                    K_WPB, V_WPB, K_BPW, V_BPW, SPLIT_D, IS_SPARSE_BLK4, HAS_PAGE_TABLE,
                    HAS_SPARSE_WINDOW, HAS_Q_OFFSETS, HAS_WIN_LEFT, HAS_WIN_RIGHT,
                    HAS_UNION_MASK, MASK_WORDS,
                    KS_OFF, VS_OFF, VB_OFF, VM_OFF, UM_OFF, SINK_OFF,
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
