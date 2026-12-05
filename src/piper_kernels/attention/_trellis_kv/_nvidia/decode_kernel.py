"""NVIDIA SM80+ Gluon MODE 0 (decode / low-M) Trellis KV attention kernel."""

# Gluon JIT kernels use uppercase constexpr conventions, wide pointer signatures, and
# untyped Gluon tensor locals.
# ruff: noqa: ANN001, ANN202, N803, N806, PLR0912, PLR0913, PLR0915, PLR0917
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false, reportOptionalMemberAccess=false, reportUnboundVariable=false

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from .attention_helpers import (
    _ID_SHARED,
    _compute_sparse_window_bounds,
    _compute_tile_window_bounds,
    _epilogue_coords,
    _load_q_chunk,
    _pv_update_128d,
    _resolve_tok8,
    _scale_mask_qk4,
    _softmax_pack_tile,
    _store_direct_epilogue,
    _store_qk4_smem,
    _store_swizzled_tok8,
    _update_running_denom,
)
from .isa import (
    ctaid_i32,
    decode_kpair_from_128d,
    lds_f32,
    lds_u32,
    lds_v2_f32,
    load_128d_quad_burst,
    mma_m16n8k32_s8s8,
    sched_barrier,
    shared_address,
    shfl_idx_u32,
    sts_f32_if,
    sts_u32,
    sts_v2_f32,
    warp_max_f32,
    warp_sync,
)


@gluon.jit
def _m0_load_meta32(
    meta_smem,
    tile_idx,
    tok_lane,
    lane,
    active_items,
    num_pool_pages,
    max_pages,
    pt_row,
    pt_sp,
    bt_row,
    sp_blk_lo,
    sp_rem_lo,
    sp_blk_hi,
    sp_rem_hi,
    k_scale_ptr,
    v_scale_ptr,
    k_seed_ptr,
    v_seed_ptr,
    k_sc_s0,
    v_sc_s0,
    k_sd_s0,
    v_sd_s0,
    h_meta_off,
    TILE_TOK: gl.constexpr,
    TILE_BLKS4: gl.constexpr,
    PAGE_TOK: gl.constexpr,
    BLKS4_PER_PAGE: gl.constexpr,
    IS_SPARSE_BLK4: gl.constexpr,
    HAS_PAGE_TABLE: gl.constexpr,
    HAS_SPARSE_WINDOW: gl.constexpr = False,
    HAS_WIN_LEFT: gl.constexpr = False,
    HAS_WIN_RIGHT: gl.constexpr = False,
):
    """Coalesced 32-lane metadata load: stores KS/VS/VB in SMEM, keeps pid + packed tip/seeds."""
    pid_32, tip_32, val_32 = _resolve_tok8(
        tile_idx, tok_lane, active_items, num_pool_pages, max_pages, pt_row, pt_sp, bt_row,
        sp_blk_lo, sp_rem_lo, sp_blk_hi, sp_rem_hi,
        TILE_TOK, TILE_BLKS4, PAGE_TOK, BLKS4_PER_PAGE, IS_SPARSE_BLK4, HAS_PAGE_TABLE,
        HAS_SPARSE_WINDOW, HAS_WIN_LEFT, HAS_WIN_RIGHT,
    )  # fmt: skip
    p64 = pid_32.to(gl.int64)
    meta_off = (h_meta_off + tip_32).to(gl.int64)
    ks_32 = gl.load(k_scale_ptr + p64 * k_sc_s0 + meta_off, mask=val_32, other=0.0)
    vs_32 = gl.load(v_scale_ptr + p64 * v_sc_s0 + meta_off, mask=val_32, other=0.0)
    ksd_32 = (
        gl.load(k_seed_ptr + p64 * k_sd_s0 + meta_off, mask=val_32, other=0).to(gl.uint32) & 0x7FF
    )
    vsd_32 = (
        gl.load(v_seed_ptr + p64 * v_sd_s0 + meta_off, mask=val_32, other=0).to(gl.uint32) & 0x7FF
    )
    vb_32 = gl.where(val_32, 0.0, -float("inf"))
    v_wmax = warp_max_f32(vs_32)

    st_m = meta_smem + lane * 4
    sts_u32(st_m, ks_32.to(gl.uint32, bitcast=True), 0)
    sts_u32(st_m, vs_32.to(gl.uint32, bitcast=True), 128)
    sts_u32(st_m, vb_32.to(gl.uint32, bitcast=True), 256)
    warp_sync()

    meta_pack_32 = ksd_32 | (vsd_32 << 11) | (tip_32.to(gl.uint32) << 22)
    return pid_32.to(gl.uint32), meta_pack_32, v_wmax


@gluon.jit
def _m0_load_burst_sg(
    pid_32,
    meta_pack_32,
    sg: gl.constexpr,
    gid,
    tid4,
    bs_ptr,
    bs_s0,
    h_bs_off,
    d_off,
    is_last_d,
    SPLIT_D: gl.constexpr,
    WPB: gl.constexpr,
    BPW: gl.constexpr,
    IS_V: gl.constexpr,
):
    """Gather token address/seed for subgroup ``sg`` via warp shuffle and issue vectorized load."""
    src_lane = sg * 8 + gid
    pid = shfl_idx_u32(pid_32, src_lane).to(gl.int32).to(gl.int64)
    mp = shfl_idx_u32(meta_pack_32, src_lane)
    tip = (mp >> 22).to(gl.int32)
    sd = ((mp >> 11) & 0x7FF) if IS_V else (mp & 0x7FF)
    tok_off = (h_bs_off + tip * WPB + d_off).to(gl.int64)
    bs_half = bs_ptr + pid * bs_s0 + tok_off
    return load_128d_quad_burst(bs_half, tid4, sd, is_last_d, SPLIT_D, BPW)


@gluon.jit
def _m0_qk_from_burst(
    burst,
    q_base_ptr,
    tid4,
    zero_i32,
    HEAD_DIM: gl.constexpr,
    K_BPW: gl.constexpr,
):
    """Compute raw INT32 QK MMA for one 8-token burst, streaming 2 KB Q chunks from L1."""
    qk = (zero_i32, zero_i32, zero_i32, zero_i32)
    for kp in gl.static_range(4):
        qa0, qa1, qa2, qa3 = _load_q_chunk(q_base_ptr, kp, HEAD_DIM)
        kb0, kb1 = decode_kpair_from_128d(burst, tid4, kp, K_BPW)
        qk = mma_m16n8k32_s8s8(qa0, qa1, qa2, qa3, kb0, kb1, qk[0], qk[1], qk[2], qk[3])
        sched_barrier()
    return qk


@gluon.jit
def _m0_get_q_scale(
    q_scale_ptr,
    q_scale0,
    q_scale1,
    M_pad,
    gid,
    BLOCK_M: gl.constexpr,
    STREAM_Q_SCALE: gl.constexpr,
    IS_FALLBACK_M0: gl.constexpr = False,
    SPARSE_GROUP_Q: gl.constexpr = 1,
    FALLBACK_M_PAD: gl.constexpr = 1,
    GQA: gl.constexpr = 1,
):
    """Return ``(qs0, qs1)``, streaming L1-hot ``q_scale`` in windowed >=5 bpw to save 2 regs."""
    if STREAM_Q_SCALE:
        m_blk = ctaid_i32(0).to(gl.int64)
        m_row_base = (
            ((m_blk // SPARSE_GROUP_Q) * FALLBACK_M_PAD + (m_blk % SPARSE_GROUP_Q) * GQA)
            if IS_FALLBACK_M0
            else (m_blk * BLOCK_M)
        )
        q_sc_row = ctaid_i32(1).to(gl.int64) * M_pad + m_row_base + gid.to(gl.int64)
        return gl.load(q_scale_ptr + q_sc_row), gl.load(q_scale_ptr + q_sc_row + 8)
    return q_scale0, q_scale1


@gluon.jit
def _m0_scale_sg(
    qk,
    qs0,
    qs1,
    ks_rd,
    t_abs0,
    k_lo0,
    k_hi0,
    k_lo1,
    k_hi1,
    sg: gl.constexpr,
    HAS_WINDOW: gl.constexpr,
    HAS_WIN_LEFT: gl.constexpr,
    HAS_WIN_RIGHT: gl.constexpr,
):
    """Load subgroup ``sg`` K-scale/valid-bias from SMEM and scale+mask its QK fragment."""
    ks_e, ks_o = lds_v2_f32(ks_rd, sg * 32)
    vb_e, vb_o = lds_v2_f32(ks_rd, 256 + sg * 32)
    return _scale_mask_qk4(
        qk, qs0, qs1, ks_e, ks_o, vb_e, vb_o, t_abs0 + sg * 8,
        k_lo0, k_hi0, k_lo1, k_hi1, HAS_WINDOW, HAS_WIN_LEFT, HAS_WIN_RIGHT,
    )  # fmt: skip


@gluon.jit
def _m0_decode_store_v_sg(v_burst, warp_v_smem, gid, tid4, sg: gl.constexpr, V_BPW: gl.constexpr):
    """Decode all 4 kpairs (128 dims) of one 8-token V burst and store swizzled into SMEM."""
    SG_OFF: gl.constexpr = sg * 256
    for kp in gl.static_range(4):
        vb_0, vb_1 = decode_kpair_from_128d(v_burst, tid4, kp, V_BPW)
        _store_swizzled_tok8(warp_v_smem, gid, tid4, vb_0, vb_1, kp * 1024 + SG_OFF)
        sched_barrier()


@gluon.jit
def _sum_qk4_smem_pair(lo_addr, hi_addr, off_bytes: gl.constexpr):
    """Load and sum D-half 0 and D-half 1 INT32 QK fragments from SMEM."""
    return (
        lds_u32(lo_addr, off_bytes + 0).to(gl.int32) + lds_u32(hi_addr, off_bytes + 0).to(gl.int32),
        lds_u32(lo_addr, off_bytes + 128).to(gl.int32)
        + lds_u32(hi_addr, off_bytes + 128).to(gl.int32),
        lds_u32(lo_addr, off_bytes + 256).to(gl.int32)
        + lds_u32(hi_addr, off_bytes + 256).to(gl.int32),
        lds_u32(lo_addr, off_bytes + 384).to(gl.int32)
        + lds_u32(hi_addr, off_bytes + 384).to(gl.int32),
    )


@gluon.jit
def _merge_store_warps_kpair(
    smem_addr,
    acc_kp,
    sc0,
    sc1,
    out_rot_ptr,
    out_tile_base,
    warp_id,
    lane,
    gid,
    d_off_a,
    kp: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    MASK_GQA: gl.constexpr = False,
    GQA=1,
):
    """Merge ``NUM_WARPS`` warps' scaled [16, 32] accumulators in SMEM and write ``out_rot``."""
    st_r0 = smem_addr + (warp_id * 512 + gid * 32 + d_off_a) * 4
    st_r1 = st_r0 + 8 * 32 * 4
    sts_v2_f32(st_r0, acc_kp[0] * sc0, acc_kp[1] * sc0, 0)
    sts_v2_f32(st_r1, acc_kp[2] * sc1, acc_kp[3] * sc1, 0)
    sts_v2_f32(st_r0, acc_kp[4] * sc0, acc_kp[5] * sc0, 16)
    sts_v2_f32(st_r1, acc_kp[6] * sc1, acc_kp[7] * sc1, 16)
    sts_v2_f32(st_r0, acc_kp[8] * sc0, acc_kp[9] * sc0, 64)
    sts_v2_f32(st_r1, acc_kp[10] * sc1, acc_kp[11] * sc1, 64)
    sts_v2_f32(st_r0, acc_kp[12] * sc0, acc_kp[13] * sc0, 80)
    sts_v2_f32(st_r1, acc_kp[14] * sc1, acc_kp[15] * sc1, 80)
    gl.barrier()

    ROWS_PER_WARP: gl.constexpr = 16 // NUM_WARPS
    for r_loc in gl.static_range(ROWS_PER_WARP):
        r = warp_id * ROWS_PER_WARP + r_loc
        rd_addr = smem_addr + (r * 32 + lane) * 4
        val = lds_f32(rd_addr, 0)
        for w in gl.static_range(1, NUM_WARPS):
            val = val + lds_f32(rd_addr, w * 2048)
        if MASK_GQA:
            gl.store(
                out_rot_ptr
                + out_tile_base
                + r.to(gl.int64) * HEAD_DIM
                + kp * 32
                + lane.to(gl.int64),
                val,
                mask=r < GQA,
            )
        else:
            gl.store(
                out_rot_ptr
                + out_tile_base
                + r.to(gl.int64) * HEAD_DIM
                + kp * 32
                + lane.to(gl.int64),
                val,
            )
    gl.barrier()


@gluon.jit
def _merge_store_2warps_le8(
    smem_addr,
    acc0,
    acc1,
    acc2,
    acc3,
    sc0,
    out_rot_ptr,
    out_tile_base,
    warp_id,
    lane,
    gid,
    d_off_a,
    HEAD_DIM: gl.constexpr,
    m_limit,
):
    """1-barrier SMEM merge+store for 2 warps when <= 8 output rows are active (8 KB total)."""
    accs = (acc0, acc1, acc2, acc3)
    for kp in gl.static_range(4):
        a = accs[kp]
        st_r0 = smem_addr + (warp_id * 1024 + gid * 128 + kp * 32 + d_off_a) * 4
        sts_v2_f32(st_r0, a[0] * sc0, a[1] * sc0, 0)
        sts_v2_f32(st_r0, a[4] * sc0, a[5] * sc0, 16)
        sts_v2_f32(st_r0, a[8] * sc0, a[9] * sc0, 64)
        sts_v2_f32(st_r0, a[12] * sc0, a[13] * sc0, 80)
    gl.barrier()
    for r_loc in gl.static_range(4):
        r = warp_id * 4 + r_loc
        for kp in gl.static_range(4):
            rd = smem_addr + (r * 128 + kp * 32 + lane) * 4
            val = lds_f32(rd, 0) + lds_f32(rd, 4096)
            gl.store(
                out_rot_ptr
                + out_tile_base
                + r.to(gl.int64) * HEAD_DIM
                + kp * 32
                + lane.to(gl.int64),
                val,
                mask=r < m_limit,
            )


@gluon.jit
def _trellis_decode_m0_nvidia_kernel(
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
    union_mask_ptr,  # [B, (Hkv,) n_groups, u_cap, 2] int32 (unused in MODE 0)
    union_cnt_ptr,  # [B, (Hkv,) n_groups] int32 (dummy when not IS_FALLBACK_M0)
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
    NUM_WARPS: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    PAGE_TOK: gl.constexpr,
    K_BPW: gl.constexpr,
    V_BPW: gl.constexpr,
    HAS_UNION_MASK: gl.constexpr = False,
    SPARSE_GROUP_Q: gl.constexpr = 1,
    IS_FALLBACK_M0: gl.constexpr = False,
    FALLBACK_M_PAD: gl.constexpr = 1,
    COMPACT_M_OUT: gl.constexpr = False,
):
    """MODE 0 decode kernel: Split-N (D=128) and Split-D (D=256) with 8 KB SMEM footprint."""
    _ = (union_mask_ptr, nb_sh, HAS_UNION_MASK)
    SPLIT_D: gl.constexpr = HEAD_DIM == 256
    HAS_WINDOW: gl.constexpr = (not IS_SPARSE_BLK4) and (HAS_WIN_LEFT or HAS_WIN_RIGHT)
    HAS_SPARSE_WINDOW: gl.constexpr = IS_SPARSE_BLK4 and (HAS_WIN_LEFT or HAS_WIN_RIGHT)
    M_BLOCKS_PER_Q: gl.constexpr = (GQA + BLOCK_M - 1) // BLOCK_M
    THREADS: gl.constexpr = NUM_WARPS * 32
    TILE_TOK: gl.constexpr = 32 if SPLIT_D else (NUM_WARPS * 32)
    TILE_BLKS4: gl.constexpr = TILE_TOK // 4
    K_WPB: gl.constexpr = (K_BPW * HEAD_DIM) // 32
    V_WPB: gl.constexpr = (V_BPW * HEAD_DIM) // 32
    BLKS4_PER_PAGE: gl.constexpr = PAGE_TOK // 4

    m_block = gl.program_id(0)
    bh_eff = gl.program_id(1)
    split_id = gl.program_id(2)

    b = bh_eff // H_eff
    h_eff = bh_eff % H_eff
    h_kv = h_eff if PACK_GQA else (h_eff // GQA)

    if IS_FALLBACK_M0:
        grp_fb = m_block // SPARSE_GROUP_Q
        q_loc_fb = m_block % SPARSE_GROUP_Q
        uc_off = (bh_eff if SPARSE_PER_HEAD else b).to(gl.int64) * n_union_groups + grp_fb.to(
            gl.int64
        )
        if gl.load(union_cnt_ptr + uc_off).to(gl.int32) >= 0:
            return

    q_idx = (
        (m_block if (IS_FALLBACK_M0 or M_BLOCKS_PER_Q == 1) else (m_block // M_BLOCKS_PER_Q))
        if (IS_SPARSE_BLK4 and SPARSE_PER_QUERY)
        else 0
    )

    layout: gl.constexpr = gl.BlockedLayout([1], [32], [NUM_WARPS], [0])
    tid = gl.arange(0, THREADS, layout).to(gl.int32)
    warp_id = tid >> 5
    lane = tid & 31
    gid = lane >> 2
    tid4 = lane & 3

    zero_i32 = gl.zeros([THREADS], gl.int32, layout)
    zero_f32 = gl.zeros([THREADS], gl.float32, layout)

    d_half = warp_id if SPLIT_D else zero_i32
    is_last_d = d_half == 1

    m_row_base = (
        (grp_fb * FALLBACK_M_PAD + q_loc_fb * GQA) if IS_FALLBACK_M0 else (m_block * BLOCK_M)
    )
    q_row0 = m_row_base + gid
    q_row1 = q_row0 + 8

    active_items, t_start, t_end, k_lo0, k_lo1, k_hi0, k_hi1 = _compute_tile_window_bounds(
        b, q_idx, m_block, split_id, q_row0, q_row1, zero_i32,
        num_pages_ptr, num_blocks_ptr, tail_len_ptr, nb_sb, nb_sq,
        seq_q, max_pages, max_blocks, tail_cap, window_left, window_right, split_k,
        GQA, PACK_GQA, IS_SPARSE_BLK4, SPARSE_PER_QUERY,
        HAS_WINDOW, HAS_WIN_LEFT, HAS_WIN_RIGHT, HAS_TAIL_LEN,
        BLOCK_M, TILE_TOK, TILE_BLKS4, PAGE_TOK,
    )  # fmt: skip
    bh_row0 = bh_eff.to(gl.int64) * M_pad + q_row0.to(gl.int64)
    # In windowed MODE 0 at >= 5 bpw, stream L1-hot q_scale (and recompute CTA-uniform sparse
    # window bounds inside the meta step) to keep peak live registers <= 168 on SM120.
    STREAM_Q_SCALE: gl.constexpr = (HAS_WINDOW or HAS_SPARSE_WINDOW) and (
        (K_BPW >= 5) or (V_BPW >= 5)
    )
    STREAM_SPARSE_WIN: gl.constexpr = HAS_SPARSE_WINDOW and STREAM_Q_SCALE
    sp_blk_lo, sp_rem_lo, sp_blk_hi, sp_rem_hi = _compute_sparse_window_bounds(
        b, q_idx, q_offsets_ptr, q_offset_scalar, window_left, window_right,
        HAS_SPARSE_WINDOW and (not STREAM_SPARSE_WIN), HAS_Q_OFFSETS, HAS_WIN_LEFT, HAS_WIN_RIGHT,
    )  # fmt: skip
    q_scale0 = zero_f32 if STREAM_Q_SCALE else gl.load(q_scale_ptr + bh_row0)
    q_scale1 = zero_f32 if STREAM_Q_SCALE else gl.load(q_scale_ptr + bh_row0 + 8)

    # Single per-lane Q base pointer (constant byte offsets inside _load_q_chunk prevent LLVM LICM
    # from hoisting 16 separate 64-bit pointers into 32 registers across the tile loop).
    q_tile_ptr = q_int8_ptr.to(gl.pointer_type(gl.uint32)) + (
        bh_eff.to(gl.int64) * M_pad + m_row_base.to(gl.int64)
    ) * (HEAD_DIM // 4)
    q_base_ptr = q_tile_ptr + (gid * (HEAD_DIM // 4) + (d_half * 32 if SPLIT_D else 0) + tid4).to(
        gl.int64
    )

    # Single 8 KB power-of-2 shared-memory allocation (2x4 KB per-warp V-transpose; overlaps
    # per-tile KS/VS/VB and D=256 QK exchange -> unlocks 6 CTAs/SM = 12 warps/SM on 99 KB SMs).
    SMEM_WORDS: gl.constexpr = NUM_WARPS * 1024
    smem = gl.allocate_shared_memory(gl.uint32, [SMEM_WORDS], _ID_SHARED)
    smem_addr = shared_address(smem)

    acc0 = (zero_f32,) * 16
    acc1 = (zero_f32,) * 16
    acc2 = (zero_f32,) * 16
    acc3 = (zero_f32,) * 16

    running_max0 = gl.full([THREADS], -float("inf"), gl.float32, layout)
    running_max1 = gl.full([THREADS], -float("inf"), gl.float32, layout)
    running_denom0 = zero_f32
    running_denom1 = zero_f32

    pt_row = page_table_ptr + b.to(gl.int64) * pt_sb
    bt_row = (
        blk_table_ptr
        + b.to(gl.int64) * bt_s0
        + (h_kv.to(gl.int64) * bt_s1 if (IS_SPARSE_BLK4 and SPARSE_PER_HEAD) else 0)
        + (q_idx.to(gl.int64) * bt_sq if (IS_SPARSE_BLK4 and SPARSE_PER_QUERY) else 0)
    )

    PIPE_K: gl.constexpr = K_BPW <= 4
    PIPE_V: gl.constexpr = (K_BPW <= 4) and (V_BPW <= 4)
    META_OFF: gl.constexpr = 2048 if SPLIT_D else 0
    h_meta_off = h_kv * PAGE_TOK
    h_k_bs_off = h_kv * (PAGE_TOK * K_WPB)
    h_v_bs_off = h_kv * (PAGE_TOK * V_WPB)
    warp_v_smem = smem_addr + (d_half if SPLIT_D else warp_id) * 4096
    w_tok_base = zero_i32 if SPLIT_D else (warp_id * 32)

    for tile_idx in range(t_start, t_end):
        if STREAM_Q_SCALE:
            h_eff_cur = ctaid_i32(1) % H_eff
            h_kv_cur = h_eff_cur if PACK_GQA else (h_eff_cur // GQA)
            h_meta_cur = h_kv_cur * PAGE_TOK
            h_k_bs_cur = h_kv_cur * (PAGE_TOK * K_WPB)
            h_v_bs_cur = h_kv_cur * (PAGE_TOK * V_WPB)
        else:
            h_meta_cur = h_meta_off
            h_k_bs_cur = h_k_bs_off
            h_v_bs_cur = h_v_bs_off
        if STREAM_SPARSE_WIN:
            m_blk_s = ctaid_i32(0)
            b_s = ctaid_i32(1) // H_eff
            q_idx_s = (
                (m_blk_s if M_BLOCKS_PER_Q == 1 else (m_blk_s // M_BLOCKS_PER_Q))
                if SPARSE_PER_QUERY
                else 0
            )
            cur_sp_blo, cur_sp_rlo, cur_sp_bhi, cur_sp_rhi = _compute_sparse_window_bounds(
                b_s, q_idx_s, q_offsets_ptr, q_offset_scalar, window_left, window_right,
                True, HAS_Q_OFFSETS, HAS_WIN_LEFT, HAS_WIN_RIGHT,
            )  # fmt: skip
        else:
            cur_sp_blo, cur_sp_rlo, cur_sp_bhi, cur_sp_rhi = (
                sp_blk_lo,
                sp_rem_lo,
                sp_blk_hi,
                sp_rem_hi,
            )
        pid_32, mp_32, v_tmax = _m0_load_meta32(
            warp_v_smem + META_OFF, tile_idx, w_tok_base + lane, lane, active_items, num_pool_pages,
            max_pages, pt_row, pt_sp, bt_row, cur_sp_blo, cur_sp_rlo, cur_sp_bhi, cur_sp_rhi,
            k_scale_ptr, v_scale_ptr, k_seed_ptr,
            v_seed_ptr, k_sc_s0, v_sc_s0, k_sd_s0, v_sd_s0, h_meta_cur,
            TILE_TOK, TILE_BLKS4, PAGE_TOK, BLKS4_PER_PAGE, IS_SPARSE_BLK4, HAS_PAGE_TABLE,
            HAS_SPARSE_WINDOW, HAS_WIN_LEFT, HAS_WIN_RIGHT,
        )  # fmt: skip
        ks_rd = warp_v_smem + META_OFF + tid4 * 8
        t_abs0 = tile_idx * TILE_TOK + w_tok_base + tid4 * 2 if HAS_WINDOW else zero_i32
        d_k_off = d_half * (4 * K_BPW) if SPLIT_D else zero_i32
        qk_st_base = warp_v_smem + lane * 4

        # 2-deep K burst pipelining for K_BPW <= 4; 1-deep at K_BPW >= 5 (stays <= 168 regs).
        kb_cur = _m0_load_burst_sg(
            pid_32, mp_32, 0, gid, tid4, k_bs_ptr, k_bs_s0, h_k_bs_cur, d_k_off,
            is_last_d, SPLIT_D, K_WPB, K_BPW, False,
        )  # fmt: skip
        qs0, qs1 = zero_f32, zero_f32
        s0 = (zero_f32,) * 4
        s1 = (zero_f32,) * 4
        s2 = (zero_f32,) * 4
        s3 = (zero_f32,) * 4
        for sg in gl.static_range(4):
            if PIPE_K and sg < 3:
                kb_nxt = _m0_load_burst_sg(
                    pid_32, mp_32, sg + 1, gid, tid4, k_bs_ptr, k_bs_s0, h_k_bs_cur, d_k_off,
                    is_last_d, SPLIT_D, K_WPB, K_BPW, False,
                )  # fmt: skip
            qk_sg = _m0_qk_from_burst(kb_cur, q_base_ptr, tid4, zero_i32, HEAD_DIM, K_BPW)
            if SPLIT_D:
                _store_qk4_smem(qk_st_base, qk_sg, sg * 512)
            elif sg == 0:
                qs0, qs1 = _m0_get_q_scale(
                    q_scale_ptr,
                    q_scale0,
                    q_scale1,
                    M_pad,
                    gid,
                    BLOCK_M,
                    STREAM_Q_SCALE,
                    IS_FALLBACK_M0,
                    SPARSE_GROUP_Q,
                    FALLBACK_M_PAD,
                    GQA,
                )
                s0 = _m0_scale_sg(
                    qk_sg, qs0, qs1, ks_rd, t_abs0, k_lo0, k_hi0, k_lo1, k_hi1, 0,
                    HAS_WINDOW, HAS_WIN_LEFT, HAS_WIN_RIGHT,
                )  # fmt: skip
            elif sg == 1:
                s1 = _m0_scale_sg(
                    qk_sg, qs0, qs1, ks_rd, t_abs0, k_lo0, k_hi0, k_lo1, k_hi1, 1,
                    HAS_WINDOW, HAS_WIN_LEFT, HAS_WIN_RIGHT,
                )  # fmt: skip
            elif sg == 2:
                s2 = _m0_scale_sg(
                    qk_sg, qs0, qs1, ks_rd, t_abs0, k_lo0, k_hi0, k_lo1, k_hi1, 2,
                    HAS_WINDOW, HAS_WIN_LEFT, HAS_WIN_RIGHT,
                )  # fmt: skip
            else:
                s3 = _m0_scale_sg(
                    qk_sg, qs0, qs1, ks_rd, t_abs0, k_lo0, k_hi0, k_lo1, k_hi1, 3,
                    HAS_WINDOW, HAS_WIN_LEFT, HAS_WIN_RIGHT,
                )  # fmt: skip
            if sg < 3:
                if PIPE_K:
                    kb_cur = kb_nxt
                else:
                    kb_cur = _m0_load_burst_sg(
                        pid_32, mp_32, sg + 1, gid, tid4, k_bs_ptr, k_bs_s0, h_k_bs_cur, d_k_off,
                        is_last_d, SPLIT_D, K_WPB, K_BPW, False,
                    )  # fmt: skip

        if SPLIT_D:
            gl.barrier()
            qs0, qs1 = _m0_get_q_scale(
                q_scale_ptr,
                q_scale0,
                q_scale1,
                M_pad,
                gid,
                BLOCK_M,
                STREAM_Q_SCALE,
                IS_FALLBACK_M0,
                SPARSE_GROUP_Q,
                FALLBACK_M_PAD,
                GQA,
            )
            qk_rd_lo = smem_addr + lane * 4
            s0 = _m0_scale_sg(
                _sum_qk4_smem_pair(qk_rd_lo, qk_rd_lo + 4096, 0), qs0, qs1, ks_rd, t_abs0,
                k_lo0, k_hi0, k_lo1, k_hi1, 0, HAS_WINDOW, HAS_WIN_LEFT, HAS_WIN_RIGHT,
            )  # fmt: skip
            s1 = _m0_scale_sg(
                _sum_qk4_smem_pair(qk_rd_lo, qk_rd_lo + 4096, 512), qs0, qs1, ks_rd, t_abs0,
                k_lo0, k_hi0, k_lo1, k_hi1, 1, HAS_WINDOW, HAS_WIN_LEFT, HAS_WIN_RIGHT,
            )  # fmt: skip
            s2 = _m0_scale_sg(
                _sum_qk4_smem_pair(qk_rd_lo, qk_rd_lo + 4096, 1024), qs0, qs1, ks_rd, t_abs0,
                k_lo0, k_hi0, k_lo1, k_hi1, 2, HAS_WINDOW, HAS_WIN_LEFT, HAS_WIN_RIGHT,
            )  # fmt: skip
            s3 = _m0_scale_sg(
                _sum_qk4_smem_pair(qk_rd_lo, qk_rd_lo + 4096, 1536), qs0, qs1, ks_rd, t_abs0,
                k_lo0, k_hi0, k_lo1, k_hi1, 3, HAS_WINDOW, HAS_WIN_LEFT, HAS_WIN_RIGHT,
            )  # fmt: skip

        (
            running_max0,
            running_max1,
            old_w0,
            old_w1,
            cur_w0,
            cur_w1,
            v_ts,
            p_a0,
            p_a1,
            p_a2,
            p_a3,
            sum0,
            sum1,
        ) = _softmax_pack_tile(s0, s1, s2, s3, running_max0, running_max1, ks_rd, v_tmax, 128)
        d_v_off = d_half * (4 * V_BPW) if SPLIT_D else zero_i32
        if PIPE_V:
            vb_cur = _m0_load_burst_sg(
                pid_32, mp_32, 0, gid, tid4, v_bs_ptr, v_bs_s0, h_v_bs_cur, d_v_off,
                is_last_d, SPLIT_D, V_WPB, V_BPW, True,
            )  # fmt: skip
        else:
            vb_cur = (zero_i32,) * 7
        running_denom0, running_denom1 = _update_running_denom(
            running_denom0, running_denom1, old_w0, old_w1, sum0, sum1, cur_w0, cur_w1
        )
        pv_sc0 = cur_w0 * v_ts
        pv_sc1 = cur_w1 * v_ts

        # Ensure metadata/QK SMEM reads finished before reusing warp_v_smem for V transpose.
        if SPLIT_D:
            gl.barrier()
        else:
            warp_sync()
        if not PIPE_V:
            vb_cur = _m0_load_burst_sg(
                pid_32, mp_32, 0, gid, tid4, v_bs_ptr, v_bs_s0, h_v_bs_cur, d_v_off,
                is_last_d, SPLIT_D, V_WPB, V_BPW, True,
            )  # fmt: skip
        for sg in gl.static_range(4):
            if PIPE_V and sg < 3:
                vb_nxt = _m0_load_burst_sg(
                    pid_32, mp_32, sg + 1, gid, tid4, v_bs_ptr, v_bs_s0, h_v_bs_cur, d_v_off,
                    is_last_d, SPLIT_D, V_WPB, V_BPW, True,
                )  # fmt: skip
            _m0_decode_store_v_sg(vb_cur, warp_v_smem, gid, tid4, sg, V_BPW)
            if sg < 3:
                if PIPE_V:
                    vb_cur = vb_nxt
                else:
                    vb_cur = _m0_load_burst_sg(
                        pid_32, mp_32, sg + 1, gid, tid4, v_bs_ptr, v_bs_s0, h_v_bs_cur, d_v_off,
                        is_last_d, SPLIT_D, V_WPB, V_BPW, True,
                    )  # fmt: skip
        warp_sync()
        b_byte = gid & 3
        sel_pair = ((b_byte + 4) << 4) | b_byte
        acc0, acc1, acc2, acc3 = _pv_update_128d(
            acc0, acc1, acc2, acc3, p_a0, p_a1, p_a2, p_a3, warp_v_smem, gid, tid4, sel_pair,
            old_w0, old_w1, pv_sc0, pv_sc1, zero_i32,
        )  # fmt: skip
        warp_sync()

    USE_COMPACT_M: gl.constexpr = COMPACT_M_OUT and (not IS_FALLBACK_M0)
    COMPACT_PER_Q: gl.constexpr = USE_COMPACT_M and IS_SPARSE_BLK4 and SPARSE_PER_QUERY
    MASK_OUT: gl.constexpr = IS_FALLBACK_M0 or USE_COMPACT_M
    OUT_M_STEP: gl.constexpr = GQA if COMPACT_PER_Q else BLOCK_M
    m_out_stride = (
        (seq_q * GQA)
        if COMPACT_PER_Q
        else (((GQA * seq_q) if PACK_GQA else seq_q) if USE_COMPACT_M else M_pad)
    )

    (
        m_block_e,
        warp_id_e,
        lane_e,
        gid_e,
        tid4_e,
        d_half_e,
        d_off_a,
        split_base,
        out_row0,
        out_row1,
        lse_row0,
        lse_row1,
    ) = _epilogue_coords(
        split_k,
        m_out_stride,
        BLOCK_M,
        HEAD_DIM,
        THREADS,
        SPLIT_D,
        False,
        layout,
        IS_FALLBACK_M0,
        SPARSE_GROUP_Q,
        FALLBACK_M_PAD,
        GQA,
        OUT_M_STEP=OUT_M_STEP,
    )
    m_limit = (
        GQA
        if (IS_FALLBACK_M0 or COMPACT_PER_Q)
        else (m_out_stride - m_block_e.to(gl.int32) * BLOCK_M)
    )

    if (not SPLIT_D) and NUM_WARPS > 1:
        gl.barrier()
        DEN_OFF: gl.constexpr = NUM_WARPS * 64
        is_t0 = (tid4_e == 0).to(gl.int32)
        st_md = smem_addr + (warp_id_e * 16 + gid_e) * 4
        sts_f32_if(st_md, running_max0, is_t0, 0)
        sts_f32_if(st_md, running_max1, is_t0, 32)
        sts_f32_if(st_md, running_denom0, is_t0, DEN_OFF)
        sts_f32_if(st_md, running_denom1, is_t0, DEN_OFF + 32)
        gl.barrier()

        rd_r0 = smem_addr + gid_e * 4
        rd_r1 = rd_r0 + 32
        m_glob0 = gl.full([THREADS], -float("inf"), gl.float32, layout)
        m_glob1 = gl.full([THREADS], -float("inf"), gl.float32, layout)
        for w in gl.static_range(NUM_WARPS):
            mw0 = lds_f32(rd_r0, w * 64)
            dw0 = lds_f32(rd_r0, DEN_OFF + w * 64)
            mw1 = lds_f32(rd_r1, w * 64)
            dw1 = lds_f32(rd_r1, DEN_OFF + w * 64)
            m_glob0 = gl.maximum(m_glob0, gl.where(dw0 > 0.0, mw0, -float("inf")))
            m_glob1 = gl.maximum(m_glob1, gl.where(dw1 > 0.0, mw1, -float("inf")))

        safe_mg0 = gl.where(m_glob0 > -float("inf"), m_glob0, 0.0)
        safe_mg1 = gl.where(m_glob1 > -float("inf"), m_glob1, 0.0)
        den_glob0 = zero_f32
        den_glob1 = zero_f32
        my_w0 = zero_f32
        my_w1 = zero_f32
        for w in gl.static_range(NUM_WARPS):
            mw0 = lds_f32(rd_r0, w * 64)
            dw0 = lds_f32(rd_r0, DEN_OFF + w * 64)
            ww0 = gl.where(dw0 > 0.0, gl.exp2(mw0 - safe_mg0), 0.0)
            den_glob0 = den_glob0 + dw0 * ww0
            my_w0 = gl.where(warp_id_e == w, ww0, my_w0)

            mw1 = lds_f32(rd_r1, w * 64)
            dw1 = lds_f32(rd_r1, DEN_OFF + w * 64)
            ww1 = gl.where(dw1 > 0.0, gl.exp2(mw1 - safe_mg1), 0.0)
            den_glob1 = den_glob1 + dw1 * ww1
            my_w1 = gl.where(warp_id_e == w, ww1, my_w1)

        has0 = den_glob0 > 0.0
        has1 = den_glob1 > 0.0
        inv_g0 = gl.where(has0, 1.0 / gl.maximum(den_glob0, 1e-30), 0.0)
        inv_g1 = gl.where(has1, 1.0 / gl.maximum(den_glob1, 1e-30), 0.0)
        lse0 = gl.where(has0, m_glob0 + gl.log2(gl.maximum(den_glob0, 1e-30)), -float("inf"))
        lse1 = gl.where(has1, m_glob1 + gl.log2(gl.maximum(den_glob1, 1e-30)), -float("inf"))
        lse_m0 = (
            ((warp_id_e == 0) & (tid4_e == 0) & (gid_e < m_limit))
            if MASK_OUT
            else ((warp_id_e == 0) & (tid4_e == 0))
        )
        lse_m1 = (
            ((warp_id_e == 0) & (tid4_e == 0) & ((gid_e + 8) < m_limit))
            if MASK_OUT
            else ((warp_id_e == 0) & (tid4_e == 0))
        )
        gl.store(lse_ptr + lse_row0, lse0, mask=lse_m0)
        gl.store(lse_ptr + lse_row1, lse1, mask=lse_m1)

        sc0 = my_w0 * inv_g0
        sc1 = my_w1 * inv_g1
        m_row_tile_e = (
            ((m_block_e // SPARSE_GROUP_Q) * FALLBACK_M_PAD + (m_block_e % SPARSE_GROUP_Q) * GQA)
            if IS_FALLBACK_M0
            else (m_block_e * OUT_M_STEP)
        )
        out_tile_base = (split_base + m_row_tile_e) * HEAD_DIM
        gl.barrier()

        if MASK_OUT and (NUM_WARPS == 2) and (m_limit <= 8):
            _merge_store_2warps_le8(
                smem_addr, acc0, acc1, acc2, acc3, sc0, out_rot_ptr, out_tile_base,
                warp_id_e, lane_e, gid_e, d_off_a, HEAD_DIM, m_limit,
            )  # fmt: skip
        else:
            _merge_store_warps_kpair(
                smem_addr, acc0, sc0, sc1, out_rot_ptr, out_tile_base,
                warp_id_e, lane_e, gid_e, d_off_a, 0, HEAD_DIM, NUM_WARPS, MASK_OUT, m_limit,
            )  # fmt: skip
            _merge_store_warps_kpair(
                smem_addr, acc1, sc0, sc1, out_rot_ptr, out_tile_base,
                warp_id_e, lane_e, gid_e, d_off_a, 1, HEAD_DIM, NUM_WARPS, MASK_OUT, m_limit,
            )  # fmt: skip
            _merge_store_warps_kpair(
                smem_addr, acc2, sc0, sc1, out_rot_ptr, out_tile_base,
                warp_id_e, lane_e, gid_e, d_off_a, 2, HEAD_DIM, NUM_WARPS, MASK_OUT, m_limit,
            )  # fmt: skip
            _merge_store_warps_kpair(
                smem_addr, acc3, sc0, sc1, out_rot_ptr, out_tile_base,
                warp_id_e, lane_e, gid_e, d_off_a, 3, HEAD_DIM, NUM_WARPS, MASK_OUT, m_limit,
            )  # fmt: skip
    else:
        _store_direct_epilogue(
            out_rot_ptr, lse_ptr, out_row0, out_row1, lse_row0, lse_row1,
            acc0, acc1, acc2, acc3, running_max0, running_max1, running_denom0, running_denom1,
            d_half_e, tid4_e, d_off_a, SPLIT_D, MASK_OUT, m_limit, gid_e,
        )  # fmt: skip


__all__ = ["_trellis_decode_m0_nvidia_kernel"]
