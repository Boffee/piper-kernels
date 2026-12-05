"""NVIDIA SM80+ Gluon MODE 1 (cooperative prefill / MTP) Trellis KV attention kernel."""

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
    decode_kpair_from_128d,
    gid8_max_f32,
    lds_f32,
    lds_u32,
    lds_v2_f32,
    lds_v2_u32,
    load_128d_quad_burst,
    mma_m16n8k32_s8s8,
    sched_barrier,
    shared_address,
    sts_u32,
)


@gluon.jit
def _add_qk4_from_smem(qk, base_addr, off_bytes: gl.constexpr):
    """Add partner D-half's 4 INT32 QK fragments loaded from SMEM."""
    return (
        qk[0] + lds_u32(base_addr, off_bytes + 0).to(gl.int32),
        qk[1] + lds_u32(base_addr, off_bytes + 128).to(gl.int32),
        qk[2] + lds_u32(base_addr, off_bytes + 256).to(gl.int32),
        qk[3] + lds_u32(base_addr, off_bytes + 384).to(gl.int32),
    )


@gluon.jit
def _m1_load_kv_burst(
    seed_ptr,
    bs_ptr,
    sd_s0,
    bs_s0,
    p64,
    t64,
    h_kv64,
    h_meta_off,
    val_w,
    d_half,
    is_last_d,
    tid4,
    SPLIT_D: gl.constexpr,
    PAGE_TOK: gl.constexpr,
    WPB: gl.constexpr,
    BPW: gl.constexpr,
):
    """Issue coalesced seed + 128-dim K or V quad-burst global loads for 8 tokens."""
    sd_w = gl.load(seed_ptr + p64 * sd_s0 + h_meta_off + t64, mask=val_w, other=0).to(gl.uint32)
    bs_half = (
        bs_ptr
        + p64 * bs_s0
        + h_kv64 * (PAGE_TOK * WPB)
        + t64 * WPB
        + (d_half.to(gl.int64) * (4 * BPW) if SPLIT_D else 0)
    )
    return load_128d_quad_burst(bs_half, tid4, sd_w, is_last_d, SPLIT_D, BPW)


@gluon.jit
def _m1_decode_store_burst_smem(
    burst,
    tid4,
    smem_dst,
    tok_in_sub,
    BPW: gl.constexpr,
):
    """Decode all 4 kpairs from a pre-issued 128-dim quad burst and store swizzled to SMEM."""
    for kp in gl.static_range(4):
        b0, b1 = decode_kpair_from_128d(burst, tid4, kp, BPW)
        _store_swizzled_tok8(smem_dst, tok_in_sub, tid4, b0, b1, kp * 1024)
        sched_barrier()


@gluon.jit
def _m1_scale_sg(
    qk,
    q_scale0,
    q_scale1,
    ks_rd,
    vb_rd,
    t_ev0,
    rel_lo0,
    rel_hi0,
    rel_lo1,
    rel_hi1,
    sg: gl.constexpr,
    HAS_WINDOW: gl.constexpr,
    HAS_WIN_LEFT: gl.constexpr,
    HAS_WIN_RIGHT: gl.constexpr,
):
    """Load subgroup ``sg`` K-scale/valid-bias from MODE 1 meta SMEM and scale+mask QK."""
    ks_e, ks_o = lds_v2_f32(ks_rd, sg * 32)
    vb_e, vb_o = lds_v2_f32(vb_rd, sg * 32)
    return _scale_mask_qk4(
        qk, q_scale0, q_scale1, ks_e, ks_o, vb_e, vb_o, t_ev0 + sg * 8,
        rel_lo0, rel_hi0, rel_lo1, rel_hi1, HAS_WINDOW, HAS_WIN_LEFT, HAS_WIN_RIGHT,
    )  # fmt: skip


@gluon.jit
def _m1_mask_union_sg(
    scores, um_rd, row0_bit, row1_bit, sg: gl.constexpr, MASK_WORDS: gl.constexpr
):
    """Apply MODE 1 per-token union+window bitmasks loaded from SMEM to 4 subgroup scores."""
    neg_inf = -float("inf")
    s0, s1, s2, s3 = scores
    if MASK_WORDS == 4:
        um_e, um_o = lds_v2_u32(um_rd, sg * 32)
        s0 = gl.where((um_e & row0_bit) != 0, s0, neg_inf)
        s1 = gl.where((um_o & row0_bit) != 0, s1, neg_inf)
        s2 = gl.where((um_e & row1_bit) != 0, s2, neg_inf)
        s3 = gl.where((um_o & row1_bit) != 0, s3, neg_inf)
    else:
        um = lds_u32(um_rd, sg * 16)
        s0 = gl.where((um & row0_bit) != 0, s0, neg_inf)
        s1 = gl.where((um & (row0_bit << 16)) != 0, s1, neg_inf)
        s2 = gl.where((um & row1_bit) != 0, s2, neg_inf)
        s3 = gl.where((um & (row1_bit << 16)) != 0, s3, neg_inf)
    sched_barrier()
    return s0, s1, s2, s3


@gluon.jit
def _trellis_prefill_m1_nvidia_kernel(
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
    union_cnt_ptr,  # [B, (Hkv,) n_groups] int32 (unused in MODE 1)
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
):
    """MODE 1 cooperative kernel: 32 tok (D=128 4w / D=256 Split-D 8w) or 64 tok (D=128 8w)."""
    _ = (union_cnt_ptr, n_union_groups, IS_FALLBACK_M0, FALLBACK_M_PAD)
    SPLIT_D: gl.constexpr = HEAD_DIM == 256
    MASK_WORDS: gl.constexpr = 4 if SPARSE_GROUP_Q > 16 else 2
    HAS_WINDOW: gl.constexpr = (not IS_SPARSE_BLK4) and (HAS_WIN_LEFT or HAS_WIN_RIGHT)
    HAS_SPARSE_WINDOW: gl.constexpr = (
        (not HAS_UNION_MASK) and IS_SPARSE_BLK4 and (HAS_WIN_LEFT or HAS_WIN_RIGHT)
    )
    M_BLOCKS_PER_Q: gl.constexpr = (GQA + BLOCK_M - 1) // BLOCK_M
    THREADS: gl.constexpr = NUM_WARPS * 32
    TILE_TOK: gl.constexpr = 32 if SPLIT_D else (NUM_WARPS * 8)
    TILE_BLKS4: gl.constexpr = TILE_TOK // 4
    K_WPB: gl.constexpr = (K_BPW * HEAD_DIM) // 32
    V_WPB: gl.constexpr = (V_BPW * HEAD_DIM) // 32
    BLKS4_PER_PAGE: gl.constexpr = PAGE_TOK // 4
    N_SUBTILES: gl.constexpr = (NUM_WARPS // 4) if not SPLIT_D else 1
    SUB_BYTES: gl.constexpr = 4096
    V_SMEM_OFF: gl.constexpr = 8192 if SPLIT_D else (N_SUBTILES * SUB_BYTES)
    META_SMEM_OFF: gl.constexpr = 32768 if SPLIT_D else (2 * V_SMEM_OFF)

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

    if HAS_UNION_MASK:
        nb_off_u = (
            b.to(gl.int64) * nb_sb
            + (h_kv.to(gl.int64) * nb_sh if SPARSE_PER_HEAD else 0)
            + q_idx.to(gl.int64) * nb_sq
        )
        raw_nb_u = gl.load(num_blocks_ptr + nb_off_u).to(gl.int32)
        if raw_nb_u < 0:
            return

    layout: gl.constexpr = gl.BlockedLayout([1], [32], [NUM_WARPS], [0])
    tid = gl.arange(0, THREADS, layout).to(gl.int32)
    warp_id = tid >> 5
    lane = tid & 31
    gid = lane >> 2
    tid4 = lane & 3

    zero_i32 = gl.zeros([THREADS], gl.int32, layout)
    zero_f32 = gl.zeros([THREADS], gl.float32, layout)

    d_half = (warp_id >> 2) if SPLIT_D else zero_i32
    m_warp = (warp_id & 3) if SPLIT_D else warp_id
    is_last_d = d_half == 1

    row_in_blk0 = m_warp * 16 + gid
    row_in_blk1 = row_in_blk0 + 8
    q_row0 = m_block * BLOCK_M + row_in_blk0
    q_row1 = q_row0 + 8

    if HAS_UNION_MASK:
        active_items = gl.maximum(0, gl.minimum(raw_nb_u, max_blocks))
        total_tiles_u = (active_items + TILE_BLKS4 - 1) // TILE_BLKS4
        tiles_per_split_u = (total_tiles_u + split_k - 1) // split_k
        t_start = split_id * tiles_per_split_u
        t_end = gl.minimum(t_start + tiles_per_split_u, total_tiles_u)
        k_lo0, k_lo1, k_hi0, k_hi1 = zero_i32, zero_i32, zero_i32, zero_i32
    else:
        active_items, t_start, t_end, k_lo0, k_lo1, k_hi0, k_hi1 = _compute_tile_window_bounds(
            b, q_idx, m_block, split_id, q_row0, q_row1, zero_i32,
            num_pages_ptr, num_blocks_ptr, tail_len_ptr, nb_sb, nb_sq,
            seq_q, max_pages, max_blocks, tail_cap, window_left, window_right, split_k,
            GQA, PACK_GQA, IS_SPARSE_BLK4, SPARSE_PER_QUERY,
            HAS_WINDOW, HAS_WIN_LEFT, HAS_WIN_RIGHT, HAS_TAIL_LEN,
            BLOCK_M, TILE_TOK, TILE_BLKS4, PAGE_TOK,
        )  # fmt: skip

    sp_blk_lo, sp_rem_lo, sp_blk_hi, sp_rem_hi = _compute_sparse_window_bounds(
        b, q_idx, q_offsets_ptr, q_offset_scalar, window_left, window_right,
        HAS_SPARSE_WINDOW, HAS_Q_OFFSETS, HAS_WIN_LEFT, HAS_WIN_RIGHT,
    )  # fmt: skip

    if HAS_UNION_MASK:
        ql0 = row_in_blk0 // GQA
        ql1 = row_in_blk1 // GQA
        if MASK_WORDS == 4:
            row0_bit_u = gl.where(ql0 < SPARSE_GROUP_Q, (1 << gl.minimum(ql0, 31)).to(gl.uint32), 0)
            row1_bit_u = gl.where(ql1 < SPARSE_GROUP_Q, (1 << gl.minimum(ql1, 31)).to(gl.uint32), 0)
            row_bits = zero_i32.to(gl.uint32)
        else:
            row_bits = gl.where(
                ql0 < SPARSE_GROUP_Q, (1 << gl.minimum(ql0, 15)).to(gl.uint32), 0
            ) | (gl.where(ql1 < SPARSE_GROUP_Q, (1 << gl.minimum(ql1, 15)).to(gl.uint32), 0) << 16)
            row0_bit_u = zero_i32.to(gl.uint32)
            row1_bit_u = zero_i32.to(gl.uint32)
    else:
        row_bits = zero_i32.to(gl.uint32)
        row0_bit_u = zero_i32.to(gl.uint32)
        row1_bit_u = zero_i32.to(gl.uint32)

    META_STRIDE: gl.constexpr = TILE_TOK * 4
    KS_OFF: gl.constexpr = 0
    VS_OFF: gl.constexpr = META_STRIDE
    VB_OFF: gl.constexpr = 2 * META_STRIDE
    VM_OFF: gl.constexpr = 3 * META_STRIDE
    UM_OFF: gl.constexpr = 640 if SPLIT_D else (4 * META_STRIDE)

    # Single power-of-2 shared-memory allocation:
    # - D=128: 16 KB (4w) or 32 KB (8w) for K + V + meta + union mask (64..256 B).
    # - D=256: 64 KB (8 KB K + 8 KB V + 16 KB disjoint QK exchange + meta/sink).
    SMEM_WORDS: gl.constexpr = 16384 if SPLIT_D else (META_SMEM_OFF // 2)
    smem = gl.allocate_shared_memory(gl.uint32, [SMEM_WORDS], _ID_SHARED)
    smem_addr = shared_address(smem)
    meta_addr = smem_addr + META_SMEM_OFF
    UM_BYTES: gl.constexpr = TILE_TOK * (4 if MASK_WORDS == 4 else 2)
    sp_sink = meta_addr + (UM_OFF + UM_BYTES) + tid * 4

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
    um_row = (
        union_mask_ptr
        + (
            b.to(gl.int64) * bt_s0
            + (h_kv.to(gl.int64) * bt_s1 if (HAS_UNION_MASK and SPARSE_PER_HEAD) else 0)
            + (q_idx.to(gl.int64) * bt_sq if HAS_UNION_MASK else 0)
        )
        * MASK_WORDS
    )

    k_half_off = (d_half * 4096) if SPLIT_D else zero_i32
    k_ld_b0 = smem_addr + k_half_off + (gid * 8 + (tid4 ^ gid)) * 4
    k_ld_b1 = smem_addr + k_half_off + (gid * 8 + ((4 + tid4) ^ gid)) * 4
    tok_w = (m_warp * 8 + gid) if SPLIT_D else (warp_id * 8 + gid)
    sub_w = zero_i32 if SPLIT_D else (warp_id >> 2)
    tok_in_sub = tok_w if SPLIT_D else ((warp_id & 3) * 8 + gid)
    kv_st_base = smem_addr + (d_half * 4096 if SPLIT_D else (sub_w * SUB_BYTES))
    b_byte = gid & 3
    sel_pair = ((b_byte + 4) << 4) | b_byte

    OVERLAP_V_LOAD: gl.constexpr = (K_BPW <= 4) and (V_BPW <= 4)
    for tile_idx in range(t_start, t_end):
        if HAS_UNION_MASK:
            blk4_slot_w = tile_idx * TILE_BLKS4 + (tok_w >> 2)
            in_blks_w = blk4_slot_w < active_items
            um_word_w = (
                blk4_slot_w * 4 + (tok_w & 3)
                if MASK_WORDS == 4
                else (blk4_slot_w * 2 + ((tok_w >> 1) & 1))
            )
            raw_um_w = gl.load(
                um_row + gl.where(in_blks_w, um_word_w, 0).to(gl.int64),
                mask=in_blks_w,
                other=0,
            ).to(gl.uint32)
        else:
            raw_um_w = zero_i32.to(gl.uint32)
        pid_w, tip_w, val_w = _resolve_tok8(
            tile_idx, tok_w, active_items, num_pool_pages, max_pages,
            pt_row, pt_sp, bt_row, sp_blk_lo, sp_rem_lo, sp_blk_hi, sp_rem_hi,
            TILE_TOK, TILE_BLKS4, PAGE_TOK, BLKS4_PER_PAGE,
            IS_SPARSE_BLK4, HAS_PAGE_TABLE, HAS_SPARSE_WINDOW, HAS_WIN_LEFT, HAS_WIN_RIGHT,
        )  # fmt: skip
        h_kv64 = h_kv.to(gl.int64)
        h_meta_off = h_kv64 * PAGE_TOK
        p64, t64 = pid_w.to(gl.int64), tip_w.to(gl.int64)
        ks_w = gl.load(k_scale_ptr + p64 * k_sc_s0 + h_meta_off + t64, mask=val_w, other=0.0)
        vs_w = gl.load(v_scale_ptr + p64 * v_sc_s0 + h_meta_off + t64, mask=val_w, other=0.0)
        # Issue K (and V for <=4 bpw) bursts alongside scale loads to hide L2/DRAM latency.
        k_burst = _m1_load_kv_burst(
            k_seed_ptr, k_bs_ptr, k_sd_s0, k_bs_s0, p64, t64, h_kv64, h_meta_off, val_w,
            d_half, is_last_d, tid4, SPLIT_D, PAGE_TOK, K_WPB, K_BPW,
        )  # fmt: skip
        if OVERLAP_V_LOAD:
            v_burst = _m1_load_kv_burst(
                v_seed_ptr, v_bs_ptr, v_sd_s0, v_bs_s0, p64, t64, h_kv64, h_meta_off, val_w,
                d_half, is_last_d, tid4, SPLIT_D, PAGE_TOK, V_WPB, V_BPW,
            )  # fmt: skip
        vb_w = gl.where(val_w, 0.0, -float("inf"))
        v_wmax = gid8_max_f32(vs_w)

        st_m = meta_addr + tok_w * 4
        m_a_raw = gl.where(
            tid4 == 0,
            st_m + KS_OFF,
            gl.where(
                tid4 == 1,
                st_m + VS_OFF,
                gl.where(tid4 == 2, st_m + VB_OFF, st_m + VM_OFF),
            ),
        )
        m_a = gl.where(d_half == 0, m_a_raw, meta_addr + 512 + lane * 4) if SPLIT_D else m_a_raw
        m_v = gl.where(
            tid4 == 0,
            ks_w.to(gl.uint32, bitcast=True),
            gl.where(
                tid4 == 1,
                vs_w.to(gl.uint32, bitcast=True),
                gl.where(
                    tid4 == 2,
                    vb_w.to(gl.uint32, bitcast=True),
                    v_wmax.to(gl.uint32, bitcast=True),
                ),
            ),
        )
        sts_u32(m_a, m_v, 0)

        if HAS_UNION_MASK:
            if MASK_WORDS == 4:
                is_rep = ((d_half == 0) & (tid4 == 0)) if SPLIT_D else (tid4 == 0)
                st_um = meta_addr + UM_OFF + tok_w * 4
            else:
                is_rep = (
                    (((tok_w & 1) == 0) & (d_half == 0) & (tid4 == 0))
                    if SPLIT_D
                    else (((tok_w & 1) == 0) & (tid4 == 0))
                )
                st_um = meta_addr + UM_OFF + (tok_w >> 1) * 4
            sts_u32(gl.where(is_rep, st_um, sp_sink), raw_um_w, 0)
            sched_barrier()

        _m1_decode_store_burst_smem(k_burst, tid4, kv_st_base, tok_in_sub, K_BPW)
        if not OVERLAP_V_LOAD:
            v_burst = _m1_load_kv_burst(
                v_seed_ptr, v_bs_ptr, v_sd_s0, v_bs_s0, p64, t64, h_kv64, h_meta_off, val_w,
                d_half, is_last_d, tid4, SPLIT_D, PAGE_TOK, V_WPB, V_BPW,
            )  # fmt: skip
        _m1_decode_store_burst_smem(v_burst, tid4, kv_st_base + V_SMEM_OFF, tok_in_sub, V_BPW)
        gl.barrier()

        tile_k_base = tile_idx * TILE_TOK
        rel_lo0 = k_lo0 - tile_k_base if HAS_WIN_LEFT else zero_i32
        rel_lo1 = k_lo1 - tile_k_base if HAS_WIN_LEFT else zero_i32
        rel_hi0 = k_hi0 - tile_k_base if HAS_WIN_RIGHT else zero_i32
        rel_hi1 = k_hi1 - tile_k_base if HAS_WIN_RIGHT else zero_i32

        for sub in gl.static_range(N_SUBTILES):
            qk0 = (zero_i32, zero_i32, zero_i32, zero_i32)
            qk1 = (zero_i32, zero_i32, zero_i32, zero_i32)
            qk2 = (zero_i32, zero_i32, zero_i32, zero_i32)
            qk3 = (zero_i32, zero_i32, zero_i32, zero_i32)
            for kp in gl.static_range(4):
                if kp == 0:
                    qa0, qa1, qa2, qa3 = q0_0, q0_1, q0_2, q0_3
                elif kp == 1:
                    qa0, qa1, qa2, qa3 = q1_0, q1_1, q1_2, q1_3
                elif kp == 2:
                    qa0, qa1, qa2, qa3 = q2_0, q2_1, q2_2, q2_3
                else:
                    qa0, qa1, qa2, qa3 = q3_0, q3_1, q3_2, q3_3
                qk0 = mma_m16n8k32_s8s8(
                    qa0, qa1, qa2, qa3,
                    lds_u32(k_ld_b0, sub * SUB_BYTES + kp * 1024 + 0),
                    lds_u32(k_ld_b1, sub * SUB_BYTES + kp * 1024 + 0),
                    qk0[0], qk0[1], qk0[2], qk0[3],
                )  # fmt: skip
                qk1 = mma_m16n8k32_s8s8(
                    qa0, qa1, qa2, qa3,
                    lds_u32(k_ld_b0, sub * SUB_BYTES + kp * 1024 + 256),
                    lds_u32(k_ld_b1, sub * SUB_BYTES + kp * 1024 + 256),
                    qk1[0], qk1[1], qk1[2], qk1[3],
                )  # fmt: skip
                qk2 = mma_m16n8k32_s8s8(
                    qa0, qa1, qa2, qa3,
                    lds_u32(k_ld_b0, sub * SUB_BYTES + kp * 1024 + 512),
                    lds_u32(k_ld_b1, sub * SUB_BYTES + kp * 1024 + 512),
                    qk2[0], qk2[1], qk2[2], qk2[3],
                )  # fmt: skip
                qk3 = mma_m16n8k32_s8s8(
                    qa0, qa1, qa2, qa3,
                    lds_u32(k_ld_b0, sub * SUB_BYTES + kp * 1024 + 768),
                    lds_u32(k_ld_b1, sub * SUB_BYTES + kp * 1024 + 768),
                    qk3[0], qk3[1], qk3[2], qk3[3],
                )  # fmt: skip
                sched_barrier()

            if SPLIT_D:
                # Exchange partial 128-dim QK sums in disjoint SMEM [16384..32767].
                st_qk = smem_addr + 16384 + d_half * 8192 + m_warp * 2048 + lane * 4
                rd_qk = smem_addr + 16384 + (1 - d_half) * 8192 + m_warp * 2048 + lane * 4
                _store_qk4_smem(st_qk, qk0, 0)
                _store_qk4_smem(st_qk, qk1, 512)
                _store_qk4_smem(st_qk, qk2, 1024)
                _store_qk4_smem(st_qk, qk3, 1536)
                gl.barrier()
                qk0 = _add_qk4_from_smem(qk0, rd_qk, 0)
                qk1 = _add_qk4_from_smem(qk1, rd_qk, 512)
                qk2 = _add_qk4_from_smem(qk2, rd_qk, 1024)
                qk3 = _add_qk4_from_smem(qk3, rd_qk, 1536)

            ks_rd = meta_addr + (KS_OFF + sub * 128) + tid4 * 8
            vb_rd = meta_addr + (VB_OFF + sub * 128) + tid4 * 8
            vs_rd = meta_addr + (VS_OFF + sub * 128) + tid4 * 8
            t_ev0 = sub * 32 + tid4 * 2

            s0 = _m1_scale_sg(
                qk0, q_scale0, q_scale1, ks_rd, vb_rd, t_ev0, rel_lo0, rel_hi0, rel_lo1, rel_hi1,
                0, HAS_WINDOW, HAS_WIN_LEFT, HAS_WIN_RIGHT,
            )  # fmt: skip
            s1 = _m1_scale_sg(
                qk1, q_scale0, q_scale1, ks_rd, vb_rd, t_ev0, rel_lo0, rel_hi0, rel_lo1, rel_hi1,
                1, HAS_WINDOW, HAS_WIN_LEFT, HAS_WIN_RIGHT,
            )  # fmt: skip
            s2 = _m1_scale_sg(
                qk2, q_scale0, q_scale1, ks_rd, vb_rd, t_ev0, rel_lo0, rel_hi0, rel_lo1, rel_hi1,
                2, HAS_WINDOW, HAS_WIN_LEFT, HAS_WIN_RIGHT,
            )  # fmt: skip
            s3 = _m1_scale_sg(
                qk3, q_scale0, q_scale1, ks_rd, vb_rd, t_ev0, rel_lo0, rel_hi0, rel_lo1, rel_hi1,
                3, HAS_WINDOW, HAS_WIN_LEFT, HAS_WIN_RIGHT,
            )  # fmt: skip
            if HAS_UNION_MASK:
                if MASK_WORDS == 4:
                    row0_bit = row0_bit_u
                    row1_bit = row1_bit_u
                    um_rd = meta_addr + (UM_OFF + sub * 128) + tid4 * 8
                else:
                    row0_bit = row_bits & 0xFFFF
                    row1_bit = row_bits >> 16
                    um_rd = meta_addr + (UM_OFF + sub * 64) + tid4 * 4
                s0 = _m1_mask_union_sg(s0, um_rd, row0_bit, row1_bit, 0, MASK_WORDS)
                s1 = _m1_mask_union_sg(s1, um_rd, row0_bit, row1_bit, 1, MASK_WORDS)
                s2 = _m1_mask_union_sg(s2, um_rd, row0_bit, row1_bit, 2, MASK_WORDS)
                s3 = _m1_mask_union_sg(s3, um_rd, row0_bit, row1_bit, 3, MASK_WORDS)

            vm_rd = meta_addr + (VM_OFF + sub * 128)
            v_tmax = gl.maximum(
                gl.maximum(lds_f32(vm_rd, 0), lds_f32(vm_rd, 32)),
                gl.maximum(lds_f32(vm_rd, 64), lds_f32(vm_rd, 96)),
            )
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
            ) = _softmax_pack_tile(s0, s1, s2, s3, running_max0, running_max1, vs_rd, v_tmax, 0)
            running_denom0, running_denom1 = _update_running_denom(
                running_denom0, running_denom1, old_w0, old_w1, sum0, sum1, cur_w0, cur_w1
            )
            pv_sc0 = cur_w0 * v_ts
            pv_sc1 = cur_w1 * v_ts
            sched_barrier()

            v_sub_base = smem_addr + V_SMEM_OFF + (d_half * 4096 if SPLIT_D else sub * SUB_BYTES)
            acc0, acc1, acc2, acc3 = _pv_update_128d(
                acc0, acc1, acc2, acc3, p_a0, p_a1, p_a2, p_a3, v_sub_base, gid, tid4, sel_pair,
                old_w0, old_w1, pv_sc0, pv_sc1, zero_i32,
            )  # fmt: skip
        gl.barrier()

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
    ) = _epilogue_coords(split_k, M_pad, BLOCK_M, HEAD_DIM, THREADS, SPLIT_D, True, layout)
    _store_direct_epilogue(
        out_rot_ptr, lse_ptr, out_row0, out_row1, lse_row0, lse_row1,
        acc0, acc1, acc2, acc3, running_max0, running_max1, running_denom0, running_denom1,
        d_half_e, tid4_e, d_off_a, SPLIT_D,
    )  # fmt: skip


__all__ = ["_trellis_prefill_m1_nvidia_kernel"]
