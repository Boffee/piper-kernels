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
    _store_direct_epilogue,
)
from .isa import sched_barrier, shared_address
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
    _m1_load_q_tile,
    _m1_load_v_burst,
    _m1_prefetch_kv_payload,
    _m1_prefetch_tok_meta,
    _m1_pv_tile_64tok,
    _m1_qk_tile_64tok,
    _m1_softmax_pack_64tok,
    _m1_sparse_row_ptrs,
    _m1_stage_8tok_pass,
    _m1_store_stage_meta,
    _m1_union_row_bits,
    _unpack_burst_le4,
    _zero_burst_le4,
)


@gluon.jit(do_not_specialize=["split_k"])
def _trellis_prefill_m1_nvidia_kernel(
    q_int8_ptr,  # [B, H_eff, M_pad, D] int8
    q_scale_ptr,  # [B, H_eff, M_pad] fp32 (pre-scaled by sm_scale * LOG2E)
    k_bs_ptr,  # [num_pool_pages, Hkv, PAGE_TOK, K_WPB] uint32
    k_scale_ptr,  # [num_pool_pages, Hkv, PAGE_TOK] fp32
    v_bs_ptr,  # [num_pool_pages, Hkv, PAGE_TOK, V_WPB] uint32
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
    NUM_WARPS: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    PAGE_TOK: gl.constexpr,
    K_BPW: gl.constexpr,
    V_BPW: gl.constexpr,
    HAS_UNION_MASK: gl.constexpr = False,
    SPARSE_GROUP_Q: gl.constexpr = 1,
    IS_FALLBACK_M0: gl.constexpr = False,
    FALLBACK_M_PAD: gl.constexpr = 1,
    HAS_FROZEN_PAGE_CAP: gl.constexpr = False,
):
    """MODE 1 cooperative 64-token kernel with producer V-transpose, ``ldmatrix.x4``, fused PV."""
    _ = (union_cnt_ptr, n_union_groups, IS_FALLBACK_M0, FALLBACK_M_PAD)
    IS_D256: gl.constexpr = HEAD_DIM == 256
    FULL_D256: gl.constexpr = IS_D256 and (BLOCK_M == 128)
    SPLIT_D: gl.constexpr = IS_D256 and (BLOCK_M == 64)
    MASK_WORDS: gl.constexpr = 4 if SPARSE_GROUP_Q > 16 else 2
    HAS_WINDOW: gl.constexpr = (not IS_SPARSE_BLK4) and (HAS_WIN_LEFT or HAS_WIN_RIGHT)
    HAS_SPARSE_WINDOW: gl.constexpr = (
        (not HAS_UNION_MASK) and IS_SPARSE_BLK4 and (HAS_WIN_LEFT or HAS_WIN_RIGHT)
    )
    M_BLOCKS_PER_Q: gl.constexpr = (GQA + BLOCK_M - 1) // BLOCK_M
    THREADS: gl.constexpr = NUM_WARPS * 32
    N_STAGE_PASSES: gl.constexpr = 1 if ((not IS_D256) and (NUM_WARPS == 8)) else 2
    K_WPB: gl.constexpr = (K_BPW * HEAD_DIM) // 32
    V_WPB: gl.constexpr = (V_BPW * HEAD_DIM) // 32
    V_SMEM_OFF: gl.constexpr = 16384 if IS_D256 else 8192
    QK_EXCH_OFF: gl.constexpr = 32768
    META_SMEM_OFF: gl.constexpr = 49152 if IS_D256 else 16384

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
    warp_id, lane = tid >> 5, tid & 31
    gid, tid4 = lane >> 2, lane & 3
    g_lo, g_hi = gid & 3, gid >> 2
    zero_i32 = gl.zeros([THREADS], gl.int32, layout)
    zero_u32 = zero_i32.to(gl.uint32)
    zero_f32 = gl.zeros([THREADS], gl.float32, layout)

    d_half_st = (warp_id >> 2) if IS_D256 else zero_i32
    w_sub_st = (warp_id & 3) if IS_D256 else warp_id
    d_half = d_half_st if SPLIT_D else zero_i32
    m_warp = w_sub_st if SPLIT_D else warp_id
    row_in_blk0 = m_warp * 16 + gid
    q_row0 = m_block * BLOCK_M + row_in_blk0

    if HAS_UNION_MASK:
        active_items = gl.maximum(0, gl.minimum(raw_nb_u, max_blocks))
        total_tiles_u = (active_items + _M1_TILE_BLKS4 - 1) // _M1_TILE_BLKS4
        tiles_per_split_u = (total_tiles_u + split_k - 1) // split_k
        t_start = split_id * tiles_per_split_u
        t_end = gl.minimum(t_start + tiles_per_split_u, total_tiles_u)
        k_lo0, k_lo1, k_hi0, k_hi1 = zero_i32, zero_i32, zero_i32, zero_i32
    else:
        active_items, t_start, t_end, k_lo0, k_lo1, k_hi0, k_hi1 = _compute_tile_window_bounds(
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

    sp_win = _compute_sparse_window_bounds(
        b, q_idx, q_offsets_ptr, q_offset_scalar, window_left, window_right,
        HAS_SPARSE_WINDOW, HAS_Q_OFFSETS, HAS_WIN_LEFT, HAS_WIN_RIGHT,
    )  # fmt: skip
    row_bits = _m1_union_row_bits(
        row_in_blk0, row_in_blk0 + 8, zero_u32, GQA, HAS_UNION_MASK, SPARSE_GROUP_Q
    )

    # SMEM layout (uniform 64-token tiles across all MODE 1 tiers):
    # - D=128 (4w bm=64 & 8w bm=128): 32 KB (8 KB K + 8 KB transposed V + meta/union/sink).
    # - D=256 bm=64 Split-D: 64 KB (16 KB K + 16 KB V + 16 KB QK exch + meta/union/sink).
    # - D=256 bm=128 full-D: 66 KB (16 KB K + 16 KB V + 32 KB full warp-private Q + 2 KB meta),
    #   freeing 16 Q regs/thread to stay spill-free even on non-pow2 GQA and union-mask prefetch.
    Q_ALL_SMEM: gl.constexpr = FULL_D256
    smem = gl.allocate_shared_memory(gl.uint32, [16384 if IS_D256 else 8192], _ID_SHARED)
    smem_addr = shared_address(smem)
    if Q_ALL_SMEM:
        meta_smem = gl.allocate_shared_memory(gl.uint32, [512], _ID_SHARED)
        meta_addr = shared_address(meta_smem)
    else:
        meta_addr = smem_addr + META_SMEM_OFF

    q_scales, q_frags, q_ldm_addr = _m1_load_q_tile(
        q_int8_ptr, q_scale_ptr, smem_addr + QK_EXCH_OFF, bh_eff, m_block, M_pad,
        m_warp, lane, gid, tid4, d_half, q_row0, zero_i32,
        BLOCK_M, HEAD_DIM, SPLIT_D, FULL_D256, Q_ALL_SMEM,
    )  # fmt: skip
    accs = ((zero_f32,) * 16, (zero_f32,) * 16, (zero_f32,) * 16, (zero_f32,) * 16)
    accs_hi = ((zero_f32,) * 16, (zero_f32,) * 16, (zero_f32,) * 16, (zero_f32,) * 16)
    neg_inf = gl.full([THREADS], -float("inf"), gl.float32, layout)
    sm_state = (neg_inf, neg_inf, zero_f32, zero_f32)

    pt_row, bt_row, um_row = _m1_sparse_row_ptrs(
        page_table_ptr, blk_table_ptr, union_mask_ptr, b, h_kv, q_idx,
        pt_sb, bt_s0, bt_s1, bt_sq,
        IS_SPARSE_BLK4, SPARSE_PER_HEAD, SPARSE_PER_QUERY, HAS_UNION_MASK, MASK_WORDS,
    )  # fmt: skip
    eff_max_pages = (
        gl.maximum(0, gl.minimum(gl.load(num_pages_ptr + b).to(gl.int32), max_pages))
        if (IS_SPARSE_BLK4 and HAS_FROZEN_PAGE_CAP)
        else max_pages
    )
    tbl = (active_items, num_pool_pages, eff_max_pages, pt_row, pt_sp, bt_row, um_row)
    kv_ptrs = (
        k_scale_ptr, v_scale_ptr, k_bs_ptr, v_bs_ptr,
        k_sc_s0, v_sc_s0, k_bs_s0, v_bs_s0,
    )  # fmt: skip
    k_ldm_addr = _m1_k_ldm_base(smem_addr, d_half, lane, zero_i32, SPLIT_D)
    if N_STAGE_PASSES == 1:
        w_sub, tok_w_base = warp_id & 3, warp_id * 8 + gid
        kv_st_base = smem_addr + (warp_id >> 2) * _M1_SUB_BYTES
    else:
        w_sub, tok_w_base = w_sub_st, w_sub_st * 8 + gid
        kv_st_base = smem_addr + ((d_half_st * 8192) if IS_D256 else zero_i32)
    k_st, v_st = _m1_kv_smem_store_addrs(kv_st_base, w_sub, gid, g_lo, g_hi, tid4, V_SMEM_OFF)

    OVERLAP_V_LOAD: gl.constexpr = ((K_BPW <= 4) and (V_BPW <= 4)) or IS_D256
    PREFETCH_NEXT: gl.constexpr = (
        ((K_BPW <= 5) and (V_BPW <= 5)) if IS_D256 else ((K_BPW <= 4) and (V_BPW <= 4))
    )
    if PREFETCH_NEXT:
        if t_start < t_end:
            cur_pid, cur_tip, cur_val, cur_um = _m1_prefetch_tok_meta(
                t_start, tok_w_base, tbl, sp_win, zero_u32, PAGE_TOK,
                IS_SPARSE_BLK4, HAS_PAGE_TABLE, HAS_SPARSE_WINDOW, HAS_WIN_LEFT, HAS_WIN_RIGHT,
                HAS_UNION_MASK, MASK_WORDS,
            )  # fmt: skip
            cur_ks, cur_vs, cur_kb, cur_vb = _m1_prefetch_kv_payload(
                cur_pid, cur_tip, cur_val, h_kv, kv_ptrs, d_half_st, tid4,
                PAGE_TOK, K_WPB, V_WPB, K_BPW, V_BPW, IS_D256,
            )  # fmt: skip
        else:
            cur_val, cur_um = zero_i32 != 0, zero_u32
            cur_ks, cur_vs = zero_f32, zero_f32
            cur_kb = _zero_burst_le4(zero_u32, K_BPW, IS_D256)
            cur_vb = _zero_burst_le4(zero_u32, V_BPW, IS_D256)

    for tile_idx in range(t_start, t_end):
        if PREFETCH_NEXT:
            g_lo_s = (lane >> 2) & 3
            _m1_store_stage_meta(
                tok_w_base, cur_val, cur_um, cur_ks, cur_vs, d_half_st, lane, tid4,
                meta_addr, IS_D256, HAS_UNION_MASK, MASK_WORDS,
            )  # fmt: skip
            if N_STAGE_PASSES == 1:
                _m1_decode_store_k_16b_smem(
                    _unpack_burst_le4(cur_kb, K_BPW, IS_D256), tid4, k_st, K_BPW, IS_D256
                )
                _m1_decode_transpose_store_v_smem(
                    _unpack_burst_le4(cur_vb, V_BPW, IS_D256), tid4, g_lo_s, v_st, V_BPW, IS_D256
                )
            else:
                # 4-step pipelined 2-pass Stage 1 keeps cur_vb & p1_vb disjoint (-5 regs).
                p1_pid, p1_tip, p1_val, p1_um = _m1_prefetch_tok_meta(
                    tile_idx, tok_w_base + 32, tbl, sp_win, zero_u32, PAGE_TOK,
                    IS_SPARSE_BLK4, HAS_PAGE_TABLE, HAS_SPARSE_WINDOW, HAS_WIN_LEFT, HAS_WIN_RIGHT,
                    HAS_UNION_MASK, MASK_WORDS,
                )  # fmt: skip
                _m1_decode_store_k_16b_smem(
                    _unpack_burst_le4(cur_kb, K_BPW, IS_D256), tid4, k_st, K_BPW, IS_D256
                )
                is_last_d_s = d_half_st == 1
                h_kv64_s = h_kv.to(gl.int64)
                h_meta_s = h_kv64_s * PAGE_TOK
                p1_p64, p1_t64, p1_ks, p1_vs, p1_kb = _m1_load_k_and_scales(
                    p1_pid, p1_tip, p1_val, h_kv64_s, h_meta_s, kv_ptrs, d_half_st, is_last_d_s,
                    tid4, IS_D256, PAGE_TOK, K_WPB, K_BPW,
                )  # fmt: skip
                _m1_decode_transpose_store_v_smem(
                    _unpack_burst_le4(cur_vb, V_BPW, IS_D256), tid4, g_lo_s, v_st, V_BPW, IS_D256
                )
                p1_vb = _m1_load_v_burst(
                    p1_p64, p1_t64, h_kv64_s, kv_ptrs, d_half_st, is_last_d_s,
                    tid4, IS_D256, PAGE_TOK, V_WPB, V_BPW,
                )  # fmt: skip
                _m1_store_stage_meta(
                    tok_w_base + 32, p1_val, p1_um, p1_ks, p1_vs, d_half_st, lane, tid4,
                    meta_addr, IS_D256, HAS_UNION_MASK, MASK_WORDS,
                )  # fmt: skip
                _m1_decode_store_k_16b_smem(p1_kb, tid4, k_st + _M1_SUB_BYTES, K_BPW, IS_D256)
                _m1_decode_transpose_store_v_smem(
                    p1_vb, tid4, g_lo_s, v_st + _M1_SUB_BYTES, V_BPW, IS_D256
                )
        elif N_STAGE_PASSES == 1:
            _m1_stage_8tok_pass(
                tile_idx, tok_w_base, tbl, sp_win, h_kv, kv_ptrs, d_half_st, lane, tid4,
                meta_addr, k_st, v_st, zero_u32, PAGE_TOK, K_WPB, V_WPB, K_BPW, V_BPW,
                IS_D256, IS_SPARSE_BLK4, HAS_PAGE_TABLE, HAS_SPARSE_WINDOW,
                HAS_WIN_LEFT, HAS_WIN_RIGHT, HAS_UNION_MASK, MASK_WORDS, OVERLAP_V_LOAD,
            )  # fmt: skip
        else:
            # Runtime 2-pass loop bounds live regs so bm=64 4w and D=256 stay zero-spill.
            for pass_i in range(2):
                p_off = pass_i * _M1_SUB_BYTES
                _m1_stage_8tok_pass(
                    tile_idx, tok_w_base + pass_i * 32, tbl, sp_win, h_kv, kv_ptrs,
                    d_half_st, lane, tid4, meta_addr, k_st + p_off, v_st + p_off, zero_u32,
                    PAGE_TOK, K_WPB, V_WPB, K_BPW, V_BPW, IS_D256, IS_SPARSE_BLK4, HAS_PAGE_TABLE,
                    HAS_SPARSE_WINDOW, HAS_WIN_LEFT, HAS_WIN_RIGHT, HAS_UNION_MASK, MASK_WORDS,
                    OVERLAP_V_LOAD,
                )  # fmt: skip
        gl.barrier()

        tile_k_base = tile_idx * _M1_TILE_TOK
        win = (
            k_lo0 - tile_k_base if HAS_WIN_LEFT else zero_i32,
            k_hi0 - tile_k_base if HAS_WIN_RIGHT else zero_i32,
            k_lo1 - tile_k_base if HAS_WIN_LEFT else zero_i32,
            k_hi1 - tile_k_base if HAS_WIN_RIGHT else zero_i32,
        )
        if SPLIT_D:
            st_qk0 = smem_addr + QK_EXCH_OFF + d_half * 8192 + m_warp * 2048 + lane * 4
            rd_qk0 = smem_addr + QK_EXCH_OFF + (1 - d_half) * 8192 + m_warp * 2048 + lane * 4
            qk_exch = (st_qk0, rd_qk0, st_qk0 - QK_EXCH_OFF, rd_qk0 - QK_EXCH_OFF)
        else:
            qk_exch = (zero_i32, zero_i32, zero_i32, zero_i32)

        scores = _m1_qk_tile_64tok(
            q_frags, q_ldm_addr, q_scales, k_ldm_addr, meta_addr, qk_exch, tid4, zero_i32,
            win, row_bits, FULL_D256, SPLIT_D, IS_D256,
            HAS_WINDOW, HAS_WIN_LEFT, HAS_WIN_RIGHT, HAS_UNION_MASK, MASK_WORDS, Q_ALL_SMEM,
        )  # fmt: skip

        # Runtime-zero data-dependency mask keeps Hop 1 out of QK, Hop 2 out of Softmax,
        # and orders each PV kpair's LDSM after the prior kpair's acc update (zero spills).
        zero_mask = gl.where(split_k < 0, 1, 0).to(gl.int32)
        if PREFETCH_NEXT:
            next_tile = gl.minimum(tile_idx + 1, t_end - 1) ^ (
                scores[7][3].to(gl.int32, bitcast=True) & zero_mask
            )
            next_pid, next_tip, cur_val, cur_um = _m1_prefetch_tok_meta(
                next_tile, tok_w_base, tbl, sp_win, zero_u32, PAGE_TOK,
                IS_SPARSE_BLK4, HAS_PAGE_TABLE, HAS_SPARSE_WINDOW, HAS_WIN_LEFT, HAS_WIN_RIGHT,
                HAS_UNION_MASK, MASK_WORDS,
            )  # fmt: skip

        sel_p = gl.where((tid4 & 1) == 0, 0x5410, 0x3276).to(gl.uint32)
        p_frags, sm_state, pv_weights = _m1_softmax_pack_64tok(
            scores, sm_state, meta_addr, tid4, sel_p
        )
        sched_barrier()

        softmax_done = sm_state[2].to(gl.int32, bitcast=True) ^ sm_state[3].to(
            gl.int32, bitcast=True
        )
        if PREFETCH_NEXT:
            next_pid_pv = next_pid ^ (softmax_done & zero_mask)
            cur_ks, cur_vs, cur_kb, cur_vb = _m1_prefetch_kv_payload(
                next_pid_pv, next_tip, cur_val, h_kv, kv_ptrs, d_half_st, tid4,
                PAGE_TOK, K_WPB, V_WPB, K_BPW, V_BPW, IS_D256,
            )  # fmt: skip

        accs, accs_hi = _m1_pv_tile_64tok(
            accs, accs_hi, p_frags, k_ldm_addr, pv_weights, zero_i32,
            softmax_done, zero_mask, V_SMEM_OFF, SPLIT_D or (BLOCK_M == 64), FULL_D256,
        )  # fmt: skip
        gl.barrier()

    if Q_ALL_SMEM:
        # Keep smem and meta_smem live across the loop so Triton allocates disjoint offsets.
        gl.inline_asm("", ("r", "r"), [smem, meta_smem], (), is_pure=False)

    (
        _m_block_e, _warp_id_e, _lane_e, _gid_e, tid4_e, d_half_e, d_off_a,
        _split_base, out_row0, out_row1, lse_row0, lse_row1,
    ) = _epilogue_coords(
        split_k, M_pad, BLOCK_M, HEAD_DIM, THREADS, SPLIT_D, True, layout, CONTIGUOUS_D=True
    )  # fmt: skip
    _store_direct_epilogue(
        out_rot_ptr, lse_ptr, out_row0, out_row1, lse_row0, lse_row1,
        accs[0], accs[1], accs[2], accs[3],
        sm_state[0], sm_state[1], sm_state[2], sm_state[3],
        d_half_e, tid4_e, d_off_a, SPLIT_D, CONTIGUOUS_D=True,
        accs_hi=accs_hi, FULL_D256=FULL_D256,
    )  # fmt: skip


__all__ = ["_trellis_prefill_m1_nvidia_kernel"]
