"""NVIDIA SM80+ Gluon MODE 1 (cooperative prefill / MTP) Trellis KV attention kernel."""

# Gluon JIT kernels use wide pointer signatures, and
# untyped Gluon tensor locals.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false, reportOptionalMemberAccess=false, reportUnboundVariable=false

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from ...kernels._window_bounds import (
    _ID_SHARED,
    _compute_sparse_window_bounds,
    _resolve_eff_max_pages,
)
from ._attention_helpers import (
    _compute_tile_window_bounds,
    _epilogue_coords,
    _store_direct_epilogue,
)
from ._prefill_helpers import (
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
from .isa import sched_barrier, shared_address


@gluon.jit(do_not_specialize=["split_k"])
def trellis_kv_prefill_m1_nvidia_kernel(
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
    is_sparse_blk4: gl.constexpr,
    sparse_per_head: gl.constexpr,
    sparse_per_query: gl.constexpr,
    has_q_offsets: gl.constexpr,
    has_win_left: gl.constexpr,
    has_win_right: gl.constexpr,
    has_tail_len: gl.constexpr,
    block_m: gl.constexpr,
    n_warps: gl.constexpr,
    head_dim: gl.constexpr,
    page_tok: gl.constexpr,
    k_bpw: gl.constexpr,
    v_bpw: gl.constexpr,
    has_union_mask: gl.constexpr = False,
    sparse_group_q: gl.constexpr = 1,
    is_fallback_m0: gl.constexpr = False,
    fallback_m_pad: gl.constexpr = 1,
    has_frozen_page_cap: gl.constexpr = False,
):
    """MODE 1 cooperative 64-token kernel with producer V-transpose, ``ldmatrix.x4``, fused PV."""
    _ = (union_cnt_ptr, n_union_groups, is_fallback_m0, fallback_m_pad)
    is_d256: gl.constexpr = head_dim == 256
    full_d256: gl.constexpr = is_d256 and (block_m == 128)
    split_d: gl.constexpr = is_d256 and (block_m == 64)
    mask_words: gl.constexpr = 4 if sparse_group_q > 16 else 2
    has_window: gl.constexpr = (not is_sparse_blk4) and (has_win_left or has_win_right)
    has_sparse_window: gl.constexpr = (
        (not has_union_mask) and is_sparse_blk4 and (has_win_left or has_win_right)
    )
    m_blocks_per_q: gl.constexpr = (gqa + block_m - 1) // block_m
    threads: gl.constexpr = n_warps * 32
    n_stage_passes: gl.constexpr = 1 if ((not is_d256) and (n_warps == 8)) else 2
    k_wpb: gl.constexpr = (k_bpw * head_dim) // 32
    v_wpb: gl.constexpr = (v_bpw * head_dim) // 32
    v_smem_off: gl.constexpr = 16384 if is_d256 else 8192
    qk_exch_off: gl.constexpr = 32768
    meta_smem_off: gl.constexpr = 49152 if is_d256 else 16384

    m_block = gl.program_id(0)
    bh_eff = gl.program_id(1)
    split_id = gl.program_id(2)
    b = bh_eff // num_eff_heads
    h_eff = bh_eff % num_eff_heads
    h_kv = h_eff if pack_gqa else (h_eff // gqa)
    q_idx = (
        (m_block if m_blocks_per_q == 1 else (m_block // m_blocks_per_q))
        if (is_sparse_blk4 and sparse_per_query)
        else 0
    )

    if has_union_mask:
        nb_off_u = (
            b.to(gl.int64) * nb_sb
            + (h_kv.to(gl.int64) * nb_sh if sparse_per_head else 0)
            + q_idx.to(gl.int64) * nb_sq
        )
        raw_nb_u = gl.load(num_blocks_ptr + nb_off_u).to(gl.int32)
        if raw_nb_u < 0:
            return

    layout: gl.constexpr = gl.BlockedLayout([1], [32], [n_warps], [0])
    tid = gl.arange(0, threads, layout).to(gl.int32)
    warp_id, lane = tid >> 5, tid & 31
    gid, tid4 = lane >> 2, lane & 3
    g_lo, g_hi = gid & 3, gid >> 2
    zero_i32 = gl.zeros([threads], gl.int32, layout)
    zero_u32 = zero_i32.to(gl.uint32)
    zero_f32 = gl.zeros([threads], gl.float32, layout)

    d_half_st = (warp_id >> 2) if is_d256 else zero_i32
    w_sub_st = (warp_id & 3) if is_d256 else warp_id
    d_half = d_half_st if split_d else zero_i32
    m_warp = w_sub_st if split_d else warp_id
    row_in_blk0 = m_warp * 16 + gid
    q_row0 = m_block * block_m + row_in_blk0

    eff_max_pages = _resolve_eff_max_pages(
        num_pages_ptr, b, max_pages, is_sparse_blk4, has_frozen_page_cap
    )
    if has_union_mask:
        active_items = gl.maximum(0, gl.minimum(raw_nb_u, max_blocks))
        active_items = gl.where(eff_max_pages > 0, active_items, 0)
        total_tiles_u = (active_items + _M1_TILE_BLKS4 - 1) // _M1_TILE_BLKS4
        tiles_per_split_u = (total_tiles_u + split_k - 1) // split_k
        t_start = split_id * tiles_per_split_u
        t_end = gl.minimum(t_start + tiles_per_split_u, total_tiles_u)
        k_lo0, k_lo1, k_hi0, k_hi1 = zero_i32, zero_i32, zero_i32, zero_i32
    else:
        active_items, t_start, t_end, k_lo0, k_lo1, k_hi0, k_hi1 = _compute_tile_window_bounds(
            b, q_idx, m_block, split_id, q_row0, q_row0 + 8, zero_i32,
            num_pages_ptr, num_blocks_ptr, tail_len_ptr, nb_sb, nb_sq,
            seq_q, eff_max_pages, max_blocks, tail_cap, window_left, window_right, split_k,
            gqa, pack_gqa, is_sparse_blk4, sparse_per_query,
            has_window, has_win_left, has_win_right, has_tail_len,
            block_m, _M1_TILE_TOK, _M1_TILE_BLKS4, page_tok,
        )  # fmt: skip
        k_lo0, k_lo1, k_hi0, k_hi1 = _m1_adjust_window_bounds(
            k_lo0, k_lo1, k_hi0, k_hi1, tid4, has_window, has_win_left, has_win_right
        )

    if t_start >= t_end:
        lse_base_e = (bh_eff.to(gl.int64) * split_k + split_id.to(gl.int64)) * m_pad + q_row0.to(
            gl.int64
        )
        neg_inf_e = gl.full([threads], -float("inf"), gl.float32, layout)
        lse_m_e = ((d_half == 0) & (tid4 == 0)) if split_d else (tid4 == 0)
        gl.store(lse_ptr + lse_base_e, neg_inf_e, mask=lse_m_e)
        gl.store(lse_ptr + lse_base_e + 8, neg_inf_e, mask=lse_m_e)
        return

    sp_win = _compute_sparse_window_bounds(
        b, q_idx, q_offsets_ptr, q_offset_scalar, window_left, window_right,
        has_sparse_window, has_q_offsets, has_win_left, has_win_right,
    )  # fmt: skip
    row_bits = _m1_union_row_bits(
        row_in_blk0, row_in_blk0 + 8, zero_u32, gqa, has_union_mask, sparse_group_q
    )

    # SMEM layout (uniform 64-token tiles across all MODE 1 tiers):
    # - D=128 (4w bm=64 & 8w bm=128): 32 KB (8 KB K + 8 KB transposed V + meta/union/sink).
    # - D=256 bm=64 Split-D: 64 KB (16 KB K + 16 KB V + 16 KB QK exch + meta/union/sink).
    # - D=256 bm=128 full-D: 66 KB (16 KB K + 16 KB V + 32 KB full warp-private Q + 2 KB meta),
    #   freeing 16 Q regs/thread to stay spill-free even on non-pow2 GQA and union-mask prefetch.
    q_all_smem: gl.constexpr = full_d256
    smem = gl.allocate_shared_memory(gl.uint32, [16384 if is_d256 else 8192], _ID_SHARED)
    smem_addr = shared_address(smem)
    if q_all_smem:
        meta_smem = gl.allocate_shared_memory(gl.uint32, [512], _ID_SHARED)
        meta_addr = shared_address(meta_smem)
    else:
        meta_addr = smem_addr + meta_smem_off

    q_scales, q_frags, q_ldm_addr = _m1_load_q_tile(
        q_int8_ptr, q_scale_ptr, smem_addr + qk_exch_off, bh_eff, m_block, m_pad,
        m_warp, lane, gid, tid4, d_half, q_row0, zero_i32,
        block_m, head_dim, split_d, full_d256, q_all_smem,
    )  # fmt: skip
    accs = ((zero_f32,) * 16, (zero_f32,) * 16, (zero_f32,) * 16, (zero_f32,) * 16)
    accs_hi = ((zero_f32,) * 16, (zero_f32,) * 16, (zero_f32,) * 16, (zero_f32,) * 16)
    neg_inf = gl.full([threads], -float("inf"), gl.float32, layout)
    sm_state = (neg_inf, neg_inf, zero_f32, zero_f32)

    pt_row, bt_row, um_row = _m1_sparse_row_ptrs(
        page_table_ptr, blk_table_ptr, union_mask_ptr, b, h_kv, q_idx,
        pt_sb, bt_s0, bt_s1, bt_sq,
        is_sparse_blk4, sparse_per_head, sparse_per_query, has_union_mask, mask_words,
    )  # fmt: skip
    tbl = (active_items, num_pool_pages, eff_max_pages, pt_row, pt_sp, bt_row, um_row)
    kv_ptrs = (
        k_scale_ptr, v_scale_ptr, k_bs_ptr, v_bs_ptr,
        k_sc_s0, v_sc_s0, k_bs_s0, v_bs_s0,
    )  # fmt: skip
    k_ldm_addr = _m1_k_ldm_base(smem_addr, d_half, lane, zero_i32, split_d)
    if n_stage_passes == 1:
        w_sub, tok_w_base = warp_id & 3, warp_id * 8 + gid
        kv_st_base = smem_addr + (warp_id >> 2) * _M1_SUB_BYTES
    else:
        w_sub, tok_w_base = w_sub_st, w_sub_st * 8 + gid
        kv_st_base = smem_addr + ((d_half_st * 8192) if is_d256 else zero_i32)
    k_st, v_st = _m1_kv_smem_store_addrs(kv_st_base, w_sub, gid, g_lo, g_hi, tid4, v_smem_off)

    overlap_v_load: gl.constexpr = ((k_bpw <= 4) and (v_bpw <= 4)) or is_d256
    prefetch_next: gl.constexpr = (
        ((k_bpw <= 5) and (v_bpw <= 5)) if is_d256 else ((k_bpw <= 4) and (v_bpw <= 4))
    )
    if prefetch_next:
        if t_start < t_end:
            cur_pid, cur_tip, cur_val, cur_um = _m1_prefetch_tok_meta(
                t_start, tok_w_base, tbl, sp_win, zero_u32, page_tok,
                is_sparse_blk4, has_page_table, has_sparse_window, has_win_left, has_win_right,
                has_union_mask, mask_words,
            )  # fmt: skip
            cur_ks, cur_vs, cur_kb, cur_vb = _m1_prefetch_kv_payload(
                cur_pid, cur_tip, cur_val, h_kv, kv_ptrs, d_half_st, tid4,
                page_tok, k_wpb, v_wpb, k_bpw, v_bpw, is_d256,
            )  # fmt: skip
        else:
            cur_val, cur_um = zero_i32 != 0, zero_u32
            cur_ks, cur_vs = zero_f32, zero_f32
            cur_kb = _zero_burst_le4(zero_u32, k_bpw, is_d256)
            cur_vb = _zero_burst_le4(zero_u32, v_bpw, is_d256)

    for tile_idx in range(t_start, t_end):
        if prefetch_next:
            g_lo_s = (lane >> 2) & 3
            _m1_store_stage_meta(
                tok_w_base, cur_val, cur_um, cur_ks, cur_vs, d_half_st, lane, tid4,
                meta_addr, is_d256, has_union_mask, mask_words,
            )  # fmt: skip
            if n_stage_passes == 1:
                _m1_decode_store_k_16b_smem(
                    _unpack_burst_le4(cur_kb, k_bpw, is_d256), tid4, k_st, k_bpw, is_d256
                )
                _m1_decode_transpose_store_v_smem(
                    _unpack_burst_le4(cur_vb, v_bpw, is_d256), tid4, g_lo_s, v_st, v_bpw, is_d256
                )
            else:
                # 4-step pipelined 2-pass Stage 1 keeps cur_vb & p1_vb disjoint (-5 regs).
                p1_pid, p1_tip, p1_val, p1_um = _m1_prefetch_tok_meta(
                    tile_idx, tok_w_base + 32, tbl, sp_win, zero_u32, page_tok,
                    is_sparse_blk4, has_page_table, has_sparse_window, has_win_left, has_win_right,
                    has_union_mask, mask_words,
                )  # fmt: skip
                _m1_decode_store_k_16b_smem(
                    _unpack_burst_le4(cur_kb, k_bpw, is_d256), tid4, k_st, k_bpw, is_d256
                )
                is_last_d_s = d_half_st == 1
                h_kv64_s = h_kv.to(gl.int64)
                h_meta_s = h_kv64_s * page_tok
                p1_p64, p1_t64, p1_ks, p1_vs, p1_kb = _m1_load_k_and_scales(
                    p1_pid, p1_tip, p1_val, h_kv64_s, h_meta_s, kv_ptrs, d_half_st, is_last_d_s,
                    tid4, is_d256, page_tok, k_wpb, k_bpw,
                )  # fmt: skip
                _m1_decode_transpose_store_v_smem(
                    _unpack_burst_le4(cur_vb, v_bpw, is_d256), tid4, g_lo_s, v_st, v_bpw, is_d256
                )
                p1_vb = _m1_load_v_burst(
                    p1_p64, p1_t64, h_kv64_s, kv_ptrs, d_half_st, is_last_d_s,
                    tid4, is_d256, page_tok, v_wpb, v_bpw,
                )  # fmt: skip
                _m1_store_stage_meta(
                    tok_w_base + 32, p1_val, p1_um, p1_ks, p1_vs, d_half_st, lane, tid4,
                    meta_addr, is_d256, has_union_mask, mask_words,
                )  # fmt: skip
                _m1_decode_store_k_16b_smem(p1_kb, tid4, k_st + _M1_SUB_BYTES, k_bpw, is_d256)
                _m1_decode_transpose_store_v_smem(
                    p1_vb, tid4, g_lo_s, v_st + _M1_SUB_BYTES, v_bpw, is_d256
                )
        elif n_stage_passes == 1:
            _m1_stage_8tok_pass(
                tile_idx, tok_w_base, tbl, sp_win, h_kv, kv_ptrs, d_half_st, lane, tid4,
                meta_addr, k_st, v_st, zero_u32, page_tok, k_wpb, v_wpb, k_bpw, v_bpw,
                is_d256, is_sparse_blk4, has_page_table, has_sparse_window,
                has_win_left, has_win_right, has_union_mask, mask_words, overlap_v_load,
            )  # fmt: skip
        else:
            # Runtime 2-pass loop bounds live regs so bm=64 4w and D=256 stay zero-spill.
            for pass_i in range(2):
                p_off = pass_i * _M1_SUB_BYTES
                _m1_stage_8tok_pass(
                    tile_idx, tok_w_base + pass_i * 32, tbl, sp_win, h_kv, kv_ptrs,
                    d_half_st, lane, tid4, meta_addr, k_st + p_off, v_st + p_off, zero_u32,
                    page_tok, k_wpb, v_wpb, k_bpw, v_bpw, is_d256, is_sparse_blk4, has_page_table,
                    has_sparse_window, has_win_left, has_win_right, has_union_mask, mask_words,
                    overlap_v_load,
                )  # fmt: skip
        gl.barrier()

        tile_k_base = tile_idx * _M1_TILE_TOK
        win = (
            k_lo0 - tile_k_base if has_win_left else zero_i32,
            k_hi0 - tile_k_base if has_win_right else zero_i32,
            k_lo1 - tile_k_base if has_win_left else zero_i32,
            k_hi1 - tile_k_base if has_win_right else zero_i32,
        )
        if split_d:
            st_qk0 = smem_addr + qk_exch_off + d_half * 8192 + m_warp * 2048 + lane * 4
            rd_qk0 = smem_addr + qk_exch_off + (1 - d_half) * 8192 + m_warp * 2048 + lane * 4
            qk_exch = (st_qk0, rd_qk0, st_qk0 - qk_exch_off, rd_qk0 - qk_exch_off)
        else:
            qk_exch = (zero_i32, zero_i32, zero_i32, zero_i32)

        scores = _m1_qk_tile_64tok(
            q_frags, q_ldm_addr, q_scales, k_ldm_addr, meta_addr, qk_exch, tid4, zero_i32,
            win, row_bits, full_d256, split_d, is_d256,
            has_window, has_win_left, has_win_right, has_union_mask, mask_words, q_all_smem,
        )  # fmt: skip

        # Runtime-zero data-dependency mask keeps Hop 1 out of QK, Hop 2 out of Softmax,
        # and orders each PV kpair's LDSM after the prior kpair's acc update (zero spills).
        zero_mask = gl.where(split_k < 0, 1, 0).to(gl.int32)
        if prefetch_next:
            next_tile = gl.minimum(tile_idx + 1, t_end - 1) ^ (
                scores[7][3].to(gl.int32, bitcast=True) & zero_mask
            )
            next_pid, next_tip, cur_val, cur_um = _m1_prefetch_tok_meta(
                next_tile, tok_w_base, tbl, sp_win, zero_u32, page_tok,
                is_sparse_blk4, has_page_table, has_sparse_window, has_win_left, has_win_right,
                has_union_mask, mask_words,
            )  # fmt: skip

        sel_p = gl.where((tid4 & 1) == 0, 0x5410, 0x3276).to(gl.uint32)
        p_frags, sm_state, pv_weights = _m1_softmax_pack_64tok(
            scores, sm_state, meta_addr, tid4, sel_p
        )
        sched_barrier()

        softmax_done = sm_state[2].to(gl.int32, bitcast=True) ^ sm_state[3].to(
            gl.int32, bitcast=True
        )
        if prefetch_next:
            next_pid_pv = next_pid ^ (softmax_done & zero_mask)
            cur_ks, cur_vs, cur_kb, cur_vb = _m1_prefetch_kv_payload(
                next_pid_pv, next_tip, cur_val, h_kv, kv_ptrs, d_half_st, tid4,
                page_tok, k_wpb, v_wpb, k_bpw, v_bpw, is_d256,
            )  # fmt: skip

        accs, accs_hi = _m1_pv_tile_64tok(
            accs, accs_hi, p_frags, k_ldm_addr, pv_weights, zero_i32,
            softmax_done, zero_mask, v_smem_off, split_d or (block_m == 64), full_d256,
        )  # fmt: skip
        gl.barrier()

    if q_all_smem:
        # Keep smem and meta_smem live across the loop so Triton allocates disjoint offsets.
        gl.inline_asm("", ("r", "r"), [smem, meta_smem], (), is_pure=False)

    (
        _m_block_e, _warp_id_e, _lane_e, _gid_e, tid4_e, d_half_e, d_off_a,
        _split_base, out_row0, out_row1, lse_row0, lse_row1,
    ) = _epilogue_coords(
        split_k, m_pad, block_m, head_dim, threads, split_d, True, layout, contiguous_d=True
    )  # fmt: skip
    _store_direct_epilogue(
        out_rot_ptr, lse_ptr, out_row0, out_row1, lse_row0, lse_row1,
        accs[0], accs[1], accs[2], accs[3],
        sm_state[0], sm_state[1], sm_state[2], sm_state[3],
        d_half_e, tid4_e, d_off_a, split_d, contiguous_d=True,
        accs_hi=accs_hi, full_d256=full_d256,
    )  # fmt: skip


__all__ = ["trellis_kv_prefill_m1_nvidia_kernel"]
