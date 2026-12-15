"""NVIDIA TMA warp-specialized ping-pong MODE 1 Trellis KV prefill kernel.

Uses Triton Gluon ``gl.warp_specialize`` with dynamic ``setmaxnreg`` reallocation and
``mbarrier`` ring synchronization to overlap INT32 Trellis KV decoding + 4x4 V-transpose
on producer warps directly against Tensor Core QK/PV MMAs and SFU softmax on consumer warps:
- ``HEAD_DIM == 128, BLOCK_M == 64``:  4 producer warps (72/80/88 regs by BPW)
  + 4 consumer warps (184/176/168 regs), 2-stage SMEM ring (34/36 KB, ``maxnreg=128`` -> 2 CTAs/SM).
- ``HEAD_DIM == 128, BLOCK_M == 128``: 4 producer warps (64/80/88 regs by BPW)
  + 8 consumer warps (216/208/200 regs), 3-stage SMEM ring (68 KB dense / 72 KB union <= 99 KB).
- ``HEAD_DIM == 256, BLOCK_M == 128``: 4 producer warps (88 regs; 72 for dual-sided windows)
  + 8 consumer warps (208/216 regs), 2-stage SMEM ring + hybrid Q staging (q_lo in regs,
  q_hi in 16 KB warp-private SMEM, 82-84 KB <= 99 KB; zero Split-D exchange or barriers).
- ``HEAD_DIM == 256, BLOCK_M == 64``:  8 producer warps (64 regs; 72 for union-mask)
  + 8 consumer warps (192/184 regs), 2-stage SMEM ring (84 KB <= 99 KB, Split-D).
"""

# Gluon JIT kernels use wide pointer signatures, and
# untyped Gluon tensor locals.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false, reportOptionalMemberAccess=false, reportUnboundVariable=false

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.hopper import mbarrier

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
    _m1_load_kv_burst,
    _m1_load_q_tile,
    _m1_load_v_burst,
    _m1_prefetch_tok_meta,
    _m1_pv_tile_64tok,
    _m1_qk_tile_64tok,
    _m1_softmax_pack_64tok,
    _m1_sparse_row_ptrs,
    _m1_store_stage_meta,
    _m1_union_row_bits,
)
from .isa import shared_address


@gluon.jit
def _m1_ws_produce_full_d256_tile(
    empty_bar,
    stage_ctx,
    warp_ctx,
    tbl,
    sp_win,
    h_kv64,
    h_meta_off,
    kv_ptrs,
    n_stages: gl.constexpr,
    page_tok: gl.constexpr,
    k_wpb: gl.constexpr,
    v_wpb: gl.constexpr,
    k_bpw: gl.constexpr,
    v_bpw: gl.constexpr,
    is_sparse_blk4: gl.constexpr,
    has_page_table: gl.constexpr,
    has_sparse_window: gl.constexpr,
    has_win_left: gl.constexpr,
    has_win_right: gl.constexpr,
    has_union_mask: gl.constexpr,
    mask_words: gl.constexpr,
):
    """4-warp full-D=256 producer tile: load scales once and overlap bursts against decodes."""
    it, tile_idx, slot, phase, stage_off, meta_addr = stage_ctx
    tok_w0, tok_w1, k_st0, v_st0, lane, tid4, g_lo, zero_i32, zero_u32 = warp_ctx
    one_i32 = zero_i32 + 1
    false_v = zero_i32 == 1
    true_v = zero_i32 == 0
    (
        _k_sc, _v_sc, k_bs_ptr, _v_bs,
        _k_scs, _v_scs, k_bs_s0, _v_bss,
    ) = kv_ptrs  # fmt: skip
    p0_pid, p0_tip, p0_val, p0_um = _m1_prefetch_tok_meta(
        tile_idx, tok_w0, tbl, sp_win, zero_u32, page_tok,
        is_sparse_blk4, has_page_table, has_sparse_window, has_win_left, has_win_right,
        has_union_mask, mask_words,
    )  # fmt: skip
    p0_p64, p0_t64, p0_ks, p0_vs, p0_kb0 = _m1_load_k_and_scales(
        p0_pid, p0_tip, p0_val, h_kv64, h_meta_off, kv_ptrs, zero_i32, false_v, tid4,
        True, page_tok, k_wpb, k_bpw,
    )  # fmt: skip
    p0_vb0 = _m1_load_v_burst(
        p0_p64, p0_t64, h_kv64, kv_ptrs, zero_i32, false_v, tid4,
        True, page_tok, v_wpb, v_bpw,
    )  # fmt: skip
    p0_kb1 = _m1_load_kv_burst(
        k_bs_ptr, k_bs_s0, p0_p64, p0_t64, h_kv64,
        one_i32, true_v, tid4, True, page_tok, k_wpb, k_bpw,
    )  # fmt: skip
    p1_pid, p1_tip, p1_val, p1_um = _m1_prefetch_tok_meta(
        tile_idx, tok_w1, tbl, sp_win, zero_u32, page_tok,
        is_sparse_blk4, has_page_table, has_sparse_window, has_win_left, has_win_right,
        has_union_mask, mask_words,
    )  # fmt: skip
    if it >= n_stages:
        mbarrier.wait(empty_bar.index(slot), phase ^ 1)
    _m1_store_stage_meta(
        tok_w0, p0_val, p0_um, p0_ks, p0_vs, zero_i32, lane, tid4, meta_addr,
        False, has_union_mask, mask_words,
    )  # fmt: skip
    _m1_decode_store_k_16b_smem(p0_kb0, tid4, k_st0 + stage_off, k_bpw, True)
    _m1_decode_transpose_store_v_smem(p0_vb0, tid4, g_lo, v_st0 + stage_off, v_bpw, True)
    p0_vb1 = _m1_load_v_burst(
        p0_p64, p0_t64, h_kv64, kv_ptrs, one_i32, true_v, tid4,
        True, page_tok, v_wpb, v_bpw,
    )  # fmt: skip
    _m1_decode_store_k_16b_smem(p0_kb1, tid4, k_st0 + stage_off + 8192, k_bpw, True)
    p1_p64, p1_t64, p1_ks, p1_vs, p1_kb0 = _m1_load_k_and_scales(
        p1_pid, p1_tip, p1_val, h_kv64, h_meta_off, kv_ptrs, zero_i32, false_v, tid4,
        True, page_tok, k_wpb, k_bpw,
    )  # fmt: skip
    _m1_decode_transpose_store_v_smem(p0_vb1, tid4, g_lo, v_st0 + stage_off + 8192, v_bpw, True)
    p1_vb0 = _m1_load_v_burst(
        p1_p64, p1_t64, h_kv64, kv_ptrs, zero_i32, false_v, tid4,
        True, page_tok, v_wpb, v_bpw,
    )  # fmt: skip
    _m1_store_stage_meta(
        tok_w1, p1_val, p1_um, p1_ks, p1_vs, zero_i32, lane, tid4, meta_addr,
        False, has_union_mask, mask_words,
    )  # fmt: skip
    _m1_decode_store_k_16b_smem(p1_kb0, tid4, k_st0 + stage_off + _M1_SUB_BYTES, k_bpw, True)
    p1_kb1 = _m1_load_kv_burst(
        k_bs_ptr, k_bs_s0, p1_p64, p1_t64, h_kv64,
        one_i32, true_v, tid4, True, page_tok, k_wpb, k_bpw,
    )  # fmt: skip
    _m1_decode_transpose_store_v_smem(
        p1_vb0, tid4, g_lo, v_st0 + stage_off + _M1_SUB_BYTES, v_bpw, True
    )
    p1_vb1 = _m1_load_v_burst(
        p1_p64, p1_t64, h_kv64, kv_ptrs, one_i32, true_v, tid4,
        True, page_tok, v_wpb, v_bpw,
    )  # fmt: skip
    _m1_decode_store_k_16b_smem(p1_kb1, tid4, k_st0 + stage_off + _M1_SUB_BYTES + 8192, k_bpw, True)
    _m1_decode_transpose_store_v_smem(
        p1_vb1, tid4, g_lo, v_st0 + stage_off + _M1_SUB_BYTES + 8192, v_bpw, True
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
    k_bs_ptr,
    v_bs_ptr,
    k_sc_s0,
    v_sc_s0,
    k_bs_s0,
    v_bs_s0,
    block_m: gl.constexpr,
    head_dim: gl.constexpr,
    page_tok: gl.constexpr,
    k_bpw: gl.constexpr,
    v_bpw: gl.constexpr,
    is_sparse_blk4: gl.constexpr,
    has_page_table: gl.constexpr,
    has_q_offsets: gl.constexpr,
    has_win_left: gl.constexpr,
    has_win_right: gl.constexpr,
    has_union_mask: gl.constexpr,
    sparse_group_q: gl.constexpr,
):
    """Producer partition: decode K/V + transpose V into ring SMEM slots for consumer warps."""
    is_d256: gl.constexpr = head_dim == 256
    full_d256: gl.constexpr = is_d256 and (block_m == 128)
    split_d: gl.constexpr = is_d256 and (block_m == 64)
    mask_words: gl.constexpr = 4 if sparse_group_q > 16 else 2
    has_sparse_window: gl.constexpr = (
        (not has_union_mask) and is_sparse_blk4 and (has_win_left or has_win_right)
    )
    prod_warps: gl.constexpr = 8 if split_d else 4
    prod_threads: gl.constexpr = prod_warps * 32
    n_stages: gl.constexpr = 2 if (is_d256 or (block_m == 64)) else 3
    v_smem_off: gl.constexpr = 16384 if is_d256 else 8192
    stage_bytes: gl.constexpr = 32768 if is_d256 else 16384
    meta_stage_bytes: gl.constexpr = 2048 if (split_d or has_union_mask) else 1024
    k_wpb: gl.constexpr = (k_bpw * head_dim) // 32
    v_wpb: gl.constexpr = (v_bpw * head_dim) // 32

    layout: gl.constexpr = gl.BlockedLayout([1], [32], [prod_warps], [0])
    tid_raw = gl.arange(0, prod_threads, layout).to(gl.int32)
    if has_union_mask or (is_d256 and (has_win_left or has_win_right)):
        # Anchor producer thread IDs to t_start (loaded after setmaxnreg) so LLVM/ptxas
        # never hoists derived indices across the 24-reg wait region and spills them.
        tid = tid_raw ^ gl.where(t_start < 0, 1, 0).to(gl.int32)
    else:
        tid = tid_raw
    warp_id, lane = tid >> 5, tid & 31
    gid, tid4 = lane >> 2, lane & 3
    g_lo, g_hi = gid & 3, gid >> 2
    zero_i32 = gl.zeros([prod_threads], gl.int32, layout)
    zero_u32 = zero_i32.to(gl.uint32)

    d_half = (warp_id >> 2) if split_d else zero_i32
    w_sub = (warp_id & 3) if split_d else warp_id
    is_last_d = d_half == 1

    sp_win = _compute_sparse_window_bounds(
        b, q_idx, q_offsets_ptr, q_offset_scalar, window_left, window_right,
        has_sparse_window, has_q_offsets, has_win_left, has_win_right,
    )  # fmt: skip
    tbl = (active_items, num_pool_pages, max_pages, pt_row, pt_sp, bt_row, um_row)
    kv_ptrs = (
        k_scale_ptr, v_scale_ptr, k_bs_ptr, v_bs_ptr,
        k_sc_s0, v_sc_s0, k_bs_s0, v_bs_s0,
    )  # fmt: skip

    kv_addr = shared_address(kv_smem)
    meta_base = shared_address(meta_smem)
    kv_st_base = kv_addr + ((d_half * 8192) if split_d else zero_i32)
    tok_w0, tok_w1 = w_sub * 8 + gid, w_sub * 8 + gid + 32
    k_st0, v_st0 = _m1_kv_smem_store_addrs(kv_st_base, w_sub, gid, g_lo, g_hi, tid4, v_smem_off)

    h_kv64 = h_kv.to(gl.int64)
    h_meta_off = h_kv64 * page_tok
    prefetch_both_passes: gl.constexpr = (
        (not split_d) and (not has_union_mask) and (not has_sparse_window)
    )
    warp_ctx = (tok_w0, tok_w1, k_st0, v_st0, lane, tid4, g_lo, zero_i32, zero_u32)

    n_tiles = t_end - t_start
    for it in range(n_tiles):
        tile_idx = t_start + it
        slot = (it & 1) if n_stages == 2 else (it % n_stages)
        phase = ((it >> 1) & 1) if n_stages == 2 else ((it // n_stages) & 1)
        stage_off = slot * stage_bytes
        meta_addr = meta_base + slot * meta_stage_bytes

        if full_d256:
            _m1_ws_produce_full_d256_tile(
                empty_bar, (it, tile_idx, slot, phase, stage_off, meta_addr), warp_ctx,
                tbl, sp_win, h_kv64, h_meta_off, kv_ptrs,
                n_stages, page_tok, k_wpb, v_wpb, k_bpw, v_bpw, is_sparse_blk4, has_page_table,
                has_sparse_window, has_win_left, has_win_right, has_union_mask, mask_words,
            )  # fmt: skip
        else:
            p0_pid, p0_tip, p0_val, p0_um = _m1_prefetch_tok_meta(
                tile_idx, tok_w0, tbl, sp_win, zero_u32, page_tok,
                is_sparse_blk4, has_page_table, has_sparse_window, has_win_left, has_win_right,
                has_union_mask, mask_words,
            )  # fmt: skip
            p1_pid, p1_tip, p1_val, p1_um = _m1_prefetch_tok_meta(
                tile_idx, tok_w1, tbl, sp_win, zero_u32, page_tok,
                is_sparse_blk4, has_page_table, has_sparse_window, has_win_left, has_win_right,
                has_union_mask, mask_words,
            )  # fmt: skip
            p0_p64, p0_t64, p0_ks, p0_vs, p0_kb = _m1_load_k_and_scales(
                p0_pid, p0_tip, p0_val, h_kv64, h_meta_off, kv_ptrs, d_half, is_last_d, tid4,
                split_d, page_tok, k_wpb, k_bpw,
            )  # fmt: skip
            p0_vb = _m1_load_v_burst(
                p0_p64, p0_t64, h_kv64, kv_ptrs, d_half, is_last_d, tid4,
                split_d, page_tok, v_wpb, v_bpw,
            )  # fmt: skip

            if prefetch_both_passes:
                # D=128 dense/windowed has enough producer reg headroom to prefetch Pass 1 too.
                p1_p64, p1_t64, p1_ks, p1_vs, p1_kb = _m1_load_k_and_scales(
                    p1_pid, p1_tip, p1_val, h_kv64, h_meta_off, kv_ptrs, d_half, is_last_d, tid4,
                    split_d, page_tok, k_wpb, k_bpw,
                )  # fmt: skip
                p1_vb = _m1_load_v_burst(
                    p1_p64, p1_t64, h_kv64, kv_ptrs, d_half, is_last_d, tid4,
                    split_d, page_tok, v_wpb, v_bpw,
                )  # fmt: skip
                if it >= n_stages:
                    mbarrier.wait(empty_bar.index(slot), phase ^ 1)
                _m1_store_stage_meta(
                    tok_w0, p0_val, p0_um, p0_ks, p0_vs, d_half, lane, tid4, meta_addr,
                    split_d, has_union_mask, mask_words,
                )  # fmt: skip
                _m1_decode_store_k_16b_smem(p0_kb, tid4, k_st0 + stage_off, k_bpw, split_d)
                _m1_decode_transpose_store_v_smem(
                    p0_vb, tid4, g_lo, v_st0 + stage_off, v_bpw, split_d
                )
            else:
                if it >= n_stages:
                    mbarrier.wait(empty_bar.index(slot), phase ^ 1)
                _m1_store_stage_meta(
                    tok_w0, p0_val, p0_um, p0_ks, p0_vs, d_half, lane, tid4, meta_addr,
                    split_d, has_union_mask, mask_words,
                )  # fmt: skip
                _m1_decode_store_k_16b_smem(p0_kb, tid4, k_st0 + stage_off, k_bpw, split_d)
                p1_p64, p1_t64, p1_ks, p1_vs, p1_kb = _m1_load_k_and_scales(
                    p1_pid, p1_tip, p1_val, h_kv64, h_meta_off, kv_ptrs, d_half, is_last_d, tid4,
                    split_d, page_tok, k_wpb, k_bpw,
                )  # fmt: skip
                _m1_decode_transpose_store_v_smem(
                    p0_vb, tid4, g_lo, v_st0 + stage_off, v_bpw, split_d
                )
                p1_vb = _m1_load_v_burst(
                    p1_p64, p1_t64, h_kv64, kv_ptrs, d_half, is_last_d, tid4,
                    split_d, page_tok, v_wpb, v_bpw,
                )  # fmt: skip

            _m1_store_stage_meta(
                tok_w1, p1_val, p1_um, p1_ks, p1_vs, d_half, lane, tid4, meta_addr,
                split_d, has_union_mask, mask_words,
            )  # fmt: skip
            _m1_decode_store_k_16b_smem(
                p1_kb, tid4, k_st0 + stage_off + _M1_SUB_BYTES, k_bpw, split_d
            )
            _m1_decode_transpose_store_v_smem(
                p1_vb, tid4, g_lo, v_st0 + stage_off + _M1_SUB_BYTES, v_bpw, split_d
            )

        mbarrier.arrive(full_bar.index(slot), count=1)


@gluon.jit
def _m1_ws_consumer(
    kv_smem,
    aux_smem,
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
    m_pad,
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
    block_m: gl.constexpr,
    head_dim: gl.constexpr,
    page_tok: gl.constexpr,
    gqa: gl.constexpr,
    pack_gqa: gl.constexpr,
    is_sparse_blk4: gl.constexpr,
    sparse_per_query: gl.constexpr,
    has_win_left: gl.constexpr,
    has_win_right: gl.constexpr,
    has_tail_len: gl.constexpr,
    has_union_mask: gl.constexpr,
    sparse_group_q: gl.constexpr,
):
    """4-warp (D=128 bm=64) or 8-warp consumer partition running QK + Softmax + PV."""
    is_d256: gl.constexpr = head_dim == 256
    full_d256: gl.constexpr = is_d256 and (block_m == 128)
    split_d: gl.constexpr = is_d256 and (block_m == 64)
    cons_warps: gl.constexpr = 4 if ((not is_d256) and (block_m == 64)) else 8
    cons_threads: gl.constexpr = cons_warps * 32
    mask_words: gl.constexpr = 4 if sparse_group_q > 16 else 2
    has_window: gl.constexpr = (not is_sparse_blk4) and (has_win_left or has_win_right)
    n_stages: gl.constexpr = 2 if (is_d256 or (block_m == 64)) else 3
    v_smem_off: gl.constexpr = 16384 if is_d256 else 8192
    stage_bytes: gl.constexpr = 32768 if is_d256 else 16384
    meta_stage_bytes: gl.constexpr = 2048 if (split_d or has_union_mask) else 1024
    chain_pv: gl.constexpr = split_d or (block_m == 64)

    layout: gl.constexpr = gl.BlockedLayout([1], [32], [cons_warps], [0])
    tid = gl.arange(0, cons_threads, layout).to(gl.int32)
    warp_id, lane = tid >> 5, tid & 31
    gid, tid4 = lane >> 2, lane & 3
    zero_i32 = gl.zeros([cons_threads], gl.int32, layout)
    zero_u32 = zero_i32.to(gl.uint32)
    zero_f32 = gl.zeros([cons_threads], gl.float32, layout)

    d_half = (warp_id >> 2) if split_d else zero_i32
    m_warp = (warp_id & 3) if split_d else warp_id
    row_in_blk0 = m_warp * 16 + gid
    q_row0 = m_block * block_m + row_in_blk0

    if t_start >= t_end:
        if not skip_cta:
            lse_base_e = (
                bh_eff.to(gl.int64) * split_k + split_id.to(gl.int64)
            ) * m_pad + q_row0.to(gl.int64)
            neg_inf_e = gl.full([cons_threads], -float("inf"), gl.float32, layout)
            lse_m_e = ((d_half == 0) & (tid4 == 0)) if split_d else (tid4 == 0)
            gl.store(lse_ptr + lse_base_e, neg_inf_e, mask=lse_m_e)
            gl.store(lse_ptr + lse_base_e + 8, neg_inf_e, mask=lse_m_e)
        return

    if has_window:
        _ai, _ts, _te, k_lo0, k_lo1, k_hi0, k_hi1 = _compute_tile_window_bounds(
            b, q_idx, m_block, split_id, q_row0, q_row0 + 8, zero_i32,
            num_pages_ptr, num_blocks_ptr, tail_len_ptr, nb_sb, nb_sq,
            seq_q, max_pages, max_blocks, tail_cap, window_left, window_right, split_k,
            gqa, pack_gqa, is_sparse_blk4, sparse_per_query,
            has_window, has_win_left, has_win_right, has_tail_len,
            block_m, _M1_TILE_TOK, _M1_TILE_BLKS4, page_tok,
        )  # fmt: skip
        k_lo0, k_lo1, k_hi0, k_hi1 = _m1_adjust_window_bounds(
            k_lo0, k_lo1, k_hi0, k_hi1, tid4, has_window, has_win_left, has_win_right
        )
    else:
        k_lo0, k_lo1, k_hi0, k_hi1 = zero_i32, zero_i32, zero_i32, zero_i32

    row_bits = _m1_union_row_bits(
        row_in_blk0, row_in_blk0 + 8, zero_u32, gqa, has_union_mask, sparse_group_q
    )
    q_scales, q_frags, q_ldm_addr = _m1_load_q_tile(
        q_int8_ptr, q_scale_ptr, shared_address(aux_smem), bh_eff, m_block, m_pad,
        m_warp, lane, gid, tid4, d_half, q_row0, zero_i32,
        block_m, head_dim, split_d, full_d256,
    )  # fmt: skip
    accs = ((zero_f32,) * 16, (zero_f32,) * 16, (zero_f32,) * 16, (zero_f32,) * 16)
    accs_hi = ((zero_f32,) * 16, (zero_f32,) * 16, (zero_f32,) * 16, (zero_f32,) * 16)
    neg_inf = gl.full([cons_threads], -float("inf"), gl.float32, layout)
    sm_state = (neg_inf, neg_inf, zero_f32, zero_f32)

    kv_addr = shared_address(kv_smem)
    meta_base = shared_address(meta_smem)
    k_ldm_base = _m1_k_ldm_base(kv_addr, d_half, lane, zero_i32, split_d)
    if split_d:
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
        slot = (it & 1) if n_stages == 2 else (it % n_stages)
        phase = ((it >> 1) & 1) if n_stages == 2 else ((it // n_stages) & 1)
        stage_off = slot * stage_bytes
        k_ldm_addr = k_ldm_base + stage_off
        meta_addr = meta_base + slot * meta_stage_bytes
        tile_k_base = tile_idx * _M1_TILE_TOK
        win = (
            k_lo0 - tile_k_base if has_win_left else zero_i32,
            k_hi0 - tile_k_base if has_win_right else zero_i32,
            k_lo1 - tile_k_base if has_win_left else zero_i32,
            k_hi1 - tile_k_base if has_win_right else zero_i32,
        )

        mbarrier.wait(full_bar.index(slot), phase)
        scores = _m1_qk_tile_64tok(
            q_frags, q_ldm_addr, q_scales, k_ldm_addr, meta_addr,
            (st_qk0, rd_qk0, st_qk1_base + stage_off, rd_qk1_base + stage_off),
            tid4, zero_i32, win, row_bits,
            full_d256, split_d, split_d,
            has_window, has_win_left, has_win_right, has_union_mask, mask_words,
        )  # fmt: skip
        p_frags, sm_state, pv_weights = _m1_softmax_pack_64tok(
            scores, sm_state, meta_addr, tid4, sel_p
        )
        softmax_done = sm_state[2].to(gl.int32, bitcast=True) ^ sm_state[3].to(
            gl.int32, bitcast=True
        )
        accs, accs_hi = _m1_pv_tile_64tok(
            accs, accs_hi, p_frags, k_ldm_addr, pv_weights, zero_i32,
            softmax_done, zero_mask, v_smem_off, chain_pv, full_d256,
        )  # fmt: skip
        mbarrier.arrive(empty_bar.index(slot), count=1)

    if not skip_cta:
        (
            _m_block_e, _warp_id_e, _lane_e, _gid_e, tid4_e, d_half_e, d_off_a,
            _split_base, out_row0, out_row1, lse_row0, lse_row1,
        ) = _epilogue_coords(
            split_k, m_pad, block_m, head_dim, cons_threads, split_d, True, layout,
            contiguous_d=True,
        )  # fmt: skip
        _store_direct_epilogue(
            out_rot_ptr, lse_ptr, out_row0, out_row1, lse_row0, lse_row1,
            accs[0], accs[1], accs[2], accs[3],
            sm_state[0], sm_state[1], sm_state[2], sm_state[3],
            d_half_e, tid4_e, d_off_a, split_d, contiguous_d=True,
            accs_hi=accs_hi, full_d256=full_d256,
        )  # fmt: skip


@gluon.jit(do_not_specialize=["split_k"])
def trellis_kv_prefill_m1_ws_nvidia_kernel(
    q_int8_ptr,
    q_scale_ptr,
    k_bs_ptr,
    k_scale_ptr,
    v_bs_ptr,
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
    """TMA warp-specialized MODE 1 prefill kernel (8w/12w D=128, 12w/16w D=256)."""
    _ = (union_cnt_ptr, n_union_groups, n_warps, is_fallback_m0, fallback_m_pad)
    is_d256: gl.constexpr = head_dim == 256
    full_d256: gl.constexpr = is_d256 and (block_m == 128)
    split_d: gl.constexpr = is_d256 and (block_m == 64)
    mask_words: gl.constexpr = 4 if sparse_group_q > 16 else 2
    has_window: gl.constexpr = (not is_sparse_blk4) and (has_win_left or has_win_right)
    dual_window: gl.constexpr = has_window and has_win_left and has_win_right
    m_blocks_per_q: gl.constexpr = (gqa + block_m - 1) // block_m
    stage_bytes: gl.constexpr = 32768 if is_d256 else 16384
    meta_stage_bytes: gl.constexpr = 2048 if (split_d or has_union_mask) else 1024
    n_stages: gl.constexpr = 2 if (is_d256 or (block_m == 64)) else 3
    prod_warps: gl.constexpr = 8 if split_d else 4
    prod_regs: gl.constexpr = (
        (72 if dual_window else 88)
        if full_d256
        else (
            (72 if has_union_mask else 64)
            if split_d
            else (
                88
                if (k_bpw == 5 or v_bpw == 5)
                else (80 if (k_bpw == 6 or v_bpw == 6) else (72 if block_m == 64 else 64))
            )
        )
    )
    kv_alloc_stages: gl.constexpr = 2 if n_stages == 2 else 4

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

    zero_s = gl.zeros((), gl.int32)
    eff_max_pages = _resolve_eff_max_pages(
        num_pages_ptr, b, max_pages, is_sparse_blk4, has_frozen_page_cap
    )
    if has_union_mask:
        nb_off_u = (
            b.to(gl.int64) * nb_sb
            + (h_kv.to(gl.int64) * nb_sh if sparse_per_head else 0)
            + q_idx.to(gl.int64) * nb_sq
        )
        raw_nb_u = gl.load(num_blocks_ptr + nb_off_u).to(gl.int32)
        skip_cta = raw_nb_u < 0
        active_items = gl.maximum(0, gl.minimum(raw_nb_u, max_blocks))
        active_items = gl.where(eff_max_pages > 0, active_items, 0)
        total_tiles_u = (active_items + _M1_TILE_BLKS4 - 1) // _M1_TILE_BLKS4
        tiles_per_split_u = (total_tiles_u + split_k - 1) // split_k
        t_start = split_id * tiles_per_split_u
        t_end = gl.where(skip_cta, t_start, gl.minimum(t_start + tiles_per_split_u, total_tiles_u))
    else:
        skip_cta = zero_s != 0
        active_items, t_start, t_end, _k0, _k1, _k2, _k3 = _compute_tile_window_bounds(
            b, q_idx, m_block, split_id, zero_s, zero_s, zero_s,
            num_pages_ptr, num_blocks_ptr, tail_len_ptr, nb_sb, nb_sq,
            seq_q, eff_max_pages, max_blocks, tail_cap, window_left, window_right, split_k,
            gqa, pack_gqa, is_sparse_blk4, sparse_per_query,
            has_window, has_win_left, has_win_right, has_tail_len,
            block_m, _M1_TILE_TOK, _M1_TILE_BLKS4, page_tok,
        )  # fmt: skip

    pt_row, bt_row, um_row = _m1_sparse_row_ptrs(
        page_table_ptr, blk_table_ptr, union_mask_ptr, b, h_kv, q_idx,
        pt_sb, bt_s0, bt_s1, bt_sq,
        is_sparse_blk4, sparse_per_head, sparse_per_query, has_union_mask, mask_words,
    )  # fmt: skip

    kv_smem = gl.allocate_shared_memory(
        gl.uint32, [kv_alloc_stages * (stage_bytes // 4)], _ID_SHARED
    )
    aux_smem = gl.allocate_shared_memory(gl.uint32, [4096 if is_d256 else 4], _ID_SHARED)
    meta_smem = gl.allocate_shared_memory(
        gl.uint32, [kv_alloc_stages * (meta_stage_bytes // 4)], _ID_SHARED
    )
    full_bar = gl.allocate_shared_memory(gl.int64, [n_stages, 1], mbarrier.MBarrierLayout())
    empty_bar = gl.allocate_shared_memory(gl.int64, [n_stages, 1], mbarrier.MBarrierLayout())
    for s in gl.static_range(n_stages):
        mbarrier.init(full_bar.index(s), count=1)
        mbarrier.init(empty_bar.index(s), count=1)

    gl.warp_specialize(
        [
            (
                _m1_ws_consumer,
                (
                    kv_smem, aux_smem, meta_smem, full_bar, empty_bar,
                    q_int8_ptr, q_scale_ptr, num_pages_ptr, num_blocks_ptr, tail_len_ptr,
                    out_rot_ptr, lse_ptr, nb_sb, nb_sq, seq_q, m_pad, max_pages, max_blocks,
                    tail_cap, window_left, window_right, split_k, b, q_idx, m_block, bh_eff,
                    split_id, t_start, t_end, skip_cta,
                    block_m, head_dim, page_tok, gqa, pack_gqa,
                    is_sparse_blk4, sparse_per_query, has_win_left, has_win_right, has_tail_len,
                    has_union_mask, sparse_group_q,
                ),
            ),
            (
                _m1_ws_producer,
                (
                    kv_smem, meta_smem, full_bar, empty_bar,
                    t_start, t_end, active_items, num_pool_pages, eff_max_pages,
                    pt_row, pt_sp, bt_row, um_row, b, q_idx, h_kv,
                    q_offsets_ptr, q_offset_scalar, window_left, window_right,
                    k_scale_ptr, v_scale_ptr, k_bs_ptr, v_bs_ptr,
                    k_sc_s0, v_sc_s0, k_bs_s0, v_bs_s0,
                    block_m, head_dim, page_tok, k_bpw, v_bpw, is_sparse_blk4, has_page_table,
                    has_q_offsets, has_win_left, has_win_right, has_union_mask, sparse_group_q,
                ),
            ),
        ],
        worker_num_warps=[prod_warps],
        worker_num_regs=[prod_regs],
    )  # fmt: skip

    for s in gl.static_range(n_stages):
        mbarrier.invalidate(full_bar.index(s))
        mbarrier.invalidate(empty_bar.index(s))


__all__ = ["trellis_kv_prefill_m1_ws_nvidia_kernel"]
