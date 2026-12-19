"""NVIDIA SM80+ Gluon MODE 0 (decode / low-M) Trellis KV attention kernel."""

# Gluon JIT kernels use wide pointer signatures, and
# untyped Gluon tensor locals.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false, reportOptionalMemberAccess=false, reportUnboundVariable=false

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from piper_kernels._triton.primitives import (
    gdc_launch_dependents,
    gdc_wait,
)

from ...kernels._window_bounds import (
    _ID_SHARED,
    _compute_sparse_window_bounds,
    _resolve_eff_max_pages,
)
from ._attention_helpers import (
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
    k_sc_s0,
    v_sc_s0,
    h_meta_off,
    tile_tok: gl.constexpr,
    tile_blks: gl.constexpr,
    page_tok: gl.constexpr,
    blks_per_page: gl.constexpr,
    is_sparse: gl.constexpr,
    has_page_table: gl.constexpr,
    has_sparse_window: gl.constexpr = False,
    has_win_left: gl.constexpr = False,
    has_win_right: gl.constexpr = False,
    block_tokens: gl.constexpr = 1,
):
    """Coalesced 32-lane metadata load: stores KS/VS/VB in SMEM and keeps ``(pid_32, tip_32)``."""
    pid_32, tip_32, val_32 = _resolve_tok8(
        tile_idx, tok_lane, active_items, num_pool_pages, max_pages, pt_row, pt_sp, bt_row,
        sp_blk_lo, sp_rem_lo, sp_blk_hi, sp_rem_hi,
        tile_tok, tile_blks, page_tok, blks_per_page, is_sparse, has_page_table,
        has_sparse_window, has_win_left, has_win_right, block_tokens,
    )  # fmt: skip
    p64 = pid_32.to(gl.int64)
    meta_off = (h_meta_off + tip_32).to(gl.int64)
    ks_32 = gl.load(k_scale_ptr + p64 * k_sc_s0 + meta_off, mask=val_32, other=0.0)
    vs_32 = gl.load(v_scale_ptr + p64 * v_sc_s0 + meta_off, mask=val_32, other=0.0)
    vb_32 = gl.where(val_32, 0.0, -float("inf"))
    v_wmax = warp_max_f32(vs_32)

    st_m = meta_smem + lane * 4
    sts_u32(st_m, ks_32.to(gl.uint32, bitcast=True), 0)
    sts_u32(st_m, vs_32.to(gl.uint32, bitcast=True), 128)
    sts_u32(st_m, vb_32.to(gl.uint32, bitcast=True), 256)
    warp_sync()

    return pid_32.to(gl.uint32), tip_32.to(gl.uint32), v_wmax


@gluon.jit
def _m0_load_burst_sg(
    pid_32,
    tip_32,
    sg: gl.constexpr,
    gid,
    tid4,
    bs_ptr,
    bs_s0,
    h_bs_off,
    d_off,
    is_last_d,
    split_d: gl.constexpr,
    wpb: gl.constexpr,
    bpw: gl.constexpr,
):
    """Gather token address for subgroup ``sg`` via warp shuffle and issue vectorized load."""
    src_lane = sg * 8 + gid
    pid = shfl_idx_u32(pid_32, src_lane).to(gl.int32).to(gl.int64)
    tip = shfl_idx_u32(tip_32, src_lane).to(gl.int32)
    tok_off = (h_bs_off + tip * wpb + d_off).to(gl.int64)
    bs_half = bs_ptr + pid * bs_s0 + tok_off
    return load_128d_quad_burst(bs_half, tid4, is_last_d, split_d, bpw)


@gluon.jit
def _m0_qk_from_burst(
    burst,
    q_base_ptr,
    tid4,
    zero_i32,
    head_dim: gl.constexpr,
    k_bpw: gl.constexpr,
    split_d: gl.constexpr,
):
    """Compute raw INT32 QK MMA for one 8-token burst, streaming 2 KB Q chunks from L1."""
    qk = (zero_i32, zero_i32, zero_i32, zero_i32)
    for kp in gl.static_range(4):
        qa0, qa1, qa2, qa3 = _load_q_chunk(q_base_ptr, kp, head_dim)
        kb0, kb1 = decode_kpair_from_128d(burst, tid4, kp, k_bpw, split_d)
        qk = mma_m16n8k32_s8s8(qa0, qa1, qa2, qa3, kb0, kb1, qk[0], qk[1], qk[2], qk[3])
        sched_barrier()
    return qk


@gluon.jit
def _m0_get_q_scale(
    q_scale_ptr,
    q_scale0,
    q_scale1,
    m_pad,
    gid,
    block_m: gl.constexpr,
    stream_q_scale: gl.constexpr,
    is_fallback_m0: gl.constexpr = False,
    sparse_group_q: gl.constexpr = 1,
    fallback_m_pad: gl.constexpr = 1,
    gqa: gl.constexpr = 1,
):
    """Return ``(qs0, qs1)``, streaming L1-hot ``q_scale`` in windowed >=5 bpw to save 2 regs."""
    if stream_q_scale:
        m_blk = ctaid_i32(0).to(gl.int64)
        m_row_base = (
            ((m_blk // sparse_group_q) * fallback_m_pad + (m_blk % sparse_group_q) * gqa)
            if is_fallback_m0
            else (m_blk * block_m)
        )
        q_sc_row = ctaid_i32(1).to(gl.int64) * m_pad + m_row_base + gid.to(gl.int64)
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
    has_window: gl.constexpr,
    has_win_left: gl.constexpr,
    has_win_right: gl.constexpr,
):
    """Load subgroup ``sg`` K-scale/valid-bias from SMEM and scale+mask its QK fragment."""
    ks_e, ks_o = lds_v2_f32(ks_rd, sg * 32)
    vb_e, vb_o = lds_v2_f32(ks_rd, 256 + sg * 32)
    return _scale_mask_qk4(
        qk, qs0, qs1, ks_e, ks_o, vb_e, vb_o, t_abs0 + sg * 8,
        k_lo0, k_hi0, k_lo1, k_hi1, has_window, has_win_left, has_win_right,
    )  # fmt: skip


@gluon.jit
def _m0_decode_store_v_sg(
    v_burst,
    warp_v_smem,
    gid,
    tid4,
    sg: gl.constexpr,
    v_bpw: gl.constexpr,
    split_d: gl.constexpr,
):
    """Decode all 4 kpairs (128 dims) of one 8-token V burst and store swizzled into SMEM."""
    sg_off: gl.constexpr = sg * 256
    for kp in gl.static_range(4):
        vb_0, vb_1 = decode_kpair_from_128d(v_burst, tid4, kp, v_bpw, split_d)
        _store_swizzled_tok8(warp_v_smem, gid, tid4, vb_0, vb_1, kp * 1024 + sg_off)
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
def _merge_store_row_half(
    smem_addr,
    acc0,
    acc1,
    acc2,
    acc3,
    sc,
    out_rot_ptr,
    out_tile_base,
    warp_id,
    lane,
    gid,
    d_off_a,
    head_dim: gl.constexpr,
    n_warps: gl.constexpr,
    row_half: gl.constexpr,
    m_limit,
):
    """Merge ``NUM_WARPS`` warps' scaled [8, 128] row half in SMEM (4 KB/warp) to ``out_rot``."""
    off: gl.constexpr = row_half * 2
    row_base: gl.constexpr = row_half * 8
    rows_per_warp: gl.constexpr = 8 // n_warps
    accs = (acc0, acc1, acc2, acc3)
    for kp in gl.static_range(4):
        a = accs[kp]
        st_r = smem_addr + (warp_id * 1024 + gid * 128 + kp * 32 + d_off_a) * 4
        sts_v2_f32(st_r, a[off] * sc, a[off + 1] * sc, 0)
        sts_v2_f32(st_r, a[off + 4] * sc, a[off + 5] * sc, 16)
        sts_v2_f32(st_r, a[off + 8] * sc, a[off + 9] * sc, 64)
        sts_v2_f32(st_r, a[off + 12] * sc, a[off + 13] * sc, 80)
    gl.barrier()
    for r_loc in gl.static_range(rows_per_warp):
        r_smem = warp_id * rows_per_warp + r_loc
        r = row_base + r_smem
        for kp in gl.static_range(4):
            rd = smem_addr + (r_smem * 128 + kp * 32 + lane) * 4
            val = lds_f32(rd, 0)
            for w in gl.static_range(1, n_warps):
                val = val + lds_f32(rd, w * 4096)
            gl.store(
                out_rot_ptr
                + out_tile_base
                + r.to(gl.int64) * head_dim
                + kp * 32
                + lane.to(gl.int64),
                val,
                mask=r < m_limit,
            )


@gluon.jit
def trellis_kv_decode_m0_nvidia_kernel(  # noqa: C901 - multi-mode Gluon decode kernel
    q_int8_ptr,  # [B, H_eff, M_pad, D] int8
    q_scale_ptr,  # [B, H_eff, M_pad] fp32 (pre-scaled by sm_scale * LOG2E)
    k_bs_ptr,  # [num_pool_pages, Hkv, PAGE_TOK, K_WPB] uint32
    k_scale_ptr,  # [num_pool_pages, Hkv, PAGE_TOK] fp32
    v_bs_ptr,  # [num_pool_pages, Hkv, PAGE_TOK, V_WPB] uint32
    v_scale_ptr,  # [num_pool_pages, Hkv, PAGE_TOK] fp32
    page_table_ptr,  # [B, max_pages] int32 (dummy when not HAS_PAGE_TABLE)
    num_pages_ptr,  # [B] int32
    blk_table_ptr,  # [B, (Q,) (Hkv,) max_blocks] int32 (dummy when not is_sparse)
    num_blocks_ptr,  # [B, Q_or_1] int32 (dummy when not is_sparse or not has_num_blocks)
    tail_len_ptr,  # [B] int32 (dummy when not HAS_TAIL_LEN)
    q_offsets_ptr,  # [B] int32 (dummy when not HAS_Q_OFFSETS)
    union_mask_ptr,  # [B, (Hkv,) n_groups, u_cap, 2] int32 (unused in MODE 0)
    union_cnt_ptr,  # [B, (Hkv,) n_groups] int32 (dummy when not IS_FALLBACK_M0)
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
    n_warps: gl.constexpr,
    head_dim: gl.constexpr,
    page_tok: gl.constexpr,
    k_bpw: gl.constexpr,
    v_bpw: gl.constexpr,
    block_tokens: gl.constexpr = 1,
    has_num_blocks: gl.constexpr = True,
    has_union_mask: gl.constexpr = False,
    sparse_group_q: gl.constexpr = 1,
    is_fallback_m0: gl.constexpr = False,
    fallback_m_pad: gl.constexpr = 1,
    pdl_wait: gl.constexpr = False,
    pdl_launch_dependents: gl.constexpr = False,
    has_frozen_page_cap: gl.constexpr = False,
):
    """MODE 0 decode kernel: Split-N (D=128) and Split-D (D=256) with 8 KB SMEM footprint."""
    _ = (union_mask_ptr, nb_sh, has_union_mask)
    split_d: gl.constexpr = head_dim == 256
    has_window: gl.constexpr = (not is_sparse) and (has_win_left or has_win_right)
    has_sparse_window: gl.constexpr = is_sparse and (has_win_left or has_win_right)
    m_blocks_per_q: gl.constexpr = (gqa + block_m - 1) // block_m
    threads: gl.constexpr = n_warps * 32
    tile_tok: gl.constexpr = 32 if split_d else (n_warps * 32)
    tile_blks: gl.constexpr = tile_tok // block_tokens
    k_wpb: gl.constexpr = (k_bpw * head_dim) // 32
    v_wpb: gl.constexpr = (v_bpw * head_dim) // 32
    blks_per_page: gl.constexpr = page_tok // block_tokens

    m_block = gl.program_id(0)
    bh_eff = gl.program_id(1)
    split_id = gl.program_id(2)

    b = bh_eff // num_eff_heads
    h_eff = bh_eff % num_eff_heads
    h_kv = h_eff if pack_gqa else (h_eff // gqa)

    if is_fallback_m0:
        grp_fb = m_block // sparse_group_q
        q_loc_fb = m_block % sparse_group_q
        uc_off = (bh_eff if sparse_per_head else b).to(gl.int64) * n_union_groups + grp_fb.to(
            gl.int64
        )
        if gl.load(union_cnt_ptr + uc_off).to(gl.int32) >= 0:
            return

    q_idx = (
        (m_block if (is_fallback_m0 or m_blocks_per_q == 1) else (m_block // m_blocks_per_q))
        if (is_sparse and sparse_per_query)
        else 0
    )

    layout: gl.constexpr = gl.BlockedLayout([1], [32], [n_warps], [0])
    tid = gl.arange(0, threads, layout).to(gl.int32)
    warp_id = tid >> 5
    lane = tid & 31
    gid = lane >> 2
    tid4 = lane & 3

    zero_i32 = gl.zeros([threads], gl.int32, layout)
    zero_f32 = gl.zeros([threads], gl.float32, layout)

    d_half = warp_id if split_d else zero_i32
    is_last_d = d_half == 1

    m_row_base = (
        (grp_fb * fallback_m_pad + q_loc_fb * gqa) if is_fallback_m0 else (m_block * block_m)
    )
    q_row0 = m_row_base + gid
    q_row1 = q_row0 + 8

    eff_max_pages = _resolve_eff_max_pages(
        num_pages_ptr, b, max_pages, is_sparse, has_frozen_page_cap
    )
    active_items, t_start, t_end, k_lo0, k_lo1, k_hi0, k_hi1 = _compute_tile_window_bounds(
        b, q_idx, m_block, split_id, q_row0, q_row1, zero_i32,
        num_pages_ptr, num_blocks_ptr, tail_len_ptr, nb_sb, nb_sq,
        seq_q, eff_max_pages, max_blocks, tail_cap, window_left, window_right, split_k,
        gqa, pack_gqa, is_sparse, sparse_per_query,
        has_window, has_win_left, has_win_right, has_tail_len,
        block_m, tile_tok, tile_blks, page_tok, has_num_blocks,
    )  # fmt: skip
    bh_row0 = bh_eff.to(gl.int64) * m_pad + q_row0.to(gl.int64)
    # In windowed MODE 0 at >= 5 bpw, stream L1-hot q_scale; also recompute CTA-uniform sparse
    # window bounds inside the meta step for >=5 bpw or Split-D to stay <= 168 regs on SM120.
    stream_q_scale: gl.constexpr = (has_window or has_sparse_window) and (
        (k_bpw >= 5) or (v_bpw >= 5)
    )
    stream_sparse_win: gl.constexpr = has_sparse_window and (stream_q_scale or split_d)
    sp_blk_lo, sp_rem_lo, sp_blk_hi, sp_rem_hi = _compute_sparse_window_bounds(
        b, q_idx, q_offsets_ptr, q_offset_scalar, window_left, window_right,
        has_sparse_window and (not stream_sparse_win), has_q_offsets, has_win_left, has_win_right,
        block_tokens,
    )  # fmt: skip
    gdc_wait(pdl_wait)
    gdc_launch_dependents(pdl_launch_dependents)
    if t_start >= t_end:
        compact_per_q_e: gl.constexpr = (not is_fallback_m0) and is_sparse and sparse_per_query
        compact_multi_blk_e: gl.constexpr = compact_per_q_e and (m_blocks_per_q > 1)
        out_m_step_e: gl.constexpr = gqa if compact_per_q_e else block_m
        m_out_stride_e = m_pad if is_fallback_m0 else ((gqa * seq_q) if pack_gqa else seq_q)
        if is_fallback_m0:
            m_row_e = m_row_base
            m_lim_e = gqa
        elif compact_multi_blk_e:
            sub_e = m_block % m_blocks_per_q
            m_row_e = (m_block // m_blocks_per_q) * gqa + sub_e * block_m
            m_lim_e = gqa - sub_e * block_m
        elif compact_per_q_e:
            m_row_e = m_block * out_m_step_e
            m_lim_e = gqa
        else:
            m_row_e = m_block * out_m_step_e
            m_lim_e = m_out_stride_e - m_block * block_m
        lse_base_e = (
            (bh_eff.to(gl.int64) * split_k + split_id.to(gl.int64)) * m_out_stride_e
            + m_row_e.to(gl.int64)
            + gid.to(gl.int64)
        )
        neg_inf_e = gl.full([threads], -float("inf"), gl.float32, layout)
        is_w0_t0 = (warp_id == 0) & (tid4 == 0)
        gl.store(lse_ptr + lse_base_e, neg_inf_e, mask=is_w0_t0 & (gid < m_lim_e))
        gl.store(lse_ptr + lse_base_e + 8, neg_inf_e, mask=is_w0_t0 & ((gid + 8) < m_lim_e))
        return
    q_scale0 = zero_f32 if stream_q_scale else gl.load(q_scale_ptr + bh_row0)
    q_scale1 = zero_f32 if stream_q_scale else gl.load(q_scale_ptr + bh_row0 + 8)

    # Single per-lane Q base pointer (constant byte offsets inside _load_q_chunk prevent LLVM LICM
    # from hoisting 16 separate 64-bit pointers into 32 registers across the tile loop).
    q_tile_ptr = q_int8_ptr.to(gl.pointer_type(gl.uint32)) + (
        bh_eff.to(gl.int64) * m_pad + m_row_base.to(gl.int64)
    ) * (head_dim // 4)
    q_base_ptr = q_tile_ptr + (gid * (head_dim // 4) + (d_half * 32 if split_d else 0) + tid4).to(
        gl.int64
    )

    # Single 8 KB power-of-2 shared-memory allocation (2x4 KB per-warp V-transpose; overlaps
    # per-tile KS/VS/VB and D=256 QK exchange -> unlocks 6 CTAs/SM = 12 warps/SM on 99 KB SMs).
    smem_words: gl.constexpr = n_warps * 1024
    smem = gl.allocate_shared_memory(gl.uint32, [smem_words], _ID_SHARED)
    smem_addr = shared_address(smem)

    acc0 = (zero_f32,) * 16
    acc1 = (zero_f32,) * 16
    acc2 = (zero_f32,) * 16
    acc3 = (zero_f32,) * 16

    running_max0 = gl.full([threads], -float("inf"), gl.float32, layout)
    running_max1 = gl.full([threads], -float("inf"), gl.float32, layout)
    running_denom0 = zero_f32
    running_denom1 = zero_f32

    pt_row = page_table_ptr + b.to(gl.int64) * pt_sb
    bt_row = (
        blk_table_ptr
        + b.to(gl.int64) * bt_s0
        + (h_kv.to(gl.int64) * bt_s1 if (is_sparse and sparse_per_head) else 0)
        + (q_idx.to(gl.int64) * bt_sq if (is_sparse and sparse_per_query) else 0)
    )

    pipe_k: gl.constexpr = k_bpw <= 4
    pipe_v: gl.constexpr = (k_bpw <= 4) and (v_bpw <= 4)
    meta_off: gl.constexpr = 2048 if split_d else 0
    h_meta_off = h_kv * page_tok
    h_k_bs_off = h_kv * (page_tok * k_wpb)
    h_v_bs_off = h_kv * (page_tok * v_wpb)
    warp_v_smem = smem_addr + (d_half if split_d else warp_id) * 4096
    w_tok_base = zero_i32 if split_d else (warp_id * 32)

    for tile_idx in range(t_start, t_end):
        if split_d and stream_q_scale:
            h_eff_cur = ctaid_i32(1) % num_eff_heads
            h_kv_cur = h_eff_cur if pack_gqa else (h_eff_cur // gqa)
            h_meta_cur = h_kv_cur * page_tok
            h_k_bs_cur = h_kv_cur * (page_tok * k_wpb)
            h_v_bs_cur = h_kv_cur * (page_tok * v_wpb)
        else:
            h_meta_cur = h_meta_off
            h_k_bs_cur = h_k_bs_off
            h_v_bs_cur = h_v_bs_off
        if stream_sparse_win:
            m_blk_s = ctaid_i32(0)
            b_s = ctaid_i32(1) // num_eff_heads
            q_idx_s = (
                (
                    m_blk_s
                    if (is_fallback_m0 or m_blocks_per_q == 1)
                    else (m_blk_s // m_blocks_per_q)
                )
                if sparse_per_query
                else 0
            )
            cur_sp_blo, cur_sp_rlo, cur_sp_bhi, cur_sp_rhi = _compute_sparse_window_bounds(
                b_s, q_idx_s, q_offsets_ptr, q_offset_scalar, window_left, window_right,
                True, has_q_offsets, has_win_left, has_win_right, block_tokens,
            )  # fmt: skip
        else:
            cur_sp_blo, cur_sp_rlo, cur_sp_bhi, cur_sp_rhi = (
                sp_blk_lo,
                sp_rem_lo,
                sp_blk_hi,
                sp_rem_hi,
            )
        pid_32, tip_32, v_tmax = _m0_load_meta32(
            warp_v_smem + meta_off, tile_idx, w_tok_base + lane, lane, active_items, num_pool_pages,
            eff_max_pages, pt_row, pt_sp, bt_row, cur_sp_blo, cur_sp_rlo, cur_sp_bhi, cur_sp_rhi,
            k_scale_ptr, v_scale_ptr, k_sc_s0, v_sc_s0, h_meta_cur,
            tile_tok, tile_blks, page_tok, blks_per_page, is_sparse, has_page_table,
            has_sparse_window, has_win_left, has_win_right, block_tokens,
        )  # fmt: skip
        ks_rd = warp_v_smem + meta_off + tid4 * 8
        t_abs0 = tile_idx * tile_tok + w_tok_base + tid4 * 2 if has_window else zero_i32
        d_k_off = d_half * (4 * k_bpw) if split_d else zero_i32
        qk_st_base = warp_v_smem + lane * 4

        # 2-deep K burst pipelining for K_BPW <= 4; 1-deep at K_BPW >= 5 (stays <= 168 regs).
        kb_cur = _m0_load_burst_sg(
            pid_32, tip_32, 0, gid, tid4, k_bs_ptr, k_bs_s0, h_k_bs_cur, d_k_off,
            is_last_d, split_d, k_wpb, k_bpw,
        )  # fmt: skip
        qs0, qs1 = zero_f32, zero_f32
        s0 = (zero_f32,) * 4
        s1 = (zero_f32,) * 4
        s2 = (zero_f32,) * 4
        s3 = (zero_f32,) * 4
        for sg in gl.static_range(4):
            if pipe_k and sg < 3:
                kb_nxt = _m0_load_burst_sg(
                    pid_32, tip_32, sg + 1, gid, tid4, k_bs_ptr, k_bs_s0, h_k_bs_cur, d_k_off,
                    is_last_d, split_d, k_wpb, k_bpw,
                )  # fmt: skip
            qk_sg = _m0_qk_from_burst(kb_cur, q_base_ptr, tid4, zero_i32, head_dim, k_bpw, split_d)
            if split_d:
                _store_qk4_smem(qk_st_base, qk_sg, sg * 512)
            elif sg == 0:
                qs0, qs1 = _m0_get_q_scale(
                    q_scale_ptr,
                    q_scale0,
                    q_scale1,
                    m_pad,
                    gid,
                    block_m,
                    stream_q_scale,
                    is_fallback_m0,
                    sparse_group_q,
                    fallback_m_pad,
                    gqa,
                )
                s0 = _m0_scale_sg(
                    qk_sg, qs0, qs1, ks_rd, t_abs0, k_lo0, k_hi0, k_lo1, k_hi1, 0,
                    has_window, has_win_left, has_win_right,
                )  # fmt: skip
            elif sg == 1:
                s1 = _m0_scale_sg(
                    qk_sg, qs0, qs1, ks_rd, t_abs0, k_lo0, k_hi0, k_lo1, k_hi1, 1,
                    has_window, has_win_left, has_win_right,
                )  # fmt: skip
            elif sg == 2:
                s2 = _m0_scale_sg(
                    qk_sg, qs0, qs1, ks_rd, t_abs0, k_lo0, k_hi0, k_lo1, k_hi1, 2,
                    has_window, has_win_left, has_win_right,
                )  # fmt: skip
            else:
                s3 = _m0_scale_sg(
                    qk_sg, qs0, qs1, ks_rd, t_abs0, k_lo0, k_hi0, k_lo1, k_hi1, 3,
                    has_window, has_win_left, has_win_right,
                )  # fmt: skip
            if sg < 3:
                if pipe_k:
                    kb_cur = kb_nxt
                else:
                    kb_cur = _m0_load_burst_sg(
                        pid_32, tip_32, sg + 1, gid, tid4, k_bs_ptr, k_bs_s0, h_k_bs_cur, d_k_off,
                        is_last_d, split_d, k_wpb, k_bpw,
                    )  # fmt: skip

        if split_d:
            gl.barrier()
            qs0, qs1 = _m0_get_q_scale(
                q_scale_ptr,
                q_scale0,
                q_scale1,
                m_pad,
                gid,
                block_m,
                stream_q_scale,
                is_fallback_m0,
                sparse_group_q,
                fallback_m_pad,
                gqa,
            )
            qk_rd_lo = smem_addr + lane * 4
            s0 = _m0_scale_sg(
                _sum_qk4_smem_pair(qk_rd_lo, qk_rd_lo + 4096, 0), qs0, qs1, ks_rd, t_abs0,
                k_lo0, k_hi0, k_lo1, k_hi1, 0, has_window, has_win_left, has_win_right,
            )  # fmt: skip
            s1 = _m0_scale_sg(
                _sum_qk4_smem_pair(qk_rd_lo, qk_rd_lo + 4096, 512), qs0, qs1, ks_rd, t_abs0,
                k_lo0, k_hi0, k_lo1, k_hi1, 1, has_window, has_win_left, has_win_right,
            )  # fmt: skip
            s2 = _m0_scale_sg(
                _sum_qk4_smem_pair(qk_rd_lo, qk_rd_lo + 4096, 1024), qs0, qs1, ks_rd, t_abs0,
                k_lo0, k_hi0, k_lo1, k_hi1, 2, has_window, has_win_left, has_win_right,
            )  # fmt: skip
            s3 = _m0_scale_sg(
                _sum_qk4_smem_pair(qk_rd_lo, qk_rd_lo + 4096, 1536), qs0, qs1, ks_rd, t_abs0,
                k_lo0, k_hi0, k_lo1, k_hi1, 3, has_window, has_win_left, has_win_right,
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
        d_v_off = d_half * (4 * v_bpw) if split_d else zero_i32
        if pipe_v:
            vb_cur = _m0_load_burst_sg(
                pid_32, tip_32, 0, gid, tid4, v_bs_ptr, v_bs_s0, h_v_bs_cur, d_v_off,
                is_last_d, split_d, v_wpb, v_bpw,
            )  # fmt: skip
        else:
            vb_cur = (zero_i32,) * 7
        running_denom0, running_denom1 = _update_running_denom(
            running_denom0, running_denom1, old_w0, old_w1, sum0, sum1, cur_w0, cur_w1
        )
        pv_sc0 = cur_w0 * v_ts
        pv_sc1 = cur_w1 * v_ts

        # Ensure metadata/QK SMEM reads finished before reusing warp_v_smem for V transpose.
        if split_d:
            gl.barrier()
        else:
            warp_sync()
        if not pipe_v:
            vb_cur = _m0_load_burst_sg(
                pid_32, tip_32, 0, gid, tid4, v_bs_ptr, v_bs_s0, h_v_bs_cur, d_v_off,
                is_last_d, split_d, v_wpb, v_bpw,
            )  # fmt: skip
        for sg in gl.static_range(4):
            if pipe_v and sg < 3:
                vb_nxt = _m0_load_burst_sg(
                    pid_32, tip_32, sg + 1, gid, tid4, v_bs_ptr, v_bs_s0, h_v_bs_cur, d_v_off,
                    is_last_d, split_d, v_wpb, v_bpw,
                )  # fmt: skip
            _m0_decode_store_v_sg(vb_cur, warp_v_smem, gid, tid4, sg, v_bpw, split_d)
            if sg < 3:
                if pipe_v:
                    vb_cur = vb_nxt
                else:
                    vb_cur = _m0_load_burst_sg(
                        pid_32, tip_32, sg + 1, gid, tid4, v_bs_ptr, v_bs_s0, h_v_bs_cur, d_v_off,
                        is_last_d, split_d, v_wpb, v_bpw,
                    )  # fmt: skip
        warp_sync()
        b_byte = gid & 3
        sel_pair = ((b_byte + 4) << 4) | b_byte
        acc0, acc1, acc2, acc3 = _pv_update_128d(
            acc0, acc1, acc2, acc3, p_a0, p_a1, p_a2, p_a3, warp_v_smem, gid, tid4, sel_pair,
            old_w0, old_w1, pv_sc0, pv_sc1, zero_i32,
        )  # fmt: skip
        warp_sync()

    compact_per_q: gl.constexpr = (not is_fallback_m0) and is_sparse and sparse_per_query
    compact_multi_blk: gl.constexpr = compact_per_q and (m_blocks_per_q > 1)
    out_m_step: gl.constexpr = gqa if compact_per_q else block_m
    m_out_stride = m_pad if is_fallback_m0 else ((gqa * seq_q) if pack_gqa else seq_q)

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
        out_m_step,
        head_dim,
        threads,
        split_d,
        False,
        layout,
        is_fallback_m0,
        sparse_group_q,
        fallback_m_pad,
        gqa,
        False,
        compact_multi_blk,
        m_blocks_per_q,
        block_m,
    )
    if is_fallback_m0:
        m_limit = gqa
    elif compact_multi_blk:
        m_limit = gqa - (m_block_e % m_blocks_per_q).to(gl.int32) * block_m
    elif compact_per_q:
        m_limit = gqa
    else:
        m_limit = m_out_stride - m_block_e.to(gl.int32) * block_m

    if (not split_d) and n_warps > 1:
        gl.barrier()
        den_off: gl.constexpr = n_warps * 64
        is_t0 = (tid4_e == 0).to(gl.int32)
        st_md = smem_addr + (warp_id_e * 16 + gid_e) * 4
        sts_f32_if(st_md, running_max0, is_t0, 0)
        sts_f32_if(st_md, running_max1, is_t0, 32)
        sts_f32_if(st_md, running_denom0, is_t0, den_off)
        sts_f32_if(st_md, running_denom1, is_t0, den_off + 32)
        gl.barrier()

        rd_r0 = smem_addr + gid_e * 4
        rd_r1 = rd_r0 + 32
        m_glob0 = gl.full([threads], -float("inf"), gl.float32, layout)
        m_glob1 = gl.full([threads], -float("inf"), gl.float32, layout)
        for w in gl.static_range(n_warps):
            mw0 = lds_f32(rd_r0, w * 64)
            dw0 = lds_f32(rd_r0, den_off + w * 64)
            mw1 = lds_f32(rd_r1, w * 64)
            dw1 = lds_f32(rd_r1, den_off + w * 64)
            m_glob0 = gl.maximum(m_glob0, gl.where(dw0 > 0.0, mw0, -float("inf")))
            m_glob1 = gl.maximum(m_glob1, gl.where(dw1 > 0.0, mw1, -float("inf")))

        safe_mg0 = gl.where(m_glob0 > -float("inf"), m_glob0, 0.0)
        safe_mg1 = gl.where(m_glob1 > -float("inf"), m_glob1, 0.0)
        den_glob0 = zero_f32
        den_glob1 = zero_f32
        my_w0 = zero_f32
        my_w1 = zero_f32
        for w in gl.static_range(n_warps):
            mw0 = lds_f32(rd_r0, w * 64)
            dw0 = lds_f32(rd_r0, den_off + w * 64)
            ww0 = gl.where(dw0 > 0.0, gl.exp2(mw0 - safe_mg0), 0.0)
            den_glob0 = den_glob0 + dw0 * ww0
            my_w0 = gl.where(warp_id_e == w, ww0, my_w0)

            mw1 = lds_f32(rd_r1, w * 64)
            dw1 = lds_f32(rd_r1, den_off + w * 64)
            ww1 = gl.where(dw1 > 0.0, gl.exp2(mw1 - safe_mg1), 0.0)
            den_glob1 = den_glob1 + dw1 * ww1
            my_w1 = gl.where(warp_id_e == w, ww1, my_w1)

        has0 = den_glob0 > 0.0
        has1 = den_glob1 > 0.0
        inv_g0 = gl.where(has0, 1.0 / gl.maximum(den_glob0, 1e-30), 0.0)
        inv_g1 = gl.where(has1, 1.0 / gl.maximum(den_glob1, 1e-30), 0.0)
        lse0 = gl.where(has0, m_glob0 + gl.log2(gl.maximum(den_glob0, 1e-30)), -float("inf"))
        lse1 = gl.where(has1, m_glob1 + gl.log2(gl.maximum(den_glob1, 1e-30)), -float("inf"))
        lse_m0 = (warp_id_e == 0) & (tid4_e == 0) & (gid_e < m_limit)
        lse_m1 = (warp_id_e == 0) & (tid4_e == 0) & ((gid_e + 8) < m_limit)
        gl.store(lse_ptr + lse_row0, lse0, mask=lse_m0)
        gl.store(lse_ptr + lse_row1, lse1, mask=lse_m1)

        sc0 = my_w0 * inv_g0
        sc1 = my_w1 * inv_g1
        if is_fallback_m0:
            m_row_tile_e = (m_block_e // sparse_group_q) * fallback_m_pad + (
                m_block_e % sparse_group_q
            ) * gqa
        elif compact_multi_blk:
            m_row_tile_e = (m_block_e // m_blocks_per_q) * gqa + (
                m_block_e % m_blocks_per_q
            ) * block_m
        else:
            m_row_tile_e = m_block_e * out_m_step
        out_tile_base = (split_base + m_row_tile_e) * head_dim
        gl.barrier()

        _merge_store_row_half(
            smem_addr, acc0, acc1, acc2, acc3, sc0, out_rot_ptr, out_tile_base,
            warp_id_e, lane_e, gid_e, d_off_a, head_dim, n_warps, 0, m_limit,
        )  # fmt: skip
        if m_limit > 8:
            gl.barrier()
            _merge_store_row_half(
                smem_addr, acc0, acc1, acc2, acc3, sc1, out_rot_ptr, out_tile_base,
                warp_id_e, lane_e, gid_e, d_off_a, head_dim, n_warps, 1, m_limit,
            )  # fmt: skip
    else:
        _store_direct_epilogue(
            out_rot_ptr, lse_ptr, out_row0, out_row1, lse_row0, lse_row1,
            acc0, acc1, acc2, acc3, running_max0, running_max1, running_denom0, running_denom1,
            d_half_e, tid4_e, d_off_a, split_d, True, m_limit, gid_e,
        )  # fmt: skip


__all__ = ["trellis_kv_decode_m0_nvidia_kernel"]
