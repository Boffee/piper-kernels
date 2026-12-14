"""Shared NVIDIA SM80+ Gluon MODE 1 (64-token prefill/MTP) KV staging, QK, softmax, and PV helpers.

Used by both the synchronous SM80+ kernel (``prefill.py``) and the TMA
warp-specialized ping-pong kernel (``prefill_ws.py``) so all MODE 1 SMEM layouts,
Trellis K/V decode/transpose paths, Split-D QK exchanges, online softmax, and PV updates
have a single source of truth with zero runtime overhead (all ``@gluon.jit`` helpers inline).
"""

# Gluon JIT helpers use wide pointer signatures, and
# untyped Gluon tensor locals.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false, reportOptionalMemberAccess=false, reportUnboundVariable=false

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from ._attention_helpers import (
    _load_q_chunk,
    _online_softmax_row,
    _pack_softmax_subtile,
    _resolve_tok8,
    _scale_mask_qk4,
    _store_qk4_smem,
    _update_running_denom,
)
from .isa import (
    acc4_update_inplace,
    decode_local_overlap_word,
    decode_local_pair,
    gid8_max_f32,
    ldmatrix_x4_shared,
    lds_f32,
    lds_u32,
    lds_v2_f32,
    lds_v2_u32,
    load_128d_local_burst,
    mma_m16n8k32_s8s8,
    mma_m16n8k32_u8s8,
    sched_barrier,
    sts_u32,
    sts_v4_u32,
    swizzle_p_u8x4_tid4,
    transpose_4x4_bytes_gid,
    warp_sync,
)

# Uniform 64-token MODE 1 tile geometry and per-stage meta SMEM layout (bytes).
_M1_TILE_TOK = gl.constexpr(64)
_M1_TILE_BLKS4 = gl.constexpr(16)
_M1_SUB_BYTES = gl.constexpr(4096)
_M1_KS_OFF = gl.constexpr(0)
_M1_VS_OFF = gl.constexpr(256)
_M1_VB_OFF = gl.constexpr(512)
_M1_VM_OFF = gl.constexpr(768)


@gluon.jit
def _m1_sparse_row_ptrs(
    page_table_ptr,
    blk_table_ptr,
    union_mask_ptr,
    b,
    h_kv,
    q_idx,
    pt_sb,
    bt_s0,
    bt_s1,
    bt_sq,
    is_sparse_blk4: gl.constexpr,
    sparse_per_head: gl.constexpr,
    sparse_per_query: gl.constexpr,
    has_union_mask: gl.constexpr,
    mask_words: gl.constexpr,
):
    """Compute per-CTA page-table, sparse block-table, and union-mask row base pointers."""
    b64 = b.to(gl.int64)
    pt_row = page_table_ptr + b64 * pt_sb
    bt_row = (
        blk_table_ptr
        + b64 * bt_s0
        + (h_kv.to(gl.int64) * bt_s1 if (is_sparse_blk4 and sparse_per_head) else 0)
        + (q_idx.to(gl.int64) * bt_sq if (is_sparse_blk4 and sparse_per_query) else 0)
    )
    um_row = (
        union_mask_ptr
        + (
            b64 * bt_s0
            + (h_kv.to(gl.int64) * bt_s1 if (has_union_mask and sparse_per_head) else 0)
            + (q_idx.to(gl.int64) * bt_sq if has_union_mask else 0)
        )
        * mask_words
    )
    return pt_row, bt_row, um_row


@gluon.jit
def _m1_adjust_window_bounds(
    k_lo0,
    k_lo1,
    k_hi0,
    k_hi1,
    tid4,
    has_window: gl.constexpr,
    has_win_left: gl.constexpr,
    has_win_right: gl.constexpr,
):
    """Fold ``-tid4 * 2`` into per-row window bounds so QK masking uses compile-time immediates."""
    if has_window:
        lane_tok_off = tid4 * 2
        if has_win_left:
            k_lo0 = k_lo0 - lane_tok_off
            k_lo1 = k_lo1 - lane_tok_off
        if has_win_right:
            k_hi0 = k_hi0 - lane_tok_off
            k_hi1 = k_hi1 - lane_tok_off
    return k_lo0, k_lo1, k_hi0, k_hi1


@gluon.jit
def _m1_union_row_bits(
    row_in_blk0,
    row_in_blk1,
    zero_u32,
    gqa: gl.constexpr,
    has_union_mask: gl.constexpr,
    sparse_group_q: gl.constexpr,
):
    """Precompute per-row union-mask bit selectors for the two MMA rows owned by each lane."""
    if has_union_mask:
        ql0 = row_in_blk0 // gqa
        ql1 = row_in_blk1 // gqa
        row0_bit = gl.where(ql0 < sparse_group_q, (1 << gl.minimum(ql0, 31)).to(gl.uint32), 0)
        row1_bit = gl.where(ql1 < sparse_group_q, (1 << gl.minimum(ql1, 31)).to(gl.uint32), 0)
        return (row0_bit, row1_bit)
    return (zero_u32, zero_u32)


@gluon.jit
def _m1_load_q_tile(
    q_int8_ptr,
    q_scale_ptr,
    aux_smem_addr,
    bh_eff,
    m_block,
    m_pad,
    m_warp,
    lane,
    gid,
    tid4,
    d_half,
    q_row0,
    zero_i32,
    block_m: gl.constexpr,
    head_dim: gl.constexpr,
    split_d: gl.constexpr,
    full_d256: gl.constexpr,
    q_all_smem: gl.constexpr = False,
):
    """Load per-row Q scales and 16x32 INT8 Q fragments (hybrid or full SMEM when ``FULL_D256``)."""
    bh_row0 = bh_eff.to(gl.int64) * m_pad + q_row0.to(gl.int64)
    q_scales = (gl.load(q_scale_ptr + bh_row0), gl.load(q_scale_ptr + bh_row0 + 8))
    q_tile_ptr = q_int8_ptr.to(gl.pointer_type(gl.uint32)) + (
        bh_eff.to(gl.int64) * m_pad + m_block.to(gl.int64) * block_m
    ) * (head_dim // 4)
    q_base_ptr = q_tile_ptr + (
        (m_warp * 16 + gid) * (head_dim // 4) + (d_half * 32 if split_d else 0) + tid4
    ).to(gl.int64)
    if q_all_smem:
        # Stage all 8 kpairs once into warp-private 16B-XOR-swizzled SMEM (4 KB/warp = 32 KB)
        # so synchronous FULL_D256 keeps zero Q registers live across the tile loop (-16 regs).
        q_warp_addr = aux_smem_addr + m_warp * 4096
        h0_off = gid * 32 + (gid >> 2) * 16 + tid4 * 4
        h1_off = gid * 32 + (1 ^ (gid >> 2)) * 16 + tid4 * 4
        for kp in gl.static_range(8):
            a0, a1, a2, a3 = _load_q_chunk(q_base_ptr, kp, 256)
            sts_u32(q_warp_addr + h0_off, a0, kp * 512 + 0)
            sts_u32(q_warp_addr + h0_off, a1, kp * 512 + 256)
            sts_u32(q_warp_addr + h1_off, a2, kp * 512 + 0)
            sts_u32(q_warp_addr + h1_off, a3, kp * 512 + 256)
        warp_sync()
        m_idx = lane >> 3
        r_idx = lane & 7
        q_ldm_addr = (
            q_warp_addr + ((m_idx & 1) * 8 + r_idx) * 32 + ((m_idx >> 1) ^ (r_idx >> 2)) * 16
        )
        zero_u32 = zero_i32.to(gl.uint32)
        zero_q = (zero_u32, zero_u32, zero_u32, zero_u32)
        q_frags = (zero_q, zero_q, zero_q, zero_q)
    else:
        q_frags = (
            _load_q_chunk(q_base_ptr, 0, head_dim),
            _load_q_chunk(q_base_ptr, 1, head_dim),
            _load_q_chunk(q_base_ptr, 2, head_dim),
            _load_q_chunk(q_base_ptr, 3, head_dim),
        )
        if full_d256:
            # Stage kpairs 4..7 once into warp-private 16B-XOR-swizzled SMEM (2 KB/warp).
            q_warp_addr = aux_smem_addr + m_warp * 2048
            h0_off = gid * 32 + (gid >> 2) * 16 + tid4 * 4
            h1_off = gid * 32 + (1 ^ (gid >> 2)) * 16 + tid4 * 4
            for kp in gl.static_range(4):
                a0, a1, a2, a3 = _load_q_chunk(q_base_ptr, 4 + kp, 256)
                sts_u32(q_warp_addr + h0_off, a0, kp * 512 + 0)
                sts_u32(q_warp_addr + h0_off, a1, kp * 512 + 256)
                sts_u32(q_warp_addr + h1_off, a2, kp * 512 + 0)
                sts_u32(q_warp_addr + h1_off, a3, kp * 512 + 256)
            warp_sync()
            m_idx = lane >> 3
            r_idx = lane & 7
            q_ldm_addr = (
                q_warp_addr + ((m_idx & 1) * 8 + r_idx) * 32 + ((m_idx >> 1) ^ (r_idx >> 2)) * 16
            )
        else:
            q_ldm_addr = zero_i32
    return q_scales, q_frags, q_ldm_addr


@gluon.jit
def _m1_k_ldm_base(kv_addr, d_half, lane, zero_i32, split_d: gl.constexpr):
    """Compute shared ``ldmatrix.x4`` base address serving both K and transposed V (+V_SMEM_OFF)."""
    k_half_off = (d_half * 8192) if split_d else zero_i32
    m_idx = lane >> 3
    r_idx = lane & 7
    row_ldm = (m_idx >> 1) * 8 + r_idx
    half_ldm = (m_idx & 1) ^ (r_idx >> 2)
    return kv_addr + k_half_off + row_ldm * 32 + half_ldm * 16


@gluon.jit
def _m1_kv_smem_store_addrs(kv_st_base, w_sub, gid, g_lo, g_hi, tid4, v_smem_off: gl.constexpr):
    """Compute unified bank-conflict-free SMEM store addrs ``(k_st, v_st)`` for ``K2..K6``."""
    tok_in_sub = w_sub * 8 + gid
    k_st = kv_st_base + tid4 * 1024 + tok_in_sub * 32 + g_hi * 16
    v_st = (
        kv_st_base
        + v_smem_off
        + tid4 * 1024
        + g_lo * 32
        + (w_sub >> 1) * 16
        + (g_hi * 2 + (w_sub & 1)) * 4
    )
    return k_st, v_st


@gluon.jit
def _sum_qk4_from_smem(own_addr, partner_addr, off_bytes: gl.constexpr):
    """Sum own and partner D-half INT32 QK fragments from SMEM without holding live QK regs."""
    return (
        lds_u32(own_addr, off_bytes + 0).to(gl.int32)
        + lds_u32(partner_addr, off_bytes + 0).to(gl.int32),
        lds_u32(own_addr, off_bytes + 128).to(gl.int32)
        + lds_u32(partner_addr, off_bytes + 128).to(gl.int32),
        lds_u32(own_addr, off_bytes + 256).to(gl.int32)
        + lds_u32(partner_addr, off_bytes + 256).to(gl.int32),
        lds_u32(own_addr, off_bytes + 384).to(gl.int32)
        + lds_u32(partner_addr, off_bytes + 384).to(gl.int32),
    )


@gluon.jit
def _m1_load_kv_burst(
    bs_ptr,
    bs_s0,
    p64,
    t64,
    h_kv64,
    d_half,
    is_last_d,
    tid4,
    split_d: gl.constexpr,
    page_tok: gl.constexpr,
    wpb: gl.constexpr,
    bpw: gl.constexpr,
):
    """Issue coalesced 128-dim K or V quad-burst global loads for 8 tokens."""
    bs_half = (
        bs_ptr
        + p64 * bs_s0
        + h_kv64 * (page_tok * wpb)
        + t64 * wpb
        + (d_half.to(gl.int64) * (4 * bpw) if split_d else 0)
    )
    return load_128d_local_burst(bs_half, tid4, is_last_d, split_d, bpw)


@gluon.jit
def _m1_load_k_and_scales(
    pid_w,
    tip_w,
    val_w,
    h_kv64,
    h_meta_off,
    kv_ptrs,
    d_half,
    is_last_d,
    tid4,
    split_d: gl.constexpr,
    page_tok: gl.constexpr,
    k_wpb: gl.constexpr,
    k_bpw: gl.constexpr,
):
    """Load K/V per-token scales and K quad-burst, returning ``(p64, t64, ks, vs, k_burst)``."""
    (
        k_scale_ptr, v_scale_ptr, k_bs_ptr, _v_bs_ptr,
        k_sc_s0, v_sc_s0, k_bs_s0, _v_bs_s0,
    ) = kv_ptrs  # fmt: skip
    p64, t64 = pid_w.to(gl.int64), tip_w.to(gl.int64)
    ks_w = gl.load(k_scale_ptr + p64 * k_sc_s0 + h_meta_off + t64, mask=val_w, other=0.0)
    vs_w = gl.load(v_scale_ptr + p64 * v_sc_s0 + h_meta_off + t64, mask=val_w, other=0.0)
    k_burst = _m1_load_kv_burst(
        k_bs_ptr, k_bs_s0, p64, t64, h_kv64,
        d_half, is_last_d, tid4, split_d, page_tok, k_wpb, k_bpw,
    )  # fmt: skip
    return p64, t64, ks_w, vs_w, k_burst


@gluon.jit
def _m1_load_v_burst(
    p64,
    t64,
    h_kv64,
    kv_ptrs,
    d_half,
    is_last_d,
    tid4,
    split_d: gl.constexpr,
    page_tok: gl.constexpr,
    v_wpb: gl.constexpr,
    v_bpw: gl.constexpr,
):
    """Load V quad-burst from ``kv_ptrs`` for 8 tokens."""
    (
        _k_sc, _v_sc, _k_bs, v_bs_ptr,
        _k_scs, _v_scs, _k_bss, v_bs_s0,
    ) = kv_ptrs  # fmt: skip
    return _m1_load_kv_burst(
        v_bs_ptr, v_bs_s0, p64, t64, h_kv64,
        d_half, is_last_d, tid4, split_d, page_tok, v_wpb, v_bpw,
    )  # fmt: skip


@gluon.jit
def _m1_decode_store_k_16b_smem(burst, tid4, k_st, bpw: gl.constexpr, split_d: gl.constexpr):
    """Decode all 4 kpairs of K locally and ``STS.128`` 16B-XOR-swizzled for ``ldmatrix.x4``."""
    w_ov = decode_local_overlap_word(burst[0], burst[6], tid4, split_d)
    d0, d1 = decode_local_pair(burst, w_ov, 0, bpw)
    d2, d3 = decode_local_pair(burst, w_ov, 1, bpw)
    sts_v4_u32(k_st, d0, d1, d2, d3, 0)
    sched_barrier()
    d4, d5 = decode_local_pair(burst, w_ov, 2, bpw)
    d6, d7 = decode_local_pair(burst, w_ov, 3, bpw)
    sts_v4_u32(k_st ^ 16, d4, d5, d6, d7, 0)
    sched_barrier()


@gluon.jit
def _m1_decode_transpose_store_v_smem(
    burst, tid4, g_lo, v_st, bpw: gl.constexpr, split_d: gl.constexpr
):
    """Decode 4 kpairs of V locally, 4x4-byte transpose, and store dim-major for ``ldmatrix``."""
    sel_tr1 = gl.where((g_lo & 1) == 0, 0x6240, 0x3715).to(gl.uint32)
    sel_tr2 = gl.where(g_lo < 2, 0x5410, 0x3276).to(gl.uint32)
    w_ov = decode_local_overlap_word(burst[0], burst[6], tid4, split_d)
    v_st1 = v_st ^ 16
    for pair_i in gl.static_range(4):
        d0, d1 = decode_local_pair(burst, w_ov, pair_i, bpw)
        sts_u32(v_st, transpose_4x4_bytes_gid(d0, sel_tr1, sel_tr2), pair_i * 256)
        sts_u32(v_st1, transpose_4x4_bytes_gid(d1, sel_tr1, sel_tr2), pair_i * 256 + 128)
        sched_barrier()


@gluon.jit
def _pack_burst_le4(burst, bpw: gl.constexpr, split_d: gl.constexpr):
    """Strip unused alias slots from a ``BPW <= 5`` burst before carrying across phis."""
    return burst[:bpw] + ((burst[6],) if split_d else ())


@gluon.jit
def _unpack_burst_le4(packed, bpw: gl.constexpr, split_d: gl.constexpr):
    """Restore the 7-tuple burst layout expected by K/V decode helpers."""
    w0 = packed[0]
    w_end = packed[bpw] if split_d else w0
    return packed[:bpw] + (w0,) * (6 - bpw) + (w_end,)


@gluon.jit
def _zero_burst_le4(zero_u32, bpw: gl.constexpr, split_d: gl.constexpr):
    """Return a zero-initialized packed burst matching ``_pack_burst_le4``."""
    return (zero_u32,) * (bpw + (1 if split_d else 0))


@gluon.jit
def _m1_prefetch_tok_meta(
    tile_idx,
    tok_w,
    tbl,
    sp_win,
    zero_u32,
    page_tok: gl.constexpr,
    is_sparse_blk4: gl.constexpr,
    has_page_table: gl.constexpr,
    has_sparse_window: gl.constexpr,
    has_win_left: gl.constexpr,
    has_win_right: gl.constexpr,
    has_union_mask: gl.constexpr,
    mask_words: gl.constexpr,
):
    """Hop 1: issue page/block-table resolution and optional union-mask loads for 8 tokens/warp."""
    active_items, num_pool_pages, max_pages, pt_row, pt_sp, bt_row, um_row = tbl
    sp_blk_lo, sp_rem_lo, sp_blk_hi, sp_rem_hi = sp_win
    if has_union_mask:
        blk4_slot_w = tile_idx * _M1_TILE_BLKS4 + (tok_w >> 2)
        in_blks_w = blk4_slot_w < active_items
        um_word_w = (
            blk4_slot_w * 4 + (tok_w & 3)
            if mask_words == 4
            else (blk4_slot_w * 2 + ((tok_w >> 1) & 1))
        )
        raw_um_w = gl.load(
            um_row + gl.where(in_blks_w, um_word_w, 0).to(gl.int64),
            mask=in_blks_w,
            other=0,
        ).to(gl.uint32)
    else:
        raw_um_w = zero_u32
    pid_w, tip_w, val_w = _resolve_tok8(
        tile_idx, tok_w, active_items, num_pool_pages, max_pages,
        pt_row, pt_sp, bt_row, sp_blk_lo, sp_rem_lo, sp_blk_hi, sp_rem_hi,
        _M1_TILE_TOK, _M1_TILE_BLKS4, page_tok, page_tok // 4,
        is_sparse_blk4, has_page_table, has_sparse_window, has_win_left, has_win_right,
    )  # fmt: skip
    return pid_w, tip_w, val_w, raw_um_w


@gluon.jit
def _m1_prefetch_kv_payload(
    pid_w,
    tip_w,
    val_w,
    h_kv,
    kv_ptrs,
    d_half,
    tid4,
    page_tok: gl.constexpr,
    k_wpb: gl.constexpr,
    v_wpb: gl.constexpr,
    k_bpw: gl.constexpr,
    v_bpw: gl.constexpr,
    split_d: gl.constexpr,
):
    """Hop 2: issue coalesced K/V scale and bitstream burst global loads for ``BPW <= 4``."""
    is_last_d = d_half == 1
    h_kv64 = h_kv.to(gl.int64)
    h_meta_off = h_kv64 * page_tok
    p64, t64, ks_w, vs_w, k_burst = _m1_load_k_and_scales(
        pid_w, tip_w, val_w, h_kv64, h_meta_off, kv_ptrs, d_half, is_last_d, tid4,
        split_d, page_tok, k_wpb, k_bpw,
    )  # fmt: skip
    v_burst = _m1_load_v_burst(
        p64, t64, h_kv64, kv_ptrs, d_half, is_last_d, tid4,
        split_d, page_tok, v_wpb, v_bpw,
    )  # fmt: skip
    return (
        ks_w,
        vs_w,
        _pack_burst_le4(k_burst, k_bpw, split_d),
        _pack_burst_le4(v_burst, v_bpw, split_d),
    )


@gluon.jit
def _m1_store_stage_meta(
    tok_w,
    val_w,
    raw_um_w,
    ks_w,
    vs_w,
    d_half,
    lane,
    tid4,
    meta_addr,
    split_d: gl.constexpr,
    has_union_mask: gl.constexpr,
    mask_words: gl.constexpr,
):
    """Write per-token K/V scale, valid bias, 8-token V-max, and optional union mask to SMEM."""
    um_off: gl.constexpr = 1152 if split_d else 1024
    sink_off: gl.constexpr = um_off + _M1_TILE_TOK * (4 if mask_words == 4 else 2)
    vb_w = gl.where(val_w, 0.0, -float("inf"))
    v_wmax = gid8_max_f32(vs_w)

    st_m = meta_addr + tok_w * 4
    m_a_raw = gl.where(
        tid4 == 0,
        st_m + _M1_KS_OFF,
        gl.where(
            tid4 == 1,
            st_m + _M1_VS_OFF,
            gl.where(tid4 == 2, st_m + _M1_VB_OFF, st_m + _M1_VM_OFF),
        ),
    )
    m_a = gl.where(d_half == 0, m_a_raw, meta_addr + 1024 + lane * 4) if split_d else m_a_raw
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

    if has_union_mask:
        if mask_words == 4:
            is_rep = ((d_half == 0) & (tid4 == 0)) if split_d else (tid4 == 0)
            st_um = meta_addr + um_off + tok_w * 4
        else:
            is_rep = (
                (((tok_w & 1) == 0) & (d_half == 0) & (tid4 == 0))
                if split_d
                else (((tok_w & 1) == 0) & (tid4 == 0))
            )
            st_um = meta_addr + um_off + (tok_w >> 1) * 4
        sts_u32(gl.where(is_rep, st_um, meta_addr + sink_off + lane * 4), raw_um_w, 0)
        sched_barrier()


@gluon.jit
def _m1_stage_8tok_pass(
    tile_idx,
    tok_w,
    tbl,
    sp_win,
    h_kv,
    kv_ptrs,
    d_half,
    lane,
    tid4,
    meta_addr,
    k_st,
    v_st,
    zero_u32,
    page_tok: gl.constexpr,
    k_wpb: gl.constexpr,
    v_wpb: gl.constexpr,
    k_bpw: gl.constexpr,
    v_bpw: gl.constexpr,
    split_d: gl.constexpr,
    is_sparse_blk4: gl.constexpr,
    has_page_table: gl.constexpr,
    has_sparse_window: gl.constexpr,
    has_win_left: gl.constexpr,
    has_win_right: gl.constexpr,
    has_union_mask: gl.constexpr,
    mask_words: gl.constexpr,
    overlap_v_load: gl.constexpr,
):
    """Cooperatively load, decode, transpose V, and stage 8 tokens/warp into SMEM."""
    is_last_d = d_half == 1
    g_lo = (lane >> 2) & 3
    pid_w, tip_w, val_w, raw_um_w = _m1_prefetch_tok_meta(
        tile_idx, tok_w, tbl, sp_win, zero_u32, page_tok,
        is_sparse_blk4, has_page_table, has_sparse_window, has_win_left, has_win_right,
        has_union_mask, mask_words,
    )  # fmt: skip
    h_kv64 = h_kv.to(gl.int64)
    h_meta_off = h_kv64 * page_tok
    p64, t64, ks_w, vs_w, k_burst = _m1_load_k_and_scales(
        pid_w, tip_w, val_w, h_kv64, h_meta_off, kv_ptrs, d_half, is_last_d, tid4,
        split_d, page_tok, k_wpb, k_bpw,
    )  # fmt: skip
    if overlap_v_load:
        v_burst = _m1_load_v_burst(
            p64, t64, h_kv64, kv_ptrs, d_half, is_last_d, tid4,
            split_d, page_tok, v_wpb, v_bpw,
        )  # fmt: skip
    _m1_store_stage_meta(
        tok_w, val_w, raw_um_w, ks_w, vs_w, d_half, lane, tid4, meta_addr,
        split_d, has_union_mask, mask_words,
    )  # fmt: skip
    _m1_decode_store_k_16b_smem(k_burst, tid4, k_st, k_bpw, split_d)
    if not overlap_v_load:
        v_burst = _m1_load_v_burst(
            p64, t64, h_kv64, kv_ptrs, d_half, is_last_d, tid4,
            split_d, page_tok, v_wpb, v_bpw,
        )  # fmt: skip
    _m1_decode_transpose_store_v_smem(v_burst, tid4, g_lo, v_st, v_bpw, split_d)
    sched_barrier()


@gluon.jit
def _m1_qk_subtile(
    q_frags,
    q_ldm_addr,
    k_ldm_addr,
    zero_i32,
    sub_off: gl.constexpr,
    full_d256: gl.constexpr,
    q_all_smem: gl.constexpr = False,
):
    """Compute 16x32 INT32 QK subtile (4 kpairs or full-D=256 8 kpairs with SMEM Q)."""
    n_kp: gl.constexpr = 8 if full_d256 else 4
    qk0 = (zero_i32, zero_i32, zero_i32, zero_i32)
    qk1 = (zero_i32, zero_i32, zero_i32, zero_i32)
    qk2 = (zero_i32, zero_i32, zero_i32, zero_i32)
    qk3 = (zero_i32, zero_i32, zero_i32, zero_i32)
    kb0_0, kb1_0, kb0_1, kb1_1 = ldmatrix_x4_shared(k_ldm_addr, sub_off + 0)
    kb0_2, kb1_2, kb0_3, kb1_3 = ldmatrix_x4_shared(k_ldm_addr, sub_off + 512)
    if q_all_smem:
        qa0, qa1, qa2, qa3 = ldmatrix_x4_shared(q_ldm_addr, 0)
    for kp in gl.static_range(n_kp):
        if not q_all_smem:
            if kp < 4:
                qa0, qa1, qa2, qa3 = q_frags[kp]
            else:
                qa0, qa1, qa2, qa3 = ldmatrix_x4_shared(q_ldm_addr, (kp - 4) * 512)
        qk0 = mma_m16n8k32_s8s8(qa0, qa1, qa2, qa3, kb0_0, kb1_0, qk0[0], qk0[1], qk0[2], qk0[3])
        qk1 = mma_m16n8k32_s8s8(qa0, qa1, qa2, qa3, kb0_1, kb1_1, qk1[0], qk1[1], qk1[2], qk1[3])
        if kp < n_kp - 1:
            kb0_0, kb1_0, kb0_1, kb1_1 = ldmatrix_x4_shared(
                k_ldm_addr,
                sub_off + ((kp + 1) // 4) * 8192 + ((kp + 1) % 4) * 1024 + 0,
            )
        if q_all_smem and kp < n_kp - 1:
            qa_n0, qa_n1, qa_n2, qa_n3 = ldmatrix_x4_shared(q_ldm_addr, (kp + 1) * 512)
        qk2 = mma_m16n8k32_s8s8(qa0, qa1, qa2, qa3, kb0_2, kb1_2, qk2[0], qk2[1], qk2[2], qk2[3])
        qk3 = mma_m16n8k32_s8s8(qa0, qa1, qa2, qa3, kb0_3, kb1_3, qk3[0], qk3[1], qk3[2], qk3[3])
        if kp < n_kp - 1:
            kb0_2, kb1_2, kb0_3, kb1_3 = ldmatrix_x4_shared(
                k_ldm_addr,
                sub_off + ((kp + 1) // 4) * 8192 + ((kp + 1) % 4) * 1024 + 512,
            )
        if q_all_smem and kp < n_kp - 1:
            qa0, qa1, qa2, qa3 = qa_n0, qa_n1, qa_n2, qa_n3
    return qk0, qk1, qk2, qk3


@gluon.jit
def _m1_scale_sg(
    qk,
    q_scales,
    ks_rd,
    vb_rd,
    win,
    sub: gl.constexpr,
    sg: gl.constexpr,
    has_window: gl.constexpr,
    has_win_left: gl.constexpr,
    has_win_right: gl.constexpr,
):
    """Load subgroup ``sg`` K-scale/valid-bias from MODE 1 meta SMEM and scale+mask QK."""
    q_scale0, q_scale1 = q_scales
    rel_lo0, rel_hi0, rel_lo1, rel_hi1 = win
    ks_e, ks_o = lds_v2_f32(ks_rd, sg * 32)
    vb_e, vb_o = lds_v2_f32(vb_rd, sg * 32)
    # Callers fold ``-tid4 * 2`` into ``rel_lo/rel_hi`` so ``tok_even`` stays a compile-time
    # immediate (eliminating 16 LICM-hoisted ``tid4 * 2 + const`` registers).
    tok_even: gl.constexpr = sub * 32 + sg * 8
    return _scale_mask_qk4(
        qk, q_scale0, q_scale1, ks_e, ks_o, vb_e, vb_o, tok_even,
        rel_lo0, rel_hi0, rel_lo1, rel_hi1, has_window, has_win_left, has_win_right,
    )  # fmt: skip


@gluon.jit
def _m1_mask_union_sg(scores, um_rd, row_bits, sg: gl.constexpr, mask_words: gl.constexpr):
    """Apply MODE 1 per-token union+window bitmasks loaded from SMEM to 4 subgroup scores."""
    row0_bit, row1_bit = row_bits
    neg_inf = -float("inf")
    s0, s1, s2, s3 = scores
    if mask_words == 4:
        um_e, um_o = lds_v2_u32(um_rd, sg * 32)
        s0 = gl.where((um_e & row0_bit) != 0, s0, neg_inf)
        s1 = gl.where((um_o & row0_bit) != 0, s1, neg_inf)
        s2 = gl.where((um_e & row1_bit) != 0, s2, neg_inf)
        s3 = gl.where((um_o & row1_bit) != 0, s3, neg_inf)
    else:
        # Shift ``um`` instead of ``row*_bit << 16`` so LLVM LICM cannot hoist 2 extra regs.
        um = lds_u32(um_rd, sg * 16)
        um_hi = um >> 16
        s0 = gl.where((um & row0_bit) != 0, s0, neg_inf)
        s1 = gl.where((um_hi & row0_bit) != 0, s1, neg_inf)
        s2 = gl.where((um & row1_bit) != 0, s2, neg_inf)
        s3 = gl.where((um_hi & row1_bit) != 0, s3, neg_inf)
    sched_barrier()
    return s0, s1, s2, s3


@gluon.jit
def _m1_scale_mask_subtile(
    qk0,
    qk1,
    qk2,
    qk3,
    q_scales,
    meta_addr,
    tid4,
    win,
    row_bits,
    sub: gl.constexpr,
    split_d: gl.constexpr,
    has_window: gl.constexpr,
    has_win_left: gl.constexpr,
    has_win_right: gl.constexpr,
    has_union_mask: gl.constexpr,
    mask_words: gl.constexpr,
):
    """Scale, window-mask, and optional union-mask one 32-token subtile of INT32 QK scores."""
    um_off: gl.constexpr = 1152 if split_d else 1024
    ks_rd = meta_addr + (_M1_KS_OFF + sub * 128) + tid4 * 8
    vb_rd = meta_addr + (_M1_VB_OFF + sub * 128) + tid4 * 8
    s0 = _m1_scale_sg(
        qk0, q_scales, ks_rd, vb_rd, win, sub, 0, has_window, has_win_left, has_win_right
    )
    s1 = _m1_scale_sg(
        qk1, q_scales, ks_rd, vb_rd, win, sub, 1, has_window, has_win_left, has_win_right
    )
    s2 = _m1_scale_sg(
        qk2, q_scales, ks_rd, vb_rd, win, sub, 2, has_window, has_win_left, has_win_right
    )
    s3 = _m1_scale_sg(
        qk3, q_scales, ks_rd, vb_rd, win, sub, 3, has_window, has_win_left, has_win_right
    )
    if has_union_mask:
        um_rd = meta_addr + (
            (um_off + sub * 128) + tid4 * 8 if mask_words == 4 else (um_off + sub * 64) + tid4 * 4
        )
        s0 = _m1_mask_union_sg(s0, um_rd, row_bits, 0, mask_words)
        s1 = _m1_mask_union_sg(s1, um_rd, row_bits, 1, mask_words)
        s2 = _m1_mask_union_sg(s2, um_rd, row_bits, 2, mask_words)
        s3 = _m1_mask_union_sg(s3, um_rd, row_bits, 3, mask_words)
    return s0, s1, s2, s3


@gluon.jit
def _m1_qk_tile_64tok(
    q_frags,
    q_ldm_addr,
    q_scales,
    k_ldm_addr,
    meta_addr,
    qk_exch,
    tid4,
    zero_i32,
    win,
    row_bits,
    full_d256: gl.constexpr,
    split_d: gl.constexpr,
    meta_split_d: gl.constexpr,
    has_window: gl.constexpr,
    has_win_left: gl.constexpr,
    has_win_right: gl.constexpr,
    has_union_mask: gl.constexpr,
    mask_words: gl.constexpr,
    q_all_smem: gl.constexpr = False,
):
    """Compute scaled/masked 64-token QK scores (128d, Split-D exchange, or full 256d)."""
    st_qk0, rd_qk0, st_qk1, rd_qk1 = qk_exch
    qk0, qk1, qk2, qk3 = _m1_qk_subtile(
        q_frags, q_ldm_addr, k_ldm_addr, zero_i32, 0, full_d256, q_all_smem
    )
    if split_d:
        _store_qk4_smem(st_qk0, qk0, 0)
        _store_qk4_smem(st_qk0, qk1, 512)
        _store_qk4_smem(st_qk0, qk2, 1024)
        _store_qk4_smem(st_qk0, qk3, 1536)
        sched_barrier()
        qk4, qk5, qk6, qk7 = _m1_qk_subtile(
            q_frags, q_ldm_addr, k_ldm_addr, zero_i32, _M1_SUB_BYTES, False
        )
        gl.barrier()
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
            q_scales, meta_addr, tid4, win, row_bits,
            0, meta_split_d, has_window, has_win_left, has_win_right, has_union_mask, mask_words,
        )  # fmt: skip
        gl.barrier()
        s4, s5, s6, s7 = _m1_scale_mask_subtile(
            _sum_qk4_from_smem(st_qk1, rd_qk1, 0),
            _sum_qk4_from_smem(st_qk1, rd_qk1, 512),
            _sum_qk4_from_smem(st_qk1, rd_qk1, 1024),
            _sum_qk4_from_smem(st_qk1, rd_qk1, 1536),
            q_scales, meta_addr, tid4, win, row_bits,
            1, meta_split_d, has_window, has_win_left, has_win_right, has_union_mask, mask_words,
        )  # fmt: skip
    else:
        s0, s1, s2, s3 = _m1_scale_mask_subtile(
            qk0, qk1, qk2, qk3, q_scales, meta_addr, tid4, win, row_bits,
            0, meta_split_d, has_window, has_win_left, has_win_right, has_union_mask, mask_words,
        )  # fmt: skip
        qk4, qk5, qk6, qk7 = _m1_qk_subtile(
            q_frags, q_ldm_addr, k_ldm_addr, zero_i32, _M1_SUB_BYTES, full_d256, q_all_smem
        )
        s4, s5, s6, s7 = _m1_scale_mask_subtile(
            qk4, qk5, qk6, qk7, q_scales, meta_addr, tid4, win, row_bits,
            1, meta_split_d, has_window, has_win_left, has_win_right, has_union_mask, mask_words,
        )  # fmt: skip
    return (s0, s1, s2, s3, s4, s5, s6, s7)


@gluon.jit
def _m1_subtile_row_max(s0, s1, s2, s3):
    """Return local ``(max_row0, max_row1)`` across one 32-token score subtile."""
    m0 = gl.maximum(
        gl.maximum(gl.maximum(s0[0], s0[1]), gl.maximum(s1[0], s1[1])),
        gl.maximum(gl.maximum(s2[0], s2[1]), gl.maximum(s3[0], s3[1])),
    )
    m1 = gl.maximum(
        gl.maximum(gl.maximum(s0[2], s0[3]), gl.maximum(s1[2], s1[3])),
        gl.maximum(gl.maximum(s2[2], s2[3]), gl.maximum(s3[2], s3[3])),
    )
    return m0, m1


@gluon.jit
def _m1_softmax_pack_64tok(scores, sm_state, meta_addr, tid4, sel_p):
    """Run fused 64-token online softmax, V-scale weighting, and UINT8 MMA-A packing."""
    s0, s1, s2, s3, s4, s5, s6, s7 = scores
    running_max0, running_max1, running_denom0, running_denom1 = sm_state
    m_a0, m_a1 = _m1_subtile_row_max(s0, s1, s2, s3)
    m_b0, m_b1 = _m1_subtile_row_max(s4, s5, s6, s7)
    running_max0, old_w0, cur_w0, safe_m0 = _online_softmax_row(
        running_max0, gl.maximum(m_a0, m_b0)
    )
    running_max1, old_w1, cur_w1, safe_m1 = _online_softmax_row(
        running_max1, gl.maximum(m_a1, m_b1)
    )
    vm_rd = meta_addr + _M1_VM_OFF
    v_tmax = gl.maximum(
        gl.maximum(
            gl.maximum(lds_f32(vm_rd, 0), lds_f32(vm_rd, 32)),
            gl.maximum(lds_f32(vm_rd, 64), lds_f32(vm_rd, 96)),
        ),
        gl.maximum(
            gl.maximum(lds_f32(vm_rd, 128), lds_f32(vm_rd, 160)),
            gl.maximum(lds_f32(vm_rd, 192), lds_f32(vm_rd, 224)),
        ),
    )
    inv_v_max = gl.where(v_tmax > 0.0, 255.0 / gl.maximum(v_tmax, 1e-30), 0.0)
    v_ts = v_tmax * (1.0 / 255.0)
    neg_m0, neg_m1 = -safe_m0, -safe_m1

    vs_rd = meta_addr + _M1_VS_OFF + tid4 * 8
    p_a0, p_a1, p_a2, p_a3, sum0a, sum1a = _pack_softmax_subtile(
        s0, s1, s2, s3, neg_m0, neg_m1, vs_rd, inv_v_max, 0
    )
    sched_barrier()
    p_b0, p_b1, p_b2, p_b3, sum0b, sum1b = _pack_softmax_subtile(
        s4, s5, s6, s7, neg_m0, neg_m1, vs_rd, inv_v_max, 128
    )
    p_frags = (
        swizzle_p_u8x4_tid4(p_a0, sel_p),
        swizzle_p_u8x4_tid4(p_a1, sel_p),
        swizzle_p_u8x4_tid4(p_a2, sel_p),
        swizzle_p_u8x4_tid4(p_a3, sel_p),
        swizzle_p_u8x4_tid4(p_b0, sel_p),
        swizzle_p_u8x4_tid4(p_b1, sel_p),
        swizzle_p_u8x4_tid4(p_b2, sel_p),
        swizzle_p_u8x4_tid4(p_b3, sel_p),
    )
    running_denom0, running_denom1 = _update_running_denom(
        running_denom0, running_denom1, old_w0, old_w1, sum0a + sum0b, sum1a + sum1b,
        cur_w0, cur_w1,
    )  # fmt: skip
    new_sm_state = (running_max0, running_max1, running_denom0, running_denom1)
    pv_weights = (old_w0, old_w1, cur_w0 * v_ts, cur_w1 * v_ts)
    return p_frags, new_sm_state, pv_weights


@gluon.jit
def _chain_pv_ldm_addr(addr, acc, zero_mask):
    """Order the next kpair's ``ldmatrix`` after all 16 ``acc`` updates retire."""
    dep = acc[0].to(gl.int32, bitcast=True)
    for i in gl.static_range(1, 16):
        dep = dep ^ acc[i].to(gl.int32, bitcast=True)
    return addr ^ (dep & zero_mask)


@gluon.jit
def _m1_pv_update_kpair_64tok(
    acc_kp, p_frags, k_ldm_addr, pv_weights, zero_i32, v_smem_off: gl.constexpr, kp: gl.constexpr
):
    """Accumulate 64-token INT32 PV via ``ldmatrix.x4`` and fuse into 16 FP32 accumulators once."""
    p_a0, p_a1, p_a2, p_a3, p_b0, p_b1, p_b2, p_b3 = p_frags
    old_w0, old_w1, pv_sc0, pv_sc1 = pv_weights
    va0, va1, vb0, vb1 = ldmatrix_x4_shared(k_ldm_addr, v_smem_off + 0 + kp * 1024 + 0)
    pva0 = mma_m16n8k32_u8s8(
        p_a0, p_a1, p_a2, p_a3, va0, va1, zero_i32, zero_i32, zero_i32, zero_i32
    )
    wa0, wa1, wb0, wb1 = ldmatrix_x4_shared(k_ldm_addr, v_smem_off + 4096 + kp * 1024 + 0)
    pvb0 = mma_m16n8k32_u8s8(
        p_a0, p_a1, p_a2, p_a3, vb0, vb1, zero_i32, zero_i32, zero_i32, zero_i32
    )
    pva0 = mma_m16n8k32_u8s8(p_b0, p_b1, p_b2, p_b3, wa0, wa1, pva0[0], pva0[1], pva0[2], pva0[3])
    pvb0 = mma_m16n8k32_u8s8(p_b0, p_b1, p_b2, p_b3, wb0, wb1, pvb0[0], pvb0[1], pvb0[2], pvb0[3])
    na0, na1, na2, na3 = acc4_update_inplace(
        acc_kp[0], acc_kp[1], acc_kp[2], acc_kp[3],
        pva0[0], pva0[1], pva0[2], pva0[3], old_w0, old_w1, pv_sc0, pv_sc1,
    )  # fmt: skip
    nb0, nb1, nb2, nb3 = acc4_update_inplace(
        acc_kp[4], acc_kp[5], acc_kp[6], acc_kp[7],
        pvb0[0], pvb0[1], pvb0[2], pvb0[3], old_w0, old_w1, pv_sc0, pv_sc1,
    )  # fmt: skip
    sched_barrier()

    va2, va3, vb2, vb3 = ldmatrix_x4_shared(k_ldm_addr, v_smem_off + 0 + kp * 1024 + 512)
    pva1 = mma_m16n8k32_u8s8(
        p_a0, p_a1, p_a2, p_a3, va2, va3, zero_i32, zero_i32, zero_i32, zero_i32
    )
    wa2, wa3, wb2, wb3 = ldmatrix_x4_shared(k_ldm_addr, v_smem_off + 4096 + kp * 1024 + 512)
    pvb1 = mma_m16n8k32_u8s8(
        p_a0, p_a1, p_a2, p_a3, vb2, vb3, zero_i32, zero_i32, zero_i32, zero_i32
    )
    pva1 = mma_m16n8k32_u8s8(p_b0, p_b1, p_b2, p_b3, wa2, wa3, pva1[0], pva1[1], pva1[2], pva1[3])
    pvb1 = mma_m16n8k32_u8s8(p_b0, p_b1, p_b2, p_b3, wb2, wb3, pvb1[0], pvb1[1], pvb1[2], pvb1[3])
    nc0, nc1, nc2, nc3 = acc4_update_inplace(
        acc_kp[8], acc_kp[9], acc_kp[10], acc_kp[11],
        pva1[0], pva1[1], pva1[2], pva1[3], old_w0, old_w1, pv_sc0, pv_sc1,
    )  # fmt: skip
    nd0, nd1, nd2, nd3 = acc4_update_inplace(
        acc_kp[12], acc_kp[13], acc_kp[14], acc_kp[15],
        pvb1[0], pvb1[1], pvb1[2], pvb1[3], old_w0, old_w1, pv_sc0, pv_sc1,
    )  # fmt: skip
    sched_barrier()
    return (na0, na1, na2, na3, nb0, nb1, nb2, nb3, nc0, nc1, nc2, nc3, nd0, nd1, nd2, nd3)


@gluon.jit
def _m1_pv_half_64tok(
    accs,
    p_frags,
    pv_addr,
    pv_weights,
    zero_i32,
    zero_mask,
    v_smem_off: gl.constexpr,
    chain_pv: gl.constexpr,
):
    """Run one 128-dim half (4 kpairs) of 64-token PV, returning updated accs and next LDSM addr."""
    acc0, acc1, acc2, acc3 = accs
    if chain_pv:
        acc0 = _m1_pv_update_kpair_64tok(
            acc0, p_frags, pv_addr, pv_weights, zero_i32, v_smem_off, 0
        )
        pv1 = _chain_pv_ldm_addr(pv_addr, acc0, zero_mask)
        acc1 = _m1_pv_update_kpair_64tok(acc1, p_frags, pv1, pv_weights, zero_i32, v_smem_off, 1)
        pv2 = _chain_pv_ldm_addr(pv1, acc1, zero_mask)
        acc2 = _m1_pv_update_kpair_64tok(acc2, p_frags, pv2, pv_weights, zero_i32, v_smem_off, 2)
        pv3 = _chain_pv_ldm_addr(pv2, acc2, zero_mask)
        acc3 = _m1_pv_update_kpair_64tok(acc3, p_frags, pv3, pv_weights, zero_i32, v_smem_off, 3)
        pv_next = _chain_pv_ldm_addr(pv3, acc3, zero_mask)
    else:
        acc0 = _m1_pv_update_kpair_64tok(
            acc0, p_frags, pv_addr, pv_weights, zero_i32, v_smem_off, 0
        )
        acc1 = _m1_pv_update_kpair_64tok(
            acc1, p_frags, pv_addr, pv_weights, zero_i32, v_smem_off, 1
        )
        acc2 = _m1_pv_update_kpair_64tok(
            acc2, p_frags, pv_addr, pv_weights, zero_i32, v_smem_off, 2
        )
        acc3 = _m1_pv_update_kpair_64tok(
            acc3, p_frags, pv_addr, pv_weights, zero_i32, v_smem_off, 3
        )
        pv_next = pv_addr
    return (acc0, acc1, acc2, acc3), pv_next


@gluon.jit
def _m1_pv_tile_64tok(
    accs,
    accs_hi,
    p_frags,
    k_ldm_addr,
    pv_weights,
    zero_i32,
    softmax_done,
    zero_mask,
    v_smem_off: gl.constexpr,
    chain_pv: gl.constexpr,
    full_d256: gl.constexpr,
):
    """Run 64-token PV (4 kpairs for 128d/Split-D, or 8 kpairs for full 256d)."""
    pv0 = (k_ldm_addr ^ (softmax_done & zero_mask)) if (chain_pv or full_d256) else k_ldm_addr
    accs, pv_next = _m1_pv_half_64tok(
        accs, p_frags, pv0, pv_weights, zero_i32, zero_mask, v_smem_off, chain_pv or full_d256
    )
    if full_d256:
        accs_hi, _ = _m1_pv_half_64tok(
            accs_hi, p_frags, pv_next, pv_weights, zero_i32, zero_mask, v_smem_off + 8192, True
        )
    return accs, accs_hi
