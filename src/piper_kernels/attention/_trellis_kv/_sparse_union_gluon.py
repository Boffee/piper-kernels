"""Shared Gluon helpers for NVIDIA/AMD gfx120x lock-free hash-table sparse block union kernels."""

# Gluon JIT helpers use uppercase constexpr conventions, wide pointer signatures, and
# untyped Gluon tensor locals.
# ruff: noqa: ANN001, ANN202, N803, N806, PLR0913, PLR0917
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false, reportOptionalMemberAccess=false, reportUnboundVariable=false

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

_EMPTY_HASH_KEY = gl.constexpr(0xFFFFFFFF)


@gluon.jit
def _resolve_union_max_valid_blk(
    num_pages_ptr,
    b,
    max_pages,
    max_valid_blk,
    BLKS4_PER_PAGE: gl.constexpr,
    HAS_FROZEN_PAGE_CAP: gl.constexpr,
):
    """Return effective upper bound on frozen 4-token block IDs for sparse union building."""
    return (
        gl.maximum(0, gl.minimum(gl.load(num_pages_ptr + b.to(gl.int64)).to(gl.int32), max_pages))
        * BLKS4_PER_PAGE
        if HAS_FROZEN_PAGE_CAP
        else max_valid_blk
    )


@gluon.jit
def _compute_union_window_bounds(
    q_offsets_ptr,
    b,
    q0,
    win_left,
    win_right,
    q_offset_scalar,
    HAS_Q_OFFSETS: gl.constexpr,
    HAS_WIN_LEFT: gl.constexpr,
    HAS_WIN_RIGHT: gl.constexpr,
):
    """Clamp group-0 window bounds ``(lo_b, hi_b)`` to ``[-32, 2^30-1]`` without int64 overflow."""
    zero32 = gl.zeros((), dtype=gl.int32)
    if not (HAS_WIN_LEFT or HAS_WIN_RIGHT):
        return zero32, zero32
    zero64 = gl.zeros((), dtype=gl.int64)
    lim64 = zero64 + 0x3FFFFFFF
    q_base = (
        gl.load(q_offsets_ptr + b).to(gl.int64) if HAS_Q_OFFSETS else (zero64 + q_offset_scalar)
    )
    q0_64 = q0.to(gl.int64)
    if HAS_WIN_LEFT:
        wl64 = zero64 + win_left
        d_pos = gl.minimum(q_base - wl64, lim64) + q0_64
        g_neg = q_base + q0_64
        g_neg_c = gl.maximum(g_neg, zero64 - 33)
        lo_neg = gl.where(wl64 > (g_neg_c + 32), zero64 - 32, g_neg - wl64)
        lo_64 = gl.where(q_base >= 0, d_pos, lo_neg)
        lo_b = gl.maximum(-32, gl.minimum(0x3FFFFFFF, lo_64)).to(gl.int32)
    else:
        lo_b = zero32
    if HAS_WIN_RIGHT:
        wr64 = zero64 + win_right
        g_hi = gl.minimum(gl.minimum(q_base, lim64) + q0_64, lim64)
        hi_raw = gl.where(g_hi >= 0, g_hi + gl.minimum(wr64, lim64 - g_hi), g_hi + wr64)
        hi_b = gl.maximum(-32, gl.minimum(0x3FFFFFFF, hi_raw)).to(gl.int32)
    else:
        hi_b = zero32
    return lo_b, hi_b


@gluon.jit
def _load_union_item(
    bt_bh_base,
    nb_b_base,
    bt_sq,
    nb_sq,
    q0,
    q_loc,
    slot,
    seq_q,
    max_blocks,
    max_valid_blk,
    lo_b,
    hi_b,
    one_v,
    G_Q: gl.constexpr,
    HAS_WIN_LEFT: gl.constexpr,
    HAS_WIN_RIGHT: gl.constexpr,
):
    """Load, validate, and window-filter one ``(q_loc, slot)`` sparse block route."""
    q_abs = q0 + q_loc
    in_q = (q_loc < G_Q) & (q_abs < seq_q)
    nb = gl.load(nb_b_base + gl.where(in_q, q_abs, 0).to(gl.int64) * nb_sq, mask=in_q, other=0).to(
        gl.int32
    )
    nb = gl.maximum(0, gl.minimum(nb, max_blocks))
    valid_slot = in_q & (slot < nb)
    blk = gl.load(
        bt_bh_base
        + gl.where(valid_slot, q_abs, 0).to(gl.int64) * bt_sq
        + gl.where(valid_slot, slot, 0).to(gl.int64),
        mask=valid_slot,
        other=-1,
    ).to(gl.int32)
    valid = valid_slot & (blk >= 0) & (blk < max_valid_blk)
    if HAS_WIN_LEFT or HAS_WIN_RIGHT:
        t0_in = blk * 4
        if HAS_WIN_LEFT:
            valid = valid & ((t0_in + 3) >= (lo_b + q_loc))
        if HAS_WIN_RIGHT:
            valid = valid & (t0_in <= (hi_b + q_loc))
    key = blk.to(gl.uint32) << 5
    q_bit = one_v << q_loc.to(gl.uint32)
    return valid.to(gl.uint32), key, q_bit


@gluon.jit
def _tok_win_mask_u32(
    tok_abs,
    lo_b,
    hi_b,
    HAS_WIN_LEFT: gl.constexpr,
    HAS_WIN_RIGHT: gl.constexpr,
    G_Q: gl.constexpr,
):
    """Return G_Q-bit query-validity mask for token position ``tok_abs`` in ``[lo_b+q, hi_b+q]``."""
    FULL: gl.constexpr = 0xFFFFFFFF if G_Q == 32 else ((1 << G_Q) - 1)
    layout: gl.constexpr = tok_abs.type.layout
    m = gl.full(tok_abs.shape, FULL, dtype=gl.uint32, layout=layout)
    if HAS_WIN_LEFT:
        sh_l = gl.maximum(0, gl.minimum(tok_abs - lo_b + 1, 32)).to(gl.uint64)
        mask_l = ((gl.full(tok_abs.shape, 1, dtype=gl.uint64, layout=layout) << sh_l) - 1).to(
            gl.uint32
        )
        m = m & mask_l
    if HAS_WIN_RIGHT:
        sh_r = gl.maximum(0, gl.minimum(tok_abs - hi_b, 32)).to(gl.uint64)
        mask_r = (gl.full(tok_abs.shape, 0xFFFFFFFF, dtype=gl.uint64, layout=layout) << sh_r).to(
            gl.uint32
        )
        m = m & mask_r
    return m


@gluon.jit
def _count_valid_8keys(ks):
    """Count non-empty hash-table slots across an 8-key tuple."""
    cnt = (ks[0] != _EMPTY_HASH_KEY).to(gl.uint32)
    for s in gl.static_range(1, 8):
        cnt = cnt + (ks[s] != _EMPTY_HASH_KEY).to(gl.uint32)
    return cnt


@gluon.jit
def _store_union_8slots(
    out_blk_ptr,
    out_mask_ptr,
    out_base,
    cur_gid,
    ks,
    ms,
    overflow,
    u_cap,
    lo_b,
    hi_b,
    G_Q: gl.constexpr,
    MASK_WORDS: gl.constexpr,
    HAS_WIN_LEFT: gl.constexpr,
    HAS_WIN_RIGHT: gl.constexpr,
):
    """Compact 8 hash-table slots into global union block + mask buffers and return next gid."""
    HAS_WIN: gl.constexpr = HAS_WIN_LEFT or HAS_WIN_RIGHT
    for s in gl.static_range(8):
        kv = ks[s]
        mv = ms[s]
        is_v = kv != _EMPTY_HASH_KEY
        do_st = is_v & (~overflow) & (cur_gid < u_cap)
        blk_out = (kv >> 5).to(gl.int32)
        safe_g = gl.where(do_st, cur_gid, 0)
        gl.store(out_blk_ptr + out_base + safe_g, blk_out, mask=do_st)
        m_base = (out_base + safe_g) * MASK_WORDS
        if MASK_WORDS == 2:
            if HAS_WIN:
                t0 = blk_out * 4
                m01 = (
                    mv & _tok_win_mask_u32(t0 + 0, lo_b, hi_b, HAS_WIN_LEFT, HAS_WIN_RIGHT, G_Q)
                ) | (
                    (mv & _tok_win_mask_u32(t0 + 1, lo_b, hi_b, HAS_WIN_LEFT, HAS_WIN_RIGHT, G_Q))
                    << 16
                )
                m23 = (
                    mv & _tok_win_mask_u32(t0 + 2, lo_b, hi_b, HAS_WIN_LEFT, HAS_WIN_RIGHT, G_Q)
                ) | (
                    (mv & _tok_win_mask_u32(t0 + 3, lo_b, hi_b, HAS_WIN_LEFT, HAS_WIN_RIGHT, G_Q))
                    << 16
                )
            else:
                m01 = mv | (mv << 16)
                m23 = m01
            gl.store(out_mask_ptr + m_base + 0, m01.to(gl.int32), mask=do_st)
            gl.store(out_mask_ptr + m_base + 1, m23.to(gl.int32), mask=do_st)
        elif HAS_WIN:
            t0 = blk_out * 4
            for j in gl.static_range(4):
                mj = mv & _tok_win_mask_u32(t0 + j, lo_b, hi_b, HAS_WIN_LEFT, HAS_WIN_RIGHT, G_Q)
                gl.store(out_mask_ptr + m_base + j, mj.to(gl.int32), mask=do_st)
        else:
            mv_i32 = mv.to(gl.int32)
            for j in gl.static_range(4):
                gl.store(out_mask_ptr + m_base + j, mv_i32, mask=do_st)
        cur_gid = cur_gid + is_v.to(gl.int64)
    return cur_gid


__all__ = [
    "_EMPTY_HASH_KEY",
    "_compute_union_window_bounds",
    "_count_valid_8keys",
    "_load_union_item",
    "_resolve_union_max_valid_blk",
    "_store_union_8slots",
    "_tok_win_mask_u32",
]
