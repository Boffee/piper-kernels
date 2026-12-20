"""Shared Gluon window-bounds, page-cap, and hash-table union helpers for Trellis KV."""

# Gluon JIT helpers use wide pointer signatures, and
# untyped Gluon tensor locals.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false, reportOptionalMemberAccess=false, reportUnboundVariable=false

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

_ID_SHARED = gl.constexpr(gl.SwizzledSharedLayout(1, 1, 1, [0]))
_EMPTY_HASH_KEY = gl.constexpr(0xFFFFFFFF)


@gluon.constexpr_function
def _log2_pow2(n: int) -> int:
    """Return exact integer ``log2(n)`` for a positive power-of-2 constexpr ``n``."""
    return int(n).bit_length() - 1


@gluon.jit
def _resolve_eff_max_pages(
    num_pages_ptr,
    b,
    max_pages,
    is_sparse: gl.constexpr,
    has_frozen_page_cap: gl.constexpr,
):
    """Clamp frozen logical page limit to ``num_pages[b]`` in sparse mode when capped."""
    return (
        gl.maximum(0, gl.minimum(gl.load(num_pages_ptr + b.to(gl.int64)).to(gl.int32), max_pages))
        if (is_sparse and has_frozen_page_cap)
        else max_pages
    )


@gluon.jit
def _compute_sparse_window_bounds(
    b,
    q_idx,
    q_offsets_ptr,
    q_offset_scalar,
    window_left,
    window_right,
    has_sparse_window: gl.constexpr,
    has_q_offsets: gl.constexpr,
    has_win_left: gl.constexpr,
    has_win_right: gl.constexpr,
    block_tokens: gl.constexpr = 1,
):
    """Compute ``(blk_lo, rem_lo, blk_hi, rem_hi)`` int32 bounds for MODE 0 sparse windows."""
    zero32 = gl.zeros((), dtype=gl.int32)
    if not has_sparse_window:
        return zero32, zero32, zero32, zero32

    log2_bt: gl.constexpr = _log2_pow2(block_tokens)
    zero64 = gl.zeros((), dtype=gl.int64)
    q_off64 = (
        gl.load(q_offsets_ptr + b.to(gl.int64)).to(gl.int64)
        if has_q_offsets
        else (zero64 + q_offset_scalar)
    )
    q_idx64 = q_idx.to(gl.int64)
    max_blk64 = zero64 + 0x7FFFFFFF
    max_tok64 = (max_blk64 << log2_bt) | (block_tokens - 1)

    if has_win_left:
        wl64 = zero64 + window_left
        # Subtract wl64 before adding q_idx64 when q_off64 >= 0 so q_off64 near INT64_MAX
        # never wraps; add q_idx64 first when q_off64 < 0 so q_off64 near INT64_MIN never wraps.
        d_nonneg = gl.minimum(q_off64 - wl64, max_tok64 + 1) + q_idx64
        q_neg = q_off64 + q_idx64
        d_neg = gl.where(q_neg <= 0, zero64, q_neg - wl64)
        k_lo64 = gl.where(q_off64 >= 0, d_nonneg, d_neg)
        lo_clamped = gl.maximum(zero64, k_lo64)
        lo_oob = k_lo64 > max_tok64
        sp_blk_lo = gl.where(
            lo_oob, max_blk64, lo_clamped if log2_bt == 0 else (lo_clamped >> log2_bt)
        ).to(gl.int32)
        sp_rem_lo = gl.where(
            lo_oob,
            zero64 + block_tokens,
            zero64 if block_tokens == 1 else (lo_clamped & (block_tokens - 1)),
        ).to(gl.int32)
    else:
        sp_blk_lo = zero32
        sp_rem_lo = zero32

    if has_win_right:
        wr64 = zero64 + window_right
        # Clamp q_off64 before adding q_idx64 so q_off64 near INT64_MAX never wraps, and
        # handle negative q_pos_hi separately so max_tok64 - q_pos_hi never overflows int64.
        q_pos_hi = gl.minimum(q_off64, max_tok64 + 1) + q_idx64
        hi_above_max = q_pos_hi > max_tok64
        k_hi_nonneg = gl.where(
            hi_above_max | (wr64 >= (max_tok64 - gl.maximum(zero64, q_pos_hi))),
            max_tok64,
            q_pos_hi + wr64,
        )
        k_hi64 = gl.where(q_pos_hi >= 0, k_hi_nonneg, gl.minimum(max_tok64, q_pos_hi + wr64))
        hi_neg = k_hi64 < 0
        hi_clamped = gl.maximum(zero64, k_hi64)
        sp_blk_hi = gl.where(
            hi_neg, zero64 - 1, hi_clamped if log2_bt == 0 else (hi_clamped >> log2_bt)
        ).to(gl.int32)
        sp_rem_hi = gl.where(
            hi_neg,
            zero64 - 1,
            zero64 if block_tokens == 1 else (hi_clamped & (block_tokens - 1)),
        ).to(gl.int32)
    else:
        sp_blk_hi = zero32
        sp_rem_hi = zero32

    return sp_blk_lo, sp_rem_lo, sp_blk_hi, sp_rem_hi


@gluon.jit
def _apply_sparse_window_mask(
    blk_ok,
    blk_nn,
    tok_in_blk,
    sp_blk_lo,
    sp_rem_lo,
    sp_blk_hi,
    sp_rem_hi,
    has_sparse_window: gl.constexpr,
    has_win_left: gl.constexpr,
    has_win_right: gl.constexpr,
    block_tokens: gl.constexpr = 1,
):
    """Filter ``blk_ok`` against MODE 0 sparse window bounds ``(blk_lo/rem_lo, blk_hi/rem_hi)``."""
    if has_sparse_window:
        if has_win_left:
            blk_ok = blk_ok & (
                (blk_nn > sp_blk_lo) | ((blk_nn == sp_blk_lo) & (tok_in_blk >= sp_rem_lo))
            )
        if has_win_right:
            if block_tokens == 1:
                blk_ok = blk_ok & (blk_nn <= sp_blk_hi)
            else:
                blk_ok = blk_ok & (
                    (blk_nn < sp_blk_hi) | ((blk_nn == sp_blk_hi) & (tok_in_blk <= sp_rem_hi))
                )
    return blk_ok


@gluon.jit
def _resolve_union_max_valid_blk(
    num_pages_ptr,
    b,
    max_pages,
    max_valid_blk,
    blks_per_page: gl.constexpr,
    has_frozen_page_cap: gl.constexpr,
):
    """Return effective upper bound on frozen sparse block IDs for sparse union building."""
    return (
        gl.maximum(0, gl.minimum(gl.load(num_pages_ptr + b.to(gl.int64)).to(gl.int32), max_pages))
        * blks_per_page
        if has_frozen_page_cap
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
    has_q_offsets: gl.constexpr,
    has_win_left: gl.constexpr,
    has_win_right: gl.constexpr,
):
    """Clamp group-0 window bounds ``(lo_b, hi_b)`` to ``[-32, 2^30-1]`` without int64 overflow."""
    zero32 = gl.zeros((), dtype=gl.int32)
    if not (has_win_left or has_win_right):
        return zero32, zero32
    zero64 = gl.zeros((), dtype=gl.int64)
    lim64 = zero64 + 0x3FFFFFFF
    q_base = (
        gl.load(q_offsets_ptr + b).to(gl.int64) if has_q_offsets else (zero64 + q_offset_scalar)
    )
    q0_64 = q0.to(gl.int64)
    if has_win_left:
        wl64 = zero64 + win_left
        d_pos = gl.minimum(q_base - wl64, lim64) + q0_64
        g_neg = q_base + q0_64
        g_neg_c = gl.maximum(g_neg, zero64 - 33)
        lo_neg = gl.where(wl64 > (g_neg_c + 32), zero64 - 32, g_neg - wl64)
        lo_64 = gl.where(q_base >= 0, d_pos, lo_neg)
        lo_b = gl.maximum(-32, gl.minimum(0x3FFFFFFF, lo_64)).to(gl.int32)
    else:
        lo_b = zero32
    if has_win_right:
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
    g_q: gl.constexpr,
    has_win_left: gl.constexpr,
    has_win_right: gl.constexpr,
    block_tokens: gl.constexpr = 1,
    has_num_blocks: gl.constexpr = True,
):
    """Load, validate, and window-filter one ``(q_loc, slot)`` sparse block route."""
    q_abs = q0 + q_loc
    in_q = (q_loc < g_q) & (q_abs < seq_q)
    if has_num_blocks:
        nb = gl.load(
            nb_b_base + gl.where(in_q, q_abs, 0).to(gl.int64) * nb_sq, mask=in_q, other=0
        ).to(gl.int32)
        nb = gl.maximum(0, gl.minimum(nb, max_blocks))
        valid_slot = in_q & (slot < nb)
    else:
        valid_slot = in_q
    blk = gl.load(
        bt_bh_base
        + gl.where(valid_slot, q_abs, 0).to(gl.int64) * bt_sq
        + gl.where(valid_slot, slot, 0).to(gl.int64),
        mask=valid_slot,
        other=-1,
    ).to(gl.int32)
    valid = valid_slot & (blk >= 0) & (blk < max_valid_blk)
    if has_win_left or has_win_right:
        t0_in = blk if block_tokens == 1 else (blk * block_tokens)
        if has_win_left:
            valid = valid & ((t0_in + (block_tokens - 1)) >= (lo_b + q_loc))
        if has_win_right:
            valid = valid & (t0_in <= (hi_b + q_loc))
    key = blk.to(gl.uint32) << 5
    q_bit = one_v << q_loc.to(gl.uint32)
    return valid.to(gl.uint32), key, q_bit


@gluon.jit
def _tok_win_mask_u32(
    tok_abs,
    lo_b,
    hi_b,
    has_win_left: gl.constexpr,
    has_win_right: gl.constexpr,
    g_q: gl.constexpr,
):
    """Return G_Q-bit query-validity mask for token position ``tok_abs`` in ``[lo_b+q, hi_b+q]``."""
    full: gl.constexpr = 0xFFFFFFFF if g_q == 32 else ((1 << g_q) - 1)
    layout: gl.constexpr = tok_abs.type.layout
    m = gl.full(tok_abs.shape, full, dtype=gl.uint32, layout=layout)
    if has_win_left:
        sh_l = gl.maximum(0, gl.minimum(tok_abs - lo_b + 1, 32)).to(gl.uint64)
        mask_l = ((gl.full(tok_abs.shape, 1, dtype=gl.uint64, layout=layout) << sh_l) - 1).to(
            gl.uint32
        )
        m = m & mask_l
    if has_win_right:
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
    g_q: gl.constexpr,
    has_win_left: gl.constexpr,
    has_win_right: gl.constexpr,
    block_tokens: gl.constexpr = 1,
):
    """Compact 8 hash-table slots into global union block + per-token uint32 mask buffers."""
    has_win: gl.constexpr = has_win_left or has_win_right
    for s in gl.static_range(8):
        kv = ks[s]
        mv = ms[s]
        is_v = kv != _EMPTY_HASH_KEY
        do_st = is_v & (~overflow) & (cur_gid < u_cap)
        blk_out = (kv >> 5).to(gl.int32)
        safe_g = gl.where(do_st, cur_gid, 0)
        gl.store(out_blk_ptr + out_base + safe_g, blk_out, mask=do_st)
        m_base = (out_base + safe_g) * block_tokens
        if has_win:
            t0 = blk_out if block_tokens == 1 else (blk_out * block_tokens)
            for j in gl.static_range(block_tokens):
                mj = mv & _tok_win_mask_u32(t0 + j, lo_b, hi_b, has_win_left, has_win_right, g_q)
                gl.store(out_mask_ptr + m_base + j, mj.to(gl.int32), mask=do_st)
        else:
            mv_i32 = mv.to(gl.int32)
            for j in gl.static_range(block_tokens):
                gl.store(out_mask_ptr + m_base + j, mv_i32, mask=do_st)
        cur_gid = cur_gid + is_v.to(gl.int64)
    return cur_gid
