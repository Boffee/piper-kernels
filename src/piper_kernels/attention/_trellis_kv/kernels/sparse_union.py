"""Pure shared Triton GPU sparse block-union builder kernel for Trellis KV."""

# Triton JIT kernels use uppercase constexpr conventions and wide pointer signatures.
# ruff: noqa: N803, N806, PLR0912, PLR0915
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false, reportOptionalMemberAccess=false, reportUnboundVariable=false

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def _combine_seg_or(g_l, m_l, g_r, m_r):
    """Associative segmented bitwise OR over monotonic group IDs."""
    return g_r, tl.where(g_l == g_r, m_l | m_r, m_r)


@triton.jit
def _tok_win_mask_i32(
    t,
    lo_b,
    hi_b,
    HAS_WIN_LEFT: tl.constexpr,
    HAS_WIN_RIGHT: tl.constexpr,
    G_Q: tl.constexpr = 16,
):
    """Return G_Q-bit query-validity mask for token position ``t`` within ``[lo_b+q, hi_b+q]``."""
    if G_Q <= 16:
        m = tl.full(t.shape, 0xFFFF, dtype=tl.uint32)
        if HAS_WIN_LEFT:
            k_max = tl.maximum(0, tl.minimum(16, t - lo_b + 1)).to(tl.uint32)
            m = m & ((1 << k_max) - 1)
        if HAS_WIN_RIGHT:
            k_min = tl.maximum(0, tl.minimum(16, t - hi_b)).to(tl.uint32)
            m = m & ((0xFFFF << k_min) & 0xFFFF)
        return m
    FULL: tl.constexpr = 0xFFFFFFFF if G_Q == 32 else ((1 << G_Q) - 1)
    m = tl.full(t.shape, FULL, dtype=tl.uint32)
    if HAS_WIN_LEFT:
        k_max = tl.maximum(0, tl.minimum(32, t - lo_b + 1)).to(tl.uint64)
        m = m & ((tl.full(t.shape, 1, dtype=tl.uint64) << k_max) - 1).to(tl.uint32)
    if HAS_WIN_RIGHT:
        k_min = tl.maximum(0, tl.minimum(32, t - hi_b)).to(tl.uint64)
        m = m & (tl.full(t.shape, 0xFFFFFFFF, dtype=tl.uint64) << k_min).to(tl.uint32)
    return m


@triton.jit
def trellis_kv_sparse_block_union_kernel(
    bt_ptr,  # [B, (seq_q,) (Hkv,) max_blocks] int32
    nb_ptr,  # [B, (seq_q,)] int32
    q_offsets_ptr,  # [B] int32 (used when HAS_Q_OFFSETS)
    out_blk_ptr,  # [B, (Hkv,) n_groups, u_cap] int32
    out_mask_ptr,  # [B, (Hkv,) n_groups, u_cap, 2] int32 (packed 4x uint16 per-token masks)
    out_cnt_ptr,  # [B, (Hkv,) n_groups] int32 (-1 on overflow > u_cap)
    bt_sb,
    bt_sh,
    bt_sq,
    nb_sb,
    nb_sq,
    seq_q,
    max_blocks,
    max_valid_blk,
    u_cap,
    win_left,
    win_right,
    q_offset_scalar,
    num_pages_ptr,
    max_pages,
    G_Q: tl.constexpr,
    N_PAD: tl.constexpr,
    SPARSE_PER_HEAD: tl.constexpr,
    SPARSE_PER_QUERY: tl.constexpr,
    H_KV: tl.constexpr,
    HAS_Q_OFFSETS: tl.constexpr,
    HAS_WIN_LEFT: tl.constexpr,
    HAS_WIN_RIGHT: tl.constexpr,
    BLKS4_PER_PAGE: tl.constexpr = 16,
    HAS_FROZEN_PAGE_CAP: tl.constexpr = False,
):
    """Build exact duplicate-preserving block unions and per-token query bitmasks.

    When ``SPARSE_PER_QUERY`` is True, each valid block ``0 <= blk < max_valid_blk`` (with
    ``max_valid_blk <= 2^27``) is packed as ``(blk << 4) | q_loc``, sorted, and merged into
    union entries preserving exact per-query multiset multiplicity. Groups exceeding ``u_cap``
    emit ``out_cnt = -1`` for zero-sync fallback. When ``SPARSE_PER_QUERY`` is False, shared
    blocks are copied directly without sorting so causal/sliding windows fold into per-token
    ``uint16`` masks identically. Each output block stores two ``int32`` words packing four
    per-token ``uint16`` query bitmasks ``(tok0 | tok1<<16, tok2 | tok3<<16)``.
    """
    pid_g = tl.program_id(0).to(tl.int64)
    bh = tl.program_id(1).to(tl.int64)
    n_groups = tl.num_programs(0).to(tl.int64)
    MASK_WORDS: tl.constexpr = 4 if G_Q > 16 else 2
    if SPARSE_PER_HEAD:
        b = bh // H_KV
        h = bh % H_KV
    else:
        b = bh
        h = tl.zeros((), dtype=tl.int64)

    q0 = pid_g.to(tl.int32) * G_Q
    idx = tl.arange(0, N_PAD)

    HAS_WIN: tl.constexpr = HAS_WIN_LEFT or HAS_WIN_RIGHT
    zero32 = tl.zeros((), dtype=tl.int32)
    if HAS_WIN:
        zero64 = tl.zeros((), dtype=tl.int64)
        lim64 = zero64 + 0x3FFFFFFF
        q_base = (
            tl.load(q_offsets_ptr + b).to(tl.int64) if HAS_Q_OFFSETS else (zero64 + q_offset_scalar)
        )
        q0_64 = q0.to(tl.int64)
        if HAS_WIN_LEFT:
            wl64 = zero64 + win_left
            # Exact clamp of (q_base + q0 - wl64) to [-32, 0x3FFFFFFF] without int64 overflow.
            d_pos = tl.minimum(q_base - wl64, lim64) + q0_64
            g_neg = q_base + q0_64
            g_neg_c = tl.maximum(g_neg, zero64 - 33)
            lo_neg = tl.where(wl64 > (g_neg_c + 32), zero64 - 32, g_neg - wl64)
            lo_64 = tl.where(q_base >= 0, d_pos, lo_neg)
            lo_b = tl.maximum(-32, tl.minimum(0x3FFFFFFF, lo_64)).to(tl.int32)
        else:
            lo_b = zero32
        if HAS_WIN_RIGHT:
            wr64 = zero64 + win_right
            # Exact clamp of (q_base + q0 + wr64) to [-32, 0x3FFFFFFF] without int64 overflow.
            g_hi = tl.minimum(tl.minimum(q_base, lim64) + q0_64, lim64)
            hi_raw = tl.where(g_hi >= 0, g_hi + tl.minimum(wr64, lim64 - g_hi), g_hi + wr64)
            hi_b = tl.maximum(-32, tl.minimum(0x3FFFFFFF, hi_raw)).to(tl.int32)
        else:
            hi_b = zero32
    else:
        lo_b = zero32
        hi_b = zero32

    out_base = (bh * n_groups + pid_g) * u_cap
    eff_max_valid_blk = (
        tl.maximum(0, tl.minimum(tl.load(num_pages_ptr + b).to(tl.int32), max_pages))
        * BLKS4_PER_PAGE
        if HAS_FROZEN_PAGE_CAP
        else max_valid_blk
    )
    if SPARSE_PER_QUERY:
        q_loc = idx // max_blocks
        slot = idx % max_blocks
        q_abs = q0 + q_loc
        in_q = (q_loc < G_Q) & (q_abs < seq_q)

        nb = tl.load(
            nb_ptr + b * nb_sb + tl.where(in_q, q_abs, 0).to(tl.int64) * nb_sq,
            mask=in_q,
            other=0,
        ).to(tl.int32)
        nb = tl.maximum(0, tl.minimum(nb, max_blocks))
        valid_slot = in_q & (slot < nb)

        bt_off = (
            b * bt_sb
            + (h * bt_sh if SPARSE_PER_HEAD else 0)
            + tl.where(valid_slot, q_abs, 0).to(tl.int64) * bt_sq
            + tl.where(valid_slot, slot, 0).to(tl.int64)
        )
        blk = tl.load(bt_ptr + bt_off, mask=valid_slot, other=-1).to(tl.int32)
        valid = valid_slot & (blk >= 0) & (blk < eff_max_valid_blk)
        if HAS_WIN:
            t0_in = blk * 4
            if HAS_WIN_LEFT:
                valid = valid & ((t0_in + 3) >= (lo_b + q_loc))
            if HAS_WIN_RIGHT:
                valid = valid & (t0_in <= (hi_b + q_loc))

        SENTINEL: tl.constexpr = 0xFFFFFFFF
        key = tl.where(valid, ((blk.to(tl.uint32) << 4) | q_loc.to(tl.uint32)), SENTINEL)
        s_key = tl.sort(key, dim=0)

        s_valid = s_key != SENTINEL
        s_blk = (s_key >> 4).to(tl.int32)
        s_qloc = (s_key & 15).to(tl.uint32)

        prev_key = tl.gather(s_key, tl.maximum(idx - 1, 0), axis=0)
        prev_blk = (prev_key >> 4).to(tl.int32)
        # Start a new union entry on first element, block change, or duplicate (same blk & q_loc).
        is_new = s_valid & ((idx == 0) | (s_blk != prev_blk) | (s_key == prev_key))

        grp_id = tl.cumsum(is_new.to(tl.int32), axis=0) - 1
        grp_key = tl.where(s_valid, grp_id, -1)
        bit_mask = tl.where(s_valid, (1 << s_qloc).to(tl.uint32), 0)

        _, grp_mask = tl.associative_scan(
            (grp_key, bit_mask), axis=0, combine_fn=_combine_seg_or, reverse=True
        )

        total_u = tl.sum(is_new.to(tl.int32), axis=0)
        overflow = total_u > u_cap
        do_store = is_new & (~overflow) & (grp_id < u_cap)
        safe_gid = tl.where(do_store, grp_id, 0).to(tl.int64)
        out_cnt_val = tl.where(overflow, -1, total_u)
    else:
        nb = tl.maximum(0, tl.minimum(tl.load(nb_ptr + b * nb_sb).to(tl.int32), max_blocks))
        in_s = idx < nb
        bt_off = (
            b * bt_sb + (h * bt_sh if SPARSE_PER_HEAD else 0) + tl.where(in_s, idx, 0).to(tl.int64)
        )
        s_blk = tl.load(bt_ptr + bt_off, mask=in_s, other=-1).to(tl.int32)
        valid = in_s & (s_blk >= 0) & (s_blk < eff_max_valid_blk)
        rem_q = tl.maximum(0, tl.minimum(G_Q, seq_q - q0)).to(tl.uint64)
        rem_mask = ((tl.full((), 1, dtype=tl.uint64) << rem_q) - 1).to(tl.uint32)
        grp_mask = tl.where(valid, rem_mask, 0)
        do_store = in_s
        safe_gid = tl.where(in_s, idx, 0).to(tl.int64)
        out_cnt_val = nb

    tl.store(out_cnt_ptr + bh * n_groups + pid_g, out_cnt_val)
    tl.store(out_blk_ptr + out_base + safe_gid, s_blk, mask=do_store)
    m_base = (out_base + safe_gid) * MASK_WORDS
    if MASK_WORDS == 2:
        if HAS_WIN:
            t0 = s_blk * 4
            m01 = (
                grp_mask & _tok_win_mask_i32(t0 + 0, lo_b, hi_b, HAS_WIN_LEFT, HAS_WIN_RIGHT, G_Q)
            ) | (
                (grp_mask & _tok_win_mask_i32(t0 + 1, lo_b, hi_b, HAS_WIN_LEFT, HAS_WIN_RIGHT, G_Q))
                << 16
            )
            tl.store(out_mask_ptr + m_base + 0, m01.to(tl.int32), mask=do_store)
            m23 = (
                grp_mask & _tok_win_mask_i32(t0 + 2, lo_b, hi_b, HAS_WIN_LEFT, HAS_WIN_RIGHT, G_Q)
            ) | (
                (grp_mask & _tok_win_mask_i32(t0 + 3, lo_b, hi_b, HAS_WIN_LEFT, HAS_WIN_RIGHT, G_Q))
                << 16
            )
            tl.store(out_mask_ptr + m_base + 1, m23.to(tl.int32), mask=do_store)
        else:
            m01 = (grp_mask | (grp_mask << 16)).to(tl.int32)
            tl.store(out_mask_ptr + m_base + 0, m01, mask=do_store)
            tl.store(out_mask_ptr + m_base + 1, m01, mask=do_store)
    elif HAS_WIN:
        t0 = s_blk * 4
        for j in tl.static_range(4):
            mj = (
                grp_mask & _tok_win_mask_i32(t0 + j, lo_b, hi_b, HAS_WIN_LEFT, HAS_WIN_RIGHT, G_Q)
            ).to(tl.int32)
            tl.store(out_mask_ptr + m_base + j, mj, mask=do_store)
    else:
        gm_i32 = grp_mask.to(tl.int32)
        for j in tl.static_range(4):
            tl.store(out_mask_ptr + m_base + j, gm_i32, mask=do_store)


__all__ = ["trellis_kv_sparse_block_union_kernel"]
