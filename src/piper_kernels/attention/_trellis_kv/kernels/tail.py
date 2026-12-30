"""Pure shared Triton GPU FlashAttention kernel for Trellis KV live unfrozen tail."""

# Triton JIT kernels use wide pointer signatures.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false, reportOptionalMemberAccess=false, reportUnboundVariable=false

from __future__ import annotations

import triton
import triton.language as tl

from ._primitives import LOG2E, _clamp_tail_bound, _finalize_lse, _log2_pow2


@triton.jit
def _load_sparse_tail_mask(
    tm_base,
    tm_sq,
    mask_words,
    tile_idx,
    n_in_tile,
    q_idx,
    m_valid,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    sparse_per_query: tl.constexpr,
    block_tokens: tl.constexpr,
):
    """Load the per-tile sparse live-tail bitmask without hoisting pointers across MMA."""
    log2_bt: tl.constexpr = _log2_pow2(block_tokens)
    blk0 = (tile_idx * block_n) >> log2_bt
    w0 = blk0 >> 5
    # Guard tail_mask loads behind scalar bounds checks so Triton does not software-
    # pipeline or hoist per-row 64-bit mask pointers across the D=256 MMA inner loop.
    if block_n <= 32 * block_tokens:
        blk_in_tile = n_in_tile if log2_bt == 0 else (n_in_tile >> log2_bt)
        bit_offs = ((blk0 + blk_in_tile) & 31).to(tl.uint32)
        if sparse_per_query:
            tm_w = tl.zeros((block_m,), dtype=tl.uint32)
            if w0 < mask_words:
                tm_w = tl.load(
                    tm_base + (tl.where(m_valid, q_idx, 0).to(tl.int64) * tm_sq + w0.to(tl.int64)),
                    mask=m_valid,
                    other=0,
                ).to(tl.uint32)
            in_sel_blk = ((tm_w[:, None] >> bit_offs[None, :]) & 1) != 0
        else:
            tm_w = tl.zeros((), dtype=tl.uint32)
            if w0 < mask_words:
                tm_w = tl.load(tm_base + w0.to(tl.int64)).to(tl.uint32)
            in_sel_blk = (((tm_w >> bit_offs) & 1) != 0)[None, :]
    else:
        tl.static_assert(block_n == 64 and block_tokens == 1)
        bit_offs = (n_in_tile & 31).to(tl.uint32)
        is_lo = n_in_tile < 32
        if sparse_per_query:
            tm_lo = tl.zeros((block_m,), dtype=tl.uint32)
            tm_hi = tl.zeros((block_m,), dtype=tl.uint32)
            if w0 < mask_words:
                tm_row_off = tl.where(m_valid, q_idx, 0).to(tl.int64) * tm_sq
                tm_lo = tl.load(
                    tm_base + (tm_row_off + w0.to(tl.int64)),
                    mask=m_valid,
                    other=0,
                ).to(tl.uint32)
                if (w0 + 1) < mask_words:
                    tm_hi = tl.load(
                        tm_base + (tm_row_off + (w0 + 1).to(tl.int64)),
                        mask=m_valid,
                        other=0,
                    ).to(tl.uint32)
            tm_w = tl.where(is_lo[None, :], tm_lo[:, None], tm_hi[:, None])
            in_sel_blk = ((tm_w >> bit_offs[None, :]) & 1) != 0
        else:
            tm_lo = tl.zeros((), dtype=tl.uint32)
            tm_hi = tl.zeros((), dtype=tl.uint32)
            if w0 < mask_words:
                tm_lo = tl.load(tm_base + w0.to(tl.int64)).to(tl.uint32)
                if (w0 + 1) < mask_words:
                    tm_hi = tl.load(tm_base + (w0 + 1).to(tl.int64)).to(tl.uint32)
            tm_w = tl.where(is_lo, tm_lo, tm_hi)
            in_sel_blk = (((tm_w >> bit_offs) & 1) != 0)[None, :]
    return in_sel_blk


@triton.jit
def trellis_kv_live_tail_attn_kernel(
    q_ptr,  # [B, seq_q, Hq, D] fp16/bf16
    tk_ptr,  # [B, tail_cap, Hkv, D] fp16/bf16
    tv_ptr,  # [B, tail_cap, Hkv, D] fp16/bf16
    tail_len_ptr,  # [B] int32
    tail_out_ptr,  # [B, H_eff, tail_split_k, m_real_tail, D] fp32
    tail_lse_ptr,  # [B, H_eff, tail_split_k, m_real_tail] fp32 (base-2 log)
    q_sb,
    q_sh,
    q_ss,
    tk_sb,
    tk_sh,
    tk_st,
    tv_sb,
    tv_sh,
    tv_st,
    seq_q,
    tail_cap,
    m_real_tail,
    tail_split_k,
    num_eff_heads,
    sm_scale,
    tail_left,
    tail_right,
    tail_mask_ptr,  # [B, (seq_q,) (Hkv,) mask_words] int32 (used when SPARSE_TAIL)
    tm_sb,
    tm_sh,
    tm_sq,
    mask_words,
    gqa: tl.constexpr,
    pack_gqa: tl.constexpr,
    has_left: tl.constexpr,
    has_right: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    head_dim: tl.constexpr,
    sparse_tail: tl.constexpr = False,
    sparse_per_head: tl.constexpr = False,
    sparse_per_query: tl.constexpr = False,
    block_tokens: tl.constexpr = 1,
):
    """Direct BF16/FP16 FlashAttention over live unfrozen tail with causal/window/sparse bounds."""
    m_block = tl.program_id(0).to(tl.int64)
    bh_eff = tl.program_id(1).to(tl.int64)
    split_id = tl.program_id(2).to(tl.int64)

    b = bh_eff // num_eff_heads
    h_eff = bh_eff % num_eff_heads
    h_kv = h_eff if pack_gqa else (h_eff // gqa)

    m_offs = (m_block * block_m).to(tl.int32) + tl.arange(0, block_m)
    d = tl.arange(0, head_dim)

    if pack_gqa:
        m_real = gqa * seq_q
        m_valid = m_offs < m_real
        g = m_offs // seq_q
        q_idx = m_offs % seq_q
        hq = h_kv.to(tl.int32) * gqa + g
        q_ptrs = (
            q_ptr
            + b * q_sb
            + hq[:, None].to(tl.int64) * q_sh
            + q_idx[:, None].to(tl.int64) * q_ss
            + d[None, :]
        )
    else:
        m_valid = m_offs < seq_q
        q_idx = m_offs
        q_ptrs = q_ptr + b * q_sb + h_eff * q_sh + q_idx[:, None].to(tl.int64) * q_ss + d[None, :]

    q_blk = tl.load(q_ptrs, mask=m_valid[:, None], other=0.0)

    zero64 = tl.zeros((), dtype=tl.int64)
    active_tail = tl.maximum(0, tl.minimum(tl.load(tail_len_ptr + b).to(tl.int32), tail_cap))
    active_tail64 = active_tail.to(tl.int64)
    seq_q64 = zero64 + seq_q
    q_idx64 = q_idx.to(tl.int64)
    min_q_in_blk = zero64 if pack_gqa else (m_block * block_m)
    max_q_in_blk = (
        (seq_q64 - 1) if pack_gqa else tl.minimum(seq_q64 - 1, (m_block + 1) * block_m - 1)
    )
    window_span = active_tail64 + seq_q64

    if has_left:
        k_lo, eff_left = _clamp_tail_bound(
            active_tail64, seq_q64, q_idx64, tail_left, window_span, -1
        )
        cta_lo = tl.maximum(0, active_tail64 - seq_q64 + min_q_in_blk - eff_left)
    else:
        cta_lo = zero64

    if has_right:
        k_hi, eff_right = _clamp_tail_bound(
            active_tail64, seq_q64, q_idx64, tail_right, window_span, 1
        )
        cta_hi = tl.minimum(active_tail64 - 1, active_tail64 - seq_q64 + max_q_in_blk + eff_right)
    else:
        cta_hi = active_tail64 - 1

    tile_lo = (cta_lo // block_n).to(tl.int32)
    tile_hi = tl.where(cta_lo <= cta_hi, ((cta_hi // block_n) + 1).to(tl.int32), tile_lo)
    num_tiles = tl.maximum(0, tile_hi - tile_lo)
    tiles_per_split = (num_tiles + tail_split_k - 1) // tail_split_k
    t_start = tile_lo + split_id.to(tl.int32) * tiles_per_split
    t_end = tl.minimum(t_start + tiles_per_split, tile_hi)

    tk_base = tk_ptr + b * tk_sb + h_kv * tk_sh
    tv_base = tv_ptr + b * tv_sb + h_kv * tv_sh
    if sparse_tail:
        tm_base = tail_mask_ptr + b * tm_sb + (h_kv * tm_sh if sparse_per_head else 0)

    m_i = tl.full((block_m,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((block_m,), dtype=tl.float32)
    acc = tl.zeros((block_m, head_dim), dtype=tl.float32)
    scale_log2 = sm_scale * LOG2E

    # For bm=16, bn=32, D=256 per-query sparse tail, factoring the scalar tile advance out of
    # the 64-bit token-stride multiply cuts ~31 regs on SM120 without hurting wider bm=32/AMD tiles.
    factor_tile_ptr: tl.constexpr = (
        sparse_tail
        and sparse_per_query
        and (head_dim == 256)
        and (block_m == 16)
        and (block_n == 32)
    )
    for tile_idx in range(t_start, t_end):
        n_in_tile = tl.arange(0, block_n)
        t0 = tile_idx * block_n
        n_offs = t0 + n_in_tile
        n_in_bounds = n_offs < active_tail
        if factor_tile_ptr:
            t0_64 = t0.to(tl.int64)
            n_row_off = n_in_tile.to(tl.int64)[:, None]
            k_ptrs = (tk_base + t0_64 * tk_st) + n_row_off * tk_st + d[None, :]
            v_ptrs = (tv_base + t0_64 * tv_st) + n_row_off * tv_st + d[None, :]
        else:
            n_offs64 = n_offs.to(tl.int64)
            k_ptrs = tk_base + n_offs64[:, None] * tk_st + d[None, :]
            v_ptrs = tv_base + n_offs64[:, None] * tv_st + d[None, :]
        k_blk = tl.load(k_ptrs, mask=n_in_bounds[:, None], other=0.0)
        v_blk = tl.load(v_ptrs, mask=n_in_bounds[:, None], other=0.0)
        qk = tl.dot(q_blk, tl.trans(k_blk), out_dtype=tl.float32) * scale_log2
        valid = n_in_bounds[None, :]
        if has_left:
            valid = valid & (n_offs[None, :] >= k_lo[:, None])
        if has_right:
            valid = valid & (n_offs[None, :] <= k_hi[:, None])
        if sparse_tail:
            in_sel_blk = _load_sparse_tail_mask(
                tm_base,
                tm_sq,
                mask_words,
                tile_idx,
                n_in_tile,
                q_idx,
                m_valid,
                block_m,
                block_n,
                sparse_per_query,
                block_tokens,
            )
            if block_tokens > 1:
                if has_right:
                    eff_hi_p1 = tl.minimum(k_hi, active_tail - 1) + 1
                    in_open_tail = n_offs[None, :] >= (eff_hi_p1 & (-block_tokens))[:, None]
                else:
                    in_open_tail = (n_offs >= (active_tail & (-block_tokens)))[None, :]
                valid = valid & (in_sel_blk | in_open_tail)
            else:
                valid = valid & in_sel_blk
        qk = tl.where(valid, qk, -float("inf"))

        tile_max = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, tile_max)
        has_valid = m_new > -float("inf")
        safe_m_new = tl.where(has_valid, m_new, 0.0)
        alpha = tl.where(has_valid & (m_i > -float("inf")), tl.math.exp2(m_i - safe_m_new), 0.0)
        p = tl.where(valid, tl.math.exp2(qk - safe_m_new[:, None]), 0.0)
        acc = acc * alpha[:, None]
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = tl.dot(p.to(q_blk.dtype), v_blk, acc=acc, out_dtype=tl.float32)
        m_i = m_new

    inv_l, lse_blk = _finalize_lse(m_i, l_i)
    out_blk = acc * inv_l[:, None]

    # Recompute row coordinates after the MMA loop with an epilogue-only m_real_tail arg so
    # LLVM cannot CSE-hoist ep_valid across the MMA loop on CUDA (0 spills on sm120 d256 unpack).
    ep_m = (m_block * block_m).to(tl.int32) + tl.arange(0, block_m)
    ep_valid = ep_m < m_real_tail
    out_base = (bh_eff * tail_split_k + split_id) * m_real_tail
    tl.store(
        tail_out_ptr + (out_base + ep_m[:, None].to(tl.int64)) * head_dim + d[None, :],
        out_blk,
        mask=ep_valid[:, None],
    )
    tl.store(tail_lse_ptr + out_base + ep_m.to(tl.int64), lse_blk, mask=ep_valid)


__all__ = ["trellis_kv_live_tail_attn_kernel"]
