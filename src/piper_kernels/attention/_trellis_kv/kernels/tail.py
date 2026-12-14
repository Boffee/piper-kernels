"""Pure shared Triton GPU FlashAttention kernel for Trellis KV live unfrozen tail."""

# Triton JIT kernels use uppercase constexpr conventions and wide pointer signatures.
# ruff: noqa: N803, N806, PLR0912, PLR0915
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false, reportOptionalMemberAccess=false, reportUnboundVariable=false

from __future__ import annotations

import triton
import triton.language as tl

from ._primitives import LOG2E, _clamp_tail_bound, _finalize_lse


@triton.jit
def trellis_kv_live_tail_attn_kernel(
    q_ptr,  # [B, seq_q, Hq, D] fp16/bf16
    tk_ptr,  # [B, tail_cap, Hkv, D] fp16/bf16
    tv_ptr,  # [B, tail_cap, Hkv, D] fp16/bf16
    tail_len_ptr,  # [B] int32
    tail_out_ptr,  # [B, H_eff, tail_split_k, M_pad_tail, D] fp32
    tail_lse_ptr,  # [B, H_eff, tail_split_k, M_pad_tail] fp32 (base-2 log)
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
    M_pad_tail,
    tail_split_k,
    H_eff,
    sm_scale,
    tail_left,
    tail_right,
    tail_mask_ptr,  # [B, (seq_q,) (Hkv,) mask_words] int32 (used when SPARSE_TAIL)
    tm_sb,
    tm_sh,
    tm_sq,
    mask_words,
    GQA: tl.constexpr,
    PACK_GQA: tl.constexpr,
    HAS_LEFT: tl.constexpr,
    HAS_RIGHT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    D: tl.constexpr,
    SPARSE_TAIL: tl.constexpr = False,
    SPARSE_PER_HEAD: tl.constexpr = False,
    SPARSE_PER_QUERY: tl.constexpr = False,
):
    """Direct BF16/FP16 FlashAttention over live unfrozen tail with causal/window/sparse bounds."""
    m_block = tl.program_id(0).to(tl.int64)
    bh_eff = tl.program_id(1).to(tl.int64)
    split_id = tl.program_id(2).to(tl.int64)

    b = bh_eff // H_eff
    h_eff = bh_eff % H_eff
    h_kv = h_eff if PACK_GQA else (h_eff // GQA)

    m_offs = (m_block * BLOCK_M).to(tl.int32) + tl.arange(0, BLOCK_M)
    d = tl.arange(0, D)

    if PACK_GQA:
        M_real = GQA * seq_q
        m_valid = m_offs < M_real
        g = m_offs // seq_q
        q_idx = m_offs % seq_q
        hq = h_kv.to(tl.int32) * GQA + g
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
    min_q_in_blk = zero64 if PACK_GQA else (m_block * BLOCK_M)
    max_q_in_blk = (
        (seq_q64 - 1) if PACK_GQA else tl.minimum(seq_q64 - 1, (m_block + 1) * BLOCK_M - 1)
    )
    window_span = active_tail64 + seq_q64

    if HAS_LEFT:
        k_lo, eff_left = _clamp_tail_bound(
            active_tail64, seq_q64, q_idx64, tail_left, window_span, -1
        )
        cta_lo = tl.maximum(0, active_tail64 - seq_q64 + min_q_in_blk - eff_left)
    else:
        cta_lo = zero64

    if HAS_RIGHT:
        k_hi, eff_right = _clamp_tail_bound(
            active_tail64, seq_q64, q_idx64, tail_right, window_span, 1
        )
        cta_hi = tl.minimum(active_tail64 - 1, active_tail64 - seq_q64 + max_q_in_blk + eff_right)
    else:
        cta_hi = active_tail64 - 1

    tile_lo = (cta_lo // BLOCK_N).to(tl.int32)
    tile_hi = tl.where(cta_lo <= cta_hi, ((cta_hi // BLOCK_N) + 1).to(tl.int32), tile_lo)
    num_tiles = tl.maximum(0, tile_hi - tile_lo)
    tiles_per_split = (num_tiles + tail_split_k - 1) // tail_split_k
    t_start = tile_lo + split_id.to(tl.int32) * tiles_per_split
    t_end = tl.minimum(t_start + tiles_per_split, tile_hi)

    tk_base = tk_ptr + b * tk_sb + h_kv * tk_sh
    tv_base = tv_ptr + b * tv_sb + h_kv * tv_sh

    if SPARSE_TAIL:
        TILE_BLKS: tl.constexpr = BLOCK_N // 4
        tl.static_assert(TILE_BLKS <= 32)
        tm_base = tail_mask_ptr + b * tm_sb + (h_kv * tm_sh if SPARSE_PER_HEAD else 0)
        blk0 = t_start * TILE_BLKS
        w0 = blk0 >> 5
        sh = (blk0 & 31).to(tl.uint32)
        hi_sh = (32 - sh) & 31
        has_work = t_start < t_end
        if SPARSE_PER_QUERY:
            tm_row = tm_base + tl.where(m_valid, q_idx, 0).to(tl.int64) * tm_sq
            lo = tl.load(
                tm_row + w0,
                mask=m_valid & has_work & (w0 < mask_words),
                other=0,
            ).to(tl.uint32)
            hi = tl.load(
                tm_row + (w0 + 1),
                mask=m_valid & has_work & (sh != 0) & ((w0 + 1) < mask_words),
                other=0,
            ).to(tl.uint32)
        else:
            lo = tl.load(tm_base + w0, mask=has_work & (w0 < mask_words), other=0).to(tl.uint32)
            hi = tl.load(
                tm_base + (w0 + 1),
                mask=has_work & (sh != 0) & ((w0 + 1) < mask_words),
                other=0,
            ).to(tl.uint32)
        tm_word = (lo >> sh) | tl.where(sh != 0, hi << hi_sh, 0)

    m_i = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, D), dtype=tl.float32)
    scale_log2 = sm_scale * LOG2E

    for tile_idx in range(t_start, t_end):
        n_offs = tile_idx * BLOCK_N + tl.arange(0, BLOCK_N)
        n_offs64 = n_offs.to(tl.int64)
        n_in_bounds = n_offs < active_tail
        k_blk = tl.load(
            tk_base + n_offs64[:, None] * tk_st + d[None, :],
            mask=n_in_bounds[:, None],
            other=0.0,
        )
        v_blk = tl.load(
            tv_base + n_offs64[:, None] * tv_st + d[None, :],
            mask=n_in_bounds[:, None],
            other=0.0,
        )
        qk = tl.dot(q_blk, tl.trans(k_blk), out_dtype=tl.float32) * scale_log2
        valid = n_in_bounds[None, :]
        if HAS_LEFT:
            valid = valid & (n_offs[None, :] >= k_lo[:, None])
        if HAS_RIGHT:
            valid = valid & (n_offs[None, :] <= k_hi[:, None])
        if SPARSE_TAIL:
            bit_offs = ((tile_idx - t_start) * TILE_BLKS + (tl.arange(0, BLOCK_N) >> 2)).to(
                tl.uint32
            )
            if SPARSE_PER_QUERY:
                in_sel_blk = ((tm_word[:, None] >> bit_offs[None, :]) & 1) != 0
            else:
                in_sel_blk = (((tm_word >> bit_offs) & 1) != 0)[None, :]
            if HAS_RIGHT:
                eff_hi_p1 = tl.minimum(k_hi, active_tail - 1) + 1
                in_open_tail = n_offs[None, :] >= (eff_hi_p1 & (-4))[:, None]
            else:
                in_open_tail = (n_offs >= (active_tail & (-4)))[None, :]
            valid = valid & (in_sel_blk | in_open_tail)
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

    out_base = (bh_eff * tail_split_k + split_id) * M_pad_tail
    tl.store(tail_out_ptr + (out_base + m_offs[:, None].to(tl.int64)) * D + d[None, :], out_blk)
    tl.store(tail_lse_ptr + out_base + m_offs.to(tl.int64), lse_blk)


__all__ = ["trellis_kv_live_tail_attn_kernel"]
