"""Shared Triton kernels for uncentered Trellis KV freezing, query prep, tail, and LSE merge."""

# Triton JIT kernels use uppercase constexpr conventions and wide pointer signatures.
# ruff: noqa: N803, N806, PLR0912, PLR0915
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false, reportOptionalMemberAccess=false, reportUnboundVariable=false

from __future__ import annotations

from functools import cache

import torch
import triton
import triton.language as tl

from ._pool import (
    TRELLIS_KV_CODE_OFFSET,
    TRELLIS_KV_INV_CODE_SCALE,
    TRELLIS_KV_LCG_M1,
    TRELLIS_KV_MB_FIXED,
    TRELLIS_KV_STATE_BITS,
)

LOG2E: tl.constexpr = tl.constexpr(1.4426950408889634)
LN2: tl.constexpr = tl.constexpr(0.6931471805599453)
TRELLIS_KV_CSCALE = 0.5


def scale_mult_for_bpw(bpw: int) -> float:
    """Return the per-rate Viterbi target multiplier for ``bpw`` in ``2..6``."""
    return {2: 1.05, 3: 1.10, 4: 1.15, 5: 1.20, 6: 1.25}[bpw]


@cache
def get_v1_l11_codebook_h2(device: torch.device) -> torch.Tensor:
    """Build and cache the 2048-entry Fix8+Rnd half2 codebook table (8 KB) on ``device``."""
    with torch.inference_mode(False), torch.no_grad():
        st = torch.arange(1 << TRELLIS_KV_STATE_BITS, dtype=torch.int64, device="cpu")
        h0 = (st * TRELLIS_KV_LCG_M1) & 0xFFFFFFFF
        bsum = (h0 & 0xFF) + ((h0 >> 8) & 0xFF) + ((h0 >> 16) & 0xFF) + ((h0 >> 24) & 0xFF)
        q_int = ((bsum - TRELLIS_KV_CODE_OFFSET) * TRELLIS_KV_MB_FIXED + 128) >> 8
        q_f = q_int.to(torch.float32) * (TRELLIS_KV_INV_CODE_SCALE * TRELLIS_KV_CSCALE)
        q_h = q_f.to(torch.float16).view(torch.uint16).to(torch.int64)
        q_h2 = (q_h | (q_h << 16)).to(torch.uint32)
        return q_h2.to(device=device)


def compute_viterbi_slice_ctas(
    num_ctas: int, head_dim: int, cap: int, bpw: int, l2_budget_mb: int
) -> int:
    """Slice Viterbi backpointers to fit the L2 cache budget (aligned to 8 CTAs = 64 tokens)."""
    bp_bytes = 2 if bpw == 2 else (4 if bpw <= 4 else 8)
    bytes_per_cta = head_dim * cap * bp_bytes
    if num_ctas * bytes_per_cta <= l2_budget_mb * 1024 * 1024:
        return num_ctas
    max_ctas = (l2_budget_mb * 1024 * 1024) // bytes_per_cta
    max_ctas = max(512, (max_ctas // 8) * 8)
    return min(num_ctas, max_ctas)


@triton.jit
def _signed_hadamard_signs(d, D: tl.constexpr):
    """Deterministic SHA-256('piper-kernels/signed-hadamard/v1') sign vector for D=128 or D=256."""
    word_idx = d >> 5
    bit_idx = d & 31
    w = tl.where(word_idx == 0, 0xF62B39F3, 0x802576E6)
    w = tl.where(word_idx == 2, 0x910D4CFD, w)
    w = tl.where(word_idx == 3, 0x4F877B5A, w)
    if D == 256:
        w = tl.where(word_idx == 4, 0x259AFA6F, w)
        w = tl.where(word_idx == 5, 0xA414A619, w)
        w = tl.where(word_idx == 6, 0xA645CCC0, w)
        w = tl.where(word_idx == 7, 0x60F53CF1, w)
    return tl.where(((w >> bit_idx) & 1) != 0, 1.0, -1.0)


@triton.jit
def _wht_inreg_rows(x, ROWS: tl.constexpr, D: tl.constexpr):
    """Normalized in-register Walsh-Hadamard transform along D (128 or 256)."""
    x = tl.reshape(x, (ROWS, D // 2, 2))
    a, b = tl.split(x)
    x = tl.join(a + b, a - b)

    x = tl.reshape(x, (ROWS, D // 4, 2, 2))
    x = tl.trans(x, (0, 1, 3, 2))
    a, b = tl.split(x)
    x = tl.trans(tl.join(a + b, a - b), (0, 1, 3, 2))

    x = tl.reshape(x, (ROWS, D // 8, 2, 4))
    x = tl.trans(x, (0, 1, 3, 2))
    a, b = tl.split(x)
    x = tl.trans(tl.join(a + b, a - b), (0, 1, 3, 2))

    x = tl.reshape(x, (ROWS, D // 16, 2, 8))
    x = tl.trans(x, (0, 1, 3, 2))
    a, b = tl.split(x)
    x = tl.trans(tl.join(a + b, a - b), (0, 1, 3, 2))

    x = tl.reshape(x, (ROWS, D // 32, 2, 16))
    x = tl.trans(x, (0, 1, 3, 2))
    a, b = tl.split(x)
    x = tl.trans(tl.join(a + b, a - b), (0, 1, 3, 2))

    x = tl.reshape(x, (ROWS, D // 64, 2, 32))
    x = tl.trans(x, (0, 1, 3, 2))
    a, b = tl.split(x)
    x = tl.trans(tl.join(a + b, a - b), (0, 1, 3, 2))

    if D == 128:
        x = tl.reshape(x, (ROWS, 2, 64))
        x = tl.trans(x, (0, 2, 1))
        a, b = tl.split(x)
        x = tl.trans(tl.join(a + b, a - b), (0, 2, 1))
        return tl.reshape(x, (ROWS, 128)) * 0.08838834764831845
    else:
        x = tl.reshape(x, (ROWS, 2, 2, 64))
        x = tl.trans(x, (0, 1, 3, 2))
        a, b = tl.split(x)
        x = tl.trans(tl.join(a + b, a - b), (0, 1, 3, 2))

        x = tl.reshape(x, (ROWS, 2, 128))
        x = tl.trans(x, (0, 2, 1))
        a, b = tl.split(x)
        x = tl.trans(tl.join(a + b, a - b), (0, 2, 1))
        return tl.reshape(x, (ROWS, 256)) * 0.0625


@triton.jit
def _rht_uncentered_pack_kernel(
    raw_ptr,  # [num_new_pages, kv_heads, page_tokens, D] fp16/bf16 (strided outer dims)
    page_ids_ptr,  # [num_new_pages] int32
    x_rot_t_ptr,  # [cdiv(total_tokens, 64), D, 64] fp16 (RMS-normalized in [-sqrt(D), sqrt(D)])
    x_rms_ptr,  # [total_tokens] fp32 (per-token rotated RMS scale)
    w_pairs_ptr,  # [total_tokens // 8, D + 1, 4] uint32 (reversed half2 target pairs)
    raw_s0,
    raw_s1,
    raw_s2,
    num_pool_pages,
    kv_heads,
    PAGE_TOK: tl.constexpr,
    D: tl.constexpr,
    CSCALE_VAL: tl.constexpr,
    SCALE_MULT: tl.constexpr,
):
    """Single-pass uncentered signed RHT + RMS-normalized staging + reversed half2 packing."""
    cta = tl.program_id(0).to(tl.int64)
    tok_base = cta * 8
    page_local = tok_base // (kv_heads * PAGE_TOK)
    rem = tok_base % (kv_heads * PAGE_TOK)
    h_kv = rem // PAGE_TOK
    tok_in_page = rem % PAGE_TOK

    dst_page = tl.load(page_ids_ptr + page_local).to(tl.int32)
    if (dst_page < 0) | (dst_page >= num_pool_pages):
        return

    d = tl.arange(0, D)
    signs_v = _signed_hadamard_signs(d, D)
    base = page_local * raw_s0 + h_kv * raw_s1
    tok_offs = (tok_in_page + tl.arange(0, 8)[:, None]).to(tl.int64) * raw_s2 + d[None, :]
    x = tl.load(raw_ptr + base + tok_offs).to(tl.float32) * signs_v[None, :]
    x = _wht_inreg_rows(x, 8, D)

    x_max = tl.max(tl.abs(x), axis=1)
    safe_max = tl.where(x_max > 0.0, x_max, 1.0)
    x_scaled = x / safe_max[:, None]
    rms = tl.where(
        x_max > 0.0,
        x_max * tl.sqrt(tl.sum(x_scaled * x_scaled, axis=1) * (1.0 / D)),
        0.0,
    )
    safe_rms = tl.where(rms > 0.0, rms, 1.0)
    x_norm = tl.where(rms[:, None] > 0.0, x / safe_rms[:, None], 0.0)

    grp64 = cta >> 3
    sub64 = ((cta & 7) * 8).to(tl.int64) + tl.arange(0, 8).to(tl.int64)
    tl.store(
        x_rot_t_ptr + (grp64 * D + d[:, None]) * 64 + sub64[None, :],
        tl.trans(x_norm.to(tl.float16), (1, 0)),
    )
    tl.store(x_rms_ptr + tok_base + tl.arange(0, 8).to(tl.int64), rms)

    w_u16 = (
        (x_norm * (CSCALE_VAL / SCALE_MULT))
        .to(tl.float16)
        .to(tl.uint16, bitcast=True)
        .to(tl.uint32)
    )
    w_pairs = tl.trans(tl.reshape(w_u16, (4, 2, D)), (0, 2, 1))
    lo, hi = tl.split(w_pairs)
    h2 = tl.trans(lo | (hi << 16), (1, 0))
    t_rev = (D - 1) - d
    tl.store(
        w_pairs_ptr + (cta * (D + 1) + t_rev[:, None]) * 4 + tl.arange(0, 4)[None, :],
        h2,
    )


@triton.jit
def _prep_query_int8_kernel(
    q_ptr,  # [B, Hq, seq_q, D] fp16/bf16 (strided outer dims)
    q_int8_ptr,  # [B, H_eff, M_pad, D] int8 contiguous
    q_scale_ptr,  # [B, H_eff, M_pad] fp32 contiguous (pre-scaled by sm_scale * LOG2E)
    q_sb,
    q_sh,
    q_ss,
    Hq,
    Hkv,
    seq_q,
    M_pad,
    sm_scale,
    GQA: tl.constexpr,
    PACK_GQA: tl.constexpr,
    D: tl.constexpr,
    PACK_PER_QUERY: tl.constexpr = False,
    M_PAD_PER_Q: tl.constexpr = 1,
    FROZEN_GROUP_Q: tl.constexpr = 1,
):
    """Apply inline signed RHT and per-row INT8 quantization to query rows (no FP32 q_rot)."""
    row_global = tl.program_id(0).to(tl.int64)
    m = row_global % M_pad
    bh_eff = row_global // M_pad
    H_eff = Hkv if (PACK_GQA or PACK_PER_QUERY) else Hq
    b = bh_eff // H_eff
    h_eff = bh_eff % H_eff
    d = tl.arange(0, D)

    if PACK_PER_QUERY:
        if FROZEN_GROUP_Q > 1:
            grp = m // M_PAD_PER_Q
            rem = m % M_PAD_PER_Q
            q_loc = rem // GQA
            g = rem % GQA
            sq = grp * FROZEN_GROUP_Q + q_loc
            valid = (q_loc < FROZEN_GROUP_Q) & (sq < seq_q)
        else:
            sq = m // M_PAD_PER_Q
            g = m % M_PAD_PER_Q
            valid = (sq < seq_q) & (g < GQA)
        hq = h_eff * GQA + g
    elif PACK_GQA:
        M_real = GQA * seq_q
        valid = m < M_real
        g = m // seq_q
        sq = m % seq_q
        hq = h_eff * GQA + g
    else:
        valid = m < seq_q
        sq = m
        hq = h_eff

    if not valid:
        tl.store(q_int8_ptr + row_global * D + d, tl.zeros((D,), dtype=tl.int8))
        tl.store(q_scale_ptr + row_global, 0.0)
        return

    signs_v = _signed_hadamard_signs(d, D)
    q_f = tl.load(q_ptr + b * q_sb + hq * q_sh + sq * q_ss + d).to(tl.float32) * signs_v
    q_rot = tl.reshape(_wht_inreg_rows(tl.reshape(q_f, (1, D)), 1, D), (D,))

    amax = tl.max(tl.abs(q_rot), axis=0)
    q_s = tl.maximum(amax * (1.0 / 127.0), 1e-12)
    q_q = tl.floor(q_rot * (1.0 / q_s) + 0.5)
    q_q = tl.minimum(tl.maximum(q_q, -127.0), 127.0).to(tl.int8)
    tl.store(q_int8_ptr + row_global * D + d, q_q)
    tl.store(q_scale_ptr + row_global, q_s * sm_scale * LOG2E)


@triton.jit
def _live_tail_attn_kernel(
    q_ptr,  # [B, Hq, seq_q, D] fp16/bf16
    tk_ptr,  # [B, Hkv, tail_cap, D] fp16/bf16
    tv_ptr,  # [B, Hkv, tail_cap, D] fp16/bf16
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
    GQA: tl.constexpr,
    PACK_GQA: tl.constexpr,
    HAS_LEFT: tl.constexpr,
    HAS_RIGHT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    D: tl.constexpr,
):
    """Direct BF16/FP16 FlashAttention over live unfrozen tail with causal and window bounds."""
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
        eff_left = tl.minimum(zero64 + tail_left, window_span)
        cta_lo = tl.maximum(0, active_tail64 - seq_q64 + min_q_in_blk - eff_left)
        k_lo = active_tail64 - seq_q64 + q_idx64 - eff_left
    else:
        cta_lo = zero64

    if HAS_RIGHT:
        eff_right = tl.minimum(zero64 + tail_right, window_span)
        cta_hi = tl.minimum(active_tail64 - 1, active_tail64 - seq_q64 + max_q_in_blk + eff_right)
        k_hi = active_tail64 - seq_q64 + q_idx64 + eff_right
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
            valid = valid & (n_offs64[None, :] >= k_lo[:, None])
        if HAS_RIGHT:
            valid = valid & (n_offs64[None, :] <= k_hi[:, None])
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

    has_any = l_i > 0.0
    inv_l = tl.where(has_any, 1.0 / tl.maximum(l_i, 1e-30), 0.0)
    out_blk = acc * inv_l[:, None]
    lse_blk = tl.where(has_any, m_i + tl.math.log2(tl.maximum(l_i, 1e-30)), -float("inf"))

    out_base = (bh_eff * tail_split_k + split_id) * M_pad_tail
    tl.store(tail_out_ptr + (out_base + m_offs[:, None].to(tl.int64)) * D + d[None, :], out_blk)
    tl.store(tail_lse_ptr + out_base + m_offs.to(tl.int64), lse_blk)


@triton.jit
def _resolve_frozen_row_coords(
    b,
    hq,
    sq,
    Hkv,
    seq_q,
    GQA: tl.constexpr,
    PACK_GQA: tl.constexpr,
    FROZEN_PER_QUERY: tl.constexpr,
    M_PAD_PER_Q: tl.constexpr,
    FROZEN_GROUP_Q: tl.constexpr,
):
    """Map logical ``(b, hq, sq)`` to ``(bh_f, m_f)`` inside frozen ``out_rot`` / ``lse``."""
    if FROZEN_PER_QUERY:
        h_eff_f = hq // GQA
        g_f = hq % GQA
        if FROZEN_GROUP_Q > 1:
            grp_f = sq // FROZEN_GROUP_Q
            q_loc_f = sq % FROZEN_GROUP_Q
            m_f = grp_f * M_PAD_PER_Q + q_loc_f * GQA + g_f
        else:
            m_f = sq * M_PAD_PER_Q + g_f
        return b * Hkv + h_eff_f, m_f
    if PACK_GQA:
        return b * Hkv + (hq // GQA), (hq % GQA) * seq_q + sq
    return b * (Hkv * GQA) + hq, sq


@triton.jit
def _split_kv_reduce_stage1_kernel(
    out_rot_ptr,
    lse_ptr,
    mid_out_ptr,
    mid_lse_ptr,
    Hq,
    Hkv,
    seq_q,
    M_pad,
    split_k,
    num_chunks,
    GQA: tl.constexpr,
    PACK_GQA: tl.constexpr,
    D: tl.constexpr,
    CHUNK_S: tl.constexpr,
    FROZEN_PER_QUERY: tl.constexpr = False,
    M_PAD_PER_Q: tl.constexpr = 1,
    FROZEN_GROUP_Q: tl.constexpr = 1,
):
    """Parallel-S stage-1 LSE reduction across SMs for high split_k and small ``B * Hq * Q``."""
    pid = tl.program_id(0).to(tl.int64)
    chunk_id = tl.program_id(1).to(tl.int64)
    sq = pid % seq_q
    bhq = pid // seq_q
    b = bhq // Hq
    hq = bhq % Hq
    bh_f, m_f = _resolve_frozen_row_coords(
        b, hq, sq, Hkv, seq_q, GQA, PACK_GQA, FROZEN_PER_QUERY, M_PAD_PER_Q, FROZEN_GROUP_Q
    )

    s_idx = chunk_id * CHUNK_S + tl.arange(0, CHUNK_S)
    s_mask = s_idx < split_k
    d = tl.arange(0, D)

    lse_blk = tl.load(
        lse_ptr + (bh_f * split_k + s_idx) * M_pad + m_f, mask=s_mask, other=-float("inf")
    )
    max_lse = tl.max(lse_blk, axis=0)
    safe_m = tl.where(max_lse > -float("inf"), max_lse, 0.0)
    w_blk = tl.where(s_mask & (lse_blk > -float("inf")), tl.math.exp2(lse_blk - safe_m), 0.0)
    den = tl.sum(w_blk, axis=0)

    o_blk = tl.load(
        out_rot_ptr + ((bh_f * split_k + s_idx[:, None]) * M_pad + m_f) * D + d[None, :],
        mask=s_mask[:, None],
        other=0.0,
    )
    acc = tl.sum(o_blk * w_blk[:, None], axis=0)
    inv_d = tl.where(den > 0.0, 1.0 / tl.maximum(den, 1e-30), 0.0)
    lse_out = tl.where(den > 0.0, max_lse + tl.math.log2(tl.maximum(den, 1e-30)), -float("inf"))

    dst = pid * num_chunks + chunk_id
    tl.store(mid_out_ptr + dst * D + d, acc * inv_d)
    tl.store(mid_lse_ptr + dst, lse_out)


@triton.jit
def _split_kv_reduce_unrotate_kernel(
    out_rot_ptr,
    lse_ptr,
    tail_out_ptr,
    tail_lse_ptr,
    sinks_ptr,
    final_out_ptr,
    final_lse_ptr,
    sinks_stride,
    Hq,
    Hkv,
    seq_q,
    M_pad,
    split_k,
    M_pad_tail,
    tail_split_k,
    GQA: tl.constexpr,
    PACK_GQA: tl.constexpr,
    D: tl.constexpr,
    HAS_FROZEN: tl.constexpr,
    HAS_TAIL: tl.constexpr,
    HAS_SINKS: tl.constexpr,
    BLOCK_S: tl.constexpr = 1,
    FROZEN_PER_QUERY: tl.constexpr = False,
    M_PAD_PER_Q: tl.constexpr = 1,
    FROZEN_GROUP_Q: tl.constexpr = 1,
    FROZEN_FLAT: tl.constexpr = False,
):
    """Fused Split-KV reduction, inverse signed RHT, live-tail LSE merge, and optional sinks."""
    pid = tl.program_id(0).to(tl.int64)
    sq = pid % seq_q
    bhq = pid // seq_q
    b = bhq // Hq
    hq = bhq % Hq
    if PACK_GQA:
        h_eff_t = hq // GQA
        g_t = hq % GQA
        m_t = g_t * seq_q + sq
        bh_t = b * Hkv + h_eff_t
    else:
        m_t = sq
        bh_t = b * Hq + hq

    if FROZEN_FLAT:
        bh_f = pid
        m_f = tl.zeros((), dtype=tl.int64)
    else:
        bh_f, m_f = _resolve_frozen_row_coords(
            b, hq, sq, Hkv, seq_q, GQA, PACK_GQA, FROZEN_PER_QUERY, M_PAD_PER_Q, FROZEN_GROUP_Q
        )

    d = tl.arange(0, D)

    if HAS_FROZEN:
        if split_k == 1:
            lse_f = tl.load(lse_ptr + bh_f * M_pad + m_f)
            acc_f_rot = tl.load(out_rot_ptr + (bh_f * M_pad + m_f) * D + d)
        elif BLOCK_S > 1:
            s_off = tl.arange(0, BLOCK_S)
            max_lse_f = tl.full((), -float("inf"), tl.float32)
            for s_base in range(0, split_k, BLOCK_S):
                s_idx = s_base + s_off
                s_mask = s_idx < split_k
                lse_blk = tl.load(
                    lse_ptr + (bh_f * split_k + s_idx) * M_pad + m_f,
                    mask=s_mask,
                    other=-float("inf"),
                )
                max_lse_f = tl.maximum(max_lse_f, tl.max(lse_blk, axis=0))
            has_f = max_lse_f > -float("inf")
            safe_mf = tl.where(has_f, max_lse_f, 0.0)
            acc_f_rot = tl.zeros((D,), dtype=tl.float32)
            den_f = tl.zeros((), dtype=tl.float32)
            for s_base in range(0, split_k, BLOCK_S):
                s_idx = s_base + s_off
                s_mask = s_idx < split_k
                lse_blk = tl.load(
                    lse_ptr + (bh_f * split_k + s_idx) * M_pad + m_f,
                    mask=s_mask,
                    other=-float("inf"),
                )
                w_blk = tl.where(
                    s_mask & (lse_blk > -float("inf")), tl.math.exp2(lse_blk - safe_mf), 0.0
                )
                den_f += tl.sum(w_blk, axis=0)
                o_blk = tl.load(
                    out_rot_ptr
                    + ((bh_f * split_k + s_idx[:, None]) * M_pad + m_f) * D
                    + d[None, :],
                    mask=s_mask[:, None],
                    other=0.0,
                )
                acc_f_rot += tl.sum(o_blk * w_blk[:, None], axis=0)
            inv_f = tl.where(den_f > 0.0, 1.0 / tl.maximum(den_f, 1e-30), 0.0)
            acc_f_rot = acc_f_rot * inv_f
            lse_f = tl.where(
                den_f > 0.0, max_lse_f + tl.math.log2(tl.maximum(den_f, 1e-30)), -float("inf")
            )
        else:
            max_lse_f = -float("inf")
            for s in range(split_k):
                lse_s = tl.load(lse_ptr + (bh_f * split_k + s) * M_pad + m_f)
                max_lse_f = tl.maximum(max_lse_f, lse_s)
            has_f = max_lse_f > -float("inf")
            safe_mf = tl.where(has_f, max_lse_f, 0.0)
            acc_f_rot = tl.zeros((D,), dtype=tl.float32)
            den_f = 0.0
            for s in range(split_k):
                lse_s = tl.load(lse_ptr + (bh_f * split_k + s) * M_pad + m_f)
                w = tl.where(lse_s > -float("inf"), tl.math.exp2(lse_s - safe_mf), 0.0)
                den_f += w
                o_s = tl.load(out_rot_ptr + ((bh_f * split_k + s) * M_pad + m_f) * D + d)
                acc_f_rot += o_s * w
            inv_f = tl.where(den_f > 0.0, 1.0 / tl.maximum(den_f, 1e-30), 0.0)
            acc_f_rot = acc_f_rot * inv_f
            lse_f = tl.where(
                den_f > 0.0, max_lse_f + tl.math.log2(tl.maximum(den_f, 1e-30)), -float("inf")
            )
        signs_v = _signed_hadamard_signs(d, D)
        acc_f = tl.reshape(_wht_inreg_rows(tl.reshape(acc_f_rot, (1, D)), 1, D), (D,)) * signs_v

    if HAS_TAIL:
        if tail_split_k == 1:
            lse_t = tl.load(tail_lse_ptr + bh_t * M_pad_tail + m_t)
            acc_t = tl.load(tail_out_ptr + (bh_t * M_pad_tail + m_t) * D + d)
        else:
            max_lse_t = -float("inf")
            for s in range(tail_split_k):
                lse_s = tl.load(tail_lse_ptr + (bh_t * tail_split_k + s) * M_pad_tail + m_t)
                max_lse_t = tl.maximum(max_lse_t, lse_s)
            has_t = max_lse_t > -float("inf")
            safe_mt = tl.where(has_t, max_lse_t, 0.0)
            acc_t = tl.zeros((D,), dtype=tl.float32)
            den_t = 0.0
            for s in range(tail_split_k):
                lse_s = tl.load(tail_lse_ptr + (bh_t * tail_split_k + s) * M_pad_tail + m_t)
                w = tl.where(lse_s > -float("inf"), tl.math.exp2(lse_s - safe_mt), 0.0)
                den_t += w
                o_s = tl.load(tail_out_ptr + ((bh_t * tail_split_k + s) * M_pad_tail + m_t) * D + d)
                acc_t += o_s * w
            inv_t = tl.where(den_t > 0.0, 1.0 / tl.maximum(den_t, 1e-30), 0.0)
            acc_t = acc_t * inv_t
            lse_t = tl.where(
                den_t > 0.0, max_lse_t + tl.math.log2(tl.maximum(den_t, 1e-30)), -float("inf")
            )

    if HAS_FROZEN and HAS_TAIL:
        m_both = tl.maximum(lse_f, lse_t)
        has_both = m_both > -float("inf")
        safe_mb = tl.where(has_both, m_both, 0.0)
        wf = tl.where(lse_f > -float("inf"), tl.math.exp2(lse_f - safe_mb), 0.0)
        wt = tl.where(lse_t > -float("inf"), tl.math.exp2(lse_t - safe_mb), 0.0)
        den_both = wf + wt
        inv_both = tl.where(den_both > 0.0, 1.0 / tl.maximum(den_both, 1e-30), 0.0)
        out_final = (acc_f * wf + acc_t * wt) * inv_both
        lse_final_log2 = tl.where(
            den_both > 0.0, m_both + tl.math.log2(tl.maximum(den_both, 1e-30)), -float("inf")
        )
    elif HAS_FROZEN:
        out_final = acc_f
        lse_final_log2 = lse_f
    elif HAS_TAIL:
        out_final = acc_t
        lse_final_log2 = lse_t
    else:
        out_final = tl.zeros((D,), dtype=tl.float32)
        lse_final_log2 = -float("inf")

    if HAS_SINKS:
        sink_log2 = tl.load(sinks_ptr + hq * sinks_stride).to(tl.float32) * LOG2E
        m_s = tl.maximum(lse_final_log2, sink_log2)
        has_any_s = m_s > -float("inf")
        safe_ms = tl.where(has_any_s, m_s, 0.0)
        w_out = tl.where(
            lse_final_log2 > -float("inf"), tl.math.exp2(lse_final_log2 - safe_ms), 0.0
        )
        w_sink = tl.where(sink_log2 > -float("inf"), tl.math.exp2(sink_log2 - safe_ms), 0.0)
        den_s = w_out + w_sink
        out_final = out_final * tl.where(den_s > 0.0, w_out / tl.maximum(den_s, 1e-30), 0.0)
        lse_final_log2 = tl.where(
            den_s > 0.0, safe_ms + tl.math.log2(tl.maximum(den_s, 1e-30)), -float("inf")
        )

    tl.store(final_out_ptr + pid * D + d, out_final.to(final_out_ptr.dtype.element_ty))
    lse_ln = tl.where(lse_final_log2 > -float("inf"), lse_final_log2 * LN2, -float("inf"))
    tl.store(final_lse_ptr + pid, lse_ln)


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
def _build_sparse_block_union_kernel(
    bt_ptr,  # [B, (Hkv,) (seq_q,) max_blocks] int32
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
    G_Q: tl.constexpr,
    N_PAD: tl.constexpr,
    SPARSE_PER_HEAD: tl.constexpr,
    SPARSE_PER_QUERY: tl.constexpr,
    H_KV: tl.constexpr,
    HAS_Q_OFFSETS: tl.constexpr,
    HAS_WIN_LEFT: tl.constexpr,
    HAS_WIN_RIGHT: tl.constexpr,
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
        valid = valid_slot & (blk >= 0) & (blk < max_valid_blk)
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
        valid = in_s & (s_blk >= 0) & (s_blk < max_valid_blk)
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


@triton.jit
def _v1_traceback_scatter_paged_kernel(
    x_rot_t_ptr,  # [cdiv(total_tokens, 64), D, 64] fp16 (RMS-normalized 64-tok groups)
    x_rms_ptr,  # [total_tokens] fp32 (per-token rotated RMS scale)
    bp_ptr,  # slice-local BP
    end_j_ptr,  # [total_tokens] uint16
    page_ids_ptr,  # [num_new_pages] int32
    bs_out_ptr,  # [num_pool_pages, kv_heads, PAGE_TOK, WPB] uint32 (strided dim 0)
    seed_out_ptr,  # [num_pool_pages, kv_heads, PAGE_TOK] uint16 (strided dim 0)
    scale_out_ptr,  # [num_pool_pages, kv_heads, PAGE_TOK] fp32 (strided dim 0)
    bs_s0,
    sd_s0,
    sc_s0,
    grp_offset,
    cur_ctas,
    total_tokens,
    num_pool_pages,
    kv_heads,
    PAGE_TOK: tl.constexpr,
    T: tl.constexpr,
    L: tl.constexpr,
    K: tl.constexpr,
    CAP: tl.constexpr,
    WPB: tl.constexpr,
    INV_SCALE: tl.constexpr,
    IS_VALUE: tl.constexpr,
):
    """64-thread coalesced traceback scattering directly into token-major paged pool slots."""
    local_grp = tl.program_id(0).to(tl.int64)
    global_grp = local_grp + grp_offset
    lane = tl.arange(0, 64)
    lane64 = lane.to(tl.int64)

    local_tok = local_grp * 64 + lane64
    global_tok = global_grp * 64 + lane64
    in_bounds = (global_tok < total_tokens) & ((local_tok >> 3) < cur_ctas)
    safe_global_tok = tl.where(in_bounds, global_tok, 0)
    safe_local_cta = tl.where(in_bounds, local_tok >> 3, 0)

    page_local = safe_global_tok // (kv_heads * PAGE_TOK)
    rem = safe_global_tok % (kv_heads * PAGE_TOK)
    h_kv = rem // PAGE_TOK
    tok_in_page = rem % PAGE_TOK

    dst_page = tl.load(page_ids_ptr + page_local, mask=in_bounds, other=-1).to(tl.int32)
    valid = in_bounds & (dst_page >= 0) & (dst_page < num_pool_pages)
    if tl.sum(valid.to(tl.int32), axis=0) == 0:
        return
    dst_page64 = tl.where(valid, dst_page, 0).to(tl.int64)

    sub = (lane & 7).to(tl.int32)
    j = tl.load(end_j_ptr + safe_global_tok, mask=valid, other=0).to(tl.int32)

    M: tl.constexpr = L - K
    BP_MODE: tl.constexpr = 0 if K == 2 else (1 if K <= 4 else 2)
    K_MASK: tl.constexpr = (1 << K) - 1
    bp_step_stride: tl.constexpr = CAP * (2 if BP_MODE == 2 else 1)
    bp_cta_base = safe_local_cta * (T * bp_step_stride)
    sub_shift2 = (sub * 2).to(tl.uint32)
    sub_shift4 = (sub * 4).to(tl.uint32)
    sub_word = (sub >> 2).to(tl.int64)
    sub_shift8 = ((sub & 3) * 8).to(tl.uint32)

    x_grp_base = global_grp * (T * 64) + lane64
    bs_tok_base = dst_page64 * bs_s0 + h_kv * (PAGE_TOK * WPB) + tok_in_page * WPB

    word_acc = tl.zeros((64,), dtype=tl.uint32)
    xq = tl.zeros((64,), dtype=tl.float32)
    qq = tl.zeros((64,), dtype=tl.float32)
    bit_pos = 0
    word_idx = 0

    for elem in range(T):
        t_fwd = T - 1 - elem
        if BP_MODE == 0:
            bp_w = tl.load(bp_ptr + bp_cta_base + t_fwd * CAP + j.to(tl.int64)).to(tl.uint32)
            a = ((bp_w >> sub_shift2) & 0x3).to(tl.int32)
        elif BP_MODE == 1:
            bp_w = tl.load(bp_ptr + bp_cta_base + t_fwd * CAP + j.to(tl.int64))
            a = ((bp_w >> sub_shift4) & 0xF).to(tl.int32)
        else:
            bp_w = tl.load(bp_ptr + bp_cta_base + (t_fwd * CAP + j.to(tl.int64)) * 2 + sub_word)
            a = ((bp_w >> sub_shift8) & 0xFF).to(tl.int32)

        st = (a << M) | j
        h0 = st.to(tl.uint32) * 0x009E3779
        bsum = tl.inline_asm_elementwise(
            "v_sad_u8 $0, $1, 0, 0;",
            "=v,v",
            [h0],
            dtype=tl.uint32,
            is_pure=True,
            pack=1,
        )
        q_int = ((bsum.to(tl.int32) - 510) * 63 + 128) >> 8
        q_val = q_int.to(tl.float32) * INV_SCALE

        x_val = tl.load(x_rot_t_ptr + x_grp_base + elem * 64, mask=in_bounds, other=0.0).to(
            tl.float32
        )
        xq += x_val * q_val
        qq += q_val * q_val

        sym = (st & K_MASK).to(tl.uint32)
        word_acc = word_acc | (sym << bit_pos)
        next_bp = bit_pos + K
        if next_bp >= 32:
            tl.store(bs_out_ptr + bs_tok_base + word_idx, word_acc, mask=valid)
            word_idx += 1
            rem_b = next_bp - 32
            word_acc = sym >> (K - rem_b) if rem_b > 0 else tl.zeros((64,), dtype=tl.uint32)
            bit_pos = rem_b
        else:
            bit_pos = next_bp

        j = st >> K

    sd_off = dst_page64 * sd_s0 + h_kv * PAGE_TOK + tok_in_page
    sc_off = dst_page64 * sc_s0 + h_kv * PAGE_TOK + tok_in_page
    tl.store(seed_out_ptr + sd_off, j.to(tl.uint16), mask=valid)
    rms = tl.load(x_rms_ptr + safe_global_tok, mask=valid, other=0.0)
    scale_eff = ((xq / tl.maximum(qq, 1e-8)) * INV_SCALE) * rms
    if IS_VALUE:
        scale_eff = tl.maximum(scale_eff, 0.0)
    tl.store(scale_out_ptr + sc_off, scale_eff, mask=valid)
