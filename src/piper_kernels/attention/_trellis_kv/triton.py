"""Shared Triton kernels for uncentered Trellis KV freezing, query prep, tail, and LSE merge."""

# Triton JIT kernels use uppercase constexpr conventions and wide pointer signatures.
# ruff: noqa: N803, N806, PLR0912, PLR0915
# pyright: reportArgumentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false, reportOptionalMemberAccess=false, reportUnboundVariable=false

from __future__ import annotations

import triton
import triton.language as tl

LOG2E: tl.constexpr = tl.constexpr(1.4426950408889634)
LN2: tl.constexpr = tl.constexpr(0.6931471805599453)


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
):
    """Apply inline signed RHT and per-row INT8 quantization to query rows (no FP32 q_rot)."""
    row_global = tl.program_id(0).to(tl.int64)
    m = row_global % M_pad
    bh_eff = row_global // M_pad
    H_eff = Hkv if PACK_GQA else Hq
    b = bh_eff // H_eff
    h_eff = bh_eff % H_eff
    d = tl.arange(0, D)

    if PACK_GQA:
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
):
    """Fused Split-KV reduction, inverse signed RHT, live-tail LSE merge, and optional sinks."""
    pid = tl.program_id(0).to(tl.int64)
    sq = pid % seq_q
    bhq = pid // seq_q
    b = bhq // Hq
    hq = bhq % Hq
    if PACK_GQA:
        h_eff = hq // GQA
        g = hq % GQA
        m = g * seq_q + sq
        H_eff = Hkv
    else:
        h_eff = hq
        m = sq
        H_eff = Hq

    bh_eff = b * H_eff + h_eff
    d = tl.arange(0, D)

    if HAS_FROZEN:
        if split_k == 1:
            lse_f = tl.load(lse_ptr + bh_eff * M_pad + m)
            acc_f_rot = tl.load(out_rot_ptr + (bh_eff * M_pad + m) * D + d)
        else:
            max_lse_f = -float("inf")
            for s in range(split_k):
                lse_s = tl.load(lse_ptr + (bh_eff * split_k + s) * M_pad + m)
                max_lse_f = tl.maximum(max_lse_f, lse_s)
            has_f = max_lse_f > -float("inf")
            safe_mf = tl.where(has_f, max_lse_f, 0.0)
            acc_f_rot = tl.zeros((D,), dtype=tl.float32)
            den_f = 0.0
            for s in range(split_k):
                lse_s = tl.load(lse_ptr + (bh_eff * split_k + s) * M_pad + m)
                w = tl.where(lse_s > -float("inf"), tl.math.exp2(lse_s - safe_mf), 0.0)
                den_f += w
                o_s = tl.load(out_rot_ptr + ((bh_eff * split_k + s) * M_pad + m) * D + d)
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
            lse_t = tl.load(tail_lse_ptr + bh_eff * M_pad_tail + m)
            acc_t = tl.load(tail_out_ptr + (bh_eff * M_pad_tail + m) * D + d)
        else:
            max_lse_t = -float("inf")
            for s in range(tail_split_k):
                lse_s = tl.load(tail_lse_ptr + (bh_eff * tail_split_k + s) * M_pad_tail + m)
                max_lse_t = tl.maximum(max_lse_t, lse_s)
            has_t = max_lse_t > -float("inf")
            safe_mt = tl.where(has_t, max_lse_t, 0.0)
            acc_t = tl.zeros((D,), dtype=tl.float32)
            den_t = 0.0
            for s in range(tail_split_k):
                lse_s = tl.load(tail_lse_ptr + (bh_eff * tail_split_k + s) * M_pad_tail + m)
                w = tl.where(lse_s > -float("inf"), tl.math.exp2(lse_s - safe_mt), 0.0)
                den_t += w
                o_s = tl.load(tail_out_ptr + ((bh_eff * tail_split_k + s) * M_pad_tail + m) * D + d)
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
