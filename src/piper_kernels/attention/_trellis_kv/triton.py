"""Shared Triton kernels for uncentered Trellis KV freezing, query prep, tail, and LSE merge."""

# Triton JIT kernels use uppercase constexpr conventions and wide pointer signatures.
# ruff: noqa: N803, N806, PLR0912, PLR0915
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false, reportOptionalMemberAccess=false, reportUnboundVariable=false

from __future__ import annotations

from functools import cache

import torch
import triton
import triton.language as tl

from piper_kernels._triton.primitives import (
    gdc_launch_dependents,
    gdc_wait,
    int8_scale_from_max,
    round_to_int8,
)
from piper_kernels._triton.runtime import device_context
from piper_kernels.weights._convrot.triton import rotate_hadamard_groups

from .contracts import (
    TRELLIS_KV_CODE_HASH_MULTIPLIER,
    TRELLIS_KV_CODE_OFFSET,
    TRELLIS_KV_INV_CODE_SCALE,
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
        h0 = (st * TRELLIS_KV_CODE_HASH_MULTIPLIER) & 0xFFFFFFFF
        bsum = (h0 & 0xFF) + ((h0 >> 8) & 0xFF) + ((h0 >> 16) & 0xFF) + ((h0 >> 24) & 0xFF)
        q_int = ((bsum - TRELLIS_KV_CODE_OFFSET) * TRELLIS_KV_MB_FIXED + 128) >> 8
        q_f = q_int.to(torch.float32) * (TRELLIS_KV_INV_CODE_SCALE * TRELLIS_KV_CSCALE)
        q_h = q_f.to(torch.float16).view(torch.uint16).to(torch.int64)
        q_h2 = (q_h | (q_h << 16)).to(torch.uint32)
        return q_h2.to(device=device)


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
def _rht_uncentered_pack_side(
    raw_ptr,
    page_ids_ptr,
    x_rot_t_base,
    x_rms_base,
    w_pairs_base,
    raw_s0,
    raw_s1,
    raw_s2,
    cta,
    total_tokens,
    num_pool_pages,
    kv_heads,
    PAGE_TOK: tl.constexpr,
    D: tl.constexpr,
    CSCALE_VAL: tl.constexpr,
    SCALE_MULT: tl.constexpr,
):
    """Rotate, RMS-normalize, and half2-pack one 8-token group for one K or V side."""
    tok_base = cta * 8
    d = tl.arange(0, D)
    signs_v = _signed_hadamard_signs(d, D)
    if PAGE_TOK >= 8:
        page_local = tok_base // (kv_heads * PAGE_TOK)
        rem = tok_base % (kv_heads * PAGE_TOK)
        h_kv = rem // PAGE_TOK
        tok_in_page = rem % PAGE_TOK

        dst_page = tl.load(page_ids_ptr + page_local).to(tl.int32)
        if (dst_page < 0) | (dst_page >= num_pool_pages):
            return

        base = page_local * raw_s0 + h_kv * raw_s1
        tok_offs = (tok_in_page + tl.arange(0, 8)[:, None]).to(tl.int64) * raw_s2 + d[None, :]
        x = tl.load(raw_ptr + base + tok_offs).to(tl.float32) * signs_v[None, :]
    else:
        tok_g = tok_base + tl.arange(0, 8).to(tl.int64)
        in_tok = tok_g < total_tokens
        safe_tok = tl.where(in_tok, tok_g, 0)
        page_local = safe_tok // (kv_heads * PAGE_TOK)
        rem = safe_tok % (kv_heads * PAGE_TOK)
        h_kv = rem // PAGE_TOK
        tok_in_page = rem % PAGE_TOK

        dst_page = tl.load(page_ids_ptr + page_local, mask=in_tok, other=-1).to(tl.int32)
        valid_tok = in_tok & (dst_page >= 0) & (dst_page < num_pool_pages)
        if tl.sum(valid_tok.to(tl.int32), axis=0) == 0:
            return

        tok_base_offs = page_local * raw_s0 + h_kv * raw_s1 + tok_in_page * raw_s2
        x = (
            tl.load(
                raw_ptr + tok_base_offs[:, None] + d[None, :],
                mask=valid_tok[:, None],
                other=0.0,
            ).to(tl.float32)
            * signs_v[None, :]
        )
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
        x_rot_t_base + (grp64 * D + d[:, None]) * 64 + sub64[None, :],
        tl.trans(x_norm.to(tl.float16), (1, 0)),
    )
    tl.store(x_rms_base + tok_base + tl.arange(0, 8).to(tl.int64), rms)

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
        w_pairs_base + (cta * D + t_rev[:, None]) * 4 + tl.arange(0, 4)[None, :],
        h2,
    )


@triton.jit
def _rht_uncentered_pack_kernel(
    raw_ptr,  # [num_new_pages, page_tokens, kv_heads, D] fp16/bf16 (K when FUSE_KV)
    raw_v_ptr,  # [num_new_pages, page_tokens, kv_heads, D] fp16/bf16 (aliased when not FUSE_KV)
    page_ids_ptr,  # [num_new_pages] int32
    x_rot_t_ptr,  # [(2,) cdiv(total_tokens, 64), D, 64] fp16 (RMS-normalized)
    x_rms_ptr,  # [(2,) cdiv(total_tokens, 8) * 8] fp32 (per-token rotated RMS scale)
    w_pairs_ptr,  # [(2,) cdiv(total_tokens, 8), D, 4] uint32 (reversed half2 target pairs)
    raw_s0,
    raw_s1,
    raw_s2,
    raw_v_s0,
    raw_v_s1,
    raw_v_s2,
    x_rot_side_stride,
    x_rms_side_stride,
    w_pairs_side_stride,
    num_grp8,
    total_tokens,
    num_pool_pages,
    kv_heads,
    PAGE_TOK: tl.constexpr,
    D: tl.constexpr,
    CSCALE_VAL: tl.constexpr,
    SCALE_MULT: tl.constexpr,
    FUSE_KV: tl.constexpr = False,
):
    """Single-pass uncentered signed RHT + RMS-normalized staging + reversed half2 packing."""
    pid = tl.program_id(0).to(tl.int64)
    if FUSE_KV:  # noqa: SIM102
        if pid >= num_grp8:
            _rht_uncentered_pack_side(
                raw_v_ptr,
                page_ids_ptr,
                x_rot_t_ptr + x_rot_side_stride,
                x_rms_ptr + x_rms_side_stride,
                w_pairs_ptr + w_pairs_side_stride,
                raw_v_s0,
                raw_v_s1,
                raw_v_s2,
                pid - num_grp8,
                total_tokens,
                num_pool_pages,
                kv_heads,
                PAGE_TOK=PAGE_TOK,
                D=D,
                CSCALE_VAL=CSCALE_VAL,
                SCALE_MULT=SCALE_MULT,
            )
            return
    _rht_uncentered_pack_side(
        raw_ptr,
        page_ids_ptr,
        x_rot_t_ptr,
        x_rms_ptr,
        w_pairs_ptr,
        raw_s0,
        raw_s1,
        raw_s2,
        pid,
        total_tokens,
        num_pool_pages,
        kv_heads,
        PAGE_TOK=PAGE_TOK,
        D=D,
        CSCALE_VAL=CSCALE_VAL,
        SCALE_MULT=SCALE_MULT,
    )


@triton.jit
def _or_u32(a, b):
    """Associative bitwise OR reduction helper for sparse-tail block bitmasks."""
    return a | b


@triton.jit
def _prep_query_int8_kernel(
    q_ptr,  # [B, seq_q, Hq, D] fp16/bf16 (strided outer dims)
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
    q_prep_ctas,
    num_pages_ptr,  # [B] int32 (used when HAS_TAIL_MASK)
    bt_ptr,  # [B, (seq_q,) (Hkv,) max_blocks] int32 (used when HAS_TAIL_MASK)
    nb_ptr,  # [B, (seq_q,)] int32 (used when HAS_TAIL_MASK)
    tail_mask_ptr,  # [B, (seq_q,) (Hkv,) mask_words] int32 contiguous (used when HAS_TAIL_MASK)
    bt_sb,
    bt_sh,
    bt_sq,
    nb_sb,
    nb_sq,
    max_pages,
    max_blocks,
    tail_mask_words,
    GQA: tl.constexpr,
    PACK_GQA: tl.constexpr,
    D: tl.constexpr,
    PACK_PER_QUERY: tl.constexpr = False,
    M_PAD_PER_Q: tl.constexpr = 1,
    FROZEN_GROUP_Q: tl.constexpr = 1,
    PDL_LAUNCH_DEPENDENTS: tl.constexpr = False,
    PDL_MAX_GRID_X: tl.constexpr = 0,
    HAS_Q_PREP: tl.constexpr = True,
    HAS_TAIL_MASK: tl.constexpr = False,
    SPARSE_PER_HEAD: tl.constexpr = False,
    SPARSE_PER_QUERY: tl.constexpr = False,
    BLKS4_PER_PAGE: tl.constexpr = 16,
    done_cnt_ptr=None,
    total_tokens=0,
    ZERO_DONE_CNT: tl.constexpr = False,
):
    """Apply signed-RHT INT8 query prep and/or sparse live-tail 4-token block bitmask packing."""
    gdc_launch_dependents(PDL_LAUNCH_DEPENDENTS, PDL_MAX_GRID_X)
    row_global = tl.program_id(0).to(tl.int64)

    if ZERO_DONE_CNT:  # noqa: SIM102
        if row_global == 0:
            for t0 in range(0, total_tokens, 256):
                offs = t0 + tl.arange(0, 256)
                tl.store(done_cnt_ptr + offs, 0, mask=offs < total_tokens)

    if HAS_Q_PREP:  # noqa: SIM102
        if (not HAS_TAIL_MASK) or (row_global < q_prep_ctas):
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
            else:
                signs_v = _signed_hadamard_signs(d, D)
                q_f = tl.load(q_ptr + b * q_sb + hq * q_sh + sq * q_ss + d).to(tl.float32) * signs_v
                q_rot = tl.reshape(_wht_inreg_rows(tl.reshape(q_f, (1, D)), 1, D), (D,))

                amax = tl.max(tl.abs(q_rot), axis=0)
                q_s = tl.maximum(amax * (1.0 / 127.0), 1e-12)
                q_q = tl.floor(q_rot * (1.0 / q_s) + 0.5)
                q_q = tl.minimum(tl.maximum(q_q, -127.0), 127.0).to(tl.int8)
                tl.store(q_int8_ptr + row_global * D + d, q_q)
                tl.store(q_scale_ptr + row_global, q_s * sm_scale * LOG2E)

    if HAS_TAIL_MASK:  # noqa: SIM102
        if (not HAS_Q_PREP) or (row_global >= q_prep_ctas):
            tail_pid = (row_global - q_prep_ctas) if HAS_Q_PREP else row_global
            w_idx = tail_pid % tail_mask_words
            rem = tail_pid // tail_mask_words
            if SPARSE_PER_HEAD:
                h_kv = rem % Hkv
                rem = rem // Hkv
            else:
                h_kv = tl.zeros((), dtype=tl.int64)
            if SPARSE_PER_QUERY:
                q_idx = rem % seq_q
                b = rem // seq_q
            else:
                q_idx = tl.zeros((), dtype=tl.int64)
                b = rem

            active_pages = tl.maximum(
                0, tl.minimum(tl.load(num_pages_ptr + b).to(tl.int32), max_pages)
            )
            word_blk_start = active_pages.to(tl.int64) * BLKS4_PER_PAGE + w_idx * 32
            nb_off = b * nb_sb + (q_idx * nb_sq if SPARSE_PER_QUERY else 0)
            active_blks = tl.maximum(
                0, tl.minimum(tl.load(nb_ptr + nb_off).to(tl.int32), max_blocks)
            )

            SCAN_BLK: tl.constexpr = 256
            scan_lim = tl.where(word_blk_start <= 0x7FFFFFFF, active_blks, 0)
            t0_u32 = word_blk_start.to(tl.uint32)
            bt_base = (
                bt_ptr
                + b * bt_sb
                + (q_idx * bt_sq if SPARSE_PER_QUERY else 0)
                + (h_kv * bt_sh if SPARSE_PER_HEAD else 0)
            )
            word_mask = tl.zeros((), dtype=tl.uint32)
            for s_base in range(0, scan_lim, SCAN_BLK):
                s_offs = s_base + tl.arange(0, SCAN_BLK)
                s_ok = s_offs < active_blks
                blk_val = tl.load(bt_base + s_offs.to(tl.int64), mask=s_ok, other=-1).to(tl.int32)
                rel_u32 = blk_val.to(tl.uint32) - t0_u32
                in_word = s_ok & (blk_val >= 0) & (rel_u32 < 32)
                safe_rel = tl.where(in_word, rel_u32, 0)
                bit = tl.where(
                    in_word,
                    tl.full((SCAN_BLK,), 1, dtype=tl.uint32) << safe_rel,
                    tl.zeros((SCAN_BLK,), dtype=tl.uint32),
                )
                word_mask = word_mask | tl.reduce(bit, axis=0, combine_fn=_or_u32)

            tl.store(tail_mask_ptr + tail_pid, word_mask.to(tl.int32))


@triton.jit
def _clamp_tail_bound(
    active_tail64,
    seq_q64,
    q_idx64,
    bound,
    window_span,
    SIGN: tl.constexpr,
):
    """Return overflow-safe clamped tail key bound ``active_tail - seq_q + q_idx + SIGN * eff``."""
    zero64 = tl.zeros((), dtype=tl.int64)
    eff = tl.minimum(zero64 + bound, window_span)
    raw = active_tail64 - seq_q64 + q_idx64 + (eff if SIGN > 0 else -eff)
    return tl.maximum(-1, tl.minimum(raw, active_tail64)).to(tl.int32), eff


@triton.jit
def _finalize_lse(m_i, l_i):
    """Return ``(inv_l, lse_log2)`` with ``0.0`` / ``-inf`` when ``l_i <= 0``."""
    has_any = l_i > 0.0
    safe_l = tl.maximum(l_i, 1e-30)
    inv_l = tl.where(has_any, 1.0 / safe_l, 0.0)
    lse = tl.where(has_any, m_i + tl.math.log2(safe_l), -float("inf"))
    return inv_l, lse


@triton.jit
def _live_tail_attn_kernel(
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
def _lse_pair_weights(lse_a, lse_b):
    """Return normalized weights ``(wa, wb)`` and merged log2-LSE for two base-2 LSEs."""
    m = tl.maximum(lse_a, lse_b)
    safe_m = tl.where(m > -float("inf"), m, 0.0)
    wa = tl.where(lse_a > -float("inf"), tl.math.exp2(lse_a - safe_m), 0.0)
    wb = tl.where(lse_b > -float("inf"), tl.math.exp2(lse_b - safe_m), 0.0)
    den = wa + wb
    inv = tl.where(den > 0.0, 1.0 / tl.maximum(den, 1e-30), 0.0)
    lse = tl.where(den > 0.0, safe_m + tl.math.log2(tl.maximum(den, 1e-30)), -float("inf"))
    return wa * inv, wb * inv, lse


@triton.jit
def _merge_lse_pair(acc_a, lse_a, acc_b, lse_b):
    """Merge two normalized attention outputs and base-2 LSE scalars."""
    wa, wb, lse = _lse_pair_weights(lse_a, lse_b)
    return acc_a * wa + acc_b * wb, lse


@triton.jit
def _reduce_lse_chunk(
    out_rot_ptr,
    lse_ptr,
    bh_f,
    m_f,
    M_pad,
    split_k,
    s_base,
    d,
    CHUNK_S: tl.constexpr,
    D: tl.constexpr,
):
    """Single-pass LSE reduction over up to ``CHUNK_S`` splits starting at ``s_base``."""
    s_idx = s_base + tl.arange(0, CHUNK_S)
    s_mask = s_idx < split_k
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
    inv_d, lse_out = _finalize_lse(max_lse, den)
    return acc * inv_d, lse_out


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
    PDL_LAUNCH_DEPENDENTS: tl.constexpr = False,
):
    """Parallel-S stage-1 LSE reduction across SMs for high split_k and small ``B * Hq * Q``."""
    gdc_launch_dependents(PDL_LAUNCH_DEPENDENTS)
    pid = tl.program_id(0).to(tl.int64)
    chunk_id = tl.program_id(1).to(tl.int64)
    hq = pid % Hq
    bsq = pid // Hq
    b = bsq // seq_q
    sq = bsq % seq_q
    bh_f, m_f = _resolve_frozen_row_coords(
        b, hq, sq, Hkv, seq_q, GQA, PACK_GQA, FROZEN_PER_QUERY, M_PAD_PER_Q, FROZEN_GROUP_Q
    )
    d = tl.arange(0, D)
    out_c, lse_c = _reduce_lse_chunk(
        out_rot_ptr, lse_ptr, bh_f, m_f, M_pad, split_k, chunk_id * CHUNK_S, d, CHUNK_S, D
    )
    dst = pid * num_chunks + chunk_id
    tl.store(mid_out_ptr + dst * D + d, out_c)
    tl.store(mid_lse_ptr + dst, lse_c)


def launch_split_kv_reduce_stage1(
    out_rot: torch.Tensor,
    lse: torch.Tensor,
    *,
    q_heads: int,
    kv_heads: int,
    seq_q: int,
    m_out: int,
    eff_split_k: int,
    total_rows: int,
    head_dim: int,
    gqa: int,
    pack_gqa: bool,
    frozen_per_query: bool,
    m_pad_per_q: int,
    frozen_group_q: int,
    stage1_chunk_s: int,
    stage1_warps: int,
    pdl_launch_dependents: bool,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Allocate chunk buffers and launch two-stage Split-KV reduction stage 1."""
    num_chunks = triton.cdiv(eff_split_k, stage1_chunk_s)
    dev = out_rot.device
    mid_out = torch.empty((total_rows, num_chunks, head_dim), dtype=torch.float32, device=dev)
    mid_lse = torch.empty((total_rows, num_chunks), dtype=torch.float32, device=dev)
    with device_context(dev):
        _split_kv_reduce_stage1_kernel[(total_rows, num_chunks)](
            out_rot,
            lse,
            mid_out,
            mid_lse,
            q_heads,
            kv_heads,
            seq_q,
            m_out,
            eff_split_k,
            num_chunks,
            GQA=gqa,
            PACK_GQA=pack_gqa,
            D=head_dim,
            CHUNK_S=stage1_chunk_s,
            FROZEN_PER_QUERY=frozen_per_query,
            M_PAD_PER_Q=m_pad_per_q,
            FROZEN_GROUP_Q=frozen_group_q,
            PDL_LAUNCH_DEPENDENTS=pdl_launch_dependents,
            num_warps=stage1_warps,
        )
    return mid_out, mid_lse, num_chunks


@triton.jit
def _compute_small_tail_bounds(
    tail_len_ptr,
    b,
    sq,
    seq_q,
    tail_cap,
    tail_left,
    tail_right,
    HAS_LEFT: tl.constexpr,
    HAS_RIGHT: tl.constexpr,
):
    """Compute uniform per-query live-tail range ``[t_lo, t_hi_excl)`` and ``open_start``."""
    zero64 = tl.zeros((), dtype=tl.int64)
    active_tail = tl.maximum(0, tl.minimum(tl.load(tail_len_ptr + b).to(tl.int32), tail_cap))
    active_tail64 = active_tail.to(tl.int64)
    seq_q64 = zero64 + seq_q
    q_idx64 = sq.to(tl.int64)
    window_span = active_tail64 + seq_q64

    if HAS_LEFT:
        k_lo, _ = _clamp_tail_bound(active_tail64, seq_q64, q_idx64, tail_left, window_span, -1)
        t_lo = tl.maximum(0, k_lo)
    else:
        t_lo = tl.zeros((), dtype=tl.int32)

    if HAS_RIGHT:
        k_hi, _ = _clamp_tail_bound(active_tail64, seq_q64, q_idx64, tail_right, window_span, 1)
        raw_hi_excl = tl.minimum(active_tail, k_hi + 1)
    else:
        raw_hi_excl = active_tail

    t_hi_excl = tl.maximum(t_lo, raw_hi_excl)
    open_start = raw_hi_excl & (-4)
    return t_lo, t_hi_excl, open_start


@triton.jit
def _fused_small_tail_1d(
    q_row_ptr,
    tk_base,
    tv_base,
    tail_len_ptr,
    tm_ptr,
    tk_st,
    tv_st,
    b,
    sq,
    seq_q,
    tail_cap,
    sm_scale_log2,
    tail_left,
    tail_right,
    d,
    D: tl.constexpr,
    HAS_LEFT: tl.constexpr,
    HAS_RIGHT: tl.constexpr,
    SPARSE_TAIL: tl.constexpr,
    N_BLK: tl.constexpr = 8,
):
    """Fused direct BF16/FP16 small live-tail attention for 1-CTA/head reduce."""
    t_lo, t_hi_excl, open_start = _compute_small_tail_bounds(
        tail_len_ptr, b, sq, seq_q, tail_cap, tail_left, tail_right, HAS_LEFT, HAS_RIGHT
    )
    m_i = tl.full((), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((), dtype=tl.float32)
    acc_t = tl.zeros((D,), dtype=tl.float32)

    if t_lo < t_hi_excl:
        q_vec = tl.load(q_row_ptr + d).to(tl.float32) * sm_scale_log2
        if SPARSE_TAIL:
            tm_word = tl.load(tm_ptr).to(tl.uint32)

        for t_base in range(t_lo, t_hi_excl, N_BLK):
            t_offs = t_base + tl.arange(0, N_BLK)
            valid = t_offs < t_hi_excl
            if SPARSE_TAIL:
                blk_bit = ((t_offs >> 2) & 31).to(tl.uint32)
                in_sel_blk = ((tm_word >> blk_bit) & 1) != 0
                valid = valid & (in_sel_blk | (t_offs >= open_start))
            k_blk = tl.load(
                tk_base + t_offs.to(tl.int64)[:, None] * tk_st + d[None, :],
                mask=valid[:, None],
                other=0.0,
            ).to(tl.float32)
            scores = tl.sum(q_vec[None, :] * k_blk, axis=1)
            scores = tl.where(valid, scores, -float("inf"))

            tile_max = tl.max(scores, axis=0)
            m_new = tl.maximum(m_i, tile_max)
            has_valid = m_new > -float("inf")
            safe_m_new = tl.where(has_valid, m_new, 0.0)
            alpha = tl.where(has_valid & (m_i > -float("inf")), tl.math.exp2(m_i - safe_m_new), 0.0)
            p = tl.where(valid, tl.math.exp2(scores - safe_m_new), 0.0)

            v_blk = tl.load(
                tv_base + t_offs.to(tl.int64)[:, None] * tv_st + d[None, :],
                mask=valid[:, None],
                other=0.0,
            ).to(tl.float32)
            acc_t = acc_t * alpha + tl.sum(p[:, None] * v_blk, axis=0)
            l_i = l_i * alpha + tl.sum(p, axis=0)
            m_i = m_new

    inv_l, lse_t = _finalize_lse(m_i, l_i)
    return acc_t * inv_l, lse_t


@triton.jit
def _wait_global_stores_amd(accelerator_backend: tl.constexpr):
    """Drain in-flight global stores before an LDS-only AMD gfx120x workgroup barrier + atomic."""
    if accelerator_backend == "hip":
        tl.inline_asm_elementwise(
            asm="s_wait_storecnt 0x0;",
            constraints="=v",
            args=[],
            dtype=tl.int32,
            is_pure=False,
            pack=1,
        )


@triton.jit
def _quantize_convrot_stride64_token(
    rot_buf_ptr,
    static_scale_ptr,
    qdata_ptr,
    scale_ptr,
    tok,
    num_groups,
    NUM_GROUPS_PAD: tl.constexpr,
    HAS_STATIC_SCALE: tl.constexpr,
    ACCEL_BACKEND: tl.constexpr,
    RECIP_SCALE: tl.constexpr,
    CACHE_MOD: tl.constexpr = "",
):
    """Zero-SMEM final stride-64 H4 butterfly + INT8 quantize for one token (D=128, gs=256)."""
    g_idx = tl.arange(0, NUM_GROUPS_PAD)
    g_valid = g_idx < num_groups
    i64 = tl.arange(0, 64)
    gb = (tok * num_groups + g_idx[:, None].to(tl.int64)) * 256 + i64[None, :]
    mask = g_valid[:, None]
    a = tl.load(rot_buf_ptr + gb + 0, mask=mask, other=0.0, cache_modifier=CACHE_MOD)
    b_v = tl.load(rot_buf_ptr + gb + 64, mask=mask, other=0.0, cache_modifier=CACHE_MOD)
    c = tl.load(rot_buf_ptr + gb + 128, mask=mask, other=0.0, cache_modifier=CACHE_MOD)
    dv = tl.load(rot_buf_ptr + gb + 192, mask=mask, other=0.0, cache_modifier=CACHE_MOD)
    p = a + b_v
    qv = a - b_v
    r = c + dv
    sv = c - dv
    y0 = (p + sv) * 0.5
    y1 = (p - sv) * 0.5
    y2 = (qv + r) * 0.5
    y3 = (r - qv) * 0.5
    if HAS_STATIC_SCALE:
        scale = tl.load(static_scale_ptr).to(tl.float32)
    else:
        m01 = tl.maximum(tl.abs(y0), tl.abs(y1))
        m23 = tl.maximum(tl.abs(y2), tl.abs(y3))
        amax = tl.max(tl.where(mask, tl.maximum(m01, m23), 0.0))
        scale = int8_scale_from_max(amax, reciprocal_scale=RECIP_SCALE)
    safe_scale = tl.where(scale > 0.0, scale, 1.0)
    qb = qdata_ptr + gb
    tl.store(qb + 0, round_to_int8(y0 / safe_scale, ACCEL_BACKEND), mask=mask)
    tl.store(qb + 64, round_to_int8(y1 / safe_scale, ACCEL_BACKEND), mask=mask)
    tl.store(qb + 128, round_to_int8(y2 / safe_scale, ACCEL_BACKEND), mask=mask)
    tl.store(qb + 192, round_to_int8(y3 / safe_scale, ACCEL_BACKEND), mask=mask)
    tl.store(scale_ptr + tok, scale)


@triton.jit
def _quantize_convrot_token_last_cta(
    rot_buf_ptr,
    grp_amax_ptr,
    static_scale_ptr,
    qdata_ptr,
    scale_ptr,
    tok,
    Hq,
    D: tl.constexpr,
    NUM_HEADS_PAD: tl.constexpr,
    NEEDS_STRIDE64: tl.constexpr,
    HAS_STATIC_SCALE: tl.constexpr,
    ACCEL_BACKEND: tl.constexpr,
    RECIP_SCALE: tl.constexpr,
):
    """Quantize one token's L2-coherent rotated heads to INT8 inside the last finishing CTA."""
    if NEEDS_STRIDE64:
        NUM_GROUPS_PAD: tl.constexpr = 1 if NUM_HEADS_PAD < 2 else (NUM_HEADS_PAD // 2)
        _quantize_convrot_stride64_token(
            rot_buf_ptr,
            static_scale_ptr,
            qdata_ptr,
            scale_ptr,
            tok,
            Hq // 2,
            NUM_GROUPS_PAD,
            HAS_STATIC_SCALE,
            ACCEL_BACKEND,
            RECIP_SCALE,
            ".cg",
        )
    else:
        h_idx = tl.arange(0, NUM_HEADS_PAD)
        amax = tl.max(
            tl.load(
                grp_amax_ptr + tok * Hq + h_idx,
                mask=h_idx < Hq,
                other=0.0,
                cache_modifier=".cg",
            ),
            axis=0,
        )
        scale = int8_scale_from_max(amax, reciprocal_scale=RECIP_SCALE)
        safe_scale = tl.where(scale > 0.0, scale, 1.0)
        in_feats = Hq * D
        tok_base = tok * in_feats.to(tl.int64)
        q_chunk = tl.arange(0, 1024)
        for off0 in range(0, in_feats, 1024):
            col = off0 + q_chunk
            in_col = col < in_feats
            vals = tl.load(
                rot_buf_ptr + tok_base + col.to(tl.int64),
                mask=in_col,
                other=0.0,
                cache_modifier=".cg",
            )
            tl.store(
                qdata_ptr + tok_base + col.to(tl.int64),
                round_to_int8(vals / safe_scale, ACCEL_BACKEND),
                mask=in_col,
            )
        tl.store(scale_ptr + tok, scale)


@triton.jit
def _split_kv_reduce_unrotate_kernel(  # noqa: C901 - multi-mode Triton reduce kernel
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
    BLOCK_S: tl.constexpr = 4,
    FROZEN_PER_QUERY: tl.constexpr = False,
    M_PAD_PER_Q: tl.constexpr = 1,
    FROZEN_GROUP_Q: tl.constexpr = 1,
    FROZEN_FLAT: tl.constexpr = False,
    gate_ptr=None,
    gate_sb=0,
    gate_sq=0,
    gate_sh=0,
    gate_sd=1,
    HAS_GATE: tl.constexpr = False,
    GATE_IS_SCALAR: tl.constexpr = False,
    GATE_CONTIG_D: tl.constexpr = True,
    rot_buf_ptr=None,
    grp_amax_ptr=None,
    done_cnt_ptr=None,
    static_scale_ptr=None,
    scale_ptr=None,
    CONVROT_H4_GROUPS: tl.constexpr = 0,
    NEEDS_STRIDE64: tl.constexpr = False,
    HAS_STATIC_SCALE: tl.constexpr = False,
    USE_LAST_CTA_QUANT: tl.constexpr = False,
    NUM_HEADS_PAD: tl.constexpr = 1,
    ACCEL_BACKEND: tl.constexpr = "cuda",
    RECIP_SCALE: tl.constexpr = False,
    PDL_WAIT: tl.constexpr = False,
    PDL_LAUNCH_DEPENDENTS: tl.constexpr = False,
    PDL_MAX_GRID_X: tl.constexpr = 0,
    q_ptr=None,
    tk_ptr=None,
    tv_ptr=None,
    tail_len_ptr=None,
    tail_mask_ptr=None,
    q_sb=0,
    q_sh=0,
    q_ss=0,
    tk_sb=0,
    tk_sh=0,
    tk_st=0,
    tv_sb=0,
    tv_sh=0,
    tv_st=0,
    tm_sb=0,
    tm_sh=0,
    tm_sq=0,
    tail_cap=0,
    sm_scale_log2=1.0,
    tail_left=-1,
    tail_right=-1,
    FUSED_TAIL: tl.constexpr = False,
    HAS_TAIL_LEFT: tl.constexpr = False,
    HAS_TAIL_RIGHT: tl.constexpr = False,
    SPARSE_TAIL: tl.constexpr = False,
    SPARSE_PER_HEAD: tl.constexpr = False,
    SPARSE_PER_QUERY: tl.constexpr = False,
):
    """Unified Split-KV reduce + inverse RHT + small tail + sinks + gate + ConvRot INT8."""
    pid = tl.program_id(0).to(tl.int64)
    hq = pid % Hq
    tok = pid // Hq
    b = tok // seq_q
    sq = tok % seq_q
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

    # On SM12x PDL (PDL_WAIT=True), fused small live-tail reads only user Q/K/V and prep's
    # tail_mask (ready before frozen decode / stage-1), so running it ahead of gdc_wait overlaps
    # tail work with the primary grid. When PDL_WAIT=False (AMD gfx120x, SM8x), keep it after
    # HAS_FROZEN to avoid extra live SGPR pressure across the split-K reduction loop.
    TAIL_BEFORE_WAIT: tl.constexpr = HAS_TAIL and FUSED_TAIL and PDL_WAIT
    TAIL_N_BLK: tl.constexpr = 16 if (BLOCK_S >= 16 and D == 256) else 8
    if TAIL_BEFORE_WAIT:
        h_kv_t = hq // GQA
        tm_ptr_pre = (
            tail_mask_ptr
            + b * tm_sb
            + (h_kv_t * tm_sh if SPARSE_PER_HEAD else 0)
            + (sq * tm_sq if SPARSE_PER_QUERY else 0)
            if SPARSE_TAIL
            else tail_mask_ptr
        )
        acc_t, lse_t = _fused_small_tail_1d(
            q_ptr + b * q_sb + hq * q_sh + sq * q_ss,
            tk_ptr + b * tk_sb + h_kv_t * tk_sh,
            tv_ptr + b * tv_sb + h_kv_t * tv_sh,
            tail_len_ptr,
            tm_ptr_pre,
            tk_st,
            tv_st,
            b,
            sq,
            seq_q,
            tail_cap,
            sm_scale_log2,
            tail_left,
            tail_right,
            d,
            D=D,
            HAS_LEFT=HAS_TAIL_LEFT,
            HAS_RIGHT=HAS_TAIL_RIGHT,
            SPARSE_TAIL=SPARSE_TAIL,
            N_BLK=TAIL_N_BLK,
        )

    gdc_wait(PDL_WAIT)
    gdc_launch_dependents(PDL_LAUNCH_DEPENDENTS, PDL_MAX_GRID_X)

    if HAS_FROZEN:
        if split_k == 1:
            lse_f = tl.load(lse_ptr + bh_f * M_pad + m_f)
            acc_f_rot = tl.load(out_rot_ptr + (bh_f * M_pad + m_f) * D + d)
        else:
            zero64 = tl.zeros((), dtype=tl.int64)
            acc_f_rot, lse_f = _reduce_lse_chunk(
                out_rot_ptr, lse_ptr, bh_f, m_f, M_pad, split_k, zero64, d, BLOCK_S, D
            )
            for s_base in range(BLOCK_S, split_k, BLOCK_S):
                acc_c, lse_c = _reduce_lse_chunk(
                    out_rot_ptr, lse_ptr, bh_f, m_f, M_pad, split_k, zero64 + s_base, d, BLOCK_S, D
                )
                acc_f_rot, lse_f = _merge_lse_pair(acc_f_rot, lse_f, acc_c, lse_c)
        signs_v = _signed_hadamard_signs(d, D)
        acc_f = tl.reshape(_wht_inreg_rows(tl.reshape(acc_f_rot, (1, D)), 1, D), (D,)) * signs_v

    if HAS_TAIL and (not TAIL_BEFORE_WAIT):
        if FUSED_TAIL:
            h_kv_t = hq // GQA
            tm_ptr_post = (
                tail_mask_ptr
                + b * tm_sb
                + (h_kv_t * tm_sh if SPARSE_PER_HEAD else 0)
                + (sq * tm_sq if SPARSE_PER_QUERY else 0)
                if SPARSE_TAIL
                else tail_mask_ptr
            )
            acc_t, lse_t = _fused_small_tail_1d(
                q_ptr + b * q_sb + hq * q_sh + sq * q_ss,
                tk_ptr + b * tk_sb + h_kv_t * tk_sh,
                tv_ptr + b * tv_sb + h_kv_t * tv_sh,
                tail_len_ptr,
                tm_ptr_post,
                tk_st,
                tv_st,
                b,
                sq,
                seq_q,
                tail_cap,
                sm_scale_log2,
                tail_left,
                tail_right,
                d,
                D=D,
                HAS_LEFT=HAS_TAIL_LEFT,
                HAS_RIGHT=HAS_TAIL_RIGHT,
                SPARSE_TAIL=SPARSE_TAIL,
                N_BLK=TAIL_N_BLK,
            )
        elif tail_split_k == 1:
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
            inv_t, lse_t = _finalize_lse(max_lse_t, den_t)
            acc_t = acc_t * inv_t

    if HAS_FROZEN and HAS_TAIL:
        out_final, lse_final_log2 = _merge_lse_pair(acc_f, lse_f, acc_t, lse_t)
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
        s_fac, _, lse_final_log2 = _lse_pair_weights(lse_final_log2, sink_log2)
        out_final = out_final * s_fac

    if HAS_GATE:
        g_base = gate_ptr + b * gate_sb + sq * gate_sq + hq * gate_sh
        if GATE_IS_SCALAR:
            g_val = tl.load(g_base).to(tl.float32)
        elif GATE_CONTIG_D:
            g_val = tl.load(g_base + d).to(tl.float32)
        else:
            g_val = tl.load(g_base + d.to(tl.int64) * gate_sd).to(tl.float32)
        out_final = out_final * tl.sigmoid(g_val)

    lse_ln = tl.where(lse_final_log2 > -float("inf"), lse_final_log2 * LN2, -float("inf"))
    tl.store(final_lse_ptr + pid, lse_ln)

    if CONVROT_H4_GROUPS > 0:
        out_final = rotate_hadamard_groups(out_final, D, CONVROT_H4_GROUPS, normalize=True)
        if HAS_STATIC_SCALE and (not NEEDS_STRIDE64):
            scale = tl.load(static_scale_ptr).to(tl.float32)
            safe_scale = tl.where(scale > 0.0, scale, 1.0)
            tl.store(
                final_out_ptr + pid * D + d,
                round_to_int8(out_final / safe_scale, ACCEL_BACKEND),
            )
            if hq == 0:
                tl.store(scale_ptr + tok, scale)
        elif USE_LAST_CTA_QUANT:
            tl.store(rot_buf_ptr + pid * D + d, out_final, cache_modifier=".cg")
            if not NEEDS_STRIDE64:
                tl.store(
                    grp_amax_ptr + pid,
                    tl.max(tl.abs(out_final), axis=0),
                    cache_modifier=".cg",
                )
            _wait_global_stores_amd(ACCEL_BACKEND)
            done = tl.atomic_add(done_cnt_ptr + tok, 1, sem="acq_rel", scope="gpu")
            if done == Hq - 1:
                _quantize_convrot_token_last_cta(
                    rot_buf_ptr,
                    grp_amax_ptr,
                    static_scale_ptr,
                    final_out_ptr,
                    scale_ptr,
                    tok,
                    Hq,
                    D,
                    NUM_HEADS_PAD,
                    NEEDS_STRIDE64,
                    HAS_STATIC_SCALE,
                    ACCEL_BACKEND,
                    RECIP_SCALE,
                )
        else:
            tl.store(rot_buf_ptr + pid * D + d, out_final)
            if not NEEDS_STRIDE64:
                tl.store(grp_amax_ptr + pid, tl.max(tl.abs(out_final), axis=0))
    else:
        tl.store(final_out_ptr + pid * D + d, out_final.to(final_out_ptr.dtype.element_ty))


@triton.jit
def _quantize_convrot_groups_kernel(
    rot_buf_ptr,  # [total_tokens, Hq, D] fp32 (already ConvRot H4-rotated)
    grp_amax_ptr,  # [total_tokens, Hq] fp32 (per-head absmax)
    qdata_ptr,  # [total_tokens, Hq * D] int8
    scale_ptr,  # [total_tokens] fp32
    Hq,
    NUM_HEADS_PAD: tl.constexpr,
    D: tl.constexpr,
    ACCEL_BACKEND: tl.constexpr,
    RECIP_SCALE: tl.constexpr = False,
    PDL_WAIT: tl.constexpr = False,
    PDL_LAUNCH_DEPENDENTS: tl.constexpr = False,
    PDL_MAX_GRID_X: tl.constexpr = 0,
):
    """Parallel 1-CTA/head dynamic INT8 quantization from L2-hot rotated FP32 and per-head amax."""
    gdc_launch_dependents(PDL_LAUNCH_DEPENDENTS, PDL_MAX_GRID_X)
    gdc_wait(PDL_WAIT)
    pid = tl.program_id(0).to(tl.int64)
    tok = pid // Hq
    hq = pid % Hq
    h_idx = tl.arange(0, NUM_HEADS_PAD)
    amax = tl.max(tl.load(grp_amax_ptr + tok * Hq + h_idx, mask=h_idx < Hq, other=0.0), axis=0)
    scale = int8_scale_from_max(amax, reciprocal_scale=RECIP_SCALE)
    safe_scale = tl.where(scale > 0.0, scale, 1.0)
    d = tl.arange(0, D)
    vals = tl.load(rot_buf_ptr + pid * D + d)
    tl.store(qdata_ptr + pid * D + d, round_to_int8(vals / safe_scale, ACCEL_BACKEND))
    if hq == 0:
        tl.store(scale_ptr + tok, scale)


@triton.jit
def _quantize_convrot_stride64_kernel(
    rot_buf_ptr,  # [total_tokens, num_groups * 256] fp32 (H4(64) per 128-elem head)
    static_scale_ptr,
    qdata_ptr,  # [total_tokens, num_groups * 256] int8
    scale_ptr,  # [total_tokens] fp32
    num_groups,
    NUM_GROUPS_PAD: tl.constexpr,
    HAS_STATIC_SCALE: tl.constexpr,
    ACCEL_BACKEND: tl.constexpr,
    RECIP_SCALE: tl.constexpr = False,
    PDL_WAIT: tl.constexpr = False,
    PDL_LAUNCH_DEPENDENTS: tl.constexpr = False,
    PDL_MAX_GRID_X: tl.constexpr = 0,
):
    """Zero-SMEM final stride-64 H4 butterfly + INT8 quantize for D=128, group_size=256."""
    gdc_launch_dependents(PDL_LAUNCH_DEPENDENTS, PDL_MAX_GRID_X)
    gdc_wait(PDL_WAIT)
    _quantize_convrot_stride64_token(
        rot_buf_ptr,
        static_scale_ptr,
        qdata_ptr,
        scale_ptr,
        tl.program_id(0).to(tl.int64),
        num_groups,
        NUM_GROUPS_PAD,
        HAS_STATIC_SCALE,
        ACCEL_BACKEND,
        RECIP_SCALE,
        "",
    )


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
