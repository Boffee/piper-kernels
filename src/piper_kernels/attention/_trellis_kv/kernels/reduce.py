"""Pure shared Triton GPU split-KV LSE merge, inverse-RHT, and ConvRot INT8 kernels."""

# Triton JIT kernels use uppercase constexpr conventions and wide pointer signatures.
# ruff: noqa: N803, N806, PLR0912, PLR0915
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false, reportOptionalMemberAccess=false, reportUnboundVariable=false

from __future__ import annotations

import triton
import triton.language as tl

from piper_kernels._triton.primitives import (
    arrive_last_cta,
    gdc_launch_dependents,
    gdc_wait,
    int8_scale_from_max,
    round_to_int8,
)
from piper_kernels.weights._convrot.triton import rotate_hadamard_groups

from ._primitives import (
    LN2,
    LOG2E,
    _clamp_tail_bound,
    _finalize_lse,
    _signed_hadamard_signs,
    _wht_inreg_rows,
)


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
def trellis_kv_split_reduce_stage1_kernel(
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
def trellis_kv_split_reduce_unrotate_kernel(  # noqa: C901 - multi-mode Triton reduce kernel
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

    # On NVIDIA PDL (PDL_WAIT=True), fused small live-tail reads only user Q/K/V and prep's
    # tail_mask (ready before frozen decode / stage-1), so running it ahead of gdc_wait overlaps
    # tail work with the primary grid. When PDL_WAIT=False (non-PDL targets), keep it after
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
            if arrive_last_cta(done_cnt_ptr + tok, Hq, ACCEL_BACKEND):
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
def trellis_kv_quantize_convrot_groups_kernel(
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
def trellis_kv_quantize_convrot_stride64_kernel(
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


__all__ = [
    "trellis_kv_quantize_convrot_groups_kernel",
    "trellis_kv_quantize_convrot_stride64_kernel",
    "trellis_kv_split_reduce_stage1_kernel",
    "trellis_kv_split_reduce_unrotate_kernel",
]
