"""Pure shared Triton GPU split-KV LSE merge, inverse-RHT, and ConvRot INT8 kernels."""

# Triton JIT kernels use wide pointer signatures.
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
from piper_kernels.weights._convrot.kernels import rotate_hadamard_groups

from ._primitives import (
    LN2,
    LOG2E,
    _clamp_tail_bound,
    _finalize_lse,
    _log2_pow2,
    _signed_hadamard_signs,
    _wht_inreg_rows,
)


@triton.jit
def _resolve_frozen_row_coords(
    b,
    hq,
    sq,
    num_kv_heads,
    seq_q,
    gqa: tl.constexpr,
    pack_gqa: tl.constexpr,
    frozen_per_query: tl.constexpr,
    m_pad_per_q: tl.constexpr,
    frozen_group_q: tl.constexpr,
):
    """Map logical ``(b, hq, sq)`` to ``(bh_f, m_f)`` inside frozen ``out_rot`` / ``lse``."""
    if frozen_per_query:
        h_eff_f = hq // gqa
        g_f = hq % gqa
        if frozen_group_q > 1:
            grp_f = sq // frozen_group_q
            q_loc_f = sq % frozen_group_q
            m_f = grp_f * m_pad_per_q + q_loc_f * gqa + g_f
        else:
            m_f = sq * m_pad_per_q + g_f
        return b * num_kv_heads + h_eff_f, m_f
    if pack_gqa:
        return b * num_kv_heads + (hq // gqa), (hq % gqa) * seq_q + sq
    return b * (num_kv_heads * gqa) + hq, sq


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
    m_pad,
    split_k,
    s_base,
    d,
    chunk_s: tl.constexpr,
    head_dim: tl.constexpr,
):
    """Single-pass LSE reduction over up to ``CHUNK_S`` splits starting at ``s_base``."""
    s_idx = s_base + tl.arange(0, chunk_s)
    s_mask = s_idx < split_k
    lse_blk = tl.load(
        lse_ptr + (bh_f * split_k + s_idx) * m_pad + m_f, mask=s_mask, other=-float("inf")
    )
    max_lse = tl.max(lse_blk, axis=0)
    safe_m = tl.where(max_lse > -float("inf"), max_lse, 0.0)
    valid_s = s_mask & (lse_blk > -float("inf"))
    w_blk = tl.where(valid_s, tl.math.exp2(lse_blk - safe_m), 0.0)
    den = tl.sum(w_blk, axis=0)
    # Load with s_mask (independent of lse_blk) so o_blk prefetches in parallel with lse_blk,
    # then select 0.0 for empty splits (lse == -inf) to remain NaN-safe on uninitialized out_rot.
    o_blk = tl.load(
        out_rot_ptr + ((bh_f * split_k + s_idx[:, None]) * m_pad + m_f) * head_dim + d[None, :],
        mask=s_mask[:, None],
        other=0.0,
    )
    acc = tl.sum(tl.where(valid_s[:, None], o_blk * w_blk[:, None], 0.0), axis=0)
    inv_d, lse_out = _finalize_lse(max_lse, den)
    return acc * inv_d, lse_out


@triton.jit
def trellis_kv_split_reduce_stage1_kernel(
    out_rot_ptr,
    lse_ptr,
    mid_out_ptr,
    mid_lse_ptr,
    num_q_heads,
    num_kv_heads,
    seq_q,
    m_pad,
    split_k,
    num_chunks,
    gqa: tl.constexpr,
    pack_gqa: tl.constexpr,
    head_dim: tl.constexpr,
    chunk_s: tl.constexpr,
    frozen_per_query: tl.constexpr = False,
    m_pad_per_q: tl.constexpr = 1,
    frozen_group_q: tl.constexpr = 1,
    pdl_launch_dependents: tl.constexpr = False,
):
    """Parallel-S stage-1 LSE reduction across SMs for high split_k and small ``B * Hq * Q``."""
    gdc_launch_dependents(pdl_launch_dependents)
    pid = tl.program_id(0).to(tl.int64)
    chunk_id = tl.program_id(1).to(tl.int64)
    hq = pid % num_q_heads
    bsq = pid // num_q_heads
    b = bsq // seq_q
    sq = bsq % seq_q
    bh_f, m_f = _resolve_frozen_row_coords(
        b, hq, sq, num_kv_heads, seq_q, gqa, pack_gqa, frozen_per_query, m_pad_per_q, frozen_group_q
    )
    d = tl.arange(0, head_dim)
    out_c, lse_c = _reduce_lse_chunk(
        out_rot_ptr, lse_ptr, bh_f, m_f, m_pad, split_k, chunk_id * chunk_s, d, chunk_s, head_dim
    )
    dst = pid * num_chunks + chunk_id
    tl.store(mid_out_ptr + dst * head_dim + d, out_c)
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
    has_left: tl.constexpr,
    has_right: tl.constexpr,
    block_tokens: tl.constexpr = 1,
):
    """Compute uniform per-query live-tail range ``[t_lo, t_hi_excl)`` and ``open_start``."""
    zero64 = tl.zeros((), dtype=tl.int64)
    active_tail = tl.maximum(0, tl.minimum(tl.load(tail_len_ptr + b).to(tl.int32), tail_cap))
    active_tail64 = active_tail.to(tl.int64)
    seq_q64 = zero64 + seq_q
    q_idx64 = sq.to(tl.int64)
    window_span = active_tail64 + seq_q64

    if has_left:
        k_lo, _ = _clamp_tail_bound(active_tail64, seq_q64, q_idx64, tail_left, window_span, -1)
        t_lo = tl.maximum(0, k_lo)
    else:
        t_lo = tl.zeros((), dtype=tl.int32)

    if has_right:
        k_hi, _ = _clamp_tail_bound(active_tail64, seq_q64, q_idx64, tail_right, window_span, 1)
        raw_hi_excl = tl.minimum(active_tail, k_hi + 1)
    else:
        raw_hi_excl = active_tail

    t_hi_excl = tl.maximum(t_lo, raw_hi_excl)
    open_start = raw_hi_excl & (-block_tokens)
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
    head_dim: tl.constexpr,
    has_left: tl.constexpr,
    has_right: tl.constexpr,
    sparse_tail: tl.constexpr,
    n_blk: tl.constexpr = 8,
    tail_mask_words: tl.constexpr = 1,
    block_tokens: tl.constexpr = 1,
):
    """Fused direct BF16/FP16 small live-tail attention for 1-CTA/head reduce."""
    log2_bt: tl.constexpr = _log2_pow2(block_tokens)
    t_lo, t_hi_excl, open_start = _compute_small_tail_bounds(
        tail_len_ptr,
        b,
        sq,
        seq_q,
        tail_cap,
        tail_left,
        tail_right,
        has_left,
        has_right,
        block_tokens=block_tokens,
    )
    m_i = tl.full((), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((), dtype=tl.float32)
    acc_t = tl.zeros((head_dim,), dtype=tl.float32)

    if t_lo < t_hi_excl:
        q_vec = tl.load(q_row_ptr + d).to(tl.float32) * sm_scale_log2
        if sparse_tail and tail_mask_words <= 2:
            tm_w0 = tl.load(tm_ptr).to(tl.uint32)
            tm_w1 = tl.load(tm_ptr + 1).to(tl.uint32) if tail_mask_words == 2 else tm_w0
        else:
            tm_w0 = tl.full((), 0, dtype=tl.uint32)
            tm_w1 = tm_w0

        for t_base in range(t_lo, t_hi_excl, n_blk):
            t_offs = t_base + tl.arange(0, n_blk)
            valid = t_offs < t_hi_excl
            if sparse_tail:
                if tail_mask_words <= 1:
                    tm_word = tm_w0
                elif tail_mask_words == 2:
                    tm_word = tl.where(t_offs < (32 * block_tokens), tm_w0, tm_w1)
                else:
                    w_idx = t_offs >> (5 + log2_bt)
                    tm_word = tl.load(
                        tm_ptr + w_idx.to(tl.int64),
                        mask=valid & (w_idx < tail_mask_words),
                        other=0,
                    ).to(tl.uint32)
                blk_bit = ((t_offs & 31) if log2_bt == 0 else ((t_offs >> log2_bt) & 31)).to(
                    tl.uint32
                )
                in_sel_blk = ((tm_word >> blk_bit) & 1) != 0
                if block_tokens > 1:
                    valid = valid & (in_sel_blk | (t_offs >= open_start))
                else:
                    valid = valid & in_sel_blk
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
    num_groups_pad: tl.constexpr,
    has_static_scale: tl.constexpr,
    recip_scale: tl.constexpr,
    cache_mod: tl.constexpr = "",
):
    """Zero-SMEM final stride-64 H4 butterfly + INT8 quantize for one token (D=128, gs=256)."""
    g_idx = tl.arange(0, num_groups_pad)
    g_valid = g_idx < num_groups
    i64 = tl.arange(0, 64)
    gb = (tok * num_groups + g_idx[:, None].to(tl.int64)) * 256 + i64[None, :]
    mask = g_valid[:, None]
    a = tl.load(rot_buf_ptr + gb + 0, mask=mask, other=0.0, cache_modifier=cache_mod)
    b_v = tl.load(rot_buf_ptr + gb + 64, mask=mask, other=0.0, cache_modifier=cache_mod)
    c = tl.load(rot_buf_ptr + gb + 128, mask=mask, other=0.0, cache_modifier=cache_mod)
    dv = tl.load(rot_buf_ptr + gb + 192, mask=mask, other=0.0, cache_modifier=cache_mod)
    p = a + b_v
    qv = a - b_v
    r = c + dv
    sv = c - dv
    y0 = (p + sv) * 0.5
    y1 = (p - sv) * 0.5
    y2 = (qv + r) * 0.5
    y3 = (r - qv) * 0.5
    if has_static_scale:
        scale = tl.load(static_scale_ptr).to(tl.float32)
    else:
        m01 = tl.maximum(tl.abs(y0), tl.abs(y1))
        m23 = tl.maximum(tl.abs(y2), tl.abs(y3))
        amax = tl.max(tl.where(mask, tl.maximum(m01, m23), 0.0))
        scale = int8_scale_from_max(amax, reciprocal_scale=recip_scale)
    safe_scale = tl.where(scale > 0.0, scale, 1.0)
    qb = qdata_ptr + gb
    tl.store(qb + 0, round_to_int8(y0 / safe_scale), mask=mask)
    tl.store(qb + 64, round_to_int8(y1 / safe_scale), mask=mask)
    tl.store(qb + 128, round_to_int8(y2 / safe_scale), mask=mask)
    tl.store(qb + 192, round_to_int8(y3 / safe_scale), mask=mask)
    tl.store(scale_ptr + tok, scale)


@triton.jit
def _quantize_convrot_token_last_cta(
    rot_buf_ptr,
    grp_amax_ptr,
    static_scale_ptr,
    qdata_ptr,
    scale_ptr,
    tok,
    num_q_heads,
    head_dim: tl.constexpr,
    num_heads_pad: tl.constexpr,
    needs_stride64: tl.constexpr,
    has_static_scale: tl.constexpr,
    recip_scale: tl.constexpr,
    accelerator_backend: tl.constexpr = "cuda",
):
    """Quantize one token's L2-coherent rotated heads to INT8 inside the last finishing CTA."""
    if needs_stride64:
        num_groups_pad: tl.constexpr = 1 if num_heads_pad < 2 else (num_heads_pad // 2)
        _quantize_convrot_stride64_token(
            rot_buf_ptr,
            static_scale_ptr,
            qdata_ptr,
            scale_ptr,
            tok,
            num_q_heads // 2,
            num_groups_pad,
            has_static_scale,
            recip_scale,
            ".cg",
        )
    else:
        q_blk: tl.constexpr = 4096 if accelerator_backend == "hip" else 1024
        h_idx = tl.arange(0, num_heads_pad)
        amax = tl.max(
            tl.load(
                grp_amax_ptr + tok * num_q_heads + h_idx,
                mask=h_idx < num_q_heads,
                other=0.0,
                cache_modifier=".cg",
            ),
            axis=0,
        )
        scale = int8_scale_from_max(amax, reciprocal_scale=recip_scale)
        safe_scale = tl.where(scale > 0.0, scale, 1.0)
        in_feats = num_q_heads * head_dim
        tok_base = tok * in_feats.to(tl.int64)
        q_chunk = tl.arange(0, q_blk)
        for off0 in range(0, in_feats, q_blk):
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
                round_to_int8(vals / safe_scale),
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
    num_q_heads,
    num_kv_heads,
    seq_q,
    m_pad,
    split_k,
    m_pad_tail,
    tail_split_k,
    gqa: tl.constexpr,
    pack_gqa: tl.constexpr,
    head_dim: tl.constexpr,
    has_frozen: tl.constexpr,
    has_tail: tl.constexpr,
    has_sinks: tl.constexpr,
    block_s: tl.constexpr = 4,
    frozen_per_query: tl.constexpr = False,
    m_pad_per_q: tl.constexpr = 1,
    frozen_group_q: tl.constexpr = 1,
    frozen_flat: tl.constexpr = False,
    gate_ptr=None,
    gate_sb=0,
    gate_sq=0,
    gate_sh=0,
    gate_sd=1,
    has_gate: tl.constexpr = False,
    gate_is_scalar: tl.constexpr = False,
    gate_contig_d: tl.constexpr = True,
    rot_buf_ptr=None,
    grp_amax_ptr=None,
    done_cnt_ptr=None,
    static_scale_ptr=None,
    scale_ptr=None,
    convrot_h4_groups: tl.constexpr = 0,
    needs_stride64: tl.constexpr = False,
    has_static_scale: tl.constexpr = False,
    use_last_cta_quant: tl.constexpr = False,
    num_heads_pad: tl.constexpr = 1,
    accelerator_backend: tl.constexpr = "cuda",
    recip_scale: tl.constexpr = False,
    pdl_wait: tl.constexpr = False,
    pdl_launch_dependents: tl.constexpr = False,
    pdl_max_grid_x: tl.constexpr = 0,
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
    fused_tail: tl.constexpr = False,
    has_tail_left: tl.constexpr = False,
    has_tail_right: tl.constexpr = False,
    sparse_tail: tl.constexpr = False,
    sparse_per_head: tl.constexpr = False,
    sparse_per_query: tl.constexpr = False,
    tail_mask_words: tl.constexpr = 1,
    block_tokens: tl.constexpr = 1,
    num_pages_ptr=None,
    has_num_pages: tl.constexpr = False,
):
    """Unified Split-KV reduce + inverse RHT + small tail + sinks + gate + ConvRot INT8."""
    pid = tl.program_id(0).to(tl.int64)
    hq = pid % num_q_heads
    tok = pid // num_q_heads
    b = tok // seq_q
    sq = tok % seq_q
    # Hoist read-only num_pages load ahead of index math and gdc_wait(pdl_wait) so
    # its latency hides behind PDL / tail work instead of serializing frozen loads.
    skip_frozen = (
        tl.load(num_pages_ptr + b).to(tl.int32) <= 0 if (has_frozen and has_num_pages) else False
    )
    if pack_gqa:
        h_eff_t = hq // gqa
        g_t = hq % gqa
        m_t = g_t * seq_q + sq
        bh_t = b * num_kv_heads + h_eff_t
    else:
        m_t = sq
        bh_t = b * num_q_heads + hq

    if frozen_flat:
        bh_f = pid
        m_f = tl.zeros((), dtype=tl.int64)
    else:
        bh_f, m_f = _resolve_frozen_row_coords(
            b,
            hq,
            sq,
            num_kv_heads,
            seq_q,
            gqa,
            pack_gqa,
            frozen_per_query,
            m_pad_per_q,
            frozen_group_q,
        )

    d = tl.arange(0, head_dim)

    # On NVIDIA PDL (PDL_WAIT=True), fused small live-tail reads only user Q/K/V and prep's
    # tail_mask (ready before frozen decode / stage-1), so running it ahead of gdc_wait overlaps
    # tail work with the primary grid. When PDL_WAIT=False (non-PDL targets), keep it after
    # HAS_FROZEN to avoid extra live SGPR pressure across the split-K reduction loop.
    tail_before_wait: tl.constexpr = has_tail and fused_tail and pdl_wait
    tail_n_blk: tl.constexpr = 16 if (block_s >= 16 and head_dim == 256) else 8
    if tail_before_wait:
        h_kv_t = hq // gqa
        tm_ptr_pre = (
            tail_mask_ptr
            + b * tm_sb
            + (h_kv_t * tm_sh if sparse_per_head else 0)
            + (sq * tm_sq if sparse_per_query else 0)
            if sparse_tail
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
            head_dim=head_dim,
            has_left=has_tail_left,
            has_right=has_tail_right,
            sparse_tail=sparse_tail,
            n_blk=tail_n_blk,
            tail_mask_words=tail_mask_words,
            block_tokens=block_tokens,
        )

    gdc_wait(pdl_wait)
    gdc_launch_dependents(pdl_launch_dependents, pdl_max_grid_x)

    if has_frozen:
        if skip_frozen:
            lse_f = tl.full((), -float("inf"), dtype=tl.float32)
            acc_f = tl.zeros((head_dim,), dtype=tl.float32)
        else:
            if split_k == 1:
                lse_f = tl.load(lse_ptr + bh_f * m_pad + m_f)
                acc_f_rot = tl.load(
                    out_rot_ptr + (bh_f * m_pad + m_f) * head_dim + d,
                    mask=lse_f > -float("inf"),
                    other=0.0,
                )
            else:
                zero64 = tl.zeros((), dtype=tl.int64)
                acc_f_rot, lse_f = _reduce_lse_chunk(
                    out_rot_ptr, lse_ptr, bh_f, m_f, m_pad, split_k, zero64, d, block_s, head_dim
                )
                for s_base in range(block_s, split_k, block_s):
                    acc_c, lse_c = _reduce_lse_chunk(
                        out_rot_ptr,
                        lse_ptr,
                        bh_f,
                        m_f,
                        m_pad,
                        split_k,
                        zero64 + s_base,
                        d,
                        block_s,
                        head_dim,
                    )
                    acc_f_rot, lse_f = _merge_lse_pair(acc_f_rot, lse_f, acc_c, lse_c)
            signs_v = _signed_hadamard_signs(d, head_dim)
            acc_f = (
                tl.reshape(
                    _wht_inreg_rows(tl.reshape(acc_f_rot, (1, head_dim)), 1, head_dim),
                    (head_dim,),
                )
                * signs_v
            )

    if has_tail and (not tail_before_wait):
        if fused_tail:
            h_kv_t = hq // gqa
            tm_ptr_post = (
                tail_mask_ptr
                + b * tm_sb
                + (h_kv_t * tm_sh if sparse_per_head else 0)
                + (sq * tm_sq if sparse_per_query else 0)
                if sparse_tail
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
                head_dim=head_dim,
                has_left=has_tail_left,
                has_right=has_tail_right,
                sparse_tail=sparse_tail,
                n_blk=tail_n_blk,
                tail_mask_words=tail_mask_words,
                block_tokens=block_tokens,
            )
        elif tail_split_k == 1:
            lse_t = tl.load(tail_lse_ptr + bh_t * m_pad_tail + m_t)
            acc_t = tl.load(tail_out_ptr + (bh_t * m_pad_tail + m_t) * head_dim + d)
        else:
            max_lse_t = -float("inf")
            for s in range(tail_split_k):
                lse_s = tl.load(tail_lse_ptr + (bh_t * tail_split_k + s) * m_pad_tail + m_t)
                max_lse_t = tl.maximum(max_lse_t, lse_s)
            has_t = max_lse_t > -float("inf")
            safe_mt = tl.where(has_t, max_lse_t, 0.0)
            acc_t = tl.zeros((head_dim,), dtype=tl.float32)
            den_t = 0.0
            for s in range(tail_split_k):
                lse_s = tl.load(tail_lse_ptr + (bh_t * tail_split_k + s) * m_pad_tail + m_t)
                w = tl.where(lse_s > -float("inf"), tl.math.exp2(lse_s - safe_mt), 0.0)
                den_t += w
                o_s = tl.load(
                    tail_out_ptr + ((bh_t * tail_split_k + s) * m_pad_tail + m_t) * head_dim + d
                )
                acc_t += o_s * w
            inv_t, lse_t = _finalize_lse(max_lse_t, den_t)
            acc_t = acc_t * inv_t

    if has_frozen and has_tail:
        out_final, lse_final_log2 = _merge_lse_pair(acc_f, lse_f, acc_t, lse_t)
    elif has_frozen:
        out_final = acc_f
        lse_final_log2 = lse_f
    elif has_tail:
        out_final = acc_t
        lse_final_log2 = lse_t
    else:
        out_final = tl.zeros((head_dim,), dtype=tl.float32)
        lse_final_log2 = -float("inf")

    if has_sinks:
        sink_log2 = tl.load(sinks_ptr + hq * sinks_stride).to(tl.float32) * LOG2E
        s_fac, _, lse_final_log2 = _lse_pair_weights(lse_final_log2, sink_log2)
        out_final = out_final * s_fac

    if has_gate:
        g_base = gate_ptr + b * gate_sb + sq * gate_sq + hq * gate_sh
        if gate_is_scalar:
            g_val = tl.load(g_base).to(tl.float32)
        elif gate_contig_d:
            g_val = tl.load(g_base + d).to(tl.float32)
        else:
            g_val = tl.load(g_base + d.to(tl.int64) * gate_sd).to(tl.float32)
        out_final = out_final * tl.sigmoid(g_val)

    lse_ln = tl.where(lse_final_log2 > -float("inf"), lse_final_log2 * LN2, -float("inf"))
    tl.store(final_lse_ptr + pid, lse_ln)

    if convrot_h4_groups > 0:
        # On NVIDIA CUDA, _wht_inreg_rows already allocates SMEM and multi-warp reduce
        # (num_warps > 1) violates rotate_hadamard_warp32's 1-warp/256-elem contract,
        # causing register spills and occupancy loss; keep warp32 H4 on AMD HIP only.
        use_w32_h4: tl.constexpr = (
            accelerator_backend == "hip"
            and head_dim == 256
            and (
                convrot_h4_groups == 16  # noqa: PLR1714 - Triton constexpr avoids set membership
                or convrot_h4_groups == 64
                or convrot_h4_groups == 256
            )
        )
        out_final = rotate_hadamard_groups(
            out_final,
            head_dim,
            convrot_h4_groups,
            normalize=True,
            use_warp32=use_w32_h4,
            accelerator_backend=accelerator_backend,
        )
        if has_static_scale and (not needs_stride64):
            scale = tl.load(static_scale_ptr).to(tl.float32)
            safe_scale = tl.where(scale > 0.0, scale, 1.0)
            tl.store(
                final_out_ptr + pid * head_dim + d,
                round_to_int8(out_final / safe_scale),
            )
            if hq == 0:
                tl.store(scale_ptr + tok, scale)
        elif use_last_cta_quant:
            tl.store(rot_buf_ptr + pid * head_dim + d, out_final, cache_modifier=".cg")
            if not needs_stride64:
                tl.store(
                    grp_amax_ptr + pid,
                    tl.max(tl.abs(out_final), axis=0),
                    cache_modifier=".cg",
                )
            if arrive_last_cta(
                done_cnt_ptr + tok, num_q_heads, accelerator_backend, reset_on_last=True
            ):
                _quantize_convrot_token_last_cta(
                    rot_buf_ptr,
                    grp_amax_ptr,
                    static_scale_ptr,
                    final_out_ptr,
                    scale_ptr,
                    tok,
                    num_q_heads,
                    head_dim,
                    num_heads_pad,
                    needs_stride64,
                    has_static_scale,
                    recip_scale,
                    accelerator_backend,
                )
        else:
            tl.store(rot_buf_ptr + pid * head_dim + d, out_final)
            if not needs_stride64:
                tl.store(grp_amax_ptr + pid, tl.max(tl.abs(out_final), axis=0))
    else:
        tl.store(final_out_ptr + pid * head_dim + d, out_final.to(final_out_ptr.dtype.element_ty))


@triton.jit
def trellis_kv_quantize_convrot_groups_kernel(
    rot_buf_ptr,  # [total_tokens, Hq, D] fp32 (already ConvRot H4-rotated)
    grp_amax_ptr,  # [total_tokens, Hq] fp32 (per-head absmax)
    qdata_ptr,  # [total_tokens, Hq * D] int8
    scale_ptr,  # [total_tokens] fp32
    num_q_heads,
    num_heads_pad: tl.constexpr,
    head_dim: tl.constexpr,
    recip_scale: tl.constexpr = False,
    pdl_wait: tl.constexpr = False,
    pdl_launch_dependents: tl.constexpr = False,
    pdl_max_grid_x: tl.constexpr = 0,
):
    """Parallel 1-CTA/head dynamic INT8 quantization from L2-hot rotated FP32 and per-head amax."""
    gdc_launch_dependents(pdl_launch_dependents, pdl_max_grid_x)
    gdc_wait(pdl_wait)
    pid = tl.program_id(0).to(tl.int64)
    tok = pid // num_q_heads
    hq = pid % num_q_heads
    h_idx = tl.arange(0, num_heads_pad)
    amax = tl.max(
        tl.load(grp_amax_ptr + tok * num_q_heads + h_idx, mask=h_idx < num_q_heads, other=0.0),
        axis=0,
    )
    scale = int8_scale_from_max(amax, reciprocal_scale=recip_scale)
    safe_scale = tl.where(scale > 0.0, scale, 1.0)
    d = tl.arange(0, head_dim)
    vals = tl.load(rot_buf_ptr + pid * head_dim + d)
    tl.store(qdata_ptr + pid * head_dim + d, round_to_int8(vals / safe_scale))
    if hq == 0:
        tl.store(scale_ptr + tok, scale)


@triton.jit
def trellis_kv_quantize_convrot_stride64_kernel(
    rot_buf_ptr,  # [total_tokens, num_groups * 256] fp32 (H4(64) per 128-elem head)
    static_scale_ptr,
    qdata_ptr,  # [total_tokens, num_groups * 256] int8
    scale_ptr,  # [total_tokens] fp32
    num_groups,
    num_groups_pad: tl.constexpr,
    has_static_scale: tl.constexpr,
    recip_scale: tl.constexpr = False,
    pdl_wait: tl.constexpr = False,
    pdl_launch_dependents: tl.constexpr = False,
    pdl_max_grid_x: tl.constexpr = 0,
):
    """Zero-SMEM final stride-64 H4 butterfly + INT8 quantize for D=128, group_size=256."""
    gdc_launch_dependents(pdl_launch_dependents, pdl_max_grid_x)
    gdc_wait(pdl_wait)
    _quantize_convrot_stride64_token(
        rot_buf_ptr,
        static_scale_ptr,
        qdata_ptr,
        scale_ptr,
        tl.program_id(0).to(tl.int64),
        num_groups,
        num_groups_pad,
        has_static_scale,
        recip_scale,
        "",
    )


__all__ = [
    "trellis_kv_quantize_convrot_groups_kernel",
    "trellis_kv_quantize_convrot_stride64_kernel",
    "trellis_kv_split_reduce_stage1_kernel",
    "trellis_kv_split_reduce_unrotate_kernel",
]
