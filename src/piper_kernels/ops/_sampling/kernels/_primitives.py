"""Shared Triton JIT primitives for 2-pass sampling and speculative verification."""

# Triton JIT helpers use constexpr/layout patterns not modeled by static type stubs.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false
# pyright: reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false
# pyright: reportOperatorIssue=false, reportReturnType=false

from __future__ import annotations

import triton
import triton.language as tl
from triton.language.extra import libdevice

from piper_kernels._triton.primitives import (
    f32_to_sortable_u32,
    unpack_f32_topk_key,
)

_U32_NEG_INF = tl.constexpr(0x007FFFFF)
_U32_MIN_FINITE = tl.constexpr(0x00800000)
_U32_POS_INF = tl.constexpr(0xFF800000)
_INVALID_SORT_KEY_U64 = tl.constexpr(0xFFFFFFFF00000000)


@triton.jit
def _load_compacted_top64(
    cand_keys_ptr, row_i64, actual_cnt, fast_k: tl.constexpr, compact_cap: tl.constexpr
):
    """Load ``actual_cnt <= compact_cap`` compacted keys and unpack descending top-64."""
    offs_c = tl.arange(0, compact_cap)
    cand_keys = tl.load(
        cand_keys_ptr + row_i64 * compact_cap + offs_c,
        mask=offs_c < actual_cnt,
        other=0,
    ).to(tl.uint64, bitcast=True)
    return unpack_f32_topk_key(tl.topk(cand_keys, fast_k, descending=True))


@triton.jit
def _snap_hist_anchor(g_max, limit, bin_scale: tl.constexpr):
    """Snap ``g_max`` upward onto the ``1 / bin_scale`` lattice when ``|g_max| <= limit``."""
    inv_scale: tl.constexpr = 1.0 / bin_scale
    return tl.where(tl.abs(g_max) <= limit, tl.ceil(g_max * bin_scale) * inv_scale, g_max)


@triton.jit
def _shift_update_chunk_hist(
    h,
    anchor,
    tile_max,
    z,
    valid,
    block_v: tl.constexpr,
    hist_bins: tl.constexpr,
    bin_scale: tl.constexpr,
):
    """Update one chunk's 64-bin shift-anchored gap histogram for a non-empty tile."""
    offs_h = tl.arange(0, hist_bins)
    last_bin: tl.constexpr = hist_bins - 1
    if tile_max > anchor:
        # Snap up to 1e6 (4e6 < 2^23 is exact in FP32) while _select_compact_tau
        # gates at 1e5, so every chunk within 900k nats of g_max stays on-lattice.
        new_anchor = _snap_hist_anchor(tile_max, 1e6, bin_scale=bin_scale)
        if anchor > -float("inf"):
            shift_f = tl.floor((new_anchor - anchor) * bin_scale + 0.5)
            shift = tl.minimum(tl.maximum(shift_f, 0.0), float(last_bin)).to(tl.int32)
            if shift > 0:
                prev_total = tl.sum(h, axis=0)
                src_idx = tl.maximum(offs_h - shift, 0)
                shifted = tl.where(
                    (offs_h >= shift) & (offs_h < last_bin),
                    tl.gather(h, src_idx, axis=0),
                    0,
                )
                kept = tl.sum(shifted, axis=0)
                h = tl.where(offs_h == last_bin, prev_total - kept, shifted)
        anchor = new_anchor
    fin = valid & (z > -float("inf"))
    # IEEE minNum/maxNum (PTX max.f32 / AMDGCN v_max_num_f32) folds +inf - +inf = NaN
    # to 0.0 without an extra [block_v] predicate that drops sm120 occupancy (96->104).
    bin_f = (anchor - z) * bin_scale
    b_bin = tl.minimum(tl.maximum(bin_f, 0.0), float(last_bin)).to(tl.int32)
    h += tl.histogram(tl.reshape(b_bin, [block_v]), hist_bins, mask=tl.reshape(fin, [block_v]))
    return h, anchor


@triton.jit
def _bins_to_u32_bracket(
    g_max,
    g_anchor,
    b_hi,
    b_lo,
    min_bound_u,
    max_bound_u,
    hist_bins: tl.constexpr,
    bin_scale: tl.constexpr,
):
    """Convert histogram bin bounds ``[b_hi, b_lo]`` into clamped sortable-u32 brackets."""
    inv_scale: tl.constexpr = 1.0 / bin_scale
    last_bin: tl.constexpr = hist_bins - 1
    eps_b = tl.maximum(1e-3, tl.abs(g_max) * 1e-4)
    hi_f = tl.minimum(g_max, g_anchor - b_hi.to(tl.float32) * inv_scale + eps_b)
    fb_hi_u = tl.minimum(f32_to_sortable_u32(hi_f).to(tl.int64), max_bound_u)
    lo_f = g_anchor - (b_lo + 1).to(tl.float32) * inv_scale - eps_b
    lo_raw = tl.where(b_lo < last_bin, f32_to_sortable_u32(lo_f).to(tl.int64), min_bound_u)
    fb_lo_u = tl.minimum(tl.maximum(lo_raw, min_bound_u), fb_hi_u)
    return fb_lo_u, fb_hi_u


@triton.jit
def _reduce_chunk_max_and_argmax(
    chunk_max_ptr,
    chunk_arg_ptr,
    row_c_base,
    num_chunks,
    max_chunks: tl.constexpr,
):
    """Reduce per-chunk max values and packed uint64 lowest-ID argmax keys across chunks."""
    offs_c = tl.arange(0, max_chunks)
    c_valid = offs_c < num_chunks
    cm = tl.load(chunk_max_ptr + row_c_base + offs_c, mask=c_valid, other=-float("inf"))
    ck = tl.load(chunk_arg_ptr + row_c_base + offs_c, mask=c_valid, other=0).to(
        tl.uint64, bitcast=True
    )
    g_max = tl.max(cm, axis=0)
    best_key = tl.max(ck, axis=0)
    _best_val, top1_id = unpack_f32_topk_key(best_key)
    return cm, c_valid, g_max, top1_id


@triton.jit
def _load_ctrl_f32(ptr, row, ctrl_row_mask, bit: tl.constexpr, default_val):
    """Load a float32 control from an optional tensor (bit in ``ctrl_row_mask`` = per-row)."""
    if ptr is None:
        return tl.cast(default_val, tl.float32)
    else:
        is_per_row = (ctrl_row_mask >> bit) & 1
        return tl.load(ptr + row.to(tl.int64) * is_per_row).to(tl.float32)


@triton.jit
def _load_ctrl_i64(ptr, row, ctrl_row_mask, bit: tl.constexpr, default_val):
    """Load an int64 control from an optional tensor (bit in ``ctrl_row_mask`` = per-row)."""
    if ptr is None:
        return tl.cast(default_val, tl.int64)
    else:
        is_per_row = (ctrl_row_mask >> bit) & 1
        return tl.load(ptr + row.to(tl.int64) * is_per_row).to(tl.int64)


@triton.jit
def _philox_uniform_lanes(seed_i64, pos_i64):
    """Return ``(u_sample, u_accept)`` from Philox4x32-10 lanes 0 and 1."""
    r0, r1, _, _ = tl.randint4x(seed_i64.to(tl.uint64), pos_i64.to(tl.uint64))
    return tl.random.uint_to_uniform_float(r0), tl.random.uint_to_uniform_float(r1)


@triton.jit
def _load_draft_id_i32(draft_row_ptr, idx, vocab_size):
    """Load draft token as int64 and map out-of-range IDs to ``-1`` before int32 narrowing."""
    dt64 = tl.load(draft_row_ptr + idx).to(tl.int64)
    in_range = (dt64 >= 0) & (dt64 < tl.cast(vocab_size, tl.int64))
    return tl.where(in_range, dt64.to(tl.int32), tl.cast(-1, tl.int32))


@triton.jit
def _resolve_draft_prob_row_ptrs(
    draft_probs_ptr,
    draft_prob_indices_ptr,
    b_i64,
    step_i64,
    stride_dp_b,
    stride_dp_k,
    stride_dpi_b,
    stride_dpi_k,
    draft_probs_mode: tl.constexpr,
):
    """Resolve ``(dp_row_ptr, dpi_row_ptr)`` for an active dense (1) or sparse (2) row."""
    dp_row_ptr = draft_probs_ptr + b_i64 * stride_dp_b + step_i64 * stride_dp_k
    dpi_row_ptr = (
        draft_prob_indices_ptr + b_i64 * stride_dpi_b + step_i64 * stride_dpi_k
        if draft_probs_mode == 2
        else dp_row_ptr
    )
    return dp_row_ptr, dpi_row_ptr


@triton.jit
def _load_draft_prob_i32(
    dp_row_ptr,
    dpi_row_ptr,
    tok_i32,
    num_cand,
    draft_probs_mode: tl.constexpr,
    sparse_block: tl.constexpr = 64,
):
    """Load non-negative ``q(tok_i32)`` from a dense or sparse row (``0.0`` if ``tok_i32 < 0``)."""
    if draft_probs_mode == 1:
        tok_ok = tok_i32 >= 0
        safe_tok = tl.where(tok_ok, tok_i32.to(tl.int64), 0)
        q_raw = tl.load(dp_row_ptr + safe_tok, mask=tok_ok, other=0.0).to(tl.float32)
        return tl.maximum(q_raw, 0.0)
    else:
        q_acc = tl.cast(0.0, tl.float32)
        if tok_i32 >= 0:
            tok_i64 = tok_i32.to(tl.int64)
            for c0 in range(0, num_cand, sparse_block):
                offs_c = c0 + tl.arange(0, sparse_block)
                c_valid = offs_c < num_cand
                c_ids = tl.load(dpi_row_ptr + offs_c.to(tl.int64), mask=c_valid, other=-1).to(
                    tl.int64
                )
                c_match = c_valid & (c_ids == tok_i64)
                c_q = tl.load(dp_row_ptr + offs_c.to(tl.int64), mask=c_match, other=0.0).to(
                    tl.float32
                )
                q_acc += tl.sum(tl.maximum(c_q, 0.0), axis=0)
        return q_acc


@triton.jit
def _load_top64_draft_probs(
    dp_row_ptr,
    dpi_row_ptr,
    ids_64,
    active,
    num_cand,
    draft_probs_mode: tl.constexpr,
    fast_k: tl.constexpr,
    sparse_block: tl.constexpr = 16,
):
    """Load non-negative ``q`` for active top-64 lanes from a dense or sparse row."""
    if draft_probs_mode == 1:
        safe_ids = tl.where(active, ids_64.to(tl.int64), 0)
        return tl.maximum(
            tl.load(dp_row_ptr + safe_ids, mask=active, other=0.0).to(tl.float32),
            0.0,
        )
    else:
        # Active lanes hold valid ids in [0, vocab_size), so int64 equality rejects OOB ids.
        ids_i64 = ids_64.to(tl.int64)
        q_64 = tl.zeros([fast_k], dtype=tl.float32)
        for c0 in range(0, num_cand, sparse_block):
            offs_c = c0 + tl.arange(0, sparse_block)
            c_valid = offs_c < num_cand
            c_ids = tl.load(dpi_row_ptr + offs_c.to(tl.int64), mask=c_valid, other=-1).to(tl.int64)
            c_q = tl.maximum(
                tl.load(dp_row_ptr + offs_c.to(tl.int64), mask=c_valid, other=0.0).to(tl.float32),
                0.0,
            )
            match = active[:, None] & c_valid[None, :] & (ids_i64[:, None] == c_ids[None, :])
            q_64 += tl.sum(tl.where(match, c_q[None, :], 0.0), axis=1)
        return q_64


@triton.jit
def _resolve_seq_len(valid_len_ptr, b_i64, num_draft, has_valid_len: tl.constexpr):
    """Resolve per-sequence draft length clamped to ``[-1, num_draft]`` before narrowing."""
    if has_valid_len:
        vl64 = tl.load(valid_len_ptr + b_i64).to(tl.int64)
        clamped = tl.minimum(tl.maximum(vl64, tl.cast(-1, tl.int64)), tl.cast(num_draft, tl.int64))
        return clamped.to(tl.int32)
    return num_draft


@triton.jit
def _resolve_step_context(
    logits_ptr,
    draft_tokens_ptr,
    logit_offsets_ptr,
    bitmask_ptr,
    state_ptr,
    state_indices_ptr,
    temp_ptr,
    pres_ptr,
    freq_ptr,
    rep_ptr,
    b,
    j_i64,
    stride_tl_b,
    stride_tl_k,
    stride_dt_b,
    stride_bm_b,
    stride_bm_k,
    stride_state_row,
    ctrl_row_mask,
    temp_default,
    pres_default,
    freq_default,
    rep_default,
    is_verify: tl.constexpr,
    is_ragged: tl.constexpr,
    has_bitmask: tl.constexpr,
    penalty_state_mode: tl.constexpr,
    has_state_indices: tl.constexpr,
):
    """Resolve row pointers and per-sequence temperature/penalty controls once per CTA."""
    b_i64 = b.to(tl.int64)
    temp = _load_ctrl_f32(temp_ptr, b, ctrl_row_mask, 0, temp_default)
    eff_t = tl.where(temp > 0.0, temp, 1.0)
    # eff_t > 0 is guaranteed; 1/eff_t stays finite across all normal FP32 temps (down to ~3e-39).
    inv_t = 1.0 / eff_t
    pres_pen = _load_ctrl_f32(pres_ptr, b, ctrl_row_mask, 4, pres_default)
    freq_pen = _load_ctrl_f32(freq_ptr, b, ctrl_row_mask, 5, freq_default)
    rep_pen = _load_ctrl_f32(rep_ptr, b, ctrl_row_mask, 6, rep_default)

    if is_verify:
        if is_ragged:
            row_idx = tl.load(logit_offsets_ptr + b_i64).to(tl.int64) + j_i64
            logits_row_ptr = logits_ptr + row_idx * stride_tl_k
            bitmask_row_ptr = bitmask_ptr + row_idx * stride_bm_k if has_bitmask else logits_row_ptr
        else:
            logits_row_ptr = logits_ptr + b_i64 * stride_tl_b + j_i64 * stride_tl_k
            bitmask_row_ptr = (
                bitmask_ptr + b_i64 * stride_bm_b + j_i64 * stride_bm_k
                if has_bitmask
                else logits_row_ptr
            )
        draft_row_ptr = draft_tokens_ptr + b_i64 * stride_dt_b
    else:
        logits_row_ptr = logits_ptr + b_i64 * stride_tl_b
        bitmask_row_ptr = bitmask_ptr + b_i64 * stride_bm_b if has_bitmask else logits_row_ptr
        draft_row_ptr = logits_row_ptr

    if penalty_state_mode != 0:
        slot = tl.load(state_indices_ptr + b_i64).to(tl.int64) if has_state_indices else b_i64
        slot_active = slot >= 0
        safe_slot = tl.where(slot >= 0, slot, 0)
        state_row_ptr = state_ptr + safe_slot * stride_state_row
    else:
        slot_active = False
        state_row_ptr = logits_row_ptr

    return (
        logits_row_ptr,
        bitmask_row_ptr,
        state_row_ptr,
        draft_row_ptr,
        slot_active,
        inv_t,
        pres_pen,
        freq_pen,
        rep_pen,
    )


@triton.jit
def _apply_logit_transforms(
    z,
    valid,
    logit_scale,
    logit_softcap,
):
    """Apply optional FP32 ``logit_scale`` then ``logit_softcap`` (preserving ``-inf`` OOB)."""
    if logit_scale is not None:
        z = z * logit_scale
    if logit_softcap is not None:
        # Use exact libdevice.tanh on both CUDA and HIP rather than PTX tanh.approx.f32 (~2^-17
        # error), which flips BF16 rounding midpoints and shifts softmax/CDF draws on large vocabs.
        z = logit_softcap * libdevice.tanh(z / logit_softcap)
    if (logit_scale is not None) or (logit_softcap is not None):
        z = tl.where(valid, z, -float("inf"))
    return z


@triton.jit
def _load_penalized_scaled_tile(  # noqa: C901 - fused sampling penalty helper
    logits_row_ptr,
    bitmask_row_ptr,
    state_row_ptr,
    draft_row_ptr,
    tile_idx,
    vocab_size,
    slot_active,
    step_j,
    pres_pen,
    freq_pen,
    rep_pen,
    inv_t,
    logit_scale,
    logit_softcap,
    has_bitmask: tl.constexpr,
    penalty_state_mode: tl.constexpr,
    has_intra_round: tl.constexpr,
    block_v: tl.constexpr,
):
    """Load one ``[block_v // 32, 32]`` tile with coalesced bit masks and idempotent draft rules."""
    n_words: tl.constexpr = block_v // 32
    word_base = tile_idx * n_words
    w_offs = word_base + tl.arange(0, n_words)
    b_offs = tl.arange(0, 32)
    offs = w_offs[:, None] * 32 + b_offs[None, :]
    valid = offs < vocab_size
    offs_i64 = offs.to(tl.int64)
    load_other: tl.constexpr = (
        0.0 if ((logit_scale is not None) or (logit_softcap is not None)) else -float("inf")
    )
    z = tl.load(logits_row_ptr + offs_i64, mask=valid, other=load_other).to(tl.float32)
    z = _apply_logit_transforms(z, valid, logit_scale, logit_softcap)

    if has_bitmask:
        w_valid = (w_offs * 32) < vocab_size
        bm_words = tl.load(bitmask_row_ptr + w_offs.to(tl.int64), mask=w_valid, other=0)
        allowed = ((bm_words[:, None] >> b_offs[None, :]) & 1) != 0
        z = tl.where(allowed, z, -float("inf"))

    # penalty_state_mode: 0=none, 1=bool seen_mask, 2=int32 bitpacked seen_mask, 3=int32 counts.
    # validation.py enforces frequency_penalty == 0 whenever penalty_state_mode != 3.
    if penalty_state_mode == 3:
        need_any = (pres_pen != 0.0) | (freq_pen != 0.0) | (rep_pen != 1.0)
        if need_any:
            if slot_active:
                counts = tl.load(state_row_ptr + offs_i64, mask=valid, other=0).to(tl.int32)
            else:
                counts = tl.zeros([n_words, 32], dtype=tl.int32)
            if has_intra_round:
                tile_lo = tl.cast(tile_idx, tl.int64) * block_v
                tile_hi = tl.minimum(tile_lo + block_v, tl.cast(vocab_size, tl.int64))
                for t in range(step_j):
                    dt64 = tl.load(draft_row_ptr + t).to(tl.int64)
                    if (dt64 >= tile_lo) & (dt64 < tile_hi):
                        counts = counts + (offs == dt64.to(tl.int32)).to(tl.int32)
            seen = counts > 0
            if rep_pen != 1.0:
                rep_z = tl.where(z > 0.0, z / rep_pen, z * rep_pen)
                z = tl.where(seen, rep_z, z)
            if pres_pen != 0.0:
                z = tl.where(seen, z - pres_pen, z)
            if freq_pen != 0.0:
                z = z - freq_pen * counts.to(tl.float32)
    elif (penalty_state_mode != 0) or has_intra_round:
        need_any = (pres_pen != 0.0) | (rep_pen != 1.0)
        if need_any:
            z_pen = z
            if rep_pen != 1.0:
                z_pen = tl.where(z_pen > 0.0, z_pen / rep_pen, z_pen * rep_pen)
            if pres_pen != 0.0:
                z_pen = z_pen - pres_pen

            if penalty_state_mode == 1:
                if slot_active:
                    seen = tl.load(state_row_ptr + offs_i64, mask=valid, other=0).to(tl.int1)
                    z = tl.where(seen, z_pen, z)
            elif penalty_state_mode == 2:  # noqa: SIM102 - keep constexpr guard outer
                if slot_active:
                    w_valid = (w_offs * 32) < vocab_size
                    sm_words = tl.load(state_row_ptr + w_offs.to(tl.int64), mask=w_valid, other=0)
                    seen = ((sm_words[:, None] >> b_offs[None, :]) & 1) != 0
                    z = tl.where(seen, z_pen, z)

            if has_intra_round:
                tile_lo = tl.cast(tile_idx, tl.int64) * block_v
                tile_hi = tl.minimum(tile_lo + block_v, tl.cast(vocab_size, tl.int64))
                for t in range(step_j):
                    dt64 = tl.load(draft_row_ptr + t).to(tl.int64)
                    if (dt64 >= tile_lo) & (dt64 < tile_hi):
                        z = tl.where(offs == dt64.to(tl.int32), z_pen, z)

    return tl.where(valid, z * inv_t, -float("inf")), offs, valid


@triton.jit
def _filter_top64_distribution(
    vals,
    finite_k,
    actual_cnt,
    tau,
    global_max,
    global_sum_exp,
    vocab_size,
    top_k,
    top_p,
    min_p,
    fast_k: tl.constexpr,
):
    """Filter compacted top-64 descending candidates; return ``(probs_filt[64], resolved)``."""
    offs_k = tl.arange(0, fast_k)
    eff_k = tl.where((top_k <= 0) | (top_k >= vocab_size), vocab_size, top_k)
    full_vocab = eff_k >= vocab_size
    all_finite_in_fast = (tau == -float("inf")) & (actual_cnt <= fast_k)
    have_all_eff_k = all_finite_in_fast | ((eff_k <= fast_k) & (actual_cnt.to(tl.int64) >= eff_k))

    top1_val = tl.max(vals, axis=0)
    base_max = tl.where(full_vocab, global_max, top1_val)
    keep_k = tl.where(have_all_eff_k, finite_k & (offs_k < eff_k), finite_k)
    exp_k = tl.where(keep_k, tl.exp(vals - base_max), 0.0)

    # Exact upper bound u_max on exp(z - base_max) for every token outside vals[0..m-1].
    tail_exp_last = tl.sum(tl.where(offs_k == (fast_k - 1), exp_k, 0.0), axis=0)
    tau_gap = tl.where(tau > -float("inf"), tau - base_max, -1000.0)
    tau_bound = tl.where(tau > -float("inf"), tl.exp(tau_gap), 0.0)
    u_max = tl.where(actual_cnt >= fast_k, tail_exp_last, tau_bound)

    if have_all_eff_k | full_vocab:
        denom = tl.where(have_all_eff_k, tl.sum(exp_k, axis=0), global_sum_exp)
        p_k = tl.where(keep_k & (denom > 0.0), exp_k / tl.maximum(denom, 1e-38), 0.0)
        mass_m = tl.sum(p_k, axis=0)
        tail_topp = (top_p < 1.0) & ((top_p <= 0.0) | (mass_m >= top_p))
        tail_minp = (min_p > 0.0) & (u_max < min_p * (1.0 - 1e-5))
        resolved = have_all_eff_k | tail_topp | tail_minp

        keep = keep_k
        if top_p < 1.0:
            cumsum_before = tl.cumsum(p_k, axis=0) - p_k
            keep = keep & ((cumsum_before < top_p) | (offs_k == 0))
        if min_p > 0.0:
            p0 = tl.sum(tl.where(offs_k == 0, p_k, 0.0), axis=0)
            keep = keep & ((p_k >= min_p * p0) | (offs_k == 0))
        w = tl.where(keep, p_k, 0.0)
    else:
        # Partial top_k (actual_cnt < eff_k <= fast_k or fast_k < eff_k < vocab_size).
        # Bound unknown missing top-k mass from above using both u_max and global_sum_exp,
        # and verify no min_p-surviving compacted rank sits in the top_p uncertainty band.
        m_cnt = tl.minimum(actual_cnt, fast_k).to(tl.int64)
        missing_k = tl.maximum(eff_k - m_cnt, tl.cast(0, tl.int64)).to(tl.float32)
        s_lo = tl.sum(exp_k, axis=0)
        tail_by_cnt = missing_k * u_max
        tail_by_gsum = tl.maximum(global_sum_exp * (1.0 + 1e-5) - s_lo, 0.0)
        s_hi = s_lo + tl.minimum(tail_by_cnt, tail_by_gsum)

        keep_minp = keep_k
        if min_p > 0.0:
            keep_minp = keep_minp & ((exp_k >= min_p) | (offs_k == 0))

        tail_topp = (top_p < 1.0) & ((top_p <= 0.0) | (s_lo >= top_p * s_hi * (1.0 + 1e-5)))
        tail_minp = (min_p > 0.0) & (u_max < min_p * (1.0 - 1e-5))

        if top_p < 1.0:
            c_before = tl.cumsum(exp_k, axis=0) - exp_k
            must_p = (c_before < top_p * s_lo * (1.0 - 1e-5)) | (offs_k == 0)
            may_p = (c_before < top_p * s_hi * (1.0 + 1e-5)) | (offs_k == 0)
            ambig = keep_minp & (must_p != may_p)
            no_ambig = tl.sum(ambig.to(tl.int32), axis=0) == 0
            keep = keep_minp & must_p
        else:
            no_ambig = tl.cast(1, tl.int1)
            keep = keep_minp

        resolved = (tail_topp | tail_minp) & no_ambig
        w = tl.where(keep, exp_k, 0.0)

    w_sum = tl.sum(w, axis=0)
    probs_filt = tl.where(w_sum > 0.0, w / tl.maximum(w_sum, 1e-38), 0.0)
    return probs_filt, resolved


@triton.jit
def _sample_top64_ascending(ids, weights, u_samp, fast_k: tl.constexpr):
    """Inverse-CDF sample from ``[fast_k]`` candidates in ascending token-ID order."""
    offs_k = tl.arange(0, fast_k)
    active = weights > 0.0
    total = tl.sum(tl.where(active, weights, 0.0), axis=0)
    if total <= 0.0:
        return tl.cast(0, tl.int64), tl.cast(0.0, tl.float32)

    w_bits = weights.to(tl.uint32, bitcast=True).to(tl.uint64)
    sort_keys = tl.where(
        active,
        (ids.to(tl.uint32).to(tl.uint64) << 32) | w_bits,
        tl.cast(_INVALID_SORT_KEY_U64, tl.uint64),
    )
    sorted_keys = tl.sort(sort_keys)
    s_valid = sorted_keys != tl.cast(_INVALID_SORT_KEY_U64, tl.uint64)
    s_ids = tl.where(s_valid, (sorted_keys >> 32).to(tl.int32), 0)
    s_w = tl.where(
        s_valid,
        (sorted_keys & 0xFFFFFFFF).to(tl.uint32).to(tl.float32, bitcast=True),
        0.0,
    )

    cdf = tl.cumsum(s_w, axis=0)
    target = u_samp * total
    hit = s_valid & (cdf > target)
    first_pos = tl.min(tl.where(hit, offs_k, fast_k), axis=0)
    last_valid_pos = tl.max(tl.where(s_valid, offs_k, 0), axis=0)
    chosen_pos = tl.where(first_pos < fast_k, first_pos, last_valid_pos)

    tok_i32 = tl.sum(tl.where(offs_k == chosen_pos, s_ids, 0), axis=0)
    tok_w = tl.sum(tl.where(offs_k == chosen_pos, s_w, 0.0), axis=0)
    return tok_i32.to(tl.int64), tok_w / total


@triton.jit
def _block_advance_alpha(alpha, p_val, q_val):
    """Advance block-verification prefix ratio ``min(1, alpha * p / q)`` without NaN."""
    p_pos = (alpha > 0.0) & (p_val > 0.0)
    safe_q = tl.where(q_val > 0.0, q_val, 1.0)
    ratio = tl.where(q_val > 0.0, p_val / safe_q, float("inf"))
    return tl.where(p_pos, tl.minimum(1.0, alpha * ratio), 0.0)


@triton.jit
def _merge_chunk_histograms(
    chunk_anchor_ptr,
    chunk_hist_ptr,
    row_c_base,
    g_anchor,
    num_chunks,
    hist_bins: tl.constexpr,
    bin_scale: tl.constexpr,
    chunk_tile: tl.constexpr,
):
    """Shift-merge per-chunk gap histograms onto ``g_anchor``."""
    last_bin: tl.constexpr = hist_bins - 1
    offs_h = tl.arange(0, hist_bins)
    h_total = tl.zeros([hist_bins], dtype=tl.int32)
    for c0 in range(0, num_chunks, chunk_tile):
        ct = c0 + tl.arange(0, chunk_tile)
        ct_valid = ct < num_chunks
        ca = tl.load(chunk_anchor_ptr + row_c_base + ct, mask=ct_valid, other=-float("inf"))
        ca_fin = ct_valid & (ca > -float("inf"))
        shift_f = tl.floor((g_anchor - ca) * bin_scale + 0.5)
        shift = tl.minimum(tl.maximum(shift_f, 0.0), float(last_bin)).to(tl.int32)

        h_blk = tl.load(
            chunk_hist_ptr + (row_c_base + ct[:, None]) * hist_bins + offs_h[None, :],
            mask=ca_fin[:, None],
            other=0,
        )
        blk_total = tl.sum(h_blk, axis=1)
        src_idx = tl.maximum(offs_h[None, :] - shift[:, None], 0)
        shifted = tl.where(
            (offs_h[None, :] >= shift[:, None]) & (offs_h[None, :] < last_bin),
            tl.gather(h_blk, src_idx, axis=1),
            0,
        )
        kept = tl.sum(shifted, axis=1)
        h_blk_shifted = tl.where(
            offs_h[None, :] == last_bin, blk_total[:, None] - kept[:, None], shifted
        )
        h_total += tl.sum(h_blk_shifted, axis=0)
    return h_total


@triton.jit
def _select_compact_tau_and_brackets(
    hist_vec,
    g_max,
    g_anchor,
    g_sum,
    vocab_size,
    top_k,
    top_p,
    min_p,
    fast_k: tl.constexpr,
    compact_cap: tl.constexpr,
    hist_bins: tl.constexpr,
    bin_scale: tl.constexpr,
):
    """Pick pruning threshold ``tau`` (including partial compaction) and fallback bracket."""
    offs_h = tl.arange(0, hist_bins)
    last_bin: tl.constexpr = hist_bins - 1
    inv_scale: tl.constexpr = 1.0 / bin_scale

    total_finite = tl.sum(hist_vec, axis=0)
    eff_k = tl.where((top_k <= 0) | (top_k >= vocab_size), vocab_size, top_k)
    need_k = tl.minimum(tl.minimum(eff_k, tl.cast(fast_k, tl.int64)), total_finite.to(tl.int64))

    cum = tl.cumsum(hist_vec, axis=0)
    hit = (offs_h < last_bin) & (cum.to(tl.int64) >= need_k)
    b_cut = tl.min(tl.where(hit, offs_h, last_bin), axis=0)
    n_cand = tl.sum(tl.where(offs_h == b_cut, cum, 0), axis=0)

    # Largest in-range prefix <= compact_cap for confident overflow or bin-cliff compaction.
    fit = (offs_h < last_bin) & (cum >= 1) & (cum <= compact_cap)
    has_fit = tl.sum(fit.to(tl.int32), axis=0) > 0
    b_fit = tl.max(tl.where(fit, offs_h, 0), axis=0)
    has_trunc = (top_p < 1.0) | (min_p > 0.0)

    eps = tl.maximum(1e-4, tl.abs(g_max) * 1e-5)
    tau_cut = g_anchor - (b_cut + 1).to(tl.float32) * inv_scale - eps
    tau_fit = g_anchor - (b_fit + 1).to(tl.float32) * inv_scale - eps

    lattice_ok = tl.abs(g_max) <= 1e5
    if need_k <= 0:
        tau = tl.cast(float("inf"), tl.float32)
    elif total_finite <= compact_cap:
        tau = tl.cast(-float("inf"), tl.float32)
    elif lattice_ok & (b_cut < last_bin) & (n_cand <= compact_cap):
        tau = tau_cut
    elif lattice_ok & has_trunc & has_fit:
        tau = tau_fit
    else:
        tau = tl.cast(float("inf"), tl.float32)

    # Conservative fallback search bracket [fb_lo_u, fb_hi_u]: top_k when eff_k < V, else top_p.
    min_fin_u = tl.cast(_U32_MIN_FINITE, tl.int64)
    max_u_i64 = f32_to_sortable_u32(g_max).to(tl.int64)

    use_bracket = tl.cast(0, tl.int1)
    b_hi = tl.cast(0, tl.int32)
    b_lo = tl.cast(last_bin, tl.int32)
    if lattice_ok & (eff_k < vocab_size):
        hit_k = (offs_h < last_bin) & (cum.to(tl.int64) >= eff_k)
        b_k = tl.min(tl.where(hit_k, offs_h, last_bin), axis=0)
        b_hi = b_k
        b_lo = b_k
        use_bracket = tl.cast(1, tl.int1)
    elif lattice_ok & (top_p > 0.0) & (top_p < 1.0):
        shift_g = g_anchor - g_max
        exp_hi = tl.minimum(1.0, tl.exp(shift_g - offs_h.to(tl.float32) * inv_scale))
        exp_lo = tl.where(
            offs_h < last_bin,
            tl.exp(shift_g - (offs_h + 1).to(tl.float32) * inv_scale),
            0.0,
        )
        w_hi = hist_vec.to(tl.float32) * exp_hi
        w_lo = hist_vec.to(tl.float32) * exp_lo
        cum_w_hi = tl.cumsum(w_hi, axis=0)
        cum_w_lo = tl.cumsum(w_lo, axis=0)
        suffix_hi = tl.sum(w_hi, axis=0) - cum_w_hi
        suffix_lo = tl.sum(w_lo, axis=0) - cum_w_lo
        # Dual prefix/suffix bounds stay tight (~1-2 bins) for both small and large top_p.
        prefix_hi = tl.minimum(cum_w_hi * (1.0 + 1e-3), g_sum - suffix_lo * (1.0 - 1e-3))
        prefix_lo = tl.maximum(cum_w_lo * (1.0 - 1e-3), g_sum - suffix_hi * (1.0 + 1e-3))
        target_s = top_p * g_sum
        b_hi = tl.min(tl.where(prefix_hi >= target_s, offs_h, last_bin), axis=0)
        b_lo = tl.min(
            tl.where((offs_h < last_bin) & (prefix_lo >= target_s), offs_h, last_bin), axis=0
        )
        use_bracket = tl.cast(1, tl.int1)

    if use_bracket:
        fb_lo_u, fb_hi_u = _bins_to_u32_bracket(
            g_max,
            g_anchor,
            b_hi,
            b_lo,
            min_fin_u,
            max_u_i64,
            hist_bins=hist_bins,
            bin_scale=bin_scale,
        )
    else:
        fb_lo_u = min_fin_u
        fb_hi_u = max_u_i64

    return tau, fb_lo_u, fb_hi_u
