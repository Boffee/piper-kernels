"""Shared Triton JIT primitives for 2-stage sampling and speculative verification."""

# Triton JIT helpers use constexpr/layout patterns not modeled by static type stubs.
# ruff: noqa: PLR0912, PLR0915
# pyright: reportArgumentType=false, reportAssignmentType=false, reportCallIssue=false
# pyright: reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false
# pyright: reportReturnType=false

from __future__ import annotations

import triton
import triton.language as tl

_U32_MIN_FINITE = tl.constexpr(0x00800000)
_INVALID_SORT_KEY_U64 = tl.constexpr(0xFFFFFFFF00000000)


@triton.jit
def _f32_to_sortable_u32(values):
    """Map IEEE-754 float32 (normalizing ``-0.0`` to ``+0.0``) to order-preserving uint32."""
    bits = values.to(tl.uint32, bitcast=True)
    bits = tl.where(bits == 0x80000000, tl.cast(0, tl.uint32), bits)
    neg = (bits & 0x80000000) != 0
    return bits ^ tl.where(neg, tl.cast(0xFFFFFFFF, tl.uint32), tl.cast(0x80000000, tl.uint32))


@triton.jit
def _sortable_u32_to_f32(ordered):
    """Invert :func:`_f32_to_sortable_u32` back to exact IEEE-754 float32."""
    neg = (ordered & 0x80000000) == 0
    bits = ordered ^ tl.where(neg, tl.cast(0xFFFFFFFF, tl.uint32), tl.cast(0x80000000, tl.uint32))
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _pack_topk_keys(vals, offs, valid):
    """Pack ``(val, idx)`` into descending-sortable uint64 keys (lowest ID wins ties)."""
    u_val = _f32_to_sortable_u32(vals)
    inv_idx = tl.cast(0xFFFFFFFF, tl.uint32) - offs.to(tl.uint32)
    return tl.where(
        valid,
        (u_val.to(tl.uint64) << 32) | inv_idx.to(tl.uint64),
        tl.cast(0, tl.uint64),
    )


@triton.jit
def _unpack_topk_keys(keys):
    """Unpack uint64 top-k keys into ``(vals_f32, ids_i32, is_finite)`` without NaN on empty."""
    is_valid = keys != tl.cast(0, tl.uint64)
    vals = tl.where(is_valid, _sortable_u32_to_f32((keys >> 32).to(tl.uint32)), -float("inf"))
    ids = tl.where(
        is_valid,
        (tl.cast(0xFFFFFFFF, tl.uint32) - (keys & 0xFFFFFFFF).to(tl.uint32)).to(tl.int32),
        0,
    )
    return vals, ids, is_valid & (vals > -float("inf"))


@triton.jit
def _load_ctrl_f32(ptr, row, default_val, mode: tl.constexpr):
    """Load a float32 control: ``mode=-1`` scalar default, ``0`` broadcast tensor, ``1`` per-row."""
    if mode < 0:
        return tl.cast(default_val, tl.float32)
    else:
        offset = tl.cast(0, tl.int64) if mode == 0 else row.to(tl.int64)
        return tl.load(ptr + offset).to(tl.float32)


@triton.jit
def _load_ctrl_i64(ptr, row, default_val, mode: tl.constexpr):
    """Load an int64 control: ``mode=-1`` scalar default, ``0`` broadcast tensor, ``1`` per-row."""
    if mode < 0:
        return tl.cast(default_val, tl.int64)
    else:
        offset = tl.cast(0, tl.int64) if mode == 0 else row.to(tl.int64)
        return tl.load(ptr + offset).to(tl.int64)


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
    temp_default,
    pres_default,
    freq_default,
    rep_default,
    is_verify: tl.constexpr,
    is_ragged: tl.constexpr,
    has_bitmask: tl.constexpr,
    penalty_state_mode: tl.constexpr,
    has_state_indices: tl.constexpr,
    temp_mode: tl.constexpr,
    pres_mode: tl.constexpr,
    freq_mode: tl.constexpr,
    rep_mode: tl.constexpr,
):
    """Resolve row pointers and per-sequence temperature/penalty controls once per CTA."""
    b_i64 = b.to(tl.int64)
    temp = _load_ctrl_f32(temp_ptr, b, temp_default, temp_mode)
    eff_t = tl.where(temp > 0.0, temp, 1.0)
    pres_pen = _load_ctrl_f32(pres_ptr, b, pres_default, pres_mode)
    freq_pen = _load_ctrl_f32(freq_ptr, b, freq_default, freq_mode)
    rep_pen = _load_ctrl_f32(rep_ptr, b, rep_default, rep_mode)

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
        eff_t,
        pres_pen,
        freq_pen,
        rep_pen,
    )


@triton.jit
def _load_penalized_scaled_tile(
    logits_row_ptr,
    bitmask_row_ptr,
    state_row_ptr,
    draft_row_ptr,
    offs,
    valid,
    slot_active,
    step_j,
    pres_pen,
    freq_pen,
    rep_pen,
    eff_t,
    has_bitmask: tl.constexpr,
    penalty_state_mode: tl.constexpr,
    has_intra_round: tl.constexpr,
):
    """Load one ``[BLOCK_V]`` vocab tile, apply bitmask + penalties, and scale by ``1/eff_t``."""
    offs_i64 = offs.to(tl.int64)
    z = tl.load(logits_row_ptr + offs_i64, mask=valid, other=-float("inf")).to(tl.float32)

    if has_bitmask:
        word_idx = (offs >> 5).to(tl.int64)
        bit_idx = offs & 31
        bm_word = tl.load(bitmask_row_ptr + word_idx, mask=valid, other=0)
        allowed = ((bm_word >> bit_idx) & 1) != 0
        z = tl.where(allowed, z, -float("inf"))

    # penalty_state_mode: 0=none, 1=bool seen_mask, 2=int32 bitpacked seen_mask, 3=int32 counts.
    if (penalty_state_mode != 0) or has_intra_round:
        need_any = (pres_pen != 0.0) | (freq_pen != 0.0) | (rep_pen != 1.0)
        if need_any:
            counts = tl.zeros(offs.shape, dtype=tl.int32)
            seen = tl.zeros(offs.shape, dtype=tl.int1)

            if penalty_state_mode == 1:
                if slot_active:
                    seen = tl.load(state_row_ptr + offs_i64, mask=valid, other=0).to(tl.int1)
            elif penalty_state_mode == 2:
                if slot_active:
                    word_idx = (offs >> 5).to(tl.int64)
                    bit_idx = offs & 31
                    sm_word = tl.load(state_row_ptr + word_idx, mask=valid, other=0)
                    seen = ((sm_word >> bit_idx) & 1) != 0
            elif penalty_state_mode == 3:  # noqa: SIM102 - keep constexpr guard outer
                if slot_active:
                    counts = tl.load(state_row_ptr + offs_i64, mask=valid, other=0).to(tl.int32)
                    seen = counts > 0

            if has_intra_round:
                for t in range(step_j):
                    dt64 = tl.load(draft_row_ptr + t).to(tl.int64)
                    dt_ok = (dt64 >= 0) & (dt64 <= 0x7FFFFFFF)
                    dt = tl.where(dt_ok, dt64.to(tl.int32), tl.cast(-1, tl.int32))
                    hit = valid & (offs == dt)
                    seen = seen | hit
                    counts = counts + hit.to(tl.int32)

            if rep_pen != 1.0:
                rep_z = tl.where(z > 0.0, z / rep_pen, z * rep_pen)
                z = tl.where(seen, rep_z, z)
            if pres_pen != 0.0:
                z = tl.where(seen, z - pres_pen, z)
            if freq_pen != 0.0:
                z = z - freq_pen * counts.to(tl.float32)

    return tl.where(valid, z / eff_t, -float("inf"))


@triton.jit
def _filter_top64_distribution(
    vals,
    finite_k,
    global_max,
    global_sum_exp,
    vocab_size,
    top_k,
    top_p,
    min_p,
    fast_k: tl.constexpr,
):
    """Filter top-64 descending candidates; return ``(probs_filt[64], resolved_bool)``."""
    offs_k = tl.arange(0, fast_k)
    eff_k = tl.where((top_k <= 0) | (top_k >= vocab_size), vocab_size, top_k)

    # Bounded top-k (or tiny vocab <= fast_k): all top_k candidates are present in top-64.
    bounded_in_fast = eff_k <= fast_k
    full_vocab = eff_k >= vocab_size

    if bounded_in_fast:
        keep_k = finite_k & (offs_k < eff_k)
        top1_val = tl.max(vals, axis=0)
        exp_k = tl.where(keep_k, tl.exp(vals - top1_val), 0.0)
        sum_k = tl.sum(exp_k, axis=0)
        p_k = tl.where(keep_k & (sum_k > 0.0), exp_k / tl.maximum(sum_k, 1e-38), 0.0)
        resolved = True
    else:
        exp_k = tl.where(finite_k, tl.exp(vals - global_max), 0.0)
        p_k = tl.where(
            finite_k & (global_sum_exp > 0.0),
            exp_k / tl.maximum(global_sum_exp, 1e-38),
            0.0,
        )
        mass_64 = tl.sum(p_k, axis=0)
        tail_exp = tl.sum(tl.where(offs_k == (fast_k - 1), exp_k, 0.0), axis=0)
        # Only exact in Stage 2 when full vocab (so global_sum_exp is the true top_p denom)
        # and either top_p is already met or min_p eliminates everything beyond rank fast_k-1.
        resolved = full_vocab & (
            ((top_p < 1.0) & (mass_64 >= top_p)) | ((min_p > 0.0) & (tail_exp < min_p))
        )
        keep_k = finite_k

    # Apply top_p (always keep rank 0).
    p_cumsum = tl.cumsum(p_k, axis=0)
    cumsum_before = p_cumsum - p_k
    keep = keep_k
    if top_p < 1.0:
        keep = keep & ((cumsum_before < top_p) | (offs_k == 0))

    # Apply min_p relative to p_0 (always keep rank 0).
    if min_p > 0.0:
        p0 = tl.sum(tl.where(offs_k == 0, p_k, 0.0), axis=0)
        keep = keep & ((p_k >= min_p * p0) | (offs_k == 0))

    w = tl.where(keep, p_k, 0.0)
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
def _stage3_find_exact_thresholds(
    logits_row_ptr,
    bitmask_row_ptr,
    state_row_ptr,
    draft_row_ptr,
    vocab_size,
    global_max,
    global_sum_exp,
    top_k,
    top_p,
    slot_active,
    step_j,
    pres_pen,
    freq_pen,
    rep_pen,
    eff_t,
    has_bitmask: tl.constexpr,
    penalty_state_mode: tl.constexpr,
    has_intra_round: tl.constexpr,
    block_v: tl.constexpr,
):
    """Find exact uint32 thresholds ``(tau_k_u, tie_k, sum_exp_k, tau_p_u, mass_gt_p, p_tau_p)``."""
    max_u_i64 = _f32_to_sortable_u32(global_max).to(tl.int64)
    eff_k = tl.where((top_k <= 0) | (top_k >= vocab_size), vocab_size, top_k)

    tau_k_u = tl.cast(_U32_MIN_FINITE, tl.int64)
    tie_quota_k = tl.cast(vocab_size, tl.int64)
    sum_exp_k = global_sum_exp

    # Step 1: exact k-th largest threshold if 1 <= eff_k < vocab_size.
    if eff_k < vocab_size:
        lo_u = tl.cast(_U32_MIN_FINITE, tl.int64)
        hi_u = max_u_i64
        found_k = False
        best_n_gt = tl.cast(0, tl.int64)
        best_sum_gt = tl.cast(0.0, tl.float32)
        for _ in range(32):
            if (not found_k) & (lo_u <= hi_u):
                mid_u = lo_u + ((hi_u - lo_u) >> 1)
                n_gt = tl.cast(0, tl.int64)
                n_ge = tl.cast(0, tl.int64)
                s_gt = tl.cast(0.0, tl.float32)
                for v0 in range(0, vocab_size, block_v):
                    offs = v0 + tl.arange(0, block_v)
                    valid = offs < vocab_size
                    z = _load_penalized_scaled_tile(
                        logits_row_ptr,
                        bitmask_row_ptr,
                        state_row_ptr,
                        draft_row_ptr,
                        offs,
                        valid,
                        slot_active,
                        step_j,
                        pres_pen,
                        freq_pen,
                        rep_pen,
                        eff_t,
                        has_bitmask=has_bitmask,
                        penalty_state_mode=penalty_state_mode,
                        has_intra_round=has_intra_round,
                    )
                    fin = valid & (z > -float("inf"))
                    u = _f32_to_sortable_u32(z).to(tl.int64)
                    gt = fin & (u > mid_u)
                    ge = fin & (u >= mid_u)
                    n_gt += tl.sum(gt.to(tl.int32), axis=0).to(tl.int64)
                    n_ge += tl.sum(ge.to(tl.int32), axis=0).to(tl.int64)
                    s_gt += tl.sum(tl.where(gt, tl.exp(z - global_max), 0.0), axis=0)
                if n_gt >= eff_k:
                    lo_u = mid_u + 1
                elif n_ge < eff_k:
                    hi_u = mid_u - 1
                else:
                    tau_k_u = mid_u
                    best_n_gt = n_gt
                    best_sum_gt = s_gt
                    found_k = True
        if found_k:
            tie_quota_k = eff_k - best_n_gt
            tau_k_f32 = _sortable_u32_to_f32(tau_k_u.to(tl.uint32))
            sum_exp_k = best_sum_gt + tie_quota_k.to(tl.float32) * tl.exp(tau_k_f32 - global_max)
        else:
            # Fewer than eff_k finite tokens exist; keep all finite tokens.
            tau_k_u = tl.cast(_U32_MIN_FINITE, tl.int64)
            tie_quota_k = tl.cast(vocab_size, tl.int64)
            sum_exp_k = global_sum_exp

    # Step 2: exact top_p threshold within [tau_k_u, max_u_i64] if top_p < 1.0.
    tau_p_u = tau_k_u
    mass_gt_p = tl.cast(0.0, tl.float32)
    p_tau_p = tl.cast(0.0, tl.float32)
    if (top_p <= 0.0) & (sum_exp_k > 0.0):
        tau_p_u = max_u_i64
        mass_gt_p = tl.cast(1.0, tl.float32)
        p_tau_p = tl.cast(1.0, tl.float32)
    elif (top_p < 1.0) & (sum_exp_k > 0.0):
        lo_u = tau_k_u
        hi_u = max_u_i64
        found_p = False
        inv_sum_k = 1.0 / sum_exp_k
        for _ in range(32):
            if (not found_p) & (lo_u <= hi_u):
                mid_u = lo_u + ((hi_u - lo_u) >> 1)
                s_gt = tl.cast(0.0, tl.float32)
                n_eq = tl.cast(0, tl.int64)
                for v0 in range(0, vocab_size, block_v):
                    offs = v0 + tl.arange(0, block_v)
                    valid = offs < vocab_size
                    z = _load_penalized_scaled_tile(
                        logits_row_ptr,
                        bitmask_row_ptr,
                        state_row_ptr,
                        draft_row_ptr,
                        offs,
                        valid,
                        slot_active,
                        step_j,
                        pres_pen,
                        freq_pen,
                        rep_pen,
                        eff_t,
                        has_bitmask=has_bitmask,
                        penalty_state_mode=penalty_state_mode,
                        has_intra_round=has_intra_round,
                    )
                    fin = valid & (z > -float("inf"))
                    u = _f32_to_sortable_u32(z).to(tl.int64)
                    gt = fin & (u > mid_u)
                    eq = fin & (u == mid_u)
                    s_gt += tl.sum(tl.where(gt, tl.exp(z - global_max), 0.0), axis=0)
                    n_eq += tl.sum(eq.to(tl.int32), axis=0).to(tl.int64)
                eff_n_eq = tl.minimum(n_eq, tie_quota_k) if mid_u == tau_k_u else n_eq
                mid_f32 = _sortable_u32_to_f32(mid_u.to(tl.uint32))
                p_mid = tl.exp(mid_f32 - global_max) * inv_sum_k
                m_gt = s_gt * inv_sum_k
                m_ge = m_gt + eff_n_eq.to(tl.float32) * p_mid
                if m_gt >= top_p:
                    lo_u = mid_u + 1
                elif m_ge < top_p:
                    hi_u = mid_u - 1
                else:
                    tau_p_u = mid_u
                    mass_gt_p = m_gt
                    p_tau_p = p_mid
                    found_p = True
        if not found_p:
            # Rounding left total mass just under top_p: keep everything down to tau_k_u.
            tau_p_u = tau_k_u
            mass_gt_p = tl.cast(0.0, tl.float32)
            p_tau_p = tl.cast(0.0, tl.float32)

    return tau_k_u, tie_quota_k, sum_exp_k, tau_p_u, mass_gt_p, p_tau_p


@triton.jit
def _stage3_tile_keep_mask(
    z,
    offs,
    valid,
    global_max,
    top1_id,
    top_p,
    min_p,
    tau_k_u,
    tie_quota_k,
    tau_p_u,
    mass_gt_p,
    p_tau_p,
    eq_k_seen,
    eq_p_seen,
):
    """Compute exact per-tile survivor mask matching ``reference.py`` tie-breaking."""
    fin = valid & (z > -float("inf"))
    u = _f32_to_sortable_u32(z).to(tl.int64)

    is_eq_k = fin & (u == tau_k_u)
    eq_k_rank = eq_k_seen + tl.cumsum(is_eq_k.to(tl.int32), axis=0).to(tl.int64) - 1
    in_topk = fin & ((u > tau_k_u) | (is_eq_k & (eq_k_rank < tie_quota_k)))
    next_eq_k_seen = eq_k_seen + tl.sum(is_eq_k.to(tl.int32), axis=0).to(tl.int64)

    if top_p < 1.0:
        is_eq_p = in_topk & (u == tau_p_u)
        eq_p_rank = eq_p_seen + tl.cumsum(is_eq_p.to(tl.int32), axis=0).to(tl.int64) - 1
        in_topp = in_topk & (
            (u > tau_p_u)
            | (
                is_eq_p
                & ((mass_gt_p + eq_p_rank.to(tl.float32) * p_tau_p < top_p) | (offs == top1_id))
            )
        )
        next_eq_p_seen = eq_p_seen + tl.sum(is_eq_p.to(tl.int32), axis=0).to(tl.int64)
    else:
        in_topp = in_topk
        next_eq_p_seen = eq_p_seen

    exp_val = tl.where(in_topp, tl.exp(z - global_max), 0.0)
    keep = in_topp & ((exp_val >= min_p) | (offs == top1_id)) if min_p > 0.0 else in_topp
    return keep, tl.where(keep, exp_val, 0.0), next_eq_k_seen, next_eq_p_seen


@triton.jit
def _load_fallback_weight_tile(
    logits_row_ptr,
    bitmask_row_ptr,
    state_row_ptr,
    draft_row_ptr,
    offs,
    valid,
    slot_active,
    step_j,
    pres_pen,
    freq_pen,
    rep_pen,
    eff_t,
    g_max,
    top1_id,
    top_p,
    min_p,
    tau_k_u,
    tie_quota_k,
    tau_p_u,
    mass_gt_p,
    p_tau_p,
    eq_k_seen,
    eq_p_seen,
    has_bitmask: tl.constexpr,
    penalty_state_mode: tl.constexpr,
    has_intra_round: tl.constexpr,
):
    """Load one penalized vocab tile and apply exact binary-search survivor masking."""
    z = _load_penalized_scaled_tile(
        logits_row_ptr,
        bitmask_row_ptr,
        state_row_ptr,
        draft_row_ptr,
        offs,
        valid,
        slot_active,
        step_j,
        pres_pen,
        freq_pen,
        rep_pen,
        eff_t,
        has_bitmask=has_bitmask,
        penalty_state_mode=penalty_state_mode,
        has_intra_round=has_intra_round,
    )
    return _stage3_tile_keep_mask(
        z,
        offs,
        valid,
        g_max,
        top1_id,
        top_p,
        min_p,
        tau_k_u,
        tie_quota_k,
        tau_p_u,
        mass_gt_p,
        p_tau_p,
        eq_k_seen,
        eq_p_seen,
    )


@triton.jit
def _gap_to_hist_bin(d):
    """Map non-negative gap ``gmax - z`` to 64 bins: 48x0.125 nats + 15x1.0 nat + overflow."""
    bin_f = tl.where(d < 6.0, d * 8.0, 42.0 + d)
    return tl.minimum(tl.maximum(bin_f, 0.0), 63.0).to(tl.int32)


@triton.jit
def _select_compact_tau(
    hist_vec,
    g_max,
    vocab_size,
    top_k,
    fast_k: tl.constexpr,
    compact_cap: tl.constexpr,
):
    """Pick exact pruning threshold ``tau`` from 64-bin gap histogram, or ``+inf`` on overflow."""
    offs_h = tl.arange(0, 64)
    total_finite = tl.sum(hist_vec, axis=0)
    eff_k = tl.where((top_k <= 0) | (top_k >= vocab_size), vocab_size, top_k)
    need_k = tl.minimum(eff_k, tl.minimum(fast_k, total_finite))

    if need_k <= 0:
        return tl.cast(float("inf"), tl.float32), tl.cast(0, tl.int32)

    cum = tl.cumsum(hist_vec, axis=0)
    hit = (offs_h < 63) & (cum >= need_k)
    b_cut = tl.min(tl.where(hit, offs_h, 63), axis=0)
    n_cand = tl.sum(tl.where(offs_h == b_cut, cum, 0), axis=0)

    d_hi = tl.where(
        b_cut < 48,
        (b_cut + 1).to(tl.float32) * 0.125,
        6.0 + (b_cut - 47).to(tl.float32),
    )
    eps = tl.maximum(1e-4, tl.abs(g_max) * 1e-5)
    tau_hist = g_max - d_hi - eps

    if (b_cut < 63) & (n_cand <= compact_cap):
        tau = tau_hist
    elif total_finite <= compact_cap:
        tau = tl.cast(-float("inf"), tl.float32)
    else:
        tau = tl.cast(float("inf"), tl.float32)
    return tau, need_k.to(tl.int32)


__all__ = [
    "_f32_to_sortable_u32",
    "_filter_top64_distribution",
    "_gap_to_hist_bin",
    "_load_ctrl_f32",
    "_load_ctrl_i64",
    "_load_draft_id_i32",
    "_load_fallback_weight_tile",
    "_load_penalized_scaled_tile",
    "_pack_topk_keys",
    "_philox_uniform_lanes",
    "_resolve_seq_len",
    "_resolve_step_context",
    "_sample_top64_ascending",
    "_select_compact_tau",
    "_sortable_u32_to_f32",
    "_stage3_find_exact_thresholds",
    "_stage3_tile_keep_mask",
    "_unpack_topk_keys",
]
