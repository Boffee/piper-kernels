"""Shared Triton JIT primitives for 2-pass sampling and speculative verification."""

# Triton JIT helpers use constexpr/layout patterns not modeled by static type stubs.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false
# pyright: reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false
# pyright: reportOperatorIssue=false, reportReturnType=false

from __future__ import annotations

import triton
import triton.language as tl

from piper_kernels._triton.primitives import f32_to_sortable_u32, sortable_u32_to_f32

_U32_NEG_INF = tl.constexpr(0x007FFFFF)
_U32_MIN_FINITE = tl.constexpr(0x00800000)
_U32_POS_INF = tl.constexpr(0xFF800000)
_INVALID_SORT_KEY_U64 = tl.constexpr(0xFFFFFFFF00000000)


@triton.jit
def _pack_topk_keys(vals, offs, valid):
    """Pack ``(val, idx)`` into descending-sortable uint64 keys (lowest ID wins ties)."""
    u_val = f32_to_sortable_u32(vals)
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
    vals = tl.where(is_valid, sortable_u32_to_f32((keys >> 32).to(tl.uint32)), -float("inf"))
    ids = tl.where(
        is_valid,
        (tl.cast(0xFFFFFFFF, tl.uint32) - (keys & 0xFFFFFFFF).to(tl.uint32)).to(tl.int32),
        0,
    )
    return vals, ids, is_valid & (vals > -float("inf"))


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
    z = tl.load(logits_row_ptr + offs_i64, mask=valid, other=-float("inf")).to(tl.float32)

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
def _radix_find_topk_threshold(
    logits_row_ptr,
    bitmask_row_ptr,
    state_row_ptr,
    draft_row_ptr,
    vocab_size,
    eff_k,
    fb_lo_seed,
    fb_hi_seed,
    min_bound_u,
    max_bound_u,
    slot_active,
    step_j,
    pres_pen,
    freq_pen,
    rep_pen,
    inv_t,
    has_bitmask: tl.constexpr,
    penalty_state_mode: tl.constexpr,
    has_intra_round: tl.constexpr,
    include_infs: tl.constexpr,
    block_v: tl.constexpr,
    radix_bins: tl.constexpr,
):
    """Exact 8-bit radix histogram search returning ``(tau_k_u, best_n_gt, found_k)``."""
    total_tiles = tl.cdiv(vocab_size, block_v)
    u_max_sent = tl.cast(0xFFFFFFFF, tl.uint32)
    u_min_sent = tl.cast(0, tl.uint32)

    hi_u = tl.maximum(tl.minimum(fb_hi_seed, max_bound_u), min_bound_u)
    lo_u = tl.minimum(tl.maximum(fb_lo_seed, min_bound_u), hi_u)
    tau_k_u = min_bound_u
    best_n_gt = tl.cast(0, tl.int64)
    done_k = tl.cast(0, tl.int1)
    found_k = tl.cast(0, tl.int1)
    offs_r = tl.arange(0, radix_bins)

    for _ in range(6):
        if not done_k:
            span = hi_u - lo_u
            sh = tl.cast(0, tl.int64)
            sh = tl.where((span >> (sh + 16)) >= radix_bins, sh + 16, sh)
            sh = tl.where((span >> (sh + 8)) >= radix_bins, sh + 8, sh)
            sh = tl.where((span >> (sh + 4)) >= radix_bins, sh + 4, sh)
            sh = tl.where((span >> (sh + 2)) >= radix_bins, sh + 2, sh)
            sh = tl.where((span >> (sh + 1)) >= radix_bins, sh + 1, sh)
            shift = tl.where((span >> sh) >= radix_bins, sh + 1, sh)

            lo_u32 = lo_u.to(tl.uint32)
            hi_u32 = hi_u.to(tl.uint32)
            shift_u32 = shift.to(tl.uint32)

            hist = tl.zeros([radix_bins], dtype=tl.int32)
            acc_gt_hi = tl.zeros([block_v], dtype=tl.int32)
            acc_min_u = tl.full([block_v], 0xFFFFFFFF, dtype=tl.uint32)
            acc_max_u = tl.zeros([block_v], dtype=tl.uint32)

            for tile_idx in range(total_tiles):
                z_2d, _offs, valid_2d = _load_penalized_scaled_tile(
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
                    has_bitmask=has_bitmask,
                    penalty_state_mode=penalty_state_mode,
                    has_intra_round=has_intra_round,
                    block_v=block_v,
                )
                z = tl.reshape(z_2d, [block_v])
                valid = tl.reshape(valid_2d, [block_v])
                el_ok = valid if include_infs else (valid & (z > -float("inf")))
                u32 = f32_to_sortable_u32(z)
                acc_gt_hi += (el_ok & (u32 > hi_u32)).to(tl.int32)
                in_rng = el_ok & (u32 >= lo_u32) & (u32 <= hi_u32)
                acc_min_u = tl.minimum(acc_min_u, tl.where(in_rng, u32, u_max_sent))
                acc_max_u = tl.maximum(acc_max_u, tl.where(in_rng, u32, u_min_sent))
                bkt = tl.where(in_rng, ((u32 - lo_u32) >> shift_u32).to(tl.int32), 0)
                hist += tl.histogram(bkt, radix_bins, mask=in_rng)

            n_gt_hi = tl.sum(acc_gt_hi, axis=0).to(tl.int64)
            total_in = tl.sum(hist, axis=0).to(tl.int64)
            rng_min_u = tl.min(acc_min_u, axis=0).to(tl.int64)
            rng_max_u = tl.max(acc_max_u, axis=0).to(tl.int64)

            if (n_gt_hi >= eff_k) | (n_gt_hi + total_in < eff_k):
                if (lo_u == min_bound_u) & (hi_u == max_bound_u):
                    done_k = tl.cast(1, tl.int1)
                else:
                    lo_u = min_bound_u
                    hi_u = max_bound_u
            elif rng_min_u == rng_max_u:
                tau_k_u = rng_min_u
                best_n_gt = n_gt_hi
                found_k = tl.cast(1, tl.int1)
                done_k = tl.cast(1, tl.int1)
            else:
                cum_le = tl.cumsum(hist, axis=0).to(tl.int64)
                n_gt_b = n_gt_hi + (total_in - cum_le)
                n_ge_b = n_gt_b + hist.to(tl.int64)
                is_win = (n_gt_b < eff_k) & (n_ge_b >= eff_k)
                b_win = tl.max(tl.where(is_win, offs_r, 0), axis=0)
                win_gt = tl.sum(tl.where(offs_r == b_win, n_gt_b, tl.cast(0, tl.int64)), axis=0)
                step = tl.cast(1, tl.int64) << shift
                new_lo = tl.maximum(lo_u + b_win.to(tl.int64) * step, rng_min_u)
                new_hi = tl.minimum(
                    tl.minimum(hi_u, lo_u + (b_win.to(tl.int64) + 1) * step - 1), rng_max_u
                )
                if new_lo == new_hi:
                    tau_k_u = new_lo
                    best_n_gt = win_gt
                    found_k = tl.cast(1, tl.int1)
                    done_k = tl.cast(1, tl.int1)
                else:
                    lo_u = new_lo
                    hi_u = new_hi

    return tau_k_u, best_n_gt, found_k


@triton.jit
def _stage3_find_exact_thresholds(  # noqa: C901 - exact Stage-3 threshold search
    logits_row_ptr,
    bitmask_row_ptr,
    state_row_ptr,
    draft_row_ptr,
    vocab_size,
    global_max,
    global_sum_exp,
    top_k,
    top_p,
    fb_lo_seed,
    fb_hi_seed,
    slot_active,
    step_j,
    pres_pen,
    freq_pen,
    rep_pen,
    inv_t,
    has_bitmask: tl.constexpr,
    penalty_state_mode: tl.constexpr,
    has_intra_round: tl.constexpr,
    block_v: tl.constexpr,
    radix_bins: tl.constexpr,
):
    """Find exact uint32 thresholds ``(tau_k_u, tie_k, sum_exp_k, tau_p_u, mass_gt_p, p_tau_p)``."""
    max_u_i64 = f32_to_sortable_u32(global_max).to(tl.int64)
    min_fin_u = tl.cast(_U32_MIN_FINITE, tl.int64)
    total_tiles = tl.cdiv(vocab_size, block_v)
    u_max_sent = tl.cast(0xFFFFFFFF, tl.uint32)
    u_min_sent = tl.cast(0, tl.uint32)

    eff_k = tl.where((top_k <= 0) | (top_k >= vocab_size), vocab_size, top_k)
    need_sum_k = (top_p > 0.0) & (top_p < 1.0)

    tau_k_u = min_fin_u
    tie_quota_k = tl.cast(vocab_size, tl.int64)
    sum_exp_k = global_sum_exp
    best_sum_gt = global_sum_exp
    found_k = tl.cast(0, tl.int1)

    if eff_k < vocab_size:
        best_sum_gt = tl.cast(0.0, tl.float32)
        tau_k_u, best_n_gt, found_k = _radix_find_topk_threshold(
            logits_row_ptr,
            bitmask_row_ptr,
            state_row_ptr,
            draft_row_ptr,
            vocab_size,
            eff_k,
            fb_lo_seed,
            fb_hi_seed,
            min_fin_u,
            max_u_i64,
            slot_active,
            step_j,
            pres_pen,
            freq_pen,
            rep_pen,
            inv_t,
            has_bitmask=has_bitmask,
            penalty_state_mode=penalty_state_mode,
            has_intra_round=has_intra_round,
            include_infs=False,
            block_v=block_v,
            radix_bins=radix_bins,
        )

        if found_k & need_sum_k & (best_n_gt > 0):
            tau_k_u32 = tau_k_u.to(tl.uint32)
            tau_k_f = sortable_u32_to_f32(tau_k_u32)
            acc_s = tl.zeros([block_v], dtype=tl.float32)
            for tile_idx in range(total_tiles):
                z_2d, _offs, valid_2d = _load_penalized_scaled_tile(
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
                    has_bitmask=has_bitmask,
                    penalty_state_mode=penalty_state_mode,
                    has_intra_round=has_intra_round,
                    block_v=block_v,
                )
                tile_max = tl.max(z_2d)
                if (tile_max > -float("inf")) & (tile_max > tau_k_f):
                    z = tl.reshape(z_2d, [block_v])
                    valid = tl.reshape(valid_2d, [block_v])
                    fin = valid & (z > -float("inf"))
                    u32 = f32_to_sortable_u32(z)
                    acc_s += tl.where(fin & (u32 > tau_k_u32), tl.exp(z - global_max), 0.0)
            best_sum_gt = tl.sum(acc_s, axis=0)

        if found_k:
            tie_quota_k = eff_k - best_n_gt
            tau_k_f32 = sortable_u32_to_f32(tau_k_u.to(tl.uint32))
            sum_exp_k = best_sum_gt + tie_quota_k.to(tl.float32) * tl.exp(tau_k_f32 - global_max)
        else:
            tau_k_u = min_fin_u
            tie_quota_k = tl.cast(vocab_size, tl.int64)
            sum_exp_k = global_sum_exp
            best_sum_gt = global_sum_exp

    tau_p_u = tau_k_u
    mass_gt_p = tl.cast(0.0, tl.float32)
    p_tau_p = tl.cast(0.0, tl.float32)
    if (top_p <= 0.0) & (global_sum_exp > 0.0):
        tau_p_u = max_u_i64
        mass_gt_p = tl.cast(1.0, tl.float32)
        p_tau_p = tl.cast(1.0, tl.float32)
    elif (top_p < 1.0) & (sum_exp_k > 0.0):
        inv_sum_k = 1.0 / sum_exp_k
        found_p = tl.cast(0, tl.int1)
        if found_k & (best_sum_gt * inv_sum_k < top_p):
            tau_k_f32 = sortable_u32_to_f32(tau_k_u.to(tl.uint32))
            tau_p_u = tau_k_u
            mass_gt_p = best_sum_gt * inv_sum_k
            p_tau_p = tl.exp(tau_k_f32 - global_max) * inv_sum_k
            found_p = tl.cast(1, tl.int1)

        if not found_p:
            exp_floor_u = tl.where(
                global_max > -3.0e38,
                f32_to_sortable_u32(global_max - 90.0).to(tl.int64),
                min_fin_u,
            )
            min_valid_u = tl.where(found_k, tau_k_u + 1, min_fin_u)
            base_lo_u = tl.minimum(tl.maximum(min_valid_u, exp_floor_u), max_u_i64)
            if eff_k >= vocab_size:
                hi_u = tl.maximum(tl.minimum(max_u_i64, fb_hi_seed), base_lo_u)
                lo_u = tl.minimum(tl.maximum(base_lo_u, fb_lo_seed), hi_u)
            else:
                lo_u = base_lo_u
                hi_u = max_u_i64

            for it in range(21):
                if (not found_p) & (lo_u <= hi_u):
                    span = hi_u - lo_u
                    lo_u32 = lo_u.to(tl.uint32)
                    hi_u32 = hi_u.to(tl.uint32)
                    lo_f32 = sortable_u32_to_f32(lo_u32)
                    hi_f32 = sortable_u32_to_f32(hi_u32)
                    span_f = hi_f32 - lo_f32
                    q_f = span_f * 0.25
                    lin_m1 = f32_to_sortable_u32(lo_f32 + q_f).to(tl.int64)
                    lin_m2 = f32_to_sortable_u32(lo_f32 + 2.0 * q_f).to(tl.int64)
                    lin_m3 = f32_to_sortable_u32(lo_f32 + 3.0 * q_f).to(tl.int64)
                    # Use linear-z splits for the first 4 passes to jump cleanly across 0.0, then
                    # switch to exact uint32 4-way subdivision (<= 16 passes guaranteed for 32-bit).
                    lin_ok = (
                        (it < 4)
                        & (span > 16)
                        & (span_f > 0.0)
                        & (span_f < 1e30)
                        & (lin_m1 > lo_u)
                        & (lin_m2 > lin_m1)
                        & (lin_m3 > lin_m2)
                        & (lin_m3 < hi_u)
                    )
                    q = (span + 4) >> 2
                    m1_u32 = tl.where(lin_ok, lin_m1, tl.minimum(lo_u + q, hi_u)).to(tl.uint32)
                    m2_u32 = tl.where(lin_ok, lin_m2, tl.minimum(lo_u + 2 * q, hi_u)).to(tl.uint32)
                    m3_u32 = tl.where(lin_ok, lin_m3, tl.minimum(lo_u + 3 * q, hi_u)).to(tl.uint32)

                    acc_above = tl.zeros([block_v], dtype=tl.float32)
                    acc_b3 = tl.zeros([block_v], dtype=tl.float32)
                    acc_b2 = tl.zeros([block_v], dtype=tl.float32)
                    acc_b1 = tl.zeros([block_v], dtype=tl.float32)
                    acc_b0 = tl.zeros([block_v], dtype=tl.float32)
                    acc_min_u = tl.full([block_v], 0xFFFFFFFF, dtype=tl.uint32)
                    acc_max_u = tl.zeros([block_v], dtype=tl.uint32)

                    for tile_idx in range(total_tiles):
                        z_2d, _offs, valid_2d = _load_penalized_scaled_tile(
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
                            has_bitmask=has_bitmask,
                            penalty_state_mode=penalty_state_mode,
                            has_intra_round=has_intra_round,
                            block_v=block_v,
                        )
                        z = tl.reshape(z_2d, [block_v])
                        valid = tl.reshape(valid_2d, [block_v])
                        fin = valid & (z > -float("inf"))
                        u32 = f32_to_sortable_u32(z)
                        in_ge_lo = fin & (u32 >= lo_u32)
                        e = tl.where(in_ge_lo, tl.exp(z - global_max), 0.0)
                        in_rng = in_ge_lo & (e > 0.0) & (u32 <= hi_u32)

                        acc_above += tl.where(fin & (u32 > hi_u32), e, 0.0)
                        acc_min_u = tl.minimum(acc_min_u, tl.where(in_rng, u32, u_max_sent))
                        acc_max_u = tl.maximum(acc_max_u, tl.where(in_rng, u32, u_min_sent))
                        acc_b3 += tl.where(in_rng & (u32 >= m3_u32), e, 0.0)
                        acc_b2 += tl.where(in_rng & (u32 >= m2_u32) & (u32 < m3_u32), e, 0.0)
                        acc_b1 += tl.where(in_rng & (u32 >= m1_u32) & (u32 < m2_u32), e, 0.0)
                        acc_b0 += tl.where(in_rng & (u32 < m1_u32), e, 0.0)

                    s_above = tl.sum(acc_above, axis=0)
                    s_3 = tl.sum(acc_b3, axis=0)
                    s_2 = tl.sum(acc_b2, axis=0)
                    s_1 = tl.sum(acc_b1, axis=0)
                    s_0 = tl.sum(acc_b0, axis=0)
                    rng_min_u = tl.min(acc_min_u, axis=0).to(tl.int64)
                    rng_max_u = tl.max(acc_max_u, axis=0).to(tl.int64)

                    m_above = s_above * inv_sum_k
                    m_c3 = (s_above + s_3) * inv_sum_k
                    m_c2 = (s_above + s_3 + s_2) * inv_sum_k
                    m_c1 = (s_above + s_3 + s_2 + s_1) * inv_sum_k
                    m_c0 = (s_above + s_3 + s_2 + s_1 + s_0) * inv_sum_k

                    if (m_above >= top_p) | (m_c0 < top_p):
                        if (it == 0) & ((lo_u != base_lo_u) | (hi_u != max_u_i64)):
                            lo_u = base_lo_u
                            hi_u = max_u_i64
                        elif (lo_u == base_lo_u) & (hi_u == max_u_i64):
                            lo_u = hi_u + 1
                        elif m_above >= top_p:
                            tau_p_u = hi_u
                            mass_gt_p = m_above
                            p_tau_p = tl.cast(0.0, tl.float32)
                            found_p = tl.cast(1, tl.int1)
                        else:
                            tau_p_u = lo_u
                            mass_gt_p = m_c0
                            p_tau_p = tl.cast(0.0, tl.float32)
                            found_p = tl.cast(1, tl.int1)
                    elif rng_min_u >= rng_max_u:
                        tau_p_u = rng_min_u
                        mass_gt_p = m_above
                        p_tau_p = (
                            tl.exp(sortable_u32_to_f32(rng_min_u.to(tl.uint32)) - global_max)
                            * inv_sum_k
                        )
                        found_p = tl.cast(1, tl.int1)
                    else:
                        m1_i64 = m1_u32.to(tl.int64)
                        m2_i64 = m2_u32.to(tl.int64)
                        m3_i64 = m3_u32.to(tl.int64)
                        win_gt = tl.where(
                            m_c3 >= top_p,
                            m_above,
                            tl.where(m_c2 >= top_p, m_c3, tl.where(m_c1 >= top_p, m_c2, m_c1)),
                        )
                        cand_lo = tl.where(
                            m_c3 >= top_p,
                            m3_i64,
                            tl.where(m_c2 >= top_p, m2_i64, tl.where(m_c1 >= top_p, m1_i64, lo_u)),
                        )
                        cand_hi = tl.where(
                            m_c3 >= top_p,
                            hi_u,
                            tl.where(
                                m_c2 >= top_p,
                                m3_i64 - 1,
                                tl.where(m_c1 >= top_p, m2_i64 - 1, m1_i64 - 1),
                            ),
                        )
                        new_lo = tl.maximum(cand_lo, rng_min_u)
                        new_hi = tl.minimum(cand_hi, rng_max_u)

                        if new_lo >= new_hi:
                            tau_p_u = new_lo
                            mass_gt_p = win_gt
                            p_tau_p = (
                                tl.exp(sortable_u32_to_f32(new_lo.to(tl.uint32)) - global_max)
                                * inv_sum_k
                            )
                            found_p = tl.cast(1, tl.int1)
                        else:
                            lo_u = new_lo
                            hi_u = new_hi

            if not found_p:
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
    u32 = f32_to_sortable_u32(z)
    tau_k_u32 = tau_k_u.to(tl.uint32)

    is_eq_k = fin & (u32 == tau_k_u32)
    eq_k_cnt = tl.sum(is_eq_k.to(tl.int32), axis=0)
    if eq_k_cnt > 0:
        eq_k_cnt64 = eq_k_cnt.to(tl.int64)
        if eq_k_seen + eq_k_cnt64 <= tie_quota_k:
            in_topk = fin & (u32 >= tau_k_u32)
        elif eq_k_seen >= tie_quota_k:
            in_topk = fin & (u32 > tau_k_u32)
        else:
            eq_k_rank = eq_k_seen + tl.cumsum(is_eq_k.to(tl.int32), axis=0).to(tl.int64) - 1
            in_topk = fin & ((u32 > tau_k_u32) | (is_eq_k & (eq_k_rank < tie_quota_k)))
        next_eq_k_seen = eq_k_seen + eq_k_cnt64
    else:
        in_topk = fin & (u32 > tau_k_u32)
        next_eq_k_seen = eq_k_seen

    if top_p < 1.0:
        tau_p_u32 = tau_p_u.to(tl.uint32)
        is_eq_p = in_topk & (u32 == tau_p_u32)
        eq_p_cnt = tl.sum(is_eq_p.to(tl.int32), axis=0)
        if eq_p_cnt > 0:
            eq_p_cnt64 = eq_p_cnt.to(tl.int64)
            r_first = eq_p_seen.to(tl.float32)
            r_last = (eq_p_seen + eq_p_cnt64 - 1).to(tl.float32)
            if mass_gt_p + r_last * p_tau_p < top_p:
                in_topp = in_topk & (u32 >= tau_p_u32)
            elif mass_gt_p + r_first * p_tau_p >= top_p:
                in_topp = in_topk & ((u32 > tau_p_u32) | (is_eq_p & (offs == top1_id)))
            else:
                eq_p_rank = eq_p_seen + tl.cumsum(is_eq_p.to(tl.int32), axis=0).to(tl.int64) - 1
                in_topp = in_topk & (
                    (u32 > tau_p_u32)
                    | (
                        is_eq_p
                        & (
                            (mass_gt_p + eq_p_rank.to(tl.float32) * p_tau_p < top_p)
                            | (offs == top1_id)
                        )
                    )
                )
            next_eq_p_seen = eq_p_seen + eq_p_cnt64
        else:
            in_topp = in_topk & (u32 > tau_p_u32)
            next_eq_p_seen = eq_p_seen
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
    tile_idx,
    vocab_size,
    slot_active,
    step_j,
    pres_pen,
    freq_pen,
    rep_pen,
    inv_t,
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
    block_v: tl.constexpr,
):
    """Load one penalized vocab tile and apply exact binary-search survivor masking."""
    z_2d, offs_2d, valid_2d = _load_penalized_scaled_tile(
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
        has_bitmask=has_bitmask,
        penalty_state_mode=penalty_state_mode,
        has_intra_round=has_intra_round,
        block_v=block_v,
    )
    offs = tl.reshape(offs_2d, [block_v])
    valid = tl.reshape(valid_2d, [block_v])
    min_keep_u = tl.maximum(tau_k_u, tau_p_u) if top_p < 1.0 else tau_k_u
    min_keep_f = sortable_u32_to_f32(min_keep_u.to(tl.uint32))
    tile_max = tl.max(z_2d)
    if (tile_max == -float("inf")) | (tile_max < min_keep_f):
        return (
            tl.zeros([block_v], dtype=tl.int1),
            tl.zeros([block_v], dtype=tl.float32),
            offs,
            valid,
            eq_k_seen,
            eq_p_seen,
        )
    z = tl.reshape(z_2d, [block_v])
    keep, w_tile, eq_k_seen, eq_p_seen = _stage3_tile_keep_mask(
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
    return keep, w_tile, offs, valid, eq_k_seen, eq_p_seen


@triton.jit
def _block_advance_alpha(alpha, p_val, q_val):
    """Advance block-verification prefix ratio ``min(1, alpha * p / q)`` without NaN."""
    p_pos = (alpha > 0.0) & (p_val > 0.0)
    ratio = tl.where(q_val > 0.0, p_val / tl.maximum(q_val, 1e-38), float("inf"))
    return tl.where(p_pos, tl.minimum(1.0, alpha * ratio), 0.0)


@triton.jit
def _verify_tile_weights(
    w_raw,
    offs,
    valid,
    dp_row_ptr,
    dt_rej,
    inv_surv,
    use_p_only,
    residual_scale,
    is_verify: tl.constexpr,
    has_draft_probs: tl.constexpr,
    use_block_scale: tl.constexpr = False,
):
    """Map raw survivor weights to target or verify residual weights for one vocab tile."""
    if not is_verify:
        return w_raw
    p_tile = w_raw * inv_surv
    if use_p_only:
        return p_tile
    if has_draft_probs:
        q_tile = tl.load(dp_row_ptr + offs.to(tl.int64), mask=valid, other=0.0).to(tl.float32)
        scaled_p = residual_scale * p_tile if use_block_scale else p_tile
        return tl.maximum(scaled_p - tl.maximum(q_tile, 0.0), 0.0)
    return tl.where(offs == dt_rej, 0.0, p_tile)


@triton.jit
def _stream_fallback_cdf_sample(
    logits_row_ptr,
    bitmask_row_ptr,
    state_row_ptr,
    draft_row_ptr,
    dp_row_ptr,
    vocab_size,
    slot_active,
    step_j,
    dt_rej,
    use_p_only,
    pres_pen,
    freq_pen,
    rep_pen,
    inv_t,
    inv_surv,
    g_max,
    top1_id,
    top_p,
    min_p,
    tau_k_u,
    tie_quota_k,
    tau_p_u,
    mass_gt_p,
    p_tau_p,
    u_samp,
    residual_scale,
    is_verify: tl.constexpr,
    has_draft_probs: tl.constexpr,
    has_bitmask: tl.constexpr,
    penalty_state_mode: tl.constexpr,
    block_v: tl.constexpr,
    use_block_scale: tl.constexpr = False,
):
    """Shared 2-pass exact streaming inverse-CDF sample (disjoint live ranges for 0 spills)."""
    total_tiles = tl.cdiv(vocab_size, block_v)
    acc_total_w = tl.zeros([block_v], dtype=tl.float32)
    acc_last_id = tl.full([block_v], -1, dtype=tl.int32)
    acc_last_w = tl.zeros([block_v], dtype=tl.float32)
    eq_k_seen = tl.cast(0, tl.int64)
    eq_p_seen = tl.cast(0, tl.int64)

    for tile_idx in range(total_tiles):
        _keep, w_raw, offs, valid, eq_k_seen, eq_p_seen = _load_fallback_weight_tile(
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
            has_bitmask=has_bitmask,
            penalty_state_mode=penalty_state_mode,
            has_intra_round=is_verify,
            block_v=block_v,
        )
        w_tile = _verify_tile_weights(
            w_raw,
            offs,
            valid,
            dp_row_ptr,
            dt_rej,
            inv_surv,
            use_p_only,
            residual_scale,
            is_verify=is_verify,
            has_draft_probs=has_draft_probs,
            use_block_scale=use_block_scale,
        )

        acc_total_w += w_tile
        pos_w = w_tile > 0.0
        acc_last_id = tl.where(pos_w, offs, acc_last_id)
        if not is_verify:
            acc_last_w = tl.where(pos_w, w_tile, acc_last_w)

    total_w = tl.sum(acc_total_w, axis=0)
    max_last_id = tl.max(acc_last_id, axis=0)
    last_id = tl.where(max_last_id >= 0, max_last_id, top1_id)
    last_w = (
        tl.sum(tl.where((max_last_id >= 0) & (acc_last_id == max_last_id), acc_last_w, 0.0), axis=0)
        if not is_verify
        else tl.cast(0.0, tl.float32)
    )

    empty_sample = (not is_verify) and (total_w <= 0.0)
    use_p_fallback = is_verify and (total_w <= 0.0)
    eff_total_w = tl.where(empty_sample | use_p_fallback, tl.cast(1.0, tl.float32), total_w)
    target = u_samp * eff_total_w
    chosen_id = tl.where(empty_sample, top1_id, last_id)
    chosen_w = tl.where(empty_sample, tl.cast(1.0, tl.float32), last_w)
    found = empty_sample
    eff_p_only = use_p_only | use_p_fallback
    cdf_before = tl.cast(0.0, tl.float32)
    eq_k_seen = tl.cast(0, tl.int64)
    eq_p_seen = tl.cast(0, tl.int64)

    for tile_idx in range(total_tiles):
        if not found:
            _keep_b, w_raw, offs, valid, eq_k_seen, eq_p_seen = _load_fallback_weight_tile(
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
                has_bitmask=has_bitmask,
                penalty_state_mode=penalty_state_mode,
                has_intra_round=is_verify,
                block_v=block_v,
            )
            w_tile = _verify_tile_weights(
                w_raw,
                offs,
                valid,
                dp_row_ptr,
                dt_rej,
                inv_surv,
                eff_p_only,
                residual_scale,
                is_verify=is_verify,
                has_draft_probs=has_draft_probs,
                use_block_scale=use_block_scale,
            )

            t_sum = tl.sum(w_tile, axis=0)
            if cdf_before + t_sum > target:
                tile_cdf = cdf_before + tl.cumsum(w_tile, axis=0)
                hit = (w_tile > 0.0) & (tile_cdf > target)
                first_id = tl.min(tl.where(hit, offs, vocab_size), axis=0)
                if first_id < vocab_size:
                    chosen_id = first_id
                    if not is_verify:
                        chosen_w = tl.sum(tl.where(offs == first_id, w_tile, 0.0), axis=0)
                    found = True
            cdf_before += t_sum

    return chosen_id.to(tl.int64), chosen_w / tl.maximum(eff_total_w, 1e-38)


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
    """Pick pruning threshold ``tau`` (including partial compaction) and Stage 5 bracket."""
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

    # Conservative Stage 5 search bracket [fb_lo_u, fb_hi_u]: top_k when eff_k < V, else top_p.
    min_fin_u = tl.cast(_U32_MIN_FINITE, tl.int64)
    max_u_i64 = f32_to_sortable_u32(g_max).to(tl.int64)
    eps_b = tl.maximum(1e-3, tl.abs(g_max) * 1e-4)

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
        hi_f = tl.minimum(g_max, g_anchor - b_hi.to(tl.float32) * inv_scale + eps_b)
        fb_hi_u = tl.minimum(f32_to_sortable_u32(hi_f).to(tl.int64), max_u_i64)
        lo_f = g_anchor - (b_lo + 1).to(tl.float32) * inv_scale - eps_b
        lo_raw = tl.where(
            b_lo < last_bin,
            f32_to_sortable_u32(lo_f).to(tl.int64),
            min_fin_u,
        )
        fb_lo_u = tl.minimum(tl.maximum(lo_raw, min_fin_u), fb_hi_u)
    else:
        fb_lo_u = min_fin_u
        fb_hi_u = max_u_i64

    return tau, fb_lo_u, fb_hi_u
