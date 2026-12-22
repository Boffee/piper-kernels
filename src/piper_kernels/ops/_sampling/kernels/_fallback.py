"""Exact radix/4-way threshold search and streaming CDF fallback Triton JIT primitives."""

# Triton JIT helpers use constexpr/layout patterns not modeled by static type stubs.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false
# pyright: reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false
# pyright: reportOperatorIssue=false, reportReturnType=false

from __future__ import annotations

import triton
import triton.language as tl

from piper_kernels._triton.primitives import f32_to_sortable_u32, sortable_u32_to_f32

from ._primitives import _U32_MIN_FINITE, _load_penalized_scaled_tile


@triton.jit
def _topk_tie_quota_mask(el_ok, u32, tau_k_u32, tie_quota_k, eq_seen):
    """Select ``u32 > tau`` plus remaining lowest-ID ``u32 == tau`` ties up to ``tie_quota_k``."""
    is_eq = el_ok & (u32 == tau_k_u32)
    eq_cnt = tl.sum(is_eq.to(tl.int32), axis=0)
    if eq_cnt > 0:
        eq_cnt64 = eq_cnt.to(tl.int64)
        if eq_seen + eq_cnt64 <= tie_quota_k:
            in_topk = el_ok & (u32 >= tau_k_u32)
        elif eq_seen >= tie_quota_k:
            in_topk = el_ok & (u32 > tau_k_u32)
        else:
            eq_rank = eq_seen + tl.cumsum(is_eq.to(tl.int32), axis=0).to(tl.int64) - 1
            in_topk = el_ok & ((u32 > tau_k_u32) | (is_eq & (eq_rank < tie_quota_k)))
        next_eq_seen = eq_seen + eq_cnt64
    else:
        in_topk = el_ok & (u32 > tau_k_u32)
        next_eq_seen = eq_seen
    return in_topk, next_eq_seen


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
    logit_scale,
    logit_softcap,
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
                    logit_scale,
                    logit_softcap,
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
def _find_topp_threshold(
    logits_row_ptr,
    bitmask_row_ptr,
    state_row_ptr,
    draft_row_ptr,
    vocab_size,
    global_max,
    top_p,
    inv_sum_k,
    base_lo_u,
    max_u_i64,
    fb_lo_seed,
    fb_hi_seed,
    use_seed_bracket,
    tau_k_u,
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
    """Exact 21-pass 4-way subdivision search returning ``(tau_p_u, mass_gt_p, p_tau_p)``."""
    total_tiles = tl.cdiv(vocab_size, block_v)
    u_max_sent = tl.cast(0xFFFFFFFF, tl.uint32)
    u_min_sent = tl.cast(0, tl.uint32)
    if use_seed_bracket:
        hi_u = tl.maximum(tl.minimum(max_u_i64, fb_hi_seed), base_lo_u)
        lo_u = tl.minimum(tl.maximum(base_lo_u, fb_lo_seed), hi_u)
    else:
        lo_u = base_lo_u
        hi_u = max_u_i64

    tau_p_u = tau_k_u
    mass_gt_p = tl.cast(0.0, tl.float32)
    p_tau_p = tl.cast(0.0, tl.float32)
    found_p = tl.cast(0, tl.int1)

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
                    logit_scale,
                    logit_softcap,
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
                    tl.exp(sortable_u32_to_f32(rng_min_u.to(tl.uint32)) - global_max) * inv_sum_k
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
                        tl.exp(sortable_u32_to_f32(new_lo.to(tl.uint32)) - global_max) * inv_sum_k
                    )
                    found_p = tl.cast(1, tl.int1)
                else:
                    lo_u = new_lo
                    hi_u = new_hi

    if not found_p:
        tau_p_u = tau_k_u
        mass_gt_p = tl.cast(0.0, tl.float32)
        p_tau_p = tl.cast(0.0, tl.float32)
    return tau_p_u, mass_gt_p, p_tau_p


@triton.jit
def _find_exact_thresholds(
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
    logit_scale,
    logit_softcap,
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
            logit_scale,
            logit_softcap,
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
                    logit_scale,
                    logit_softcap,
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
        if found_k & (best_sum_gt * inv_sum_k < top_p):
            tau_k_f32 = sortable_u32_to_f32(tau_k_u.to(tl.uint32))
            tau_p_u = tau_k_u
            mass_gt_p = best_sum_gt * inv_sum_k
            p_tau_p = tl.exp(tau_k_f32 - global_max) * inv_sum_k
        else:
            exp_floor_u = tl.where(
                global_max > -3.0e38,
                f32_to_sortable_u32(global_max - 90.0).to(tl.int64),
                min_fin_u,
            )
            min_valid_u = tl.where(found_k, tau_k_u + 1, min_fin_u)
            base_lo_u = tl.minimum(tl.maximum(min_valid_u, exp_floor_u), max_u_i64)
            tau_p_u, mass_gt_p, p_tau_p = _find_topp_threshold(
                logits_row_ptr,
                bitmask_row_ptr,
                state_row_ptr,
                draft_row_ptr,
                vocab_size,
                global_max,
                top_p,
                inv_sum_k,
                base_lo_u,
                max_u_i64,
                fb_lo_seed,
                fb_hi_seed,
                eff_k >= vocab_size,
                tau_k_u,
                slot_active,
                step_j,
                pres_pen,
                freq_pen,
                rep_pen,
                inv_t,
                logit_scale,
                logit_softcap,
                has_bitmask=has_bitmask,
                penalty_state_mode=penalty_state_mode,
                has_intra_round=has_intra_round,
                block_v=block_v,
            )

    return tau_k_u, tie_quota_k, sum_exp_k, tau_p_u, mass_gt_p, p_tau_p


@triton.jit
def _fallback_tile_keep_mask(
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
    in_topk, next_eq_k_seen = _topk_tie_quota_mask(
        fin, u32, tau_k_u.to(tl.uint32), tie_quota_k, eq_k_seen
    )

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
    logit_scale,
    logit_softcap,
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
        logit_scale,
        logit_softcap,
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
            tl.cast(0, tl.int1),
            tl.zeros([block_v], dtype=tl.float32),
            offs,
            valid,
            eq_k_seen,
            eq_p_seen,
        )
    z = tl.reshape(z_2d, [block_v])
    _keep, w_tile, eq_k_seen, eq_p_seen = _fallback_tile_keep_mask(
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
    return tl.max(w_tile) > 0.0, w_tile, offs, valid, eq_k_seen, eq_p_seen


@triton.jit
def _apply_draft_prob_residual_tile(
    p_tile,
    offs,
    valid,
    tile_idx,
    vocab_size,
    tile_nonempty,
    dp_row_ptr,
    dpi_row_ptr,
    num_cand,
    scale,
    draft_probs_mode: tl.constexpr,
    block_v: tl.constexpr,
    use_scale: tl.constexpr = True,
):
    """Compute ``max(0, scale * p_tile - q_tile)`` for one vocab tile (dense or sparse)."""
    scaled_p = scale * p_tile if use_scale else p_tile
    if draft_probs_mode == 1:
        q_tile = tl.load(dp_row_ptr + offs.to(tl.int64), mask=valid, other=0.0).to(tl.float32)
        return tl.maximum(scaled_p - tl.maximum(q_tile, 0.0), 0.0)
    else:
        # Sparse mode (draft_probs_mode == 2): accumulate candidates in [tile_lo, tile_hi).
        # Skip candidate scan on empty tiles (eff_cand=0) without adding a nested branch.
        q_tile = tl.zeros([block_v], dtype=tl.float32)
        # Keep tile_lo/tile_hi in int32 (matching vocab_size/offs); widening to
        # int64 registers across the loop pushes sm120 into an 8-byte spill.
        tile_lo = tile_idx * block_v
        tile_hi = tl.minimum(tile_lo + block_v, vocab_size)
        eff_cand = tl.where(tile_nonempty, num_cand, 0)
        for c in range(eff_cand):
            c_id = tl.load(dpi_row_ptr + c).to(tl.int64)
            if (c_id >= tile_lo) & (c_id < tile_hi):
                c_q = tl.maximum(tl.load(dp_row_ptr + c).to(tl.float32), 0.0)
                q_tile += tl.where(offs == c_id.to(tl.int32), c_q, 0.0)
        return tl.maximum(scaled_p - q_tile, 0.0)


@triton.jit
def _verify_tile_weights(
    w_raw,
    offs,
    valid,
    tile_idx,
    vocab_size,
    tile_nonempty,
    dp_row_ptr,
    dpi_row_ptr,
    num_cand,
    dt_rej,
    inv_surv,
    use_p_only,
    residual_scale,
    is_verify: tl.constexpr,
    draft_probs_mode: tl.constexpr,
    block_v: tl.constexpr,
    use_block_scale: tl.constexpr = False,
):
    """Map raw survivor weights to target or verify residual weights for one vocab tile."""
    if not is_verify:
        return w_raw
    p_tile = w_raw * inv_surv
    if use_p_only:
        return p_tile
    if draft_probs_mode != 0:
        return _apply_draft_prob_residual_tile(
            p_tile,
            offs,
            valid,
            tile_idx,
            vocab_size,
            tile_nonempty,
            dp_row_ptr,
            dpi_row_ptr,
            num_cand,
            residual_scale,
            draft_probs_mode=draft_probs_mode,
            block_v=block_v,
            use_scale=use_block_scale,
        )
    return tl.where(offs == dt_rej, 0.0, p_tile)


@triton.jit
def _stream_fallback_cdf_sample(
    logits_row_ptr,
    bitmask_row_ptr,
    state_row_ptr,
    draft_row_ptr,
    dp_row_ptr,
    dpi_row_ptr,
    vocab_size,
    num_cand,
    slot_active,
    step_j,
    dt_rej,
    use_p_only,
    pres_pen,
    freq_pen,
    rep_pen,
    inv_t,
    logit_scale,
    logit_softcap,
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
    draft_probs_mode: tl.constexpr,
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
        tile_nonempty, w_raw, offs, valid, eq_k_seen, eq_p_seen = _load_fallback_weight_tile(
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
            tile_idx,
            vocab_size,
            tile_nonempty,
            dp_row_ptr,
            dpi_row_ptr,
            num_cand,
            dt_rej,
            inv_surv,
            use_p_only,
            residual_scale,
            is_verify=is_verify,
            draft_probs_mode=draft_probs_mode,
            block_v=block_v,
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
            tile_nonempty, w_raw, offs, valid, eq_k_seen, eq_p_seen = _load_fallback_weight_tile(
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
                tile_idx,
                vocab_size,
                tile_nonempty,
                dp_row_ptr,
                dpi_row_ptr,
                num_cand,
                dt_rej,
                inv_surv,
                eff_p_only,
                residual_scale,
                is_verify=is_verify,
                draft_probs_mode=draft_probs_mode,
                block_v=block_v,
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
