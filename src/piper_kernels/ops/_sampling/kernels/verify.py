"""Acceptance, residual-sample, and fallback kernels for stateless ``speculative_verify``."""

# Triton JIT kernels use constexpr/layout patterns not modeled by static type stubs.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false
# pyright: reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false
# pyright: reportOperatorIssue=false, reportReturnType=false

from __future__ import annotations

import triton
import triton.language as tl

from ._fallback import (
    _load_fallback_weight_tile,
    _stage3_find_exact_thresholds,
    _stream_fallback_cdf_sample,
)
from ._primitives import (
    _block_advance_alpha,
    _load_ctrl_f32,
    _load_ctrl_i64,
    _load_draft_id_i32,
    _philox_uniform_lanes,
    _resolve_seq_len,
    _resolve_step_context,
    _sample_top64_ascending,
)


@triton.jit
def _top64_dense_residual_weights(
    draft_probs_ptr, ids_64, p_64, b_i64, step_i64, stride_dp_b, stride_dp_k, scale
):
    """Compute ``max(0, scale * p_64 - max(0, q_64))`` over active top-64 lanes."""
    active = p_64 > 0.0
    safe_ids = tl.where(active, ids_64.to(tl.int64), 0)
    q_64 = tl.load(
        draft_probs_ptr + b_i64 * stride_dp_b + step_i64 * stride_dp_k + safe_ids,
        mask=active,
        other=0.0,
    ).to(tl.float32)
    return tl.maximum(scale * p_64 - tl.maximum(q_64, 0.0), 0.0)


@triton.jit
def _load_verify_fallback_state(gmax_ptr, argmax_ptr, fb_i64_ptr, fb_f32_ptr, step_i64):
    """Load unpacked Stage-4b exact fallback thresholds and inverse survivor mass for a step."""
    fb_base = step_i64 * 3
    g_max = tl.load(gmax_ptr + step_i64)
    top1_id = tl.load(argmax_ptr + step_i64)
    tau_k_u = tl.load(fb_i64_ptr + fb_base + 0)
    tie_quota_k = tl.load(fb_i64_ptr + fb_base + 1)
    tau_p_u = tl.load(fb_i64_ptr + fb_base + 2)
    mass_gt_p = tl.load(fb_f32_ptr + fb_base + 0)
    p_tau_p = tl.load(fb_f32_ptr + fb_base + 1)
    surv_sum = tl.load(fb_f32_ptr + fb_base + 2)
    inv_surv = (1.0 / surv_sum) if surv_sum > 0.0 else tl.cast(0.0, tl.float32)
    return g_max, top1_id, tau_k_u, tie_quota_k, tau_p_u, mass_gt_p, p_tau_p, inv_surv


@triton.jit
def _load_draft_prob(
    draft_probs_ptr,
    b_i64,
    step_i64,
    dt,
    vocab_size,
    stride_dp_b,
    stride_dp_k,
    has_draft_probs: tl.constexpr,
):
    """Load non-negative ``draft_probs[b, step, dt]`` (or ``1.0`` for Dirac draft)."""
    if not has_draft_probs:
        return tl.cast(1.0, tl.float32)
    else:
        dt_ok = (dt >= 0) & (dt < vocab_size)
        safe_dt = tl.where(dt_ok, dt, 0)
        q_raw = tl.load(
            draft_probs_ptr + b_i64 * stride_dp_b + step_i64 * stride_dp_k + safe_dt,
            mask=dt_ok,
            other=0.0,
        ).to(tl.float32)
        return tl.maximum(q_raw, 0.0)


@triton.jit
def _stage5_emit_greedy(
    draft_row_ptr,
    argmax_ptr,
    out_row_ptr,
    num_accepted_ptr,
    next_token_ptr,
    b_i64,
    step_base,
    seq_len,
    k_plus_1,
):
    """Run exact greedy acceptance and emit the bonus/replacement argmax token."""
    accepted = tl.cast(seq_len, tl.int32)
    rejected = False
    for j in range(seq_len):
        if not rejected:
            j_i64 = j.to(tl.int64)
            dt = tl.load(draft_row_ptr + j_i64).to(tl.int64)
            if tl.load(argmax_ptr + step_base + j_i64).to(tl.int64) == dt:
                tl.store(out_row_ptr + j_i64, dt)
            else:
                accepted = j
                rejected = True
    for j in range(accepted + 1, k_plus_1):
        tl.store(out_row_ptr + j, tl.cast(-1, tl.int64))
    tl.store(num_accepted_ptr + b_i64, accepted.to(tl.int32))
    emitted = tl.load(argmax_ptr + step_base + accepted).to(tl.int64)
    tl.store(out_row_ptr + accepted, emitted)
    tl.store(next_token_ptr + b_i64, emitted)


@triton.jit
def _stage5_leviathan_accept_loop(
    draft_row_ptr,
    draft_probs_ptr,
    p_draft_ptr,
    out_row_ptr,
    b_i64,
    seq_len,
    num_draft,
    vocab_size,
    stride_dp_b,
    stride_dp_k,
    seed,
    pos,
    has_draft_probs: tl.constexpr,
):
    """Run stochastic token-by-token Leviathan/Chen acceptance loop returning ``accepted``."""
    accepted = tl.cast(seq_len, tl.int32)
    rejected = False
    for j in range(seq_len):
        if not rejected:
            j_i64 = j.to(tl.int64)
            dt = tl.load(draft_row_ptr + j_i64).to(tl.int64)
            p_val = tl.load(p_draft_ptr + b_i64 * num_draft + j_i64)
            q_val = _load_draft_prob(
                draft_probs_ptr,
                b_i64,
                j_i64,
                dt,
                vocab_size,
                stride_dp_b,
                stride_dp_k,
                has_draft_probs=has_draft_probs,
            )
            _, u_acc = _philox_uniform_lanes(seed, pos + j_i64)
            if (u_acc * q_val) < p_val:
                tl.store(out_row_ptr + j_i64, dt)
            else:
                accepted = j
                rejected = True
    return accepted


@triton.jit
def _stage5_block_step_residual_mass(
    draft_probs_ptr,
    top_ids_ptr,
    top_probs_ptr,
    argmax_ptr,
    p_draft_ptr,
    resolved_ptr,
    fb_res_mass_ptr,
    b_i64,
    step_base,
    j_next_i64,
    num_draft,
    stride_dp_b,
    stride_dp_k,
    alpha,
    has_draft_probs: tl.constexpr,
    has_fb_res_mass: tl.constexpr,
    fast_k: tl.constexpr,
):
    """Compute exact block-verify residual mass at ``j + 1`` for any resolution state."""
    s_next = step_base + j_next_i64
    res_next = tl.load(resolved_ptr + s_next)
    if res_next == 2:
        # All-masked (-inf) future step cannot accept (alpha_next == 0), so prefix 0..j terminates
        # here with h_j = alpha / (alpha + (1 - alpha)) = alpha to preserve exact p_0..p_j.
        return alpha
    if not has_draft_probs:
        p_dt_next = tl.load(p_draft_ptr + b_i64 * num_draft + j_next_i64)
        return alpha * (1.0 - p_dt_next)
    else:
        if res_next == 0:
            if has_fb_res_mass:
                return tl.load(fb_res_mass_ptr + s_next)
            return tl.cast(0.0, tl.float32)
        if res_next == 3:
            ag_next = tl.load(argmax_ptr + s_next).to(tl.int64)
            q_ag = tl.load(
                draft_probs_ptr + b_i64 * stride_dp_b + j_next_i64 * stride_dp_k + ag_next
            ).to(tl.float32)
            return tl.maximum(alpha - tl.maximum(q_ag, 0.0), 0.0)
        offs_k = tl.arange(0, fast_k)
        ids_n = tl.load(top_ids_ptr + s_next * fast_k + offs_k)
        p_n = tl.load(top_probs_ptr + s_next * fast_k + offs_k)
        return tl.sum(
            _top64_dense_residual_weights(
                draft_probs_ptr, ids_n, p_n, b_i64, j_next_i64, stride_dp_b, stride_dp_k, alpha
            ),
            axis=0,
        )


@triton.jit
def _stage5_block_accept_loop(
    draft_row_ptr,
    draft_probs_ptr,
    top_ids_ptr,
    top_probs_ptr,
    argmax_ptr,
    p_draft_ptr,
    resolved_ptr,
    fb_res_mass_ptr,
    out_row_ptr,
    b_i64,
    step_base,
    seq_len,
    num_draft,
    vocab_size,
    stride_dp_b,
    stride_dp_k,
    seed,
    pos,
    has_draft_probs: tl.constexpr,
    has_fb_res_mass: tl.constexpr,
    fast_k: tl.constexpr,
):
    """Run Algorithm 2 stochastic block verification loop returning ``(accepted, alpha)``."""
    accepted = tl.cast(0, tl.int32)
    alpha = tl.cast(1.0, tl.float32)
    alpha_accepted = tl.cast(1.0, tl.float32)
    for j in range(seq_len):
        j_i64 = j.to(tl.int64)
        dt = tl.load(draft_row_ptr + j_i64).to(tl.int64)
        tl.store(out_row_ptr + j_i64, dt)
        if alpha > 0.0:
            p_val = tl.load(p_draft_ptr + b_i64 * num_draft + j_i64)
            q_val = _load_draft_prob(
                draft_probs_ptr,
                b_i64,
                j_i64,
                dt,
                vocab_size,
                stride_dp_b,
                stride_dp_k,
                has_draft_probs=has_draft_probs,
            )
            alpha = _block_advance_alpha(alpha, p_val, q_val)

            if alpha > 0.0:
                if j + 1 < seq_len:
                    res_mass = _stage5_block_step_residual_mass(
                        draft_probs_ptr,
                        top_ids_ptr,
                        top_probs_ptr,
                        argmax_ptr,
                        p_draft_ptr,
                        resolved_ptr,
                        fb_res_mass_ptr,
                        b_i64,
                        step_base,
                        j_i64 + 1,
                        num_draft,
                        stride_dp_b,
                        stride_dp_k,
                        alpha,
                        has_draft_probs=has_draft_probs,
                        has_fb_res_mass=has_fb_res_mass,
                        fast_k=fast_k,
                    )
                    denom = res_mass + (1.0 - alpha)
                    h = tl.where(denom > 0.0, res_mass / denom, tl.cast(1.0, tl.float32))
                else:
                    h = alpha
                _, u_acc = _philox_uniform_lanes(seed, pos + j_i64)
                if u_acc < h:
                    accepted = j + 1
                    alpha_accepted = alpha
    return accepted, alpha_accepted


@triton.jit
def _stage4b_process_unresolved_step(
    logits_ptr,
    draft_tokens_ptr,
    draft_probs_ptr,
    logit_offsets_ptr,
    bitmask_ptr,
    state_ptr,
    state_indices_ptr,
    temp_ptr,
    pres_ptr,
    freq_ptr,
    rep_ptr,
    argmax_ptr,
    gmax_ptr,
    gsum_ptr,
    fb_bounds_ptr,
    p_draft_ptr,
    fb_i64_ptr,
    fb_f32_ptr,
    fb_res_mass_ptr,
    b,
    b_i64,
    j,
    s_i64,
    seq_len,
    num_draft,
    vocab_size,
    stride_tl_b,
    stride_tl_k,
    stride_dt_b,
    stride_dp_b,
    stride_dp_k,
    stride_bm_b,
    stride_bm_k,
    stride_state_row,
    ctrl_row_mask,
    temp_default,
    pres_default,
    freq_default,
    rep_default,
    top_k,
    top_p,
    min_p,
    alpha,
    is_ragged: tl.constexpr,
    has_bitmask: tl.constexpr,
    penalty_state_mode: tl.constexpr,
    has_state_indices: tl.constexpr,
    block_dense_residual: tl.constexpr,
    block_v: tl.constexpr,
    radix_bins: tl.constexpr,
):
    """Resolve one unresolved verify step: thresholds, ``p_draft``, and optional block residual."""
    j_i64 = j.to(tl.int64)
    g_max = tl.load(gmax_ptr + s_i64)
    g_sum = tl.load(gsum_ptr + s_i64)

    (
        logits_row_ptr,
        bitmask_row_ptr,
        state_row_ptr,
        draft_row_ptr,
        slot_active,
        inv_t,
        pres_pen,
        freq_pen,
        rep_pen,
    ) = _resolve_step_context(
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
        is_verify=True,
        is_ragged=is_ragged,
        has_bitmask=has_bitmask,
        penalty_state_mode=penalty_state_mode,
        has_state_indices=has_state_indices,
    )

    fb_b_base = s_i64 * 2
    fb_lo_seed = tl.load(fb_bounds_ptr + fb_b_base + 0)
    fb_hi_seed = tl.load(fb_bounds_ptr + fb_b_base + 1)
    dt_j = (
        _load_draft_id_i32(draft_row_ptr, j, vocab_size) if j < seq_len else tl.cast(-1, tl.int32)
    )

    tau_k_u, tie_quota_k, _sum_exp_k, tau_p_u, mass_gt_p, p_tau_p = _stage3_find_exact_thresholds(
        logits_row_ptr,
        bitmask_row_ptr,
        state_row_ptr,
        draft_row_ptr,
        vocab_size,
        g_max,
        g_sum,
        top_k,
        top_p,
        fb_lo_seed,
        fb_hi_seed,
        slot_active,
        j,
        pres_pen,
        freq_pen,
        rep_pen,
        inv_t,
        has_bitmask=has_bitmask,
        penalty_state_mode=penalty_state_mode,
        has_intra_round=True,
        block_v=block_v,
        radix_bins=radix_bins,
    )

    top1_id = tl.load(argmax_ptr + s_i64)
    surv_sum = tl.cast(0.0, tl.float32)
    dt_w = tl.cast(0.0, tl.float32)
    eq_k_seen = tl.cast(0, tl.int64)
    eq_p_seen = tl.cast(0, tl.int64)
    total_tiles = tl.cdiv(vocab_size, block_v)
    for tile_idx in range(total_tiles):
        _keep_2b, w_tile, offs, _valid, eq_k_seen, eq_p_seen = _load_fallback_weight_tile(
            logits_row_ptr,
            bitmask_row_ptr,
            state_row_ptr,
            draft_row_ptr,
            tile_idx,
            vocab_size,
            slot_active,
            j,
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
            has_intra_round=True,
            block_v=block_v,
        )
        surv_sum += tl.sum(w_tile, axis=0)
        if j < seq_len:
            dt_w += tl.sum(tl.where(offs == dt_j, w_tile, 0.0), axis=0)

    fb_base = s_i64 * 3
    tl.store(fb_i64_ptr + fb_base + 0, tau_k_u)
    tl.store(fb_i64_ptr + fb_base + 1, tie_quota_k)
    tl.store(fb_i64_ptr + fb_base + 2, tau_p_u)
    tl.store(fb_f32_ptr + fb_base + 0, mass_gt_p)
    tl.store(fb_f32_ptr + fb_base + 1, p_tau_p)
    tl.store(fb_f32_ptr + fb_base + 2, surv_sum)
    if j < seq_len:
        p_dt = (dt_w / surv_sum) if surv_sum > 0.0 else tl.cast(0.0, tl.float32)
        tl.store(p_draft_ptr + b_i64 * num_draft + j_i64, p_dt)

    if block_dense_residual and (j > 0) and (j < seq_len):
        res_mass = tl.cast(0.0, tl.float32)
        if (alpha > 0.0) & (surv_sum > 0.0):
            inv_surv = 1.0 / surv_sum
            dp_row_ptr = draft_probs_ptr + b_i64 * stride_dp_b + j_i64 * stride_dp_k
            ek_r = tl.cast(0, tl.int64)
            ep_r = tl.cast(0, tl.int64)
            for tile_idx in range(total_tiles):
                _keep_r, w_raw, offs, valid, ek_r, ep_r = _load_fallback_weight_tile(
                    logits_row_ptr,
                    bitmask_row_ptr,
                    state_row_ptr,
                    draft_row_ptr,
                    tile_idx,
                    vocab_size,
                    slot_active,
                    j,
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
                    ek_r,
                    ep_r,
                    has_bitmask=has_bitmask,
                    penalty_state_mode=penalty_state_mode,
                    has_intra_round=True,
                    block_v=block_v,
                )
                if tl.max(w_raw) > 0.0:
                    p_tile = w_raw * inv_surv
                    q_tile = tl.load(dp_row_ptr + offs.to(tl.int64), mask=valid, other=0.0).to(
                        tl.float32
                    )
                    res_mass += tl.sum(
                        tl.maximum(alpha * p_tile - tl.maximum(q_tile, 0.0), 0.0), axis=0
                    )
        tl.store(fb_res_mass_ptr + s_i64, res_mass)


@triton.jit
def sampling_verify_stage4b_fallback_kernel(
    logits_ptr,
    draft_tokens_ptr,
    draft_probs_ptr,
    valid_len_ptr,
    logit_offsets_ptr,
    bitmask_ptr,
    state_ptr,
    state_indices_ptr,
    temp_ptr,
    topk_ptr,
    topp_ptr,
    minp_ptr,
    pres_ptr,
    freq_ptr,
    rep_ptr,
    argmax_ptr,
    gmax_ptr,
    gsum_ptr,
    fb_bounds_ptr,
    resolved_ptr,
    p_draft_ptr,
    fb_i64_ptr,
    fb_f32_ptr,
    fb_res_mass_ptr,
    num_draft,
    vocab_size,
    stride_tl_b,
    stride_tl_k,
    stride_dt_b,
    stride_dp_b,
    stride_dp_k,
    stride_bm_b,
    stride_bm_k,
    stride_state_row,
    ctrl_row_mask,
    temp_default,
    topk_default,
    topp_default,
    minp_default,
    pres_default,
    freq_default,
    rep_default,
    has_valid_len: tl.constexpr,
    is_ragged: tl.constexpr,
    has_bitmask: tl.constexpr,
    penalty_state_mode: tl.constexpr,
    has_state_indices: tl.constexpr,
    block_dense_residual: tl.constexpr,
    block_v: tl.constexpr,
    radix_bins: tl.constexpr,
):
    """Guarded Stage 4b: exact thresholds, ``p_draft``, and fused dense block residual mass."""
    k_plus_1 = num_draft + 1
    if not block_dense_residual:
        step_flat = tl.program_id(0)
        if tl.load(resolved_ptr + step_flat.to(tl.int64)) != 0:
            return
        b = step_flat // k_plus_1
        b_i64 = b.to(tl.int64)
        seq_len = _resolve_seq_len(valid_len_ptr, b_i64, num_draft, has_valid_len)
        step_base = b_i64 * k_plus_1
        j_start = step_flat - b * k_plus_1
        j_end = j_start + 1
    else:
        b = tl.program_id(0)
        b_i64 = b.to(tl.int64)
        seq_len = _resolve_seq_len(valid_len_ptr, b_i64, num_draft, has_valid_len)
        if seq_len < 0:
            return
        step_base = b_i64 * k_plus_1
        any_unres = False
        for j_chk in range(seq_len + 1):
            if tl.load(resolved_ptr + step_base + j_chk) == 0:
                any_unres = True
        if not any_unres:
            return
        j_start = tl.cast(0, tl.int32)
        j_end = seq_len + 1

    top_k = _load_ctrl_i64(topk_ptr, b, ctrl_row_mask, 1, topk_default)
    top_p = _load_ctrl_f32(topp_ptr, b, ctrl_row_mask, 2, topp_default)
    min_p = _load_ctrl_f32(minp_ptr, b, ctrl_row_mask, 3, minp_default)
    draft_row_base = draft_tokens_ptr + b_i64 * stride_dt_b
    alpha = tl.cast(1.0, tl.float32)

    for j in range(j_start, j_end):
        j_i64 = j.to(tl.int64)
        s_i64 = step_base + j_i64
        if (not block_dense_residual) or (tl.load(resolved_ptr + s_i64) == 0):
            _stage4b_process_unresolved_step(
                logits_ptr,
                draft_tokens_ptr,
                draft_probs_ptr,
                logit_offsets_ptr,
                bitmask_ptr,
                state_ptr,
                state_indices_ptr,
                temp_ptr,
                pres_ptr,
                freq_ptr,
                rep_ptr,
                argmax_ptr,
                gmax_ptr,
                gsum_ptr,
                fb_bounds_ptr,
                p_draft_ptr,
                fb_i64_ptr,
                fb_f32_ptr,
                fb_res_mass_ptr,
                b,
                b_i64,
                j,
                s_i64,
                seq_len,
                num_draft,
                vocab_size,
                stride_tl_b,
                stride_tl_k,
                stride_dt_b,
                stride_dp_b,
                stride_dp_k,
                stride_bm_b,
                stride_bm_k,
                stride_state_row,
                ctrl_row_mask,
                temp_default,
                pres_default,
                freq_default,
                rep_default,
                top_k,
                top_p,
                min_p,
                alpha,
                is_ragged=is_ragged,
                has_bitmask=has_bitmask,
                penalty_state_mode=penalty_state_mode,
                has_state_indices=has_state_indices,
                block_dense_residual=block_dense_residual,
                block_v=block_v,
                radix_bins=radix_bins,
            )
        if block_dense_residual and (j < seq_len) and (alpha > 0.0):
            dt64 = tl.load(draft_row_base + j_i64).to(tl.int64)
            p_t = tl.load(p_draft_ptr + b_i64 * num_draft + j_i64)
            q_t = _load_draft_prob(
                draft_probs_ptr,
                b_i64,
                j_i64,
                dt64,
                vocab_size,
                stride_dp_b,
                stride_dp_k,
                has_draft_probs=True,
            )
            alpha = _block_advance_alpha(alpha, p_t, q_t)


@triton.jit
def sampling_verify_stage5_accept_and_sample_kernel(
    draft_tokens_ptr,
    draft_probs_ptr,
    valid_len_ptr,
    temp_ptr,
    seed_ptr,
    pos_ptr,
    top_ids_ptr,
    top_probs_ptr,
    argmax_ptr,
    p_draft_ptr,
    resolved_ptr,
    fb_res_mass_ptr,
    res_scale_ptr,
    out_tokens_ptr,
    num_accepted_ptr,
    next_token_ptr,
    sample_done_ptr,
    num_draft,
    vocab_size,
    stride_dt_b,
    stride_dp_b,
    stride_dp_k,
    ctrl_row_mask,
    temp_default,
    seed_default,
    pos_default,
    has_draft_probs: tl.constexpr,
    has_fb_res_mass: tl.constexpr,
    has_valid_len: tl.constexpr,
    need_stochastic: tl.constexpr,
    block_verification: tl.constexpr,
    fast_k: tl.constexpr,
):
    """Stage 5: Leviathan/Chen or Block Verification acceptance + fast-path top-64 sample."""
    b = tl.program_id(0)
    b_i64 = b.to(tl.int64)
    k_plus_1 = num_draft + 1
    out_row_ptr = out_tokens_ptr + b_i64 * k_plus_1

    seq_len = _resolve_seq_len(valid_len_ptr, b_i64, num_draft, has_valid_len)
    if seq_len < 0:
        for j in range(k_plus_1):
            tl.store(out_row_ptr + j, tl.cast(-1, tl.int64))
        tl.store(num_accepted_ptr + b_i64, tl.cast(0, tl.int32))
        tl.store(next_token_ptr + b_i64, tl.cast(-1, tl.int64))
        if need_stochastic:
            tl.store(sample_done_ptr + b_i64, tl.cast(1, tl.int32))
        return

    draft_row_ptr = draft_tokens_ptr + b_i64 * stride_dt_b
    step_base = b_i64 * k_plus_1

    if not need_stochastic:
        _stage5_emit_greedy(
            draft_row_ptr,
            argmax_ptr,
            out_row_ptr,
            num_accepted_ptr,
            next_token_ptr,
            b_i64,
            step_base,
            seq_len,
            k_plus_1,
        )
    else:
        temp = _load_ctrl_f32(temp_ptr, b, ctrl_row_mask, 0, temp_default)
        if temp <= 0.0:
            _stage5_emit_greedy(
                draft_row_ptr,
                argmax_ptr,
                out_row_ptr,
                num_accepted_ptr,
                next_token_ptr,
                b_i64,
                step_base,
                seq_len,
                k_plus_1,
            )
            tl.store(sample_done_ptr + b_i64, tl.cast(1, tl.int32))
            return

        seed = _load_ctrl_i64(seed_ptr, b, ctrl_row_mask, 7, seed_default)
        pos = _load_ctrl_i64(pos_ptr, b, ctrl_row_mask, 8, pos_default)
        if block_verification:
            accepted, alpha_accepted = _stage5_block_accept_loop(
                draft_row_ptr,
                draft_probs_ptr,
                top_ids_ptr,
                top_probs_ptr,
                argmax_ptr,
                p_draft_ptr,
                resolved_ptr,
                fb_res_mass_ptr,
                out_row_ptr,
                b_i64,
                step_base,
                seq_len,
                num_draft,
                vocab_size,
                stride_dp_b,
                stride_dp_k,
                seed,
                pos,
                has_draft_probs=has_draft_probs,
                has_fb_res_mass=has_fb_res_mass,
                fast_k=fast_k,
            )
        else:
            accepted = _stage5_leviathan_accept_loop(
                draft_row_ptr,
                draft_probs_ptr,
                p_draft_ptr,
                out_row_ptr,
                b_i64,
                seq_len,
                num_draft,
                vocab_size,
                stride_dp_b,
                stride_dp_k,
                seed,
                pos,
                has_draft_probs=has_draft_probs,
            )
            alpha_accepted = tl.cast(1.0, tl.float32)

        for j in range(accepted + 1, k_plus_1):
            tl.store(out_row_ptr + j, tl.cast(-1, tl.int64))
        tl.store(num_accepted_ptr + b_i64, accepted.to(tl.int32))

        s_star = step_base + accepted
        res_flag = tl.load(resolved_ptr + s_star)
        if res_flag == 0:
            if block_verification and has_draft_probs:
                tl.store(res_scale_ptr + b_i64, alpha_accepted)
            tl.store(sample_done_ptr + b_i64, tl.cast(0, tl.int32))
            return
        if res_flag == 2:
            emitted = tl.cast(0, tl.int64)
        elif res_flag == 3:
            emitted = tl.load(argmax_ptr + s_star).to(tl.int64)
        else:
            offs_k = tl.arange(0, fast_k)
            ids_64 = tl.load(top_ids_ptr + s_star * fast_k + offs_k)
            p_64 = tl.load(top_probs_ptr + s_star * fast_k + offs_k)
            u_samp, _u_acc = _philox_uniform_lanes(seed, pos + accepted)

            if accepted == seq_len:
                w_64 = p_64
            else:
                if has_draft_probs:
                    w_res = _top64_dense_residual_weights(
                        draft_probs_ptr,
                        ids_64,
                        p_64,
                        b_i64,
                        accepted,
                        stride_dp_b,
                        stride_dp_k,
                        alpha_accepted if block_verification else tl.cast(1.0, tl.float32),
                    )
                else:
                    dt_rej = _load_draft_id_i32(draft_row_ptr, accepted, vocab_size)
                    w_res = tl.where(ids_64 == dt_rej, 0.0, p_64)
                w_64 = tl.where(tl.sum(w_res, axis=0) > 0.0, w_res, p_64)

            emitted, _prob = _sample_top64_ascending(ids_64, w_64, u_samp, fast_k=fast_k)

        tl.store(out_row_ptr + accepted, emitted)
        tl.store(next_token_ptr + b_i64, emitted)
        tl.store(sample_done_ptr + b_i64, tl.cast(1, tl.int32))


@triton.jit
def sampling_verify_stage5b_fallback_sample_kernel(
    logits_ptr,
    draft_tokens_ptr,
    draft_probs_ptr,
    valid_len_ptr,
    logit_offsets_ptr,
    bitmask_ptr,
    state_ptr,
    state_indices_ptr,
    temp_ptr,
    topp_ptr,
    minp_ptr,
    pres_ptr,
    freq_ptr,
    rep_ptr,
    seed_ptr,
    pos_ptr,
    argmax_ptr,
    gmax_ptr,
    fb_i64_ptr,
    fb_f32_ptr,
    res_scale_ptr,
    num_accepted_ptr,
    sample_done_ptr,
    out_tokens_ptr,
    next_token_ptr,
    num_draft,
    vocab_size,
    stride_tl_b,
    stride_tl_k,
    stride_dt_b,
    stride_dp_b,
    stride_dp_k,
    stride_bm_b,
    stride_bm_k,
    stride_state_row,
    ctrl_row_mask,
    temp_default,
    topp_default,
    minp_default,
    pres_default,
    freq_default,
    rep_default,
    seed_default,
    pos_default,
    has_draft_probs: tl.constexpr,
    has_valid_len: tl.constexpr,
    is_ragged: tl.constexpr,
    has_bitmask: tl.constexpr,
    penalty_state_mode: tl.constexpr,
    has_state_indices: tl.constexpr,
    block_verification: tl.constexpr,
    block_v: tl.constexpr,
):
    """Guarded Stage 5b: exact streaming residual/bonus CDF sample for unresolved ``j*``."""
    b = tl.program_id(0)
    b_i64 = b.to(tl.int64)
    if tl.load(sample_done_ptr + b_i64) != 0:
        return

    k_plus_1 = num_draft + 1
    accepted = tl.load(num_accepted_ptr + b_i64).to(tl.int32)
    acc_i64 = accepted.to(tl.int64)
    seq_len = _resolve_seq_len(valid_len_ptr, b_i64, num_draft, has_valid_len)
    is_bonus = accepted == seq_len
    s_star = b_i64 * k_plus_1 + acc_i64
    (
        g_max,
        top1_id,
        tau_k_u,
        tie_quota_k,
        tau_p_u,
        mass_gt_p,
        p_tau_p,
        inv_surv,
    ) = _load_verify_fallback_state(gmax_ptr, argmax_ptr, fb_i64_ptr, fb_f32_ptr, s_star)

    top_p = _load_ctrl_f32(topp_ptr, b, ctrl_row_mask, 2, topp_default)
    min_p = _load_ctrl_f32(minp_ptr, b, ctrl_row_mask, 3, minp_default)
    seed = _load_ctrl_i64(seed_ptr, b, ctrl_row_mask, 7, seed_default)
    pos = _load_ctrl_i64(pos_ptr, b, ctrl_row_mask, 8, pos_default)
    u_samp, _u_acc = _philox_uniform_lanes(seed, pos + acc_i64)

    (
        logits_row_ptr,
        bitmask_row_ptr,
        state_row_ptr,
        draft_row_ptr,
        slot_active,
        inv_t,
        pres_pen,
        freq_pen,
        rep_pen,
    ) = _resolve_step_context(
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
        acc_i64,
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
        is_verify=True,
        is_ragged=is_ragged,
        has_bitmask=has_bitmask,
        penalty_state_mode=penalty_state_mode,
        has_state_indices=has_state_indices,
    )

    dp_row_ptr = (
        draft_probs_ptr + b_i64 * stride_dp_b + acc_i64 * stride_dp_k
        if has_draft_probs
        else draft_probs_ptr
    )
    dt_rej = (
        tl.cast(-1, tl.int32)
        if is_bonus
        else _load_draft_id_i32(draft_row_ptr, accepted, vocab_size)
    )
    residual_scale = (
        tl.load(res_scale_ptr + b_i64)
        if (block_verification and has_draft_probs)
        else tl.cast(1.0, tl.float32)
    )

    chosen_id, _chosen_prob = _stream_fallback_cdf_sample(
        logits_row_ptr,
        bitmask_row_ptr,
        state_row_ptr,
        draft_row_ptr,
        dp_row_ptr,
        vocab_size,
        slot_active,
        accepted,
        dt_rej,
        is_bonus,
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
        is_verify=True,
        has_draft_probs=has_draft_probs,
        has_bitmask=has_bitmask,
        penalty_state_mode=penalty_state_mode,
        block_v=block_v,
        use_block_scale=(block_verification and has_draft_probs),
    )

    out_row_ptr = out_tokens_ptr + b_i64 * k_plus_1
    tl.store(out_row_ptr + accepted, chosen_id)
    tl.store(next_token_ptr + b_i64, chosen_id)
