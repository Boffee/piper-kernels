"""Acceptance, residual-sample, and fallback kernels for stateless ``speculative_verify``."""

# Triton JIT kernels use constexpr/layout patterns not modeled by static type stubs.
# ruff: noqa: PLR0912, PLR0915
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false
# pyright: reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false
# pyright: reportOperatorIssue=false, reportReturnType=false

from __future__ import annotations

import triton
import triton.language as tl

from ._primitives import (
    _load_ctrl_f32,
    _load_ctrl_i64,
    _load_draft_id_i32,
    _load_fallback_weight_tile,
    _philox_uniform_lanes,
    _resolve_seq_len,
    _resolve_step_context,
    _sample_top64_ascending,
    _stage3_find_exact_thresholds,
    _stream_fallback_cdf_sample,
)


@triton.jit
def sampling_verify_stage4b_fallback_kernel(
    logits_ptr,
    draft_tokens_ptr,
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
    num_draft,
    vocab_size,
    stride_tl_b,
    stride_tl_k,
    stride_dt_b,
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
    block_v: tl.constexpr,
    radix_bins: tl.constexpr,
):
    """Guarded Stage 4b: exact radix/4-way thresholds & ``p_draft`` for unresolved steps."""
    step_flat = tl.program_id(0)
    s_i64 = step_flat.to(tl.int64)
    if tl.load(resolved_ptr + s_i64) != 0:
        return

    k_plus_1 = num_draft + 1
    b = step_flat // k_plus_1
    j = step_flat - b * k_plus_1
    b_i64 = b.to(tl.int64)

    g_max = tl.load(gmax_ptr + s_i64)
    g_sum = tl.load(gsum_ptr + s_i64)
    top_k = _load_ctrl_i64(topk_ptr, b, ctrl_row_mask, 1, topk_default)
    top_p = _load_ctrl_f32(topp_ptr, b, ctrl_row_mask, 2, topp_default)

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
        j.to(tl.int64),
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

    seq_len = _resolve_seq_len(valid_len_ptr, b_i64, num_draft, has_valid_len)
    min_p = _load_ctrl_f32(minp_ptr, b, ctrl_row_mask, 3, minp_default)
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
        tl.store(p_draft_ptr + b_i64 * num_draft + j, p_dt)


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
    has_valid_len: tl.constexpr,
    need_stochastic: tl.constexpr,
    fast_k: tl.constexpr,
):
    """Stage 5: Leviathan/Chen acceptance loop + fast-path top-64 bonus/residual sample."""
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

    temp = _load_ctrl_f32(temp_ptr, b, ctrl_row_mask, 0, temp_default)
    seed = _load_ctrl_i64(seed_ptr, b, ctrl_row_mask, 7, seed_default)
    pos = _load_ctrl_i64(pos_ptr, b, ctrl_row_mask, 8, pos_default)
    draft_row_ptr = draft_tokens_ptr + b_i64 * stride_dt_b
    step_base = b_i64 * k_plus_1

    accepted = seq_len
    rejected = False
    for j in range(seq_len):
        if not rejected:
            dt = tl.load(draft_row_ptr + j).to(tl.int64)
            if not need_stochastic:  # noqa: SIM114 - keep constexpr guard outer
                ag = tl.load(argmax_ptr + step_base + j).to(tl.int64)
                ok = ag == dt
            elif temp <= 0.0:
                ag = tl.load(argmax_ptr + step_base + j).to(tl.int64)
                ok = ag == dt
            else:
                p_val = tl.load(p_draft_ptr + b_i64 * num_draft + j)
                if has_draft_probs:
                    dt_ok = (dt >= 0) & (dt < vocab_size)
                    safe_dt = tl.where(dt_ok, dt, 0)
                    q_raw = tl.load(
                        draft_probs_ptr + b_i64 * stride_dp_b + j * stride_dp_k + safe_dt,
                        mask=dt_ok,
                        other=0.0,
                    ).to(tl.float32)
                    q_val = tl.maximum(q_raw, 0.0)
                else:
                    q_val = tl.cast(1.0, tl.float32)
                _, u_acc = _philox_uniform_lanes(seed, pos + j)
                ok = (u_acc * q_val) < p_val
            if ok:
                tl.store(out_row_ptr + j, dt)
            else:
                accepted = j
                rejected = True

    for j in range(accepted + 1, k_plus_1):
        tl.store(out_row_ptr + j, tl.cast(-1, tl.int64))
    tl.store(num_accepted_ptr + b_i64, accepted.to(tl.int32))

    s_star = step_base + accepted
    if not need_stochastic:
        emitted = tl.load(argmax_ptr + s_star).to(tl.int64)
        tl.store(out_row_ptr + accepted, emitted)
        tl.store(next_token_ptr + b_i64, emitted)
    else:
        if temp <= 0.0:
            emitted = tl.load(argmax_ptr + s_star).to(tl.int64)
            tl.store(out_row_ptr + accepted, emitted)
            tl.store(next_token_ptr + b_i64, emitted)
            tl.store(sample_done_ptr + b_i64, tl.cast(1, tl.int32))
            return

        res_flag = tl.load(resolved_ptr + s_star)
        if res_flag == 0:
            tl.store(sample_done_ptr + b_i64, tl.cast(0, tl.int32))
            return
        if res_flag == 2:
            tl.store(out_row_ptr + accepted, tl.cast(0, tl.int64))
            tl.store(next_token_ptr + b_i64, tl.cast(0, tl.int64))
            tl.store(sample_done_ptr + b_i64, tl.cast(1, tl.int32))
            return
        if res_flag == 3:
            emitted = tl.load(argmax_ptr + s_star).to(tl.int64)
            tl.store(out_row_ptr + accepted, emitted)
            tl.store(next_token_ptr + b_i64, emitted)
            tl.store(sample_done_ptr + b_i64, tl.cast(1, tl.int32))
            return

        offs_k = tl.arange(0, fast_k)
        ids_64 = tl.load(top_ids_ptr + s_star * fast_k + offs_k)
        p_64 = tl.load(top_probs_ptr + s_star * fast_k + offs_k)
        u_samp, _u_acc = _philox_uniform_lanes(seed, pos + accepted)

        if accepted == seq_len:
            w_64 = p_64
        else:
            if has_draft_probs:
                active_k = p_64 > 0.0
                safe_ids = tl.where(active_k, ids_64.to(tl.int64), 0)
                q_64 = tl.load(
                    draft_probs_ptr + b_i64 * stride_dp_b + accepted * stride_dp_k + safe_ids,
                    mask=active_k,
                    other=0.0,
                ).to(tl.float32)
                w_res = tl.maximum(p_64 - tl.maximum(q_64, 0.0), 0.0)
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
    fb_base = s_star * 3

    g_max = tl.load(gmax_ptr + s_star)
    top1_id = tl.load(argmax_ptr + s_star)
    tau_k_u = tl.load(fb_i64_ptr + fb_base + 0)
    tie_quota_k = tl.load(fb_i64_ptr + fb_base + 1)
    tau_p_u = tl.load(fb_i64_ptr + fb_base + 2)
    mass_gt_p = tl.load(fb_f32_ptr + fb_base + 0)
    p_tau_p = tl.load(fb_f32_ptr + fb_base + 1)
    surv_sum = tl.load(fb_f32_ptr + fb_base + 2)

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
    inv_surv = (1.0 / surv_sum) if surv_sum > 0.0 else tl.cast(0.0, tl.float32)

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
        is_verify=True,
        has_draft_probs=has_draft_probs,
        has_bitmask=has_bitmask,
        penalty_state_mode=penalty_state_mode,
        block_v=block_v,
    )

    out_row_ptr = out_tokens_ptr + b_i64 * k_plus_1
    tl.store(out_row_ptr + accepted, chosen_id)
    tl.store(next_token_ptr + b_i64, chosen_id)
