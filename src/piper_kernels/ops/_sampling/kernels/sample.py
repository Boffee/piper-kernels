"""Fallback Triton JIT kernel for stateless ``top_k_top_p_sample``."""

# Triton JIT kernels use constexpr/layout patterns not modeled by static type stubs.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false
# pyright: reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false
# pyright: reportOperatorIssue=false, reportReturnType=false

from __future__ import annotations

import triton
import triton.language as tl

from ._fallback import _find_exact_thresholds, _stream_fallback_cdf_sample
from ._primitives import (
    _load_ctrl_f32,
    _load_ctrl_i64,
    _philox_uniform_lanes,
    _resolve_step_context,
)


@triton.jit
def sampling_sample_fallback_kernel(
    logits_ptr,
    draft_tokens_ptr,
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
    seed_ptr,
    pos_ptr,
    gmax_ptr,
    gsum_ptr,
    fb_bounds_ptr,
    argmax_ptr,
    resolved_ptr,
    out_ids_ptr,
    out_probs_ptr,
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
    seed_default,
    pos_default,
    logit_scale,
    logit_softcap,
    is_ragged: tl.constexpr,
    has_bitmask: tl.constexpr,
    penalty_state_mode: tl.constexpr,
    has_state_indices: tl.constexpr,
    accelerator_backend: tl.constexpr,
    block_v: tl.constexpr,
    radix_bins: tl.constexpr,
):
    """Guarded fallback: exact radix/4-way thresholds & streaming CDF sample for unresolved rows."""
    row = tl.program_id(0)
    row_i64 = row.to(tl.int64)
    if tl.load(resolved_ptr + row_i64) != 0:
        return

    g_max = tl.load(gmax_ptr + row_i64)
    g_sum = tl.load(gsum_ptr + row_i64)
    top1_id = tl.load(argmax_ptr + row_i64)
    top_k = _load_ctrl_i64(topk_ptr, row, ctrl_row_mask, 1, topk_default)
    top_p = _load_ctrl_f32(topp_ptr, row, ctrl_row_mask, 2, topp_default)
    min_p = _load_ctrl_f32(minp_ptr, row, ctrl_row_mask, 3, minp_default)
    seed = _load_ctrl_i64(seed_ptr, row, ctrl_row_mask, 7, seed_default)
    pos = _load_ctrl_i64(pos_ptr, row, ctrl_row_mask, 8, pos_default)
    u_samp, _u_acc = _philox_uniform_lanes(seed, pos)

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
        row,
        tl.cast(0, tl.int64),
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
        is_verify=False,
        is_ragged=is_ragged,
        has_bitmask=has_bitmask,
        penalty_state_mode=penalty_state_mode,
        has_state_indices=has_state_indices,
    )

    fb_b_base = row_i64 * 2
    fb_lo_seed = tl.load(fb_bounds_ptr + fb_b_base + 0)
    fb_hi_seed = tl.load(fb_bounds_ptr + fb_b_base + 1)

    tau_k_u, tie_quota_k, _sum_exp_k, tau_p_u, mass_gt_p, p_tau_p = _find_exact_thresholds(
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
        0,
        pres_pen,
        freq_pen,
        rep_pen,
        inv_t,
        logit_scale,
        logit_softcap,
        has_bitmask=has_bitmask,
        penalty_state_mode=penalty_state_mode,
        has_intra_round=False,
        accelerator_backend=accelerator_backend,
        block_v=block_v,
        radix_bins=radix_bins,
    )

    chosen_id, chosen_prob = _stream_fallback_cdf_sample(
        logits_row_ptr,
        bitmask_row_ptr,
        state_row_ptr,
        draft_row_ptr,
        logits_row_ptr,
        vocab_size,
        slot_active,
        0,
        tl.cast(-1, tl.int32),
        True,
        pres_pen,
        freq_pen,
        rep_pen,
        inv_t,
        logit_scale,
        logit_softcap,
        tl.cast(1.0, tl.float32),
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
        tl.cast(1.0, tl.float32),
        is_verify=False,
        has_draft_probs=False,
        has_bitmask=has_bitmask,
        penalty_state_mode=penalty_state_mode,
        accelerator_backend=accelerator_backend,
        block_v=block_v,
    )
    tl.store(out_ids_ptr + row_i64, chosen_id)
    tl.store(out_probs_ptr + row_i64, chosen_prob)
