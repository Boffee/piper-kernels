"""Fallback kernel and GPU launcher for stateless ``top_k_top_p_sample``."""

# Triton JIT kernels use constexpr/layout patterns not modeled by static type stubs.
# ruff: noqa: PLR0915
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false
# pyright: reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false
# pyright: reportOperatorIssue=false, reportReturnType=false

from __future__ import annotations

import torch
import triton
import triton.language as tl

from piper_kernels._triton.runtime import device_context

from ..validation import ValidatedSamplingControls
from .common import (
    _load_ctrl_f32,
    _load_ctrl_i64,
    _load_fallback_weight_tile,
    _philox_uniform_lanes,
    _resolve_step_context,
    _stage3_find_exact_thresholds,
)
from .pipeline import prepare_controls, prepare_penalty_state, run_vocab_pipeline


@triton.jit
def _sample_stage5_fallback_kernel(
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
    temp_default,
    topk_default,
    topp_default,
    minp_default,
    pres_default,
    freq_default,
    rep_default,
    seed_default,
    pos_default,
    is_ragged: tl.constexpr,
    has_bitmask: tl.constexpr,
    penalty_state_mode: tl.constexpr,
    has_state_indices: tl.constexpr,
    temp_mode: tl.constexpr,
    topk_mode: tl.constexpr,
    topp_mode: tl.constexpr,
    minp_mode: tl.constexpr,
    pres_mode: tl.constexpr,
    freq_mode: tl.constexpr,
    rep_mode: tl.constexpr,
    seed_mode: tl.constexpr,
    pos_mode: tl.constexpr,
    block_v: tl.constexpr,
):
    """Guarded Stage 5: exact binary-search threshold & CDF sample for unresolved rows."""
    row = tl.program_id(0)
    row_i64 = row.to(tl.int64)
    if tl.load(resolved_ptr + row_i64) != 0:
        return

    g_max = tl.load(gmax_ptr + row_i64)
    g_sum = tl.load(gsum_ptr + row_i64)
    top1_id = tl.load(argmax_ptr + row_i64)
    top_k = _load_ctrl_i64(topk_ptr, row, topk_default, topk_mode)
    top_p = _load_ctrl_f32(topp_ptr, row, topp_default, topp_mode)
    min_p = _load_ctrl_f32(minp_ptr, row, minp_default, minp_mode)

    (
        logits_row_ptr,
        bitmask_row_ptr,
        state_row_ptr,
        draft_row_ptr,
        slot_active,
        eff_t,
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
        temp_default,
        pres_default,
        freq_default,
        rep_default,
        is_verify=False,
        is_ragged=is_ragged,
        has_bitmask=has_bitmask,
        penalty_state_mode=penalty_state_mode,
        has_state_indices=has_state_indices,
        temp_mode=temp_mode,
        pres_mode=pres_mode,
        freq_mode=freq_mode,
        rep_mode=rep_mode,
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
        slot_active,
        0,
        pres_pen,
        freq_pen,
        rep_pen,
        eff_t,
        has_bitmask=has_bitmask,
        penalty_state_mode=penalty_state_mode,
        has_intra_round=False,
        block_v=block_v,
    )

    total_w = tl.cast(0.0, tl.float32)
    last_id = top1_id
    last_w = tl.cast(0.0, tl.float32)
    eq_k_seen = tl.cast(0, tl.int64)
    eq_p_seen = tl.cast(0, tl.int64)
    for v0 in range(0, vocab_size, block_v):
        offs = v0 + tl.arange(0, block_v)
        valid = offs < vocab_size
        keep, w_tile, eq_k_seen, eq_p_seen = _load_fallback_weight_tile(
            logits_row_ptr,
            bitmask_row_ptr,
            state_row_ptr,
            draft_row_ptr,
            offs,
            valid,
            slot_active,
            0,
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
            has_bitmask=has_bitmask,
            penalty_state_mode=penalty_state_mode,
            has_intra_round=False,
        )
        tile_w_sum = tl.sum(w_tile, axis=0)
        if tile_w_sum > 0.0:
            total_w += tile_w_sum
            tile_last = tl.max(tl.where(keep & (w_tile > 0.0), offs, -1), axis=0)
            if tile_last >= 0:
                last_id = tile_last
                last_w = tl.sum(tl.where(offs == tile_last, w_tile, 0.0), axis=0)

    if total_w <= 0.0:
        tl.store(out_ids_ptr + row_i64, top1_id.to(tl.int64))
        tl.store(out_probs_ptr + row_i64, tl.cast(1.0, tl.float32))
        return

    seed = _load_ctrl_i64(seed_ptr, row, seed_default, seed_mode)
    pos = _load_ctrl_i64(pos_ptr, row, pos_default, pos_mode)
    u_samp, _u_acc = _philox_uniform_lanes(seed, pos)
    target = u_samp * total_w

    cdf_before = tl.cast(0.0, tl.float32)
    chosen_id = last_id
    chosen_w = last_w
    found = False
    eq_k_seen = tl.cast(0, tl.int64)
    eq_p_seen = tl.cast(0, tl.int64)
    for v0 in range(0, vocab_size, block_v):
        if not found:
            offs = v0 + tl.arange(0, block_v)
            valid = offs < vocab_size
            _keep_b, w_tile, eq_k_seen, eq_p_seen = _load_fallback_weight_tile(
                logits_row_ptr,
                bitmask_row_ptr,
                state_row_ptr,
                draft_row_ptr,
                offs,
                valid,
                slot_active,
                0,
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
                has_bitmask=has_bitmask,
                penalty_state_mode=penalty_state_mode,
                has_intra_round=False,
            )
            tile_sum = tl.sum(w_tile, axis=0)
            if cdf_before + tile_sum > target:
                tile_cdf = cdf_before + tl.cumsum(w_tile, axis=0)
                hit = (w_tile > 0.0) & (tile_cdf > target)
                first_id = tl.min(tl.where(hit, offs, vocab_size), axis=0)
                if first_id < vocab_size:
                    chosen_id = first_id
                    chosen_w = tl.sum(tl.where(offs == first_id, w_tile, 0.0), axis=0)
                    found = True
            cdf_before += tile_sum

    tl.store(out_ids_ptr + row_i64, chosen_id.to(tl.int64))
    tl.store(out_probs_ptr + row_i64, chosen_w / total_w)


def launch_top_k_top_p_sample(
    logits: torch.Tensor,
    controls: ValidatedSamplingControls,
    *,
    seen_mask: torch.Tensor | None,
    token_counts: torch.Tensor | None,
    state_indices: torch.Tensor | None,
    token_bitmask: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch shared histogram-pruned pipeline + guarded exact fallback for sampling."""
    leading = tuple(logits.shape[:-1])
    vocab_size = logits.shape[-1]
    device = logits.device
    flat_logits = logits.reshape(-1, vocab_size)
    if flat_logits.stride(-1) != 1:
        flat_logits = flat_logits.contiguous()
    num_rows = flat_logits.shape[0]
    if num_rows == 0:
        return (
            torch.empty(leading, device=device, dtype=torch.int64),
            torch.empty(leading, device=device, dtype=torch.float32),
        )

    flat_bitmask: torch.Tensor | None = None
    stride_bm_b = 0
    if token_bitmask is not None:
        flat_bitmask = token_bitmask.reshape(num_rows, -1)
        if flat_bitmask.stride(-1) != 1:
            flat_bitmask = flat_bitmask.contiguous()
        stride_bm_b = flat_bitmask.stride(0)

    state_t, state_mode, stride_state_row, idx_t, has_idx = prepare_penalty_state(
        seen_mask, token_counts, state_indices
    )
    ctrl = prepare_controls(controls)

    with device_context(device):
        pipe = run_vocab_pipeline(
            logits=flat_logits,
            total_rows=num_rows,
            batch_size=num_rows,
            num_draft=0,
            vocab_size=vocab_size,
            stride_tl_b=flat_logits.stride(0),
            stride_tl_k=0,
            controls=controls,
            ctrl=ctrl,
            draft_tokens=None,
            stride_dt_b=0,
            valid_len=None,
            logit_offsets=None,
            bitmask=flat_bitmask,
            stride_bm_b=stride_bm_b,
            stride_bm_k=0,
            state_t=state_t,
            state_mode=state_mode,
            stride_state_row=stride_state_row,
            idx_t=idx_t,
            has_idx=has_idx,
            is_verify=False,
        )
        assert pipe.out_ids is not None
        assert pipe.out_probs is not None
        if ctrl.need_stochastic:
            _sample_stage5_fallback_kernel[(num_rows,)](
                topk_ptr=ctrl.topk_t,
                topp_ptr=ctrl.topp_t,
                minp_ptr=ctrl.minp_t,
                seed_ptr=ctrl.seed_t,
                pos_ptr=ctrl.pos_t,
                gmax_ptr=pipe.gmax_buf,
                gsum_ptr=pipe.gsum_buf,
                argmax_ptr=pipe.argmax_buf,
                resolved_ptr=pipe.resolved_buf,
                out_ids_ptr=pipe.out_ids,
                out_probs_ptr=pipe.out_probs,
                topk_default=controls.top_k,
                topp_default=controls.top_p,
                minp_default=controls.min_p,
                seed_default=controls.seed,
                pos_default=controls.pos,
                topk_mode=ctrl.topk_mode,
                topp_mode=ctrl.topp_mode,
                minp_mode=ctrl.minp_mode,
                seed_mode=ctrl.seed_mode,
                pos_mode=ctrl.pos_mode,
                block_v=pipe.sched.fallback_block_v,
                num_warps=pipe.sched.fallback_warps,
                **pipe.step_kwargs,
            )

    return pipe.out_ids.reshape(leading), pipe.out_probs.reshape(leading)


__all__ = ["launch_top_k_top_p_sample"]
