"""Shared host orchestration, scratch allocation, and kernel launches for sampling ops."""

# Triton JITFunction grid launches pass constexprs and compiler kwargs dynamically.
# pyright: reportArgumentType=false, reportCallIssue=false

from __future__ import annotations

from dataclasses import dataclass

import torch

from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.runtime import device_context, supports_device
from piper_kernels._triton.targets import AcceleratorTarget, device_multiprocessor_count

from . import kernels
from ._amd.backend import BACKEND as _AMD_VENDOR
from ._nvidia.backend import BACKEND as _NVIDIA_VENDOR
from .contracts import (
    COMPACT_CAP,
    FAST_TOP_K,
    HIST_BIN_SCALE,
    HIST_BINS,
    MAX_VOCAB_CHUNKS,
    RADIX_BINS,
    REDUCE_CHUNK_TILE,
    SamplingBackend,
    SamplingInputs,
    SamplingPlan,
)
from .validation import SamplingControls


def _require_sampling_target(device: torch.device, *, operator: str) -> AcceleratorTarget:
    target = AcceleratorTarget.from_device(device)
    if not (target.is_supported and supports_device(device)):
        raise ValueError(f"{operator} requires a supported CUDA or ROCm GPU, got {device}")
    return target


def select_sampling_plan(
    target: AcceleratorTarget,
    inputs: SamplingInputs,
    *,
    num_multiprocessors: int = 0,
    backend: SamplingBackend | None = None,
) -> SamplingPlan:
    """Resolve the vendor sampling schedule for ``target`` and ``inputs``."""
    if backend is not None:
        return backend.plan(target, inputs, num_multiprocessors=num_multiprocessors)
    if target.is_nvidia_cuda:
        return _NVIDIA_VENDOR.plan(target, inputs, num_multiprocessors=num_multiprocessors)
    if target.is_amd_hip:
        return _AMD_VENDOR.plan(target, inputs, num_multiprocessors=num_multiprocessors)
    raise ValueError(f"sampling has no native backend for {target}")


def _control_meta(tensor: torch.Tensor | None) -> tuple[torch.Tensor | None, int]:
    """Return ``(flat_tensor, is_per_row)`` with ``0`` for None/broadcast and ``1`` per-row."""
    if tensor is None:
        return None, 0
    flat = tensor.reshape(-1)
    if not flat.is_contiguous():
        flat = flat.contiguous()
    return flat, (0 if flat.numel() == 1 else 1)


def _ensure_last_contiguous(tensor: torch.Tensor) -> torch.Tensor:
    return tensor if tensor.stride(-1) == 1 else tensor.contiguous()


def prepare_controls(
    controls: SamplingControls,
) -> tuple[tuple[torch.Tensor | None, ...], int]:
    """Flatten optional GPU control tensors and pack the 9-bit ``ctrl_row_mask``."""
    meta = [_control_meta(t) for t in controls.tensors]
    ctrl_row_mask = 0
    for bit, (_, per_row) in enumerate(meta):
        ctrl_row_mask |= per_row << bit
    return tuple(t for t, _ in meta), ctrl_row_mask


def prepare_penalty_state(
    seen_mask: torch.Tensor | None,
    token_counts: torch.Tensor | None,
    state_indices: torch.Tensor | None,
) -> tuple[torch.Tensor | None, int, int, torch.Tensor | None, bool]:
    """Return ``(state_tensor, mode, stride_row, flat_state_indices, has_indices)``."""
    if seen_mask is not None:
        state_t = _ensure_last_contiguous(seen_mask)
        mode = 1 if state_t.dtype is torch.bool else 2
        stride_row = state_t.stride(0)
    elif token_counts is not None:
        state_t = _ensure_last_contiguous(token_counts)
        mode = 3
        stride_row = state_t.stride(0)
    else:
        return None, 0, 0, None, False
    if state_indices is not None:
        idx_t = state_indices.reshape(-1)
        if not idx_t.is_contiguous():
            idx_t = idx_t.contiguous()
        return state_t, mode, stride_row, idx_t, True
    return state_t, mode, stride_row, None, False


@dataclass(frozen=True, slots=True)
class _VocabStepInputs:
    """Shared tensor, stride, and penalty-state operands for the 2-pass vocab pipeline."""

    logits: torch.Tensor
    total_rows: int
    batch_size: int
    vocab_size: int
    stride_tl_b: int
    bitmask: torch.Tensor | None = None
    stride_bm_b: int = 0
    state_t: torch.Tensor | None = None
    state_mode: int = 0
    stride_state_row: int = 0
    idx_t: torch.Tensor | None = None
    has_idx: bool = False
    num_draft: int = 0
    stride_tl_k: int = 0
    draft_tokens: torch.Tensor | None = None
    stride_dt_b: int = 0
    draft_probs: torch.Tensor | None = None
    draft_prob_indices: torch.Tensor | None = None
    valid_len: torch.Tensor | None = None
    logit_offsets: torch.Tensor | None = None
    stride_bm_k: int = 0
    is_verify: bool = False


@dataclass(frozen=True, slots=True)
class VocabPipelineResult:
    """Outputs and intermediate buffers produced by the shared 2-pass vocab pipeline."""

    plan: SamplingPlan
    argmax_buf: torch.Tensor | None
    gmax_buf: torch.Tensor | None
    gsum_buf: torch.Tensor | None
    fb_bounds_buf: torch.Tensor | None
    resolved_buf: torch.Tensor | None
    top_ids: torch.Tensor | None
    top_probs: torch.Tensor | None
    top_q: torch.Tensor | None
    p_draft: torch.Tensor | None
    q_draft: torch.Tensor | None
    out_ids: torch.Tensor | None
    out_probs: torch.Tensor | None
    step_kwargs: dict[str, object]
    draft_prob_kwargs: dict[str, object]


def _logit_transform_kwargs(
    logit_scale: float | None,
    logit_softcap: float | None,
) -> dict[str, object]:
    return {
        "logit_scale": None if (logit_scale is None or logit_scale == 1.0) else float(logit_scale),
        "logit_softcap": None if logit_softcap is None else float(logit_softcap),
    }


def _build_draft_prob_kwargs(
    dp_t: torch.Tensor | None,
    dpi_t: torch.Tensor | None,
) -> dict[str, object]:
    if dp_t is None:
        return {
            "draft_probs_ptr": None,
            "draft_prob_indices_ptr": None,
            "num_cand": 0,
            "stride_dp_b": 0,
            "stride_dp_k": 0,
            "stride_dpi_b": 0,
            "stride_dpi_k": 0,
            "draft_probs_mode": 0,
        }
    is_sparse = dpi_t is not None
    return {
        "draft_probs_ptr": dp_t,
        "draft_prob_indices_ptr": dpi_t,
        "num_cand": dpi_t.shape[2] if is_sparse else 0,
        "stride_dp_b": dp_t.stride(0),
        "stride_dp_k": dp_t.stride(1),
        "stride_dpi_b": dpi_t.stride(0) if is_sparse else 0,
        "stride_dpi_k": dpi_t.stride(1) if is_sparse else 0,
        "draft_probs_mode": 2 if is_sparse else 1,
    }


def _build_step_kwargs(
    step: _VocabStepInputs,
    controls: SamplingControls,
    ctrl_tensors: tuple[torch.Tensor | None, ...],
    ctrl_row_mask: int,
) -> dict[str, object]:
    temp_t, _topk_t, _topp_t, _minp_t, pres_t, freq_t, rep_t, _seed_t, _pos_t = ctrl_tensors
    return {
        "logits_ptr": step.logits,
        "draft_tokens_ptr": step.draft_tokens,
        "logit_offsets_ptr": step.logit_offsets,
        "bitmask_ptr": step.bitmask,
        "state_ptr": step.state_t,
        "state_indices_ptr": step.idx_t,
        "temp_ptr": temp_t,
        "pres_ptr": pres_t,
        "freq_ptr": freq_t,
        "rep_ptr": rep_t,
        "vocab_size": step.vocab_size,
        "stride_tl_b": step.stride_tl_b,
        "stride_tl_k": step.stride_tl_k,
        "stride_dt_b": step.stride_dt_b,
        "stride_bm_b": step.stride_bm_b,
        "stride_bm_k": step.stride_bm_k,
        "stride_state_row": step.stride_state_row,
        "ctrl_row_mask": ctrl_row_mask,
        "temp_default": controls.temperature,
        "pres_default": controls.presence_penalty,
        "freq_default": controls.frequency_penalty,
        "rep_default": controls.repetition_penalty,
        "is_ragged": step.logit_offsets is not None,
        "has_bitmask": step.bitmask is not None,
        "penalty_state_mode": step.state_mode,
        "has_state_indices": step.has_idx,
        **_logit_transform_kwargs(controls.logit_scale, controls.logit_softcap),
    }


def run_vocab_pipeline(
    step: _VocabStepInputs,
    controls: SamplingControls,
    ctrl_tensors: tuple[torch.Tensor | None, ...],
    ctrl_row_mask: int,
    *,
    plan: SamplingPlan,
) -> VocabPipelineResult:
    """Allocate shared scratch buffers and launch the 2-pass vocab pipeline."""
    device = step.logits.device
    rows = step.total_rows
    need_stoch = controls.need_stochastic
    need_sum_exp = need_stoch or not step.is_verify
    has_draft_probs = need_stoch and step.is_verify and (step.draft_probs is not None)
    temp_t, topk_t, topp_t, minp_t, _pres_t, _freq_t, _rep_t, seed_t, pos_t = ctrl_tensors

    chunk_max = torch.empty((rows, plan.num_chunks), device=device, dtype=torch.float32)
    chunk_sum = (
        torch.empty((rows, plan.num_chunks), device=device, dtype=torch.float32)
        if need_sum_exp
        else None
    )
    chunk_arg = torch.empty((rows, plan.num_chunks), device=device, dtype=torch.int64)
    argmax_buf = (
        torch.empty((rows,), device=device, dtype=torch.int32)
        if (step.is_verify or need_stoch)
        else None
    )
    out_ids = None if step.is_verify else torch.empty((rows,), device=device, dtype=torch.int64)
    out_probs = None if step.is_verify else torch.empty((rows,), device=device, dtype=torch.float32)

    if need_stoch:
        chunk_anchor = torch.empty((rows, plan.num_chunks), device=device, dtype=torch.float32)
        chunk_hist = torch.empty(
            (rows, plan.num_chunks, HIST_BINS), device=device, dtype=torch.int32
        )
        gmax_buf = torch.empty((rows,), device=device, dtype=torch.float32)
        gsum_buf = torch.empty((rows,), device=device, dtype=torch.float32)
        cnt_buf = torch.empty((rows,), device=device, dtype=torch.int32)
        tau_buf = torch.empty((rows,), device=device, dtype=torch.float32)
        fb_bounds_buf = torch.empty((rows, 2), device=device, dtype=torch.int64)
        cand_keys = torch.empty((rows, COMPACT_CAP), device=device, dtype=torch.int64)
        resolved_buf = torch.empty((rows,), device=device, dtype=torch.int32)
        top_ids = (
            torch.empty((rows, FAST_TOP_K), device=device, dtype=torch.int32)
            if step.is_verify
            else None
        )
        top_probs = (
            torch.empty((rows, FAST_TOP_K), device=device, dtype=torch.float32)
            if step.is_verify
            else None
        )
        top_q = (
            torch.empty((rows, FAST_TOP_K), device=device, dtype=torch.float32)
            if has_draft_probs
            else None
        )
        p_draft = (
            torch.empty((step.batch_size, step.num_draft), device=device, dtype=torch.float32)
            if step.is_verify
            else None
        )
        q_draft = (
            torch.empty((step.batch_size, step.num_draft), device=device, dtype=torch.float32)
            if has_draft_probs
            else None
        )
    else:
        chunk_anchor = chunk_hist = None
        gmax_buf = gsum_buf = cnt_buf = tau_buf = fb_bounds_buf = None
        cand_keys = resolved_buf = top_ids = top_probs = top_q = p_draft = q_draft = None

    step_kwargs = _build_step_kwargs(step, controls, ctrl_tensors, ctrl_row_mask)
    dp_kwargs = _build_draft_prob_kwargs(
        step.draft_probs if has_draft_probs else None,
        step.draft_prob_indices if has_draft_probs else None,
    )
    has_valid_len = step.valid_len is not None
    fence_opts = lds_only_fence_options(device)

    with device_context(device):
        kernels.sampling_vocab_stats_kernel[(rows, plan.num_chunks)](
            valid_len_ptr=step.valid_len,
            chunk_max_ptr=chunk_max,
            chunk_sum_ptr=chunk_sum,
            chunk_arg_ptr=chunk_arg,
            chunk_anchor_ptr=chunk_anchor,
            chunk_hist_ptr=chunk_hist,
            num_draft=step.num_draft,
            num_chunks=plan.num_chunks,
            is_verify=step.is_verify,
            has_valid_len=has_valid_len,
            need_sum_exp=need_sum_exp,
            need_hist=need_stoch,
            block_v=plan.stats_block_v,
            hist_bins=HIST_BINS,
            bin_scale=HIST_BIN_SCALE,
            num_warps=plan.stats_warps,
            **fence_opts,
            **step_kwargs,
        )
        kernels.sampling_vocab_reduce_kernel[(rows,)](
            chunk_max_ptr=chunk_max,
            chunk_sum_ptr=chunk_sum,
            chunk_arg_ptr=chunk_arg,
            chunk_anchor_ptr=chunk_anchor,
            chunk_hist_ptr=chunk_hist,
            draft_tokens_ptr=step.draft_tokens,
            valid_len_ptr=step.valid_len,
            temp_ptr=temp_t,
            topk_ptr=topk_t,
            topp_ptr=topp_t,
            minp_ptr=minp_t,
            out_ids_ptr=out_ids,
            out_probs_ptr=out_probs,
            argmax_ptr=argmax_buf,
            p_draft_ptr=p_draft,
            q_draft_ptr=q_draft,
            top_q_ptr=top_q,
            gmax_ptr=gmax_buf,
            gsum_ptr=gsum_buf,
            cnt_ptr=cnt_buf,
            tau_ptr=tau_buf,
            fb_bounds_ptr=fb_bounds_buf,
            resolved_ptr=resolved_buf,
            num_draft=step.num_draft,
            vocab_size=step.vocab_size,
            num_chunks=plan.num_chunks,
            stride_dt_b=step.stride_dt_b,
            ctrl_row_mask=ctrl_row_mask,
            temp_default=controls.temperature,
            topk_default=controls.top_k,
            topp_default=controls.top_p,
            minp_default=controls.min_p,
            is_verify=step.is_verify,
            has_valid_len=has_valid_len,
            need_stochastic=need_stoch,
            need_sum_exp=need_sum_exp,
            fast_k=FAST_TOP_K,
            compact_cap=COMPACT_CAP,
            hist_bins=HIST_BINS,
            bin_scale=HIST_BIN_SCALE,
            max_chunks=MAX_VOCAB_CHUNKS,
            chunk_tile=REDUCE_CHUNK_TILE,
            num_warps=plan.reduce_warps,
            **fence_opts,
            **dp_kwargs,
        )

        if need_stoch:
            kernels.sampling_vocab_compact_kernel[(rows, plan.num_chunks)](
                tau_ptr=tau_buf,
                cnt_ptr=cnt_buf,
                cand_keys_ptr=cand_keys,
                num_draft=step.num_draft,
                num_chunks=plan.num_chunks,
                is_verify=step.is_verify,
                block_v=plan.compact_block_v,
                compact_cap=COMPACT_CAP,
                num_warps=plan.compact_warps,
                **fence_opts,
                **step_kwargs,
            )
            kernels.sampling_vocab_top64_kernel[(rows,)](
                cand_keys_ptr=cand_keys,
                cnt_ptr=cnt_buf,
                tau_ptr=tau_buf,
                draft_tokens_ptr=step.draft_tokens,
                valid_len_ptr=step.valid_len,
                topk_ptr=topk_t,
                topp_ptr=topp_t,
                minp_ptr=minp_t,
                seed_ptr=seed_t,
                pos_ptr=pos_t,
                gmax_ptr=gmax_buf,
                gsum_ptr=gsum_buf,
                out_ids_ptr=out_ids,
                out_probs_ptr=out_probs,
                top_ids_ptr=top_ids,
                top_probs_ptr=top_probs,
                top_q_ptr=top_q,
                p_draft_ptr=p_draft,
                resolved_ptr=resolved_buf,
                num_draft=step.num_draft,
                vocab_size=step.vocab_size,
                stride_dt_b=step.stride_dt_b,
                ctrl_row_mask=ctrl_row_mask,
                topk_default=controls.top_k,
                topp_default=controls.top_p,
                minp_default=controls.min_p,
                seed_default=controls.seed,
                pos_default=controls.pos,
                is_verify=step.is_verify,
                has_valid_len=has_valid_len,
                fast_k=FAST_TOP_K,
                compact_cap=COMPACT_CAP,
                num_warps=plan.reduce_warps,
                **fence_opts,
                **dp_kwargs,
            )

    return VocabPipelineResult(
        plan=plan,
        argmax_buf=argmax_buf,
        gmax_buf=gmax_buf,
        gsum_buf=gsum_buf,
        fb_bounds_buf=fb_bounds_buf,
        resolved_buf=resolved_buf,
        top_ids=top_ids,
        top_probs=top_probs,
        top_q=top_q,
        p_draft=p_draft,
        q_draft=q_draft,
        out_ids=out_ids,
        out_probs=out_probs,
        step_kwargs=step_kwargs,
        draft_prob_kwargs=dp_kwargs,
    )


def launch_top_k_top_p_sample(
    logits: torch.Tensor,
    controls: SamplingControls,
    *,
    seen_mask: torch.Tensor | None,
    token_counts: torch.Tensor | None,
    state_indices: torch.Tensor | None,
    token_bitmask: torch.Tensor | None,
    backend: SamplingBackend | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch shared 2-pass histogram-pruned pipeline + guarded exact fallback for sampling."""
    device = logits.device
    target = _require_sampling_target(device, operator="top_k_top_p_sample")
    leading = tuple(logits.shape[:-1])
    vocab_size = logits.shape[-1]
    flat_logits = _ensure_last_contiguous(logits.reshape(-1, vocab_size))
    num_rows = flat_logits.shape[0]
    if num_rows == 0:
        return (
            torch.empty(leading, device=device, dtype=torch.int64),
            torch.empty(leading, device=device, dtype=torch.float32),
        )

    flat_bitmask: torch.Tensor | None = None
    stride_bm_b = 0
    if token_bitmask is not None:
        flat_bitmask = _ensure_last_contiguous(token_bitmask.reshape(num_rows, -1))
        stride_bm_b = flat_bitmask.stride(0)

    state_t, state_mode, stride_state_row, idx_t, has_idx = prepare_penalty_state(
        seen_mask, token_counts, state_indices
    )
    ctrl_tensors, ctrl_row_mask = prepare_controls(controls)
    _temp_t, topk_t, topp_t, minp_t, _pres_t, _freq_t, _rep_t, seed_t, pos_t = ctrl_tensors
    plan = select_sampling_plan(
        target,
        SamplingInputs(num_rows=num_rows, vocab_size=vocab_size),
        num_multiprocessors=device_multiprocessor_count(device),
        backend=backend,
    )
    step = _VocabStepInputs(
        logits=flat_logits,
        total_rows=num_rows,
        batch_size=num_rows,
        vocab_size=vocab_size,
        stride_tl_b=flat_logits.stride(0),
        bitmask=flat_bitmask,
        stride_bm_b=stride_bm_b,
        state_t=state_t,
        state_mode=state_mode,
        stride_state_row=stride_state_row,
        idx_t=idx_t,
        has_idx=has_idx,
    )
    pipe = run_vocab_pipeline(step, controls, ctrl_tensors, ctrl_row_mask, plan=plan)
    assert pipe.out_ids is not None
    assert pipe.out_probs is not None
    if controls.need_stochastic:
        with device_context(device):
            kernels.sampling_sample_fallback_kernel[(num_rows,)](
                topk_ptr=topk_t,
                topp_ptr=topp_t,
                minp_ptr=minp_t,
                seed_ptr=seed_t,
                pos_ptr=pos_t,
                gmax_ptr=pipe.gmax_buf,
                gsum_ptr=pipe.gsum_buf,
                fb_bounds_ptr=pipe.fb_bounds_buf,
                argmax_ptr=pipe.argmax_buf,
                resolved_ptr=pipe.resolved_buf,
                out_ids_ptr=pipe.out_ids,
                out_probs_ptr=pipe.out_probs,
                topk_default=controls.top_k,
                topp_default=controls.top_p,
                minp_default=controls.min_p,
                seed_default=controls.seed,
                pos_default=controls.pos,
                block_v=plan.fallback_block_v,
                radix_bins=RADIX_BINS,
                num_warps=plan.fallback_warps,
                **lds_only_fence_options(target),
                **pipe.step_kwargs,
            )

    return pipe.out_ids.reshape(leading), pipe.out_probs.reshape(leading)


def launch_vocab_topk(
    logits: torch.Tensor,
    k: int,
    *,
    logit_scale: float | None = None,
    logit_softcap: float | None = None,
    backend: SamplingBackend | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch 1-pass argmax (``k == 1``) or 2-pass histogram-pruned fast path (``2 <= k <= 64``)."""
    device = logits.device
    target = _require_sampling_target(device, operator="vocab_topk")
    leading = tuple(logits.shape[:-1])
    vocab_size = logits.shape[-1]
    out_vals = torch.empty((*leading, k), device=device, dtype=logits.dtype)
    out_ids = torch.empty((*leading, k), device=device, dtype=torch.int64)
    flat_logits = _ensure_last_contiguous(logits.reshape(-1, vocab_size))
    num_rows = flat_logits.shape[0]
    if num_rows == 0:
        return out_vals, out_ids

    flat_vals = out_vals.reshape(num_rows, k)
    flat_ids = out_ids.reshape(num_rows, k)
    stride_logits_row = flat_logits.stride(0)
    plan = select_sampling_plan(
        target,
        SamplingInputs(num_rows=num_rows, vocab_size=vocab_size),
        num_multiprocessors=device_multiprocessor_count(device),
        backend=backend,
    )
    transform_kwargs = _logit_transform_kwargs(logit_scale, logit_softcap)

    chunk_max = torch.empty((num_rows, plan.num_chunks), device=device, dtype=torch.float32)
    chunk_arg = torch.empty((num_rows, plan.num_chunks), device=device, dtype=torch.int64)
    is_k1 = k == 1
    if is_k1:
        chunk_anchor = chunk_hist = None
        cnt_buf = tau_buf = fb_bounds_buf = cand_keys = resolved_buf = None
    else:
        chunk_anchor = torch.empty((num_rows, plan.num_chunks), device=device, dtype=torch.float32)
        chunk_hist = torch.empty(
            (num_rows, plan.num_chunks, HIST_BINS), device=device, dtype=torch.int32
        )
        cnt_buf = torch.empty((num_rows,), device=device, dtype=torch.int32)
        tau_buf = torch.empty((num_rows,), device=device, dtype=torch.float32)
        fb_bounds_buf = torch.empty((num_rows, 2), device=device, dtype=torch.int64)
        cand_keys = torch.empty((num_rows, COMPACT_CAP), device=device, dtype=torch.int64)
        resolved_buf = torch.empty((num_rows,), device=device, dtype=torch.int32)

    fence_opts = lds_only_fence_options(target)
    with device_context(device):
        kernels.sampling_topk_stats_kernel[(num_rows, plan.num_chunks)](
            flat_logits,
            chunk_max,
            chunk_arg,
            chunk_anchor,
            chunk_hist,
            vocab_size,
            plan.num_chunks,
            stride_logits_row,
            need_hist=not is_k1,
            block_v=plan.stats_block_v,
            hist_bins=HIST_BINS,
            bin_scale=HIST_BIN_SCALE,
            num_warps=plan.stats_warps,
            **fence_opts,
            **transform_kwargs,
        )
        kernels.sampling_topk_reduce_kernel[(num_rows,)](
            chunk_max,
            chunk_arg,
            chunk_anchor,
            chunk_hist,
            flat_vals,
            flat_ids,
            cnt_buf,
            tau_buf,
            fb_bounds_buf,
            resolved_buf,
            k,
            plan.num_chunks,
            is_k1=is_k1,
            fast_k=FAST_TOP_K,
            compact_cap=COMPACT_CAP,
            hist_bins=HIST_BINS,
            bin_scale=HIST_BIN_SCALE,
            max_chunks=MAX_VOCAB_CHUNKS,
            chunk_tile=REDUCE_CHUNK_TILE,
            num_warps=plan.reduce_warps,
            **fence_opts,
        )
        if not is_k1:
            kernels.sampling_topk_compact_kernel[(num_rows, plan.num_chunks)](
                flat_logits,
                tau_buf,
                cnt_buf,
                cand_keys,
                vocab_size,
                plan.num_chunks,
                stride_logits_row,
                block_v=plan.compact_block_v,
                compact_cap=COMPACT_CAP,
                num_warps=plan.compact_warps,
                **fence_opts,
                **transform_kwargs,
            )
            kernels.sampling_topk_top64_kernel[(num_rows,)](
                cand_keys,
                cnt_buf,
                tau_buf,
                flat_vals,
                flat_ids,
                resolved_buf,
                k,
                fast_k=FAST_TOP_K,
                compact_cap=COMPACT_CAP,
                num_warps=plan.reduce_warps,
                **fence_opts,
            )
            kernels.sampling_topk_fallback_kernel[(num_rows,)](
                flat_logits,
                fb_bounds_buf,
                resolved_buf,
                flat_vals,
                flat_ids,
                vocab_size,
                k,
                stride_logits_row,
                fast_k=FAST_TOP_K,
                block_v=plan.fallback_block_v,
                radix_bins=RADIX_BINS,
                num_warps=plan.fallback_warps,
                **fence_opts,
                **transform_kwargs,
            )
    return out_vals, out_ids


def launch_speculative_verify(  # noqa: PLR0913 - validated verify operand surface
    target_logits: torch.Tensor,
    draft_tokens: torch.Tensor,
    draft_probs: torch.Tensor | None,
    controls: SamplingControls,
    *,
    draft_prob_indices: torch.Tensor | None = None,
    valid_len: torch.Tensor | None,
    logit_offsets: torch.Tensor | None,
    seen_mask: torch.Tensor | None,
    token_counts: torch.Tensor | None,
    state_indices: torch.Tensor | None,
    token_bitmask: torch.Tensor | None,
    block_verification: bool = False,
    backend: SamplingBackend | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Launch shared 2-pass histogram-pruned pipeline + verify acceptance & residual sample."""
    device = target_logits.device
    target = _require_sampling_target(device, operator="speculative_verify")
    batch_size, num_draft = draft_tokens.shape
    vocab_size = target_logits.shape[-1]
    k_plus_1 = num_draft + 1
    out_tokens = torch.empty((batch_size, k_plus_1), device=device, dtype=torch.int64)
    num_accepted = torch.empty((batch_size,), device=device, dtype=torch.int32)
    next_token = torch.empty((batch_size,), device=device, dtype=torch.int64)
    if batch_size == 0:
        return out_tokens, num_accepted, next_token

    need_stoch = controls.need_stochastic
    tl_t = _ensure_last_contiguous(target_logits)
    dt_t = _ensure_last_contiguous(draft_tokens)
    dp_t = None if (not need_stoch or draft_probs is None) else _ensure_last_contiguous(draft_probs)
    dpi_t = (
        None
        if (not need_stoch or draft_prob_indices is None)
        else _ensure_last_contiguous(draft_prob_indices)
    )
    vl_t = None if valid_len is None else valid_len.contiguous()
    lo_t = None if logit_offsets is None else logit_offsets.contiguous()
    bm_t = None if token_bitmask is None else _ensure_last_contiguous(token_bitmask)

    is_ragged = lo_t is not None
    stride_tl_b, stride_tl_k = (
        (0, tl_t.stride(0)) if is_ragged else (tl_t.stride(0), tl_t.stride(1))
    )
    stride_bm_b, stride_bm_k = (
        (0, 0)
        if bm_t is None
        else ((0, bm_t.stride(0)) if is_ragged else (bm_t.stride(0), bm_t.stride(1)))
    )

    state_t, state_mode, stride_state_row, idx_t, has_idx = prepare_penalty_state(
        seen_mask, token_counts, state_indices
    )
    ctrl_tensors, ctrl_row_mask = prepare_controls(controls)
    temp_t, topk_t, topp_t, minp_t, _pres_t, _freq_t, _rep_t, seed_t, pos_t = ctrl_tensors
    total_steps = batch_size * k_plus_1
    plan = select_sampling_plan(
        target,
        SamplingInputs(num_rows=total_steps, vocab_size=vocab_size),
        num_multiprocessors=device_multiprocessor_count(device),
        backend=backend,
    )
    step = _VocabStepInputs(
        logits=tl_t,
        total_rows=total_steps,
        batch_size=batch_size,
        vocab_size=vocab_size,
        stride_tl_b=stride_tl_b,
        bitmask=bm_t,
        stride_bm_b=stride_bm_b,
        state_t=state_t,
        state_mode=state_mode,
        stride_state_row=stride_state_row,
        idx_t=idx_t,
        has_idx=has_idx,
        num_draft=num_draft,
        stride_tl_k=stride_tl_k,
        draft_tokens=dt_t,
        stride_dt_b=dt_t.stride(0),
        draft_probs=dp_t,
        draft_prob_indices=dpi_t,
        valid_len=vl_t,
        logit_offsets=lo_t,
        stride_bm_k=stride_bm_k,
        is_verify=True,
    )
    pipe = run_vocab_pipeline(step, controls, ctrl_tensors, ctrl_row_mask, plan=plan)

    has_draft_probs = dp_t is not None
    has_block_draft_probs = block_verification and has_draft_probs
    block_draft_probs_residual = has_block_draft_probs and num_draft > 1
    fence_opts = lds_only_fence_options(target)
    with device_context(device):
        if need_stoch:
            fb_i64 = torch.empty((total_steps, 3), device=device, dtype=torch.int64)
            fb_f32 = torch.empty((total_steps, 3), device=device, dtype=torch.float32)
            sample_done_buf = torch.empty((batch_size,), device=device, dtype=torch.int32)
            fb_res_mass = (
                torch.empty((total_steps,), device=device, dtype=torch.float32)
                if block_draft_probs_residual
                else None
            )
            res_scale_buf = (
                torch.empty((batch_size,), device=device, dtype=torch.float32)
                if has_block_draft_probs
                else None
            )
            kernels.sampling_verify_fallback_thresholds_kernel[(total_steps,)](
                valid_len_ptr=vl_t,
                topk_ptr=topk_t,
                topp_ptr=topp_t,
                minp_ptr=minp_t,
                argmax_ptr=pipe.argmax_buf,
                gmax_ptr=pipe.gmax_buf,
                gsum_ptr=pipe.gsum_buf,
                fb_bounds_ptr=pipe.fb_bounds_buf,
                resolved_ptr=pipe.resolved_buf,
                p_draft_ptr=pipe.p_draft,
                fb_i64_ptr=fb_i64,
                fb_f32_ptr=fb_f32,
                num_draft=num_draft,
                topk_default=controls.top_k,
                topp_default=controls.top_p,
                minp_default=controls.min_p,
                has_valid_len=vl_t is not None,
                block_v=plan.fallback_block_v,
                radix_bins=RADIX_BINS,
                num_warps=plan.fallback_warps,
                **fence_opts,
                **pipe.step_kwargs,
            )
            if block_draft_probs_residual:
                kernels.sampling_verify_block_residual_fallback_kernel[(total_steps,)](
                    valid_len_ptr=vl_t,
                    topp_ptr=topp_t,
                    minp_ptr=minp_t,
                    argmax_ptr=pipe.argmax_buf,
                    gmax_ptr=pipe.gmax_buf,
                    resolved_ptr=pipe.resolved_buf,
                    p_draft_ptr=pipe.p_draft,
                    q_draft_ptr=pipe.q_draft,
                    fb_i64_ptr=fb_i64,
                    fb_f32_ptr=fb_f32,
                    fb_res_mass_ptr=fb_res_mass,
                    num_draft=num_draft,
                    topp_default=controls.top_p,
                    minp_default=controls.min_p,
                    has_valid_len=vl_t is not None,
                    block_v=plan.fallback_block_v,
                    num_warps=plan.fallback_warps,
                    **fence_opts,
                    **pipe.step_kwargs,
                    **pipe.draft_prob_kwargs,
                )
        else:
            fb_i64 = fb_f32 = sample_done_buf = fb_res_mass = res_scale_buf = None

        kernels.sampling_verify_accept_and_sample_kernel[(batch_size,)](
            dt_t,
            vl_t,
            temp_t,
            seed_t,
            pos_t,
            pipe.top_ids,
            pipe.top_probs,
            pipe.top_q,
            pipe.argmax_buf,
            pipe.p_draft,
            pipe.q_draft,
            pipe.resolved_buf,
            fb_res_mass,
            res_scale_buf,
            out_tokens,
            num_accepted,
            next_token,
            sample_done_buf,
            num_draft,
            vocab_size,
            dt_t.stride(0),
            ctrl_row_mask,
            controls.temperature,
            controls.seed,
            controls.pos,
            has_draft_probs=has_draft_probs,
            has_fb_res_mass=block_draft_probs_residual,
            has_valid_len=vl_t is not None,
            need_stochastic=need_stoch,
            block_verification=block_verification,
            fast_k=FAST_TOP_K,
            num_warps=1,
        )

        if need_stoch:
            kernels.sampling_verify_fallback_sample_kernel[(batch_size,)](
                valid_len_ptr=vl_t,
                topp_ptr=topp_t,
                minp_ptr=minp_t,
                seed_ptr=seed_t,
                pos_ptr=pos_t,
                argmax_ptr=pipe.argmax_buf,
                gmax_ptr=pipe.gmax_buf,
                fb_i64_ptr=fb_i64,
                fb_f32_ptr=fb_f32,
                res_scale_ptr=res_scale_buf,
                num_accepted_ptr=num_accepted,
                sample_done_ptr=sample_done_buf,
                out_tokens_ptr=out_tokens,
                next_token_ptr=next_token,
                num_draft=num_draft,
                topp_default=controls.top_p,
                minp_default=controls.min_p,
                seed_default=controls.seed,
                pos_default=controls.pos,
                has_valid_len=vl_t is not None,
                block_verification=block_verification,
                block_v=plan.fallback_block_v,
                num_warps=plan.fallback_warps,
                **fence_opts,
                **pipe.step_kwargs,
                **pipe.draft_prob_kwargs,
            )

    return out_tokens, num_accepted, next_token


__all__ = [
    "VocabPipelineResult",
    "launch_speculative_verify",
    "launch_top_k_top_p_sample",
    "launch_vocab_topk",
    "prepare_controls",
    "prepare_penalty_state",
    "run_vocab_pipeline",
    "select_sampling_plan",
]
