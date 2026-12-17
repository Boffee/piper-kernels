"""Shared host orchestration, scratch allocation, and kernel launches for sampling ops."""

# Triton JITFunction grid launches pass constexprs and compiler kwargs dynamically.
# pyright: reportArgumentType=false, reportCallIssue=false

from __future__ import annotations

from dataclasses import dataclass

import torch

from piper_kernels._triton.runtime import device_context, supports_device
from piper_kernels._triton.targets import AcceleratorTarget, device_sm_count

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
from .validation import ValidatedSamplingControls


def _require_sampling_target(device: torch.device, *, operator: str) -> AcceleratorTarget:
    target = AcceleratorTarget.from_device(device)
    if not (target.is_supported and supports_device(device)):
        raise ValueError(f"{operator} requires a supported CUDA or ROCm GPU, got {device}")
    return target


def select_sampling_plan(
    target: AcceleratorTarget,
    inputs: SamplingInputs,
    *,
    sm_count: int = 0,
    backend: SamplingBackend | None = None,
) -> SamplingPlan:
    """Resolve the vendor sampling schedule for ``target`` and ``inputs``."""
    if backend is not None:
        return backend.plan(target, inputs, sm_count=sm_count)
    if target.is_nvidia_cuda:
        return _NVIDIA_VENDOR.plan(target, inputs, sm_count=sm_count)
    if target.is_amd_hip:
        return _AMD_VENDOR.plan(target, inputs, sm_count=sm_count)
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


@dataclass(frozen=True, slots=True)
class PreparedControls:
    """Flattened contiguous control tensors + packed 9-bit ``ctrl_row_mask``."""

    temp_t: torch.Tensor | None
    topk_t: torch.Tensor | None
    topp_t: torch.Tensor | None
    minp_t: torch.Tensor | None
    pres_t: torch.Tensor | None
    freq_t: torch.Tensor | None
    rep_t: torch.Tensor | None
    seed_t: torch.Tensor | None
    pos_t: torch.Tensor | None
    ctrl_row_mask: int
    need_stochastic: bool


def prepare_controls(controls: ValidatedSamplingControls) -> PreparedControls:
    """Normalize optional GPU control tensors once for all stages in a call."""
    raw = (
        controls.temperature_tensor,
        controls.top_k_tensor,
        controls.top_p_tensor,
        controls.min_p_tensor,
        controls.presence_penalty_tensor,
        controls.frequency_penalty_tensor,
        controls.repetition_penalty_tensor,
        controls.seed_tensor,
        controls.pos_tensor,
    )
    meta = [_control_meta(t) for t in raw]
    ctrl_row_mask = 0
    for bit, (_, per_row) in enumerate(meta):
        ctrl_row_mask |= per_row << bit
    need_stochastic = not (controls.temperature_tensor is None and controls.temperature <= 0.0)
    return PreparedControls(
        temp_t=meta[0][0],
        topk_t=meta[1][0],
        topp_t=meta[2][0],
        minp_t=meta[3][0],
        pres_t=meta[4][0],
        freq_t=meta[5][0],
        rep_t=meta[6][0],
        seed_t=meta[7][0],
        pos_t=meta[8][0],
        ctrl_row_mask=ctrl_row_mask,
        need_stochastic=need_stochastic,
    )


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
    bitmask: torch.Tensor | None
    stride_bm_b: int
    state_t: torch.Tensor | None
    state_mode: int
    stride_state_row: int
    idx_t: torch.Tensor | None
    has_idx: bool
    num_draft: int = 0
    stride_tl_k: int = 0
    draft_tokens: torch.Tensor | None = None
    stride_dt_b: int = 0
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
    p_draft: torch.Tensor | None
    out_ids: torch.Tensor | None
    out_probs: torch.Tensor | None
    step_kwargs: dict[str, object]


def _build_step_kwargs(
    step: _VocabStepInputs,
    controls: ValidatedSamplingControls,
    ctrl: PreparedControls,
) -> dict[str, object]:
    return {
        "logits_ptr": step.logits,
        "draft_tokens_ptr": step.draft_tokens,
        "logit_offsets_ptr": step.logit_offsets,
        "bitmask_ptr": step.bitmask,
        "state_ptr": step.state_t,
        "state_indices_ptr": step.idx_t,
        "temp_ptr": ctrl.temp_t,
        "pres_ptr": ctrl.pres_t,
        "freq_ptr": ctrl.freq_t,
        "rep_ptr": ctrl.rep_t,
        "vocab_size": step.vocab_size,
        "stride_tl_b": step.stride_tl_b,
        "stride_tl_k": step.stride_tl_k,
        "stride_dt_b": step.stride_dt_b,
        "stride_bm_b": step.stride_bm_b,
        "stride_bm_k": step.stride_bm_k,
        "stride_state_row": step.stride_state_row,
        "ctrl_row_mask": ctrl.ctrl_row_mask,
        "temp_default": controls.temperature,
        "pres_default": controls.presence_penalty,
        "freq_default": controls.frequency_penalty,
        "rep_default": controls.repetition_penalty,
        "is_ragged": step.logit_offsets is not None,
        "has_bitmask": step.bitmask is not None,
        "penalty_state_mode": step.state_mode,
        "has_state_indices": step.has_idx,
    }


def run_vocab_pipeline(
    step: _VocabStepInputs,
    controls: ValidatedSamplingControls,
    ctrl: PreparedControls,
    *,
    plan: SamplingPlan,
) -> VocabPipelineResult:
    """Allocate shared scratch buffers and launch the 2-pass vocab pipeline."""
    device = step.logits.device
    rows = step.total_rows
    need_stoch = ctrl.need_stochastic
    need_sum_exp = need_stoch or not step.is_verify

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
        p_draft = (
            torch.empty((step.batch_size, step.num_draft), device=device, dtype=torch.float32)
            if step.is_verify
            else None
        )
    else:
        chunk_anchor = chunk_hist = None
        gmax_buf = gsum_buf = cnt_buf = tau_buf = fb_bounds_buf = None
        cand_keys = resolved_buf = top_ids = top_probs = p_draft = None

    step_kwargs = _build_step_kwargs(step, controls, ctrl)
    has_valid_len = step.valid_len is not None

    with device_context(device):
        kernels.sampling_vocab_stage1_stats_kernel[(rows, plan.num_chunks)](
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
            block_v=plan.block_v,
            hist_bins=HIST_BINS,
            bin_scale=HIST_BIN_SCALE,
            num_warps=plan.stage1_warps,
            **step_kwargs,
        )
        kernels.sampling_vocab_stage1_reduce_kernel[(rows,)](
            chunk_max,
            chunk_sum,
            chunk_arg,
            chunk_anchor,
            chunk_hist,
            step.draft_tokens,
            step.valid_len,
            ctrl.temp_t,
            ctrl.topk_t,
            ctrl.topp_t,
            ctrl.minp_t,
            out_ids,
            out_probs,
            argmax_buf,
            p_draft,
            gmax_buf,
            gsum_buf,
            cnt_buf,
            tau_buf,
            fb_bounds_buf,
            resolved_buf,
            step.num_draft,
            step.vocab_size,
            plan.num_chunks,
            step.stride_dt_b,
            ctrl.ctrl_row_mask,
            controls.temperature,
            controls.top_k,
            controls.top_p,
            controls.min_p,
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
        )

        if need_stoch:
            kernels.sampling_vocab_stage3_compact_kernel[(rows, plan.num_chunks)](
                tau_ptr=tau_buf,
                cnt_ptr=cnt_buf,
                cand_keys_ptr=cand_keys,
                num_draft=step.num_draft,
                num_chunks=plan.num_chunks,
                is_verify=step.is_verify,
                block_v=plan.block_v,
                compact_cap=COMPACT_CAP,
                num_warps=plan.compact_warps,
                **step_kwargs,
            )
            kernels.sampling_vocab_stage4_top64_kernel[(rows,)](
                cand_keys,
                cnt_buf,
                tau_buf,
                step.draft_tokens,
                step.valid_len,
                ctrl.topk_t,
                ctrl.topp_t,
                ctrl.minp_t,
                ctrl.seed_t,
                ctrl.pos_t,
                gmax_buf,
                gsum_buf,
                out_ids,
                out_probs,
                top_ids,
                top_probs,
                p_draft,
                resolved_buf,
                step.num_draft,
                step.vocab_size,
                step.stride_dt_b,
                ctrl.ctrl_row_mask,
                controls.top_k,
                controls.top_p,
                controls.min_p,
                controls.seed,
                controls.pos,
                is_verify=step.is_verify,
                has_valid_len=has_valid_len,
                fast_k=FAST_TOP_K,
                compact_cap=COMPACT_CAP,
                num_warps=plan.reduce_warps,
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
        p_draft=p_draft,
        out_ids=out_ids,
        out_probs=out_probs,
        step_kwargs=step_kwargs,
    )


def launch_top_k_top_p_sample(
    logits: torch.Tensor,
    controls: ValidatedSamplingControls,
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
    ctrl = prepare_controls(controls)
    plan = select_sampling_plan(
        target,
        SamplingInputs(num_rows=num_rows, vocab_size=vocab_size),
        sm_count=device_sm_count(device),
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
    pipe = run_vocab_pipeline(step, controls, ctrl, plan=plan)
    assert pipe.out_ids is not None
    assert pipe.out_probs is not None
    if ctrl.need_stochastic:
        with device_context(device):
            kernels.sampling_stage5_fallback_kernel[(num_rows,)](
                topk_ptr=ctrl.topk_t,
                topp_ptr=ctrl.topp_t,
                minp_ptr=ctrl.minp_t,
                seed_ptr=ctrl.seed_t,
                pos_ptr=ctrl.pos_t,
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
                **pipe.step_kwargs,
            )

    return pipe.out_ids.reshape(leading), pipe.out_probs.reshape(leading)


_RAW_CONTROLS = ValidatedSamplingControls(
    temperature=1.0,
    temperature_tensor=None,
    top_k=0,
    top_k_tensor=None,
    top_p=1.0,
    top_p_tensor=None,
    min_p=0.0,
    min_p_tensor=None,
    presence_penalty=0.0,
    presence_penalty_tensor=None,
    frequency_penalty=0.0,
    frequency_penalty_tensor=None,
    repetition_penalty=1.0,
    repetition_penalty_tensor=None,
    seed=0,
    seed_tensor=None,
    pos=0,
    pos_tensor=None,
)
_RAW_PREPARED = PreparedControls(
    temp_t=None,
    topk_t=None,
    topp_t=None,
    minp_t=None,
    pres_t=None,
    freq_t=None,
    rep_t=None,
    seed_t=None,
    pos_t=None,
    ctrl_row_mask=0,
    need_stochastic=False,
)


def launch_vocab_topk(
    logits: torch.Tensor,
    k: int,
    *,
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
    plan = select_sampling_plan(
        target,
        SamplingInputs(num_rows=num_rows, vocab_size=vocab_size),
        sm_count=device_sm_count(device),
        backend=backend,
    )
    step = _VocabStepInputs(
        logits=flat_logits,
        total_rows=num_rows,
        batch_size=num_rows,
        vocab_size=vocab_size,
        stride_tl_b=flat_logits.stride(0),
        bitmask=None,
        stride_bm_b=0,
        state_t=None,
        state_mode=0,
        stride_state_row=0,
        idx_t=None,
        has_idx=False,
    )
    raw_step_kwargs = _build_step_kwargs(step, _RAW_CONTROLS, _RAW_PREPARED)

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

    with device_context(device):
        kernels.sampling_vocab_stage1_stats_kernel[(num_rows, plan.num_chunks)](
            valid_len_ptr=None,
            chunk_max_ptr=chunk_max,
            chunk_sum_ptr=None,
            chunk_arg_ptr=chunk_arg,
            chunk_anchor_ptr=chunk_anchor,
            chunk_hist_ptr=chunk_hist,
            num_draft=0,
            num_chunks=plan.num_chunks,
            is_verify=False,
            has_valid_len=False,
            need_sum_exp=False,
            need_hist=not is_k1,
            block_v=plan.block_v,
            hist_bins=HIST_BINS,
            bin_scale=HIST_BIN_SCALE,
            num_warps=plan.stage1_warps,
            **raw_step_kwargs,
        )
        kernels.sampling_topk_stage1_reduce_kernel[(num_rows,)](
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
        )
        if not is_k1:
            kernels.sampling_vocab_stage3_compact_kernel[(num_rows, plan.num_chunks)](
                tau_ptr=tau_buf,
                cnt_ptr=cnt_buf,
                cand_keys_ptr=cand_keys,
                num_draft=0,
                num_chunks=plan.num_chunks,
                is_verify=False,
                block_v=plan.block_v,
                compact_cap=COMPACT_CAP,
                num_warps=plan.compact_warps,
                **raw_step_kwargs,
            )
            kernels.sampling_topk_stage4_top64_kernel[(num_rows,)](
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
            )
            kernels.sampling_topk_stage5_fallback_kernel[(num_rows,)](
                flat_logits,
                fb_bounds_buf,
                resolved_buf,
                cand_keys,
                flat_vals,
                flat_ids,
                vocab_size,
                k,
                flat_logits.stride(0),
                fast_k=FAST_TOP_K,
                compact_cap=COMPACT_CAP,
                block_v=plan.fallback_block_v,
                radix_bins=RADIX_BINS,
                num_warps=plan.fallback_warps,
            )
    return out_vals, out_ids


def launch_speculative_verify(  # noqa: PLR0913 - validated verify operand surface
    target_logits: torch.Tensor,
    draft_tokens: torch.Tensor,
    draft_probs: torch.Tensor | None,
    controls: ValidatedSamplingControls,
    *,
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

    tl_t = _ensure_last_contiguous(target_logits)
    dt_t = _ensure_last_contiguous(draft_tokens)
    dp_t = None if draft_probs is None else _ensure_last_contiguous(draft_probs)
    vl_t = None if valid_len is None else valid_len.contiguous()
    lo_t = None if logit_offsets is None else logit_offsets.contiguous()
    bm_t = None if token_bitmask is None else _ensure_last_contiguous(token_bitmask)

    is_ragged = lo_t is not None
    stride_tl_b = 0 if is_ragged else tl_t.stride(0)
    stride_tl_k = tl_t.stride(0) if is_ragged else tl_t.stride(1)
    stride_bm_b = 0 if (bm_t is None or is_ragged) else bm_t.stride(0)
    stride_bm_k = 0 if bm_t is None else (bm_t.stride(0) if is_ragged else bm_t.stride(1))
    stride_dp_b = 0 if dp_t is None else dp_t.stride(0)
    stride_dp_k = 0 if dp_t is None else dp_t.stride(1)

    state_t, state_mode, stride_state_row, idx_t, has_idx = prepare_penalty_state(
        seen_mask, token_counts, state_indices
    )
    ctrl = prepare_controls(controls)
    total_steps = batch_size * k_plus_1
    plan = select_sampling_plan(
        target,
        SamplingInputs(num_rows=total_steps, vocab_size=vocab_size),
        sm_count=device_sm_count(device),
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
        valid_len=vl_t,
        logit_offsets=lo_t,
        stride_bm_k=stride_bm_k,
        is_verify=True,
    )
    pipe = run_vocab_pipeline(step, controls, ctrl, plan=plan)

    need_block_dense = block_verification and ctrl.need_stochastic and dp_t is not None
    with device_context(device):
        if ctrl.need_stochastic:
            fb_i64 = torch.empty((total_steps, 3), device=device, dtype=torch.int64)
            fb_f32 = torch.empty((total_steps, 3), device=device, dtype=torch.float32)
            sample_done_buf = torch.empty((batch_size,), device=device, dtype=torch.int32)
            kernels.sampling_verify_stage4b_fallback_kernel[(total_steps,)](
                valid_len_ptr=vl_t,
                topk_ptr=ctrl.topk_t,
                topp_ptr=ctrl.topp_t,
                minp_ptr=ctrl.minp_t,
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
                **pipe.step_kwargs,
            )
            if need_block_dense:
                fb_res_mass = torch.empty((total_steps,), device=device, dtype=torch.float32)
                res_scale_buf = torch.empty((batch_size,), device=device, dtype=torch.float32)
                kernels.sampling_verify_stage4c_block_residual_fallback_kernel[(total_steps,)](
                    draft_probs_ptr=dp_t,
                    valid_len_ptr=vl_t,
                    topp_ptr=ctrl.topp_t,
                    minp_ptr=ctrl.minp_t,
                    argmax_ptr=pipe.argmax_buf,
                    gmax_ptr=pipe.gmax_buf,
                    resolved_ptr=pipe.resolved_buf,
                    p_draft_ptr=pipe.p_draft,
                    fb_i64_ptr=fb_i64,
                    fb_f32_ptr=fb_f32,
                    fb_res_mass_ptr=fb_res_mass,
                    num_draft=num_draft,
                    stride_dp_b=stride_dp_b,
                    stride_dp_k=stride_dp_k,
                    topp_default=controls.top_p,
                    minp_default=controls.min_p,
                    has_valid_len=vl_t is not None,
                    block_v=plan.fallback_block_v,
                    num_warps=plan.fallback_warps,
                    **pipe.step_kwargs,
                )
            else:
                fb_res_mass = res_scale_buf = None
        else:
            fb_i64 = fb_f32 = sample_done_buf = fb_res_mass = res_scale_buf = None

        kernels.sampling_verify_stage5_accept_and_sample_kernel[(batch_size,)](
            dt_t,
            dp_t,
            vl_t,
            ctrl.temp_t,
            ctrl.seed_t,
            ctrl.pos_t,
            pipe.top_ids,
            pipe.top_probs,
            pipe.argmax_buf,
            pipe.p_draft,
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
            stride_dp_b,
            stride_dp_k,
            ctrl.ctrl_row_mask,
            controls.temperature,
            controls.seed,
            controls.pos,
            has_draft_probs=dp_t is not None,
            has_valid_len=vl_t is not None,
            need_stochastic=ctrl.need_stochastic,
            block_verification=block_verification,
            fast_k=FAST_TOP_K,
            num_warps=plan.reduce_warps,
        )

        if ctrl.need_stochastic:
            kernels.sampling_verify_stage5b_fallback_sample_kernel[(batch_size,)](
                draft_probs_ptr=dp_t,
                valid_len_ptr=vl_t,
                topp_ptr=ctrl.topp_t,
                minp_ptr=ctrl.minp_t,
                seed_ptr=ctrl.seed_t,
                pos_ptr=ctrl.pos_t,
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
                stride_dp_b=stride_dp_b,
                stride_dp_k=stride_dp_k,
                topp_default=controls.top_p,
                minp_default=controls.min_p,
                seed_default=controls.seed,
                pos_default=controls.pos,
                has_draft_probs=dp_t is not None,
                has_valid_len=vl_t is not None,
                block_verification=block_verification,
                block_v=plan.fallback_block_v,
                num_warps=plan.fallback_warps,
                **pipe.step_kwargs,
            )

    return out_tokens, num_accepted, next_token


__all__ = [
    "PreparedControls",
    "VocabPipelineResult",
    "launch_speculative_verify",
    "launch_top_k_top_p_sample",
    "launch_vocab_topk",
    "prepare_controls",
    "prepare_penalty_state",
    "run_vocab_pipeline",
    "select_sampling_plan",
]
