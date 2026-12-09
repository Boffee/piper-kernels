"""Shared 6-stage histogram-pruned Triton vocab pipeline for sampling and speculative verify."""

# Triton JIT kernels use constexpr/layout patterns not modeled by static type stubs.
# ruff: noqa: PLR0912, PLR0915
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false
# pyright: reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false
# pyright: reportOperatorIssue=false, reportReturnType=false

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import triton
import triton.language as tl

from piper_kernels._triton.primitives import splitk_tile_bounds
from piper_kernels._triton.runtime import device_context, device_sm_count
from piper_kernels._triton.targets import AcceleratorTarget

from ..policy import COMPACT_CAP, FAST_TOP_K, HIST_BINS, SamplingSchedule, select_sampling_schedule
from ..validation import ValidatedSamplingControls
from .common import (
    _filter_top64_distribution,
    _gap_to_hist_bin,
    _load_ctrl_f32,
    _load_ctrl_i64,
    _load_draft_id_i32,
    _load_penalized_scaled_tile,
    _pack_topk_keys,
    _philox_uniform_lanes,
    _resolve_seq_len,
    _resolve_step_context,
    _sample_top64_ascending,
    _select_compact_tau,
    _unpack_topk_keys,
)

FAST_K_CONST = tl.constexpr(FAST_TOP_K)
COMPACT_CAP_CONST = tl.constexpr(COMPACT_CAP)
HIST_BINS_CONST = tl.constexpr(HIST_BINS)


def _control_meta(tensor: torch.Tensor | None) -> tuple[torch.Tensor | None, int]:
    """Return ``(flat_tensor, mode)`` with mode ``-1`` (none), ``0`` (scalar), ``1`` (per-row)."""
    if tensor is None:
        return None, -1
    flat = tensor.reshape(-1)
    if not flat.is_contiguous():
        flat = flat.contiguous()
    return flat, (0 if flat.numel() == 1 else 1)


@dataclass(frozen=True, slots=True)
class PreparedControls:
    """Flattened contiguous control tensors + single-int constexpr modes for Triton kernels."""

    temp_t: torch.Tensor | None
    temp_mode: int
    topk_t: torch.Tensor | None
    topk_mode: int
    topp_t: torch.Tensor | None
    topp_mode: int
    minp_t: torch.Tensor | None
    minp_mode: int
    pres_t: torch.Tensor | None
    pres_mode: int
    freq_t: torch.Tensor | None
    freq_mode: int
    rep_t: torch.Tensor | None
    rep_mode: int
    seed_t: torch.Tensor | None
    seed_mode: int
    pos_t: torch.Tensor | None
    pos_mode: int
    need_stochastic: bool


def prepare_controls(controls: ValidatedSamplingControls) -> PreparedControls:
    """Normalize optional GPU control tensors once for all stages in a call."""
    temp_t, temp_mode = _control_meta(controls.temperature_tensor)
    topk_t, topk_mode = _control_meta(controls.top_k_tensor)
    topp_t, topp_mode = _control_meta(controls.top_p_tensor)
    minp_t, minp_mode = _control_meta(controls.min_p_tensor)
    pres_t, pres_mode = _control_meta(controls.presence_penalty_tensor)
    freq_t, freq_mode = _control_meta(controls.frequency_penalty_tensor)
    rep_t, rep_mode = _control_meta(controls.repetition_penalty_tensor)
    seed_t, seed_mode = _control_meta(controls.seed_tensor)
    pos_t, pos_mode = _control_meta(controls.pos_tensor)
    need_stochastic = not (controls.temperature_tensor is None and controls.temperature <= 0.0)
    return PreparedControls(
        temp_t=temp_t,
        temp_mode=temp_mode,
        topk_t=topk_t,
        topk_mode=topk_mode,
        topp_t=topp_t,
        topp_mode=topp_mode,
        minp_t=minp_t,
        minp_mode=minp_mode,
        pres_t=pres_t,
        pres_mode=pres_mode,
        freq_t=freq_t,
        freq_mode=freq_mode,
        rep_t=rep_t,
        rep_mode=rep_mode,
        seed_t=seed_t,
        seed_mode=seed_mode,
        pos_t=pos_t,
        pos_mode=pos_mode,
        need_stochastic=need_stochastic,
    )


def prepare_penalty_state(
    seen_mask: torch.Tensor | None,
    token_counts: torch.Tensor | None,
    state_indices: torch.Tensor | None,
) -> tuple[torch.Tensor | None, int, int, torch.Tensor | None, bool]:
    """Return ``(state_tensor, mode, stride_row, flat_state_indices, has_indices)``."""
    if seen_mask is not None:
        state_t = seen_mask if seen_mask.stride(-1) == 1 else seen_mask.contiguous()
        mode = 1 if state_t.dtype is torch.bool else 2
        stride_row = state_t.stride(0)
    elif token_counts is not None:
        state_t = token_counts if token_counts.stride(-1) == 1 else token_counts.contiguous()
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
class VocabPipelineResult:
    """Outputs and intermediate buffers produced by the shared Stage 1a->4 vocab pipeline."""

    sched: SamplingSchedule
    argmax_buf: torch.Tensor | None
    gmax_buf: torch.Tensor | None
    gsum_buf: torch.Tensor | None
    resolved_buf: torch.Tensor | None
    top_ids: torch.Tensor | None
    top_probs: torch.Tensor | None
    p_draft: torch.Tensor | None
    out_ids: torch.Tensor | None
    out_probs: torch.Tensor | None
    step_kwargs: dict[str, Any]


@triton.jit
def _vocab_stage1_stats_kernel(
    logits_ptr,
    draft_tokens_ptr,
    valid_len_ptr,
    logit_offsets_ptr,
    bitmask_ptr,
    state_ptr,
    state_indices_ptr,
    temp_ptr,
    pres_ptr,
    freq_ptr,
    rep_ptr,
    chunk_max_ptr,
    chunk_sum_ptr,
    chunk_arg_ptr,
    num_draft,
    vocab_size,
    num_chunks,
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
    has_valid_len: tl.constexpr,
    is_ragged: tl.constexpr,
    has_bitmask: tl.constexpr,
    penalty_state_mode: tl.constexpr,
    has_state_indices: tl.constexpr,
    temp_mode: tl.constexpr,
    pres_mode: tl.constexpr,
    freq_mode: tl.constexpr,
    rep_mode: tl.constexpr,
    need_sum_exp: tl.constexpr,
    block_v: tl.constexpr,
):
    """Stage 1a: pure-bandwidth chunked vocab max, optional online sum_exp, and argmax key."""
    step_flat = tl.program_id(0)
    chunk_id = tl.program_id(1)
    if is_verify:
        k_plus_1 = num_draft + 1
        b = step_flat // k_plus_1
        j = step_flat - b * k_plus_1
        seq_len = _resolve_seq_len(valid_len_ptr, b.to(tl.int64), num_draft, has_valid_len)
        if (seq_len < 0) | (j > seq_len):
            return
    else:
        b = step_flat
        j = tl.cast(0, tl.int32)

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
        b,
        j.to(tl.int64),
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
        is_verify=is_verify,
        is_ragged=is_ragged,
        has_bitmask=has_bitmask,
        penalty_state_mode=penalty_state_mode,
        has_state_indices=has_state_indices,
        temp_mode=temp_mode,
        pres_mode=pres_mode,
        freq_mode=freq_mode,
        rep_mode=rep_mode,
    )

    total_tiles = tl.cdiv(vocab_size, block_v)
    t_start, t_end = splitk_tile_bounds(total_tiles, chunk_id, num_chunks)

    chunk_max = tl.cast(-float("inf"), tl.float32)
    chunk_sum = tl.cast(0.0, tl.float32)
    best_key = tl.cast(0, tl.uint64)

    for tile_idx in range(t_start, t_end):
        offs = tile_idx * block_v + tl.arange(0, block_v)
        valid = offs < vocab_size
        z = _load_penalized_scaled_tile(
            logits_row_ptr,
            bitmask_row_ptr,
            state_row_ptr,
            draft_row_ptr,
            offs,
            valid,
            slot_active,
            j,
            pres_pen,
            freq_pen,
            rep_pen,
            eff_t,
            has_bitmask=has_bitmask,
            penalty_state_mode=penalty_state_mode,
            has_intra_round=is_verify,
        )
        tile_max = tl.max(z, axis=0)
        if tile_max > -float("inf"):
            if tile_max >= chunk_max:
                tile_keys = _pack_topk_keys(z, offs, valid & (z == tile_max))
                best_key = tl.maximum(best_key, tl.max(tile_keys, axis=0))
            if need_sum_exp:
                new_max = tl.maximum(chunk_max, tile_max)
                prev_scale = tl.where(chunk_max > -float("inf"), tl.exp(chunk_max - new_max), 0.0)
                tile_sum = tl.sum(tl.where(z > -float("inf"), tl.exp(z - new_max), 0.0), axis=0)
                chunk_sum = chunk_sum * prev_scale + tile_sum
                chunk_max = new_max
            else:
                chunk_max = tl.maximum(chunk_max, tile_max)

    out_slot = step_flat.to(tl.int64) * num_chunks + chunk_id.to(tl.int64)
    tl.store(chunk_max_ptr + out_slot, chunk_max)
    if need_sum_exp:
        tl.store(chunk_sum_ptr + out_slot, chunk_sum)
    tl.store(chunk_arg_ptr + out_slot, best_key.to(tl.int64, bitcast=True))


@triton.jit
def _vocab_stage1_reduce_kernel(
    chunk_max_ptr,
    chunk_sum_ptr,
    chunk_arg_ptr,
    valid_len_ptr,
    temp_ptr,
    out_ids_ptr,
    out_probs_ptr,
    argmax_ptr,
    p_draft_ptr,
    gmax_ptr,
    gsum_ptr,
    hist_ptr,
    cnt_ptr,
    tau_ptr,
    resolved_ptr,
    num_draft,
    num_chunks,
    temp_default,
    is_verify: tl.constexpr,
    has_valid_len: tl.constexpr,
    temp_mode: tl.constexpr,
    need_stochastic: tl.constexpr,
    need_sum_exp: tl.constexpr,
    hist_bins: tl.constexpr,
):
    """Stage 1b: reduce chunk stats, resolve greedy/all-masked rows, and zero hist/cnt."""
    step_flat = tl.program_id(0)
    s_i64 = step_flat.to(tl.int64)
    if is_verify:
        k_plus_1 = num_draft + 1
        b = step_flat // k_plus_1
        j = step_flat - b * k_plus_1
        b_i64 = b.to(tl.int64)
        seq_len = _resolve_seq_len(valid_len_ptr, b_i64, num_draft, has_valid_len)
        if (seq_len < 0) | (j > seq_len):
            if need_stochastic:
                tl.store(tau_ptr + s_i64, tl.cast(float("inf"), tl.float32))
                tl.store(resolved_ptr + s_i64, tl.cast(1, tl.int32))
            return
    else:
        b = step_flat
        j = tl.cast(0, tl.int32)
        b_i64 = s_i64
        seq_len = tl.cast(0, tl.int32)

    row_c_base = s_i64 * num_chunks
    g_max = tl.cast(-float("inf"), tl.float32)
    g_sum = tl.cast(0.0, tl.float32)
    best_key = tl.cast(0, tl.uint64)

    for c in range(num_chunks):
        cm = tl.load(chunk_max_ptr + row_c_base + c)
        ck = tl.load(chunk_arg_ptr + row_c_base + c).to(tl.uint64, bitcast=True)
        if cm > -float("inf"):
            if need_sum_exp:
                cs = tl.load(chunk_sum_ptr + row_c_base + c)
                nm = tl.maximum(g_max, cm)
                ps = tl.where(g_max > -float("inf"), tl.exp(g_max - nm), 0.0)
                g_sum = g_sum * ps + cs * tl.exp(cm - nm)
                g_max = nm
            else:
                g_max = tl.maximum(g_max, cm)
            best_key = tl.maximum(best_key, ck)

    top1_id = (
        (tl.cast(0xFFFFFFFF, tl.uint32) - (best_key & 0xFFFFFFFF).to(tl.uint32)).to(tl.int32)
        if best_key != tl.cast(0, tl.uint64)
        else tl.cast(0, tl.int32)
    )

    if is_verify:
        tl.store(argmax_ptr + s_i64, top1_id)
        if need_stochastic:
            temp = _load_ctrl_f32(temp_ptr, b, temp_default, temp_mode)
            is_empty = (g_max == -float("inf")) | (g_sum <= 0.0)
            if is_empty | (temp <= 0.0):
                if j < seq_len:
                    tl.store(p_draft_ptr + b_i64 * num_draft + j, tl.cast(0.0, tl.float32))
                tl.store(tau_ptr + s_i64, tl.cast(float("inf"), tl.float32))
                # resolved=2 signals an all-masked (-inf) step so Stage 5 emits token 0 safely.
                res_code = tl.where(is_empty, tl.cast(2, tl.int32), tl.cast(1, tl.int32))
                tl.store(resolved_ptr + s_i64, res_code)
                return
            tl.store(gmax_ptr + s_i64, g_max)
            tl.store(gsum_ptr + s_i64, g_sum)
            tl.store(cnt_ptr + s_i64, tl.cast(0, tl.int32))
            tl.store(resolved_ptr + s_i64, tl.cast(0, tl.int32))
            offs_h = tl.arange(0, hist_bins)
            tl.store(hist_ptr + s_i64 * hist_bins + offs_h, tl.zeros([hist_bins], dtype=tl.int32))
    else:
        temp = _load_ctrl_f32(temp_ptr, b, temp_default, temp_mode)
        if (g_max == -float("inf")) | (g_sum <= 0.0):
            tl.store(out_ids_ptr + s_i64, tl.cast(0, tl.int64))
            tl.store(out_probs_ptr + s_i64, tl.cast(0.0, tl.float32))
            if need_stochastic:
                tl.store(tau_ptr + s_i64, tl.cast(float("inf"), tl.float32))
                tl.store(resolved_ptr + s_i64, tl.cast(1, tl.int32))
            return
        if temp <= 0.0:
            tl.store(out_ids_ptr + s_i64, top1_id.to(tl.int64))
            tl.store(out_probs_ptr + s_i64, 1.0 / g_sum)
            if need_stochastic:
                tl.store(tau_ptr + s_i64, tl.cast(float("inf"), tl.float32))
                tl.store(resolved_ptr + s_i64, tl.cast(1, tl.int32))
            return
        if need_stochastic:
            tl.store(gmax_ptr + s_i64, g_max)
            tl.store(gsum_ptr + s_i64, g_sum)
            tl.store(argmax_ptr + s_i64, top1_id)
            tl.store(cnt_ptr + s_i64, tl.cast(0, tl.int32))
            tl.store(resolved_ptr + s_i64, tl.cast(0, tl.int32))
            offs_h = tl.arange(0, hist_bins)
            tl.store(hist_ptr + s_i64 * hist_bins + offs_h, tl.zeros([hist_bins], dtype=tl.int32))


@triton.jit
def _vocab_stage2_hist_kernel(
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
    gmax_ptr,
    resolved_ptr,
    hist_ptr,
    num_draft,
    vocab_size,
    num_chunks,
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
    block_v: tl.constexpr,
    hist_bins: tl.constexpr,
):
    """Stage 2a: L2-hot 64-bin piecewise gap histogram over unresolved stochastic rows."""
    step_flat = tl.program_id(0)
    chunk_id = tl.program_id(1)
    s_i64 = step_flat.to(tl.int64)
    if tl.load(resolved_ptr + s_i64) != 0:
        return

    if is_verify:
        k_plus_1 = num_draft + 1
        b = step_flat // k_plus_1
        j = step_flat - b * k_plus_1
    else:
        b = step_flat
        j = tl.cast(0, tl.int32)

    g_max = tl.load(gmax_ptr + s_i64)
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
        b,
        j.to(tl.int64),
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
        is_verify=is_verify,
        is_ragged=is_ragged,
        has_bitmask=has_bitmask,
        penalty_state_mode=penalty_state_mode,
        has_state_indices=has_state_indices,
        temp_mode=temp_mode,
        pres_mode=pres_mode,
        freq_mode=freq_mode,
        rep_mode=rep_mode,
    )

    total_tiles = tl.cdiv(vocab_size, block_v)
    t_start, t_end = splitk_tile_bounds(total_tiles, chunk_id, num_chunks)
    h = tl.zeros([hist_bins], dtype=tl.int32)

    for tile_idx in range(t_start, t_end):
        offs = tile_idx * block_v + tl.arange(0, block_v)
        valid = offs < vocab_size
        z = _load_penalized_scaled_tile(
            logits_row_ptr,
            bitmask_row_ptr,
            state_row_ptr,
            draft_row_ptr,
            offs,
            valid,
            slot_active,
            j,
            pres_pen,
            freq_pen,
            rep_pen,
            eff_t,
            has_bitmask=has_bitmask,
            penalty_state_mode=penalty_state_mode,
            has_intra_round=is_verify,
        )
        fin = valid & (z > -float("inf"))
        b_bin = _gap_to_hist_bin(g_max - z)
        h += tl.histogram(b_bin, hist_bins, mask=fin)

    offs_h = tl.arange(0, hist_bins)
    tl.atomic_add(hist_ptr + s_i64 * hist_bins + offs_h, h)


@triton.jit
def _vocab_stage2_select_tau_kernel(
    hist_ptr,
    gmax_ptr,
    topk_ptr,
    resolved_ptr,
    tau_ptr,
    need_k_ptr,
    num_draft,
    vocab_size,
    topk_default,
    is_verify: tl.constexpr,
    topk_mode: tl.constexpr,
    fast_k: tl.constexpr,
    compact_cap: tl.constexpr,
    hist_bins: tl.constexpr,
):
    """Stage 2b: pick exact compaction cutoff ``tau`` from the 64-bin gap histogram."""
    step_flat = tl.program_id(0)
    s_i64 = step_flat.to(tl.int64)
    if tl.load(resolved_ptr + s_i64) != 0:
        return
    b = step_flat // (num_draft + 1) if is_verify else step_flat
    offs_h = tl.arange(0, hist_bins)
    h = tl.load(hist_ptr + s_i64 * hist_bins + offs_h)
    g_max = tl.load(gmax_ptr + s_i64)
    top_k = _load_ctrl_i64(topk_ptr, b, topk_default, topk_mode)
    tau, need_k = _select_compact_tau(
        h, g_max, vocab_size, top_k, fast_k=fast_k, compact_cap=compact_cap
    )
    tl.store(tau_ptr + s_i64, tau)
    tl.store(need_k_ptr + s_i64, need_k)


@triton.jit
def _vocab_stage3_compact_kernel(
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
    tau_ptr,
    cnt_ptr,
    cand_keys_ptr,
    num_draft,
    vocab_size,
    num_chunks,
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
    block_v: tl.constexpr,
    compact_cap: tl.constexpr,
):
    """Stage 3: L2-hot compaction of tokens with ``z >= tau`` into ``cand_keys[row, 0..255]``."""
    step_flat = tl.program_id(0)
    chunk_id = tl.program_id(1)
    s_i64 = step_flat.to(tl.int64)
    tau = tl.load(tau_ptr + s_i64)
    if tau == float("inf"):
        return

    if is_verify:
        k_plus_1 = num_draft + 1
        b = step_flat // k_plus_1
        j = step_flat - b * k_plus_1
    else:
        b = step_flat
        j = tl.cast(0, tl.int32)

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
        b,
        j.to(tl.int64),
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
        is_verify=is_verify,
        is_ragged=is_ragged,
        has_bitmask=has_bitmask,
        penalty_state_mode=penalty_state_mode,
        has_state_indices=has_state_indices,
        temp_mode=temp_mode,
        pres_mode=pres_mode,
        freq_mode=freq_mode,
        rep_mode=rep_mode,
    )

    total_tiles = tl.cdiv(vocab_size, block_v)
    t_start, t_end = splitk_tile_bounds(total_tiles, chunk_id, num_chunks)
    cand_row_ptr = cand_keys_ptr + s_i64 * compact_cap

    for tile_idx in range(t_start, t_end):
        offs = tile_idx * block_v + tl.arange(0, block_v)
        valid = offs < vocab_size
        z = _load_penalized_scaled_tile(
            logits_row_ptr,
            bitmask_row_ptr,
            state_row_ptr,
            draft_row_ptr,
            offs,
            valid,
            slot_active,
            j,
            pres_pen,
            freq_pen,
            rep_pen,
            eff_t,
            has_bitmask=has_bitmask,
            penalty_state_mode=penalty_state_mode,
            has_intra_round=is_verify,
        )
        hit = valid & (z > -float("inf")) & (z >= tau)
        n_hit = tl.sum(hit.to(tl.int32), axis=0)
        if n_hit > 0:
            base_idx = tl.atomic_add(cnt_ptr + s_i64, n_hit)
            rank = tl.cumsum(hit.to(tl.int32), axis=0) - 1
            pos = base_idx + rank
            ok = hit & (pos < compact_cap)
            keys = _pack_topk_keys(z, offs, hit)
            tl.store(cand_row_ptr + pos.to(tl.int64), keys.to(tl.int64, bitcast=True), mask=ok)


@triton.jit
def _vocab_stage4_top64_kernel(
    cand_keys_ptr,
    cnt_ptr,
    need_k_ptr,
    tau_ptr,
    draft_tokens_ptr,
    valid_len_ptr,
    topk_ptr,
    topp_ptr,
    minp_ptr,
    seed_ptr,
    pos_ptr,
    gmax_ptr,
    gsum_ptr,
    out_ids_ptr,
    out_probs_ptr,
    top_ids_ptr,
    top_probs_ptr,
    p_draft_ptr,
    resolved_ptr,
    num_draft,
    vocab_size,
    stride_dt_b,
    topk_default,
    topp_default,
    minp_default,
    seed_default,
    pos_default,
    is_verify: tl.constexpr,
    has_valid_len: tl.constexpr,
    topk_mode: tl.constexpr,
    topp_mode: tl.constexpr,
    minp_mode: tl.constexpr,
    seed_mode: tl.constexpr,
    pos_mode: tl.constexpr,
    fast_k: tl.constexpr,
    compact_cap: tl.constexpr,
):
    """Stage 4: single ``tl.topk(256, 64)``, filter, and sample or emit verify top-64."""
    step_flat = tl.program_id(0)
    s_i64 = step_flat.to(tl.int64)
    if tl.load(resolved_ptr + s_i64) != 0:
        return
    if tl.load(tau_ptr + s_i64) == float("inf"):
        return

    actual_cnt = tl.load(cnt_ptr + s_i64)
    need_k = tl.load(need_k_ptr + s_i64)
    if (actual_cnt <= 0) | (actual_cnt > compact_cap) | (actual_cnt < need_k):
        return

    if is_verify:
        k_plus_1 = num_draft + 1
        b = step_flat // k_plus_1
        j = step_flat - b * k_plus_1
        b_i64 = b.to(tl.int64)
        seq_len = _resolve_seq_len(valid_len_ptr, b_i64, num_draft, has_valid_len)
    else:
        b = step_flat
        j = tl.cast(0, tl.int32)
        b_i64 = s_i64
        seq_len = tl.cast(0, tl.int32)

    offs_c = tl.arange(0, compact_cap)
    cand_keys = tl.load(
        cand_keys_ptr + s_i64 * compact_cap + offs_c,
        mask=offs_c < actual_cnt,
        other=0,
    ).to(tl.uint64, bitcast=True)
    top_keys = tl.topk(cand_keys, fast_k, descending=True)
    vals, ids, finite_k = _unpack_topk_keys(top_keys)

    g_max = tl.load(gmax_ptr + s_i64)
    g_sum = tl.load(gsum_ptr + s_i64)
    top_k = _load_ctrl_i64(topk_ptr, b, topk_default, topk_mode)
    top_p = _load_ctrl_f32(topp_ptr, b, topp_default, topp_mode)
    min_p = _load_ctrl_f32(minp_ptr, b, minp_default, minp_mode)

    probs_filt, resolved = _filter_top64_distribution(
        vals,
        finite_k,
        g_max,
        g_sum,
        vocab_size,
        top_k,
        top_p,
        min_p,
        fast_k=fast_k,
    )
    if resolved:
        if is_verify:
            offs_k = tl.arange(0, fast_k)
            tl.store(top_ids_ptr + s_i64 * fast_k + offs_k, ids)
            tl.store(top_probs_ptr + s_i64 * fast_k + offs_k, probs_filt)
            if j < seq_len:
                dt = _load_draft_id_i32(draft_tokens_ptr + b_i64 * stride_dt_b, j, vocab_size)
                p_dt = tl.sum(tl.where((ids == dt) & finite_k, probs_filt, 0.0), axis=0)
                tl.store(p_draft_ptr + b_i64 * num_draft + j, p_dt)
        else:
            seed = _load_ctrl_i64(seed_ptr, b, seed_default, seed_mode)
            pos = _load_ctrl_i64(pos_ptr, b, pos_default, pos_mode)
            u_samp, _u_acc = _philox_uniform_lanes(seed, pos)
            tok, prob = _sample_top64_ascending(ids, probs_filt, u_samp, fast_k=fast_k)
            tl.store(out_ids_ptr + s_i64, tok)
            tl.store(out_probs_ptr + s_i64, prob)
        tl.store(resolved_ptr + s_i64, tl.cast(1, tl.int32))


def run_vocab_pipeline(
    *,
    logits: torch.Tensor,
    total_rows: int,
    batch_size: int,
    num_draft: int,
    vocab_size: int,
    stride_tl_b: int,
    stride_tl_k: int,
    controls: ValidatedSamplingControls,
    ctrl: PreparedControls,
    draft_tokens: torch.Tensor | None,
    stride_dt_b: int,
    valid_len: torch.Tensor | None,
    logit_offsets: torch.Tensor | None,
    bitmask: torch.Tensor | None,
    stride_bm_b: int,
    stride_bm_k: int,
    state_t: torch.Tensor | None,
    state_mode: int,
    stride_state_row: int,
    idx_t: torch.Tensor | None,
    has_idx: bool,
    is_verify: bool,
) -> VocabPipelineResult:
    """Allocate shared scratch buffers and launch Stages 1a->4 (caller owns ``device_context``)."""
    device = logits.device
    sched = select_sampling_schedule(
        AcceleratorTarget.from_device(device),
        num_rows=total_rows,
        vocab_size=vocab_size,
        sm_count=device_sm_count(device),
    )
    need_stoch = ctrl.need_stochastic
    need_sum_exp = need_stoch or not is_verify

    chunk_max = torch.empty((total_rows, sched.num_chunks), device=device, dtype=torch.float32)
    chunk_sum = (
        torch.empty((total_rows, sched.num_chunks), device=device, dtype=torch.float32)
        if need_sum_exp
        else None
    )
    chunk_arg = torch.empty((total_rows, sched.num_chunks), device=device, dtype=torch.int64)
    argmax_buf = (
        torch.empty((total_rows,), device=device, dtype=torch.int32)
        if (is_verify or need_stoch)
        else None
    )
    out_ids = None if is_verify else torch.empty((total_rows,), device=device, dtype=torch.int64)
    out_probs = (
        None if is_verify else torch.empty((total_rows,), device=device, dtype=torch.float32)
    )

    if need_stoch:
        gmax_buf = torch.empty((total_rows,), device=device, dtype=torch.float32)
        gsum_buf = torch.empty((total_rows,), device=device, dtype=torch.float32)
        hist_buf = torch.empty((total_rows, HIST_BINS), device=device, dtype=torch.int32)
        cnt_buf = torch.empty((total_rows,), device=device, dtype=torch.int32)
        tau_buf = torch.empty((total_rows,), device=device, dtype=torch.float32)
        need_k_buf = torch.empty((total_rows,), device=device, dtype=torch.int32)
        cand_keys = torch.empty((total_rows, COMPACT_CAP), device=device, dtype=torch.int64)
        resolved_buf = torch.empty((total_rows,), device=device, dtype=torch.int32)
        top_ids = (
            torch.empty((total_rows, FAST_TOP_K), device=device, dtype=torch.int32)
            if is_verify
            else None
        )
        top_probs = (
            torch.empty((total_rows, FAST_TOP_K), device=device, dtype=torch.float32)
            if is_verify
            else None
        )
        p_draft = (
            torch.empty((batch_size, num_draft), device=device, dtype=torch.float32)
            if is_verify
            else None
        )
    else:
        gmax_buf = gsum_buf = hist_buf = cnt_buf = tau_buf = need_k_buf = None
        cand_keys = resolved_buf = top_ids = top_probs = p_draft = None

    step_kwargs: dict[str, Any] = {
        "logits_ptr": logits,
        "draft_tokens_ptr": draft_tokens,
        "logit_offsets_ptr": logit_offsets,
        "bitmask_ptr": bitmask,
        "state_ptr": state_t,
        "state_indices_ptr": idx_t,
        "temp_ptr": ctrl.temp_t,
        "pres_ptr": ctrl.pres_t,
        "freq_ptr": ctrl.freq_t,
        "rep_ptr": ctrl.rep_t,
        "vocab_size": vocab_size,
        "stride_tl_b": stride_tl_b,
        "stride_tl_k": stride_tl_k,
        "stride_dt_b": stride_dt_b,
        "stride_bm_b": stride_bm_b,
        "stride_bm_k": stride_bm_k,
        "stride_state_row": stride_state_row,
        "temp_default": controls.temperature,
        "pres_default": controls.presence_penalty,
        "freq_default": controls.frequency_penalty,
        "rep_default": controls.repetition_penalty,
        "is_ragged": logit_offsets is not None,
        "has_bitmask": bitmask is not None,
        "penalty_state_mode": state_mode,
        "has_state_indices": has_idx,
        "temp_mode": ctrl.temp_mode,
        "pres_mode": ctrl.pres_mode,
        "freq_mode": ctrl.freq_mode,
        "rep_mode": ctrl.rep_mode,
    }

    with device_context(device):
        _vocab_stage1_stats_kernel[(total_rows, sched.num_chunks)](
            valid_len_ptr=valid_len,
            chunk_max_ptr=chunk_max,
            chunk_sum_ptr=chunk_sum,
            chunk_arg_ptr=chunk_arg,
            num_draft=num_draft,
            num_chunks=sched.num_chunks,
            is_verify=is_verify,
            has_valid_len=valid_len is not None,
            need_sum_exp=need_sum_exp,
            block_v=sched.block_v,
            num_warps=sched.stage1_warps,
            **step_kwargs,
        )
        _vocab_stage1_reduce_kernel[(total_rows,)](
            chunk_max,
            chunk_sum,
            chunk_arg,
            valid_len,
            ctrl.temp_t,
            out_ids,
            out_probs,
            argmax_buf,
            p_draft,
            gmax_buf,
            gsum_buf,
            hist_buf,
            cnt_buf,
            tau_buf,
            resolved_buf,
            num_draft,
            sched.num_chunks,
            controls.temperature,
            is_verify=is_verify,
            has_valid_len=valid_len is not None,
            temp_mode=ctrl.temp_mode,
            need_stochastic=need_stoch,
            need_sum_exp=need_sum_exp,
            hist_bins=HIST_BINS_CONST,
            num_warps=sched.reduce_warps,
        )

        if need_stoch:
            _vocab_stage2_hist_kernel[(total_rows, sched.num_chunks)](
                gmax_ptr=gmax_buf,
                resolved_ptr=resolved_buf,
                hist_ptr=hist_buf,
                num_draft=num_draft,
                num_chunks=sched.num_chunks,
                is_verify=is_verify,
                block_v=sched.block_v,
                hist_bins=HIST_BINS_CONST,
                num_warps=sched.stage1_warps,
                **step_kwargs,
            )
            _vocab_stage2_select_tau_kernel[(total_rows,)](
                hist_buf,
                gmax_buf,
                ctrl.topk_t,
                resolved_buf,
                tau_buf,
                need_k_buf,
                num_draft,
                vocab_size,
                controls.top_k,
                is_verify=is_verify,
                topk_mode=ctrl.topk_mode,
                fast_k=FAST_K_CONST,
                compact_cap=COMPACT_CAP_CONST,
                hist_bins=HIST_BINS_CONST,
                num_warps=sched.reduce_warps,
            )
            _vocab_stage3_compact_kernel[(total_rows, sched.num_chunks)](
                tau_ptr=tau_buf,
                cnt_ptr=cnt_buf,
                cand_keys_ptr=cand_keys,
                num_draft=num_draft,
                num_chunks=sched.num_chunks,
                is_verify=is_verify,
                block_v=sched.block_v,
                compact_cap=COMPACT_CAP_CONST,
                num_warps=sched.compact_warps,
                **step_kwargs,
            )
            _vocab_stage4_top64_kernel[(total_rows,)](
                cand_keys,
                cnt_buf,
                need_k_buf,
                tau_buf,
                draft_tokens,
                valid_len,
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
                num_draft,
                vocab_size,
                stride_dt_b,
                controls.top_k,
                controls.top_p,
                controls.min_p,
                controls.seed,
                controls.pos,
                is_verify=is_verify,
                has_valid_len=valid_len is not None,
                topk_mode=ctrl.topk_mode,
                topp_mode=ctrl.topp_mode,
                minp_mode=ctrl.minp_mode,
                seed_mode=ctrl.seed_mode,
                pos_mode=ctrl.pos_mode,
                fast_k=FAST_K_CONST,
                compact_cap=COMPACT_CAP_CONST,
                num_warps=sched.reduce_warps,
            )

    return VocabPipelineResult(
        sched=sched,
        argmax_buf=argmax_buf,
        gmax_buf=gmax_buf,
        gsum_buf=gsum_buf,
        resolved_buf=resolved_buf,
        top_ids=top_ids,
        top_probs=top_probs,
        p_draft=p_draft,
        out_ids=out_ids,
        out_probs=out_probs,
        step_kwargs=step_kwargs,
    )


__all__ = [
    "COMPACT_CAP_CONST",
    "FAST_K_CONST",
    "HIST_BINS_CONST",
    "PreparedControls",
    "VocabPipelineResult",
    "prepare_controls",
    "prepare_penalty_state",
    "run_vocab_pipeline",
]
