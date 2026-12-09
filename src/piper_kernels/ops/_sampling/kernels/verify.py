"""Triton kernels and GPU launcher for stateless histogram-pruned ``speculative_verify``."""

# Triton JIT kernels use constexpr/layout patterns not modeled by static type stubs.
# ruff: noqa: PLR0912, PLR0915
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false
# pyright: reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false
# pyright: reportOperatorIssue=false, reportReturnType=false

from __future__ import annotations

import torch
import triton
import triton.language as tl

from piper_kernels._triton.primitives import splitk_tile_bounds
from piper_kernels._triton.runtime import device_context, device_sm_count
from piper_kernels._triton.targets import AcceleratorTarget

from ..policy import COMPACT_CAP, FAST_TOP_K, HIST_BINS, select_sampling_schedule
from ..validation import ValidatedSamplingControls
from .common import (
    _filter_top64_distribution,
    _gap_to_hist_bin,
    _load_ctrl_f32,
    _load_ctrl_i64,
    _load_penalized_scaled_tile,
    _pack_topk_keys,
    _philox_uniform_lanes,
    _sample_top64_ascending,
    _select_compact_tau,
    _stage3_find_exact_thresholds,
    _stage3_tile_keep_mask,
    _unpack_topk_keys,
)
from .sample import _control_meta, _is_static_greedy, _prepare_penalty_state

_FAST_K_CONST = tl.constexpr(FAST_TOP_K)
_COMPACT_CAP_CONST = tl.constexpr(COMPACT_CAP)
_HIST_BINS_CONST = tl.constexpr(HIST_BINS)


@triton.jit
def _resolve_seq_len(valid_len_ptr, b_i64, num_draft, has_valid_len: tl.constexpr):
    if has_valid_len:
        vl = tl.load(valid_len_ptr + b_i64).to(tl.int32)
        return tl.minimum(vl, num_draft)
    return num_draft


@triton.jit
def _verify_stage1_stats_kernel(
    target_logits_ptr,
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
    has_valid_len: tl.constexpr,
    is_ragged: tl.constexpr,
    has_bitmask: tl.constexpr,
    penalty_state_mode: tl.constexpr,
    has_state_indices: tl.constexpr,
    has_temp_t: tl.constexpr,
    temp_is_scalar: tl.constexpr,
    has_pres_t: tl.constexpr,
    pres_is_scalar: tl.constexpr,
    has_freq_t: tl.constexpr,
    freq_is_scalar: tl.constexpr,
    has_rep_t: tl.constexpr,
    rep_is_scalar: tl.constexpr,
    need_sum_exp: tl.constexpr,
    block_v: tl.constexpr,
):
    """Stage 1a: pure-bandwidth chunked vocab max, optional sum_exp, and argmax key."""
    step_flat = tl.program_id(0)
    chunk_id = tl.program_id(1)
    k_plus_1 = num_draft + 1
    b = step_flat // k_plus_1
    j = step_flat - b * k_plus_1
    b_i64 = b.to(tl.int64)
    j_i64 = j.to(tl.int64)

    seq_len = _resolve_seq_len(valid_len_ptr, b_i64, num_draft, has_valid_len)
    if (seq_len < 0) | (j > seq_len):
        return

    temp = _load_ctrl_f32(temp_ptr, b, temp_default, has_temp_t, temp_is_scalar)
    eff_t = tl.where(temp > 0.0, temp, 1.0)
    pres_pen = _load_ctrl_f32(pres_ptr, b, pres_default, has_pres_t, pres_is_scalar)
    freq_pen = _load_ctrl_f32(freq_ptr, b, freq_default, has_freq_t, freq_is_scalar)
    rep_pen = _load_ctrl_f32(rep_ptr, b, rep_default, has_rep_t, rep_is_scalar)

    if is_ragged:
        row_idx = tl.load(logit_offsets_ptr + b_i64).to(tl.int64) + j_i64
        logits_row_ptr = target_logits_ptr + row_idx * stride_tl_k
        bitmask_row_ptr = bitmask_ptr + row_idx * stride_bm_k if has_bitmask else bitmask_ptr
    else:
        logits_row_ptr = target_logits_ptr + b_i64 * stride_tl_b + j_i64 * stride_tl_k
        bitmask_row_ptr = (
            bitmask_ptr + b_i64 * stride_bm_b + j_i64 * stride_bm_k if has_bitmask else bitmask_ptr
        )

    draft_row_ptr = draft_tokens_ptr + b_i64 * stride_dt_b
    if penalty_state_mode != 0:
        slot = tl.load(state_indices_ptr + b_i64).to(tl.int64) if has_state_indices else b_i64
        slot_active = slot >= 0
        safe_slot = tl.where(slot >= 0, slot, 0)
        state_row_ptr = state_ptr + safe_slot * stride_state_row
    else:
        slot_active = False
        state_row_ptr = state_ptr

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
            has_intra_round=True,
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
def _verify_stage1_reduce_kernel(
    chunk_max_ptr,
    chunk_sum_ptr,
    chunk_arg_ptr,
    valid_len_ptr,
    temp_ptr,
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
    has_valid_len: tl.constexpr,
    has_temp_t: tl.constexpr,
    temp_is_scalar: tl.constexpr,
    need_stochastic: tl.constexpr,
    hist_bins: tl.constexpr,
):
    """Stage 1b: combine chunk stats into ``(argmax, gmax, gsum)`` and zero hist/cnt."""
    step_flat = tl.program_id(0)
    s_i64 = step_flat.to(tl.int64)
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

    row_c_base = s_i64 * num_chunks
    g_max = tl.cast(-float("inf"), tl.float32)
    g_sum = tl.cast(0.0, tl.float32)
    best_key = tl.cast(0, tl.uint64)

    for c in range(num_chunks):
        cm = tl.load(chunk_max_ptr + row_c_base + c)
        ck = tl.load(chunk_arg_ptr + row_c_base + c).to(tl.uint64, bitcast=True)
        if cm > -float("inf"):
            if need_stochastic:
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
    tl.store(argmax_ptr + s_i64, top1_id)

    if need_stochastic:
        temp = _load_ctrl_f32(temp_ptr, b, temp_default, has_temp_t, temp_is_scalar)
        if (g_max == -float("inf")) | (g_sum <= 0.0) | (temp <= 0.0):
            if j < seq_len:
                tl.store(p_draft_ptr + b_i64 * num_draft + j, tl.cast(0.0, tl.float32))
            tl.store(tau_ptr + s_i64, tl.cast(float("inf"), tl.float32))
            tl.store(resolved_ptr + s_i64, tl.cast(1, tl.int32))
            return

        tl.store(gmax_ptr + s_i64, g_max)
        tl.store(gsum_ptr + s_i64, g_sum)
        tl.store(cnt_ptr + s_i64, tl.cast(0, tl.int32))
        tl.store(resolved_ptr + s_i64, tl.cast(0, tl.int32))
        offs_h = tl.arange(0, hist_bins)
        tl.store(hist_ptr + s_i64 * hist_bins + offs_h, tl.zeros([hist_bins], dtype=tl.int32))


@triton.jit
def _verify_stage2_hist_kernel(
    target_logits_ptr,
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
    is_ragged: tl.constexpr,
    has_bitmask: tl.constexpr,
    penalty_state_mode: tl.constexpr,
    has_state_indices: tl.constexpr,
    has_temp_t: tl.constexpr,
    temp_is_scalar: tl.constexpr,
    has_pres_t: tl.constexpr,
    pres_is_scalar: tl.constexpr,
    has_freq_t: tl.constexpr,
    freq_is_scalar: tl.constexpr,
    has_rep_t: tl.constexpr,
    rep_is_scalar: tl.constexpr,
    block_v: tl.constexpr,
    hist_bins: tl.constexpr,
):
    """Stage 2a: L2-hot 64-bin piecewise gap histogram over unresolved stochastic verify steps."""
    step_flat = tl.program_id(0)
    chunk_id = tl.program_id(1)
    s_i64 = step_flat.to(tl.int64)
    if tl.load(resolved_ptr + s_i64) != 0:
        return

    k_plus_1 = num_draft + 1
    b = step_flat // k_plus_1
    j = step_flat - b * k_plus_1
    b_i64 = b.to(tl.int64)
    j_i64 = j.to(tl.int64)

    g_max = tl.load(gmax_ptr + s_i64)
    temp = _load_ctrl_f32(temp_ptr, b, temp_default, has_temp_t, temp_is_scalar)
    eff_t = tl.where(temp > 0.0, temp, 1.0)
    pres_pen = _load_ctrl_f32(pres_ptr, b, pres_default, has_pres_t, pres_is_scalar)
    freq_pen = _load_ctrl_f32(freq_ptr, b, freq_default, has_freq_t, freq_is_scalar)
    rep_pen = _load_ctrl_f32(rep_ptr, b, rep_default, has_rep_t, rep_is_scalar)

    if is_ragged:
        row_idx = tl.load(logit_offsets_ptr + b_i64).to(tl.int64) + j_i64
        logits_row_ptr = target_logits_ptr + row_idx * stride_tl_k
        bitmask_row_ptr = bitmask_ptr + row_idx * stride_bm_k if has_bitmask else bitmask_ptr
    else:
        logits_row_ptr = target_logits_ptr + b_i64 * stride_tl_b + j_i64 * stride_tl_k
        bitmask_row_ptr = (
            bitmask_ptr + b_i64 * stride_bm_b + j_i64 * stride_bm_k if has_bitmask else bitmask_ptr
        )

    draft_row_ptr = draft_tokens_ptr + b_i64 * stride_dt_b
    if penalty_state_mode != 0:
        slot = tl.load(state_indices_ptr + b_i64).to(tl.int64) if has_state_indices else b_i64
        slot_active = slot >= 0
        safe_slot = tl.where(slot >= 0, slot, 0)
        state_row_ptr = state_ptr + safe_slot * stride_state_row
    else:
        slot_active = False
        state_row_ptr = state_ptr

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
            has_intra_round=True,
        )
        fin = valid & (z > -float("inf"))
        b_bin = _gap_to_hist_bin(g_max - z)
        h += tl.histogram(b_bin, hist_bins, mask=fin)

    offs_h = tl.arange(0, hist_bins)
    tl.atomic_add(hist_ptr + s_i64 * hist_bins + offs_h, h)


@triton.jit
def _verify_stage2_select_tau_kernel(
    hist_ptr,
    gmax_ptr,
    topk_ptr,
    resolved_ptr,
    tau_ptr,
    need_k_ptr,
    num_draft,
    vocab_size,
    topk_default,
    has_topk_t: tl.constexpr,
    topk_is_scalar: tl.constexpr,
    fast_k: tl.constexpr,
    compact_cap: tl.constexpr,
    hist_bins: tl.constexpr,
):
    """Stage 2b: pick exact compaction cutoff ``tau`` per verify step."""
    step_flat = tl.program_id(0)
    s_i64 = step_flat.to(tl.int64)
    if tl.load(resolved_ptr + s_i64) != 0:
        return
    b = step_flat // (num_draft + 1)
    offs_h = tl.arange(0, hist_bins)
    h = tl.load(hist_ptr + s_i64 * hist_bins + offs_h)
    g_max = tl.load(gmax_ptr + s_i64)
    top_k = _load_ctrl_i64(topk_ptr, b, topk_default, has_topk_t, topk_is_scalar)
    tau, need_k = _select_compact_tau(
        h, g_max, vocab_size, top_k, fast_k=fast_k, compact_cap=compact_cap
    )
    tl.store(tau_ptr + s_i64, tau)
    tl.store(need_k_ptr + s_i64, need_k)


@triton.jit
def _verify_stage3_compact_kernel(
    target_logits_ptr,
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
    is_ragged: tl.constexpr,
    has_bitmask: tl.constexpr,
    penalty_state_mode: tl.constexpr,
    has_state_indices: tl.constexpr,
    has_temp_t: tl.constexpr,
    temp_is_scalar: tl.constexpr,
    has_pres_t: tl.constexpr,
    pres_is_scalar: tl.constexpr,
    has_freq_t: tl.constexpr,
    freq_is_scalar: tl.constexpr,
    has_rep_t: tl.constexpr,
    rep_is_scalar: tl.constexpr,
    block_v: tl.constexpr,
    compact_cap: tl.constexpr,
):
    """Stage 3: L2-hot compaction of tokens with ``z >= tau`` per verify step."""
    step_flat = tl.program_id(0)
    chunk_id = tl.program_id(1)
    s_i64 = step_flat.to(tl.int64)
    tau = tl.load(tau_ptr + s_i64)
    if tau == float("inf"):
        return

    k_plus_1 = num_draft + 1
    b = step_flat // k_plus_1
    j = step_flat - b * k_plus_1
    b_i64 = b.to(tl.int64)
    j_i64 = j.to(tl.int64)

    temp = _load_ctrl_f32(temp_ptr, b, temp_default, has_temp_t, temp_is_scalar)
    eff_t = tl.where(temp > 0.0, temp, 1.0)
    pres_pen = _load_ctrl_f32(pres_ptr, b, pres_default, has_pres_t, pres_is_scalar)
    freq_pen = _load_ctrl_f32(freq_ptr, b, freq_default, has_freq_t, freq_is_scalar)
    rep_pen = _load_ctrl_f32(rep_ptr, b, rep_default, has_rep_t, rep_is_scalar)

    if is_ragged:
        row_idx = tl.load(logit_offsets_ptr + b_i64).to(tl.int64) + j_i64
        logits_row_ptr = target_logits_ptr + row_idx * stride_tl_k
        bitmask_row_ptr = bitmask_ptr + row_idx * stride_bm_k if has_bitmask else bitmask_ptr
    else:
        logits_row_ptr = target_logits_ptr + b_i64 * stride_tl_b + j_i64 * stride_tl_k
        bitmask_row_ptr = (
            bitmask_ptr + b_i64 * stride_bm_b + j_i64 * stride_bm_k if has_bitmask else bitmask_ptr
        )

    draft_row_ptr = draft_tokens_ptr + b_i64 * stride_dt_b
    if penalty_state_mode != 0:
        slot = tl.load(state_indices_ptr + b_i64).to(tl.int64) if has_state_indices else b_i64
        slot_active = slot >= 0
        safe_slot = tl.where(slot >= 0, slot, 0)
        state_row_ptr = state_ptr + safe_slot * stride_state_row
    else:
        slot_active = False
        state_row_ptr = state_ptr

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
            has_intra_round=True,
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
def _verify_stage4_top64_kernel(
    cand_keys_ptr,
    cnt_ptr,
    need_k_ptr,
    tau_ptr,
    draft_tokens_ptr,
    valid_len_ptr,
    topk_ptr,
    topp_ptr,
    minp_ptr,
    gmax_ptr,
    gsum_ptr,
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
    has_valid_len: tl.constexpr,
    has_topk_t: tl.constexpr,
    topk_is_scalar: tl.constexpr,
    has_topp_t: tl.constexpr,
    topp_is_scalar: tl.constexpr,
    has_minp_t: tl.constexpr,
    minp_is_scalar: tl.constexpr,
    fast_k: tl.constexpr,
    compact_cap: tl.constexpr,
):
    """Stage 4: single ``tl.topk(256, 64)`` per verify step and extract ``p_target(draft)``."""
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

    k_plus_1 = num_draft + 1
    b = step_flat // k_plus_1
    j = step_flat - b * k_plus_1
    b_i64 = b.to(tl.int64)
    seq_len = _resolve_seq_len(valid_len_ptr, b_i64, num_draft, has_valid_len)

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
    top_k = _load_ctrl_i64(topk_ptr, b, topk_default, has_topk_t, topk_is_scalar)
    top_p = _load_ctrl_f32(topp_ptr, b, topp_default, has_topp_t, topp_is_scalar)
    min_p = _load_ctrl_f32(minp_ptr, b, minp_default, has_minp_t, minp_is_scalar)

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
        offs_k = tl.arange(0, fast_k)
        tl.store(top_ids_ptr + s_i64 * fast_k + offs_k, ids)
        tl.store(top_probs_ptr + s_i64 * fast_k + offs_k, probs_filt)
        if j < seq_len:
            dt = tl.load(draft_tokens_ptr + b_i64 * stride_dt_b + j).to(tl.int32)
            p_dt = tl.sum(tl.where((ids == dt) & finite_k, probs_filt, 0.0), axis=0)
            tl.store(p_draft_ptr + b_i64 * num_draft + j, p_dt)
        tl.store(resolved_ptr + s_i64, tl.cast(1, tl.int32))


@triton.jit
def _verify_stage4b_fallback_kernel(
    target_logits_ptr,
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
    resolved_ptr,
    p_draft_ptr,
    tau_k_ptr,
    tie_k_ptr,
    tau_p_ptr,
    mass_gt_p_ptr,
    p_tau_p_ptr,
    surv_sum_ptr,
    num_draft,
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
    has_valid_len: tl.constexpr,
    is_ragged: tl.constexpr,
    has_bitmask: tl.constexpr,
    penalty_state_mode: tl.constexpr,
    has_state_indices: tl.constexpr,
    has_temp_t: tl.constexpr,
    temp_is_scalar: tl.constexpr,
    has_topk_t: tl.constexpr,
    topk_is_scalar: tl.constexpr,
    has_topp_t: tl.constexpr,
    topp_is_scalar: tl.constexpr,
    has_minp_t: tl.constexpr,
    minp_is_scalar: tl.constexpr,
    has_pres_t: tl.constexpr,
    pres_is_scalar: tl.constexpr,
    has_freq_t: tl.constexpr,
    freq_is_scalar: tl.constexpr,
    has_rep_t: tl.constexpr,
    rep_is_scalar: tl.constexpr,
    block_v: tl.constexpr,
):
    """Guarded Stage 4b: exact binary-search thresholds & ``p_draft`` for unresolved steps."""
    step_flat = tl.program_id(0)
    s_i64 = step_flat.to(tl.int64)
    if tl.load(resolved_ptr + s_i64) != 0:
        return

    k_plus_1 = num_draft + 1
    b = step_flat // k_plus_1
    j = step_flat - b * k_plus_1
    b_i64 = b.to(tl.int64)
    j_i64 = j.to(tl.int64)
    seq_len = _resolve_seq_len(valid_len_ptr, b_i64, num_draft, has_valid_len)

    g_max = tl.load(gmax_ptr + s_i64)
    g_sum = tl.load(gsum_ptr + s_i64)
    top1_id = tl.load(argmax_ptr + s_i64)

    temp = _load_ctrl_f32(temp_ptr, b, temp_default, has_temp_t, temp_is_scalar)
    eff_t = tl.where(temp > 0.0, temp, 1.0)
    top_k = _load_ctrl_i64(topk_ptr, b, topk_default, has_topk_t, topk_is_scalar)
    top_p = _load_ctrl_f32(topp_ptr, b, topp_default, has_topp_t, topp_is_scalar)
    min_p = _load_ctrl_f32(minp_ptr, b, minp_default, has_minp_t, minp_is_scalar)
    pres_pen = _load_ctrl_f32(pres_ptr, b, pres_default, has_pres_t, pres_is_scalar)
    freq_pen = _load_ctrl_f32(freq_ptr, b, freq_default, has_freq_t, freq_is_scalar)
    rep_pen = _load_ctrl_f32(rep_ptr, b, rep_default, has_rep_t, rep_is_scalar)

    if is_ragged:
        row_idx = tl.load(logit_offsets_ptr + b_i64).to(tl.int64) + j_i64
        logits_row_ptr = target_logits_ptr + row_idx * stride_tl_k
        bitmask_row_ptr = bitmask_ptr + row_idx * stride_bm_k if has_bitmask else bitmask_ptr
    else:
        logits_row_ptr = target_logits_ptr + b_i64 * stride_tl_b + j_i64 * stride_tl_k
        bitmask_row_ptr = (
            bitmask_ptr + b_i64 * stride_bm_b + j_i64 * stride_bm_k if has_bitmask else bitmask_ptr
        )

    draft_row_ptr = draft_tokens_ptr + b_i64 * stride_dt_b
    if penalty_state_mode != 0:
        slot = tl.load(state_indices_ptr + b_i64).to(tl.int64) if has_state_indices else b_i64
        slot_active = slot >= 0
        safe_slot = tl.where(slot >= 0, slot, 0)
        state_row_ptr = state_ptr + safe_slot * stride_state_row
    else:
        slot_active = False
        state_row_ptr = state_ptr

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
        j,
        pres_pen,
        freq_pen,
        rep_pen,
        eff_t,
        has_bitmask=has_bitmask,
        penalty_state_mode=penalty_state_mode,
        has_intra_round=True,
        block_v=block_v,
    )

    dt_j = tl.load(draft_row_ptr + j).to(tl.int32) if j < seq_len else tl.cast(-1, tl.int32)
    surv_sum = tl.cast(0.0, tl.float32)
    dt_w = tl.cast(0.0, tl.float32)
    eq_k_seen = tl.cast(0, tl.int64)
    eq_p_seen = tl.cast(0, tl.int64)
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
            j,
            pres_pen,
            freq_pen,
            rep_pen,
            eff_t,
            has_bitmask=has_bitmask,
            penalty_state_mode=penalty_state_mode,
            has_intra_round=True,
        )
        _keep_2b, w_tile, eq_k_seen, eq_p_seen = _stage3_tile_keep_mask(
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
        surv_sum += tl.sum(w_tile, axis=0)
        if j < seq_len:
            dt_w += tl.sum(tl.where(offs == dt_j, w_tile, 0.0), axis=0)

    tl.store(tau_k_ptr + s_i64, tau_k_u)
    tl.store(tie_k_ptr + s_i64, tie_quota_k)
    tl.store(tau_p_ptr + s_i64, tau_p_u)
    tl.store(mass_gt_p_ptr + s_i64, mass_gt_p)
    tl.store(p_tau_p_ptr + s_i64, p_tau_p)
    tl.store(surv_sum_ptr + s_i64, surv_sum)
    if j < seq_len:
        p_dt = (dt_w / surv_sum) if surv_sum > 0.0 else tl.cast(0.0, tl.float32)
        tl.store(p_draft_ptr + b_i64 * num_draft + j, p_dt)


@triton.jit
def _verify_stage5_accept_and_sample_kernel(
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
    temp_default,
    seed_default,
    pos_default,
    has_draft_probs: tl.constexpr,
    has_valid_len: tl.constexpr,
    has_temp_t: tl.constexpr,
    temp_is_scalar: tl.constexpr,
    has_seed_t: tl.constexpr,
    seed_is_scalar: tl.constexpr,
    has_pos_t: tl.constexpr,
    pos_is_scalar: tl.constexpr,
    need_stochastic: tl.constexpr,
    fast_k: tl.constexpr,
):
    """Stage 5: per-sequence accept/reject scan + greedy or top-64 residual/bonus sample."""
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

    temp = _load_ctrl_f32(temp_ptr, b, temp_default, has_temp_t, temp_is_scalar)
    seed = _load_ctrl_i64(seed_ptr, b, seed_default, has_seed_t, seed_is_scalar)
    pos = _load_ctrl_i64(pos_ptr, b, pos_default, has_pos_t, pos_is_scalar)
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

        if tl.load(resolved_ptr + s_star) == 0:
            tl.store(sample_done_ptr + b_i64, tl.cast(0, tl.int32))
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
                q_64 = tl.maximum(q_64, 0.0)
                w_64 = tl.maximum(p_64 - q_64, 0.0)
            else:
                dt_rej = tl.load(draft_row_ptr + accepted).to(tl.int32)
                w_64 = tl.where(ids_64 == dt_rej, 0.0, p_64)
            if tl.sum(w_64, axis=0) <= 0.0:
                w_64 = p_64

        emitted, _ = _sample_top64_ascending(ids_64, w_64, u_samp, fast_k=fast_k)
        tl.store(out_row_ptr + accepted, emitted)
        tl.store(next_token_ptr + b_i64, emitted)
        tl.store(sample_done_ptr + b_i64, tl.cast(1, tl.int32))


@triton.jit
def _verify_stage5b_fallback_sample_kernel(
    target_logits_ptr,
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
    tau_k_ptr,
    tie_k_ptr,
    tau_p_ptr,
    mass_gt_p_ptr,
    p_tau_p_ptr,
    surv_sum_ptr,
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
    has_temp_t: tl.constexpr,
    temp_is_scalar: tl.constexpr,
    has_topp_t: tl.constexpr,
    topp_is_scalar: tl.constexpr,
    has_minp_t: tl.constexpr,
    minp_is_scalar: tl.constexpr,
    has_pres_t: tl.constexpr,
    pres_is_scalar: tl.constexpr,
    has_freq_t: tl.constexpr,
    freq_is_scalar: tl.constexpr,
    has_rep_t: tl.constexpr,
    rep_is_scalar: tl.constexpr,
    has_seed_t: tl.constexpr,
    seed_is_scalar: tl.constexpr,
    has_pos_t: tl.constexpr,
    pos_is_scalar: tl.constexpr,
    block_v: tl.constexpr,
):
    """Guarded Stage 5b: exact streaming residual/bonus CDF sample for unresolved ``j*``."""
    b = tl.program_id(0)
    b_i64 = b.to(tl.int64)
    if tl.load(sample_done_ptr + b_i64) != 0:
        return

    k_plus_1 = num_draft + 1
    accepted = tl.load(num_accepted_ptr + b_i64).to(tl.int32)
    seq_len = _resolve_seq_len(valid_len_ptr, b_i64, num_draft, has_valid_len)
    is_bonus = accepted == seq_len
    s_star = b_i64 * k_plus_1 + accepted.to(tl.int64)

    g_max = tl.load(gmax_ptr + s_star)
    top1_id = tl.load(argmax_ptr + s_star)
    tau_k_u = tl.load(tau_k_ptr + s_star)
    tie_quota_k = tl.load(tie_k_ptr + s_star)
    tau_p_u = tl.load(tau_p_ptr + s_star)
    mass_gt_p = tl.load(mass_gt_p_ptr + s_star)
    p_tau_p = tl.load(p_tau_p_ptr + s_star)
    surv_sum = tl.load(surv_sum_ptr + s_star)

    temp = _load_ctrl_f32(temp_ptr, b, temp_default, has_temp_t, temp_is_scalar)
    eff_t = tl.where(temp > 0.0, temp, 1.0)
    top_p = _load_ctrl_f32(topp_ptr, b, topp_default, has_topp_t, topp_is_scalar)
    min_p = _load_ctrl_f32(minp_ptr, b, minp_default, has_minp_t, minp_is_scalar)
    pres_pen = _load_ctrl_f32(pres_ptr, b, pres_default, has_pres_t, pres_is_scalar)
    freq_pen = _load_ctrl_f32(freq_ptr, b, freq_default, has_freq_t, freq_is_scalar)
    rep_pen = _load_ctrl_f32(rep_ptr, b, rep_default, has_rep_t, rep_is_scalar)

    acc_i64 = accepted.to(tl.int64)
    if is_ragged:
        row_idx = tl.load(logit_offsets_ptr + b_i64).to(tl.int64) + acc_i64
        logits_row_ptr = target_logits_ptr + row_idx * stride_tl_k
        bitmask_row_ptr = bitmask_ptr + row_idx * stride_bm_k if has_bitmask else bitmask_ptr
    else:
        logits_row_ptr = target_logits_ptr + b_i64 * stride_tl_b + acc_i64 * stride_tl_k
        bitmask_row_ptr = (
            bitmask_ptr + b_i64 * stride_bm_b + acc_i64 * stride_bm_k
            if has_bitmask
            else bitmask_ptr
        )

    dp_row_ptr = (
        draft_probs_ptr + b_i64 * stride_dp_b + acc_i64 * stride_dp_k
        if has_draft_probs
        else draft_probs_ptr
    )

    draft_row_ptr = draft_tokens_ptr + b_i64 * stride_dt_b
    dt_rej = tl.cast(-1, tl.int32) if is_bonus else tl.load(draft_row_ptr + accepted).to(tl.int32)
    if penalty_state_mode != 0:
        slot = tl.load(state_indices_ptr + b_i64).to(tl.int64) if has_state_indices else b_i64
        slot_active = slot >= 0
        safe_slot = tl.where(slot >= 0, slot, 0)
        state_row_ptr = state_ptr + safe_slot * stride_state_row
    else:
        slot_active = False
        state_row_ptr = state_ptr

    inv_surv = (1.0 / surv_sum) if surv_sum > 0.0 else tl.cast(0.0, tl.float32)

    total_w = tl.cast(0.0, tl.float32)
    last_id = top1_id
    eq_k_seen = tl.cast(0, tl.int64)
    eq_p_seen = tl.cast(0, tl.int64)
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
            accepted,
            pres_pen,
            freq_pen,
            rep_pen,
            eff_t,
            has_bitmask=has_bitmask,
            penalty_state_mode=penalty_state_mode,
            has_intra_round=True,
        )
        _keep_p1, w_raw, eq_k_seen, eq_p_seen = _stage3_tile_keep_mask(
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
        p_tile = w_raw * inv_surv
        if is_bonus:
            r_tile = p_tile
        elif has_draft_probs:
            q_tile = tl.load(
                dp_row_ptr + offs.to(tl.int64),
                mask=valid,
                other=0.0,
            ).to(tl.float32)
            r_tile = tl.maximum(p_tile - tl.maximum(q_tile, 0.0), 0.0)
        else:
            r_tile = tl.where(offs == dt_rej, 0.0, p_tile)
        t_sum = tl.sum(r_tile, axis=0)
        if t_sum > 0.0:
            total_w += t_sum
            t_last = tl.max(tl.where(r_tile > 0.0, offs, -1), axis=0)
            if t_last >= 0:
                last_id = t_last

    use_p_fallback = total_w <= 0.0
    if use_p_fallback:
        total_w = tl.cast(1.0, tl.float32)

    seed = _load_ctrl_i64(seed_ptr, b, seed_default, has_seed_t, seed_is_scalar)
    pos = _load_ctrl_i64(pos_ptr, b, pos_default, has_pos_t, pos_is_scalar)
    u_samp, _u_acc = _philox_uniform_lanes(seed, pos + accepted)
    target = u_samp * total_w

    cdf_before = tl.cast(0.0, tl.float32)
    chosen_id = last_id
    found = False
    eq_k_seen = tl.cast(0, tl.int64)
    eq_p_seen = tl.cast(0, tl.int64)
    for v0 in range(0, vocab_size, block_v):
        if not found:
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
                accepted,
                pres_pen,
                freq_pen,
                rep_pen,
                eff_t,
                has_bitmask=has_bitmask,
                penalty_state_mode=penalty_state_mode,
                has_intra_round=True,
            )
            _keep_p2, w_raw, eq_k_seen, eq_p_seen = _stage3_tile_keep_mask(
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
            p_tile = w_raw * inv_surv
            if is_bonus | use_p_fallback:
                r_tile = p_tile
            elif has_draft_probs:
                q_tile = tl.load(
                    dp_row_ptr + offs.to(tl.int64),
                    mask=valid,
                    other=0.0,
                ).to(tl.float32)
                r_tile = tl.maximum(p_tile - tl.maximum(q_tile, 0.0), 0.0)
            else:
                r_tile = tl.where(offs == dt_rej, 0.0, p_tile)
            t_sum = tl.sum(r_tile, axis=0)
            if cdf_before + t_sum > target:
                tile_cdf = cdf_before + tl.cumsum(r_tile, axis=0)
                hit = (r_tile > 0.0) & (tile_cdf > target)
                first_id = tl.min(tl.where(hit, offs, vocab_size), axis=0)
                if first_id < vocab_size:
                    chosen_id = first_id
                    found = True
            cdf_before += t_sum

    out_row_ptr = out_tokens_ptr + b_i64 * k_plus_1
    tl.store(out_row_ptr + accepted, chosen_id.to(tl.int64))
    tl.store(next_token_ptr + b_i64, chosen_id.to(tl.int64))


def launch_speculative_verify(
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Launch histogram-pruned (+ guarded fallback) Triton speculative verification on GPU."""
    batch_size, num_draft = draft_tokens.shape
    vocab_size = target_logits.shape[-1]
    device = target_logits.device
    k_plus_1 = num_draft + 1

    if batch_size == 0:
        return (
            torch.empty((0, k_plus_1), device=device, dtype=torch.int64),
            torch.empty((0,), device=device, dtype=torch.int32),
            torch.empty((0,), device=device, dtype=torch.int64),
        )

    tl_t = target_logits if target_logits.stride(-1) == 1 else target_logits.contiguous()
    dt_t = draft_tokens if draft_tokens.stride(-1) == 1 else draft_tokens.contiguous()
    is_ragged = logit_offsets is not None
    if is_ragged:
        stride_tl_b = 0
        stride_tl_k = tl_t.stride(0)
        lo_t = logit_offsets.contiguous()
    else:
        stride_tl_b = tl_t.stride(0)
        stride_tl_k = tl_t.stride(1)
        lo_t = None

    dp_t: torch.Tensor | None = None
    stride_dp_b = 0
    stride_dp_k = 0
    if draft_probs is not None:
        dp_t = draft_probs if draft_probs.stride(-1) == 1 else draft_probs.contiguous()
        stride_dp_b = dp_t.stride(0)
        stride_dp_k = dp_t.stride(1)

    vl_t = None if valid_len is None else valid_len.contiguous()

    bm_t: torch.Tensor | None = None
    stride_bm_b = 0
    stride_bm_k = 0
    if token_bitmask is not None:
        bm_t = token_bitmask if token_bitmask.stride(-1) == 1 else token_bitmask.contiguous()
        if is_ragged:
            stride_bm_k = bm_t.stride(0)
        else:
            stride_bm_b = bm_t.stride(0)
            stride_bm_k = bm_t.stride(1)

    state_t, state_mode, stride_state_row, idx_t, has_idx = _prepare_penalty_state(
        seen_mask, token_counts, state_indices
    )
    temp_t, has_temp, temp_sc = _control_meta(controls.temperature_tensor)
    topk_t, has_topk, topk_sc = _control_meta(controls.top_k_tensor)
    topp_t, has_topp, topp_sc = _control_meta(controls.top_p_tensor)
    minp_t, has_minp, minp_sc = _control_meta(controls.min_p_tensor)
    pres_t, has_pres, pres_sc = _control_meta(controls.presence_penalty_tensor)
    freq_t, has_freq, freq_sc = _control_meta(controls.frequency_penalty_tensor)
    rep_t, has_rep, rep_sc = _control_meta(controls.repetition_penalty_tensor)
    seed_t, has_seed, seed_sc = _control_meta(controls.seed_tensor)
    pos_t, has_pos, pos_sc = _control_meta(controls.pos_tensor)

    total_steps = batch_size * k_plus_1
    target = AcceleratorTarget.from_device(device)
    sm_count = device_sm_count(device)
    sched = select_sampling_schedule(
        target, num_rows=total_steps, vocab_size=vocab_size, sm_count=sm_count
    )
    need_stochastic = not _is_static_greedy(controls)

    chunk_max = torch.empty((total_steps, sched.num_chunks), device=device, dtype=torch.float32)
    chunk_arg = torch.empty((total_steps, sched.num_chunks), device=device, dtype=torch.int64)
    argmax_buf = torch.empty((total_steps,), device=device, dtype=torch.int32)
    out_tokens = torch.empty((batch_size, k_plus_1), device=device, dtype=torch.int64)
    num_accepted = torch.empty((batch_size,), device=device, dtype=torch.int32)
    next_token = torch.empty((batch_size,), device=device, dtype=torch.int64)

    if need_stochastic:
        chunk_sum = torch.empty((total_steps, sched.num_chunks), device=device, dtype=torch.float32)
        gmax_buf = torch.empty((total_steps,), device=device, dtype=torch.float32)
        gsum_buf = torch.empty((total_steps,), device=device, dtype=torch.float32)
        hist_buf = torch.empty((total_steps, HIST_BINS), device=device, dtype=torch.int32)
        cnt_buf = torch.empty((total_steps,), device=device, dtype=torch.int32)
        tau_buf = torch.empty((total_steps,), device=device, dtype=torch.float32)
        need_k_buf = torch.empty((total_steps,), device=device, dtype=torch.int32)
        cand_keys = torch.empty((total_steps, COMPACT_CAP), device=device, dtype=torch.int64)
        top_ids = torch.empty((total_steps, FAST_TOP_K), device=device, dtype=torch.int32)
        top_probs = torch.empty((total_steps, FAST_TOP_K), device=device, dtype=torch.float32)
        p_draft = torch.empty((batch_size, num_draft), device=device, dtype=torch.float32)
        resolved_buf = torch.empty((total_steps,), device=device, dtype=torch.int32)
        tau_k_buf = torch.empty((total_steps,), device=device, dtype=torch.int64)
        tie_k_buf = torch.empty((total_steps,), device=device, dtype=torch.int64)
        tau_p_buf = torch.empty((total_steps,), device=device, dtype=torch.int64)
        mass_gt_p_buf = torch.empty((total_steps,), device=device, dtype=torch.float32)
        p_tau_p_buf = torch.empty((total_steps,), device=device, dtype=torch.float32)
        surv_sum_buf = torch.empty((total_steps,), device=device, dtype=torch.float32)
        sample_done_buf = torch.empty((batch_size,), device=device, dtype=torch.int32)
    else:
        chunk_sum = gmax_buf = gsum_buf = hist_buf = cnt_buf = tau_buf = need_k_buf = None
        cand_keys = top_ids = top_probs = p_draft = resolved_buf = None
        tau_k_buf = tie_k_buf = tau_p_buf = mass_gt_p_buf = p_tau_p_buf = None
        surv_sum_buf = sample_done_buf = None

    with device_context(device):
        _verify_stage1_stats_kernel[(total_steps, sched.num_chunks)](
            tl_t,
            dt_t,
            vl_t,
            lo_t,
            bm_t,
            state_t,
            idx_t,
            temp_t,
            pres_t,
            freq_t,
            rep_t,
            chunk_max,
            chunk_sum,
            chunk_arg,
            num_draft,
            vocab_size,
            sched.num_chunks,
            stride_tl_b,
            stride_tl_k,
            dt_t.stride(0),
            stride_bm_b,
            stride_bm_k,
            stride_state_row,
            controls.temperature,
            controls.presence_penalty,
            controls.frequency_penalty,
            controls.repetition_penalty,
            has_valid_len=vl_t is not None,
            is_ragged=is_ragged,
            has_bitmask=bm_t is not None,
            penalty_state_mode=state_mode,
            has_state_indices=has_idx,
            has_temp_t=has_temp,
            temp_is_scalar=temp_sc,
            has_pres_t=has_pres,
            pres_is_scalar=pres_sc,
            has_freq_t=has_freq,
            freq_is_scalar=freq_sc,
            has_rep_t=has_rep,
            rep_is_scalar=rep_sc,
            need_sum_exp=need_stochastic,
            block_v=sched.block_v,
            num_warps=sched.stage1_warps,
        )
        _verify_stage1_reduce_kernel[(total_steps,)](
            chunk_max,
            chunk_sum,
            chunk_arg,
            vl_t,
            temp_t,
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
            has_valid_len=vl_t is not None,
            has_temp_t=has_temp,
            temp_is_scalar=temp_sc,
            need_stochastic=need_stochastic,
            hist_bins=_HIST_BINS_CONST,
            num_warps=sched.reduce_warps,
        )
        if need_stochastic:
            _verify_stage2_hist_kernel[(total_steps, sched.num_chunks)](
                tl_t,
                dt_t,
                lo_t,
                bm_t,
                state_t,
                idx_t,
                temp_t,
                pres_t,
                freq_t,
                rep_t,
                gmax_buf,
                resolved_buf,
                hist_buf,
                num_draft,
                vocab_size,
                sched.num_chunks,
                stride_tl_b,
                stride_tl_k,
                dt_t.stride(0),
                stride_bm_b,
                stride_bm_k,
                stride_state_row,
                controls.temperature,
                controls.presence_penalty,
                controls.frequency_penalty,
                controls.repetition_penalty,
                is_ragged=is_ragged,
                has_bitmask=bm_t is not None,
                penalty_state_mode=state_mode,
                has_state_indices=has_idx,
                has_temp_t=has_temp,
                temp_is_scalar=temp_sc,
                has_pres_t=has_pres,
                pres_is_scalar=pres_sc,
                has_freq_t=has_freq,
                freq_is_scalar=freq_sc,
                has_rep_t=has_rep,
                rep_is_scalar=rep_sc,
                block_v=sched.block_v,
                hist_bins=_HIST_BINS_CONST,
                num_warps=sched.stage1_warps,
            )
            _verify_stage2_select_tau_kernel[(total_steps,)](
                hist_buf,
                gmax_buf,
                topk_t,
                resolved_buf,
                tau_buf,
                need_k_buf,
                num_draft,
                vocab_size,
                controls.top_k,
                has_topk_t=has_topk,
                topk_is_scalar=topk_sc,
                fast_k=_FAST_K_CONST,
                compact_cap=_COMPACT_CAP_CONST,
                hist_bins=_HIST_BINS_CONST,
                num_warps=sched.reduce_warps,
            )
            _verify_stage3_compact_kernel[(total_steps, sched.num_chunks)](
                tl_t,
                dt_t,
                lo_t,
                bm_t,
                state_t,
                idx_t,
                temp_t,
                pres_t,
                freq_t,
                rep_t,
                tau_buf,
                cnt_buf,
                cand_keys,
                num_draft,
                vocab_size,
                sched.num_chunks,
                stride_tl_b,
                stride_tl_k,
                dt_t.stride(0),
                stride_bm_b,
                stride_bm_k,
                stride_state_row,
                controls.temperature,
                controls.presence_penalty,
                controls.frequency_penalty,
                controls.repetition_penalty,
                is_ragged=is_ragged,
                has_bitmask=bm_t is not None,
                penalty_state_mode=state_mode,
                has_state_indices=has_idx,
                has_temp_t=has_temp,
                temp_is_scalar=temp_sc,
                has_pres_t=has_pres,
                pres_is_scalar=pres_sc,
                has_freq_t=has_freq,
                freq_is_scalar=freq_sc,
                has_rep_t=has_rep,
                rep_is_scalar=rep_sc,
                block_v=sched.block_v,
                compact_cap=_COMPACT_CAP_CONST,
                num_warps=sched.compact_warps,
            )
            _verify_stage4_top64_kernel[(total_steps,)](
                cand_keys,
                cnt_buf,
                need_k_buf,
                tau_buf,
                dt_t,
                vl_t,
                topk_t,
                topp_t,
                minp_t,
                gmax_buf,
                gsum_buf,
                top_ids,
                top_probs,
                p_draft,
                resolved_buf,
                num_draft,
                vocab_size,
                dt_t.stride(0),
                controls.top_k,
                controls.top_p,
                controls.min_p,
                has_valid_len=vl_t is not None,
                has_topk_t=has_topk,
                topk_is_scalar=topk_sc,
                has_topp_t=has_topp,
                topp_is_scalar=topp_sc,
                has_minp_t=has_minp,
                minp_is_scalar=minp_sc,
                fast_k=_FAST_K_CONST,
                compact_cap=_COMPACT_CAP_CONST,
                num_warps=sched.reduce_warps,
            )
            _verify_stage4b_fallback_kernel[(total_steps,)](
                tl_t,
                dt_t,
                vl_t,
                lo_t,
                bm_t,
                state_t,
                idx_t,
                temp_t,
                topk_t,
                topp_t,
                minp_t,
                pres_t,
                freq_t,
                rep_t,
                argmax_buf,
                gmax_buf,
                gsum_buf,
                resolved_buf,
                p_draft,
                tau_k_buf,
                tie_k_buf,
                tau_p_buf,
                mass_gt_p_buf,
                p_tau_p_buf,
                surv_sum_buf,
                num_draft,
                vocab_size,
                stride_tl_b,
                stride_tl_k,
                dt_t.stride(0),
                stride_bm_b,
                stride_bm_k,
                stride_state_row,
                controls.temperature,
                controls.top_k,
                controls.top_p,
                controls.min_p,
                controls.presence_penalty,
                controls.frequency_penalty,
                controls.repetition_penalty,
                has_valid_len=vl_t is not None,
                is_ragged=is_ragged,
                has_bitmask=bm_t is not None,
                penalty_state_mode=state_mode,
                has_state_indices=has_idx,
                has_temp_t=has_temp,
                temp_is_scalar=temp_sc,
                has_topk_t=has_topk,
                topk_is_scalar=topk_sc,
                has_topp_t=has_topp,
                topp_is_scalar=topp_sc,
                has_minp_t=has_minp,
                minp_is_scalar=minp_sc,
                has_pres_t=has_pres,
                pres_is_scalar=pres_sc,
                has_freq_t=has_freq,
                freq_is_scalar=freq_sc,
                has_rep_t=has_rep,
                rep_is_scalar=rep_sc,
                block_v=sched.fallback_block_v,
                num_warps=sched.fallback_warps,
            )
        _verify_stage5_accept_and_sample_kernel[(batch_size,)](
            dt_t,
            dp_t,
            vl_t,
            temp_t,
            seed_t,
            pos_t,
            top_ids,
            top_probs,
            argmax_buf,
            p_draft,
            resolved_buf,
            out_tokens,
            num_accepted,
            next_token,
            sample_done_buf,
            num_draft,
            vocab_size,
            dt_t.stride(0),
            stride_dp_b,
            stride_dp_k,
            controls.temperature,
            controls.seed,
            controls.pos,
            has_draft_probs=dp_t is not None,
            has_valid_len=vl_t is not None,
            has_temp_t=has_temp,
            temp_is_scalar=temp_sc,
            has_seed_t=has_seed,
            seed_is_scalar=seed_sc,
            has_pos_t=has_pos,
            pos_is_scalar=pos_sc,
            need_stochastic=need_stochastic,
            fast_k=_FAST_K_CONST,
            num_warps=sched.reduce_warps,
        )
        if need_stochastic:
            _verify_stage5b_fallback_sample_kernel[(batch_size,)](
                tl_t,
                dt_t,
                dp_t,
                vl_t,
                lo_t,
                bm_t,
                state_t,
                idx_t,
                temp_t,
                topp_t,
                minp_t,
                pres_t,
                freq_t,
                rep_t,
                seed_t,
                pos_t,
                argmax_buf,
                gmax_buf,
                tau_k_buf,
                tie_k_buf,
                tau_p_buf,
                mass_gt_p_buf,
                p_tau_p_buf,
                surv_sum_buf,
                num_accepted,
                sample_done_buf,
                out_tokens,
                next_token,
                num_draft,
                vocab_size,
                stride_tl_b,
                stride_tl_k,
                dt_t.stride(0),
                stride_dp_b,
                stride_dp_k,
                stride_bm_b,
                stride_bm_k,
                stride_state_row,
                controls.temperature,
                controls.top_p,
                controls.min_p,
                controls.presence_penalty,
                controls.frequency_penalty,
                controls.repetition_penalty,
                controls.seed,
                controls.pos,
                has_draft_probs=dp_t is not None,
                has_valid_len=vl_t is not None,
                is_ragged=is_ragged,
                has_bitmask=bm_t is not None,
                penalty_state_mode=state_mode,
                has_state_indices=has_idx,
                has_temp_t=has_temp,
                temp_is_scalar=temp_sc,
                has_topp_t=has_topp,
                topp_is_scalar=topp_sc,
                has_minp_t=has_minp,
                minp_is_scalar=minp_sc,
                has_pres_t=has_pres,
                pres_is_scalar=pres_sc,
                has_freq_t=has_freq,
                freq_is_scalar=freq_sc,
                has_rep_t=has_rep,
                rep_is_scalar=rep_sc,
                has_seed_t=has_seed,
                seed_is_scalar=seed_sc,
                has_pos_t=has_pos,
                pos_is_scalar=pos_sc,
                block_v=sched.fallback_block_v,
                num_warps=sched.fallback_warps,
            )

    return out_tokens, num_accepted, next_token


__all__ = ["launch_speculative_verify"]
