"""Triton kernels and GPU launcher for stateless histogram-pruned ``top_k_top_p_sample``."""

# Triton JIT kernels use constexpr/layout patterns not modeled by static type stubs.
# ruff: noqa: PLR0915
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

_FAST_K_CONST = tl.constexpr(FAST_TOP_K)
_COMPACT_CAP_CONST = tl.constexpr(COMPACT_CAP)
_HIST_BINS_CONST = tl.constexpr(HIST_BINS)


def _control_meta(
    tensor: torch.Tensor | None,
) -> tuple[torch.Tensor | None, bool, bool]:
    if tensor is None:
        return None, False, True
    flat = tensor.reshape(-1)
    if not flat.is_contiguous():
        flat = flat.contiguous()
    return flat, True, flat.numel() == 1


def _prepare_penalty_state(
    seen_mask: torch.Tensor | None,
    token_counts: torch.Tensor | None,
    state_indices: torch.Tensor | None,
) -> tuple[torch.Tensor | None, int, int, torch.Tensor | None, bool]:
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


@triton.jit
def _sample_stage1_stats_kernel(
    logits_ptr,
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
    vocab_size,
    num_chunks,
    stride_logits_row,
    stride_bitmask_row,
    stride_state_row,
    temp_default,
    pres_default,
    freq_default,
    rep_default,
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
):
    """Stage 1a: pure-bandwidth chunked vocab max, online sum_exp, and argmax key."""
    row = tl.program_id(0)
    chunk_id = tl.program_id(1)
    row_i64 = row.to(tl.int64)

    temp = _load_ctrl_f32(temp_ptr, row, temp_default, has_temp_t, temp_is_scalar)
    eff_t = tl.where(temp > 0.0, temp, 1.0)
    pres_pen = _load_ctrl_f32(pres_ptr, row, pres_default, has_pres_t, pres_is_scalar)
    freq_pen = _load_ctrl_f32(freq_ptr, row, freq_default, has_freq_t, freq_is_scalar)
    rep_pen = _load_ctrl_f32(rep_ptr, row, rep_default, has_rep_t, rep_is_scalar)

    logits_row_ptr = logits_ptr + row_i64 * stride_logits_row
    bitmask_row_ptr = bitmask_ptr + row_i64 * stride_bitmask_row if has_bitmask else bitmask_ptr
    if penalty_state_mode != 0:
        slot = tl.load(state_indices_ptr + row_i64).to(tl.int64) if has_state_indices else row_i64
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
            logits_row_ptr,
            offs,
            valid,
            slot_active,
            0,
            pres_pen,
            freq_pen,
            rep_pen,
            eff_t,
            has_bitmask=has_bitmask,
            penalty_state_mode=penalty_state_mode,
            has_intra_round=False,
        )
        tile_max = tl.max(z, axis=0)
        if tile_max > -float("inf"):
            if tile_max >= chunk_max:
                tile_keys = _pack_topk_keys(z, offs, valid & (z == tile_max))
                best_key = tl.maximum(best_key, tl.max(tile_keys, axis=0))
            new_max = tl.maximum(chunk_max, tile_max)
            prev_scale = tl.where(chunk_max > -float("inf"), tl.exp(chunk_max - new_max), 0.0)
            tile_sum = tl.sum(tl.where(z > -float("inf"), tl.exp(z - new_max), 0.0), axis=0)
            chunk_sum = chunk_sum * prev_scale + tile_sum
            chunk_max = new_max

    out_slot = row_i64 * num_chunks + chunk_id.to(tl.int64)
    tl.store(chunk_max_ptr + out_slot, chunk_max)
    tl.store(chunk_sum_ptr + out_slot, chunk_sum)
    tl.store(chunk_arg_ptr + out_slot, best_key.to(tl.int64, bitcast=True))


@triton.jit
def _sample_stage1_reduce_kernel(
    chunk_max_ptr,
    chunk_sum_ptr,
    chunk_arg_ptr,
    temp_ptr,
    out_ids_ptr,
    out_probs_ptr,
    gmax_ptr,
    gsum_ptr,
    top1_id_ptr,
    hist_ptr,
    cnt_ptr,
    tau_ptr,
    resolved_ptr,
    num_chunks,
    temp_default,
    has_temp_t: tl.constexpr,
    temp_is_scalar: tl.constexpr,
    need_stochastic: tl.constexpr,
    hist_bins: tl.constexpr,
):
    """Stage 1b: combine chunk stats, resolve greedy/all-masked rows, and zero hist/cnt."""
    row = tl.program_id(0)
    row_i64 = row.to(tl.int64)
    row_c_base = row_i64 * num_chunks

    g_max = tl.cast(-float("inf"), tl.float32)
    g_sum = tl.cast(0.0, tl.float32)
    best_key = tl.cast(0, tl.uint64)

    for c in range(num_chunks):
        cm = tl.load(chunk_max_ptr + row_c_base + c)
        cs = tl.load(chunk_sum_ptr + row_c_base + c)
        ck = tl.load(chunk_arg_ptr + row_c_base + c).to(tl.uint64, bitcast=True)
        if cm > -float("inf"):
            nm = tl.maximum(g_max, cm)
            ps = tl.where(g_max > -float("inf"), tl.exp(g_max - nm), 0.0)
            g_sum = g_sum * ps + cs * tl.exp(cm - nm)
            g_max = nm
            best_key = tl.maximum(best_key, ck)

    top1_id = (
        (tl.cast(0xFFFFFFFF, tl.uint32) - (best_key & 0xFFFFFFFF).to(tl.uint32)).to(tl.int32)
        if best_key != tl.cast(0, tl.uint64)
        else tl.cast(0, tl.int32)
    )
    temp = _load_ctrl_f32(temp_ptr, row, temp_default, has_temp_t, temp_is_scalar)

    if (g_max == -float("inf")) | (g_sum <= 0.0):
        tl.store(out_ids_ptr + row_i64, tl.cast(0, tl.int64))
        tl.store(out_probs_ptr + row_i64, tl.cast(0.0, tl.float32))
        if need_stochastic:
            tl.store(tau_ptr + row_i64, tl.cast(float("inf"), tl.float32))
            tl.store(resolved_ptr + row_i64, tl.cast(1, tl.int32))
        return

    if temp <= 0.0:
        tl.store(out_ids_ptr + row_i64, top1_id.to(tl.int64))
        tl.store(out_probs_ptr + row_i64, 1.0 / g_sum)
        if need_stochastic:
            tl.store(tau_ptr + row_i64, tl.cast(float("inf"), tl.float32))
            tl.store(resolved_ptr + row_i64, tl.cast(1, tl.int32))
        return

    if need_stochastic:
        tl.store(gmax_ptr + row_i64, g_max)
        tl.store(gsum_ptr + row_i64, g_sum)
        tl.store(top1_id_ptr + row_i64, top1_id)
        tl.store(cnt_ptr + row_i64, tl.cast(0, tl.int32))
        tl.store(resolved_ptr + row_i64, tl.cast(0, tl.int32))
        offs_h = tl.arange(0, hist_bins)
        tl.store(hist_ptr + row_i64 * hist_bins + offs_h, tl.zeros([hist_bins], dtype=tl.int32))


@triton.jit
def _sample_stage2_hist_kernel(
    logits_ptr,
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
    vocab_size,
    num_chunks,
    stride_logits_row,
    stride_bitmask_row,
    stride_state_row,
    temp_default,
    pres_default,
    freq_default,
    rep_default,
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
    """Stage 2a: L2-hot 64-bin piecewise gap histogram for unresolved stochastic rows."""
    row = tl.program_id(0)
    chunk_id = tl.program_id(1)
    row_i64 = row.to(tl.int64)
    if tl.load(resolved_ptr + row_i64) != 0:
        return

    g_max = tl.load(gmax_ptr + row_i64)
    temp = _load_ctrl_f32(temp_ptr, row, temp_default, has_temp_t, temp_is_scalar)
    eff_t = tl.where(temp > 0.0, temp, 1.0)
    pres_pen = _load_ctrl_f32(pres_ptr, row, pres_default, has_pres_t, pres_is_scalar)
    freq_pen = _load_ctrl_f32(freq_ptr, row, freq_default, has_freq_t, freq_is_scalar)
    rep_pen = _load_ctrl_f32(rep_ptr, row, rep_default, has_rep_t, rep_is_scalar)

    logits_row_ptr = logits_ptr + row_i64 * stride_logits_row
    bitmask_row_ptr = bitmask_ptr + row_i64 * stride_bitmask_row if has_bitmask else bitmask_ptr
    if penalty_state_mode != 0:
        slot = tl.load(state_indices_ptr + row_i64).to(tl.int64) if has_state_indices else row_i64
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
            logits_row_ptr,
            offs,
            valid,
            slot_active,
            0,
            pres_pen,
            freq_pen,
            rep_pen,
            eff_t,
            has_bitmask=has_bitmask,
            penalty_state_mode=penalty_state_mode,
            has_intra_round=False,
        )
        fin = valid & (z > -float("inf"))
        b = _gap_to_hist_bin(g_max - z)
        h += tl.histogram(b, hist_bins, mask=fin)

    offs_h = tl.arange(0, hist_bins)
    tl.atomic_add(hist_ptr + row_i64 * hist_bins + offs_h, h)


@triton.jit
def _sample_stage2_select_tau_kernel(
    hist_ptr,
    gmax_ptr,
    topk_ptr,
    resolved_ptr,
    tau_ptr,
    need_k_ptr,
    vocab_size,
    topk_default,
    has_topk_t: tl.constexpr,
    topk_is_scalar: tl.constexpr,
    fast_k: tl.constexpr,
    compact_cap: tl.constexpr,
    hist_bins: tl.constexpr,
):
    """Stage 2b: pick exact compaction cutoff ``tau`` from the 64-bin gap histogram."""
    row = tl.program_id(0)
    row_i64 = row.to(tl.int64)
    if tl.load(resolved_ptr + row_i64) != 0:
        return
    offs_h = tl.arange(0, hist_bins)
    h = tl.load(hist_ptr + row_i64 * hist_bins + offs_h)
    g_max = tl.load(gmax_ptr + row_i64)
    top_k = _load_ctrl_i64(topk_ptr, row, topk_default, has_topk_t, topk_is_scalar)
    tau, need_k = _select_compact_tau(
        h, g_max, vocab_size, top_k, fast_k=fast_k, compact_cap=compact_cap
    )
    tl.store(tau_ptr + row_i64, tau)
    tl.store(need_k_ptr + row_i64, need_k)


@triton.jit
def _sample_stage3_compact_kernel(
    logits_ptr,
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
    vocab_size,
    num_chunks,
    stride_logits_row,
    stride_bitmask_row,
    stride_state_row,
    temp_default,
    pres_default,
    freq_default,
    rep_default,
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
    """Stage 3: L2-hot compaction of tokens with ``z >= tau`` into ``cand_keys[row, 0..255]``."""
    row = tl.program_id(0)
    chunk_id = tl.program_id(1)
    row_i64 = row.to(tl.int64)
    tau = tl.load(tau_ptr + row_i64)
    if tau == float("inf"):
        return

    temp = _load_ctrl_f32(temp_ptr, row, temp_default, has_temp_t, temp_is_scalar)
    eff_t = tl.where(temp > 0.0, temp, 1.0)
    pres_pen = _load_ctrl_f32(pres_ptr, row, pres_default, has_pres_t, pres_is_scalar)
    freq_pen = _load_ctrl_f32(freq_ptr, row, freq_default, has_freq_t, freq_is_scalar)
    rep_pen = _load_ctrl_f32(rep_ptr, row, rep_default, has_rep_t, rep_is_scalar)

    logits_row_ptr = logits_ptr + row_i64 * stride_logits_row
    bitmask_row_ptr = bitmask_ptr + row_i64 * stride_bitmask_row if has_bitmask else bitmask_ptr
    if penalty_state_mode != 0:
        slot = tl.load(state_indices_ptr + row_i64).to(tl.int64) if has_state_indices else row_i64
        slot_active = slot >= 0
        safe_slot = tl.where(slot >= 0, slot, 0)
        state_row_ptr = state_ptr + safe_slot * stride_state_row
    else:
        slot_active = False
        state_row_ptr = state_ptr

    total_tiles = tl.cdiv(vocab_size, block_v)
    t_start, t_end = splitk_tile_bounds(total_tiles, chunk_id, num_chunks)
    cand_row_ptr = cand_keys_ptr + row_i64 * compact_cap

    for tile_idx in range(t_start, t_end):
        offs = tile_idx * block_v + tl.arange(0, block_v)
        valid = offs < vocab_size
        z = _load_penalized_scaled_tile(
            logits_row_ptr,
            bitmask_row_ptr,
            state_row_ptr,
            logits_row_ptr,
            offs,
            valid,
            slot_active,
            0,
            pres_pen,
            freq_pen,
            rep_pen,
            eff_t,
            has_bitmask=has_bitmask,
            penalty_state_mode=penalty_state_mode,
            has_intra_round=False,
        )
        hit = valid & (z > -float("inf")) & (z >= tau)
        n_hit = tl.sum(hit.to(tl.int32), axis=0)
        if n_hit > 0:
            base_idx = tl.atomic_add(cnt_ptr + row_i64, n_hit)
            rank = tl.cumsum(hit.to(tl.int32), axis=0) - 1
            pos = base_idx + rank
            ok = hit & (pos < compact_cap)
            keys = _pack_topk_keys(z, offs, hit)
            tl.store(cand_row_ptr + pos.to(tl.int64), keys.to(tl.int64, bitcast=True), mask=ok)


@triton.jit
def _sample_stage4_sample256_kernel(
    cand_keys_ptr,
    cnt_ptr,
    need_k_ptr,
    tau_ptr,
    gmax_ptr,
    gsum_ptr,
    topk_ptr,
    topp_ptr,
    minp_ptr,
    seed_ptr,
    pos_ptr,
    out_ids_ptr,
    out_probs_ptr,
    resolved_ptr,
    vocab_size,
    topk_default,
    topp_default,
    minp_default,
    seed_default,
    pos_default,
    has_topk_t: tl.constexpr,
    topk_is_scalar: tl.constexpr,
    has_topp_t: tl.constexpr,
    topp_is_scalar: tl.constexpr,
    has_minp_t: tl.constexpr,
    minp_is_scalar: tl.constexpr,
    has_seed_t: tl.constexpr,
    seed_is_scalar: tl.constexpr,
    has_pos_t: tl.constexpr,
    pos_is_scalar: tl.constexpr,
    fast_k: tl.constexpr,
    compact_cap: tl.constexpr,
):
    """Stage 4: single ``tl.topk(256, 64)`` over compacted candidates, filter, and sample."""
    row = tl.program_id(0)
    row_i64 = row.to(tl.int64)
    if tl.load(resolved_ptr + row_i64) != 0:
        return
    if tl.load(tau_ptr + row_i64) == float("inf"):
        return

    actual_cnt = tl.load(cnt_ptr + row_i64)
    need_k = tl.load(need_k_ptr + row_i64)
    if (actual_cnt <= 0) | (actual_cnt > compact_cap) | (actual_cnt < need_k):
        return

    offs_c = tl.arange(0, compact_cap)
    cand_keys = tl.load(
        cand_keys_ptr + row_i64 * compact_cap + offs_c,
        mask=offs_c < actual_cnt,
        other=0,
    ).to(tl.uint64, bitcast=True)
    top_keys = tl.topk(cand_keys, fast_k, descending=True)
    vals, ids, finite_k = _unpack_topk_keys(top_keys)

    g_max = tl.load(gmax_ptr + row_i64)
    g_sum = tl.load(gsum_ptr + row_i64)
    top_k = _load_ctrl_i64(topk_ptr, row, topk_default, has_topk_t, topk_is_scalar)
    top_p = _load_ctrl_f32(topp_ptr, row, topp_default, has_topp_t, topp_is_scalar)
    min_p = _load_ctrl_f32(minp_ptr, row, minp_default, has_minp_t, minp_is_scalar)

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
        seed = _load_ctrl_i64(seed_ptr, row, seed_default, has_seed_t, seed_is_scalar)
        pos = _load_ctrl_i64(pos_ptr, row, pos_default, has_pos_t, pos_is_scalar)
        u_samp, _u_acc = _philox_uniform_lanes(seed, pos)
        tok, prob = _sample_top64_ascending(ids, probs_filt, u_samp, fast_k=fast_k)
        tl.store(out_ids_ptr + row_i64, tok)
        tl.store(out_probs_ptr + row_i64, prob)
        tl.store(resolved_ptr + row_i64, tl.cast(1, tl.int32))


@triton.jit
def _sample_stage5_fallback_kernel(
    logits_ptr,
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
    top1_id_ptr,
    resolved_ptr,
    out_ids_ptr,
    out_probs_ptr,
    vocab_size,
    stride_logits_row,
    stride_bitmask_row,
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
    has_seed_t: tl.constexpr,
    seed_is_scalar: tl.constexpr,
    has_pos_t: tl.constexpr,
    pos_is_scalar: tl.constexpr,
    block_v: tl.constexpr,
):
    """Guarded Stage 5: exact binary-search threshold & CDF sample for unresolved rows."""
    row = tl.program_id(0)
    row_i64 = row.to(tl.int64)
    if tl.load(resolved_ptr + row_i64) != 0:
        return

    g_max = tl.load(gmax_ptr + row_i64)
    g_sum = tl.load(gsum_ptr + row_i64)
    top1_id = tl.load(top1_id_ptr + row_i64)

    temp = _load_ctrl_f32(temp_ptr, row, temp_default, has_temp_t, temp_is_scalar)
    eff_t = tl.where(temp > 0.0, temp, 1.0)
    top_k = _load_ctrl_i64(topk_ptr, row, topk_default, has_topk_t, topk_is_scalar)
    top_p = _load_ctrl_f32(topp_ptr, row, topp_default, has_topp_t, topp_is_scalar)
    min_p = _load_ctrl_f32(minp_ptr, row, minp_default, has_minp_t, minp_is_scalar)
    pres_pen = _load_ctrl_f32(pres_ptr, row, pres_default, has_pres_t, pres_is_scalar)
    freq_pen = _load_ctrl_f32(freq_ptr, row, freq_default, has_freq_t, freq_is_scalar)
    rep_pen = _load_ctrl_f32(rep_ptr, row, rep_default, has_rep_t, rep_is_scalar)

    logits_row_ptr = logits_ptr + row_i64 * stride_logits_row
    bitmask_row_ptr = bitmask_ptr + row_i64 * stride_bitmask_row if has_bitmask else bitmask_ptr
    if penalty_state_mode != 0:
        slot = tl.load(state_indices_ptr + row_i64).to(tl.int64) if has_state_indices else row_i64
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
        logits_row_ptr,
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
        z = _load_penalized_scaled_tile(
            logits_row_ptr,
            bitmask_row_ptr,
            state_row_ptr,
            logits_row_ptr,
            offs,
            valid,
            slot_active,
            0,
            pres_pen,
            freq_pen,
            rep_pen,
            eff_t,
            has_bitmask=has_bitmask,
            penalty_state_mode=penalty_state_mode,
            has_intra_round=False,
        )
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
        tile_w_sum = tl.sum(w_tile, axis=0)
        if tile_w_sum > 0.0:
            total_w += tile_w_sum
            pos_mask = keep & (w_tile > 0.0)
            tile_last = tl.max(tl.where(pos_mask, offs, -1), axis=0)
            if tile_last >= 0:
                last_id = tile_last
                last_w = tl.sum(tl.where(offs == tile_last, w_tile, 0.0), axis=0)

    if total_w <= 0.0:
        tl.store(out_ids_ptr + row_i64, top1_id.to(tl.int64))
        tl.store(out_probs_ptr + row_i64, tl.cast(1.0, tl.float32))
        return

    seed = _load_ctrl_i64(seed_ptr, row, seed_default, has_seed_t, seed_is_scalar)
    pos = _load_ctrl_i64(pos_ptr, row, pos_default, has_pos_t, pos_is_scalar)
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
            z = _load_penalized_scaled_tile(
                logits_row_ptr,
                bitmask_row_ptr,
                state_row_ptr,
                logits_row_ptr,
                offs,
                valid,
                slot_active,
                0,
                pres_pen,
                freq_pen,
                rep_pen,
                eff_t,
                has_bitmask=has_bitmask,
                penalty_state_mode=penalty_state_mode,
                has_intra_round=False,
            )
            _keep_b, w_tile, eq_k_seen, eq_p_seen = _stage3_tile_keep_mask(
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


def _is_static_greedy(controls: ValidatedSamplingControls) -> bool:
    return controls.temperature_tensor is None and controls.temperature <= 0.0


def launch_top_k_top_p_sample(
    logits: torch.Tensor,
    controls: ValidatedSamplingControls,
    *,
    seen_mask: torch.Tensor | None,
    token_counts: torch.Tensor | None,
    state_indices: torch.Tensor | None,
    token_bitmask: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch histogram-pruned (+ guarded binary-search fallback) Triton sampling on GPU."""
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
    stride_bitmask_row = 0
    if token_bitmask is not None:
        flat_bitmask = token_bitmask.reshape(num_rows, -1)
        if flat_bitmask.stride(-1) != 1:
            flat_bitmask = flat_bitmask.contiguous()
        stride_bitmask_row = flat_bitmask.stride(0)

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

    target = AcceleratorTarget.from_device(device)
    sm_count = device_sm_count(device)
    sched = select_sampling_schedule(
        target, num_rows=num_rows, vocab_size=vocab_size, sm_count=sm_count
    )
    need_stochastic = not _is_static_greedy(controls)

    chunk_max = torch.empty((num_rows, sched.num_chunks), device=device, dtype=torch.float32)
    chunk_sum = torch.empty((num_rows, sched.num_chunks), device=device, dtype=torch.float32)
    chunk_arg = torch.empty((num_rows, sched.num_chunks), device=device, dtype=torch.int64)
    out_ids = torch.empty((num_rows,), device=device, dtype=torch.int64)
    out_probs = torch.empty((num_rows,), device=device, dtype=torch.float32)

    if need_stochastic:
        gmax_buf = torch.empty((num_rows,), device=device, dtype=torch.float32)
        gsum_buf = torch.empty((num_rows,), device=device, dtype=torch.float32)
        top1_buf = torch.empty((num_rows,), device=device, dtype=torch.int32)
        hist_buf = torch.empty((num_rows, HIST_BINS), device=device, dtype=torch.int32)
        cnt_buf = torch.empty((num_rows,), device=device, dtype=torch.int32)
        tau_buf = torch.empty((num_rows,), device=device, dtype=torch.float32)
        need_k_buf = torch.empty((num_rows,), device=device, dtype=torch.int32)
        cand_keys = torch.empty((num_rows, COMPACT_CAP), device=device, dtype=torch.int64)
        resolved_buf = torch.empty((num_rows,), device=device, dtype=torch.int32)
    else:
        gmax_buf = gsum_buf = top1_buf = hist_buf = None
        cnt_buf = tau_buf = need_k_buf = cand_keys = resolved_buf = None

    with device_context(device):
        _sample_stage1_stats_kernel[(num_rows, sched.num_chunks)](
            flat_logits,
            flat_bitmask,
            state_t,
            idx_t,
            temp_t,
            pres_t,
            freq_t,
            rep_t,
            chunk_max,
            chunk_sum,
            chunk_arg,
            vocab_size,
            sched.num_chunks,
            flat_logits.stride(0),
            stride_bitmask_row,
            stride_state_row,
            controls.temperature,
            controls.presence_penalty,
            controls.frequency_penalty,
            controls.repetition_penalty,
            has_bitmask=flat_bitmask is not None,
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
            num_warps=sched.stage1_warps,
        )
        _sample_stage1_reduce_kernel[(num_rows,)](
            chunk_max,
            chunk_sum,
            chunk_arg,
            temp_t,
            out_ids,
            out_probs,
            gmax_buf,
            gsum_buf,
            top1_buf,
            hist_buf,
            cnt_buf,
            tau_buf,
            resolved_buf,
            sched.num_chunks,
            controls.temperature,
            has_temp_t=has_temp,
            temp_is_scalar=temp_sc,
            need_stochastic=need_stochastic,
            hist_bins=_HIST_BINS_CONST,
            num_warps=sched.reduce_warps,
        )
        if need_stochastic:
            _sample_stage2_hist_kernel[(num_rows, sched.num_chunks)](
                flat_logits,
                flat_bitmask,
                state_t,
                idx_t,
                temp_t,
                pres_t,
                freq_t,
                rep_t,
                gmax_buf,
                resolved_buf,
                hist_buf,
                vocab_size,
                sched.num_chunks,
                flat_logits.stride(0),
                stride_bitmask_row,
                stride_state_row,
                controls.temperature,
                controls.presence_penalty,
                controls.frequency_penalty,
                controls.repetition_penalty,
                has_bitmask=flat_bitmask is not None,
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
            _sample_stage2_select_tau_kernel[(num_rows,)](
                hist_buf,
                gmax_buf,
                topk_t,
                resolved_buf,
                tau_buf,
                need_k_buf,
                vocab_size,
                controls.top_k,
                has_topk_t=has_topk,
                topk_is_scalar=topk_sc,
                fast_k=_FAST_K_CONST,
                compact_cap=_COMPACT_CAP_CONST,
                hist_bins=_HIST_BINS_CONST,
                num_warps=sched.reduce_warps,
            )
            _sample_stage3_compact_kernel[(num_rows, sched.num_chunks)](
                flat_logits,
                flat_bitmask,
                state_t,
                idx_t,
                temp_t,
                pres_t,
                freq_t,
                rep_t,
                tau_buf,
                cnt_buf,
                cand_keys,
                vocab_size,
                sched.num_chunks,
                flat_logits.stride(0),
                stride_bitmask_row,
                stride_state_row,
                controls.temperature,
                controls.presence_penalty,
                controls.frequency_penalty,
                controls.repetition_penalty,
                has_bitmask=flat_bitmask is not None,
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
            _sample_stage4_sample256_kernel[(num_rows,)](
                cand_keys,
                cnt_buf,
                need_k_buf,
                tau_buf,
                gmax_buf,
                gsum_buf,
                topk_t,
                topp_t,
                minp_t,
                seed_t,
                pos_t,
                out_ids,
                out_probs,
                resolved_buf,
                vocab_size,
                controls.top_k,
                controls.top_p,
                controls.min_p,
                controls.seed,
                controls.pos,
                has_topk_t=has_topk,
                topk_is_scalar=topk_sc,
                has_topp_t=has_topp,
                topp_is_scalar=topp_sc,
                has_minp_t=has_minp,
                minp_is_scalar=minp_sc,
                has_seed_t=has_seed,
                seed_is_scalar=seed_sc,
                has_pos_t=has_pos,
                pos_is_scalar=pos_sc,
                fast_k=_FAST_K_CONST,
                compact_cap=_COMPACT_CAP_CONST,
                num_warps=sched.reduce_warps,
            )
            _sample_stage5_fallback_kernel[(num_rows,)](
                flat_logits,
                flat_bitmask,
                state_t,
                idx_t,
                temp_t,
                topk_t,
                topp_t,
                minp_t,
                pres_t,
                freq_t,
                rep_t,
                seed_t,
                pos_t,
                gmax_buf,
                gsum_buf,
                top1_buf,
                resolved_buf,
                out_ids,
                out_probs,
                vocab_size,
                flat_logits.stride(0),
                stride_bitmask_row,
                stride_state_row,
                controls.temperature,
                controls.top_k,
                controls.top_p,
                controls.min_p,
                controls.presence_penalty,
                controls.frequency_penalty,
                controls.repetition_penalty,
                controls.seed,
                controls.pos,
                has_bitmask=flat_bitmask is not None,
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
                has_seed_t=has_seed,
                seed_is_scalar=seed_sc,
                has_pos_t=has_pos,
                pos_is_scalar=pos_sc,
                block_v=sched.fallback_block_v,
                num_warps=sched.fallback_warps,
            )

    return out_ids.reshape(leading), out_probs.reshape(leading)


__all__ = ["launch_top_k_top_p_sample"]
