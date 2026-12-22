"""Shared 2-pass histogram-pruned Triton vocab pipeline for sampling and speculative verify."""

# Triton JIT kernels use constexpr/layout patterns not modeled by static type stubs.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false
# pyright: reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false
# pyright: reportOperatorIssue=false, reportReturnType=false

from __future__ import annotations

import triton
import triton.language as tl

from piper_kernels._triton.primitives import pack_f32_topk_key, splitk_tile_bounds

from ._primitives import (
    _filter_top64_distribution,
    _load_compacted_top64,
    _load_ctrl_f32,
    _load_ctrl_i64,
    _load_draft_id_i32,
    _load_draft_prob_i32,
    _load_penalized_scaled_tile,
    _load_top64_draft_probs,
    _merge_chunk_histograms,
    _philox_uniform_lanes,
    _reduce_chunk_max_and_argmax,
    _resolve_draft_prob_row_ptrs,
    _resolve_seq_len,
    _resolve_step_context,
    _sample_top64_ascending,
    _select_compact_tau_and_brackets,
    _shift_update_chunk_hist,
    _snap_hist_anchor,
)


@triton.jit
def sampling_vocab_stats_kernel(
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
    chunk_anchor_ptr,
    chunk_hist_ptr,
    num_draft,
    vocab_size,
    num_chunks,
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
    logit_scale,
    logit_softcap,
    is_verify: tl.constexpr,
    has_valid_len: tl.constexpr,
    is_ragged: tl.constexpr,
    has_bitmask: tl.constexpr,
    penalty_state_mode: tl.constexpr,
    has_state_indices: tl.constexpr,
    need_sum_exp: tl.constexpr,
    need_hist: tl.constexpr,
    block_v: tl.constexpr,
    hist_bins: tl.constexpr,
    bin_scale: tl.constexpr,
):
    """Chunked vocab max, online sum_exp, argmax key, and shift-anchored gap histogram."""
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
        is_verify=is_verify,
        is_ragged=is_ragged,
        has_bitmask=has_bitmask,
        penalty_state_mode=penalty_state_mode,
        has_state_indices=has_state_indices,
    )

    total_tiles = tl.cdiv(vocab_size, block_v)
    t_start, t_end = splitk_tile_bounds(total_tiles, chunk_id, num_chunks)

    chunk_max = tl.cast(-float("inf"), tl.float32)
    chunk_sum = tl.cast(0.0, tl.float32)
    best_key = tl.cast(0, tl.uint64)
    anchor = tl.cast(-float("inf"), tl.float32)
    h = tl.zeros([hist_bins], dtype=tl.int32)
    offs_h = tl.arange(0, hist_bins)

    for tile_idx in range(t_start, t_end):
        z, offs, valid = _load_penalized_scaled_tile(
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
            logit_scale,
            logit_softcap,
            has_bitmask=has_bitmask,
            penalty_state_mode=penalty_state_mode,
            has_intra_round=is_verify,
            block_v=block_v,
        )
        tile_max = tl.max(z)
        if tile_max > -float("inf"):
            if tile_max >= chunk_max:
                tile_arg = tl.min(tl.where(valid & (z == tile_max), offs, vocab_size))
                best_key = tl.maximum(best_key, pack_f32_topk_key(tile_max, tile_arg))
            if need_sum_exp:
                new_max = tl.maximum(chunk_max, tile_max)
                prev_scale = tl.where(chunk_max > -float("inf"), tl.exp(chunk_max - new_max), 0.0)
                tile_sum = tl.sum(tl.where(z > -float("inf"), tl.exp(z - new_max), 0.0))
                chunk_sum = chunk_sum * prev_scale + tile_sum
                chunk_max = new_max
            else:
                chunk_max = tl.maximum(chunk_max, tile_max)

            if need_hist:
                h, anchor = _shift_update_chunk_hist(
                    h,
                    anchor,
                    tile_max,
                    z,
                    valid,
                    block_v=block_v,
                    hist_bins=hist_bins,
                    bin_scale=bin_scale,
                )

    out_slot = step_flat.to(tl.int64) * num_chunks + chunk_id.to(tl.int64)
    tl.store(chunk_max_ptr + out_slot, chunk_max)
    if need_sum_exp:
        tl.store(chunk_sum_ptr + out_slot, chunk_sum)
    tl.store(chunk_arg_ptr + out_slot, best_key.to(tl.int64, bitcast=True))
    if need_hist:
        tl.store(chunk_anchor_ptr + out_slot, anchor)
        tl.store(chunk_hist_ptr + out_slot * hist_bins + offs_h, h)


@triton.jit
def _emit_verify_reduce_one_hot(
    draft_tokens_ptr,
    dp_row_ptr,
    dpi_row_ptr,
    p_draft_ptr,
    top_q_ptr,
    tau_ptr,
    resolved_ptr,
    b_i64,
    s_i64,
    j,
    seq_len,
    top1_id,
    dt_loaded,
    q_dt_loaded,
    num_draft,
    vocab_size,
    num_cand,
    stride_dt_b,
    draft_probs_mode: tl.constexpr,
    fast_k: tl.constexpr,
):
    """Emit 1-pass verify early exit when top-1 alone absorbs the filtered distribution."""
    if j < seq_len:
        dt = (
            dt_loaded
            if draft_probs_mode != 0
            else _load_draft_id_i32(draft_tokens_ptr + b_i64 * stride_dt_b, j, vocab_size)
        )
        p_dt = tl.where(dt == top1_id, tl.cast(1.0, tl.float32), tl.cast(0.0, tl.float32))
        tl.store(p_draft_ptr + b_i64 * num_draft + j, p_dt)
        if draft_probs_mode != 0:  # noqa: SIM102 - keep constexpr guard outer
            if j > 0:
                q_ag = (
                    q_dt_loaded
                    if dt == top1_id
                    else _load_draft_prob_i32(
                        dp_row_ptr,
                        dpi_row_ptr,
                        top1_id,
                        num_cand,
                        draft_probs_mode=draft_probs_mode,
                    )
                )
                tl.store(top_q_ptr + s_i64 * fast_k, q_ag)
    tl.store(tau_ptr + s_i64, tl.cast(float("inf"), tl.float32))
    # resolved=3 signals a 1-hot distribution at argmax_ptr[s_i64].
    tl.store(resolved_ptr + s_i64, tl.cast(3, tl.int32))


@triton.jit
def sampling_vocab_reduce_kernel(
    chunk_max_ptr,
    chunk_sum_ptr,
    chunk_arg_ptr,
    chunk_anchor_ptr,
    chunk_hist_ptr,
    draft_tokens_ptr,
    draft_probs_ptr,
    draft_prob_indices_ptr,
    valid_len_ptr,
    temp_ptr,
    topk_ptr,
    topp_ptr,
    minp_ptr,
    out_ids_ptr,
    out_probs_ptr,
    argmax_ptr,
    p_draft_ptr,
    q_draft_ptr,
    top_q_ptr,
    gmax_ptr,
    gsum_ptr,
    cnt_ptr,
    tau_ptr,
    fb_bounds_ptr,
    resolved_ptr,
    num_draft,
    vocab_size,
    num_chunks,
    num_cand,
    stride_dt_b,
    stride_dp_b,
    stride_dp_k,
    stride_dpi_b,
    stride_dpi_k,
    ctrl_row_mask,
    temp_default,
    topk_default,
    topp_default,
    minp_default,
    is_verify: tl.constexpr,
    draft_probs_mode: tl.constexpr,
    has_valid_len: tl.constexpr,
    need_stochastic: tl.constexpr,
    need_sum_exp: tl.constexpr,
    fast_k: tl.constexpr,
    compact_cap: tl.constexpr,
    hist_bins: tl.constexpr,
    bin_scale: tl.constexpr,
    max_chunks: tl.constexpr,
    chunk_tile: tl.constexpr,
):
    """Vectorized chunk reduce, resolve greedy/masked rows, merge hist & select tau."""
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
    cm, c_valid, g_max, top1_id = _reduce_chunk_max_and_argmax(
        chunk_max_ptr, chunk_arg_ptr, row_c_base, num_chunks, max_chunks=max_chunks
    )
    if need_sum_exp:
        offs_c = tl.arange(0, max_chunks)
        cs = tl.load(chunk_sum_ptr + row_c_base + offs_c, mask=c_valid, other=0.0)
        g_sum = tl.sum(
            tl.where(c_valid & (cm > -float("inf")), cs * tl.exp(cm - g_max), 0.0), axis=0
        )
    else:
        g_sum = tl.cast(0.0, tl.float32)

    dp_row_ptr = draft_probs_ptr
    dpi_row_ptr = draft_prob_indices_ptr if draft_probs_mode == 2 else draft_probs_ptr
    dt_loaded = tl.cast(-1, tl.int32)
    q_dt_loaded = tl.cast(0.0, tl.float32)
    if is_verify:
        tl.store(argmax_ptr + s_i64, top1_id)
        if need_stochastic:
            temp = _load_ctrl_f32(temp_ptr, b, ctrl_row_mask, 0, temp_default)
            is_empty = (g_max == -float("inf")) | (g_sum <= 0.0)
            if is_empty | (temp <= 0.0):
                if j < seq_len:
                    tl.store(p_draft_ptr + b_i64 * num_draft + j, tl.cast(0.0, tl.float32))
                    if draft_probs_mode != 0:
                        tl.store(q_draft_ptr + b_i64 * num_draft + j, tl.cast(0.0, tl.float32))
                tl.store(tau_ptr + s_i64, tl.cast(float("inf"), tl.float32))
                # resolved=2 marks an all-masked (-inf) step so verify accept emits token 0 safely.
                res_code = tl.where(is_empty, tl.cast(2, tl.int32), tl.cast(1, tl.int32))
                tl.store(resolved_ptr + s_i64, res_code)
                return
            if draft_probs_mode != 0:  # noqa: SIM102 - keep constexpr guard outer
                if j < seq_len:
                    dp_row_ptr, dpi_row_ptr = _resolve_draft_prob_row_ptrs(
                        draft_probs_ptr,
                        draft_prob_indices_ptr,
                        b_i64,
                        j.to(tl.int64),
                        stride_dp_b,
                        stride_dp_k,
                        stride_dpi_b,
                        stride_dpi_k,
                        draft_probs_mode=draft_probs_mode,
                    )
                    dt_loaded = _load_draft_id_i32(
                        draft_tokens_ptr + b_i64 * stride_dt_b, j, vocab_size
                    )
                    q_dt_loaded = _load_draft_prob_i32(
                        dp_row_ptr,
                        dpi_row_ptr,
                        dt_loaded,
                        num_cand,
                        draft_probs_mode=draft_probs_mode,
                    )
                    tl.store(q_draft_ptr + b_i64 * num_draft + j, q_dt_loaded)
    else:
        temp = _load_ctrl_f32(temp_ptr, b, ctrl_row_mask, 0, temp_default)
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
            tl.store(argmax_ptr + s_i64, top1_id)

    if need_stochastic:
        top_k = _load_ctrl_i64(topk_ptr, b, ctrl_row_mask, 1, topk_default)
        top_p = _load_ctrl_f32(topp_ptr, b, ctrl_row_mask, 2, topp_default)
        min_p = _load_ctrl_f32(minp_ptr, b, ctrl_row_mask, 3, minp_default)
        eff_k = tl.where((top_k <= 0) | (top_k >= vocab_size), vocab_size, top_k)

        # 1-pass early exit: if top-1 alone provably meets top_p or eliminates all other tokens
        # via min_p (or top_k == 1), skip Pass 2 compaction and top-64 filtering completely.
        top_p_one = (top_p < 1.0) & ((top_p <= 0.0) | (top_p * g_sum * (1.0 + 1e-5) <= 1.0))
        min_p_one = (min_p > 0.0) & ((g_sum - 1.0) < (min_p * (1.0 - 1e-4) - 1e-5))
        if (eff_k == 1) | top_p_one | min_p_one:
            if is_verify:
                _emit_verify_reduce_one_hot(
                    draft_tokens_ptr,
                    dp_row_ptr,
                    dpi_row_ptr,
                    p_draft_ptr,
                    top_q_ptr,
                    tau_ptr,
                    resolved_ptr,
                    b_i64,
                    s_i64,
                    j,
                    seq_len,
                    top1_id,
                    dt_loaded,
                    q_dt_loaded,
                    num_draft,
                    vocab_size,
                    num_cand,
                    stride_dt_b,
                    draft_probs_mode=draft_probs_mode,
                    fast_k=fast_k,
                )
            else:
                tl.store(out_ids_ptr + s_i64, top1_id.to(tl.int64))
                tl.store(out_probs_ptr + s_i64, tl.cast(1.0, tl.float32))
                tl.store(tau_ptr + s_i64, tl.cast(float("inf"), tl.float32))
                tl.store(resolved_ptr + s_i64, tl.cast(1, tl.int32))
            return

        # Shift-merge per-chunk histograms onto the global 0.25-nat lattice and select tau.
        g_anchor = _snap_hist_anchor(g_max, 1e5, bin_scale=bin_scale)
        h_total = _merge_chunk_histograms(
            chunk_anchor_ptr,
            chunk_hist_ptr,
            row_c_base,
            g_anchor,
            num_chunks,
            hist_bins=hist_bins,
            bin_scale=bin_scale,
            chunk_tile=chunk_tile,
        )

        tau, fb_lo_u, fb_hi_u = _select_compact_tau_and_brackets(
            h_total,
            g_max,
            g_anchor,
            g_sum,
            vocab_size,
            top_k,
            top_p,
            min_p,
            fast_k=fast_k,
            compact_cap=compact_cap,
            hist_bins=hist_bins,
            bin_scale=bin_scale,
        )

        tl.store(gmax_ptr + s_i64, g_max)
        tl.store(gsum_ptr + s_i64, g_sum)
        tl.store(tau_ptr + s_i64, tau)
        fb_base = s_i64 * 2
        tl.store(fb_bounds_ptr + fb_base + 0, fb_lo_u)
        tl.store(fb_bounds_ptr + fb_base + 1, fb_hi_u)
        tl.store(cnt_ptr + s_i64, tl.cast(0, tl.int32))
        tl.store(resolved_ptr + s_i64, tl.cast(0, tl.int32))


@triton.jit
def sampling_vocab_compact_kernel(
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
    ctrl_row_mask,
    temp_default,
    pres_default,
    freq_default,
    rep_default,
    logit_scale,
    logit_softcap,
    is_verify: tl.constexpr,
    is_ragged: tl.constexpr,
    has_bitmask: tl.constexpr,
    penalty_state_mode: tl.constexpr,
    has_state_indices: tl.constexpr,
    block_v: tl.constexpr,
    compact_cap: tl.constexpr,
):
    """Pass 2: compact tokens with ``z >= tau`` into ``cand_keys[row, 0..255]``."""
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
        is_verify=is_verify,
        is_ragged=is_ragged,
        has_bitmask=has_bitmask,
        penalty_state_mode=penalty_state_mode,
        has_state_indices=has_state_indices,
    )

    total_tiles = tl.cdiv(vocab_size, block_v)
    t_start, t_end = splitk_tile_bounds(total_tiles, chunk_id, num_chunks)
    cand_row_ptr = cand_keys_ptr + s_i64 * compact_cap

    for tile_idx in range(t_start, t_end):
        z, offs, valid = _load_penalized_scaled_tile(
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
            logit_scale,
            logit_softcap,
            has_bitmask=has_bitmask,
            penalty_state_mode=penalty_state_mode,
            has_intra_round=is_verify,
            block_v=block_v,
        )
        tile_max = tl.max(z)
        if (tile_max > -float("inf")) & (tile_max >= tau):
            hit = valid & (z > -float("inf")) & (z >= tau)
            pos = tl.atomic_add(
                cnt_ptr + s_i64 + tl.zeros(z.shape, dtype=tl.int64),
                tl.full(z.shape, 1, dtype=tl.int32),
                mask=hit,
            )
            ok = hit & (pos < compact_cap)
            keys = pack_f32_topk_key(z, offs, hit)
            tl.store(cand_row_ptr + pos.to(tl.int64), keys.to(tl.int64, bitcast=True), mask=ok)


@triton.jit
def sampling_vocab_top64_kernel(
    cand_keys_ptr,
    cnt_ptr,
    tau_ptr,
    draft_tokens_ptr,
    draft_probs_ptr,
    draft_prob_indices_ptr,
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
    top_q_ptr,
    p_draft_ptr,
    resolved_ptr,
    num_draft,
    vocab_size,
    num_cand,
    stride_dt_b,
    stride_dp_b,
    stride_dp_k,
    stride_dpi_b,
    stride_dpi_k,
    ctrl_row_mask,
    topk_default,
    topp_default,
    minp_default,
    seed_default,
    pos_default,
    is_verify: tl.constexpr,
    draft_probs_mode: tl.constexpr,
    has_valid_len: tl.constexpr,
    fast_k: tl.constexpr,
    compact_cap: tl.constexpr,
):
    """Fast path: single ``tl.topk(256, 64)``, filter, and sample or emit verify top-64."""
    step_flat = tl.program_id(0)
    s_i64 = step_flat.to(tl.int64)
    if tl.load(resolved_ptr + s_i64) != 0:
        return
    tau = tl.load(tau_ptr + s_i64)
    if tau == float("inf"):
        return

    actual_cnt = tl.load(cnt_ptr + s_i64)
    if (actual_cnt <= 0) | (actual_cnt > compact_cap):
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

    vals, ids = _load_compacted_top64(
        cand_keys_ptr, s_i64, actual_cnt, fast_k=fast_k, compact_cap=compact_cap
    )
    finite_k = vals > -float("inf")

    g_max = tl.load(gmax_ptr + s_i64)
    g_sum = tl.load(gsum_ptr + s_i64)
    top_k = _load_ctrl_i64(topk_ptr, b, ctrl_row_mask, 1, topk_default)
    top_p = _load_ctrl_f32(topp_ptr, b, ctrl_row_mask, 2, topp_default)
    min_p = _load_ctrl_f32(minp_ptr, b, ctrl_row_mask, 3, minp_default)

    probs_filt, resolved = _filter_top64_distribution(
        vals,
        finite_k,
        actual_cnt,
        tau,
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
                if draft_probs_mode != 0:
                    dp_row_ptr, dpi_row_ptr = _resolve_draft_prob_row_ptrs(
                        draft_probs_ptr,
                        draft_prob_indices_ptr,
                        b_i64,
                        j.to(tl.int64),
                        stride_dp_b,
                        stride_dp_k,
                        stride_dpi_b,
                        stride_dpi_k,
                        draft_probs_mode=draft_probs_mode,
                    )
                    q_64 = _load_top64_draft_probs(
                        dp_row_ptr,
                        dpi_row_ptr,
                        ids,
                        probs_filt > 0.0,
                        num_cand,
                        draft_probs_mode=draft_probs_mode,
                        fast_k=fast_k,
                    )
                    tl.store(top_q_ptr + s_i64 * fast_k + offs_k, q_64)
        else:
            seed = _load_ctrl_i64(seed_ptr, b, ctrl_row_mask, 7, seed_default)
            pos = _load_ctrl_i64(pos_ptr, b, ctrl_row_mask, 8, pos_default)
            u_samp, _u_acc = _philox_uniform_lanes(seed, pos)
            tok, prob = _sample_top64_ascending(ids, probs_filt, u_samp, fast_k=fast_k)
            tl.store(out_ids_ptr + s_i64, tok)
            tl.store(out_probs_ptr + s_i64, prob)
        tl.store(resolved_ptr + s_i64, tl.cast(1, tl.int32))
