"""Shared 2-pass histogram-pruned Triton vocab pipeline for sampling and speculative verify."""

# Triton JIT kernels use constexpr/layout patterns not modeled by static type stubs.
# ruff: noqa: PLR0912, PLR0915
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false
# pyright: reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false
# pyright: reportOperatorIssue=false, reportReturnType=false

from __future__ import annotations

import triton
import triton.language as tl

from piper_kernels._triton.primitives import f32_to_sortable_u32, splitk_tile_bounds

from ._primitives import (
    _filter_top64_distribution,
    _load_ctrl_f32,
    _load_ctrl_i64,
    _load_draft_id_i32,
    _load_penalized_scaled_tile,
    _pack_topk_keys,
    _philox_uniform_lanes,
    _resolve_seq_len,
    _resolve_step_context,
    _sample_top64_ascending,
    _select_compact_tau_and_brackets,
    _unpack_topk_keys,
)


@triton.jit
def sampling_vocab_stage1_stats_kernel(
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
    """Stage 1a: chunked vocab max, online sum_exp, argmax key, and shift-anchored gap histogram."""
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
    last_bin: tl.constexpr = hist_bins - 1
    inv_scale: tl.constexpr = 1.0 / bin_scale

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
            has_bitmask=has_bitmask,
            penalty_state_mode=penalty_state_mode,
            has_intra_round=is_verify,
            block_v=block_v,
        )
        tile_max = tl.max(z)
        if tile_max > -float("inf"):
            if tile_max >= chunk_max:
                tile_arg = tl.min(tl.where(valid & (z == tile_max), offs, vocab_size))
                tile_u = f32_to_sortable_u32(tile_max).to(tl.uint64)
                tile_inv_idx = (tl.cast(0xFFFFFFFF, tl.uint32) - tile_arg.to(tl.uint32)).to(
                    tl.uint64
                )
                best_key = tl.maximum(best_key, (tile_u << 32) | tile_inv_idx)
            if need_sum_exp:
                new_max = tl.maximum(chunk_max, tile_max)
                prev_scale = tl.where(chunk_max > -float("inf"), tl.exp(chunk_max - new_max), 0.0)
                tile_sum = tl.sum(tl.where(z > -float("inf"), tl.exp(z - new_max), 0.0))
                chunk_sum = chunk_sum * prev_scale + tile_sum
                chunk_max = new_max
            else:
                chunk_max = tl.maximum(chunk_max, tile_max)

            if need_hist:
                if tile_max > anchor:
                    # Snap up to 1e6 (4e6 < 2^23 is exact in FP32) while _select_compact_tau
                    # gates at 1e5, so every chunk within 900k nats of g_max stays on-lattice.
                    new_anchor = tl.where(
                        tl.abs(tile_max) <= 1e6,
                        tl.ceil(tile_max * bin_scale) * inv_scale,
                        tile_max,
                    )
                    if anchor > -float("inf"):
                        shift_f = tl.floor((new_anchor - anchor) * bin_scale + 0.5)
                        shift = tl.minimum(tl.maximum(shift_f, 0.0), float(last_bin)).to(tl.int32)
                        if shift > 0:
                            prev_total = tl.sum(h, axis=0)
                            src_idx = tl.maximum(offs_h - shift, 0)
                            shifted = tl.where(
                                (offs_h >= shift) & (offs_h < last_bin),
                                tl.gather(h, src_idx, axis=0),
                                0,
                            )
                            kept = tl.sum(shifted, axis=0)
                            h = tl.where(offs_h == last_bin, prev_total - kept, shifted)
                    anchor = new_anchor
                fin = valid & (z > -float("inf"))
                bin_f = (anchor - z) * bin_scale
                b_bin = tl.minimum(tl.maximum(bin_f, 0.0), float(last_bin)).to(tl.int32)
                h += tl.histogram(
                    tl.reshape(b_bin, [block_v]), hist_bins, mask=tl.reshape(fin, [block_v])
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
def sampling_vocab_stage1_reduce_kernel(
    chunk_max_ptr,
    chunk_sum_ptr,
    chunk_arg_ptr,
    chunk_anchor_ptr,
    chunk_hist_ptr,
    draft_tokens_ptr,
    valid_len_ptr,
    temp_ptr,
    topk_ptr,
    topp_ptr,
    minp_ptr,
    out_ids_ptr,
    out_probs_ptr,
    argmax_ptr,
    p_draft_ptr,
    gmax_ptr,
    gsum_ptr,
    cnt_ptr,
    tau_ptr,
    fb_bounds_ptr,
    resolved_ptr,
    num_draft,
    vocab_size,
    num_chunks,
    stride_dt_b,
    ctrl_row_mask,
    temp_default,
    topk_default,
    topp_default,
    minp_default,
    is_verify: tl.constexpr,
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
    """Stage 1b: vectorized chunk reduce, resolve greedy/masked rows, merge hist & select tau."""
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
    offs_c = tl.arange(0, max_chunks)
    c_valid = offs_c < num_chunks
    cm = tl.load(chunk_max_ptr + row_c_base + offs_c, mask=c_valid, other=-float("inf"))
    ck = tl.load(chunk_arg_ptr + row_c_base + offs_c, mask=c_valid, other=0).to(
        tl.uint64, bitcast=True
    )
    g_max = tl.max(cm, axis=0)
    best_key = tl.max(ck, axis=0)
    if need_sum_exp:
        cs = tl.load(chunk_sum_ptr + row_c_base + offs_c, mask=c_valid, other=0.0)
        g_sum = tl.sum(
            tl.where(c_valid & (cm > -float("inf")), cs * tl.exp(cm - g_max), 0.0), axis=0
        )
    else:
        g_sum = tl.cast(0.0, tl.float32)

    top1_id = (
        (tl.cast(0xFFFFFFFF, tl.uint32) - (best_key & 0xFFFFFFFF).to(tl.uint32)).to(tl.int32)
        if best_key != tl.cast(0, tl.uint64)
        else tl.cast(0, tl.int32)
    )

    if is_verify:
        tl.store(argmax_ptr + s_i64, top1_id)
        if need_stochastic:
            temp = _load_ctrl_f32(temp_ptr, b, ctrl_row_mask, 0, temp_default)
            is_empty = (g_max == -float("inf")) | (g_sum <= 0.0)
            if is_empty | (temp <= 0.0):
                if j < seq_len:
                    tl.store(p_draft_ptr + b_i64 * num_draft + j, tl.cast(0.0, tl.float32))
                tl.store(tau_ptr + s_i64, tl.cast(float("inf"), tl.float32))
                # resolved=2 signals an all-masked (-inf) step so Stage 5 emits token 0 safely.
                res_code = tl.where(is_empty, tl.cast(2, tl.int32), tl.cast(1, tl.int32))
                tl.store(resolved_ptr + s_i64, res_code)
                return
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
        # via min_p (or top_k == 1), skip Pass 2 compaction and Stage 4 completely.
        top_p_one = (top_p < 1.0) & ((top_p <= 0.0) | (top_p * g_sum * (1.0 + 1e-5) <= 1.0))
        min_p_one = (min_p > 0.0) & ((g_sum - 1.0) < (min_p * (1.0 - 1e-4) - 1e-5))
        if (eff_k == 1) | top_p_one | min_p_one:
            if is_verify:
                if j < seq_len:
                    dt = _load_draft_id_i32(draft_tokens_ptr + b_i64 * stride_dt_b, j, vocab_size)
                    p_dt = tl.where(
                        dt == top1_id, tl.cast(1.0, tl.float32), tl.cast(0.0, tl.float32)
                    )
                    tl.store(p_draft_ptr + b_i64 * num_draft + j, p_dt)
                tl.store(tau_ptr + s_i64, tl.cast(float("inf"), tl.float32))
                # resolved=3 signals a 1-hot distribution at argmax_ptr[s_i64].
                tl.store(resolved_ptr + s_i64, tl.cast(3, tl.int32))
            else:
                tl.store(out_ids_ptr + s_i64, top1_id.to(tl.int64))
                tl.store(out_probs_ptr + s_i64, tl.cast(1.0, tl.float32))
                tl.store(tau_ptr + s_i64, tl.cast(float("inf"), tl.float32))
                tl.store(resolved_ptr + s_i64, tl.cast(1, tl.int32))
            return

        # Shift-merge per-chunk histograms onto the global 0.25-nat lattice and select tau.
        inv_scale: tl.constexpr = 1.0 / bin_scale
        last_bin: tl.constexpr = hist_bins - 1
        g_anchor = tl.where(
            tl.abs(g_max) <= 1e5,
            tl.ceil(g_max * bin_scale) * inv_scale,
            g_max,
        )
        offs_h = tl.arange(0, hist_bins)
        h_total = tl.zeros([hist_bins], dtype=tl.int32)

        for c0 in range(0, num_chunks, chunk_tile):
            ct = c0 + tl.arange(0, chunk_tile)
            ct_valid = ct < num_chunks
            ca = tl.load(chunk_anchor_ptr + row_c_base + ct, mask=ct_valid, other=-float("inf"))
            ca_fin = ct_valid & (ca > -float("inf"))
            shift_f = tl.floor((g_anchor - ca) * bin_scale + 0.5)
            shift = tl.minimum(tl.maximum(shift_f, 0.0), float(last_bin)).to(tl.int32)

            h_blk = tl.load(
                chunk_hist_ptr + (row_c_base + ct[:, None]) * hist_bins + offs_h[None, :],
                mask=ca_fin[:, None],
                other=0,
            )
            blk_total = tl.sum(h_blk, axis=1)
            src_idx = tl.maximum(offs_h[None, :] - shift[:, None], 0)
            shifted = tl.where(
                (offs_h[None, :] >= shift[:, None]) & (offs_h[None, :] < last_bin),
                tl.gather(h_blk, src_idx, axis=1),
                0,
            )
            kept = tl.sum(shifted, axis=1)
            h_blk_shifted = tl.where(
                offs_h[None, :] == last_bin, blk_total[:, None] - kept[:, None], shifted
            )
            h_total += tl.sum(h_blk_shifted, axis=0)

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
def sampling_vocab_stage3_compact_kernel(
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
    is_verify: tl.constexpr,
    is_ragged: tl.constexpr,
    has_bitmask: tl.constexpr,
    penalty_state_mode: tl.constexpr,
    has_state_indices: tl.constexpr,
    block_v: tl.constexpr,
    compact_cap: tl.constexpr,
):
    """Stage 2 (Pass 2): compact tokens with ``z >= tau`` into ``cand_keys[row, 0..255]``."""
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
            keys = _pack_topk_keys(z, offs, hit)
            tl.store(cand_row_ptr + pos.to(tl.int64), keys.to(tl.int64, bitcast=True), mask=ok)


@triton.jit
def sampling_vocab_stage4_top64_kernel(
    cand_keys_ptr,
    cnt_ptr,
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
    ctrl_row_mask,
    topk_default,
    topp_default,
    minp_default,
    seed_default,
    pos_default,
    is_verify: tl.constexpr,
    has_valid_len: tl.constexpr,
    fast_k: tl.constexpr,
    compact_cap: tl.constexpr,
):
    """Stage 4: single ``tl.topk(256, 64)``, filter, and sample or emit verify top-64."""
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
        else:
            seed = _load_ctrl_i64(seed_ptr, b, ctrl_row_mask, 7, seed_default)
            pos = _load_ctrl_i64(pos_ptr, b, ctrl_row_mask, 8, pos_default)
            u_samp, _u_acc = _philox_uniform_lanes(seed, pos)
            tok, prob = _sample_top64_ascending(ids, probs_filt, u_samp, fast_k=fast_k)
            tl.store(out_ids_ptr + s_i64, tok)
            tl.store(out_probs_ptr + s_i64, prob)
        tl.store(resolved_ptr + s_i64, tl.cast(1, tl.int32))
