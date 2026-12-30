"""Fused Triton JIT kernel for DFlash2-style pairwise candidate path selection."""

# Triton JIT kernels use constexpr/layout patterns not modeled by static type stubs.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false
# pyright: reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false
# pyright: reportOperatorIssue=false, reportReturnType=false

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def _load_seq_ctrl(ptr, b_i64, ctrl_row_mask, bit: tl.constexpr, default_val, dtype: tl.constexpr):
    """Load a per-sequence or scalar control cast to ``dtype``."""
    if ptr is None:
        return tl.cast(default_val, dtype)
    else:
        return tl.load(ptr + b_i64 * ((ctrl_row_mask >> bit) & 1)).to(dtype)


@triton.jit
def _compute_candidate_probs(scores, k_mask, inv_scale):
    """Compute FP32 softmax probabilities over masked ``scores`` with ``±inf``/subnormal safety."""
    max_s = tl.max(scores, axis=0)
    is_pos_inf = max_s == float("inf")
    valid = k_mask & (scores > -float("inf"))
    safe_max = tl.where(is_pos_inf | (max_s == -float("inf")), 0.0, max_s)
    shifted = tl.where(valid, scores - safe_max, 0.0)
    # Guard shifted == 0.0 so subnormal temperatures (inv_scale == +inf) avoid 0.0 * inf = NaN.
    scaled = tl.where(shifted == 0.0, 0.0, shifted * inv_scale)
    w = tl.where(
        is_pos_inf,
        (k_mask & (scores == float("inf"))).to(tl.float32),
        tl.where(valid, tl.exp(scaled), 0.0),
    )
    w_sum = tl.sum(w, axis=0)
    return w * tl.where(w_sum > 0.0, 1.0 / w_sum, 0.0)


@triton.jit
def _sample_candidate_slot(probs, k_mask, offs_k, seed_i64, step_pos_i64, block_k: tl.constexpr):
    """Inverse-CDF sample a candidate slot index using Philox4x32-10 lane 0."""
    r0, _, _, _ = tl.randint4x(seed_i64.to(tl.uint64), step_pos_i64.to(tl.uint64))
    u = tl.random.uint_to_uniform_float(r0)
    cdf = tl.cumsum(probs, axis=0)
    valid_p = k_mask & (probs > 0.0)
    first_pos = tl.min(tl.where(valid_p & (cdf > u), offs_k, block_k), axis=0)
    last_pos = tl.max(tl.where(valid_p, offs_k, 0), axis=0)
    return tl.where(first_pos < block_k, first_pos, last_pos)


@triton.jit
def candidate_selector_kernel(
    cand_ids_ptr,
    unary_ptr,
    gate_ptr,
    anchor_ptr,
    pred_cb_ptr,
    succ_cb_ptr,
    temp_ptr,
    seed_ptr,
    pos_ptr,
    out_ids_ptr,
    out_probs_ptr,
    seq_len,
    vocab_size,
    rank,
    top_k,
    stride_cid_b,
    stride_cid_s,
    stride_u_b,
    stride_u_s,
    stride_g_b,
    stride_g_s,
    stride_a_v,
    stride_b_v,
    ctrl_row_mask,
    temp_default,
    seed_default,
    pos_default,
    may_be_stochastic: tl.constexpr,
    block_k: tl.constexpr,
    block_r: tl.constexpr,
):
    """Walk all ``seq_len`` candidate slots for one sequence in a single CTA.

    For each step ``t``, computes in FP32:
        ``score[c] = unary[b, t, c] + <pred_cb[prev] * gate[b, t], succ_cb[cand_ids[b, t, c]]>``
    then picks the winning candidate (greedy argmax with lowest-slot tie-breaking when
    ``temperature <= 0``, or Philox4x32-10 inverse-CDF sample over ``softmax(score / temperature)``
    when ``temperature > 0``) and chains the chosen token ID into step ``t + 1``.
    """
    b = tl.program_id(0).to(tl.int64)
    prev_tok = tl.load(anchor_ptr + b).to(tl.int64)

    # Hoist sequence base pointers outside the sequential step loop to minimize live SGPRs.
    cand_seq_ptr = cand_ids_ptr + b * stride_cid_b
    unary_seq_ptr = unary_ptr + b * stride_u_b
    gate_seq_ptr = gate_ptr + b * stride_g_b
    seq_len_i64 = tl.cast(seq_len, tl.int64)
    top_k_i64 = tl.cast(top_k, tl.int64)
    out_seq_ptr = out_ids_ptr + b * seq_len_i64
    probs_seq_ptr = (
        out_probs_ptr + b * (seq_len_i64 * top_k_i64)
        if out_probs_ptr is not None
        else out_probs_ptr
    )

    if may_be_stochastic:
        temp = _load_seq_ctrl(temp_ptr, b, ctrl_row_mask, 0, temp_default, tl.float32)
        is_stochastic = temp > 0.0
        inv_scale = tl.where(is_stochastic, 1.0 / temp, 1.0)
        seed = _load_seq_ctrl(seed_ptr, b, ctrl_row_mask, 1, seed_default, tl.int64)
        pos = _load_seq_ctrl(pos_ptr, b, ctrl_row_mask, 2, pos_default, tl.int64)
    else:
        is_stochastic = False
        inv_scale = tl.cast(1.0, tl.float32)
        seed = tl.cast(0, tl.int64)
        pos = tl.cast(0, tl.int64)

    offs_k = tl.arange(0, block_k)
    k_mask = offs_k < top_k
    offs_r = tl.arange(0, block_r)

    cids_raw = tl.load(cand_seq_ptr + offs_k, mask=k_mask & (seq_len > 0), other=-1)

    for t in range(seq_len):
        t_i64 = t.to(tl.int64)
        cids = cids_raw.to(tl.int64)
        c_valid = k_mask & (cids >= 0) & (cids < vocab_size)
        safe_cids = tl.where(c_valid, cids, 0)
        # Greedy paths load unary before the R-loop to overlap DRAM latency with codebook gathers;
        # stochastic paths defer unary past the R-loop to stay under sm12x's 40-reg occupancy tier.
        unary_raw = (
            tl.load(unary_seq_ptr + t_i64 * stride_u_s + offs_k, mask=k_mask, other=0.0)
            if not may_be_stochastic
            else None
        )

        pred_ok = (prev_tok >= 0) & (prev_tok < vocab_size)
        g_base = gate_seq_ptr + t_i64 * stride_g_s
        a_base = pred_cb_ptr + tl.where(pred_ok, prev_tok, 0) * stride_a_v
        b_row_base = succ_cb_ptr + safe_cids * stride_b_v

        dot2d = tl.zeros([block_k, block_r], dtype=tl.float32)
        for r0 in range(0, rank, block_r):
            r_idx = r0 + offs_r
            r_mask = r_idx < rank
            g_vec = tl.load(g_base + r_idx, mask=r_mask, other=0.0).to(tl.float32)
            a_vec = tl.load(a_base + r_idx, mask=pred_ok & r_mask, other=0.0).to(tl.float32)
            b_tile = tl.load(
                b_row_base[:, None] + r_idx[None, :],
                mask=c_valid[:, None] & r_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            dot2d += b_tile * (a_vec * g_vec)[None, :]

        if unary_raw is None:
            unary_raw = tl.load(unary_seq_ptr + t_i64 * stride_u_s + offs_k, mask=k_mask, other=0.0)
        # Prefetch next step's candidate IDs in native width to overlap DRAM latency with selection.
        cids_raw = tl.load(
            cand_seq_ptr + (t_i64 + 1) * stride_cid_s + offs_k,
            mask=k_mask & (t + 1 < seq_len),
            other=-1,
        )
        dot = tl.sum(dot2d, axis=1)
        scores = tl.where(k_mask, unary_raw.to(tl.float32) + dot, -float("inf"))

        if out_probs_ptr is not None:
            probs = _compute_candidate_probs(scores, k_mask, inv_scale)
            tl.store(probs_seq_ptr + t_i64 * top_k_i64 + offs_k, probs, mask=k_mask)
            best_c = (
                _sample_candidate_slot(probs, k_mask, offs_k, seed, pos + t_i64, block_k=block_k)
                if (may_be_stochastic and is_stochastic)
                else tl.argmax(scores, axis=0, tie_break_left=True)
            )
        elif may_be_stochastic and is_stochastic:
            probs = _compute_candidate_probs(scores, k_mask, inv_scale)
            best_c = _sample_candidate_slot(
                probs, k_mask, offs_k, seed, pos + t_i64, block_k=block_k
            )
        else:
            best_c = tl.argmax(scores, axis=0, tie_break_left=True)

        # Clamp in case all valid lanes are NaN and argmax selects a padded -inf lane (>= top_k).
        best_c_safe = tl.where(best_c < top_k, best_c, 0).to(tl.int64)
        prev_tok = tl.load(cand_seq_ptr + t_i64 * stride_cid_s + best_c_safe).to(tl.int64)
        tl.store(out_seq_ptr + t_i64, prev_tok)


__all__ = ["candidate_selector_kernel"]
