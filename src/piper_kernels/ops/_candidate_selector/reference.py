"""Exact FP32 PyTorch reference implementation for ``candidate_selector``."""

from __future__ import annotations

import math

import torch

from piper_kernels._triton.philox_reference import philox4x32_10_uniforms

from .validation import validate_candidate_selector


def _expand_control(
    scalar: float | int,
    tensor: torch.Tensor | None,
    *,
    batch: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    if tensor is None:
        return torch.full((batch,), scalar, device=device, dtype=dtype)
    flat = tensor.reshape(-1).to(dtype)
    return flat.expand(batch) if flat.numel() == 1 else flat


def _row_probs(scores: torch.Tensor, inv_scale: torch.Tensor) -> torch.Tensor:
    """Compute FP32 softmax over ``[B, K]`` matching kernel ``±inf`` and subnormal-T handling."""
    max_s = scores.max(dim=-1, keepdim=True).values
    is_pos_inf = max_s == math.inf
    valid = scores > -math.inf
    safe_max = torch.where(is_pos_inf | (max_s == -math.inf), 0.0, max_s)
    shifted = torch.where(valid, scores - safe_max, 0.0)
    scaled = torch.where(shifted == 0.0, 0.0, shifted * inv_scale[:, None])
    w = torch.where(
        is_pos_inf,
        (scores == math.inf).to(torch.float32),
        torch.where(valid, torch.exp(scaled), 0.0),
    )
    w_sum = w.sum(dim=-1, keepdim=True)
    return w * torch.where(w_sum > 0.0, 1.0 / w_sum, 0.0)


def _sample_cdf_slots(
    probs: torch.Tensor,
    offs_k: torch.Tensor,
    seed: torch.Tensor,
    step_pos: torch.Tensor,
) -> torch.Tensor:
    """Inverse-CDF sample slot indices over ``probs[B, K]`` with Philox4x32-10 lane 0."""
    top_k = probs.shape[-1]
    u, _ = philox4x32_10_uniforms(seed, step_pos)
    valid_p = probs > 0.0
    hit = valid_p & (probs.cumsum(dim=-1) > u[:, None])
    first_pos = torch.where(hit, offs_k[None, :], top_k).min(dim=-1).values
    last_pos = torch.where(valid_p, offs_k[None, :], 0).max(dim=-1).values
    return torch.where(first_pos < top_k, first_pos, last_pos)


def candidate_selector_reference(
    candidate_ids: torch.Tensor,
    unary_logits: torch.Tensor,
    hidden_gate: torch.Tensor,
    anchor_ids: torch.Tensor,
    predecessor_codebook: torch.Tensor,
    successor_codebook: torch.Tensor,
    *,
    temperature: float | torch.Tensor = 0.0,
    seed: int | torch.Tensor = 0,
    pos: int | torch.Tensor = 0,
    return_probs: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32 PyTorch reference oracle for ``candidate_selector``."""
    controls = validate_candidate_selector(
        candidate_ids,
        unary_logits,
        hidden_gate,
        anchor_ids,
        predecessor_codebook,
        successor_codebook,
        temperature=temperature,
        seed=seed,
        pos=pos,
        return_probs=return_probs,
    )
    device = candidate_ids.device
    batch, seq_len, top_k = candidate_ids.shape
    vocab_size = predecessor_codebook.shape[0]

    out_ids = torch.empty((batch, seq_len), device=device, dtype=torch.int64)
    out_probs = (
        torch.empty((batch, seq_len, top_k), device=device, dtype=torch.float32)
        if return_probs
        else None
    )
    if batch == 0 or seq_len == 0:
        return (out_ids, out_probs) if out_probs is not None else out_ids

    pred_cb, succ_cb = predecessor_codebook.float(), successor_codebook.float()
    gate_f, unary_f = hidden_gate.float(), unary_logits.float()
    cids_i64 = candidate_ids.to(torch.int64)

    temp_v = _expand_control(
        controls.temperature,
        controls.temperature_tensor,
        batch=batch,
        device=device,
        dtype=torch.float32,
    )
    seed_v = _expand_control(
        controls.seed, controls.seed_tensor, batch=batch, device=device, dtype=torch.int64
    )
    pos_v = _expand_control(
        controls.pos, controls.pos_tensor, batch=batch, device=device, dtype=torch.int64
    )
    is_stochastic = temp_v > 0.0
    inv_scale = torch.where(is_stochastic, 1.0 / torch.where(is_stochastic, temp_v, 1.0), 1.0)
    any_stochastic = bool(is_stochastic.any())

    prev = anchor_ids.to(torch.int64)
    offs_k = torch.arange(top_k, device=device, dtype=torch.int64)

    for t in range(seq_len):
        cids_t = cids_i64[:, t, :]
        c_valid = (cids_t >= 0) & (cids_t < vocab_size)
        pred_ok = (prev >= 0) & (prev < vocab_size)

        a_vec = torch.where(pred_ok[:, None], pred_cb[prev.clamp(0, vocab_size - 1)], 0.0)
        q_vec = a_vec * gate_f[:, t, :]
        b_mat = torch.where(c_valid[:, :, None], succ_cb[cids_t.clamp(0, vocab_size - 1)], 0.0)
        scores = unary_f[:, t, :] + (b_mat * q_vec[:, None, :]).sum(dim=-1)

        probs = _row_probs(scores, inv_scale)
        if out_probs is not None:
            out_probs[:, t, :] = probs

        greedy_c = scores.argmax(dim=-1)
        best_c = (
            torch.where(
                is_stochastic, _sample_cdf_slots(probs, offs_k, seed_v, pos_v + t), greedy_c
            )
            if any_stochastic
            else greedy_c
        )
        prev = cids_t.gather(-1, best_c[:, None])[:, 0]
        out_ids[:, t] = prev

    return (out_ids, out_probs) if out_probs is not None else out_ids


__all__ = ["candidate_selector_reference"]
