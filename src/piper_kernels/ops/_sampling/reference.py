"""Exact FP32 PyTorch reference implementations for sampling and speculative verification."""

from __future__ import annotations

import math

import torch

from .validation import (
    ValidatedSamplingControls,
    validate_speculative_verify,
    validate_top_k_top_p_sample,
)

_PHILOX_KEY_A = 0x9E3779B9
_PHILOX_KEY_B = 0xBB67AE85
_PHILOX_ROUND_A = 0xD2511F53
_PHILOX_ROUND_B = 0xCD9E8D57
_PHILOX_SCALE = 4.6566127342e-10
_MASK32 = 0xFFFFFFFF


def _umul32_lo_hi(x: torch.Tensor, const: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact unsigned 32x32->64 multiply using overflow-free signed int64 halves."""
    x_lo = x & 0xFFFF
    x_hi = (x >> 16) & 0xFFFF
    p_lo = x_lo * const
    p_hi = x_hi * const
    mid = p_lo + ((p_hi & 0xFFFF) << 16)
    lo = mid & _MASK32
    hi = ((p_hi >> 16) + (mid >> 32)) & _MASK32
    return lo, hi


def philox4x32_10_uniforms(
    seed: torch.Tensor,
    pos: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute lanes 0 and 1 of Triton's Philox4x32-10 ``uint_to_uniform_float`` bit-for-bit."""
    s = seed.to(torch.int64)
    p = pos.to(torch.int64)
    k0 = s & _MASK32
    k1 = (s >> 32) & _MASK32
    c0 = p & _MASK32
    c1 = (p >> 32) & _MASK32
    c2 = torch.zeros_like(c0)
    c3 = torch.zeros_like(c0)
    for _ in range(10):
        lo0, hi0 = _umul32_lo_hi(c0, _PHILOX_ROUND_A)
        lo2, hi2 = _umul32_lo_hi(c2, _PHILOX_ROUND_B)
        c0 = (hi2 ^ c1 ^ k0) & _MASK32
        c2 = (hi0 ^ c3 ^ k1) & _MASK32
        c1 = lo2
        c3 = lo0
        k0 = (k0 + _PHILOX_KEY_A) & _MASK32
        k1 = (k1 + _PHILOX_KEY_B) & _MASK32

    def _to_uniform(word: torch.Tensor) -> torch.Tensor:
        signed = torch.where(word >= (1 << 31), word - (1 << 32), word)
        nonneg = torch.where(signed < 0, ~signed, signed)
        return (nonneg.to(torch.float32) * _PHILOX_SCALE).to(torch.float32)

    return _to_uniform(c0), _to_uniform(c1)


def _expand_control_float(
    scalar: float, tensor: torch.Tensor | None, *, batch_size: int, device: torch.device
) -> torch.Tensor:
    if tensor is None:
        return torch.full((batch_size,), float(scalar), device=device, dtype=torch.float32)
    flat = tensor.reshape(-1).to(torch.float32)
    return flat.expand(batch_size) if flat.numel() == 1 else flat


def _expand_control_int(
    scalar: int, tensor: torch.Tensor | None, *, batch_size: int, device: torch.device
) -> torch.Tensor:
    if tensor is None:
        return torch.full((batch_size,), int(scalar), device=device, dtype=torch.int64)
    flat = tensor.reshape(-1).to(torch.int64)
    return flat.expand(batch_size) if flat.numel() == 1 else flat


def _unpack_bitmask_row(bitmask_row: torch.Tensor, vocab_size: int) -> torch.Tensor:
    """Unpack a 1-D packed int32 bitmask row into a ``bool[vocab_size]`` tensor."""
    offs = torch.arange(vocab_size, device=bitmask_row.device, dtype=torch.int64)
    words = bitmask_row[offs >> 5].to(torch.int64)
    return ((words >> (offs & 31)) & 1) != 0


def _resolve_row_seen_and_counts(
    vocab_size: int,
    device: torch.device,
    *,
    seen_row: torch.Tensor | None,
    counts_row: torch.Tensor | None,
    extra_draft_tokens: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    counts = (
        counts_row.to(torch.int32).clone()
        if counts_row is not None
        else torch.zeros((vocab_size,), device=device, dtype=torch.int32)
    )
    if seen_row is not None:
        seen = (
            seen_row.clone()
            if seen_row.dtype is torch.bool
            else _unpack_bitmask_row(seen_row, vocab_size)
        )
    elif counts_row is not None:
        seen = counts > 0
    else:
        seen = torch.zeros((vocab_size,), device=device, dtype=torch.bool)
    if extra_draft_tokens is not None and extra_draft_tokens.numel() > 0:
        for dt in extra_draft_tokens.tolist():
            if 0 <= dt < vocab_size:
                seen[dt] = True
                counts[dt] += 1
    return seen, counts


def _apply_row_mask_and_penalties(
    row_logits: torch.Tensor,
    *,
    bitmask_row: torch.Tensor | None,
    seen_row: torch.Tensor | None,
    counts_row: torch.Tensor | None,
    extra_draft_tokens: torch.Tensor | None,
    presence_penalty: float,
    frequency_penalty: float,
    repetition_penalty: float,
) -> torch.Tensor:
    """Apply optional grammar bitmask and read-only penalties to one FP32 vocab row."""
    vocab_size = row_logits.shape[0]
    z = row_logits.to(torch.float32).clone()
    if bitmask_row is not None:
        allowed = _unpack_bitmask_row(bitmask_row, vocab_size)
        z = torch.where(allowed, z, torch.full_like(z, -math.inf))

    if presence_penalty == 0.0 and frequency_penalty == 0.0 and repetition_penalty == 1.0:
        return z

    seen, counts = _resolve_row_seen_and_counts(
        vocab_size,
        row_logits.device,
        seen_row=seen_row,
        counts_row=counts_row,
        extra_draft_tokens=extra_draft_tokens,
    )
    if repetition_penalty != 1.0:
        penalized_rep = torch.where(z > 0.0, z / repetition_penalty, z * repetition_penalty)
        z = torch.where(seen, penalized_rep, z)
    if presence_penalty != 0.0:
        z = torch.where(seen, z - presence_penalty, z)
    if frequency_penalty != 0.0:
        z = z - frequency_penalty * counts.to(torch.float32)
    return z


def _filter_row_distribution(
    penalized: torch.Tensor,
    *,
    temperature: float,
    top_k: int,
    top_p: float,
    min_p: float,
) -> tuple[torch.Tensor, int, float]:
    """Return ``(filtered_probs[V], argmax_id, greedy_raw_prob)`` for one penalized row."""
    vocab_size = penalized.shape[0]
    device = penalized.device
    finite_mask = penalized > -math.inf
    if not bool(finite_mask.any()):
        return torch.zeros((vocab_size,), device=device, dtype=torch.float32), 0, 0.0

    # Lowest-ID tie-breaking matches uint64 tl.topk descending.
    sorted_vals, sorted_ids = torch.sort(penalized, descending=True, stable=True)
    argmax_id = int(sorted_ids[0].item())

    if temperature <= 0.0:
        shifted_raw = penalized - sorted_vals[0]
        exp_raw = torch.where(finite_mask, torch.exp(shifted_raw), torch.zeros_like(penalized))
        sum_raw = float(exp_raw.sum().item())
        raw_prob = (1.0 / sum_raw) if sum_raw > 0.0 else 0.0
        probs = torch.zeros((vocab_size,), device=device, dtype=torch.float32)
        probs[argmax_id] = 1.0
        return probs, argmax_id, raw_prob

    scaled = sorted_vals / temperature
    keep = scaled > -math.inf
    if 1 <= top_k < vocab_size:
        idx = torch.arange(vocab_size, device=device, dtype=torch.int64)
        keep = keep & (idx < top_k)

    exp_k = torch.where(keep, torch.exp(scaled - scaled[0]), torch.zeros_like(scaled))
    sum_k = exp_k.sum()
    probs_sorted = exp_k / sum_k

    if top_p < 1.0:
        cumsum_before = torch.cumsum(probs_sorted, dim=0) - probs_sorted
        idx = torch.arange(vocab_size, device=device, dtype=torch.int64)
        keep = keep & ((cumsum_before < top_p) | (idx == 0))

    if min_p > 0.0:
        idx = torch.arange(vocab_size, device=device, dtype=torch.int64)
        keep = keep & ((probs_sorted >= min_p * probs_sorted[0]) | (idx == 0))

    surviving = torch.where(keep, probs_sorted, torch.zeros_like(probs_sorted))
    surviving = surviving / surviving.sum()

    probs_vocab = torch.zeros((vocab_size,), device=device, dtype=torch.float32)
    probs_vocab.scatter_(0, sorted_ids, surviving)
    return probs_vocab, argmax_id, 0.0


def _sample_cdf_ascending(probs: torch.Tensor, uniform: float) -> tuple[int, float]:
    """Inverse-CDF sample over ascending token IDs ``0..V-1``."""
    pos_mask = probs > 0.0
    if not bool(pos_mask.any()):
        return 0, 0.0
    total = float(probs.sum().item())
    target = uniform * total
    cdf = torch.cumsum(probs, dim=0)
    matches = torch.nonzero(cdf > target, as_tuple=False)
    if matches.numel() > 0:
        tok = int(matches[0].item())
    else:
        tok = int(torch.nonzero(pos_mask, as_tuple=False)[-1].item())
    return tok, float((probs[tok] / total).item())


def _resolve_state_rows(
    batch_idx: int,
    *,
    seen_mask: torch.Tensor | None,
    token_counts: torch.Tensor | None,
    state_indices: torch.Tensor | None,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    if seen_mask is None and token_counts is None:
        return None, None
    slot = batch_idx if state_indices is None else int(state_indices.reshape(-1)[batch_idx].item())
    if slot < 0:
        return None, None
    return (
        None if seen_mask is None else seen_mask[slot],
        None if token_counts is None else token_counts[slot],
    )


def _expand_all_controls(
    controls: ValidatedSamplingControls, *, batch_size: int, device: torch.device
) -> dict[str, torch.Tensor]:
    return {
        "temperature": _expand_control_float(
            controls.temperature,
            controls.temperature_tensor,
            batch_size=batch_size,
            device=device,
        ),
        "top_k": _expand_control_int(
            controls.top_k, controls.top_k_tensor, batch_size=batch_size, device=device
        ),
        "top_p": _expand_control_float(
            controls.top_p, controls.top_p_tensor, batch_size=batch_size, device=device
        ),
        "min_p": _expand_control_float(
            controls.min_p, controls.min_p_tensor, batch_size=batch_size, device=device
        ),
        "presence_penalty": _expand_control_float(
            controls.presence_penalty,
            controls.presence_penalty_tensor,
            batch_size=batch_size,
            device=device,
        ),
        "frequency_penalty": _expand_control_float(
            controls.frequency_penalty,
            controls.frequency_penalty_tensor,
            batch_size=batch_size,
            device=device,
        ),
        "repetition_penalty": _expand_control_float(
            controls.repetition_penalty,
            controls.repetition_penalty_tensor,
            batch_size=batch_size,
            device=device,
        ),
        "seed": _expand_control_int(
            controls.seed, controls.seed_tensor, batch_size=batch_size, device=device
        ),
        "pos": _expand_control_int(
            controls.pos, controls.pos_tensor, batch_size=batch_size, device=device
        ),
    }


def top_k_top_p_sample_reference(  # noqa: PLR0913
    logits: torch.Tensor,
    *,
    temperature: float | torch.Tensor = 1.0,
    top_k: int | torch.Tensor | None = None,
    top_p: float | torch.Tensor | None = None,
    min_p: float | torch.Tensor | None = None,
    presence_penalty: float | torch.Tensor = 0.0,
    frequency_penalty: float | torch.Tensor = 0.0,
    repetition_penalty: float | torch.Tensor = 1.0,
    seen_mask: torch.Tensor | None = None,
    token_counts: torch.Tensor | None = None,
    state_indices: torch.Tensor | None = None,
    token_bitmask: torch.Tensor | None = None,
    seed: int | torch.Tensor = 0,
    pos: int | torch.Tensor = 0,
    return_probs: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32 reference implementation for ``top_k_top_p_sample``."""
    controls = validate_top_k_top_p_sample(
        logits,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        min_p=min_p,
        presence_penalty=presence_penalty,
        frequency_penalty=frequency_penalty,
        repetition_penalty=repetition_penalty,
        seen_mask=seen_mask,
        token_counts=token_counts,
        state_indices=state_indices,
        token_bitmask=token_bitmask,
        seed=seed,
        pos=pos,
        return_probs=return_probs,
    )
    leading = tuple(logits.shape[:-1])
    vocab_size = logits.shape[-1]
    batch_size = math.prod(leading) if leading else 1
    device = logits.device
    if batch_size == 0:
        ids = torch.empty(leading, device=device, dtype=torch.int64)
        if return_probs:
            return ids, torch.empty(leading, device=device, dtype=torch.float32)
        return ids

    flat_logits = logits.reshape(batch_size, vocab_size)
    flat_bitmask = None if token_bitmask is None else token_bitmask.reshape(batch_size, -1)
    c = _expand_all_controls(controls, batch_size=batch_size, device=device)
    u_sample, _ = philox4x32_10_uniforms(c["seed"], c["pos"])

    out_ids = torch.empty((batch_size,), device=device, dtype=torch.int64)
    out_probs = torch.empty((batch_size,), device=device, dtype=torch.float32)
    for b in range(batch_size):
        seen_row, counts_row = _resolve_state_rows(
            b, seen_mask=seen_mask, token_counts=token_counts, state_indices=state_indices
        )
        penalized = _apply_row_mask_and_penalties(
            flat_logits[b],
            bitmask_row=None if flat_bitmask is None else flat_bitmask[b],
            seen_row=seen_row,
            counts_row=counts_row,
            extra_draft_tokens=None,
            presence_penalty=float(c["presence_penalty"][b].item()),
            frequency_penalty=float(c["frequency_penalty"][b].item()),
            repetition_penalty=float(c["repetition_penalty"][b].item()),
        )
        temp_b = float(c["temperature"][b].item())
        probs, argmax_id, raw_prob = _filter_row_distribution(
            penalized,
            temperature=temp_b,
            top_k=int(c["top_k"][b].item()),
            top_p=float(c["top_p"][b].item()),
            min_p=float(c["min_p"][b].item()),
        )
        if temp_b <= 0.0:
            out_ids[b] = argmax_id
            out_probs[b] = raw_prob
        else:
            tok, prob = _sample_cdf_ascending(probs, float(u_sample[b].item()))
            out_ids[b] = tok
            out_probs[b] = prob

    out_ids = out_ids.reshape(leading)
    if return_probs:
        return out_ids, out_probs.reshape(leading)
    return out_ids


def _sample_verify_emitted_token(  # noqa: PLR0913
    *,
    accepted: int,
    seq_len: int,
    temp_b: float,
    u_samp: float,
    rejected_probs: torch.Tensor | None,
    rejected_argmax: int,
    bonus_probs: torch.Tensor | None,
    bonus_argmax: int,
    draft_tokens_row: torch.Tensor,
    draft_probs_row: torch.Tensor | None,
    vocab_size: int,
) -> int:
    if accepted == seq_len:
        if temp_b <= 0.0:
            return bonus_argmax
        assert bonus_probs is not None
        emitted, _ = _sample_cdf_ascending(bonus_probs, u_samp)
        return emitted
    if temp_b <= 0.0:
        return rejected_argmax
    assert rejected_probs is not None
    if draft_probs_row is None:
        residual = rejected_probs.clone()
        dt_rej = int(draft_tokens_row[accepted].item())
        if 0 <= dt_rej < vocab_size:
            residual[dt_rej] = 0.0
    else:
        q_row = draft_probs_row[accepted].to(torch.float32).clamp_min(0.0)
        residual = (rejected_probs - q_row).clamp_min(0.0)
    dist = residual if float(residual.sum().item()) > 0.0 else rejected_probs
    emitted, _ = _sample_cdf_ascending(dist, u_samp)
    return emitted


def _verify_single_sequence(  # noqa: PLR0913
    b: int,
    *,
    seq_len: int,
    target_logits: torch.Tensor,
    draft_tokens: torch.Tensor,
    draft_probs: torch.Tensor | None,
    logit_offsets: torch.Tensor | None,
    seen_mask: torch.Tensor | None,
    token_counts: torch.Tensor | None,
    state_indices: torch.Tensor | None,
    token_bitmask: torch.Tensor | None,
    c: dict[str, torch.Tensor],
    output_row: torch.Tensor,
) -> tuple[int, int]:
    vocab_size = target_logits.shape[-1]
    device = target_logits.device
    seen_row, counts_row = _resolve_state_rows(
        b, seen_mask=seen_mask, token_counts=token_counts, state_indices=state_indices
    )
    temp_b = float(c["temperature"][b].item())
    topk_b = int(c["top_k"][b].item())
    topp_b = float(c["top_p"][b].item())
    minp_b = float(c["min_p"][b].item())
    pres_b = float(c["presence_penalty"][b].item())
    freq_b = float(c["frequency_penalty"][b].item())
    rep_b = float(c["repetition_penalty"][b].item())
    seed_b = c["seed"][b : b + 1]
    pos_b = int(c["pos"][b].item())
    row_base = 0 if logit_offsets is None else int(logit_offsets[b].item())

    def _row_dist(step_j: int) -> tuple[torch.Tensor, int]:
        if logit_offsets is None:
            logits_row = target_logits[b, step_j]
            bm_row = None if token_bitmask is None else token_bitmask[b, step_j]
        else:
            logits_row = target_logits[row_base + step_j]
            bm_row = None if token_bitmask is None else token_bitmask[row_base + step_j]
        penalized = _apply_row_mask_and_penalties(
            logits_row,
            bitmask_row=bm_row,
            seen_row=seen_row,
            counts_row=counts_row,
            extra_draft_tokens=draft_tokens[b, :step_j],
            presence_penalty=pres_b,
            frequency_penalty=freq_b,
            repetition_penalty=rep_b,
        )
        probs, argmax_id, _ = _filter_row_distribution(
            penalized, temperature=temp_b, top_k=topk_b, top_p=topp_b, min_p=minp_b
        )
        return probs, argmax_id

    accepted = seq_len
    rejected_probs: torch.Tensor | None = None
    rejected_argmax = 0
    for j in range(seq_len):
        p_j, argmax_j = _row_dist(j)
        dt_j = int(draft_tokens[b, j].item())
        if temp_b <= 0.0:
            ok = argmax_j == dt_j
        else:
            p_val = float(p_j[dt_j].item()) if 0 <= dt_j < vocab_size else 0.0
            q_val = (
                1.0
                if draft_probs is None
                else max(
                    0.0, float(draft_probs[b, j, dt_j].item()) if 0 <= dt_j < vocab_size else 0.0
                )
            )
            _, u_acc_t = philox4x32_10_uniforms(
                seed_b, torch.tensor([pos_b + j], device=device, dtype=torch.int64)
            )
            ok = (float(u_acc_t[0].item()) * q_val) < p_val
        if ok:
            output_row[j] = dt_j
        else:
            accepted = j
            rejected_probs = p_j
            rejected_argmax = argmax_j
            break

    u_samp_t, _ = philox4x32_10_uniforms(
        seed_b, torch.tensor([pos_b + accepted], device=device, dtype=torch.int64)
    )
    bonus_probs, bonus_argmax = _row_dist(seq_len) if accepted == seq_len else (None, 0)
    emitted = _sample_verify_emitted_token(
        accepted=accepted,
        seq_len=seq_len,
        temp_b=temp_b,
        u_samp=float(u_samp_t[0].item()),
        rejected_probs=rejected_probs,
        rejected_argmax=rejected_argmax,
        bonus_probs=bonus_probs,
        bonus_argmax=bonus_argmax,
        draft_tokens_row=draft_tokens[b],
        draft_probs_row=None if draft_probs is None else draft_probs[b],
        vocab_size=vocab_size,
    )
    output_row[accepted] = emitted
    return accepted, emitted


def speculative_verify_reference(  # noqa: PLR0913
    target_logits: torch.Tensor,
    draft_tokens: torch.Tensor,
    draft_probs: torch.Tensor | None = None,
    *,
    valid_len: torch.Tensor | None = None,
    logit_offsets: torch.Tensor | None = None,
    temperature: float | torch.Tensor = 1.0,
    top_k: int | torch.Tensor | None = None,
    top_p: float | torch.Tensor | None = None,
    min_p: float | torch.Tensor | None = None,
    presence_penalty: float | torch.Tensor = 0.0,
    frequency_penalty: float | torch.Tensor = 0.0,
    repetition_penalty: float | torch.Tensor = 1.0,
    seen_mask: torch.Tensor | None = None,
    token_counts: torch.Tensor | None = None,
    state_indices: torch.Tensor | None = None,
    token_bitmask: torch.Tensor | None = None,
    seed: int | torch.Tensor = 0,
    pos: int | torch.Tensor = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact FP32 reference implementation for ``speculative_verify``."""
    controls = validate_speculative_verify(
        target_logits,
        draft_tokens,
        draft_probs,
        valid_len=valid_len,
        logit_offsets=logit_offsets,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        min_p=min_p,
        presence_penalty=presence_penalty,
        frequency_penalty=frequency_penalty,
        repetition_penalty=repetition_penalty,
        seen_mask=seen_mask,
        token_counts=token_counts,
        state_indices=state_indices,
        token_bitmask=token_bitmask,
        seed=seed,
        pos=pos,
    )
    batch_size, num_draft = draft_tokens.shape
    device = target_logits.device
    output_tokens = torch.full((batch_size, num_draft + 1), -1, device=device, dtype=torch.int64)
    num_accepted = torch.zeros((batch_size,), device=device, dtype=torch.int32)
    next_token = torch.full((batch_size,), -1, device=device, dtype=torch.int64)
    if batch_size == 0:
        return output_tokens, num_accepted, next_token

    c = _expand_all_controls(controls, batch_size=batch_size, device=device)
    for b in range(batch_size):
        seq_len = num_draft if valid_len is None else int(valid_len[b].item())
        if seq_len < 0:
            continue
        accepted, emitted = _verify_single_sequence(
            b,
            seq_len=min(seq_len, num_draft),
            target_logits=target_logits,
            draft_tokens=draft_tokens,
            draft_probs=draft_probs,
            logit_offsets=logit_offsets,
            seen_mask=seen_mask,
            token_counts=token_counts,
            state_indices=state_indices,
            token_bitmask=token_bitmask,
            c=c,
            output_row=output_tokens[b],
        )
        num_accepted[b] = accepted
        next_token[b] = emitted
    return output_tokens, num_accepted, next_token


__all__ = [
    "philox4x32_10_uniforms",
    "speculative_verify_reference",
    "top_k_top_p_sample_reference",
]
