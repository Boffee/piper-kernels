"""Exact FP32 PyTorch reference implementations for sampling and speculative verification."""

from __future__ import annotations

import math

import torch

from piper_kernels._triton.philox_reference import philox4x32_10_uniforms

from .validation import (
    SamplingControls,
    validate_speculative_verify,
    validate_top_k_top_p_sample,
    validate_vocab_topk,
)

_CONTROL_SPEC_DTYPES: tuple[tuple[str, torch.dtype], ...] = (
    ("temperature", torch.float32),
    ("top_k", torch.int64),
    ("top_p", torch.float32),
    ("min_p", torch.float32),
    ("presence_penalty", torch.float32),
    ("frequency_penalty", torch.float32),
    ("repetition_penalty", torch.float32),
    ("seed", torch.int64),
    ("pos", torch.int64),
)


def _expand_control(
    scalar: float | int,
    tensor: torch.Tensor | None,
    *,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    if tensor is None:
        return torch.full((batch_size,), scalar, device=device, dtype=dtype)
    flat = tensor.reshape(-1).to(dtype)
    return flat.expand(batch_size) if flat.numel() == 1 else flat


def _expand_all_controls(
    controls: SamplingControls, *, batch_size: int, device: torch.device
) -> dict[str, torch.Tensor]:
    scalars: tuple[float | int, ...] = (
        controls.temperature,
        controls.top_k,
        controls.top_p,
        controls.min_p,
        controls.presence_penalty,
        controls.frequency_penalty,
        controls.repetition_penalty,
        controls.seed,
        controls.pos,
    )
    return {
        name: _expand_control(scalar, tensor, batch_size=batch_size, device=device, dtype=dtype)
        for (name, dtype), scalar, tensor in zip(
            _CONTROL_SPEC_DTYPES, scalars, controls.tensors, strict=True
        )
    }


def _unpack_bitmask_row(bitmask_row: torch.Tensor, vocab_size: int) -> torch.Tensor:
    offs = torch.arange(vocab_size, device=bitmask_row.device, dtype=torch.int64)
    words = bitmask_row[offs >> 5].to(torch.int64)
    return ((words >> (offs & 31)) & 1) != 0


def _apply_logit_transforms(
    logits: torch.Tensor,
    *,
    logit_scale: float | None,
    logit_softcap: float | None,
) -> torch.Tensor:
    z = logits.to(torch.float32)
    if logit_scale is not None:
        z = z * logit_scale
    if logit_softcap is not None:
        z = logit_softcap * torch.tanh(z / logit_softcap)
    return z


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
    logit_scale: float | None = None,
    logit_softcap: float | None = None,
) -> torch.Tensor:
    """Apply optional logit scale/softcap, grammar bitmask, and read-only penalties in FP32."""
    vocab_size = row_logits.shape[0]
    device = row_logits.device
    z = _apply_logit_transforms(
        row_logits, logit_scale=logit_scale, logit_softcap=logit_softcap
    ).clone()
    if bitmask_row is not None:
        z = torch.where(
            _unpack_bitmask_row(bitmask_row, vocab_size), z, torch.full_like(z, -math.inf)
        )

    if presence_penalty == 0.0 and frequency_penalty == 0.0 and repetition_penalty == 1.0:
        return z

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

    if repetition_penalty != 1.0:
        z = torch.where(
            seen, torch.where(z > 0.0, z / repetition_penalty, z * repetition_penalty), z
        )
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
        exp_raw = torch.where(
            finite_mask, torch.exp(penalized - sorted_vals[0]), torch.zeros_like(penalized)
        )
        sum_raw = float(exp_raw.sum().item())
        probs = torch.zeros((vocab_size,), device=device, dtype=torch.float32)
        probs[argmax_id] = 1.0
        return probs, argmax_id, (1.0 / sum_raw) if sum_raw > 0.0 else 0.0

    scaled = sorted_vals / temperature
    idx = torch.arange(vocab_size, device=device, dtype=torch.int64)
    keep = scaled > -math.inf
    if 1 <= top_k < vocab_size:
        keep = keep & (idx < top_k)

    exp_k = torch.where(keep, torch.exp(scaled - scaled[0]), torch.zeros_like(scaled))
    probs_sorted = exp_k / exp_k.sum()

    if top_p < 1.0:
        cumsum_before = torch.cumsum(probs_sorted, dim=0) - probs_sorted
        keep = keep & ((cumsum_before < top_p) | (idx == 0))
    if min_p > 0.0:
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
    cdf = torch.cumsum(probs, dim=0)
    matches = torch.nonzero(cdf > uniform * total, as_tuple=False)
    tok = (
        int(matches[0].item())
        if matches.numel() > 0
        else int(torch.nonzero(pos_mask, as_tuple=False)[-1].item())
    )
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
    logit_scale: float | None = None,
    logit_softcap: float | None = None,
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
        logit_scale=logit_scale,
        logit_softcap=logit_softcap,
    )
    leading = tuple(logits.shape[:-1])
    vocab_size = logits.shape[-1]
    batch_size = math.prod(leading) if leading else 1
    device = logits.device
    if batch_size == 0:
        ids = torch.empty(leading, device=device, dtype=torch.int64)
        return (
            (ids, torch.empty(leading, device=device, dtype=torch.float32)) if return_probs else ids
        )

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
            logit_scale=controls.logit_scale,
            logit_softcap=controls.logit_softcap,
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
            out_ids[b], out_probs[b] = argmax_id, raw_prob
        else:
            out_ids[b], out_probs[b] = _sample_cdf_ascending(probs, float(u_sample[b].item()))

    out_ids = out_ids.reshape(leading)
    return (out_ids, out_probs.reshape(leading)) if return_probs else out_ids


def vocab_topk_reference(
    logits: torch.Tensor,
    k: int,
    *,
    logit_scale: float | None = None,
    logit_softcap: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32 reference for ``vocab_topk`` (descending with lowest-ID tie-breaking)."""
    k, validated_scale, validated_softcap = validate_vocab_topk(
        logits, k, logit_scale=logit_scale, logit_softcap=logit_softcap
    )
    leading = tuple(logits.shape[:-1])
    vocab_size = logits.shape[-1]
    num_rows = math.prod(leading) if leading else 1
    if num_rows == 0:
        return (
            torch.empty((*leading, k), device=logits.device, dtype=logits.dtype),
            torch.empty((*leading, k), device=logits.device, dtype=torch.int64),
        )
    flat = _apply_logit_transforms(
        logits.reshape(num_rows, vocab_size),
        logit_scale=validated_scale,
        logit_softcap=validated_softcap,
    )
    sorted_vals, sorted_ids = torch.sort(flat, dim=-1, descending=True, stable=True)
    return (
        sorted_vals[:, :k].to(logits.dtype).reshape(*leading, k),
        sorted_ids[:, :k].to(torch.int64).reshape(*leading, k),
    )


def _materialize_draft_probs_row(
    draft_probs_row: torch.Tensor,
    draft_prob_indices_row: torch.Tensor | None,
    step: int,
    vocab_size: int,
) -> torch.Tensor:
    probs = draft_probs_row[step].to(torch.float32).clamp_min(0.0)
    if draft_prob_indices_row is None:
        return probs
    idx = draft_prob_indices_row[step].to(torch.int64)
    valid = (idx >= 0) & (idx < vocab_size)
    # Accumulate in float64 because CUDA float32 scatter_add_ flushes subnormals to zero.
    dense = torch.zeros((vocab_size,), device=probs.device, dtype=torch.float64)
    if bool(valid.any()):
        dense.scatter_add_(0, idx[valid], probs[valid].to(torch.float64))
    return dense.to(torch.float32)


def _sample_verify_replacement(
    *,
    rej_probs: torch.Tensor,
    draft_tokens_row: torch.Tensor,
    draft_probs_row: torch.Tensor | None,
    draft_prob_indices_row: torch.Tensor | None,
    accepted: int,
    vocab_size: int,
    u_samp: float,
    residual_scale: float = 1.0,
) -> int:
    if draft_probs_row is None:
        residual = rej_probs.clone()
        dt_rej = int(draft_tokens_row[accepted].item())
        if 0 <= dt_rej < vocab_size:
            residual[dt_rej] = 0.0
    else:
        q_row = _materialize_draft_probs_row(
            draft_probs_row, draft_prob_indices_row, accepted, vocab_size
        )
        residual = (residual_scale * rej_probs - q_row).clamp_min(0.0)
    dist = residual if float(residual.sum().item()) > 0.0 else rej_probs
    return _sample_cdf_ascending(dist, u_samp)[0]


def _draft_token_prob(
    draft_probs_row: torch.Tensor | None,
    draft_prob_indices_row: torch.Tensor | None,
    step: int,
    dt: int,
    vocab_size: int,
) -> float:
    if draft_probs_row is None:
        return 1.0
    if not (0 <= dt < vocab_size):
        return 0.0
    if draft_prob_indices_row is None:
        return max(0.0, float(draft_probs_row[step, dt].item()))
    idx = draft_prob_indices_row[step].to(torch.int64)
    probs = draft_probs_row[step].to(torch.float32).clamp_min(0.0)
    return float(probs[idx == dt].sum().item())


def _block_step_residual_mass(
    *,
    p_next: torch.Tensor,
    draft_tokens_row: torch.Tensor,
    draft_probs_row: torch.Tensor | None,
    draft_prob_indices_row: torch.Tensor | None,
    step_next: int,
    vocab_size: int,
    alpha: float,
) -> float:
    if float(p_next.sum().item()) <= 0.0:
        return alpha
    if draft_probs_row is None:
        dt_next = int(draft_tokens_row[step_next].item())
        p_next_dt = float(p_next[dt_next].item()) if 0 <= dt_next < vocab_size else 0.0
        return alpha * (1.0 - p_next_dt)
    q_next = _materialize_draft_probs_row(
        draft_probs_row, draft_prob_indices_row, step_next, vocab_size
    )
    return float((alpha * p_next - q_next).clamp_min(0.0).sum().item())


def _block_verify_accept(
    *,
    step_dists: list[tuple[torch.Tensor, int]],
    draft_tokens_row: torch.Tensor,
    draft_probs_row: torch.Tensor | None,
    draft_prob_indices_row: torch.Tensor | None,
    vocab_size: int,
    seed_b: torch.Tensor,
    pos_b: int,
    output_row: torch.Tensor,
) -> tuple[int, torch.Tensor | None, int, float]:
    device = draft_tokens_row.device
    seq_len = len(step_dists)
    accepted = 0
    alpha = 1.0
    residual_scale = 1.0
    for j in range(seq_len):
        p_j = step_dists[j][0]
        dt_j = int(draft_tokens_row[j].item())
        p_val = float(p_j[dt_j].item()) if 0 <= dt_j < vocab_size else 0.0
        q_val = _draft_token_prob(draft_probs_row, draft_prob_indices_row, j, dt_j, vocab_size)
        if alpha <= 0.0 or p_val <= 0.0:
            alpha = 0.0
        elif q_val <= 0.0:
            alpha = 1.0
        else:
            alpha = min(1.0, alpha * (p_val / q_val))

        if alpha <= 0.0:
            continue
        if j + 1 < seq_len:
            res_mass = _block_step_residual_mass(
                p_next=step_dists[j + 1][0],
                draft_tokens_row=draft_tokens_row,
                draft_probs_row=draft_probs_row,
                draft_prob_indices_row=draft_prob_indices_row,
                step_next=j + 1,
                vocab_size=vocab_size,
                alpha=alpha,
            )
            denom = res_mass + (1.0 - alpha)
            h = (res_mass / denom) if denom > 0.0 else 1.0
        else:
            h = alpha
        _, u_acc_t = philox4x32_10_uniforms(
            seed_b, torch.tensor([pos_b + j], device=device, dtype=torch.int64)
        )
        if float(u_acc_t[0].item()) < h:
            accepted = j + 1
            residual_scale = alpha
    for j in range(accepted):
        output_row[j] = int(draft_tokens_row[j].item())
    if accepted < seq_len:
        rej_probs, rej_argmax = step_dists[accepted]
        return accepted, rej_probs, rej_argmax, residual_scale
    return accepted, None, 0, residual_scale


def _verify_single_sequence(  # noqa: PLR0913
    b: int,
    *,
    seq_len: int,
    target_logits: torch.Tensor,
    draft_tokens: torch.Tensor,
    draft_probs: torch.Tensor | None,
    draft_prob_indices: torch.Tensor | None,
    logit_offsets: torch.Tensor | None,
    seen_mask: torch.Tensor | None,
    token_counts: torch.Tensor | None,
    state_indices: torch.Tensor | None,
    token_bitmask: torch.Tensor | None,
    c: dict[str, torch.Tensor],
    output_row: torch.Tensor,
    block_verification: bool = False,
    logit_scale: float | None = None,
    logit_softcap: float | None = None,
) -> tuple[int, int]:
    vocab_size = target_logits.shape[-1]
    device = target_logits.device
    seen_row, counts_row = _resolve_state_rows(
        b, seen_mask=seen_mask, token_counts=token_counts, state_indices=state_indices
    )
    temp_b = float(c["temperature"][b].item())
    seed_b = c["seed"][b : b + 1]
    pos_b = int(c["pos"][b].item())
    row_base = 0 if logit_offsets is None else int(logit_offsets[b].item())
    dp_row = None if draft_probs is None else draft_probs[b]
    dpi_row = None if draft_prob_indices is None else draft_prob_indices[b]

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
            presence_penalty=float(c["presence_penalty"][b].item()),
            frequency_penalty=float(c["frequency_penalty"][b].item()),
            repetition_penalty=float(c["repetition_penalty"][b].item()),
            logit_scale=logit_scale,
            logit_softcap=logit_softcap,
        )
        probs, argmax_id, _ = _filter_row_distribution(
            penalized,
            temperature=temp_b,
            top_k=int(c["top_k"][b].item()),
            top_p=float(c["top_p"][b].item()),
            min_p=float(c["min_p"][b].item()),
        )
        return probs, argmax_id

    if block_verification and temp_b > 0.0:
        accepted, rej_probs, rej_argmax, residual_scale = _block_verify_accept(
            step_dists=[_row_dist(j) for j in range(seq_len)],
            draft_tokens_row=draft_tokens[b],
            draft_probs_row=dp_row,
            draft_prob_indices_row=dpi_row,
            vocab_size=vocab_size,
            seed_b=seed_b,
            pos_b=pos_b,
            output_row=output_row,
        )
    else:
        accepted, rej_probs, rej_argmax, residual_scale = seq_len, None, 0, 1.0
        for j in range(seq_len):
            p_j, argmax_j = _row_dist(j)
            dt_j = int(draft_tokens[b, j].item())
            if temp_b <= 0.0:
                ok = argmax_j == dt_j
            else:
                p_val = float(p_j[dt_j].item()) if 0 <= dt_j < vocab_size else 0.0
                q_val = _draft_token_prob(dp_row, dpi_row, j, dt_j, vocab_size)
                _, u_acc_t = philox4x32_10_uniforms(
                    seed_b, torch.tensor([pos_b + j], device=device, dtype=torch.int64)
                )
                ok = (float(u_acc_t[0].item()) * q_val) < p_val
            if ok:
                output_row[j] = dt_j
            else:
                accepted, rej_probs, rej_argmax = j, p_j, argmax_j
                break

    u_samp_t, _ = philox4x32_10_uniforms(
        seed_b, torch.tensor([pos_b + accepted], device=device, dtype=torch.int64)
    )
    u_samp = float(u_samp_t[0].item())
    if accepted == seq_len:
        bonus_probs, bonus_argmax = _row_dist(seq_len)
        emitted = bonus_argmax if temp_b <= 0.0 else _sample_cdf_ascending(bonus_probs, u_samp)[0]
    elif temp_b <= 0.0:
        emitted = rej_argmax
    else:
        assert rej_probs is not None
        emitted = _sample_verify_replacement(
            rej_probs=rej_probs,
            draft_tokens_row=draft_tokens[b],
            draft_probs_row=dp_row,
            draft_prob_indices_row=dpi_row,
            accepted=accepted,
            vocab_size=vocab_size,
            u_samp=u_samp,
            residual_scale=residual_scale,
        )

    output_row[accepted] = emitted
    return accepted, emitted


def speculative_verify_reference(  # noqa: PLR0913
    target_logits: torch.Tensor,
    draft_tokens: torch.Tensor,
    draft_probs: torch.Tensor | None = None,
    *,
    draft_prob_indices: torch.Tensor | None = None,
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
    block_verification: bool = False,
    logit_scale: float | None = None,
    logit_softcap: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact FP32 reference implementation for ``speculative_verify``."""
    controls = validate_speculative_verify(
        target_logits,
        draft_tokens,
        draft_probs,
        draft_prob_indices=draft_prob_indices,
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
        block_verification=block_verification,
        logit_scale=logit_scale,
        logit_softcap=logit_softcap,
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
            draft_prob_indices=draft_prob_indices,
            logit_offsets=logit_offsets,
            seen_mask=seen_mask,
            token_counts=token_counts,
            state_indices=state_indices,
            token_bitmask=token_bitmask,
            c=c,
            output_row=output_tokens[b],
            block_verification=block_verification,
            logit_scale=controls.logit_scale,
            logit_softcap=controls.logit_softcap,
        )
        num_accepted[b], next_token[b] = accepted, emitted
    return output_tokens, num_accepted, next_token


__all__ = [
    "philox4x32_10_uniforms",
    "speculative_verify_reference",
    "top_k_top_p_sample_reference",
    "vocab_topk_reference",
]
