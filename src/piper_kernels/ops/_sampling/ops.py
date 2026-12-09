"""Public API, ``torch.library.custom_op`` registration, and fake impls for sampling ops."""

from __future__ import annotations

from typing import Literal, overload

import torch

from piper_kernels._triton import runtime
from piper_kernels._validation import reject_autograd

from . import kernels
from .validation import (
    validate_speculative_verify,
    validate_top_k_top_p_sample,
)


def _alloc_sample_outputs(logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    leading = logits.shape[:-1]
    return (
        logits.new_empty(leading, dtype=torch.int64),
        logits.new_empty(leading, dtype=torch.float32),
    )


def _alloc_verify_outputs(
    draft_tokens: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch_size, num_draft = draft_tokens.shape
    return (
        draft_tokens.new_empty((batch_size, num_draft + 1), dtype=torch.int64),
        draft_tokens.new_empty((batch_size,), dtype=torch.int32),
        draft_tokens.new_empty((batch_size,), dtype=torch.int64),
    )


@torch.library.custom_op("piper_kernels::top_k_top_p_sample", mutates_args=())
def _top_k_top_p_sample_op(  # noqa: PLR0913, PLR0917
    logits: torch.Tensor,
    temperature: float = 1.0,
    temperature_tensor: torch.Tensor | None = None,
    top_k: int = 0,
    top_k_tensor: torch.Tensor | None = None,
    top_p: float = 1.0,
    top_p_tensor: torch.Tensor | None = None,
    min_p: float = 0.0,
    min_p_tensor: torch.Tensor | None = None,
    presence_penalty: float = 0.0,
    presence_penalty_tensor: torch.Tensor | None = None,
    frequency_penalty: float = 0.0,
    frequency_penalty_tensor: torch.Tensor | None = None,
    repetition_penalty: float = 1.0,
    repetition_penalty_tensor: torch.Tensor | None = None,
    seen_mask: torch.Tensor | None = None,
    token_counts: torch.Tensor | None = None,
    state_indices: torch.Tensor | None = None,
    token_bitmask: torch.Tensor | None = None,
    seed: int = 0,
    seed_tensor: torch.Tensor | None = None,
    pos: int = 0,
    pos_tensor: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    reject_autograd(
        logits,
        temperature_tensor,
        top_k_tensor,
        top_p_tensor,
        min_p_tensor,
        presence_penalty_tensor,
        frequency_penalty_tensor,
        repetition_penalty_tensor,
        seen_mask,
        token_counts,
        state_indices,
        token_bitmask,
        seed_tensor,
        pos_tensor,
        operator="top_k_top_p_sample",
    )
    controls = validate_top_k_top_p_sample(
        logits,
        temperature=temperature if temperature_tensor is None else temperature_tensor,
        top_k=top_k if top_k_tensor is None else top_k_tensor,
        top_p=top_p if top_p_tensor is None else top_p_tensor,
        min_p=min_p if min_p_tensor is None else min_p_tensor,
        presence_penalty=(
            presence_penalty if presence_penalty_tensor is None else presence_penalty_tensor
        ),
        frequency_penalty=(
            frequency_penalty if frequency_penalty_tensor is None else frequency_penalty_tensor
        ),
        repetition_penalty=(
            repetition_penalty if repetition_penalty_tensor is None else repetition_penalty_tensor
        ),
        seen_mask=seen_mask,
        token_counts=token_counts,
        state_indices=state_indices,
        token_bitmask=token_bitmask,
        seed=seed if seed_tensor is None else seed_tensor,
        pos=pos if pos_tensor is None else pos_tensor,
        return_probs=True,
    )
    if logits.device.type == "meta":
        return _alloc_sample_outputs(logits)
    if logits.device.type != "cuda" or not runtime.supports_device(logits.device):
        raise ValueError(
            f"top_k_top_p_sample requires a supported CUDA or ROCm GPU, got {logits.device}"
        )
    return kernels.launch_top_k_top_p_sample(
        logits,
        controls,
        seen_mask=seen_mask,
        token_counts=token_counts,
        state_indices=state_indices,
        token_bitmask=token_bitmask,
    )


@_top_k_top_p_sample_op.register_fake
def _top_k_top_p_sample_fake(  # noqa: PLR0913, PLR0917
    logits: torch.Tensor,
    temperature: float = 1.0,
    temperature_tensor: torch.Tensor | None = None,
    top_k: int = 0,
    top_k_tensor: torch.Tensor | None = None,
    top_p: float = 1.0,
    top_p_tensor: torch.Tensor | None = None,
    min_p: float = 0.0,
    min_p_tensor: torch.Tensor | None = None,
    presence_penalty: float = 0.0,
    presence_penalty_tensor: torch.Tensor | None = None,
    frequency_penalty: float = 0.0,
    frequency_penalty_tensor: torch.Tensor | None = None,
    repetition_penalty: float = 1.0,
    repetition_penalty_tensor: torch.Tensor | None = None,
    seen_mask: torch.Tensor | None = None,
    token_counts: torch.Tensor | None = None,
    state_indices: torch.Tensor | None = None,
    token_bitmask: torch.Tensor | None = None,
    seed: int = 0,
    seed_tensor: torch.Tensor | None = None,
    pos: int = 0,
    pos_tensor: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    reject_autograd(
        logits,
        temperature_tensor,
        top_k_tensor,
        top_p_tensor,
        min_p_tensor,
        presence_penalty_tensor,
        frequency_penalty_tensor,
        repetition_penalty_tensor,
        seen_mask,
        token_counts,
        state_indices,
        token_bitmask,
        seed_tensor,
        pos_tensor,
        operator="top_k_top_p_sample",
    )
    validate_top_k_top_p_sample(
        logits,
        temperature=temperature if temperature_tensor is None else temperature_tensor,
        top_k=top_k if top_k_tensor is None else top_k_tensor,
        top_p=top_p if top_p_tensor is None else top_p_tensor,
        min_p=min_p if min_p_tensor is None else min_p_tensor,
        presence_penalty=(
            presence_penalty if presence_penalty_tensor is None else presence_penalty_tensor
        ),
        frequency_penalty=(
            frequency_penalty if frequency_penalty_tensor is None else frequency_penalty_tensor
        ),
        repetition_penalty=(
            repetition_penalty if repetition_penalty_tensor is None else repetition_penalty_tensor
        ),
        seen_mask=seen_mask,
        token_counts=token_counts,
        state_indices=state_indices,
        token_bitmask=token_bitmask,
        seed=seed if seed_tensor is None else seed_tensor,
        pos=pos if pos_tensor is None else pos_tensor,
        return_probs=True,
    )
    if logits.device.type not in ("cuda", "meta"):
        raise ValueError(
            f"top_k_top_p_sample requires a supported CUDA or ROCm GPU, got {logits.device}"
        )
    return _alloc_sample_outputs(logits)


@torch.library.custom_op("piper_kernels::speculative_verify", mutates_args=())
def _speculative_verify_op(  # noqa: PLR0913, PLR0917
    target_logits: torch.Tensor,
    draft_tokens: torch.Tensor,
    draft_probs: torch.Tensor | None = None,
    valid_len: torch.Tensor | None = None,
    logit_offsets: torch.Tensor | None = None,
    temperature: float = 1.0,
    temperature_tensor: torch.Tensor | None = None,
    top_k: int = 0,
    top_k_tensor: torch.Tensor | None = None,
    top_p: float = 1.0,
    top_p_tensor: torch.Tensor | None = None,
    min_p: float = 0.0,
    min_p_tensor: torch.Tensor | None = None,
    presence_penalty: float = 0.0,
    presence_penalty_tensor: torch.Tensor | None = None,
    frequency_penalty: float = 0.0,
    frequency_penalty_tensor: torch.Tensor | None = None,
    repetition_penalty: float = 1.0,
    repetition_penalty_tensor: torch.Tensor | None = None,
    seen_mask: torch.Tensor | None = None,
    token_counts: torch.Tensor | None = None,
    state_indices: torch.Tensor | None = None,
    token_bitmask: torch.Tensor | None = None,
    seed: int = 0,
    seed_tensor: torch.Tensor | None = None,
    pos: int = 0,
    pos_tensor: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    reject_autograd(
        target_logits,
        draft_tokens,
        draft_probs,
        valid_len,
        logit_offsets,
        temperature_tensor,
        top_k_tensor,
        top_p_tensor,
        min_p_tensor,
        presence_penalty_tensor,
        frequency_penalty_tensor,
        repetition_penalty_tensor,
        seen_mask,
        token_counts,
        state_indices,
        token_bitmask,
        seed_tensor,
        pos_tensor,
        operator="speculative_verify",
    )
    controls = validate_speculative_verify(
        target_logits,
        draft_tokens,
        draft_probs,
        valid_len=valid_len,
        logit_offsets=logit_offsets,
        temperature=temperature if temperature_tensor is None else temperature_tensor,
        top_k=top_k if top_k_tensor is None else top_k_tensor,
        top_p=top_p if top_p_tensor is None else top_p_tensor,
        min_p=min_p if min_p_tensor is None else min_p_tensor,
        presence_penalty=(
            presence_penalty if presence_penalty_tensor is None else presence_penalty_tensor
        ),
        frequency_penalty=(
            frequency_penalty if frequency_penalty_tensor is None else frequency_penalty_tensor
        ),
        repetition_penalty=(
            repetition_penalty if repetition_penalty_tensor is None else repetition_penalty_tensor
        ),
        seen_mask=seen_mask,
        token_counts=token_counts,
        state_indices=state_indices,
        token_bitmask=token_bitmask,
        seed=seed if seed_tensor is None else seed_tensor,
        pos=pos if pos_tensor is None else pos_tensor,
    )
    if target_logits.device.type == "meta":
        return _alloc_verify_outputs(draft_tokens)
    if target_logits.device.type != "cuda" or not runtime.supports_device(target_logits.device):
        raise ValueError(
            f"speculative_verify requires a supported CUDA or ROCm GPU, got {target_logits.device}"
        )
    return kernels.launch_speculative_verify(
        target_logits,
        draft_tokens,
        draft_probs,
        controls,
        valid_len=valid_len,
        logit_offsets=logit_offsets,
        seen_mask=seen_mask,
        token_counts=token_counts,
        state_indices=state_indices,
        token_bitmask=token_bitmask,
    )


@_speculative_verify_op.register_fake
def _speculative_verify_fake(  # noqa: PLR0913, PLR0917
    target_logits: torch.Tensor,
    draft_tokens: torch.Tensor,
    draft_probs: torch.Tensor | None = None,
    valid_len: torch.Tensor | None = None,
    logit_offsets: torch.Tensor | None = None,
    temperature: float = 1.0,
    temperature_tensor: torch.Tensor | None = None,
    top_k: int = 0,
    top_k_tensor: torch.Tensor | None = None,
    top_p: float = 1.0,
    top_p_tensor: torch.Tensor | None = None,
    min_p: float = 0.0,
    min_p_tensor: torch.Tensor | None = None,
    presence_penalty: float = 0.0,
    presence_penalty_tensor: torch.Tensor | None = None,
    frequency_penalty: float = 0.0,
    frequency_penalty_tensor: torch.Tensor | None = None,
    repetition_penalty: float = 1.0,
    repetition_penalty_tensor: torch.Tensor | None = None,
    seen_mask: torch.Tensor | None = None,
    token_counts: torch.Tensor | None = None,
    state_indices: torch.Tensor | None = None,
    token_bitmask: torch.Tensor | None = None,
    seed: int = 0,
    seed_tensor: torch.Tensor | None = None,
    pos: int = 0,
    pos_tensor: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    reject_autograd(
        target_logits,
        draft_tokens,
        draft_probs,
        valid_len,
        logit_offsets,
        temperature_tensor,
        top_k_tensor,
        top_p_tensor,
        min_p_tensor,
        presence_penalty_tensor,
        frequency_penalty_tensor,
        repetition_penalty_tensor,
        seen_mask,
        token_counts,
        state_indices,
        token_bitmask,
        seed_tensor,
        pos_tensor,
        operator="speculative_verify",
    )
    validate_speculative_verify(
        target_logits,
        draft_tokens,
        draft_probs,
        valid_len=valid_len,
        logit_offsets=logit_offsets,
        temperature=temperature if temperature_tensor is None else temperature_tensor,
        top_k=top_k if top_k_tensor is None else top_k_tensor,
        top_p=top_p if top_p_tensor is None else top_p_tensor,
        min_p=min_p if min_p_tensor is None else min_p_tensor,
        presence_penalty=(
            presence_penalty if presence_penalty_tensor is None else presence_penalty_tensor
        ),
        frequency_penalty=(
            frequency_penalty if frequency_penalty_tensor is None else frequency_penalty_tensor
        ),
        repetition_penalty=(
            repetition_penalty if repetition_penalty_tensor is None else repetition_penalty_tensor
        ),
        seen_mask=seen_mask,
        token_counts=token_counts,
        state_indices=state_indices,
        token_bitmask=token_bitmask,
        seed=seed if seed_tensor is None else seed_tensor,
        pos=pos if pos_tensor is None else pos_tensor,
    )
    if target_logits.device.type not in ("cuda", "meta"):
        raise ValueError(
            f"speculative_verify requires a supported CUDA or ROCm GPU, got {target_logits.device}"
        )
    return _alloc_verify_outputs(draft_tokens)


@overload
def top_k_top_p_sample(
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
    return_probs: Literal[False] = False,
) -> torch.Tensor: ...


@overload
def top_k_top_p_sample(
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
    return_probs: Literal[True],
) -> tuple[torch.Tensor, torch.Tensor]: ...


@overload
def top_k_top_p_sample(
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
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]: ...


def top_k_top_p_sample(  # noqa: PLR0913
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
    """Stateless GPU top-k / top-p / min-p vocabulary sampling with optional penalties and bitmask.

    Applies transforms in vLLM / SGLang / OpenAI order without mutating caller tensors:
    ``token_bitmask -> penalties (repetition, presence, frequency) -> temperature -> top_k ->
    top_p -> min_p -> Philox4x32-10 inverse-CDF sample``.

    All sampling controls accept Python scalars, 0-D / 1-element GPU tensors, or per-row GPU
    tensors matching ``logits.shape[:-1]`` so mixed greedy (``temperature <= 0``) and stochastic
    batches execute inside a single CUDA/HIP Graph with zero host syncs.

    When ``return_probs=True``, returns ``(token_ids, token_probs)``. For stochastic rows
    (``temperature > 0``), ``token_probs`` is the post-truncation normalized probability of the
    sampled token; for greedy rows (``temperature <= 0``), ``token_probs`` is the raw ``T=1.0``
    softmax probability of the argmax token so adaptive ``draft_p_min`` stopping works on greedy
    drafting as well.
    """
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
    reject_autograd(
        logits,
        controls.temperature_tensor,
        controls.top_k_tensor,
        controls.top_p_tensor,
        controls.min_p_tensor,
        controls.presence_penalty_tensor,
        controls.frequency_penalty_tensor,
        controls.repetition_penalty_tensor,
        seen_mask,
        token_counts,
        state_indices,
        token_bitmask,
        controls.seed_tensor,
        controls.pos_tensor,
        operator="top_k_top_p_sample",
    )
    token_ids, token_probs = _top_k_top_p_sample_op(
        logits,
        controls.temperature,
        controls.temperature_tensor,
        controls.top_k,
        controls.top_k_tensor,
        controls.top_p,
        controls.top_p_tensor,
        controls.min_p,
        controls.min_p_tensor,
        controls.presence_penalty,
        controls.presence_penalty_tensor,
        controls.frequency_penalty,
        controls.frequency_penalty_tensor,
        controls.repetition_penalty,
        controls.repetition_penalty_tensor,
        seen_mask,
        token_counts,
        state_indices,
        token_bitmask,
        controls.seed,
        controls.seed_tensor,
        controls.pos,
        controls.pos_tensor,
    )
    return (token_ids, token_probs) if return_probs else token_ids


def speculative_verify(  # noqa: PLR0913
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
    """Stateless GPU Leviathan/Chen speculative verification over padded or ragged batches.

    Verifies up to ``K`` draft tokens per sequence against ``target_logits`` (padded
    ``[B, K + 1, V]`` when ``logit_offsets is None``, or ragged ``[M, V]`` indexed by
    ``logit_offsets[b] + j``). Returns ``(output_tokens, num_accepted, next_token)`` where:

    - ``output_tokens`` (``int64[B, K + 1]``) holds accepted drafts in ``[0 .. num_accepted - 1]``,
      the replacement or bonus token at ``num_accepted``, and ``-1`` padding after ``num_accepted``.
    - ``num_accepted`` (``int32[B]``) is the accepted draft count in ``[0, valid_len[b]]``.
    - ``next_token`` (``int64[B]``) is the newly sampled replacement or bonus token (``-1`` when
      ``valid_len[b] < 0`` marks an inactive padded CUDA-Graph slot).

    When ``draft_probs is None``, uses exact greedy matching for ``temperature <= 0`` and lossless
    Dirac draft verification (``q_j = delta(draft_tokens[b, j])``) for ``temperature > 0``. When
    ``draft_probs`` (``[B, K, V]``) is provided, runs exact Leviathan/Chen acceptance
    (``u * q < p``) and residual resampling (``norm(max(0, p - q))``). Intra-round penalties for
    ``draft_tokens[b, 0 .. j - 1]`` are applied in registers without mutating ``seen_mask`` or
    ``token_counts``.
    """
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
    reject_autograd(
        target_logits,
        draft_tokens,
        draft_probs,
        valid_len,
        logit_offsets,
        controls.temperature_tensor,
        controls.top_k_tensor,
        controls.top_p_tensor,
        controls.min_p_tensor,
        controls.presence_penalty_tensor,
        controls.frequency_penalty_tensor,
        controls.repetition_penalty_tensor,
        seen_mask,
        token_counts,
        state_indices,
        token_bitmask,
        controls.seed_tensor,
        controls.pos_tensor,
        operator="speculative_verify",
    )
    return _speculative_verify_op(
        target_logits,
        draft_tokens,
        draft_probs,
        valid_len,
        logit_offsets,
        controls.temperature,
        controls.temperature_tensor,
        controls.top_k,
        controls.top_k_tensor,
        controls.top_p,
        controls.top_p_tensor,
        controls.min_p,
        controls.min_p_tensor,
        controls.presence_penalty,
        controls.presence_penalty_tensor,
        controls.frequency_penalty,
        controls.frequency_penalty_tensor,
        controls.repetition_penalty,
        controls.repetition_penalty_tensor,
        seen_mask,
        token_counts,
        state_indices,
        token_bitmask,
        controls.seed,
        controls.seed_tensor,
        controls.pos,
        controls.pos_tensor,
    )


__all__ = [
    "speculative_verify",
    "top_k_top_p_sample",
]
