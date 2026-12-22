"""Public API, ``torch.library.custom_op`` registration, and fake impls for sampling ops."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, overload

import torch

from piper_kernels._validation import PrevalidationSlot, reject_autograd

from . import dispatch
from .validation import (
    SamplingControls,
    require_supported_sampling_device,
    require_supported_sampling_target,
    validate_speculative_verify,
    validate_top_k_top_p_sample,
    validate_vocab_topk,
)

_PREVALIDATED_SAMPLE: PrevalidationSlot[SamplingControls] = PrevalidationSlot(
    "sampling_top_k_top_p_validated_state"
)
_PREVALIDATED_VERIFY: PrevalidationSlot[SamplingControls] = PrevalidationSlot(
    "sampling_speculative_verify_validated_state"
)
_PREVALIDATED_TOPK: PrevalidationSlot[tuple[int, float | None, float | None]] = PrevalidationSlot(
    "sampling_vocab_topk_validated_state"
)


def _alloc_topk_outputs(logits: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    out_shape = (*logits.shape[:-1], k)
    return (
        logits.new_empty(out_shape, dtype=logits.dtype),
        logits.new_empty(out_shape, dtype=torch.int64),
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


def _only_tensors(*values: object) -> tuple[torch.Tensor, ...]:
    return tuple(v for v in values if isinstance(v, torch.Tensor))


def _pick[T](scalar: T, tensor: torch.Tensor | None) -> T | torch.Tensor:
    return scalar if tensor is None else tensor


@dataclass(frozen=True, slots=True)
class _RawControls:
    temperature: float | torch.Tensor
    top_k: int | torch.Tensor | None
    top_p: float | torch.Tensor | None
    min_p: float | torch.Tensor | None
    presence_penalty: float | torch.Tensor
    frequency_penalty: float | torch.Tensor
    repetition_penalty: float | torch.Tensor
    seed: int | torch.Tensor
    pos: int | torch.Tensor
    logit_scale: float | None = None
    logit_softcap: float | None = None

    def tensors(self) -> tuple[torch.Tensor, ...]:
        return _only_tensors(
            self.temperature,
            self.top_k,
            self.top_p,
            self.min_p,
            self.presence_penalty,
            self.frequency_penalty,
            self.repetition_penalty,
            self.seed,
            self.pos,
        )


def _validate_sample(
    logits: torch.Tensor,
    raw: _RawControls,
    *,
    seen_mask: torch.Tensor | None,
    token_counts: torch.Tensor | None,
    state_indices: torch.Tensor | None,
    token_bitmask: torch.Tensor | None,
    return_probs: bool = False,
) -> tuple[SamplingControls, tuple[torch.Tensor, ...]]:
    tensors = (
        *_only_tensors(logits, seen_mask, token_counts, state_indices, token_bitmask),
        *raw.tensors(),
    )
    reject_autograd(*tensors, operator="top_k_top_p_sample")
    controls = validate_top_k_top_p_sample(
        logits,
        temperature=raw.temperature,
        top_k=raw.top_k,
        top_p=raw.top_p,
        min_p=raw.min_p,
        presence_penalty=raw.presence_penalty,
        frequency_penalty=raw.frequency_penalty,
        repetition_penalty=raw.repetition_penalty,
        seen_mask=seen_mask,
        token_counts=token_counts,
        state_indices=state_indices,
        token_bitmask=token_bitmask,
        seed=raw.seed,
        pos=raw.pos,
        return_probs=return_probs,
        logit_scale=raw.logit_scale,
        logit_softcap=raw.logit_softcap,
    )
    require_supported_sampling_device(logits.device, operator="top_k_top_p_sample")
    return controls, tensors


def _validate_topk(
    logits: torch.Tensor,
    k: int,
    *,
    logit_scale: float | None,
    logit_softcap: float | None,
) -> tuple[tuple[int, float | None, float | None], tuple[torch.Tensor, ...]]:
    tensors = (logits,)
    reject_autograd(*tensors, operator="vocab_topk")
    validated = validate_vocab_topk(logits, k, logit_scale=logit_scale, logit_softcap=logit_softcap)
    require_supported_sampling_device(logits.device, operator="vocab_topk")
    return validated, tensors


def _validate_verify(  # noqa: PLR0913 - mirrors public speculative_verify surface
    target_logits: torch.Tensor,
    draft_tokens: torch.Tensor,
    draft_probs: torch.Tensor | None,
    raw: _RawControls,
    *,
    draft_prob_indices: torch.Tensor | None,
    valid_len: torch.Tensor | None,
    logit_offsets: torch.Tensor | None,
    seen_mask: torch.Tensor | None,
    token_counts: torch.Tensor | None,
    state_indices: torch.Tensor | None,
    token_bitmask: torch.Tensor | None,
    block_verification: bool,
) -> tuple[SamplingControls, tuple[torch.Tensor, ...]]:
    tensors = (
        *_only_tensors(
            target_logits,
            draft_tokens,
            draft_probs,
            draft_prob_indices,
            valid_len,
            logit_offsets,
            seen_mask,
            token_counts,
            state_indices,
            token_bitmask,
        ),
        *raw.tensors(),
    )
    reject_autograd(*tensors, operator="speculative_verify")
    controls = validate_speculative_verify(
        target_logits,
        draft_tokens,
        draft_probs,
        draft_prob_indices=draft_prob_indices,
        valid_len=valid_len,
        logit_offsets=logit_offsets,
        temperature=raw.temperature,
        top_k=raw.top_k,
        top_p=raw.top_p,
        min_p=raw.min_p,
        presence_penalty=raw.presence_penalty,
        frequency_penalty=raw.frequency_penalty,
        repetition_penalty=raw.repetition_penalty,
        seen_mask=seen_mask,
        token_counts=token_counts,
        state_indices=state_indices,
        token_bitmask=token_bitmask,
        seed=raw.seed,
        pos=raw.pos,
        block_verification=block_verification,
        logit_scale=raw.logit_scale,
        logit_softcap=raw.logit_softcap,
    )
    require_supported_sampling_device(target_logits.device, operator="speculative_verify")
    return controls, tensors


@torch.library.custom_op("piper_kernels::top_k_top_p_sample", mutates_args=())
def _top_k_top_p_sample_op(  # noqa: PLR0913, PLR0917
    logits: torch.Tensor,
    seen_mask: torch.Tensor | None = None,
    token_counts: torch.Tensor | None = None,
    state_indices: torch.Tensor | None = None,
    token_bitmask: torch.Tensor | None = None,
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
    seed: int = 0,
    seed_tensor: torch.Tensor | None = None,
    pos: int = 0,
    pos_tensor: torch.Tensor | None = None,
    logit_scale: float | None = None,
    logit_softcap: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    raw = _RawControls(
        _pick(temperature, temperature_tensor),
        _pick(top_k, top_k_tensor),
        _pick(top_p, top_p_tensor),
        _pick(min_p, min_p_tensor),
        _pick(presence_penalty, presence_penalty_tensor),
        _pick(frequency_penalty, frequency_penalty_tensor),
        _pick(repetition_penalty, repetition_penalty_tensor),
        _pick(seed, seed_tensor),
        _pick(pos, pos_tensor),
        logit_scale=logit_scale,
        logit_softcap=logit_softcap,
    )
    tensors = (
        *_only_tensors(logits, seen_mask, token_counts, state_indices, token_bitmask),
        *raw.tensors(),
    )
    controls = _PREVALIDATED_SAMPLE.consume(tensors)
    if controls is None:
        controls, _ = _validate_sample(
            logits,
            raw,
            seen_mask=seen_mask,
            token_counts=token_counts,
            state_indices=state_indices,
            token_bitmask=token_bitmask,
        )
    require_supported_sampling_target(logits.device, operator="top_k_top_p_sample")
    return dispatch.launch_top_k_top_p_sample(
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
    seen_mask: torch.Tensor | None = None,
    token_counts: torch.Tensor | None = None,
    state_indices: torch.Tensor | None = None,
    token_bitmask: torch.Tensor | None = None,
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
    seed: int = 0,
    seed_tensor: torch.Tensor | None = None,
    pos: int = 0,
    pos_tensor: torch.Tensor | None = None,
    logit_scale: float | None = None,
    logit_softcap: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    raw = _RawControls(
        _pick(temperature, temperature_tensor),
        _pick(top_k, top_k_tensor),
        _pick(top_p, top_p_tensor),
        _pick(min_p, min_p_tensor),
        _pick(presence_penalty, presence_penalty_tensor),
        _pick(frequency_penalty, frequency_penalty_tensor),
        _pick(repetition_penalty, repetition_penalty_tensor),
        _pick(seed, seed_tensor),
        _pick(pos, pos_tensor),
        logit_scale=logit_scale,
        logit_softcap=logit_softcap,
    )
    _validate_sample(
        logits,
        raw,
        seen_mask=seen_mask,
        token_counts=token_counts,
        state_indices=state_indices,
        token_bitmask=token_bitmask,
    )
    return _alloc_sample_outputs(logits)


@torch.library.custom_op("piper_kernels::vocab_topk", mutates_args=())
def _vocab_topk_op(
    logits: torch.Tensor,
    k: int,
    logit_scale: float | None = None,
    logit_softcap: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    validated = _PREVALIDATED_TOPK.consume((logits,))
    if validated is None:
        validated, _ = _validate_topk(
            logits,
            k,
            logit_scale=logit_scale,
            logit_softcap=logit_softcap,
        )
    require_supported_sampling_target(logits.device, operator="vocab_topk")
    validated_k, validated_scale, validated_softcap = validated
    return dispatch.launch_vocab_topk(
        logits,
        validated_k,
        logit_scale=validated_scale,
        logit_softcap=validated_softcap,
    )


@_vocab_topk_op.register_fake
def _vocab_topk_fake(
    logits: torch.Tensor,
    k: int,
    logit_scale: float | None = None,
    logit_softcap: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    (validated_k, _validated_scale, _validated_softcap), _ = _validate_topk(
        logits,
        k,
        logit_scale=logit_scale,
        logit_softcap=logit_softcap,
    )
    return _alloc_topk_outputs(logits, validated_k)


@torch.library.custom_op("piper_kernels::speculative_verify", mutates_args=())
def _speculative_verify_op(  # noqa: PLR0913, PLR0917
    target_logits: torch.Tensor,
    draft_tokens: torch.Tensor,
    draft_probs: torch.Tensor | None = None,
    valid_len: torch.Tensor | None = None,
    logit_offsets: torch.Tensor | None = None,
    seen_mask: torch.Tensor | None = None,
    token_counts: torch.Tensor | None = None,
    state_indices: torch.Tensor | None = None,
    token_bitmask: torch.Tensor | None = None,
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
    seed: int = 0,
    seed_tensor: torch.Tensor | None = None,
    pos: int = 0,
    pos_tensor: torch.Tensor | None = None,
    block_verification: bool = False,
    logit_scale: float | None = None,
    logit_softcap: float | None = None,
    draft_prob_indices: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    raw = _RawControls(
        _pick(temperature, temperature_tensor),
        _pick(top_k, top_k_tensor),
        _pick(top_p, top_p_tensor),
        _pick(min_p, min_p_tensor),
        _pick(presence_penalty, presence_penalty_tensor),
        _pick(frequency_penalty, frequency_penalty_tensor),
        _pick(repetition_penalty, repetition_penalty_tensor),
        _pick(seed, seed_tensor),
        _pick(pos, pos_tensor),
        logit_scale=logit_scale,
        logit_softcap=logit_softcap,
    )
    tensors = (
        *_only_tensors(
            target_logits,
            draft_tokens,
            draft_probs,
            draft_prob_indices,
            valid_len,
            logit_offsets,
            seen_mask,
            token_counts,
            state_indices,
            token_bitmask,
        ),
        *raw.tensors(),
    )
    controls = _PREVALIDATED_VERIFY.consume(tensors)
    if controls is None:
        controls, _ = _validate_verify(
            target_logits,
            draft_tokens,
            draft_probs,
            raw,
            draft_prob_indices=draft_prob_indices,
            valid_len=valid_len,
            logit_offsets=logit_offsets,
            seen_mask=seen_mask,
            token_counts=token_counts,
            state_indices=state_indices,
            token_bitmask=token_bitmask,
            block_verification=block_verification,
        )
    require_supported_sampling_target(target_logits.device, operator="speculative_verify")
    return dispatch.launch_speculative_verify(
        target_logits,
        draft_tokens,
        draft_probs,
        controls,
        draft_prob_indices=draft_prob_indices,
        valid_len=valid_len,
        logit_offsets=logit_offsets,
        seen_mask=seen_mask,
        token_counts=token_counts,
        state_indices=state_indices,
        token_bitmask=token_bitmask,
        block_verification=block_verification,
    )


@_speculative_verify_op.register_fake
def _speculative_verify_fake(  # noqa: PLR0913, PLR0917
    target_logits: torch.Tensor,
    draft_tokens: torch.Tensor,
    draft_probs: torch.Tensor | None = None,
    valid_len: torch.Tensor | None = None,
    logit_offsets: torch.Tensor | None = None,
    seen_mask: torch.Tensor | None = None,
    token_counts: torch.Tensor | None = None,
    state_indices: torch.Tensor | None = None,
    token_bitmask: torch.Tensor | None = None,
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
    seed: int = 0,
    seed_tensor: torch.Tensor | None = None,
    pos: int = 0,
    pos_tensor: torch.Tensor | None = None,
    block_verification: bool = False,
    logit_scale: float | None = None,
    logit_softcap: float | None = None,
    draft_prob_indices: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    raw = _RawControls(
        _pick(temperature, temperature_tensor),
        _pick(top_k, top_k_tensor),
        _pick(top_p, top_p_tensor),
        _pick(min_p, min_p_tensor),
        _pick(presence_penalty, presence_penalty_tensor),
        _pick(frequency_penalty, frequency_penalty_tensor),
        _pick(repetition_penalty, repetition_penalty_tensor),
        _pick(seed, seed_tensor),
        _pick(pos, pos_tensor),
        logit_scale=logit_scale,
        logit_softcap=logit_softcap,
    )
    _validate_verify(
        target_logits,
        draft_tokens,
        draft_probs,
        raw,
        draft_prob_indices=draft_prob_indices,
        valid_len=valid_len,
        logit_offsets=logit_offsets,
        seen_mask=seen_mask,
        token_counts=token_counts,
        state_indices=state_indices,
        token_bitmask=token_bitmask,
        block_verification=block_verification,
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
    logit_scale: float | None = None,
    logit_softcap: float | None = None,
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
    logit_scale: float | None = None,
    logit_softcap: float | None = None,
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
    logit_scale: float | None = None,
    logit_softcap: float | None = None,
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
    logit_scale: float | None = None,
    logit_softcap: float | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Stateless GPU top-k / top-p / min-p vocabulary sampling with optional penalties and bitmask.

    Applies transforms in vLLM / SGLang / OpenAI order without mutating caller tensors:
    ``logit_scale -> logit_softcap -> token_bitmask -> penalties (repetition, presence, frequency)
    -> temperature -> top_k -> top_p -> min_p -> Philox4x32-10 inverse-CDF sample``.

    When provided, ``logit_scale`` (``z * logit_scale``) and ``logit_softcap``
    (``c * tanh(z / c)``) are fused in FP32 on logit load before masking, penalties, and
    temperature scaling. Both must be finite positive floats when not ``None``.

    All sampling controls accept Python scalars, 0-D / 1-element GPU tensors, or per-row GPU
    tensors matching ``logits.shape[:-1]`` so mixed greedy (``temperature <= 0``) and stochastic
    batches execute inside a single CUDA/HIP Graph with zero host syncs.

    When ``return_probs=True``, returns ``(token_ids, token_probs)``. For stochastic rows
    (``temperature > 0``), ``token_probs`` is the post-truncation normalized probability of the
    sampled token; for greedy rows (``temperature <= 0``), ``token_probs`` is the raw ``T=1.0``
    softmax probability of the argmax token so adaptive ``draft_p_min`` stopping works on greedy
    drafting as well.
    """
    # PyTorch's custom_op autograd wrapper strips grad before backend dispatch, so check here.
    raw = _RawControls(
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        min_p=min_p,
        presence_penalty=presence_penalty,
        frequency_penalty=frequency_penalty,
        repetition_penalty=repetition_penalty,
        seed=seed,
        pos=pos,
        logit_scale=logit_scale,
        logit_softcap=logit_softcap,
    )
    controls, tensors = _validate_sample(
        logits,
        raw,
        seen_mask=seen_mask,
        token_counts=token_counts,
        state_indices=state_indices,
        token_bitmask=token_bitmask,
        return_probs=return_probs,
    )
    with _PREVALIDATED_SAMPLE.bind(tensors, controls):
        token_ids, token_probs = _top_k_top_p_sample_op(
            logits,
            seen_mask,
            token_counts,
            state_indices,
            token_bitmask,
            *controls.to_op_args(),
            controls.logit_scale,
            controls.logit_softcap,
        )
    return (token_ids, token_probs) if return_probs else token_ids


def vocab_topk(
    logits: torch.Tensor,
    k: int,
    *,
    logit_scale: float | None = None,
    logit_softcap: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Stateless GPU exact top-k (``1 <= k <= min(vocab_size, 64)``) with lowest-ID tie-breaking.

    Returns ``(values, indices)`` of shape ``(*logits.shape[:-1], k)`` sorted descending along the
    last dimension, with ``values.dtype == logits.dtype`` and ``indices.dtype == torch.int64``.
    Ties are broken deterministically in favor of the lowest vocabulary index.

    When provided, optional FP32 ``logit_scale`` (``z * logit_scale``) and ``logit_softcap``
    (``c * tanh(z / c)``) are fused on logit load before ranking, and ``values`` holds the
    transformed top-k logits cast to ``logits.dtype``.

    Uses a 1-pass argmax path for ``k == 1`` and a 2-pass histogram-pruned fast path with guarded
    exact 8-bit radix fallback for ``2 <= k <= 64``, with zero host syncs so callers can capture it
    inside CUDA/HIP Graphs and ``torch.compile``.
    """
    validated, tensors = _validate_topk(
        logits,
        k,
        logit_scale=logit_scale,
        logit_softcap=logit_softcap,
    )
    validated_k, validated_scale, validated_softcap = validated
    with _PREVALIDATED_TOPK.bind(tensors, validated):
        return _vocab_topk_op(logits, validated_k, validated_scale, validated_softcap)


def speculative_verify(  # noqa: PLR0913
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
    """Stateless GPU Leviathan/Chen or Block Verification over padded or ragged batches.

    Verifies up to ``K`` draft tokens per sequence against ``target_logits`` (padded
    ``[B, K + 1, V]`` when ``logit_offsets is None``, or ragged ``[M, V]`` indexed by
    ``logit_offsets[b] + j``). Optional FP32 ``logit_scale`` (``z * logit_scale``) and
    ``logit_softcap`` (``c * tanh(z / c)``) are fused on ``target_logits`` load before
    ``token_bitmask``, penalties, temperature, and truncation (``draft_probs`` is unaffected).
    Returns ``(output_tokens, num_accepted, next_token)`` where:

    - ``output_tokens`` (``int64[B, K + 1]``) holds accepted drafts in ``[0 .. num_accepted - 1]``,
      the replacement or bonus token at ``num_accepted``, and ``-1`` padding after ``num_accepted``.
    - ``num_accepted`` (``int32[B]``) is the accepted draft count in ``[0, valid_len[b]]``.
    - ``next_token`` (``int64[B]``) is the newly sampled replacement or bonus token (``-1`` when
      ``valid_len[b] < 0`` marks an inactive padded CUDA-Graph slot).

    When ``draft_probs is None``, uses exact greedy matching for ``temperature <= 0`` and lossless
    Dirac draft verification (``q_j = delta(draft_tokens[b, j])``) for ``temperature > 0``. When
    ``draft_probs`` is provided—either dense ``[B, K, V]`` (``draft_prob_indices is None``) or
    sparse ``[B, K, C]`` (``C >= 1``) paired with ``draft_prob_indices`` (``int32``/``int64``
    ``[B, K, C]``, e.g. from ``candidate_selector(..., return_probs=True)`` or ``vocab_topk``)—
    runs exact Leviathan/Chen acceptance (``u * q < p``) and residual resampling
    (``norm(max(0, p - q))``), or lossless Block Verification (Sun et al., NeurIPS 2024
    Algorithm 2) when ``block_verification=True``. In sparse mode, indices outside ``[0, V)`` are
    ignored as ``0.0``, negative probabilities are clamped to ``0.0``, and duplicate valid indices
    within a ``(b, j)`` row sum their clamped probabilities (scatter-add semantics). Intra-round
    penalties for ``draft_tokens[b, 0 .. j - 1]`` are applied in registers without mutating
    ``seen_mask`` or ``token_counts``.
    """
    raw = _RawControls(
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        min_p=min_p,
        presence_penalty=presence_penalty,
        frequency_penalty=frequency_penalty,
        repetition_penalty=repetition_penalty,
        seed=seed,
        pos=pos,
        logit_scale=logit_scale,
        logit_softcap=logit_softcap,
    )
    controls, tensors = _validate_verify(
        target_logits,
        draft_tokens,
        draft_probs,
        raw,
        draft_prob_indices=draft_prob_indices,
        valid_len=valid_len,
        logit_offsets=logit_offsets,
        seen_mask=seen_mask,
        token_counts=token_counts,
        state_indices=state_indices,
        token_bitmask=token_bitmask,
        block_verification=block_verification,
    )
    with _PREVALIDATED_VERIFY.bind(tensors, controls):
        return _speculative_verify_op(
            target_logits,
            draft_tokens,
            draft_probs,
            valid_len,
            logit_offsets,
            seen_mask,
            token_counts,
            state_indices,
            token_bitmask,
            *controls.to_op_args(),
            block_verification,
            controls.logit_scale,
            controls.logit_softcap,
            draft_prob_indices,
        )


__all__ = [
    "speculative_verify",
    "top_k_top_p_sample",
    "vocab_topk",
]
