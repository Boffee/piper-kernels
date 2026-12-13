"""Public API, ``torch.library.custom_op`` registration, and fake impls for sampling ops."""

from __future__ import annotations

from typing import Any, Literal, overload

import torch

from piper_kernels._validation import (
    INT64_MAX,
    PrevalidationSlot,
    is_fake_or_compiling,
    reject_autograd,
)

from . import dispatch
from .validation import (
    ValidatedSamplingControls,
    require_supported_sampling_device,
    validate_speculative_verify,
    validate_top_k_top_p_sample,
)

_INT64_MIN = -(1 << 63)
_UINT64_MAX = (1 << 64) - 1
_PREVALIDATED_SAMPLE: PrevalidationSlot[ValidatedSamplingControls] = PrevalidationSlot(
    "sampling_top_k_top_p_validated_state"
)
_PREVALIDATED_VERIFY: PrevalidationSlot[ValidatedSamplingControls] = PrevalidationSlot(
    "sampling_speculative_verify_validated_state"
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


def _split_float_ctrl(
    val: float | torch.Tensor | None, default: float
) -> tuple[float, torch.Tensor | None]:
    if val is None:
        return default, None
    return (default, val) if isinstance(val, torch.Tensor) else (val, None)


def _split_int_ctrl(
    val: int | torch.Tensor | None, *, is_seed: bool = False
) -> tuple[int, torch.Tensor | None]:
    if val is None:
        return 0, None
    if isinstance(val, torch.Tensor):
        return 0, val
    if is_seed and not isinstance(val, (bool, torch.SymInt)) and isinstance(val, int):
        if val < _INT64_MIN or val > _UINT64_MAX:
            raise ValueError(f"seed must fit in 64-bit signed or unsigned integer, got {val}")
        if val > INT64_MAX:
            return val - (1 << 64), None
    return val, None


def _split_all_controls(
    *,
    temperature: float | torch.Tensor,
    top_k: int | torch.Tensor | None,
    top_p: float | torch.Tensor | None,
    min_p: float | torch.Tensor | None,
    presence_penalty: float | torch.Tensor,
    frequency_penalty: float | torch.Tensor,
    repetition_penalty: float | torch.Tensor,
    seed: int | torch.Tensor,
    pos: int | torch.Tensor,
) -> tuple[Any, ...]:
    return (
        *_split_float_ctrl(temperature, 1.0),
        *_split_int_ctrl(top_k),
        *_split_float_ctrl(top_p, 1.0),
        *_split_float_ctrl(min_p, 0.0),
        *_split_float_ctrl(presence_penalty, 0.0),
        *_split_float_ctrl(frequency_penalty, 0.0),
        *_split_float_ctrl(repetition_penalty, 1.0),
        *_split_int_ctrl(seed, is_seed=True),
        *_split_int_ctrl(pos),
    )


def _ctrl_tensors(ctrl_pairs: tuple[Any, ...]) -> tuple[torch.Tensor, ...]:
    return tuple(t for t in ctrl_pairs[1::2] if isinstance(t, torch.Tensor))


_CONTROL_NAMES = (
    "temperature",
    "top_k",
    "top_p",
    "min_p",
    "presence_penalty",
    "frequency_penalty",
    "repetition_penalty",
    "seed",
    "pos",
)


def _merge_op_controls(ctrl_pairs: tuple[Any, ...]) -> dict[str, Any]:
    return {
        name: ctrl_pairs[2 * i] if ctrl_pairs[2 * i + 1] is None else ctrl_pairs[2 * i + 1]
        for i, name in enumerate(_CONTROL_NAMES)
    }


def _validate_sample_op(
    logits: torch.Tensor,
    seen_mask: torch.Tensor | None,
    token_counts: torch.Tensor | None,
    state_indices: torch.Tensor | None,
    token_bitmask: torch.Tensor | None,
    ctrl_pairs: tuple[Any, ...],
) -> ValidatedSamplingControls:
    reject_autograd(
        logits,
        seen_mask,
        token_counts,
        state_indices,
        token_bitmask,
        *_ctrl_tensors(ctrl_pairs),
        operator="top_k_top_p_sample",
    )
    return validate_top_k_top_p_sample(
        logits,
        **_merge_op_controls(ctrl_pairs),
        seen_mask=seen_mask,
        token_counts=token_counts,
        state_indices=state_indices,
        token_bitmask=token_bitmask,
        return_probs=True,
    )


def _validate_verify_op(
    target_logits: torch.Tensor,
    draft_tokens: torch.Tensor,
    draft_probs: torch.Tensor | None,
    valid_len: torch.Tensor | None,
    logit_offsets: torch.Tensor | None,
    seen_mask: torch.Tensor | None,
    token_counts: torch.Tensor | None,
    state_indices: torch.Tensor | None,
    token_bitmask: torch.Tensor | None,
    ctrl_pairs: tuple[Any, ...],
) -> ValidatedSamplingControls:
    reject_autograd(
        target_logits,
        draft_tokens,
        draft_probs,
        valid_len,
        logit_offsets,
        seen_mask,
        token_counts,
        state_indices,
        token_bitmask,
        *_ctrl_tensors(ctrl_pairs),
        operator="speculative_verify",
    )
    return validate_speculative_verify(
        target_logits,
        draft_tokens,
        draft_probs,
        valid_len=valid_len,
        logit_offsets=logit_offsets,
        **_merge_op_controls(ctrl_pairs),
        seen_mask=seen_mask,
        token_counts=token_counts,
        state_indices=state_indices,
        token_bitmask=token_bitmask,
    )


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
) -> tuple[torch.Tensor, torch.Tensor]:
    ctrl_pairs = (
        temperature,
        temperature_tensor,
        top_k,
        top_k_tensor,
        top_p,
        top_p_tensor,
        min_p,
        min_p_tensor,
        presence_penalty,
        presence_penalty_tensor,
        frequency_penalty,
        frequency_penalty_tensor,
        repetition_penalty,
        repetition_penalty_tensor,
        seed,
        seed_tensor,
        pos,
        pos_tensor,
    )
    tensors = (
        logits,
        seen_mask,
        token_counts,
        state_indices,
        token_bitmask,
        *_ctrl_tensors(ctrl_pairs),
    )
    controls = _PREVALIDATED_SAMPLE.consume(tensors)
    if controls is None:
        controls = _validate_sample_op(
            logits, seen_mask, token_counts, state_indices, token_bitmask, ctrl_pairs
        )
        require_supported_sampling_device(
            logits.device,
            operator="top_k_top_p_sample",
            check_target=not is_fake_or_compiling(tensors),
        )
    if logits.device.type == "meta":
        return _alloc_sample_outputs(logits)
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
) -> tuple[torch.Tensor, torch.Tensor]:
    ctrl_pairs = (
        temperature,
        temperature_tensor,
        top_k,
        top_k_tensor,
        top_p,
        top_p_tensor,
        min_p,
        min_p_tensor,
        presence_penalty,
        presence_penalty_tensor,
        frequency_penalty,
        frequency_penalty_tensor,
        repetition_penalty,
        repetition_penalty_tensor,
        seed,
        seed_tensor,
        pos,
        pos_tensor,
    )
    _validate_sample_op(logits, seen_mask, token_counts, state_indices, token_bitmask, ctrl_pairs)
    require_supported_sampling_device(
        logits.device, operator="top_k_top_p_sample", check_target=False
    )
    return _alloc_sample_outputs(logits)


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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ctrl_pairs = (
        temperature,
        temperature_tensor,
        top_k,
        top_k_tensor,
        top_p,
        top_p_tensor,
        min_p,
        min_p_tensor,
        presence_penalty,
        presence_penalty_tensor,
        frequency_penalty,
        frequency_penalty_tensor,
        repetition_penalty,
        repetition_penalty_tensor,
        seed,
        seed_tensor,
        pos,
        pos_tensor,
    )
    tensors = (
        target_logits,
        draft_tokens,
        draft_probs,
        valid_len,
        logit_offsets,
        seen_mask,
        token_counts,
        state_indices,
        token_bitmask,
        *_ctrl_tensors(ctrl_pairs),
    )
    controls = _PREVALIDATED_VERIFY.consume(tensors)
    if controls is None:
        controls = _validate_verify_op(
            target_logits,
            draft_tokens,
            draft_probs,
            valid_len,
            logit_offsets,
            seen_mask,
            token_counts,
            state_indices,
            token_bitmask,
            ctrl_pairs,
        )
        require_supported_sampling_device(
            target_logits.device,
            operator="speculative_verify",
            check_target=not is_fake_or_compiling(tensors),
        )
    if target_logits.device.type == "meta":
        return _alloc_verify_outputs(draft_tokens)
    return dispatch.launch_speculative_verify(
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ctrl_pairs = (
        temperature,
        temperature_tensor,
        top_k,
        top_k_tensor,
        top_p,
        top_p_tensor,
        min_p,
        min_p_tensor,
        presence_penalty,
        presence_penalty_tensor,
        frequency_penalty,
        frequency_penalty_tensor,
        repetition_penalty,
        repetition_penalty_tensor,
        seed,
        seed_tensor,
        pos,
        pos_tensor,
    )
    _validate_verify_op(
        target_logits,
        draft_tokens,
        draft_probs,
        valid_len,
        logit_offsets,
        seen_mask,
        token_counts,
        state_indices,
        token_bitmask,
        ctrl_pairs,
    )
    require_supported_sampling_device(
        target_logits.device, operator="speculative_verify", check_target=False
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
    if not isinstance(return_probs, bool):
        raise TypeError(f"return_probs must be a bool, got {type(return_probs).__name__}")
    ctrl_pairs = _split_all_controls(
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        min_p=min_p,
        presence_penalty=presence_penalty,
        frequency_penalty=frequency_penalty,
        repetition_penalty=repetition_penalty,
        seed=seed,
        pos=pos,
    )
    tensors = (
        logits,
        seen_mask,
        token_counts,
        state_indices,
        token_bitmask,
        *_ctrl_tensors(ctrl_pairs),
    )
    # PyTorch's custom_op autograd wrapper strips grad before backend dispatch, so check here.
    controls = _validate_sample_op(
        logits, seen_mask, token_counts, state_indices, token_bitmask, ctrl_pairs
    )
    require_supported_sampling_device(
        logits.device,
        operator="top_k_top_p_sample",
        check_target=not is_fake_or_compiling(tensors),
    )
    with _PREVALIDATED_SAMPLE.bind(tensors, controls):
        token_ids, token_probs = _top_k_top_p_sample_op(
            logits,
            seen_mask,
            token_counts,
            state_indices,
            token_bitmask,
            *ctrl_pairs,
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
    ctrl_pairs = _split_all_controls(
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        min_p=min_p,
        presence_penalty=presence_penalty,
        frequency_penalty=frequency_penalty,
        repetition_penalty=repetition_penalty,
        seed=seed,
        pos=pos,
    )
    tensors = (
        target_logits,
        draft_tokens,
        draft_probs,
        valid_len,
        logit_offsets,
        seen_mask,
        token_counts,
        state_indices,
        token_bitmask,
        *_ctrl_tensors(ctrl_pairs),
    )
    controls = _validate_verify_op(
        target_logits,
        draft_tokens,
        draft_probs,
        valid_len,
        logit_offsets,
        seen_mask,
        token_counts,
        state_indices,
        token_bitmask,
        ctrl_pairs,
    )
    require_supported_sampling_device(
        target_logits.device,
        operator="speculative_verify",
        check_target=not is_fake_or_compiling(tensors),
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
            *ctrl_pairs,
        )


__all__ = [
    "speculative_verify",
    "top_k_top_p_sample",
]
