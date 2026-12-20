"""Public API, ``custom_op`` registration, and fake impl for ``candidate_selector``."""

from __future__ import annotations

from typing import Literal, overload

import torch

from piper_kernels._validation import PrevalidationSlot, is_fake_or_compiling, reject_autograd

from . import dispatch
from .validation import (
    SelectorControls,
    require_supported_candidate_selector_device,
    validate_candidate_selector,
)

_PREVALIDATED_SELECTOR: PrevalidationSlot[SelectorControls] = PrevalidationSlot(
    "piper_candidate_selector_validated_state"
)


def _pick[T](scalar: T, tensor: torch.Tensor | None) -> T | torch.Tensor:
    return scalar if tensor is None else tensor


def _validate_call(  # noqa: PLR0913 - mirrors public candidate_selector surface
    candidate_ids: torch.Tensor,
    unary_logits: torch.Tensor,
    hidden_gate: torch.Tensor,
    anchor_ids: torch.Tensor,
    predecessor_codebook: torch.Tensor,
    successor_codebook: torch.Tensor,
    *,
    temperature: float | torch.Tensor,
    seed: int | torch.Tensor,
    pos: int | torch.Tensor,
    return_probs: bool,
    check_target: bool | None = None,
    consume_prevalidated: bool = False,
) -> tuple[SelectorControls, tuple[torch.Tensor, ...]]:
    tensors = tuple(
        v
        for v in (
            candidate_ids,
            unary_logits,
            hidden_gate,
            anchor_ids,
            predecessor_codebook,
            successor_codebook,
            temperature,
            seed,
            pos,
        )
        if isinstance(v, torch.Tensor)
    )
    if consume_prevalidated:
        cached = _PREVALIDATED_SELECTOR.consume(tensors)
        if cached is not None:
            return cached, tensors
    reject_autograd(*tensors, operator="candidate_selector")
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
    require_supported_candidate_selector_device(
        candidate_ids.device,
        operator="candidate_selector",
        check_target=(not is_fake_or_compiling(tensors)) if check_target is None else check_target,
    )
    return controls, tensors


@torch.library.custom_op("piper_kernels::candidate_selector", mutates_args=())
def _candidate_selector_op(  # noqa: PLR0913, PLR0917 - flat custom_op schema
    candidate_ids: torch.Tensor,
    unary_logits: torch.Tensor,
    hidden_gate: torch.Tensor,
    anchor_ids: torch.Tensor,
    predecessor_codebook: torch.Tensor,
    successor_codebook: torch.Tensor,
    temperature: float = 0.0,
    temperature_tensor: torch.Tensor | None = None,
    seed: int = 0,
    seed_tensor: torch.Tensor | None = None,
    pos: int = 0,
    pos_tensor: torch.Tensor | None = None,
    return_probs: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    controls, _ = _validate_call(
        candidate_ids,
        unary_logits,
        hidden_gate,
        anchor_ids,
        predecessor_codebook,
        successor_codebook,
        temperature=_pick(temperature, temperature_tensor),
        seed=_pick(seed, seed_tensor),
        pos=_pick(pos, pos_tensor),
        return_probs=return_probs,
        consume_prevalidated=True,
    )
    if candidate_ids.device.type == "meta":
        return dispatch.alloc_outputs(candidate_ids, return_probs=return_probs)
    return dispatch.launch_candidate_selector(
        candidate_ids,
        unary_logits,
        hidden_gate,
        anchor_ids,
        predecessor_codebook,
        successor_codebook,
        controls,
        return_probs=return_probs,
    )


@_candidate_selector_op.register_fake
def _candidate_selector_fake(  # noqa: PLR0913, PLR0917 - mirrors custom_op schema
    candidate_ids: torch.Tensor,
    unary_logits: torch.Tensor,
    hidden_gate: torch.Tensor,
    anchor_ids: torch.Tensor,
    predecessor_codebook: torch.Tensor,
    successor_codebook: torch.Tensor,
    temperature: float = 0.0,
    temperature_tensor: torch.Tensor | None = None,
    seed: int = 0,
    seed_tensor: torch.Tensor | None = None,
    pos: int = 0,
    pos_tensor: torch.Tensor | None = None,
    return_probs: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    _validate_call(
        candidate_ids,
        unary_logits,
        hidden_gate,
        anchor_ids,
        predecessor_codebook,
        successor_codebook,
        temperature=_pick(temperature, temperature_tensor),
        seed=_pick(seed, seed_tensor),
        pos=_pick(pos, pos_tensor),
        return_probs=return_probs,
        check_target=False,
    )
    return dispatch.alloc_outputs(candidate_ids, return_probs=return_probs)


@overload
def candidate_selector(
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
    return_probs: Literal[False] = False,
) -> torch.Tensor: ...


@overload
def candidate_selector(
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
    return_probs: Literal[True],
) -> tuple[torch.Tensor, torch.Tensor]: ...


@overload
def candidate_selector(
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
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]: ...


def candidate_selector(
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
    """Fused GPU pairwise candidate path selector over top-k draft candidates.

    Walks ``seq_len`` draft positions sequentially from left to right inside a single GPU launch
    (one CTA per batch element). Starting from ``prev = anchor_ids[b]`` at slot ``0`` and chaining
    ``prev = selected_ids[b, t - 1]`` for ``t >= 1``, each slot scores its ``K`` candidates
    (``1 <= K <= 64``) in FP32:

        ``score[b, t, c] = unary_logits[b, t, c]
                         + <predecessor_codebook[prev] * hidden_gate[b, t],
                            successor_codebook[candidate_ids[b, t, c]]>``

    Out-of-range token IDs (``< 0`` or ``>= vocab_size``) safely contribute zero from the
    codebooks without out-of-bounds memory access.

    Controls ``temperature``, ``seed``, and ``pos`` accept Python scalars or 0-D / 1-element /
    per-batch ``[B]`` GPU tensors so mixed greedy (``temperature <= 0``) and stochastic
    (``temperature > 0``) batches execute inside a single CUDA/HIP Graph with zero host syncs:

    - Greedy rows (``temperature <= 0``, default) pick ``argmax`` over the ``K`` candidates with
      deterministic lowest-slot tie-breaking.
    - Stochastic rows (``temperature > 0``) compute ``softmax(score / temperature)`` in FP32 and
      sample a candidate slot via inverse-CDF using Philox4x32-10 lane 0 keyed by
      ``(seed, pos + t)``.

    Returns ``selected_ids`` (``int64[B, S]``) when ``return_probs=False``, or
    ``(selected_ids, candidate_probs)`` with ``candidate_probs`` (``float32[B, S, K]``) when
    ``return_probs=True`` (raw ``T = 1.0`` softmax on greedy rows, ``temperature`` softmax on
    stochastic rows).
    """
    controls, tensors = _validate_call(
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
    with _PREVALIDATED_SELECTOR.bind(tensors, controls):
        selected_ids, candidate_probs = _candidate_selector_op(
            candidate_ids,
            unary_logits,
            hidden_gate,
            anchor_ids,
            predecessor_codebook,
            successor_codebook,
            controls.temperature,
            controls.temperature_tensor,
            controls.seed,
            controls.seed_tensor,
            controls.pos,
            controls.pos_tensor,
            return_probs,
        )
    return (selected_ids, candidate_probs) if return_probs else selected_ids


__all__ = ["candidate_selector"]
