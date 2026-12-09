"""Pure-Python compile-safe metadata validation for sampling and speculative verification."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import cast

import torch

from piper_kernels._validation import (
    INT64_MAX,
    require_strided,
    validate_finite_float,
    validate_nonnegative_int,
    validate_positive_finite_float,
)

_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_INT_DTYPES = (torch.int32, torch.int64)
_INT64_MIN = -(1 << 63)
_UINT64_MAX = (1 << 64) - 1


@dataclass(frozen=True, slots=True)
class ValidatedSamplingControls:
    """Normalized scalar defaults and optional GPU control tensors for sampling."""

    temperature: float
    temperature_tensor: torch.Tensor | None
    top_k: int
    top_k_tensor: torch.Tensor | None
    top_p: float
    top_p_tensor: torch.Tensor | None
    min_p: float
    min_p_tensor: torch.Tensor | None
    presence_penalty: float
    presence_penalty_tensor: torch.Tensor | None
    frequency_penalty: float
    frequency_penalty_tensor: torch.Tensor | None
    repetition_penalty: float
    repetition_penalty_tensor: torch.Tensor | None
    seed: int
    seed_tensor: torch.Tensor | None
    pos: int
    pos_tensor: torch.Tensor | None


def _is_symbolic(value: object) -> bool:
    return isinstance(value, (torch.SymInt, torch.SymFloat))


def _check_control_tensor(
    tensor: torch.Tensor,
    *,
    name: str,
    allowed_dtypes: tuple[torch.dtype, ...],
    device: torch.device,
    batch_shape: tuple[int | torch.SymInt, ...],
    batch_size: int | torch.SymInt,
) -> torch.Tensor:
    tensor = require_strided(tensor, name=name)
    if tensor.device != device:
        raise ValueError(f"{name} must be on {device}, got {tensor.device}")
    if tensor.dtype not in allowed_dtypes:
        allowed = ", ".join(str(dt) for dt in allowed_dtypes)
        raise ValueError(f"{name} must have dtype in ({allowed}), got {tensor.dtype}")
    shape = tuple(tensor.shape)
    if shape in ((), (1,), (batch_size,), batch_shape):
        return tensor
    raise ValueError(
        f"{name} must have shape (), (1,), ({batch_size},), or {batch_shape}, got {shape}"
    )


def _validate_float_control(
    value: float | torch.Tensor | None,
    *,
    name: str,
    default: float,
    device: torch.device,
    batch_shape: tuple[int | torch.SymInt, ...],
    batch_size: int | torch.SymInt,
    min_value: float | None = None,
    min_inclusive: bool = True,
    max_value: float | None = None,
) -> tuple[float, torch.Tensor | None]:
    if value is None:
        return default, None
    if isinstance(value, torch.Tensor):
        checked = _check_control_tensor(
            value,
            name=name,
            allowed_dtypes=_FLOAT_DTYPES,
            device=device,
            batch_shape=batch_shape,
            batch_size=batch_size,
        )
        return default, checked
    if min_value == 0.0 and not min_inclusive:
        scalar = validate_positive_finite_float(value, f"{name} must be finite and positive")
    else:
        scalar = validate_finite_float(value, f"{name} must be finite")
        if min_value is not None:
            if torch.compiler.is_compiling() or _is_symbolic(scalar):
                if min_inclusive:
                    torch._check(scalar >= min_value, lambda: f"{name} must be >= {min_value}")
                else:
                    torch._check(scalar > min_value, lambda: f"{name} must be > {min_value}")
            elif (min_inclusive and scalar < min_value) or (
                not min_inclusive and scalar <= min_value
            ):
                cmp = ">=" if min_inclusive else ">"
                raise ValueError(f"{name} must be {cmp} {min_value}, got {scalar}")
    if max_value is not None:
        if torch.compiler.is_compiling() or _is_symbolic(scalar):
            torch._check(scalar <= max_value, lambda: f"{name} must be <= {max_value}")
        elif scalar > max_value:
            raise ValueError(f"{name} must be <= {max_value}, got {scalar}")
    return scalar, None


def _validate_top_k_control(
    value: int | torch.Tensor | None,
    *,
    device: torch.device,
    batch_shape: tuple[int | torch.SymInt, ...],
    batch_size: int | torch.SymInt,
) -> tuple[int, torch.Tensor | None]:
    if value is None:
        return 0, None
    if isinstance(value, torch.Tensor):
        checked = _check_control_tensor(
            value,
            name="top_k",
            allowed_dtypes=_INT_DTYPES,
            device=device,
            batch_shape=batch_shape,
            batch_size=batch_size,
        )
        return 0, checked
    if isinstance(value, bool) or not isinstance(value, (int, torch.SymInt)):
        raise TypeError(f"top_k must be an integer, Tensor, or None, got {type(value).__name__}")
    if torch.compiler.is_compiling() or isinstance(value, torch.SymInt):
        torch._check(value >= -1, lambda: "top_k must be >= -1")
        torch._check(value <= INT64_MAX, lambda: "top_k must fit in int64")
        # Normalize -1 (disabled) -> 0 without host readback when symbolic.
        return cast(int, value), None
    if value < -1 or value > INT64_MAX:
        raise ValueError(f"top_k must be >= -1 and fit in int64, got {value}")
    return (0 if value <= 0 else int(value)), None


def _validate_seed_control(
    value: int | torch.Tensor,
    *,
    device: torch.device,
    batch_shape: tuple[int | torch.SymInt, ...],
    batch_size: int | torch.SymInt,
) -> tuple[int, torch.Tensor | None]:
    if isinstance(value, torch.Tensor):
        checked = _check_control_tensor(
            value,
            name="seed",
            allowed_dtypes=_INT_DTYPES,
            device=device,
            batch_shape=batch_shape,
            batch_size=batch_size,
        )
        return 0, checked
    if isinstance(value, bool) or not isinstance(value, (int, torch.SymInt)):
        raise TypeError(f"seed must be an integer or Tensor, got {type(value).__name__}")
    if torch.compiler.is_compiling() or isinstance(value, torch.SymInt):
        torch._check(value >= _INT64_MIN, lambda: "seed must fit in 64 bits")
        torch._check(value <= INT64_MAX, lambda: "seed must fit in signed int64 when symbolic")
        return cast(int, value), None
    if value < _INT64_MIN or value > _UINT64_MAX:
        raise ValueError(f"seed must fit in 64-bit signed or unsigned integer, got {value}")
    return (value - (1 << 64) if value > INT64_MAX else int(value)), None


def _validate_pos_control(
    value: int | torch.Tensor,
    *,
    device: torch.device,
    batch_shape: tuple[int | torch.SymInt, ...],
    batch_size: int | torch.SymInt,
) -> tuple[int, torch.Tensor | None]:
    if isinstance(value, torch.Tensor):
        checked = _check_control_tensor(
            value,
            name="pos",
            allowed_dtypes=_INT_DTYPES,
            device=device,
            batch_shape=batch_shape,
            batch_size=batch_size,
        )
        return 0, checked
    return validate_nonnegative_int(value, "pos must be a non-negative integer"), None


def _validate_seen_mask_table(
    seen_mask: torch.Tensor,
    *,
    vocab_size: int | torch.SymInt,
    device: torch.device,
) -> int | torch.SymInt:
    seen_mask = require_strided(seen_mask, name="seen_mask")
    if seen_mask.device != device:
        raise ValueError(f"seen_mask must be on {device}, got {seen_mask.device}")
    if seen_mask.ndim != 2:
        raise ValueError(f"seen_mask must be 2-D, got {seen_mask.ndim}-D")
    packed_words = (vocab_size + 31) // 32
    if seen_mask.dtype is torch.bool:
        if seen_mask.shape[1] != vocab_size:
            raise ValueError(
                f"bool seen_mask must have shape [slots, {vocab_size}], "
                f"got {tuple(seen_mask.shape)}"
            )
    elif seen_mask.dtype is torch.int32:
        if seen_mask.shape[1] != packed_words:
            raise ValueError(
                f"int32 bit-packed seen_mask must have shape [slots, {packed_words}], "
                f"got {tuple(seen_mask.shape)}"
            )
    else:
        raise ValueError(
            f"seen_mask must have dtype torch.bool or torch.int32, got {seen_mask.dtype}"
        )
    return seen_mask.shape[0]


def _validate_token_counts_table(
    token_counts: torch.Tensor,
    *,
    vocab_size: int | torch.SymInt,
    device: torch.device,
) -> int | torch.SymInt:
    token_counts = require_strided(token_counts, name="token_counts")
    if token_counts.device != device:
        raise ValueError(f"token_counts must be on {device}, got {token_counts.device}")
    if token_counts.ndim != 2:
        raise ValueError(f"token_counts must be 2-D, got {token_counts.ndim}-D")
    if token_counts.dtype is not torch.int32:
        raise ValueError(f"token_counts must have dtype torch.int32, got {token_counts.dtype}")
    if token_counts.shape[1] != vocab_size:
        raise ValueError(
            f"token_counts must have shape [slots, {vocab_size}], got {tuple(token_counts.shape)}"
        )
    return token_counts.shape[0]


def _validate_penalty_state(
    *,
    seen_mask: torch.Tensor | None,
    token_counts: torch.Tensor | None,
    state_indices: torch.Tensor | None,
    frequency_penalty: float,
    frequency_penalty_tensor: torch.Tensor | None,
    batch_shape: tuple[int | torch.SymInt, ...],
    batch_size: int | torch.SymInt,
    vocab_size: int | torch.SymInt,
    device: torch.device,
) -> None:
    if seen_mask is not None and token_counts is not None:
        raise ValueError("Pass either seen_mask or token_counts, not both")

    has_freq_penalty = frequency_penalty_tensor is not None or (
        not _is_symbolic(frequency_penalty) and frequency_penalty != 0.0
    )
    if has_freq_penalty and token_counts is None:
        raise ValueError("frequency_penalty requires token_counts")

    pool_slots: int | torch.SymInt | None = None
    if seen_mask is not None:
        pool_slots = _validate_seen_mask_table(seen_mask, vocab_size=vocab_size, device=device)
    elif token_counts is not None:
        pool_slots = _validate_token_counts_table(
            token_counts, vocab_size=vocab_size, device=device
        )

    if state_indices is not None:
        if pool_slots is None:
            raise ValueError("state_indices requires seen_mask or token_counts")
        state_indices = require_strided(state_indices, name="state_indices")
        if state_indices.device != device:
            raise ValueError(f"state_indices must be on {device}, got {state_indices.device}")
        if state_indices.dtype not in _INT_DTYPES:
            raise ValueError(
                f"state_indices must have dtype int32 or int64, got {state_indices.dtype}"
            )
        idx_shape = tuple(state_indices.shape)
        if idx_shape not in ((batch_size,), batch_shape):
            raise ValueError(
                f"state_indices must have shape ({batch_size},) or {batch_shape}, got {idx_shape}"
            )
    elif pool_slots is not None and pool_slots != batch_size:
        raise ValueError(
            f"seen_mask/token_counts first dimension must match batch size {batch_size} "
            f"when state_indices is None, got {pool_slots}"
        )


def _validate_token_bitmask(
    token_bitmask: torch.Tensor | None,
    *,
    expected_leading_shape: tuple[int | torch.SymInt, ...],
    vocab_size: int | torch.SymInt,
    device: torch.device,
) -> None:
    if token_bitmask is None:
        return
    token_bitmask = require_strided(token_bitmask, name="token_bitmask")
    if token_bitmask.device != device:
        raise ValueError(f"token_bitmask must be on {device}, got {token_bitmask.device}")
    if token_bitmask.dtype is not torch.int32:
        raise ValueError(f"token_bitmask must have dtype torch.int32, got {token_bitmask.dtype}")
    packed_words = (vocab_size + 31) // 32
    expected_shape = (*expected_leading_shape, packed_words)
    if tuple(token_bitmask.shape) != expected_shape:
        raise ValueError(
            f"token_bitmask must have shape {expected_shape}, got {tuple(token_bitmask.shape)}"
        )


def validate_sampling_controls(  # noqa: PLR0913
    *,
    temperature: float | torch.Tensor,
    top_k: int | torch.Tensor | None,
    top_p: float | torch.Tensor | None,
    min_p: float | torch.Tensor | None,
    presence_penalty: float | torch.Tensor,
    frequency_penalty: float | torch.Tensor,
    repetition_penalty: float | torch.Tensor,
    seen_mask: torch.Tensor | None,
    token_counts: torch.Tensor | None,
    state_indices: torch.Tensor | None,
    seed: int | torch.Tensor,
    pos: int | torch.Tensor,
    batch_shape: tuple[int | torch.SymInt, ...],
    batch_size: int | torch.SymInt,
    vocab_size: int | torch.SymInt,
    device: torch.device,
) -> ValidatedSamplingControls:
    """Validate and normalize scalar/tensor sampling controls and penalty tables."""
    temp_val, temp_t = _validate_float_control(
        temperature,
        name="temperature",
        default=1.0,
        device=device,
        batch_shape=batch_shape,
        batch_size=batch_size,
        min_value=0.0,
        min_inclusive=True,
    )
    topk_val, topk_t = _validate_top_k_control(
        top_k, device=device, batch_shape=batch_shape, batch_size=batch_size
    )
    topp_val, topp_t = _validate_float_control(
        top_p,
        name="top_p",
        default=1.0,
        device=device,
        batch_shape=batch_shape,
        batch_size=batch_size,
        min_value=0.0,
        min_inclusive=False,
        max_value=1.0,
    )
    minp_val, minp_t = _validate_float_control(
        min_p,
        name="min_p",
        default=0.0,
        device=device,
        batch_shape=batch_shape,
        batch_size=batch_size,
        min_value=0.0,
        min_inclusive=True,
        max_value=1.0,
    )
    pres_val, pres_t = _validate_float_control(
        presence_penalty,
        name="presence_penalty",
        default=0.0,
        device=device,
        batch_shape=batch_shape,
        batch_size=batch_size,
    )
    freq_val, freq_t = _validate_float_control(
        frequency_penalty,
        name="frequency_penalty",
        default=0.0,
        device=device,
        batch_shape=batch_shape,
        batch_size=batch_size,
    )
    rep_val, rep_t = _validate_float_control(
        repetition_penalty,
        name="repetition_penalty",
        default=1.0,
        device=device,
        batch_shape=batch_shape,
        batch_size=batch_size,
        min_value=0.0,
        min_inclusive=False,
    )
    seed_val, seed_t = _validate_seed_control(
        seed, device=device, batch_shape=batch_shape, batch_size=batch_size
    )
    pos_val, pos_t = _validate_pos_control(
        pos, device=device, batch_shape=batch_shape, batch_size=batch_size
    )
    _validate_penalty_state(
        seen_mask=seen_mask,
        token_counts=token_counts,
        state_indices=state_indices,
        frequency_penalty=freq_val,
        frequency_penalty_tensor=freq_t,
        batch_shape=batch_shape,
        batch_size=batch_size,
        vocab_size=vocab_size,
        device=device,
    )
    return ValidatedSamplingControls(
        temperature=temp_val,
        temperature_tensor=temp_t,
        top_k=topk_val,
        top_k_tensor=topk_t,
        top_p=topp_val,
        top_p_tensor=topp_t,
        min_p=minp_val,
        min_p_tensor=minp_t,
        presence_penalty=pres_val,
        presence_penalty_tensor=pres_t,
        frequency_penalty=freq_val,
        frequency_penalty_tensor=freq_t,
        repetition_penalty=rep_val,
        repetition_penalty_tensor=rep_t,
        seed=seed_val,
        seed_tensor=seed_t,
        pos=pos_val,
        pos_tensor=pos_t,
    )


def validate_top_k_top_p_sample(  # noqa: PLR0913
    logits: torch.Tensor,
    *,
    temperature: float | torch.Tensor,
    top_k: int | torch.Tensor | None,
    top_p: float | torch.Tensor | None,
    min_p: float | torch.Tensor | None,
    presence_penalty: float | torch.Tensor,
    frequency_penalty: float | torch.Tensor,
    repetition_penalty: float | torch.Tensor,
    seen_mask: torch.Tensor | None,
    token_counts: torch.Tensor | None,
    state_indices: torch.Tensor | None,
    token_bitmask: torch.Tensor | None,
    seed: int | torch.Tensor,
    pos: int | torch.Tensor,
    return_probs: bool,
) -> ValidatedSamplingControls:
    """Validate inputs for ``top_k_top_p_sample``."""
    if not isinstance(return_probs, bool):
        raise TypeError(f"return_probs must be a bool, got {type(return_probs).__name__}")
    logits = require_strided(logits, name="logits")
    if logits.ndim < 1:
        raise ValueError(f"logits must have at least 1 dimension, got {logits.ndim}-D")
    if logits.dtype not in _FLOAT_DTYPES:
        raise ValueError(f"logits must be float16, bfloat16, or float32, got {logits.dtype}")
    vocab_size = logits.shape[-1]
    if torch.compiler.is_compiling() or isinstance(vocab_size, torch.SymInt):
        torch._check(vocab_size >= 1, lambda: "logits vocab_size must be >= 1")
    elif vocab_size < 1:
        raise ValueError(f"logits vocab_size must be >= 1, got {vocab_size}")

    leading_shape = tuple(logits.shape[:-1])
    batch_size = math.prod(leading_shape) if leading_shape else 1
    _validate_token_bitmask(
        token_bitmask,
        expected_leading_shape=leading_shape,
        vocab_size=vocab_size,
        device=logits.device,
    )
    return validate_sampling_controls(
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
        seed=seed,
        pos=pos,
        batch_shape=leading_shape,
        batch_size=batch_size,
        vocab_size=vocab_size,
        device=logits.device,
    )


def _validate_verify_layout(  # noqa: PLR0912
    target_logits: torch.Tensor,
    draft_tokens: torch.Tensor,
    logit_offsets: torch.Tensor | None,
) -> tuple[
    int | torch.SymInt, int | torch.SymInt, int | torch.SymInt, tuple[int | torch.SymInt, ...]
]:
    device = target_logits.device
    if target_logits.dtype not in _FLOAT_DTYPES:
        raise ValueError(
            f"target_logits must be float16, bfloat16, or float32, got {target_logits.dtype}"
        )
    if draft_tokens.device != device:
        raise ValueError(f"draft_tokens must be on {device}, got {draft_tokens.device}")
    if draft_tokens.dtype not in _INT_DTYPES:
        raise ValueError(f"draft_tokens must have dtype int32 or int64, got {draft_tokens.dtype}")
    if draft_tokens.ndim != 2:
        raise ValueError(f"draft_tokens must be 2-D [B, K], got {draft_tokens.ndim}-D")

    batch_size, num_draft = draft_tokens.shape
    if torch.compiler.is_compiling() or isinstance(num_draft, torch.SymInt):
        torch._check(num_draft >= 1, lambda: "draft_tokens K dimension must be >= 1")
    elif num_draft < 1:
        raise ValueError(f"draft_tokens K dimension must be >= 1, got {num_draft}")

    if logit_offsets is None:
        if target_logits.ndim != 3:
            raise ValueError(
                "target_logits must be 3-D [B, K + 1, V] when logit_offsets is None, "
                f"got {target_logits.ndim}-D"
            )
        if target_logits.shape[0] != batch_size or target_logits.shape[1] != num_draft + 1:
            raise ValueError(
                f"target_logits must have shape ({batch_size}, {num_draft + 1}, V), "
                f"got {tuple(target_logits.shape)}"
            )
        vocab_size = target_logits.shape[2]
        bitmask_leading: tuple[int | torch.SymInt, ...] = (batch_size, num_draft + 1)
    else:
        logit_offsets = require_strided(logit_offsets, name="logit_offsets")
        if logit_offsets.device != device:
            raise ValueError(f"logit_offsets must be on {device}, got {logit_offsets.device}")
        if logit_offsets.dtype not in _INT_DTYPES:
            raise ValueError(
                f"logit_offsets must have dtype int32 or int64, got {logit_offsets.dtype}"
            )
        if tuple(logit_offsets.shape) != (batch_size,):
            raise ValueError(
                f"logit_offsets must have shape ({batch_size},), got {tuple(logit_offsets.shape)}"
            )
        if target_logits.ndim != 2:
            raise ValueError(
                "target_logits must be 2-D [M, V] when logit_offsets is provided, "
                f"got {target_logits.ndim}-D"
            )
        vocab_size = target_logits.shape[1]
        bitmask_leading = (target_logits.shape[0],)

    if torch.compiler.is_compiling() or isinstance(vocab_size, torch.SymInt):
        torch._check(vocab_size >= 1, lambda: "target_logits vocab_size must be >= 1")
    elif vocab_size < 1:
        raise ValueError(f"target_logits vocab_size must be >= 1, got {vocab_size}")
    return batch_size, num_draft, vocab_size, bitmask_leading


def _validate_verify_optional_tensors(
    draft_probs: torch.Tensor | None,
    valid_len: torch.Tensor | None,
    *,
    batch_size: int | torch.SymInt,
    num_draft: int | torch.SymInt,
    vocab_size: int | torch.SymInt,
    device: torch.device,
) -> None:
    if draft_probs is not None:
        draft_probs = require_strided(draft_probs, name="draft_probs")
        if draft_probs.device != device:
            raise ValueError(f"draft_probs must be on {device}, got {draft_probs.device}")
        if draft_probs.dtype not in _FLOAT_DTYPES:
            raise ValueError(
                f"draft_probs must be float16, bfloat16, or float32, got {draft_probs.dtype}"
            )
        expected_dp = (batch_size, num_draft, vocab_size)
        if tuple(draft_probs.shape) != expected_dp:
            raise ValueError(
                f"draft_probs must have shape {expected_dp}, got {tuple(draft_probs.shape)}"
            )

    if valid_len is not None:
        valid_len = require_strided(valid_len, name="valid_len")
        if valid_len.device != device:
            raise ValueError(f"valid_len must be on {device}, got {valid_len.device}")
        if valid_len.dtype not in _INT_DTYPES:
            raise ValueError(f"valid_len must have dtype int32 or int64, got {valid_len.dtype}")
        if tuple(valid_len.shape) != (batch_size,):
            raise ValueError(
                f"valid_len must have shape ({batch_size},), got {tuple(valid_len.shape)}"
            )


def validate_speculative_verify(  # noqa: PLR0913
    target_logits: torch.Tensor,
    draft_tokens: torch.Tensor,
    draft_probs: torch.Tensor | None,
    *,
    valid_len: torch.Tensor | None,
    logit_offsets: torch.Tensor | None,
    temperature: float | torch.Tensor,
    top_k: int | torch.Tensor | None,
    top_p: float | torch.Tensor | None,
    min_p: float | torch.Tensor | None,
    presence_penalty: float | torch.Tensor,
    frequency_penalty: float | torch.Tensor,
    repetition_penalty: float | torch.Tensor,
    seen_mask: torch.Tensor | None,
    token_counts: torch.Tensor | None,
    state_indices: torch.Tensor | None,
    token_bitmask: torch.Tensor | None,
    seed: int | torch.Tensor,
    pos: int | torch.Tensor,
) -> ValidatedSamplingControls:
    """Validate inputs for ``speculative_verify`` (padded 3-D or ragged 2-D target logits)."""
    target_logits = require_strided(target_logits, name="target_logits")
    draft_tokens = require_strided(draft_tokens, name="draft_tokens")
    device = target_logits.device
    batch_size, num_draft, vocab_size, bitmask_leading = _validate_verify_layout(
        target_logits, draft_tokens, logit_offsets
    )
    _validate_verify_optional_tensors(
        draft_probs,
        valid_len,
        batch_size=batch_size,
        num_draft=num_draft,
        vocab_size=vocab_size,
        device=device,
    )
    _validate_token_bitmask(
        token_bitmask,
        expected_leading_shape=bitmask_leading,
        vocab_size=vocab_size,
        device=device,
    )
    return validate_sampling_controls(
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
        seed=seed,
        pos=pos,
        batch_shape=(batch_size,),
        batch_size=batch_size,
        vocab_size=vocab_size,
        device=device,
    )


__all__ = [
    "ValidatedSamplingControls",
    "validate_sampling_controls",
    "validate_speculative_verify",
    "validate_top_k_top_p_sample",
]
