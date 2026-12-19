"""Pure-Python compile-safe metadata validation for sampling and speculative verification."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import cast

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._validation import (
    INT64_MAX,
    require_int_in_range,
    require_strided,
    validate_finite_float,
    validate_nonnegative_int,
    validate_positive_finite_float,
)

from .contracts import FAST_TOP_K

_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_INT_DTYPES = (torch.int32, torch.int64)
_INT64_MIN = -(1 << 63)
_UINT64_MAX = (1 << 64) - 1

# Each entry maps a float control to (name, default, min_value, min_inclusive, max_value).
_FLOAT_CONTROL_SPECS: tuple[tuple[str, float, float | None, bool, float | None], ...] = (
    ("temperature", 1.0, 0.0, True, None),
    ("top_p", 1.0, 0.0, False, 1.0),
    ("min_p", 0.0, 0.0, True, 1.0),
    ("presence_penalty", 0.0, None, True, None),
    ("frequency_penalty", 0.0, None, True, None),
    ("repetition_penalty", 1.0, 0.0, False, None),
)


@dataclass(frozen=True, slots=True)
class SamplingControls:
    """Validated scalar defaults and optional GPU control tensors (ordered bits 0..8)."""

    temperature: float = 1.0
    top_k: int = 0
    top_p: float = 1.0
    min_p: float = 0.0
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    repetition_penalty: float = 1.0
    seed: int = 0
    pos: int = 0
    tensors: tuple[torch.Tensor | None, ...] = (None,) * 9
    logit_scale: float | None = None
    logit_softcap: float | None = None

    @property
    def need_stochastic(self) -> bool:
        return not (self.tensors[0] is None and self.temperature <= 0.0)

    def to_op_args(self) -> tuple[float | int | torch.Tensor | None, ...]:
        scalars: tuple[float | int, ...] = (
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
        return tuple(item for pair in zip(scalars, self.tensors, strict=True) for item in pair)


def _validate_logit_transforms(
    logit_scale: float | None,
    logit_softcap: float | None,
) -> tuple[float | None, float | None]:
    validated_scale = (
        None
        if logit_scale is None
        else validate_positive_finite_float(logit_scale, "logit_scale must be finite and positive")
    )
    validated_softcap = (
        None
        if logit_softcap is None
        else validate_positive_finite_float(
            logit_softcap, "logit_softcap must be finite and positive"
        )
    )
    return validated_scale, validated_softcap


def _is_symbolic(value: object) -> bool:
    return isinstance(value, (torch.SymInt, torch.SymFloat))


def _require_bool(value: object, *, name: str) -> None:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")


def _require_tensor(
    tensor: torch.Tensor,
    *,
    name: str,
    device: torch.device,
    dtypes: tuple[torch.dtype, ...],
    ndim: int | None = None,
    shapes: tuple[tuple[int | torch.SymInt, ...], ...] | None = None,
) -> torch.Tensor:
    tensor = require_strided(tensor, name=name)
    if tensor.device != device:
        raise ValueError(f"{name} must be on {device}, got {tensor.device}")
    if tensor.dtype not in dtypes:
        allowed = ", ".join(str(dt) for dt in dtypes)
        raise ValueError(f"{name} must have dtype in ({allowed}), got {tensor.dtype}")
    if ndim is not None and tensor.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}-D, got {tensor.ndim}-D")
    if shapes is not None and tuple(tensor.shape) not in shapes:
        expected = shapes[0] if len(shapes) == 1 else " or ".join(str(s) for s in shapes)
        raise ValueError(f"{name} must have shape {expected}, got {tuple(tensor.shape)}")
    return tensor


def _control_shapes(
    batch_shape: tuple[int | torch.SymInt, ...], batch_size: int | torch.SymInt
) -> tuple[tuple[int | torch.SymInt, ...], ...]:
    return ((), (1,), (batch_size,), batch_shape)


def _validate_float_control(
    value: float | torch.Tensor | None,
    *,
    name: str,
    default: float,
    device: torch.device,
    shapes: tuple[tuple[int | torch.SymInt, ...], ...],
    min_value: float | None = None,
    min_inclusive: bool = True,
    max_value: float | None = None,
) -> tuple[float, torch.Tensor | None]:
    if value is None:
        return default, None
    if isinstance(value, torch.Tensor):
        return default, _require_tensor(
            value, name=name, device=device, dtypes=_FLOAT_DTYPES, shapes=shapes
        )
    if min_value == 0.0 and not min_inclusive:
        scalar = validate_positive_finite_float(value, f"{name} must be finite and positive")
    else:
        scalar = validate_finite_float(value, f"{name} must be finite")
        if min_value is not None:
            if torch.compiler.is_compiling() or _is_symbolic(scalar):
                cmp = ">=" if min_inclusive else ">"
                cond = (scalar >= min_value) if min_inclusive else (scalar > min_value)
                msg = f"{name} must be {cmp} {min_value}"
                torch._check(cond, lambda: msg)
            elif (min_inclusive and scalar < min_value) or (
                not min_inclusive and scalar <= min_value
            ):
                cmp = ">=" if min_inclusive else ">"
                raise ValueError(f"{name} must be {cmp} {min_value}, got {scalar}")
    if max_value is not None:
        if torch.compiler.is_compiling() or _is_symbolic(scalar):
            msg = f"{name} must be <= {max_value}"
            torch._check(scalar <= max_value, lambda: msg)
        elif scalar > max_value:
            raise ValueError(f"{name} must be <= {max_value}, got {scalar}")
    return scalar, None


def _validate_int_control(
    value: int | torch.Tensor | None,
    *,
    name: str,
    device: torch.device,
    shapes: tuple[tuple[int | torch.SymInt, ...], ...],
) -> tuple[int, torch.Tensor | None]:
    if value is None:
        return 0, None
    if isinstance(value, torch.Tensor):
        return 0, _require_tensor(
            value, name=name, device=device, dtypes=_INT_DTYPES, shapes=shapes
        )
    if name == "pos":
        return validate_nonnegative_int(value, "pos must be a non-negative integer"), None
    if name == "top_k":
        tk = require_int_in_range(
            value, name="top_k", minimum=-1, maximum=INT64_MAX, allow_symint=True
        )
        result = tk if isinstance(tk, torch.SymInt) else (0 if tk <= 0 else int(tk))
        return result, None
    if isinstance(value, bool) or not isinstance(value, (int, torch.SymInt)):
        raise TypeError(f"{name} must be an integer or Tensor, got {type(value).__name__}")
    if isinstance(value, torch.SymInt):
        torch._check(value >= _INT64_MIN, lambda: "seed must fit in 64 bits")
        torch._check(value <= INT64_MAX, lambda: "seed must fit in signed int64 when symbolic")
        result = cast(int, value)
    elif value < _INT64_MIN or value > _UINT64_MAX:
        raise ValueError(f"seed must fit in 64-bit signed or unsigned integer, got {value}")
    else:
        result = value - (1 << 64) if value > INT64_MAX else int(value)
    return result, None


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

    has_freq = frequency_penalty_tensor is not None or (
        not _is_symbolic(frequency_penalty) and frequency_penalty != 0.0
    )
    if has_freq and token_counts is None:
        raise ValueError("frequency_penalty requires token_counts")

    pool_slots: int | torch.SymInt | None = None
    if seen_mask is not None:
        seen_mask = _require_tensor(
            seen_mask,
            name="seen_mask",
            device=device,
            dtypes=(torch.bool, torch.int32),
            ndim=2,
        )
        expected_cols = vocab_size if seen_mask.dtype is torch.bool else (vocab_size + 31) // 32
        if seen_mask.shape[1] != expected_cols:
            raise ValueError(
                f"seen_mask must have shape [slots, {expected_cols}], got {tuple(seen_mask.shape)}"
            )
        pool_slots = seen_mask.shape[0]
    elif token_counts is not None:
        token_counts = _require_tensor(
            token_counts, name="token_counts", device=device, dtypes=(torch.int32,), ndim=2
        )
        if token_counts.shape[1] != vocab_size:
            raise ValueError(
                f"token_counts must have shape [slots, {vocab_size}], "
                f"got {tuple(token_counts.shape)}"
            )
        pool_slots = token_counts.shape[0]

    if state_indices is not None:
        if pool_slots is None:
            raise ValueError("state_indices requires seen_mask or token_counts")
        _require_tensor(
            state_indices,
            name="state_indices",
            device=device,
            dtypes=_INT_DTYPES,
            shapes=((batch_size,), batch_shape),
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
    if token_bitmask is not None:
        _require_tensor(
            token_bitmask,
            name="token_bitmask",
            device=device,
            dtypes=(torch.int32,),
            shapes=((*expected_leading_shape, (vocab_size + 31) // 32),),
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
    logit_scale: float | None = None,
    logit_softcap: float | None = None,
    batch_shape: tuple[int | torch.SymInt, ...],
    batch_size: int | torch.SymInt,
    vocab_size: int | torch.SymInt,
    device: torch.device,
) -> SamplingControls:
    """Validate and normalize scalar/tensor sampling controls and penalty tables."""
    validated_scale, validated_softcap = _validate_logit_transforms(logit_scale, logit_softcap)
    shapes = _control_shapes(batch_shape, batch_size)
    raw_floats: dict[str, float | torch.Tensor | None] = {
        "temperature": temperature,
        "top_p": top_p,
        "min_p": min_p,
        "presence_penalty": presence_penalty,
        "frequency_penalty": frequency_penalty,
        "repetition_penalty": repetition_penalty,
    }
    floats: dict[str, tuple[float, torch.Tensor | None]] = {
        name: _validate_float_control(
            raw_floats[name],
            name=name,
            default=default,
            device=device,
            shapes=shapes,
            min_value=min_v,
            min_inclusive=min_inc,
            max_value=max_v,
        )
        for name, default, min_v, min_inc, max_v in _FLOAT_CONTROL_SPECS
    }
    topk_v, topk_t = _validate_int_control(top_k, name="top_k", device=device, shapes=shapes)
    seed_v, seed_t = _validate_int_control(seed, name="seed", device=device, shapes=shapes)
    pos_v, pos_t = _validate_int_control(pos, name="pos", device=device, shapes=shapes)
    freq_v, freq_t = floats["frequency_penalty"]

    _validate_penalty_state(
        seen_mask=seen_mask,
        token_counts=token_counts,
        state_indices=state_indices,
        frequency_penalty=freq_v,
        frequency_penalty_tensor=freq_t,
        batch_shape=batch_shape,
        batch_size=batch_size,
        vocab_size=vocab_size,
        device=device,
    )
    return SamplingControls(
        temperature=floats["temperature"][0],
        top_k=topk_v,
        top_p=floats["top_p"][0],
        min_p=floats["min_p"][0],
        presence_penalty=floats["presence_penalty"][0],
        frequency_penalty=freq_v,
        repetition_penalty=floats["repetition_penalty"][0],
        seed=seed_v,
        pos=pos_v,
        tensors=(
            floats["temperature"][1],
            topk_t,
            floats["top_p"][1],
            floats["min_p"][1],
            floats["presence_penalty"][1],
            freq_t,
            floats["repetition_penalty"][1],
            seed_t,
            pos_t,
        ),
        logit_scale=validated_scale,
        logit_softcap=validated_softcap,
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
    return_probs: bool = False,
    logit_scale: float | None = None,
    logit_softcap: float | None = None,
) -> SamplingControls:
    """Validate inputs for ``top_k_top_p_sample``."""
    _require_bool(return_probs, name="return_probs")
    logits = _require_tensor(logits, name="logits", device=logits.device, dtypes=_FLOAT_DTYPES)
    if logits.ndim < 1:
        raise ValueError(f"logits must have at least 1 dimension, got {logits.ndim}-D")
    vocab_size = logits.shape[-1]
    require_int_in_range(vocab_size, name="logits vocab_size", minimum=1, allow_symint=True)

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
        logit_scale=logit_scale,
        logit_softcap=logit_softcap,
        batch_shape=leading_shape,
        batch_size=batch_size,
        vocab_size=vocab_size,
        device=logits.device,
    )


def validate_vocab_topk(
    logits: torch.Tensor,
    k: int,
    *,
    logit_scale: float | None = None,
    logit_softcap: float | None = None,
) -> tuple[int, float | None, float | None]:
    """Validate inputs for ``vocab_topk`` (``1 <= k <= min(vocab_size, 64)``)."""
    logits = _require_tensor(logits, name="logits", device=logits.device, dtypes=_FLOAT_DTYPES)
    if logits.ndim < 1:
        raise ValueError(f"logits must have at least 1 dimension, got {logits.ndim}-D")
    vocab_size = logits.shape[-1]
    require_int_in_range(vocab_size, name="logits vocab_size", minimum=1, allow_symint=True)
    if isinstance(k, bool) or not isinstance(k, (int, torch.SymInt)):
        raise TypeError(f"k must be an integer, got {type(k).__name__}")
    validated_scale, validated_softcap = _validate_logit_transforms(logit_scale, logit_softcap)
    if (
        torch.compiler.is_compiling()
        or isinstance(k, torch.SymInt)
        or isinstance(vocab_size, torch.SymInt)
    ):
        torch._check(k >= 1, lambda: "k must be >= 1")
        torch._check(k <= FAST_TOP_K, lambda: f"k must be <= {FAST_TOP_K}")
        torch._check(k <= vocab_size, lambda: "k must be <= vocab_size")
        return cast(int, k), validated_scale, validated_softcap
    max_k = min(vocab_size, FAST_TOP_K)
    if k < 1 or k > max_k:
        raise ValueError(
            f"k must satisfy 1 <= k <= min(vocab_size, {FAST_TOP_K}) ({max_k}), got {k}"
        )
    return int(k), validated_scale, validated_softcap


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
    block_verification: bool = False,
    logit_scale: float | None = None,
    logit_softcap: float | None = None,
) -> SamplingControls:
    """Validate inputs for ``speculative_verify`` (padded 3-D or ragged 2-D target logits)."""
    _require_bool(block_verification, name="block_verification")
    device = target_logits.device
    target_logits = _require_tensor(
        target_logits, name="target_logits", device=device, dtypes=_FLOAT_DTYPES
    )
    draft_tokens = _require_tensor(
        draft_tokens, name="draft_tokens", device=device, dtypes=_INT_DTYPES, ndim=2
    )
    batch_size, num_draft = draft_tokens.shape
    require_int_in_range(num_draft, name="draft_tokens K dimension", minimum=1, allow_symint=True)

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
        _require_tensor(
            logit_offsets,
            name="logit_offsets",
            device=device,
            dtypes=_INT_DTYPES,
            shapes=((batch_size,),),
        )
        if target_logits.ndim != 2:
            raise ValueError(
                "target_logits must be 2-D [M, V] when logit_offsets is provided, "
                f"got {target_logits.ndim}-D"
            )
        vocab_size = target_logits.shape[1]
        bitmask_leading = (target_logits.shape[0],)
    require_int_in_range(vocab_size, name="target_logits vocab_size", minimum=1, allow_symint=True)

    if draft_probs is not None:
        _require_tensor(
            draft_probs,
            name="draft_probs",
            device=device,
            dtypes=_FLOAT_DTYPES,
            shapes=((batch_size, num_draft, vocab_size),),
        )
    if valid_len is not None:
        _require_tensor(
            valid_len,
            name="valid_len",
            device=device,
            dtypes=_INT_DTYPES,
            shapes=((batch_size,),),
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
        logit_scale=logit_scale,
        logit_softcap=logit_softcap,
        batch_shape=(batch_size,),
        batch_size=batch_size,
        vocab_size=vocab_size,
        device=device,
    )


def supports_sampling_target(device: torch.device) -> bool:
    """Return True when ``device``'s accelerator target supports native sampling kernels."""
    return device.type == "cuda" and AcceleratorTarget.from_device(device).is_supported


def require_supported_sampling_device(
    device: torch.device,
    *,
    operator: str,
    check_target: bool,
) -> None:
    """Reject CPU and unsupported GPU targets before launching or mutating."""
    if device.type not in ("cuda", "meta") or (
        check_target and device.type == "cuda" and not supports_sampling_target(device)
    ):
        raise ValueError(f"{operator} requires a supported CUDA or ROCm GPU, got {device}")


__all__ = [
    "SamplingControls",
    "require_supported_sampling_device",
    "supports_sampling_target",
    "validate_sampling_controls",
    "validate_speculative_verify",
    "validate_top_k_top_p_sample",
    "validate_vocab_topk",
]
