"""Triton-free input validation and window decoding for ``ring_kv_attention``."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._validation import (
    is_fake_or_compiling,
    reject_autograd,
    require_strided,
    validate_nonnegative_int,
    validate_positive_finite_float,
)
from piper_kernels.attention._validation import (
    decode_op_window_bound,
    normalize_window_bounds,
    validate_attention_gate,
    validate_attention_sinks,
)
from piper_kernels.weights._convrot._prepare import validate_convrot_prep_args

_OP = "ring_kv_attention"
_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16)
_SUPPORTED_HEAD_DIMS = (64, 128, 256)
_CACHE_LEN_DTYPES = (torch.int32, torch.int64)


@dataclass(frozen=True, slots=True)
class ValidatedRingKVAttention:
    """Normalized scalar controls validated once for a ``ring_kv_attention`` call."""

    scale: float
    eff_left: int | None
    eff_right: int | None


def _require_4d_kv_tensor(
    name: str,
    tensor: torch.Tensor,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> None:
    require_strided(tensor, name=f"{_OP} {name}")
    if tensor.ndim != 4:
        raise ValueError(
            f"{_OP} {name} must have shape [batch, sequence, heads, head_dim], "
            f"got {tuple(tensor.shape)}"
        )
    if tensor.dtype not in _SUPPORTED_DTYPES:
        raise ValueError(f"{_OP} {name} must use float16 or bfloat16, got {tensor.dtype}")
    if tensor.stride(-1) != 1:
        raise ValueError(f"{_OP} {name}'s head dimension must be contiguous")
    if device is not None and tensor.device != device:
        raise ValueError(f"{_OP} {name} must share device {device}, got {tensor.device}")
    if dtype is not None and tensor.dtype is not dtype:
        raise ValueError(f"{_OP} {name} must share dtype {dtype}, got {tensor.dtype}")


def _validate_cache_len(
    cache_len: torch.Tensor,
    *,
    batch: int | torch.SymInt,
    device: torch.device,
) -> None:
    require_strided(cache_len, name=f"{_OP} cache_len")
    if cache_len.device != device:
        raise ValueError(f"{_OP} cache_len must share device {device}, got {cache_len.device}")
    if cache_len.dtype not in _CACHE_LEN_DTYPES:
        raise ValueError(f"{_OP} cache_len must use int32 or int64, got {cache_len.dtype}")
    if cache_len.ndim != 1 or cache_len.shape[0] != batch:
        raise ValueError(
            f"{_OP} cache_len must have shape ({batch},), got {tuple(cache_len.shape)}"
        )


def _validate_extra_kv(
    k_extra: torch.Tensor | None,
    v_extra: torch.Tensor | None,
    *,
    batch: int | torch.SymInt,
    kv_heads: int | torch.SymInt,
    head_dim: int | torch.SymInt,
    device: torch.device,
    dtype: torch.dtype,
) -> None:
    if (k_extra is None) != (v_extra is None):
        raise ValueError(f"{_OP} k_extra and v_extra must both be provided or both be None")
    if k_extra is None or v_extra is None:
        return
    _require_4d_kv_tensor("k_extra", k_extra, device=device, dtype=dtype)
    _require_4d_kv_tensor("v_extra", v_extra, device=device, dtype=dtype)
    if k_extra.shape != v_extra.shape:
        raise ValueError(
            f"{_OP} k_extra and v_extra shapes must match, "
            f"got {tuple(k_extra.shape)}/{tuple(v_extra.shape)}"
        )
    if k_extra.shape[0] != batch or k_extra.shape[2] != kv_heads or k_extra.shape[3] != head_dim:
        raise ValueError(
            f"{_OP} k_extra must have shape ({batch}, seq_extra, {kv_heads}, {head_dim}), "
            f"got {tuple(k_extra.shape)}"
        )


def validate_ring_kv_public_scalars(
    *,
    scale: float | None,
    is_causal: bool,
    window_left: int | None,
    window_right: int | None,
    return_lse: bool,
) -> tuple[float | None, int, int]:
    """Validate public Python scalar args before custom_op dispatch and encode window bounds."""
    if not isinstance(is_causal, bool):
        raise TypeError(f"{_OP} is_causal must be a bool, got {type(is_causal).__name__}")
    if not isinstance(return_lse, bool):
        raise TypeError(f"{_OP} return_lse must be a bool, got {type(return_lse).__name__}")
    resolved_scale = (
        None
        if scale is None
        else validate_positive_finite_float(scale, f"{_OP} scale must be finite and positive")
    )
    wl = (
        -1
        if window_left is None
        else validate_nonnegative_int(
            window_left, f"{_OP} window_left must be a nonnegative integer or None"
        )
    )
    wr = (
        -1
        if window_right is None
        else validate_nonnegative_int(
            window_right, f"{_OP} window_right must be a nonnegative integer or None"
        )
    )
    return resolved_scale, wl, wr


def validate_ring_kv_attention_inputs(  # noqa: PLR0913, PLR0917 - matches custom_op schema
    query: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cache_len: torch.Tensor,
    k_extra: torch.Tensor | None,
    v_extra: torch.Tensor | None,
    sinks: torch.Tensor | None,
    attn_gate: torch.Tensor | None,
    scale: float | None,
    is_causal: bool,
    window_left: int,
    window_right: int,
    return_lse: bool,
    convrot_group_size: int = 0,
    convrot_input_scale: torch.Tensor | None = None,
    *,
    check_target: bool = True,
) -> ValidatedRingKVAttention:
    """Validate ``ring_kv_attention`` metadata and return normalized scalar controls."""
    tensors = (
        query,
        k_cache,
        v_cache,
        cache_len,
        k_extra,
        v_extra,
        sinks,
        attn_gate,
        convrot_input_scale,
    )
    reject_autograd(*tensors, operator=_OP)
    if not isinstance(is_causal, bool):
        raise TypeError(f"{_OP} is_causal must be a bool, got {type(is_causal).__name__}")
    if not isinstance(return_lse, bool):
        raise TypeError(f"{_OP} return_lse must be a bool, got {type(return_lse).__name__}")

    _require_4d_kv_tensor("query", query)
    dev, dtype = query.device, query.dtype
    batch, seq_q, q_heads, head_dim = query.shape

    _require_4d_kv_tensor("k_cache", k_cache, device=dev, dtype=dtype)
    _require_4d_kv_tensor("v_cache", v_cache, device=dev, dtype=dtype)
    if head_dim not in _SUPPORTED_HEAD_DIMS:
        raise ValueError(f"{_OP} supports head_dim in (64, 128, 256), got {head_dim}")
    if seq_q < 1:
        raise ValueError(f"{_OP} query sequence length must be >= 1, got {seq_q}")
    if k_cache.shape != v_cache.shape:
        raise ValueError(
            f"{_OP} k_cache and v_cache shapes must match, "
            f"got {tuple(k_cache.shape)}/{tuple(v_cache.shape)}"
        )
    cache_batch, cache_cap, kv_heads, cache_dim = k_cache.shape
    if cache_batch != batch or cache_cap < 1 or cache_dim != head_dim:
        raise ValueError(
            f"{_OP} k_cache must have shape ({batch}, cache_cap>=1, kv_heads, {head_dim}), "
            f"got {tuple(k_cache.shape)}"
        )
    if q_heads < 1 or kv_heads < 1 or q_heads % kv_heads != 0:
        raise ValueError(
            f"{_OP} requires positive head counts with q_heads divisible by kv_heads, "
            f"got q_heads={q_heads}, kv_heads={kv_heads}"
        )

    _validate_cache_len(cache_len, batch=batch, device=dev)
    _validate_extra_kv(
        k_extra,
        v_extra,
        batch=batch,
        kv_heads=kv_heads,
        head_dim=head_dim,
        device=dev,
        dtype=dtype,
    )

    if sinks is not None:
        require_strided(sinks, name=f"{_OP} sinks")
    validate_attention_sinks(_OP, sinks, heads=q_heads, device=dev, check_autograd=False)
    if attn_gate is not None:
        require_strided(attn_gate, name=f"{_OP} attn_gate")
    validate_attention_gate(
        _OP,
        attn_gate,
        batch=batch,
        sequence=seq_q,
        heads=q_heads,
        head_dim=head_dim,
        device=dev,
        check_autograd=False,
    )
    if convrot_input_scale is not None:
        require_strided(convrot_input_scale, name=f"{_OP} convrot_input_scale")
    validate_convrot_prep_args(
        convrot_group_size,
        convrot_input_scale,
        operator=_OP,
        in_features=q_heads * head_dim,
        device=dev,
        in_features_label="q_heads * head_dim",
    )

    resolved_scale = (
        float(head_dim) ** -0.5
        if scale is None
        else validate_positive_finite_float(scale, f"{_OP} scale must be finite and positive")
    )
    wl = decode_op_window_bound(_OP, window_left, "window_left")
    wr = decode_op_window_bound(_OP, window_right, "window_right")
    eff_left, eff_right, _ = normalize_window_bounds(is_causal, wl, wr)

    if dev.type not in ("cuda", "meta") or (
        check_target
        and dev.type == "cuda"
        and not is_fake_or_compiling(tensors)
        and not AcceleratorTarget.from_device(dev).is_supported
    ):
        raise ValueError(
            f"{_OP} requires a supported NVIDIA (sm80/sm86/sm89/sm120/sm121) or "
            f"AMD RDNA4 (gfx1200/gfx1201) GPU, got {dev}"
        )
    return ValidatedRingKVAttention(scale=resolved_scale, eff_left=eff_left, eff_right=eff_right)


__all__ = [
    "ValidatedRingKVAttention",
    "validate_ring_kv_attention_inputs",
    "validate_ring_kv_public_scalars",
]
