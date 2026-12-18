"""Shared validation for full-attention operators."""

from collections.abc import Mapping
from typing import Literal

import torch
from torch.fx.experimental.symbolic_shapes import statically_known_true

from piper_kernels._validation import tensors_may_overlap, validate_positive_finite_float

type WindowMode = Literal["none", "causal", "windowed"]

_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16)
_SUPPORTED_HEAD_DIMS = (64, 128, 256)
SINK_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _validate_tensor(operator: str, name: str, tensor: torch.Tensor) -> None:
    if tensor.ndim != 4:
        raise ValueError(
            f"{operator} {name} must have shape [batch, sequence, heads, head_dim], "
            f"got {tuple(tensor.shape)}"
        )
    if tensor.dtype not in _SUPPORTED_DTYPES:
        raise ValueError(f"{operator} {name} must use float16 or bfloat16, got {tensor.dtype}")
    if tensor.layout is not torch.strided:
        raise ValueError(f"{operator} {name} must use strided layout")
    if tensor.stride(-1) != 1:
        raise ValueError(f"{operator} {name}'s head dimension must be contiguous")


def _validate_tensor_relationships(
    operator: str,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    is_causal: bool,
) -> None:
    if query.device != key.device or query.device != value.device:
        raise ValueError(
            f"{operator} query, key, and value must share a device, "
            f"got {query.device}/{key.device}/{value.device}"
        )
    if query.dtype is not key.dtype or query.dtype is not value.dtype:
        raise ValueError(
            f"{operator} query, key, and value must share a dtype, "
            f"got {query.dtype}/{key.dtype}/{value.dtype}"
        )
    if (
        query.shape[0] != key.shape[0]
        or key.shape[0] != value.shape[0]
        or key.shape[2] != value.shape[2]
        or query.shape[2] < 1
        or key.shape[2] < 1
        or query.shape[2] % key.shape[2]
    ):
        raise ValueError(
            f"{operator} requires equal batches, matching K/V heads, "
            "and query heads divisible by KV heads, got "
            f"({query.shape[0]}, {query.shape[2]})/"
            f"({key.shape[0]}, {key.shape[2]})/"
            f"({value.shape[0]}, {value.shape[2]})"
        )
    if key.shape[1] != value.shape[1]:
        raise ValueError(
            f"{operator} key/value lengths must match, got {key.shape[1]}/{value.shape[1]}"
        )
    if query.shape[3] != key.shape[3] or key.shape[3] != value.shape[3]:
        raise ValueError(
            f"{operator} head dimensions must match, got "
            f"{query.shape[3]}/{key.shape[3]}/{value.shape[3]}"
        )
    if query.shape[3] not in _SUPPORTED_HEAD_DIMS:
        raise ValueError(
            f"{operator} currently supports head dimensions 64, 128, and 256, got {query.shape[3]}"
        )
    if query.shape[1] == 0 or key.shape[1] == 0:
        raise ValueError(f"{operator} does not accept empty query or key sequences")
    if is_causal and query.shape[1] != key.shape[1]:
        raise ValueError(
            f"Causal {operator} currently requires equal query and key lengths, got "
            f"{query.shape[1]}/{key.shape[1]}"
        )


def validate_attention_inputs(
    operator: str,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scale: float | None,
    is_causal: bool,
) -> float:
    """Validate a common attention contract and return the effective scale."""
    tensors: Mapping[str, torch.Tensor] = {
        "query": query,
        "key": key,
        "value": value,
    }
    for name, tensor in tensors.items():
        _validate_tensor(operator, name, tensor)
    _validate_tensor_relationships(
        operator,
        query,
        key,
        value,
        is_causal=is_causal,
    )
    if torch.is_grad_enabled() and any(tensor.requires_grad for tensor in tensors.values()):
        raise RuntimeError(
            f"{operator} is an inference-only operator and does not support autograd"
        )

    if scale is None:
        return query.shape[-1] ** -0.5
    return validate_positive_finite_float(
        scale,
        f"{operator} scale must be finite and positive",
    )


def _validate_optional_tensor(
    operator: str,
    name: str,
    tensor: torch.Tensor,
    *,
    device: torch.device,
    allowed_dtypes: tuple[torch.dtype, ...],
    check_autograd: bool,
) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{operator} {name} must be a torch.Tensor or None")
    if tensor.layout is not torch.strided:
        raise ValueError(f"{operator} {name} must use strided layout")
    if tensor.device != device:
        raise ValueError(f"{operator} {name} must share device {device}, got {tensor.device}")
    if tensor.dtype not in allowed_dtypes:
        dtype_list = ", ".join(str(dt).removeprefix("torch.") for dt in allowed_dtypes)
        raise ValueError(f"{operator} {name} must use {dtype_list}, got {tensor.dtype}")
    if check_autograd and torch.is_grad_enabled() and tensor.requires_grad:
        raise RuntimeError(
            f"{operator} is an inference-only operator and does not support autograd"
        )


def validate_attention_sinks(
    operator: str,
    sinks: torch.Tensor | None,
    *,
    heads: int | torch.SymInt,
    device: torch.device,
    allowed_dtypes: tuple[torch.dtype, ...] = SINK_DTYPES,
    check_autograd: bool = True,
) -> None:
    """Validate optional 1-D per-head ``[heads]`` natural-log attention sinks."""
    if sinks is None:
        return
    _validate_optional_tensor(
        operator,
        "sinks",
        sinks,
        device=device,
        allowed_dtypes=allowed_dtypes,
        check_autograd=check_autograd,
    )
    if sinks.ndim != 1 or sinks.shape[0] != heads:
        raise ValueError(f"{operator} sinks must have shape ({heads},), got {tuple(sinks.shape)}")


def fold_attention_sink(
    output: torch.Tensor,
    lse_kv: torch.Tensor,
    sink_logits: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fold natural-log sink logits (broadcastable to ``lse_kv``) into ``(output, lse_kv)``."""
    sink = sink_logits.to(dtype=lse_kv.dtype).broadcast_to(lse_kv.shape)
    kv_nan = torch.isnan(lse_kv) | torch.isposinf(lse_kv)
    sink_nan = torch.isnan(sink) | torch.isposinf(sink)
    is_nan = kv_nan | sink_nan
    kv_valid = (lse_kv != -float("inf")) & (~kv_nan)
    sink_valid = (sink != -float("inf")) & (~sink_nan)
    both_valid = kv_valid & sink_valid

    safe_kv = torch.where(both_valid, lse_kv, 0.0)
    safe_sink = torch.where(both_valid, sink, 0.0)
    m = torch.maximum(safe_kv, safe_sink)
    w_kv = torch.exp(safe_kv - m)
    w_sink = torch.exp(safe_sink - m)
    den = w_kv + w_sink
    out_scale = torch.where(
        is_nan,
        float("nan"),
        torch.where(both_valid, w_kv / den, torch.where(kv_valid, 1.0, 0.0)),
    )
    folded_out = torch.where(
        is_nan.unsqueeze(-1),
        float("nan"),
        torch.where(kv_valid.unsqueeze(-1), output * out_scale.unsqueeze(-1), 0.0),
    )
    folded_lse = torch.where(
        is_nan,
        float("nan"),
        torch.where(
            both_valid,
            m + torch.log(den),
            torch.where(kv_valid, lse_kv, torch.where(sink_valid, sink, -float("inf"))),
        ),
    )
    return folded_out, folded_lse


def validate_attention_gate(
    operator: str,
    attn_gate: torch.Tensor | None,
    *,
    batch: int | torch.SymInt,
    sequence: int | torch.SymInt,
    heads: int | torch.SymInt,
    head_dim: int | torch.SymInt,
    device: torch.device,
    allowed_dtypes: tuple[torch.dtype, ...] = SINK_DTYPES,
    check_autograd: bool = True,
) -> None:
    """Validate optional 4-D attention output gate ``[batch, sequence, heads, 1|head_dim]``."""
    if attn_gate is None:
        return
    _validate_optional_tensor(
        operator,
        "attn_gate",
        attn_gate,
        device=device,
        allowed_dtypes=allowed_dtypes,
        check_autograd=check_autograd,
    )
    if (
        attn_gate.ndim != 4
        or attn_gate.shape[0] != batch
        or attn_gate.shape[1] != sequence
        or attn_gate.shape[2] != heads
        or attn_gate.shape[3] not in (1, head_dim)
    ):
        raise ValueError(
            f"{operator} attn_gate must have shape ({batch}, {sequence}, {heads}, 1) or "
            f"({batch}, {sequence}, {heads}, {head_dim}), got {tuple(attn_gate.shape)}"
        )


def apply_attention_gate(
    attended: torch.Tensor,
    attn_gate: torch.Tensor,
) -> torch.Tensor:
    """Apply ``attended * sigmoid(attn_gate)`` in FP32 (or FP64) and cast back."""
    calc_dtype = (
        torch.float64
        if attended.dtype is torch.float64 or attn_gate.dtype is torch.float64
        else torch.float32
    )
    gated = attended.to(dtype=calc_dtype) * torch.sigmoid(attn_gate.to(dtype=calc_dtype))
    return gated.to(dtype=attended.dtype)


_INT64_MAX = (1 << 63) - 1


def decode_op_window_bound(operator: str, value: int, name: str) -> int | None:
    """Validate and decode a custom-op window bound (``-1`` -> ``None``, else nonnegative int64)."""
    message = f"{operator} {name} must be -1 or a nonnegative integer"
    if isinstance(value, bool) or not isinstance(value, (int, torch.SymInt)):
        raise TypeError(f"{message}, got {type(value).__name__}")
    if torch.compiler.is_compiling() or isinstance(value, torch.SymInt):
        torch._check(value >= -1, lambda: message)
        torch._check(value <= _INT64_MAX, lambda: message)
        if statically_known_true(value == -1):
            return None
        return value
    if value < -1 or value > _INT64_MAX:
        raise ValueError(f"{message}, got {value}")
    return None if value == -1 else value


def normalize_window_bounds(
    is_causal: bool,
    window_left: int | None,
    window_right: int | None,
) -> tuple[int | None, int | None, WindowMode]:
    """Collapse ``(is_causal, window_left, window_right)`` into effective bounds and mode."""
    eff_left = window_left
    eff_right: int | None = 0 if is_causal else window_right
    if eff_left is None and eff_right is None:
        return None, None, "none"
    right_is_zero = (
        statically_known_true(eff_right == 0)
        if isinstance(eff_right, torch.SymInt)
        else eff_right == 0
    )
    if eff_left is None and right_is_zero:
        return None, 0, "causal"
    return eff_left, eff_right, "windowed"


def validate_nonoverlapping_strides(
    tensor: torch.Tensor,
    shape: tuple[int, ...],
    message: str,
) -> None:
    """Reject overlapping strides using only host metadata."""
    span = 1
    for stride, size in sorted(zip(tensor.stride(), shape, strict=True)):
        if size > 1:
            if stride < span:
                raise ValueError(message)
            span = stride * (size - 1) + span


def validate_lse_buffer(
    operator: str,
    lse: torch.Tensor,
    *,
    shape: tuple[int, int, int],
    device: torch.device,
    output: torch.Tensor | None = None,
) -> None:
    """Validate float32 strided LSE storage and reject aliasing with ``output``."""
    if (
        lse.layout is not torch.strided
        or lse.shape != shape
        or lse.dtype is not torch.float32
        or lse.device != device
    ):
        raise ValueError(
            f"{operator} lse must match [batch, heads, rows], float32, query device, "
            "and strided storage"
        )
    validate_nonoverlapping_strides(
        lse,
        shape,
        f"{operator} lse must use nonoverlapping storage",
    )
    if output is not None and tensors_may_overlap(output, lse):
        raise ValueError(f"{operator} output and lse must not share overlapping storage")
