"""Shared validation for full-attention operators."""

from collections.abc import Mapping

import torch

from piper_kernels._validation import validate_positive_finite_float

_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16)
_SUPPORTED_HEAD_DIMS = (64, 128)
SINK_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _validate_tensor(operator: str, name: str, tensor: torch.Tensor) -> None:
    if tensor.ndim != 4:
        raise ValueError(
            f"{operator} {name} must have shape [batch, heads, sequence, head_dim], "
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
    allow_gqa: bool = False,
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
        or key.shape[:2] != value.shape[:2]
        or query.shape[1] < 1
        or key.shape[1] < 1
        or query.shape[1] % key.shape[1]
        or (not allow_gqa and query.shape[1] != key.shape[1])
    ):
        relationship = (
            "equal batches, matching K/V heads, and query heads divisible by KV heads"
            if allow_gqa
            else "equal batch and head dimensions"
        )
        raise ValueError(
            f"{operator} requires {relationship}, got "
            f"{query.shape[:2]}/{key.shape[:2]}/{value.shape[:2]}"
        )
    if key.shape[2] != value.shape[2]:
        raise ValueError(
            f"{operator} key/value lengths must match, got {key.shape[2]}/{value.shape[2]}"
        )
    if query.shape[3] != key.shape[3] or key.shape[3] != value.shape[3]:
        raise ValueError(
            f"{operator} head dimensions must match, got "
            f"{query.shape[3]}/{key.shape[3]}/{value.shape[3]}"
        )
    if query.shape[3] not in _SUPPORTED_HEAD_DIMS:
        raise ValueError(
            f"{operator} currently supports head dimensions 64 and 128, got {query.shape[3]}"
        )
    if query.shape[2] == 0 or key.shape[2] == 0:
        raise ValueError(f"{operator} does not accept empty query or key sequences")
    if is_causal and query.shape[2] != key.shape[2]:
        raise ValueError(
            f"Causal {operator} currently requires equal query and key lengths, got "
            f"{query.shape[2]}/{key.shape[2]}"
        )


def validate_attention_inputs(
    operator: str,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scale: float | None,
    is_causal: bool,
    *,
    allow_gqa: bool = False,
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
        allow_gqa=allow_gqa,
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
    if not isinstance(sinks, torch.Tensor):
        raise TypeError(f"{operator} sinks must be a torch.Tensor or None")
    if sinks.layout is not torch.strided:
        raise ValueError(f"{operator} sinks must use strided layout")
    if sinks.device != device:
        raise ValueError(f"{operator} sinks must share device {device}, got {sinks.device}")
    if sinks.dtype not in allowed_dtypes:
        dtype_list = ", ".join(str(dt).removeprefix("torch.") for dt in allowed_dtypes)
        raise ValueError(f"{operator} sinks must use {dtype_list}, got {sinks.dtype}")
    if sinks.ndim != 1 or sinks.shape[0] != heads:
        raise ValueError(f"{operator} sinks must have shape ({heads},), got {tuple(sinks.shape)}")
    if check_autograd and torch.is_grad_enabled() and sinks.requires_grad:
        raise RuntimeError(
            f"{operator} is an inference-only operator and does not support autograd"
        )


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
