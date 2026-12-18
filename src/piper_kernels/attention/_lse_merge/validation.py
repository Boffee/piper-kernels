"""Pure-Python metadata and strided-layout validation for multi-wave LSE merging."""

from __future__ import annotations

from collections.abc import Sequence

import torch

SUPPORTED_LSE_DTYPES: tuple[torch.dtype, ...] = (
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
)


def _require_tensor(value: object, *, name: str) -> torch.Tensor:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(value).__name__}")
    return value


def _validate_lse_sinks(
    sinks: torch.Tensor,
    *,
    ref_lse_shape: tuple[int, ...],
    ref_device: torch.device,
) -> None:
    checked_sinks = _require_tensor(sinks, name="sinks")
    if checked_sinks.device != ref_device:
        raise ValueError(f"sinks must share device {ref_device}, got {checked_sinks.device}")
    if checked_sinks.layout is not torch.strided:
        raise ValueError("sinks must use strided layout")
    if checked_sinks.dtype not in SUPPORTED_LSE_DTYPES:
        raise ValueError(
            "sinks must use a supported floating dtype "
            f"(float16, bfloat16, float32, or float64), got {checked_sinks.dtype}"
        )
    if checked_sinks.ndim != len(ref_lse_shape) or not all(
        s_dim in (l_dim, 1) for s_dim, l_dim in zip(checked_sinks.shape, ref_lse_shape, strict=True)
    ):
        hint = (
            " (for per-head [H] sinks on [B, S, H] inputs, reshape to [1, 1, H])"
            if len(ref_lse_shape) == 3 and checked_sinks.ndim == 1
            else ""
        )
        raise ValueError(
            f"sinks shape {tuple(checked_sinks.shape)} must have rank {len(ref_lse_shape)} "
            f"and broadcast to lses shape {ref_lse_shape}{hint}"
        )


def validate_lse_waves(
    outputs: Sequence[torch.Tensor],
    lses: Sequence[torch.Tensor],
    sinks: torch.Tensor | None = None,
) -> tuple[tuple[int, ...], torch.dtype, torch.device]:
    """Validate public ``merge_attention_lse`` sequences and optional sinks."""
    if (
        not isinstance(outputs, Sequence)
        or isinstance(outputs, (str, bytes, bytearray))
        or not isinstance(lses, Sequence)
        or isinstance(lses, (str, bytes, bytearray))
    ):
        raise TypeError("outputs and lses must be sequences of torch.Tensor")
    if len(outputs) == 0:
        raise ValueError("outputs and lses must not be empty")
    if len(outputs) != len(lses):
        raise ValueError(
            f"outputs and lses must have equal lengths, got {len(outputs)} and {len(lses)}"
        )

    ref_out = _require_tensor(outputs[0], name="outputs[0]")
    if ref_out.ndim < 1:
        raise ValueError(f"outputs[0] must have at least 1 dim, got {tuple(ref_out.shape)}")
    ref_shape = tuple(ref_out.shape)
    ref_lse_shape = ref_shape[:-1]
    ref_dtype = ref_out.dtype
    ref_device = ref_out.device

    for idx, (out, lse) in enumerate(zip(outputs, lses, strict=True)):
        checked_out = _require_tensor(out, name=f"outputs[{idx}]")
        checked_lse = _require_tensor(lse, name=f"lses[{idx}]")
        expected_out_dtype: torch.dtype | tuple[torch.dtype, ...] = (
            SUPPORTED_LSE_DTYPES if idx == 0 else ref_dtype
        )
        for label, tensor, expected_shape, expected_dtype in (
            (f"outputs[{idx}]", checked_out, ref_shape, expected_out_dtype),
            (f"lses[{idx}]", checked_lse, ref_lse_shape, SUPPORTED_LSE_DTYPES),
        ):
            if tensor.device != ref_device:
                raise ValueError(
                    f"outputs[{idx}] and lses[{idx}] must share device {ref_device}, "
                    f"got {checked_out.device} and {checked_lse.device}"
                )
            if tensor.layout is not torch.strided:
                raise ValueError(f"{label} must use strided layout")
            if (
                tensor.dtype not in expected_dtype
                if isinstance(expected_dtype, tuple)
                else tensor.dtype is not expected_dtype
            ):
                if isinstance(expected_dtype, tuple):
                    raise ValueError(
                        f"{label} must use a supported floating dtype "
                        f"(float16, bfloat16, float32, or float64), got {tensor.dtype}"
                    )
                raise ValueError(
                    f"{label} dtype ({tensor.dtype}) must match outputs[0] ({ref_dtype})"
                )
            if tuple(tensor.shape) != expected_shape:
                raise ValueError(f"{label} shape {tuple(tensor.shape)} must match {expected_shape}")

    if sinks is not None:
        _validate_lse_sinks(sinks, ref_lse_shape=ref_lse_shape, ref_device=ref_device)
    return ref_shape, ref_dtype, ref_device


def coalesce_4d_strides(
    outputs: Sequence[torch.Tensor],
    lses: Sequence[torch.Tensor],
    leading_dims: tuple[int, ...],
    sinks: torch.Tensor | None = None,
) -> tuple[tuple[int, int, int], list[tuple[int, ...]], tuple[int, ...]] | None:
    """Coalesce leading dimensions to <= 4 axes across all strided waves, or return None."""
    dims = list(leading_dims)
    out_strides = [list(out.stride()[:-1]) for out in outputs]
    lse_strides = [list(lse.stride()) for lse in lses]
    sink_strides = [list(sinks.stride())] if sinks is not None else []
    all_strides = (*out_strides, *lse_strides, *sink_strides)
    idx = len(dims) - 2
    while len(dims) > 4 and idx >= 0:
        can_merge = all(
            dims[idx] == 1 or dims[idx + 1] == 1 or s[idx] == s[idx + 1] * dims[idx + 1]
            for s in all_strides
        )
        if can_merge:
            merged_dim = dims[idx] * dims[idx + 1]
            for s in all_strides:
                kept = (
                    s[idx + 1] if dims[idx] == 1 else (s[idx] if dims[idx + 1] == 1 else s[idx + 1])
                )
                s[idx : idx + 2] = [kept]
            dims[idx : idx + 2] = [merged_dim]
            if idx >= len(dims) - 1:
                idx -= 1
        else:
            idx -= 1
    if len(dims) > 4:
        return None
    pad = 4 - len(dims)
    padded_dims = ([1] * pad) + dims
    per_wave_strides: list[tuple[int, ...]] = []
    for out, os, ls in zip(outputs, out_strides, lse_strides, strict=True):
        padded_os = ([0] * pad) + os
        padded_ls = ([0] * pad) + ls
        per_wave_strides.append((*padded_os, out.stride(-1), *padded_ls))
    padded_sink = tuple(([0] * pad) + sink_strides[0]) if sink_strides else (0, 0, 0, 0)
    return (padded_dims[1], padded_dims[2], padded_dims[3]), per_wave_strides, padded_sink


def can_launch_merge_attention_lse(
    outputs: Sequence[torch.Tensor],
    lses: Sequence[torch.Tensor],
    sinks: torch.Tensor | None = None,
) -> bool:
    """Return whether ``outputs``, ``lses``, and ``sinks`` can run in the fused Triton kernel."""
    leading_dims = tuple(outputs[0].shape[:-1])
    check_tensors = (*outputs, *lses) if sinks is None else (*outputs, *lses, sinks)
    if len(leading_dims) <= 4 or all(t.is_contiguous() for t in check_tensors):
        return True
    return coalesce_4d_strides(outputs, lses, leading_dims, sinks=sinks) is not None


__all__ = [
    "SUPPORTED_LSE_DTYPES",
    "can_launch_merge_attention_lse",
    "coalesce_4d_strides",
    "validate_lse_waves",
]
