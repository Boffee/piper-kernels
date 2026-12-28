"""Shared ConvRot quantization and dequantization compute helpers."""

from __future__ import annotations

import torch

from piper_kernels._stochastic_quantization import stochastic_round_to_int
from piper_kernels.weights._convrot._rotation import rotate_groups
from piper_kernels.weights._convrot.validation import SUPPORTED_LOGICAL_DTYPES


def dequantize_weight(
    qdata: torch.Tensor, scale: torch.Tensor, group_size: int, output_dtype: torch.dtype
) -> torch.Tensor:
    """Restore the logical layout using FP32 rescaling and inverse rotation."""
    if output_dtype not in SUPPORTED_LOGICAL_DTYPES:
        raise ValueError("ConvRot INT8 dequantization output dtype must be floating point")
    out_shape = (
        (qdata.shape[0], qdata.shape[4], *qdata.shape[1:4]) if qdata.ndim == 5 else qdata.shape
    )
    if qdata.device.type == "meta" or qdata.numel() == 0:
        return qdata.new_empty(out_shape, dtype=output_dtype)
    scale_view = scale.reshape(-1, 1, 1, 1, 1) if qdata.ndim == 5 else scale
    rotated = qdata.float() * scale_view
    result = rotate_groups(rotated, group_size)
    if qdata.ndim == 5:
        result = result.permute(0, 4, 1, 2, 3)
    return result.to(dtype=output_dtype, memory_format=torch.contiguous_format)


def dynamic_quantize_rows(
    value: torch.Tensor,
    *,
    rounding_seed: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dynamically quantize each row to signed INT8 with a float32 scale."""
    scale = (value.float().abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-30)
    scaled = value.float() / scale
    qdata = scaled.round().clamp(-128, 127).to(torch.int8)
    if rounding_seed is not None:
        stochastic_scaled = value.to(torch.float32) / scale
        qdata = stochastic_round_to_int(
            stochastic_scaled,
            seed=rounding_seed,
            quant_min=-128,
            quant_max=127,
            deterministic=qdata,
        ).to(torch.int8)
    return qdata, scale


__all__ = [
    "dequantize_weight",
    "dynamic_quantize_rows",
]
