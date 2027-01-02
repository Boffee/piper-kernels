"""Shared ConvRot quantization and dequantization compute helpers."""

from __future__ import annotations

import math

import torch

from piper_kernels._stochastic_quantization import stochastic_round_to_int
from piper_kernels._triton import runtime
from piper_kernels._validation import (
    SUPPORTED_LOGICAL_DTYPES,
    autocast_disabled,
    is_fake_or_compiling,
)
from piper_kernels.weights._convrot._rotation import rotate_groups
from piper_kernels.weights._convrot.dispatch import dequantize_convrot_int8_out
from piper_kernels.weights._storage import iter_slot_row_chunks


def _dequantize_chunk(
    qdata: torch.Tensor, scale: torch.Tensor, group_size: int, output_dtype: torch.dtype
) -> torch.Tensor:
    scale_view = scale.reshape(-1, 1, 1, 1, 1) if qdata.ndim == 5 else scale
    with autocast_disabled(qdata.device):
        rotated = qdata.float() * scale_view
        result = rotate_groups(rotated, group_size)
        if qdata.ndim == 5:
            result = result.permute(0, 4, 1, 2, 3)
        return result.to(dtype=output_dtype, memory_format=torch.contiguous_format)


def dequantize_weight_into(
    qdata: torch.Tensor,
    scale: torch.Tensor,
    group_size: int,
    out: torch.Tensor,
) -> None:
    """Restore rotated INT8 storage in place into contiguous ``out`` with bounded scratch."""
    if out.dtype not in SUPPORTED_LOGICAL_DTYPES:
        raise ValueError("ConvRot INT8 dequantization output dtype must be floating point")
    if out.device.type == "meta" or out.numel() == 0:
        return
    if is_fake_or_compiling((qdata, scale, out)):
        out.copy_(_dequantize_chunk(qdata, scale, group_size, out.dtype))
        return
    if qdata.device.type == "cuda":
        if not runtime.supports_device(qdata.device):
            raise ValueError(
                "ConvRot INT8 GPU dequantization requires a supported Triton accelerator, "
                f"got {qdata.device}"
            )
        dequantize_convrot_int8_out(qdata, scale, group_size, out)
        return
    if qdata.device.type != "cpu":
        raise ValueError(
            "ConvRot INT8 dequantization requires CPU or a supported CUDA/ROCm GPU, "
            f"got {qdata.device}"
        )

    if qdata.ndim in (2, 3):
        q3 = qdata.unsqueeze(0) if qdata.ndim == 2 else qdata
        s3 = scale.unsqueeze(0) if qdata.ndim == 2 else scale
        o3 = out.unsqueeze(0) if qdata.ndim == 2 else out
        num_slots, rows, cols = int(q3.shape[0]), int(q3.shape[1]), int(q3.shape[2])
        for s0, s1, r0, r1 in iter_slot_row_chunks(num_slots, rows, cols):
            o3[s0:s1, r0:r1].copy_(
                _dequantize_chunk(q3[s0:s1, r0:r1], s3[s0:s1, r0:r1], group_size, out.dtype)
            )
        return
    out_channels, in_features = int(qdata.shape[0]), int(qdata.shape[4])
    spatial_size = math.prod(int(d) for d in qdata.shape[1:4])
    for _, _, o0, o1 in iter_slot_row_chunks(1, out_channels, spatial_size * in_features):
        out[o0:o1].copy_(_dequantize_chunk(qdata[o0:o1], scale[o0:o1], group_size, out.dtype))


def dequantize_weight(
    qdata: torch.Tensor, scale: torch.Tensor, group_size: int, output_dtype: torch.dtype
) -> torch.Tensor:
    """Restore the logical layout using FP32 rescaling and inverse rotation."""
    if output_dtype not in SUPPORTED_LOGICAL_DTYPES:
        raise ValueError("ConvRot INT8 dequantization output dtype must be floating point")
    if is_fake_or_compiling((qdata, scale)) and qdata.device.type != "meta" and qdata.numel() > 0:
        return _dequantize_chunk(qdata, scale, group_size, output_dtype)
    out_shape = (
        (qdata.shape[0], qdata.shape[4], *qdata.shape[1:4]) if qdata.ndim == 5 else qdata.shape
    )
    out = qdata.new_empty(out_shape, dtype=output_dtype)
    dequantize_weight_into(qdata, scale, group_size, out)
    return out


def re_rotate_int8_chunk_fp32(
    q3: torch.Tensor,
    s3: torch.Tensor,
    *,
    src_group_size: int,
    dst_group_size: int,
) -> torch.Tensor:
    """Convert rotated INT8 chunk ``[S, R, K]`` directly to ``dst_group_size`` rotated FP32."""
    with autocast_disabled(q3.device):
        if src_group_size == dst_group_size:
            return q3.to(torch.float32) * s3
        dense = dequantize_weight(q3, s3, src_group_size, torch.float32)
        return rotate_groups(dense, dst_group_size, dtype=torch.float32)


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
    "dequantize_weight_into",
    "dynamic_quantize_rows",
    "re_rotate_int8_chunk_fp32",
]
