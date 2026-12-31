"""Shared portable reference math for dense and sparse ConvRot INT8 Piper projections."""

from __future__ import annotations

import torch

_INT8_MAX = 127.0


def round_symmetric_int8(values: torch.Tensor) -> torch.Tensor:
    """Round floating-point values to nearest-even and clamp to symmetric INT8."""
    return values.round().clamp(-_INT8_MAX, _INT8_MAX).to(torch.int8)


def reference_convrot_linear(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    weight_qdata: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    compute_dtype: torch.dtype,
) -> torch.Tensor:
    """Compute dequantized ConvRot INT8 linear projection in ``compute_dtype``."""
    projected = (
        torch.matmul(input_qdata.to(compute_dtype), weight_qdata.to(compute_dtype).T)
        * input_scale.to(compute_dtype)[..., None]
        * weight_scale.to(compute_dtype)[:, 0]
    )
    if bias is not None:
        projected = projected + bias.to(compute_dtype)
    return projected


def reference_qk_rmsnorm_rope(
    projected: torch.Tensor,
    norm_weight: torch.Tensor | None,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    *,
    heads: int,
    head_dim: int,
    norm_epsilon: float | None,
) -> torch.Tensor:
    """Apply optional per-head RMSNorm and split-half RoPE, returning FP32 BHSD."""
    batch, sequence_length, _ = projected.shape
    compute_dtype = projected.dtype
    values = projected.reshape(batch, sequence_length, heads, head_dim)
    if norm_epsilon is not None:
        values = values * torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + norm_epsilon)
        if norm_weight is not None:
            values = values * norm_weight.to(compute_dtype)
    if cos is not None:
        assert sin is not None
        rotary_dim = cos.shape[1]
        if rotary_dim > 0:
            rotary = values[..., :rotary_dim]
            first, second = rotary.chunk(2, dim=-1)
            rotated = torch.cat((-second, first), dim=-1)
            rotary = (
                rotary * cos.to(compute_dtype)[None, :, None, :]
                + rotated * sin.to(compute_dtype)[None, :, None, :]
            )
            values = torch.cat((rotary, values[..., rotary_dim:]), dim=-1)
    return values.transpose(1, 2).float().contiguous()


__all__ = [
    "reference_convrot_linear",
    "reference_qk_rmsnorm_rope",
    "round_symmetric_int8",
]
