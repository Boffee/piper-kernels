"""Shared portable reference math for dense and sparse ConvRot INT8 Piper projections."""

from __future__ import annotations

import torch

_INT8_MAX = 127.0


def round_half_away_to_int8(values: torch.Tensor) -> torch.Tensor:
    """Round floating-point values half-away-from-zero and clamp to symmetric INT8."""
    return (
        torch.trunc(values + 0.5 * torch.where(values >= 0, 1.0, -1.0))
        .clamp(-_INT8_MAX, _INT8_MAX)
        .to(torch.int8)
    )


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
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    heads: int,
    head_dim: int,
    norm_epsilon: float,
) -> torch.Tensor:
    """Apply per-head RMSNorm and split-half RoPE in ``projected.dtype``, returning FP32 BHSD."""
    batch, sequence_length, _ = projected.shape
    compute_dtype = projected.dtype
    reshaped = projected.reshape(batch, sequence_length, heads, head_dim)
    normalized = reshaped * torch.rsqrt(reshaped.square().mean(dim=-1, keepdim=True) + norm_epsilon)
    if norm_weight is not None:
        normalized = normalized * norm_weight.to(compute_dtype)
    rotary_dim = cos.shape[1]
    if rotary_dim > 0:
        rotary = normalized[..., :rotary_dim]
        first, second = rotary.chunk(2, dim=-1)
        rotated = torch.cat((-second, first), dim=-1)
        rotary = (
            rotary * cos.to(compute_dtype)[None, :, None, :]
            + rotated * sin.to(compute_dtype)[None, :, None, :]
        )
        normalized = torch.cat((rotary, normalized[..., rotary_dim:]), dim=-1)
    return normalized.transpose(1, 2).float().contiguous()


__all__ = [
    "reference_convrot_linear",
    "reference_qk_rmsnorm_rope",
    "round_half_away_to_int8",
]
