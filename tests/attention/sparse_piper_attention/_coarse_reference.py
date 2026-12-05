"""Pure-PyTorch test reference helpers for Sparse Piper coarse-attention residuals."""

from __future__ import annotations

import torch

_BLOCK_ROWS = 64


def mean_pool_block_values(
    value: torch.Tensor,
    block_lengths: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reference K64 block mean pooling returning ``[B, H, blocks, D]`` in FP32."""
    sequence_length = value.shape[1]
    if block_lengths is not None:
        block_count = block_lengths.numel()
        blocks = value.unflatten(1, (block_count, _BLOCK_ROWS))
        valid = (
            torch.arange(_BLOCK_ROWS, device=block_lengths.device)[None, :]
            < (block_lengths[:, None])
        )
        masked = torch.where(valid.reshape(1, block_count, _BLOCK_ROWS, 1, 1), blocks, 0)
        pooled = masked.sum(dim=2, dtype=torch.float32) / block_lengths.reshape(
            1, block_count, 1, 1
        )
        return pooled.permute(0, 2, 1, 3).contiguous()
    full_rows = (sequence_length // _BLOCK_ROWS) * _BLOCK_ROWS
    parts: list[torch.Tensor] = []
    if full_rows:
        parts.append(
            value[:, :full_rows]
            .unflatten(1, (full_rows // _BLOCK_ROWS, _BLOCK_ROWS))
            .sum(dim=2, dtype=torch.float32)
            / _BLOCK_ROWS
        )
    if full_rows != sequence_length:
        parts.append(value[:, full_rows:].mean(dim=1, keepdim=True, dtype=torch.float32))
    pooled = parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)
    return pooled.permute(0, 2, 1, 3).contiguous()


def coarse_attention(block_scores: torch.Tensor, pooled_value: torch.Tensor) -> torch.Tensor:
    """Reference dense FP32 attention over coarse block scores and pooled values."""
    value = pooled_value
    if block_scores.shape[1] != value.shape[1]:
        value = value.repeat_interleave(block_scores.shape[1] // value.shape[1], dim=1)
    return torch.matmul(torch.softmax(block_scores, dim=-1), value)


def apply_coarse_attention_residual(
    coarse_output: torch.Tensor,
    coarse_gate: torch.Tensor,
) -> torch.Tensor:
    """Expand Q64 coarse block outputs to tokens and apply the token-resolution gate."""
    expanded = coarse_output.permute(0, 2, 1, 3).repeat_interleave(_BLOCK_ROWS, dim=1)[
        :, : coarse_gate.shape[1]
    ]
    return (coarse_gate.float() * expanded).to(coarse_gate.dtype).contiguous()


def coarse_attention_residual(
    block_scores: torch.Tensor,
    pooled_value: torch.Tensor,
    coarse_gate: torch.Tensor,
) -> torch.Tensor:
    """Reference gated coarse-attention residual."""
    return apply_coarse_attention_residual(
        coarse_attention(block_scores, pooled_value),
        coarse_gate,
    )
