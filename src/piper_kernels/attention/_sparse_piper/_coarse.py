"""Pure PyTorch pooling and coarse-attention math for Sparse Piper."""

from __future__ import annotations

import contextlib

import torch

from piper_kernels.attention._kernels.sparse_piper.layout import TILE_ROWS as _BLOCK_ROWS

from .validation import valid_block_rows


def _disable_autocast(device: torch.device) -> contextlib.AbstractContextManager[object]:
    """Disable active autocast for device types that support it so FP32 paths stay FP32."""
    if torch.amp.is_autocast_available(device.type):
        return torch.amp.autocast(device_type=device.type, enabled=False)
    return contextlib.nullcontext()


def _mean_pool_head_major_blocks(
    sequence: torch.Tensor,
    block_lengths: torch.Tensor | None,
) -> torch.Tensor:
    """Mean-pool validated head-major Q or K storage into FP32 blocks."""
    return _mean_pool_sequence_blocks(
        sequence,
        sequence_dim=2,
        block_lengths=block_lengths,
    ).contiguous()


def _mean_pool_sequence_blocks(
    sequence: torch.Tensor,
    *,
    sequence_dim: int,
    block_lengths: torch.Tensor | None,
) -> torch.Tensor:
    """Pool K64 storage along one sequence dimension without materializing padding."""
    sequence_length = sequence.shape[sequence_dim]
    if block_lengths is not None:
        block_count = block_lengths.numel()
        blocks = sequence.unflatten(sequence_dim, (block_count, _BLOCK_ROWS))
        mask_shape = [1] * blocks.ndim
        mask_shape[sequence_dim : sequence_dim + 2] = (block_count, _BLOCK_ROWS)
        blocks = torch.where(valid_block_rows(block_lengths).reshape(mask_shape), blocks, 0)
        pooled = blocks.sum(dim=sequence_dim + 1, dtype=torch.float32)
        length_shape = [1] * sequence.ndim
        length_shape[sequence_dim] = block_count
        return pooled / block_lengths.reshape(length_shape)

    full_rows = sequence_length // _BLOCK_ROWS * _BLOCK_ROWS
    summaries = []
    if full_rows:
        blocks = sequence.narrow(sequence_dim, 0, full_rows).unflatten(
            sequence_dim,
            (full_rows // _BLOCK_ROWS, _BLOCK_ROWS),
        )
        summaries.append(blocks.sum(dim=sequence_dim + 1, dtype=torch.float32) / _BLOCK_ROWS)
    if full_rows != sequence_length:
        tail = sequence.narrow(sequence_dim, full_rows, sequence_length - full_rows)
        summaries.append(tail.mean(dim=sequence_dim, keepdim=True, dtype=torch.float32))
    return summaries[0] if len(summaries) == 1 else torch.cat(summaries, dim=sequence_dim)


def _coarse_attention_unchecked(
    block_scores: torch.Tensor,
    pooled_value: torch.Tensor,
) -> torch.Tensor:
    """Apply dense FP32 attention to validated block logits and pooled V."""
    batch, heads, query_blocks, key_blocks = block_scores.shape
    kv_heads = pooled_value.shape[1]
    head_dim = pooled_value.shape[-1]
    with _disable_autocast(block_scores.device):
        probs = torch.softmax(block_scores, dim=-1)
        flat_probs = probs.reshape(batch * kv_heads, (heads // kv_heads) * query_blocks, key_blocks)
        flat_value = pooled_value.reshape(batch * kv_heads, key_blocks, head_dim)
        return torch.bmm(flat_probs, flat_value).reshape(batch, heads, query_blocks, head_dim)


def _apply_coarse_attention_residual_unchecked(
    coarse_output: torch.Tensor,
    coarse_gate: torch.Tensor,
) -> torch.Tensor:
    sequence_length = coarse_gate.shape[1]
    row_blocks = torch.arange(sequence_length, device=coarse_gate.device) // _BLOCK_ROWS
    expanded = coarse_output.index_select(2, row_blocks).transpose(1, 2)
    return (coarse_gate.float() * expanded).to(coarse_gate.dtype).contiguous()
