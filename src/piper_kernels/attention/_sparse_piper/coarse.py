"""Policy-independent coarse-attention residuals for Sparse Piper."""

from __future__ import annotations

from typing import Literal

import torch

from piper_kernels._validation import validate_positive_finite_float
from piper_kernels.attention._kernels.sparse_piper.layout import TILE_ROWS as _BLOCK_ROWS

from ._contracts import (
    _ROUTING_NAME_BY_MODE,
    _disable_autocast,
    routing_mode_from_name,
    valid_block_rows,
    validate_block_lengths,
    validate_routing_mode,
)


def validate_coarse_scale(coarse_scale: float) -> float:
    """Reject scales that do not preserve fine-route score ordering."""
    return validate_positive_finite_float(
        coarse_scale,
        "coarse attention scale must be finite and positive",
    )


def _validate_coarse_key_blocks(
    sparse_key_blocks: int,
    coarse_key_blocks: int,
    *,
    available_coarse_key_blocks: int,
) -> None:
    """Check that a fused coarse scope covers the sparse prefix routing scores."""
    if not sparse_key_blocks <= coarse_key_blocks <= available_coarse_key_blocks:
        raise ValueError(
            "coarse_key_blocks must include the sparse prefix and fit the available K64 blocks"
        )


def validate_coarse_residual_inputs(  # noqa: PLR0912
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    coarse_gate: torch.Tensor,
    coarse_key_blocks: int | None,
    coarse_scale: float,
    block_lengths: torch.Tensor | None,
    *,
    routing_label: str,
) -> tuple[int, float]:
    """Validate the shared contract and resolve the coarse prefix length and scale."""
    tensors = (query, key, value, coarse_gate)
    if any(tensor.ndim != 4 for tensor in tensors):
        raise ValueError(
            f"{routing_label} coarse attention tensors must use [batch,sequence,heads,features]"
        )
    if query.shape[1] < 1 or query.shape[2] < 1 or key.shape[2] < 1:
        raise ValueError(
            f"{routing_label} coarse attention requires nonempty sequence and head dimensions"
        )
    if (
        query.shape[0] != key.shape[0]
        or query.shape[1] != key.shape[1]
        or query.shape[3] != key.shape[3]
        or key.shape != value.shape
        or query.shape[2] % key.shape[2] != 0
    ):
        raise ValueError(
            f"{routing_label} coarse attention requires matching batch/sequence/features, "
            "matching K/V shapes, and query heads divisible by KV heads"
        )
    if coarse_gate.shape != query.shape:
        raise ValueError(f"{routing_label} coarse attention gate must match query shape")
    if any(tensor.device != query.device for tensor in (key, value, coarse_gate)):
        raise ValueError(f"{routing_label} coarse attention tensors must share a device")
    if any(not tensor.is_floating_point() for tensor in (query, key, value)):
        raise TypeError(f"{routing_label} coarse attention tensors must be floating-point")
    if not coarse_gate.is_floating_point() or coarse_gate.dtype is not query.dtype:
        raise ValueError(f"{routing_label} coarse attention gate must share the Q/K/V dtype")
    if (
        query.layout is not torch.strided
        or key.layout is not torch.strided
        or query.stride(-1) != 1
        or key.stride(-1) != 1
    ):
        raise ValueError(f"{routing_label} coarse attention Q/K features must be contiguous")

    resolved_coarse_scale = validate_coarse_scale(coarse_scale)
    if block_lengths is None:
        available_coarse_key_blocks = (query.shape[1] + _BLOCK_ROWS - 1) // _BLOCK_ROWS
    else:
        available_coarse_key_blocks = validate_block_lengths(
            block_lengths,
            sequence_length=query.shape[1],
            device=query.device,
            context=f"{routing_label} coarse attention",
        )
    resolved_coarse_key_blocks = (
        available_coarse_key_blocks if coarse_key_blocks is None else coarse_key_blocks
    )
    if isinstance(resolved_coarse_key_blocks, bool):
        raise TypeError("coarse_key_blocks must be an integer")
    if torch.compiler.is_compiling():
        torch._check(
            resolved_coarse_key_blocks >= 1,
            lambda: "coarse_key_blocks must be positive",
        )
        torch._check(
            resolved_coarse_key_blocks <= available_coarse_key_blocks,
            lambda: "coarse_key_blocks cannot exceed the available K64 blocks",
        )
    elif not isinstance(resolved_coarse_key_blocks, int):
        raise TypeError("coarse_key_blocks must be an integer")
    elif not 1 <= resolved_coarse_key_blocks <= available_coarse_key_blocks:
        raise ValueError("coarse_key_blocks must fit the available K64 blocks")
    return resolved_coarse_key_blocks, resolved_coarse_scale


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


def _coarse_blocks_from_summaries(
    query_summary: torch.Tensor,
    key_primary: torch.Tensor,
    key_aux: torch.Tensor,
    pooled_value: torch.Tensor,
    *,
    routing_mode: int,
    coarse_scale: float,
) -> torch.Tensor:
    """Compute FP32 block-level coarse outputs from precomputed Q/K summaries."""
    from ._routing import score_chunks  # noqa: PLC0415

    coarse_chunks: list[torch.Tensor] = []
    for _query_offset, scores in score_chunks(
        query_summary,
        key_primary,
        key_aux,
        routing_mode,
        score_scale=coarse_scale,
        include_probabilities=True,
    ):
        coarse_chunks.append(_coarse_attention_unchecked(scores, pooled_value))
        del scores
    return coarse_chunks[0] if len(coarse_chunks) == 1 else torch.cat(coarse_chunks, dim=2)


def _compute_coarse_blocks_unchecked(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    resolved_blocks: int,
    coarse_scale: float,
    routing_mode: int,
    block_lengths: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute FP32 block-level coarse attention outputs for validated inputs."""
    from ._routing import _sequence_block_summaries_validated  # noqa: PLC0415

    coarse_key = key[:, :, : resolved_blocks * _BLOCK_ROWS]
    query_summary, key_primary, key_aux = _sequence_block_summaries_validated(
        query,
        coarse_key,
        routing_mode,
        block_lengths,
    )
    pooled_value = _mean_pool_head_major_blocks(value, block_lengths)[:, :, :resolved_blocks]
    return _coarse_blocks_from_summaries(
        query_summary,
        key_primary,
        key_aux,
        pooled_value,
        routing_mode=routing_mode,
        coarse_scale=coarse_scale,
    )


def _coarse_residual_impl(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    coarse_gate: torch.Tensor,
    *,
    coarse_key_blocks: int | None,
    coarse_scale: float,
    routing_mode: int,
    block_lengths: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply the common Q/K/V-derived coarse residual implementation."""
    validate_routing_mode(routing_mode)
    resolved_blocks, resolved_scale = validate_coarse_residual_inputs(
        query,
        key,
        value,
        coarse_gate,
        coarse_key_blocks,
        coarse_scale,
        block_lengths,
        routing_label=_ROUTING_NAME_BY_MODE[routing_mode],
    )
    needs_grad = torch.is_grad_enabled() and any(
        tensor.requires_grad for tensor in (query, key, value)
    )
    if needs_grad:
        coarse_output = _compute_coarse_blocks_unchecked(
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            resolved_blocks=resolved_blocks,
            coarse_scale=resolved_scale,
            routing_mode=routing_mode,
            block_lengths=block_lengths,
        )
    else:
        from .dispatch import (  # noqa: PLC0415
            _COARSE_ONLY_RATIO_PROFILE,
            _sparse_piper_attention_op,
        )

        coarse_output = _sparse_piper_attention_op(
            query,
            key,
            value,
            _COARSE_ONLY_RATIO_PROFILE,
            resolved_blocks,
            resolved_scale,
            routing_mode,
            block_lengths,
            coarse_only=True,
        )
    return _apply_coarse_attention_residual_unchecked(coarse_output, coarse_gate)


def sparse_piper_coarse_residual(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    coarse_gate: torch.Tensor,
    *,
    routing: Literal["mean", "minmax"],
    coarse_key_blocks: int | None = None,
    coarse_scale: float,
    block_lengths: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return a gated coarse branch using the selected block-summary policy.

    All tensors use ``[batch,sequence,heads,features]`` (matching
    :class:`SparsePiperAttention` and :func:`piper_attention`). Query heads may be
    an integer multiple of the shared K/V head count (grouped-query attention);
    ``coarse_gate`` must match ``query``'s shape. Compact storage may end in one
    partial block. With ``block_lengths``, storage instead holds complete
    physical K64 blocks whose valid rows occupy each block's prefix.
    ``coarse_key_blocks`` defaults to every available K64 block.
    """
    return _coarse_residual_impl(
        query,
        key,
        value,
        coarse_gate,
        coarse_key_blocks=coarse_key_blocks,
        coarse_scale=coarse_scale,
        routing_mode=routing_mode_from_name(routing),
        block_lengths=block_lengths,
    )


__all__ = [
    "sparse_piper_coarse_residual",
]
