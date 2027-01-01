"""Host dispatch and Triton launches for Sage-style per-token INT8 Q/K quantization."""

from __future__ import annotations

import torch
import triton

from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.grid import select_block_grid
from piper_kernels._triton.runtime import device_context

from .kernels import (
    sage_quantize_key_tile_centered_per_block_kernel,
    sage_quantize_query_per_token_kernel,
)

_QUERY_BLOCK = 32
_KEY_BLOCK = 64


def prepare_tile_centered_key(
    key: torch.Tensor,
    *,
    storage_key_length: int,
    block_lengths: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """K64-mean-center and per-token quantize K, emitting 2-term rotated K centers."""
    batch, heads, key_length, head_dim = key.shape
    if storage_key_length < key_length:
        raise ValueError("K storage length cannot be smaller than the logical key length")
    tile_count = int(triton.cdiv(storage_key_length, _KEY_BLOCK))
    key_int8 = torch.empty(
        (batch, heads, storage_key_length, head_dim),
        device=key.device,
        dtype=torch.int8,
    )
    key_scale = torch.empty(
        (batch, heads, storage_key_length),
        device=key.device,
        dtype=torch.float32,
    )
    key_center = torch.empty(
        (batch, heads, tile_count, 2, head_dim),
        device=key.device,
        dtype=torch.int8,
    )
    key_center_scale = torch.empty(
        (batch, heads, tile_count, 2),
        device=key.device,
        dtype=torch.float32,
    )
    lengths_or_placeholder = block_lengths if block_lengths is not None else key_scale
    grid, heads_inner = select_block_grid(key, tile_count)
    num_warps = 4 if head_dim >= 128 else 2
    with device_context(key.device):
        sage_quantize_key_tile_centered_per_block_kernel[grid](
            key,
            key_int8,
            key_scale,
            key_center,
            key_center_scale,
            lengths_or_placeholder,
            key_length,
            storage_key_length,
            tile_count,
            key.stride(0),
            key.stride(1),
            key.stride(2),
            key_int8.stride(0),
            key_int8.stride(1),
            key_int8.stride(2),
            key_scale.stride(0),
            key_scale.stride(1),
            heads,
            heads_inner,
            mask_block_lengths=block_lengths is not None,
            head_dim=head_dim,
            block_n=_KEY_BLOCK,
            num_warps=num_warps,  # pyright: ignore[reportCallIssue]
            **lds_only_fence_options(key.device),
        )
    return key_int8, key_scale, key_center, key_center_scale


def prepare_query(
    query: torch.Tensor,
    softmax_scale: float,
    *,
    storage_query_length: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Allocate and per-token quantize Q with signed-Hadamard smoothing.

    ``storage_query_length`` may pad the INT8 destination beyond the logical
    input length. Padded rows and scales are zero so an aligned attention
    launch cannot let padding change real-row quantization.
    """
    batch, heads, query_length, head_dim = query.shape
    storage_length = query_length if storage_query_length is None else storage_query_length
    if storage_length < query_length:
        raise ValueError("Q storage length cannot be smaller than the logical query length")
    query_int8 = torch.empty(
        (batch, heads, storage_length, head_dim),
        device=query.device,
        dtype=torch.int8,
    )
    query_scale = torch.empty(
        (batch, heads, storage_length),
        device=query.device,
        dtype=torch.float32,
    )
    if storage_length != query_length:
        query_int8[:, :, query_length:].zero_()
        query_scale[:, :, query_length:].zero_()
    block_m = 16 if head_dim == 256 else _QUERY_BLOCK
    tiles = int(triton.cdiv(query_length, block_m))
    grid, heads_inner = select_block_grid(query, tiles)
    with device_context(query.device):
        sage_quantize_query_per_token_kernel[grid](
            query,
            query_int8,
            query_scale,
            query_length,
            softmax_scale,
            query.stride(0),
            query.stride(1),
            query.stride(2),
            query_int8.stride(0),
            query_int8.stride(1),
            query_int8.stride(2),
            query_scale.stride(0),
            query_scale.stride(1),
            heads_inner,
            head_dim=head_dim,
            block_m=block_m,
            num_warps=4,  # pyright: ignore[reportCallIssue]
            **lds_only_fence_options(query.device),
        )
    return query_int8, query_scale


__all__ = [
    "prepare_query",
    "prepare_tile_centered_key",
]
