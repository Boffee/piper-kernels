"""Host-side operand alignment and grid helpers for RDNA4 Gluon projections."""

from __future__ import annotations

from collections.abc import Iterator

import torch

from piper_kernels._validation import is_fake_tensor

from .._launch import resolve_row_block_launches
from ._isa import GLUON_BLOCK_M

_BUFFER_OFFSET_LIMIT = 1 << 31


def _is_16byte_aligned(tensor: torch.Tensor) -> bool:
    if is_fake_tensor(tensor):
        return bool((tensor.storage_offset() * tensor.element_size()) % 16 == 0)
    return tensor.data_ptr() % 16 == 0


def operands_aligned(
    input_qdata: torch.Tensor,
    weight_qdata: torch.Tensor,
    *,
    storage_sequence_length: int,
    rotary_dim: int = 0,
    head_dim: int = 128,
) -> bool:
    """Return whether operands are contiguous, 16-byte aligned, and fit 32-bit SRD offsets."""
    if not (
        input_qdata.is_contiguous()
        and weight_qdata.is_contiguous()
        and _is_16byte_aligned(input_qdata)
        and _is_16byte_aligned(weight_qdata)
    ):
        return False
    if head_dim not in (64, 128):
        return False
    _batch, sequence_length, input_features = input_qdata.shape
    output_features = weight_qdata.shape[0]
    heads_per_program = 128 // head_dim
    # Per-batch / per-head-block buffer_{load,store} uses signed 32-bit byte/element offsets.
    return (
        sequence_length * input_features < _BUFFER_OFFSET_LIMIT
        and 128 * input_features < _BUFFER_OFFSET_LIMIT
        and output_features < _BUFFER_OFFSET_LIMIT
        and (sequence_length * max(rotary_dim, 1) + head_dim) * 4 < _BUFFER_OFFSET_LIMIT
        and heads_per_program * storage_sequence_length * head_dim < _BUFFER_OFFSET_LIMIT
    )


def iter_row_block_launches(
    sequence_rows: int,
    heads: int,
    head_dim: int,
    *,
    mask_full_tiles: bool = False,
    start_row_block: int = 0,
    num_row_blocks: int | None = None,
) -> Iterator[tuple[int, int, int, bool]]:
    """Yield ``(grid_x, row_blocks, row_block_offset, mask_rows)`` for RDNA4 128-col grids."""
    col_blocks = (heads * head_dim) // 128
    for row_blocks, row_block_offset, aligned_rows in resolve_row_block_launches(
        sequence_rows,
        GLUON_BLOCK_M,
        start_row_block=start_row_block,
        num_row_blocks=num_row_blocks,
    ):
        yield (
            row_blocks * col_blocks,
            row_blocks,
            row_block_offset,
            mask_full_tiles or not aligned_rows,
        )


__all__ = [
    "iter_row_block_launches",
    "operands_aligned",
]
