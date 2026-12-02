"""Portable PyTorch decode of Trellis v4 blocks, the GPU kernels' bit-exact oracle.

Every step extracts an 18-bit circular little-endian window from a guard-free
4-byte-aligned block stream and decodes two INT8 weights via the chained 24-bit
1MAD hash and fixed-point 6-bit block scale ``m_b = block_scale & 63``.
"""

from __future__ import annotations

import torch

from ._layout import (
    BLOCK_SCALE_MASK,
    BLOCK_SCALE_ROUND,
    BLOCK_SCALE_SHIFT,
    CODE_OFFSET,
    LCG_INCREMENT,
    LCG_MULTIPLIER,
    LCG_MULTIPLIER_2,
    STATE_BITS,
    STATE_MASK,
    VECTOR_DIM,
    TrellisLayout,
    validate_block_size,
)


def compute_states(bitstreams: torch.Tensor, layout: TrellisLayout) -> torch.Tensor:
    """Each V=2 step's 18-bit state, int64 ``[..., num_steps]``, from uint8 ``[..., bytes]``.

    State ``t`` is the circular 18-bit little-endian window starting at bit
    ``offset_t`` modulo ``layout.block_bits`` inside the guard-free block stream.
    """
    device = bitstreams.device
    shifts = torch.arange(8, device=device)
    bits = ((bitstreams.long().unsqueeze(-1) >> shifts) & 1).flatten(-2)
    steps = torch.arange(layout.num_steps, device=device, dtype=torch.int64)
    offsets = layout.step_bits * steps + ((steps + 1) * layout.num_wide_steps) // layout.num_steps
    window = torch.arange(STATE_BITS, device=device)
    positions = (offsets[:, None] + window) % layout.block_bits
    weights = 1 << window
    return (bits[..., positions] * weights).sum(-1)


def compute_code_numerator_pairs(states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Chained 24-bit 1MAD numerators ``(n0, n1)`` in ``[-510, 510]`` for 18-bit states."""
    st = states.to(torch.int64)
    h0 = (st * LCG_MULTIPLIER + LCG_INCREMENT) & 0xFFFFFFFF
    h1 = ((h0 & 0xFFFFFF) * LCG_MULTIPLIER_2) & 0xFFFFFFFF
    n0 = (h0 & 255) + ((h0 >> 8) & 255) + ((h0 >> 16) & 255) + (h0 >> 24) - CODE_OFFSET
    n1 = (h1 & 255) + ((h1 >> 8) & 255) + ((h1 >> 16) & 255) + (h1 >> 24) - CODE_OFFSET
    return n0, n1


def compute_code_numerators(states: torch.Tensor) -> torch.Tensor:
    """Interleaved 1MAD numerators ``[..., num_steps * 2]`` in ``[-510, 510]``."""
    n0, n1 = compute_code_numerator_pairs(states)
    return torch.stack((n0, n1), dim=-1).flatten(-2)


def decode_states(states: torch.Tensor, block_scales: torch.Tensor) -> torch.Tensor:
    """INT8 values ``[..., num_steps * 2]`` of 18-bit states ``[..., num_steps]`` and uint8 scales.

    ``q = (n * (block_scale & 63) + 128) >> 8`` in ``[-126, 126]``, bit-identical across
    CPU, Triton, AMD RDNA4, and NVIDIA SM12x.
    """
    numerators = compute_code_numerators(states)
    mb = (block_scales.to(torch.int64) & BLOCK_SCALE_MASK).unsqueeze(-1)
    q = (numerators * mb + BLOCK_SCALE_ROUND) >> BLOCK_SCALE_SHIFT
    return q.to(torch.int8)


def decode_reference(
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    layout: TrellisLayout,
) -> torch.Tensor:
    """Decoded INT8 values ``[..., block_size]`` of uint8 ``bitstreams`` and uint8 scales."""
    states = compute_states(bitstreams, layout)
    return decode_states(states, block_scales)


def _resolve_variable_row_spans(
    row_offsets: torch.Tensor,
    blocks_per_row: int,
    total_bytes: int,
    *,
    base_offset: torch.Tensor | None,
    row_indices: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int | torch.Tensor]:
    """Return ``(row_prefix, widths, row_base, stream_limit)`` for all or indexed rows."""
    base_row_off = row_offsets[0].to(torch.int64)
    if row_indices is None:
        offsets_i64 = row_offsets.to(torch.int64)
        row_start = offsets_i64[:-1]
        row_end = offsets_i64[1:]
    else:
        row_start = row_offsets[:-1].index_select(0, row_indices).to(torch.int64)
        row_end = row_offsets[1:].index_select(0, row_indices).to(torch.int64)
    row_prefix = row_start - base_row_off
    widths = row_end - row_start
    row_base = row_prefix * blocks_per_row
    if base_offset is not None:
        raw_base = base_offset.to(device=row_offsets.device, dtype=torch.int64)
        valid_base = raw_base >= 0
        row_base = row_base + torch.where(valid_base, raw_base, 0)
        stream_limit: int | torch.Tensor = torch.where(valid_base, total_bytes, 0)
    else:
        stream_limit = total_bytes
    return row_prefix, widths, row_base, stream_limit


def decode_variable_rows_reference(
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    row_offsets: torch.Tensor,
    block_size: int,
    *,
    base_offset: torch.Tensor | None = None,
    row_indices: torch.Tensor | None = None,
) -> torch.Tensor:
    """Decoded INT8 values ``[rows, blocks * block_size]`` for variable-width rows.

    ``bitstreams`` is 1-D uint8 containing concatenated guard-free rows of ``blocks``
    blocks each (optionally starting at scalar ``base_offset``), where ``row_offsets``
    is int32 ``[total_rows + 1]`` holding cumulative per-block stored bytes (row ``r``
    starts at ``(row_offsets[r] - row_offsets[0]) * blocks`` and stores
    ``row_offsets[r + 1] - row_offsets[r]`` bytes per block), and ``block_scales`` is
    ``[rows, blocks]`` uint8 (``m_b = code & 63``). When ``row_indices`` (1-D ``[rows]``)
    is provided, only those indexed rows are gathered and decoded without copying the
    full offset table or unselected bitstreams.
    """
    validate_block_size(block_size)
    if bitstreams.ndim != 1 or block_scales.ndim != 2 or row_offsets.ndim != 1:
        raise ValueError("invalid variable-row trellis reference input shapes")
    if row_indices is None:
        if tuple(row_offsets.shape) != (block_scales.shape[0] + 1,):
            raise ValueError("invalid variable-row trellis reference input shapes")
    elif row_indices.ndim != 1 or row_indices.shape[0] != block_scales.shape[0]:
        raise ValueError("invalid variable-row trellis reference row_indices shape")
    if base_offset is not None and base_offset.ndim != 0:
        raise ValueError("base_offset must be a 0-D tensor")
    rows, blocks_per_row = block_scales.shape
    num_steps = block_size // VECTOR_DIM
    device = bitstreams.device
    if rows == 0 or blocks_per_row == 0:
        return torch.empty((rows, blocks_per_row * block_size), dtype=torch.int8, device=device)
    total_bytes = bitstreams.numel()
    if total_bytes == 0:
        states = torch.zeros((rows, blocks_per_row, num_steps), dtype=torch.int64, device=device)
        return decode_states(states, block_scales).reshape(rows, -1)

    row_prefix, widths, row_base, stream_limit = _resolve_variable_row_spans(
        row_offsets,
        blocks_per_row,
        total_bytes,
        base_offset=base_offset,
        row_indices=row_indices,
    )

    block_idx = torch.arange(blocks_per_row, device=device, dtype=torch.int64)
    block_base = row_base[:, None] + block_idx[None, :] * widths[:, None]
    row_bits = widths.clamp(min=0) * 8
    step_bits = row_bits // num_steps
    wide_steps = row_bits - step_bits * num_steps
    steps = torch.arange(num_steps, device=device, dtype=torch.int64)
    offsets = (
        step_bits[:, None] * steps[None, :]
        + ((steps[None, :] + 1) * wide_steps[:, None]) // num_steps
    )

    byte0 = offsets >> 3
    bit_in_byte = offsets & 7
    safe_widths = widths.clamp(min=1)
    valid_width = (row_prefix[:, None, None] >= 0) & (widths[:, None, None] > 0)
    max_idx = total_bytes - 1
    loaded_bytes: list[torch.Tensor] = []
    for delta in (0, 1, 2, 3):
        byte_off = (byte0 + delta) % safe_widths[:, None]
        idx = block_base[:, :, None] + byte_off[:, None, :]
        mask = valid_width & (idx >= 0) & (idx < stream_limit)
        gathered = bitstreams[idx.clamp(0, max_idx)].to(torch.int64)
        loaded_bytes.append(torch.where(mask, gathered, 0))

    pack32 = (
        loaded_bytes[0] | (loaded_bytes[1] << 8) | (loaded_bytes[2] << 16) | (loaded_bytes[3] << 24)
    )
    states = (pack32 >> bit_in_byte[:, None, :]) & STATE_MASK
    values = decode_states(states, block_scales)
    return values.reshape(rows, blocks_per_row * block_size)


__all__ = [
    "compute_code_numerator_pairs",
    "compute_code_numerators",
    "compute_states",
    "decode_reference",
    "decode_states",
    "decode_variable_rows_reference",
]
