"""Host dispatch, backend stream-flag selection, and Triton launchers for Trellis v4 INT8 decode."""

# Triton JIT kernel launches pass constexprs and num_warps outside Python signatures.
# pyright: reportArgumentType=false, reportCallIssue=false

from __future__ import annotations

import torch
import triton

from piper_kernels._triton.runtime import device_context
from piper_kernels._triton.targets import AcceleratorTarget

from .. import _amd as _amd_backend
from .. import _nvidia as _nvidia_backend
from .kernels import trellis_decode_int8_kernel, trellis_decode_slots_int8_kernel

_BLOCKS_PER_PROGRAM = 4
_DEFAULT_DECODE_WARPS = 2


def decode_stream_flags(target: AcceleratorTarget) -> tuple[bool, bool, int]:
    """Return ``(use_dp4a, use_rdna4_dot4, num_warps)``."""
    if target.is_nvidia_cuda:
        return _nvidia_backend.decode_stream_flags(target)
    if target.is_amd_hip:
        return _amd_backend.decode_stream_flags(target)
    return (False, False, _DEFAULT_DECODE_WARPS)


def _decode_launch_flags(
    bitstreams: torch.Tensor,
    out: torch.Tensor,
    block_size: int,
) -> tuple[bool, bool, bool, int]:
    """Return ``(use_dp4a, use_rdna4_dot4, q_u32_aligned, num_warps)``."""
    target = AcceleratorTarget.from_device(bitstreams.device)
    use_dp4a, use_rdna4_dot4, num_warps = decode_stream_flags(target)
    q_u32_aligned = block_size % 4 == 0 and out.is_contiguous() and out.data_ptr() % 4 == 0
    return use_dp4a, use_rdna4_dot4, q_u32_aligned, num_warps


def decode_variable_rows_int8_out(
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    row_offsets: torch.Tensor,
    block_size: int,
    qdata: torch.Tensor,
    *,
    row_start: int = 0,
    row_indices: torch.Tensor | None = None,
) -> None:
    """Decode variable-width row streams ``[total_bytes]`` and fixed-point scales ``[R, B]``.

    ``row_offsets`` is contiguous int32 holding cumulative per-block stored bytes per row
    (row ``r`` starts at ``(row_offsets[src] - row_offsets[0]) · B`` and stores
    ``row_offsets[src + 1] - row_offsets[src]`` bytes per block, where ``src`` is
    ``row_indices[r]`` when provided or ``row_start + r`` otherwise); ``qdata`` is
    contiguous INT8 holding ``R · B · block_size`` values in row-major order.
    """
    rows, blocks_per_row = block_scales.shape
    if row_indices is not None:
        if row_start != 0:
            raise ValueError(
                "decode_variable_rows_int8_out cannot combine row_indices with row_start"
            )
        if row_indices.ndim != 1 or row_indices.shape[0] != rows:
            raise ValueError(
                f"decode_variable_rows_int8_out expects 1-D row_indices of length {rows}, "
                f"got {tuple(row_indices.shape)}"
            )
        if row_indices.device != bitstreams.device:
            raise ValueError(
                f"decode_variable_rows_int8_out expects row_indices on {bitstreams.device}, "
                f"got {row_indices.device}"
            )
    num_blocks = rows * blocks_per_row
    if num_blocks == 0:
        return
    if not bitstreams.is_contiguous() or bitstreams.data_ptr() % 4 != 0:
        raise ValueError(
            "decode_variable_rows_int8_out requires contiguous 4-byte-aligned bitstreams"
        )
    grid = (triton.cdiv(num_blocks, _BLOCKS_PER_PROGRAM),)
    use_dp4a, use_rdna4_dot4, q_u32_aligned, num_warps = _decode_launch_flags(
        bitstreams, qdata, block_size
    )
    row_indices_arg = None if row_indices is None else row_indices.to(torch.int64).contiguous()
    with device_context(bitstreams.device):
        trellis_decode_int8_kernel[grid](
            bitstreams,
            block_scales.view(-1),
            qdata,
            row_offsets,
            num_blocks,
            blocks_per_row,
            bitstreams.numel(),
            row_start,
            tile_steps=block_size,
            tile_blocks=_BLOCKS_PER_PROGRAM,
            use_dp4a=use_dp4a,
            q_u32_aligned=q_u32_aligned,
            use_rdna4_dot4=use_rdna4_dot4,
            row_indices=row_indices_arg,
            has_row_indices=row_indices_arg is not None,
            num_warps=num_warps,
        )


def decode_slots_int8_out(
    bitstreams: torch.Tensor,
    block_scales_u8: torch.Tensor,
    q_out: torch.Tensor,
    *,
    block_size: int,
    row_offsets: torch.Tensor,
    slot_offsets: torch.Tensor,
    active_counts: torch.Tensor | None = None,
    row_start: int = 0,
) -> None:
    """Decode variable-row 1-D ``[total_bytes]`` + ``slot_offsets`` MoE trellis weights to INT8."""
    chunk_slots, rows_per_slot, blocks_per_row = block_scales_u8.shape
    num_blocks = chunk_slots * rows_per_slot * blocks_per_row
    if num_blocks == 0:
        return
    grid = (triton.cdiv(num_blocks, _BLOCKS_PER_PROGRAM),)
    filter_active = active_counts is not None
    row_offsets_stride = row_offsets.stride(0) if row_offsets.ndim == 2 else rows_per_slot + 1

    if not bitstreams.is_contiguous() or bitstreams.data_ptr() % 4 != 0:
        raise ValueError("decode_slots_int8_out requires contiguous 4-byte-aligned bitstreams")
    use_dp4a, use_rdna4_dot4, q_u32_aligned, num_warps = _decode_launch_flags(
        bitstreams, q_out, block_size
    )

    with device_context(bitstreams.device):
        trellis_decode_slots_int8_kernel[grid](
            bitstreams,
            block_scales_u8.contiguous().view(-1),
            q_out,
            row_offsets,
            active_counts,
            slot_offsets,
            num_blocks,
            blocks_per_row,
            bitstreams.numel(),
            rows_per_slot,
            row_start,
            row_offsets_stride,
            tile_steps=block_size,
            tile_blocks=_BLOCKS_PER_PROGRAM,
            filter_active=filter_active,
            use_dp4a=use_dp4a,
            q_u32_aligned=q_u32_aligned,
            use_rdna4_dot4=use_rdna4_dot4,
            num_warps=num_warps,
        )


__all__ = [
    "decode_slots_int8_out",
    "decode_stream_flags",
    "decode_variable_rows_int8_out",
]
