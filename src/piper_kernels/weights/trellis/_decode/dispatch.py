"""Host dispatch, backend stream-flag selection, and Triton launchers for Trellis v4 INT8 decode."""

# Triton JIT kernel launches pass constexprs and num_warps outside Python signatures.
# pyright: reportArgumentType=false, reportCallIssue=false

from __future__ import annotations

from collections.abc import Callable

import torch
import triton

from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.runtime import device_context
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.weights._storage import is_slot_contiguous

from .._amd import backend as _amd_backend
from .._layout import resolve_trellis_3d_slot_meta, validate_uniform_trellis_row_bytes
from .._nvidia import backend as _nvidia_backend
from .kernels import trellis_decode_int8_kernel, trellis_decode_slots_int8_kernel

_BLOCKS_PER_PROGRAM = 4
_DEFAULT_DECODE_WARPS = 2


def _select_decode_backend(
    target: AcceleratorTarget,
) -> Callable[[AcceleratorTarget], tuple[bool, bool, int]] | None:
    if target.is_nvidia_cuda:
        return _nvidia_backend.decode_stream_flags
    if target.is_amd_hip:
        return _amd_backend.decode_stream_flags
    return None


def decode_stream_flags(target: AcceleratorTarget) -> tuple[bool, bool, int]:
    """Return ``(use_dp4a, use_rdna4_dot4, num_warps)``."""
    resolver = _select_decode_backend(target)
    if resolver is None:
        return (False, False, _DEFAULT_DECODE_WARPS)
    return resolver(target)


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
    row_offsets: torch.Tensor | None,
    block_size: int,
    qdata: torch.Tensor,
    *,
    row_start: int = 0,
    row_indices: torch.Tensor | None = None,
) -> None:
    """Decode uniform or variable-width row streams and fixed-point scales ``[R, B]``.

    When ``row_offsets`` is ``None``, ``bitstreams`` is contiguous 2-D uint8
    ``[total_rows, B * bpb]`` with uniform per-block byte width ``bpb``. Otherwise
    ``bitstreams`` is contiguous 1-D uint8 ``[total_bytes]`` and ``row_offsets`` is
    contiguous int32 holding cumulative per-block stored bytes per row (row ``r`` starts
    at ``(row_offsets[src] - row_offsets[0]) · B`` and stores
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
    has_row_offsets = row_offsets is not None
    if not has_row_offsets and bitstreams.ndim != 2:
        raise ValueError(
            "decode_variable_rows_int8_out requires 2-D bitstreams when row_offsets is None"
        )
    num_blocks = rows * blocks_per_row
    if num_blocks == 0:
        return
    if not bitstreams.is_contiguous() or bitstreams.data_ptr() % 4 != 0:
        raise ValueError(
            "decode_variable_rows_int8_out requires contiguous 4-byte-aligned bitstreams"
        )
    uniform_bpb = (
        0
        if has_row_offsets
        else validate_uniform_trellis_row_bytes(
            block_size,
            blocks_per_row,
            int(bitstreams.shape[1]),
            prefix="decode_variable_rows_int8_out",
        )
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
            uniform_bpb,
            tile_steps=block_size,
            tile_blocks=_BLOCKS_PER_PROGRAM,
            use_dp4a=use_dp4a,
            q_u32_aligned=q_u32_aligned,
            use_rdna4_dot4=use_rdna4_dot4,
            row_indices=row_indices_arg,
            has_row_indices=row_indices_arg is not None,
            has_row_offsets=has_row_offsets,
            num_warps=num_warps,
            **lds_only_fence_options(bitstreams.device),
        )


def decode_slots_int8_out(
    bitstreams: torch.Tensor,
    block_scales_u8: torch.Tensor,
    q_out: torch.Tensor,
    *,
    block_size: int,
    row_offsets: torch.Tensor | None,
    slot_offsets: torch.Tensor | None,
    active_counts: torch.Tensor | None = None,
    row_start: int = 0,
) -> None:
    """Decode slot-major uniform 3-D or variable-row 1-D MoE trellis weights to INT8."""
    if (row_offsets is None) != (slot_offsets is None):
        raise ValueError(
            "decode_slots_int8_out requires row_offsets and slot_offsets to be both set "
            "or both None"
        )
    has_row_offsets = row_offsets is not None
    chunk_slots, rows_per_slot, blocks_per_row = block_scales_u8.shape
    num_blocks = chunk_slots * rows_per_slot * blocks_per_row
    if num_blocks == 0:
        return
    grid = (triton.cdiv(num_blocks, _BLOCKS_PER_PROGRAM),)
    filter_active = active_counts is not None

    if bitstreams.data_ptr() % 4 != 0:
        raise ValueError("decode_slots_int8_out requires 4-byte-aligned bitstreams")
    if has_row_offsets:
        if not bitstreams.is_contiguous():
            raise ValueError("decode_slots_int8_out requires contiguous 4-byte-aligned bitstreams")
    else:
        if bitstreams.ndim != 3:
            raise ValueError(
                "decode_slots_int8_out requires 3-D bitstreams when row_offsets is None"
            )
        if not is_slot_contiguous(bitstreams) or (
            bitstreams.shape[0] > 1 and bitstreams.stride(0) % 4 != 0
        ):
            raise ValueError(
                "decode_slots_int8_out requires slot-contiguous 4-byte-aligned 3-D bitstreams"
            )
        validate_uniform_trellis_row_bytes(
            block_size, blocks_per_row, int(bitstreams.shape[2]), prefix="decode_slots_int8_out"
        )
    meta = resolve_trellis_3d_slot_meta(bitstreams, block_scales_u8, row_offsets)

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
            meta.bs_bytes,
            rows_per_slot,
            row_start,
            meta.roff_slot_stride,
            meta.slot_byte_stride,
            meta.uniform_bpb,
            tile_steps=block_size,
            tile_blocks=_BLOCKS_PER_PROGRAM,
            filter_active=filter_active,
            use_dp4a=use_dp4a,
            q_u32_aligned=q_u32_aligned,
            use_rdna4_dot4=use_rdna4_dot4,
            has_row_offsets=meta.has_row_offsets,
            num_warps=num_warps,
            **lds_only_fence_options(bitstreams.device),
        )


__all__ = [
    "decode_slots_int8_out",
    "decode_stream_flags",
    "decode_variable_rows_int8_out",
]
