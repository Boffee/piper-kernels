"""Chunked INT8 decoding for 2-D and 3-D uniform and variable-row ConvRot Trellis weights."""

from __future__ import annotations

from typing import NamedTuple, cast

import torch

from piper_kernels._triton import runtime
from piper_kernels._validation import is_fake_or_compiling
from piper_kernels.weights._storage import FULL_CHUNK, RowChunk, select_slot_rows
from piper_kernels.weights.trellis._decode.dispatch import (
    decode_slots_int8_out,
    decode_variable_rows_int8_out,
)
from piper_kernels.weights.trellis._layout import TrellisLayout
from piper_kernels.weights.trellis._reference import (
    decode_reference,
    decode_variable_rows_reference,
)

from .validation import TrellisWeightLike


class _ChunkBounds(NamedTuple):
    s0: int
    s1: int
    r0: int
    r1: int
    nr: int


def _unit_slice_bounds(slc: slice, length: int) -> tuple[int, int]:
    start, stop, step = slc.indices(length)
    if step != 1:
        raise ValueError(f"Trellis chunk slicing requires step == 1, got {step}")
    return start, max(start, stop)


def _resolve_chunk_bounds(weight: TrellisWeightLike, chunk: RowChunk) -> _ChunkBounds:
    if weight.ndim != 3:
        s0, s1 = 0, 1
    elif chunk.slot_slice is None:
        s0, s1 = 0, weight.shape[0]
    else:
        s0, s1 = _unit_slice_bounds(chunk.slot_slice, int(weight.shape[0]))
    if chunk.row_indices is not None:
        return _ChunkBounds(s0, s1, 0, 0, chunk.row_indices.shape[0])
    if chunk.row_slice is None:
        return _ChunkBounds(s0, s1, 0, weight.shape[-2], weight.shape[-2])
    r0, r1 = _unit_slice_bounds(chunk.row_slice, int(weight.shape[-2]))
    return _ChunkBounds(s0, s1, r0, r1, r1 - r0)


def _decode_varrow_host_to_gpu(
    weight: TrellisWeightLike,
    q_out: torch.Tensor,
    bounds: _ChunkBounds,
    chunk: RowChunk,
    device: torch.device,
) -> torch.Tensor:
    assert weight.row_offsets is not None
    is_stacked = weight.ndim == 3
    blocks_per_row = int(weight.block_scales.shape[-1])
    idx_cpu = (
        None if chunk.row_indices is None else chunk.row_indices.to(device="cpu", dtype=torch.int64)
    )
    bscales_3d = select_slot_rows(weight.block_scales, chunk, is_stacked=is_stacked, device=device)
    for i, s in enumerate(range(bounds.s0, bounds.s1)):
        ro_cpu = (weight.row_offsets[s] if is_stacked else weight.row_offsets).to(torch.int64)
        slot_base = int(cast(torch.Tensor, weight.slot_offsets)[s].item()) if is_stacked else 0
        base_w = int(ro_cpu[0].item())
        if idx_cpu is None:
            b0 = slot_base + (int(ro_cpu[bounds.r0].item()) - base_w) * blocks_per_row
            b1 = slot_base + (int(ro_cpu[bounds.r1].item()) - base_w) * blocks_per_row
            bs_sub = weight.bitstreams[b0:b1].to(device=device)
            ro_sub = (ro_cpu[bounds.r0 : bounds.r1 + 1] - ro_cpu[bounds.r0]).to(
                device=device, dtype=torch.int32
            )
        else:
            widths = ro_cpu[idx_cpu + 1] - ro_cpu[idx_cpu]
            ro_sub_cpu = torch.zeros((int(idx_cpu.numel()) + 1,), dtype=torch.int64)
            torch.cumsum(widths, dim=0, out=ro_sub_cpu[1:])
            starts = slot_base + (ro_cpu[idx_cpu] - base_w) * blocks_per_row
            lengths = widths * blocks_per_row
            parts = [
                weight.bitstreams.narrow(0, int(st), int(ln))
                for st, ln in zip(starts.tolist(), lengths.tolist(), strict=True)
                if ln > 0
            ]
            bs_sub = (
                torch.cat(parts, dim=0).to(device=device)
                if parts
                else torch.empty((0,), dtype=torch.uint8, device=device)
            )
            ro_sub = ro_sub_cpu.to(device=device, dtype=torch.int32)
        decode_variable_rows_int8_out(bs_sub, bscales_3d[i], ro_sub, weight.block_size, q_out[i])
    return q_out


def _decode_same_gpu(
    weight: TrellisWeightLike,
    q_out: torch.Tensor,
    bounds: _ChunkBounds,
    chunk: RowChunk,
    device: torch.device,
) -> torch.Tensor:
    is_stacked = weight.ndim == 3
    if not is_stacked:
        # 2-D uniform & variable-row share in-kernel gather/row_start with zero bitstream copy.
        if chunk.row_indices is not None:
            idx = (
                chunk.row_indices
                if chunk.row_indices.device == device
                else chunk.row_indices.to(device=device)
            )
            decode_variable_rows_int8_out(
                weight.bitstreams,
                weight.block_scales.index_select(0, idx),
                weight.row_offsets,
                weight.block_size,
                q_out[0],
                row_indices=idx,
            )
        else:
            decode_variable_rows_int8_out(
                weight.bitstreams,
                weight.block_scales[bounds.r0 : bounds.r1],
                weight.row_offsets,
                weight.block_size,
                q_out[0],
                row_start=bounds.r0,
            )
        return q_out

    if weight.row_offsets is None:
        decode_slots_int8_out(
            select_slot_rows(weight.bitstreams, chunk, is_stacked=True, device=device),
            select_slot_rows(weight.block_scales, chunk, is_stacked=True, device=device),
            q_out,
            block_size=weight.block_size,
            row_offsets=None,
            slot_offsets=None,
        )
        return q_out

    assert weight.slot_offsets is not None
    if chunk.row_indices is not None:
        idx = (
            chunk.row_indices
            if chunk.row_indices.device == device
            else chunk.row_indices.to(device=device)
        )
        bscales_3d = weight.block_scales[bounds.s0 : bounds.s1].index_select(1, idx)
        for i, s in enumerate(range(bounds.s0, bounds.s1)):
            bs_s = weight.bitstreams[int(weight.slot_offsets[s].item()) :]
            decode_variable_rows_int8_out(
                bs_s,
                bscales_3d[i],
                weight.row_offsets[s],
                weight.block_size,
                q_out[i],
                row_indices=idx,
            )
        return q_out

    decode_slots_int8_out(
        weight.bitstreams,
        weight.block_scales[bounds.s0 : bounds.s1, bounds.r0 : bounds.r1],
        q_out,
        block_size=weight.block_size,
        row_offsets=weight.row_offsets[bounds.s0 : bounds.s1],
        slot_offsets=weight.slot_offsets[bounds.s0 : bounds.s1],
        row_start=bounds.r0,
    )
    return q_out


def _decode_varrow_reference(
    weight: TrellisWeightLike,
    bounds: _ChunkBounds,
    chunk: RowChunk,
    device: torch.device,
) -> torch.Tensor:
    assert weight.row_offsets is not None
    is_stacked = weight.ndim == 3
    bscales_3d = select_slot_rows(weight.block_scales, chunk, is_stacked=is_stacked)
    if chunk.row_indices is not None:
        ri_arg: torch.Tensor | None = (
            chunk.row_indices
            if chunk.row_indices.device == weight.device
            else chunk.row_indices.to(device=weight.device)
        )
    elif chunk.row_slice is None:
        ri_arg = None
    else:
        ri_arg = torch.arange(bounds.r0, bounds.r1, dtype=torch.int64, device=weight.device)
    parts = [
        decode_variable_rows_reference(
            weight.bitstreams,
            bscales_3d[i],
            weight.row_offsets[s] if is_stacked else weight.row_offsets,
            weight.block_size,
            base_offset=cast(torch.Tensor, weight.slot_offsets)[s] if is_stacked else None,
            row_indices=ri_arg,
        )
        for i, s in enumerate(range(bounds.s0, bounds.s1))
    ]
    q_ref = parts[0].unsqueeze(0) if len(parts) == 1 else torch.stack(parts, dim=0)
    return q_ref if q_ref.device == device else q_ref.to(device=device)


def decode_trellis_chunk_to_int8(
    weight: TrellisWeightLike,
    chunk: RowChunk = FULL_CHUNK,
    *,
    device: torch.device,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Decode a 2-D/3-D Trellis chunk into 3-D INT8 ``[slots, rows, in]`` on ``device``."""
    symbolic = is_fake_or_compiling((weight.bitstreams, out, chunk.row_indices))
    if not symbolic:
        for dev in (weight.device, device):
            if dev.type == "cuda" and not runtime.supports_device(dev):
                raise ValueError(
                    f"ConvRot Trellis GPU decode requires a supported Triton accelerator, got {dev}"
                )
    bounds = _resolve_chunk_bounds(weight, chunk)
    if bounds.s1 == bounds.s0 or bounds.nr == 0 or weight.shape[-1] == 0:
        if out is not None:
            return out
        return weight.bitstreams.new_empty(
            (bounds.s1 - bounds.s0, bounds.nr, weight.shape[-1]), dtype=torch.int8, device=device
        )

    is_stacked = weight.ndim == 3
    exec_device = weight.device if (not symbolic and weight.device.type == "cuda") else device
    use_triton = not symbolic and exec_device.type == "cuda"
    if not use_triton:
        assert out is None
        if weight.row_offsets is not None:
            return _decode_varrow_reference(weight, bounds, chunk, device)
        bs_3d = select_slot_rows(weight.bitstreams, chunk, is_stacked=is_stacked, device=device)
        bscales_3d = select_slot_rows(
            weight.block_scales, chunk, is_stacked=is_stacked, device=device
        )
        bpb = weight._uniform_bpb
        assert bpb is not None
        return decode_reference(
            bs_3d.unflatten(-1, (weight.block_scales.shape[-1], bpb)),
            bscales_3d,
            TrellisLayout.from_storage(weight.block_size, bpb),
        ).flatten(-2)

    assert out is None or exec_device == device
    q_out = (
        torch.empty(
            (bounds.s1 - bounds.s0, bounds.nr, int(weight.shape[-1])),
            device=exec_device,
            dtype=torch.int8,
        )
        if out is None
        else out
    )
    if weight.device == exec_device:
        _decode_same_gpu(weight, q_out, bounds, chunk, exec_device)
    elif weight.row_offsets is None:
        decode_slots_int8_out(
            select_slot_rows(weight.bitstreams, chunk, is_stacked=is_stacked, device=exec_device),
            select_slot_rows(weight.block_scales, chunk, is_stacked=is_stacked, device=exec_device),
            q_out,
            block_size=weight.block_size,
            row_offsets=None,
            slot_offsets=None,
        )
    else:
        _decode_varrow_host_to_gpu(weight, q_out, bounds, chunk, exec_device)
    return q_out if q_out.device == device else q_out.to(device=device)


__all__ = ["decode_trellis_chunk_to_int8"]
