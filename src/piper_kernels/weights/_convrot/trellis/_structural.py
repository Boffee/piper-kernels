"""Structural copy operations (sharding, concat, and stacking) for ConvRot Trellis weights."""

from __future__ import annotations

from collections.abc import Sequence
from typing import cast

import torch

from piper_kernels._validation import in_fake_mode, is_fake_tensor
from piper_kernels.weights._convrot.validation import merge_act_per_tensor_scales

from ._plans import (
    merge_stacked_varrow_offsets,
    merge_varrow_concat_offsets,
    shared_uniform_width,
)
from .validation import (
    TrellisWeightLike,
    row_slice_byte_range,
    validate_row_offsets_values,
    validate_storage,
)

_INT32_MAX = (1 << 31) - 1
_GPU_GATHER_CHUNK_BYTES = 2 * 1024 * 1024


def _read_row_offsets_cpu(
    row_offsets: torch.Tensor,
    *,
    blocks_per_row: int,
    bitstream_bytes: int,
    end: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if row_offsets.device.type == "meta" or is_fake_tensor(row_offsets):
        raise NotImplementedError(
            "ConvRot Trellis variable-row byte ranges require materialized row_offsets"
        )
    source = row_offsets[:end] if end is not None else row_offsets
    offsets_cpu = source.detach().to(device="cpu", dtype=torch.int64)
    widths_cpu = validate_row_offsets_values(
        offsets_cpu,
        block_size=None,
        blocks_per_row=blocks_per_row,
        bitstream_bytes=bitstream_bytes,
    )
    return offsets_cpu, widths_cpu


def _gather_variable_row_blocks(
    bitstreams: torch.Tensor,
    widths_cpu: torch.Tensor,
    *,
    blocks_per_row: int,
    block_start: int,
    block_length: int,
) -> torch.Tensor:
    """Gather a contiguous block slice per variable-width row into an owned 1-D buffer."""
    rows = int(widths_cpu.shape[0])
    if rows == 0:
        return bitstreams.new_empty((0,))
    width_sum = int(widths_cpu.sum().item())
    total_required = width_sum * blocks_per_row
    total_out_bytes = width_sum * block_length
    if total_out_bytes == 0:
        return bitstreams.new_empty((0,))
    if block_start == 0 and block_length == blocks_per_row:
        return bitstreams.narrow(0, 0, total_required).clone(memory_format=torch.contiguous_format)
    first_width = int(widths_cpu[0].item())
    if bool((widths_cpu == first_width).all()):
        return (
            bitstreams.narrow(0, 0, total_required)
            .view(rows, blocks_per_row, first_width)
            .narrow(1, block_start, block_length)
            .clone(memory_format=torch.contiguous_format)
            .reshape(-1)
        )
    if bitstreams.device.type == "cpu":
        out = torch.empty((total_out_bytes,), dtype=torch.uint8, device="cpu")
        dst_pos = 0
        row_src_base = 0
        for width in widths_cpu.tolist():
            row_in_bytes = width * blocks_per_row
            row_out_bytes = width * block_length
            if row_out_bytes > 0:
                src_start = row_src_base + width * block_start
                out.narrow(0, dst_pos, row_out_bytes).copy_(
                    bitstreams.narrow(0, src_start, row_out_bytes)
                )
            row_src_base += row_in_bytes
            dst_pos += row_out_bytes
        return out

    device = bitstreams.device
    index_dtype = torch.int32 if total_required <= _INT32_MAX else torch.int64
    in_row_bytes_cpu = widths_cpu * blocks_per_row
    out_row_bytes_cpu = widths_cpu * block_length
    src_row_starts_cpu = in_row_bytes_cpu.cumsum(0) - in_row_bytes_cpu + widths_cpu * block_start
    dst_row_starts_cpu = out_row_bytes_cpu.cumsum(0) - out_row_bytes_cpu
    dst_row_ends_cpu = dst_row_starts_cpu + out_row_bytes_cpu
    delta_cpu = src_row_starts_cpu - dst_row_starts_cpu

    out = torch.empty((total_out_bytes,), dtype=torch.uint8, device=device)
    row_start = 0
    while row_start < rows:
        dst_base = int(dst_row_starts_cpu[row_start].item())
        target_end = min(total_out_bytes, dst_base + _GPU_GATHER_CHUNK_BYTES)
        row_end = int(torch.searchsorted(dst_row_ends_cpu, target_end, right=True).item())
        row_end = max(row_start + 1, min(row_end, rows))
        chunk_bytes = int(dst_row_ends_cpu[row_end - 1].item()) - dst_base
        if chunk_bytes > 0:
            chunk_row_lens = out_row_bytes_cpu[row_start:row_end].to(
                device=device, dtype=index_dtype
            )
            chunk_delta = (delta_cpu[row_start:row_end] + dst_base).to(
                device=device, dtype=index_dtype
            )
            src_idx = torch.repeat_interleave(
                chunk_delta, chunk_row_lens, output_size=chunk_bytes
            ) + torch.arange(chunk_bytes, device=device, dtype=index_dtype)
            out.narrow(0, dst_base, chunk_bytes).copy_(bitstreams.index_select(0, src_idx))
        row_start = row_end
    return out


def shard_trellis_weight[T: TrellisWeightLike](
    weight: T,
    dim: int,
    start: int,
    length: int,
) -> T:
    """Copy one aligned row or input-channel partition of a 2-D ConvRot Trellis weight."""
    if dim == 1 and (start % weight.group_size or length % weight.group_size):
        raise ValueError(
            f"input-channel shards must align to rotation group size {weight.group_size}"
        )
    validate_storage(
        weight.bitstreams,
        weight.block_scales,
        weight.scale,
        weight.row_offsets,
        weight.block_size,
        weight.group_size,
        weight.dtype,
        act_per_tensor_scale=weight.act_per_tensor_scale,
        require_contiguous=True,
    )
    if dim == 1 and (start % weight.block_size or length % weight.block_size):
        raise ValueError(
            f"Trellis input-channel shards must align to block size {weight.block_size}"
        )
    _, metadata = weight.__tensor_flatten__()
    blocks_per_row = int(weight.block_scales.shape[1])
    bitstream_bytes = int(weight.bitstreams.numel())
    uniform_w = weight._uniform_bpb
    row_offsets: torch.Tensor | None
    if dim == 0:
        block_scales = weight.block_scales.narrow(0, start, length)
        scale = weight.scale.narrow(0, start, length)
        if uniform_w is not None:
            bitstreams = weight.bitstreams.narrow(0, start, length).clone(
                memory_format=torch.contiguous_format
            )
            row_offsets = None
        else:
            assert weight.row_offsets is not None
            offsets_cpu, _ = _read_row_offsets_cpu(
                weight.row_offsets,
                blocks_per_row=blocks_per_row,
                bitstream_bytes=bitstream_bytes,
                end=start + length + 1,
            )
            byte_offset, byte_length = row_slice_byte_range(
                offsets_cpu,
                blocks_per_row=blocks_per_row,
                start=start,
                length=length,
            )
            bitstreams = weight.bitstreams.narrow(0, byte_offset, byte_length).clone(
                memory_format=torch.contiguous_format
            )
            start_offset = int(offsets_cpu[start].item())
            row_offsets = (weight.row_offsets.narrow(0, start, length + 1) - start_offset).to(
                torch.int32
            )
    else:
        block_start = start // weight.block_size
        block_length = length // weight.block_size
        block_scales = weight.block_scales.narrow(1, block_start, block_length)
        scale = weight.scale
        if uniform_w is not None:
            bitstreams = weight.bitstreams.narrow(
                1, block_start * uniform_w, block_length * uniform_w
            ).clone(memory_format=torch.contiguous_format)
            row_offsets = None
        else:
            assert weight.row_offsets is not None
            _, widths_cpu = _read_row_offsets_cpu(
                weight.row_offsets,
                blocks_per_row=blocks_per_row,
                bitstream_bytes=bitstream_bytes,
            )
            bitstreams = _gather_variable_row_blocks(
                weight.bitstreams,
                widths_cpu,
                blocks_per_row=blocks_per_row,
                block_start=block_start,
                block_length=block_length,
            )
            row_offsets = weight.row_offsets.clone(memory_format=torch.contiguous_format)
    tensors: dict[str, torch.Tensor] = {
        "bitstreams": bitstreams,
        "block_scales": block_scales.clone(memory_format=torch.contiguous_format),
        "scale": scale.clone(memory_format=torch.contiguous_format),
    }
    if row_offsets is not None:
        tensors["row_offsets"] = row_offsets
    if weight.act_per_tensor_scale is not None:
        tensors["act_per_tensor_scale"] = weight.act_per_tensor_scale.clone(
            memory_format=torch.contiguous_format
        )
    return type(weight).__tensor_unflatten__(tensors, metadata, None, None)


def _cat_or_clone(tensors: Sequence[torch.Tensor]) -> torch.Tensor:
    if len(tensors) == 1:
        return tensors[0].clone(memory_format=torch.contiguous_format)
    return torch.cat(list(tensors), dim=0)


def _merge_dim0_tensors(tensors: Sequence[torch.Tensor], *, stack: bool) -> torch.Tensor:
    return torch.stack(list(tensors), dim=0) if stack else _cat_or_clone(tensors)


def _fetch_tensors_cpu(
    tensors: Sequence[torch.Tensor],
    device: torch.device,
    dtype: torch.dtype,
) -> list[torch.Tensor]:
    if device.type == "cpu" or len(tensors) <= 1:
        return [t.detach().to(device="cpu", dtype=dtype) for t in tensors]
    lengths = [int(t.shape[0]) for t in tensors]
    batched = (
        torch.cat([t.contiguous() for t in tensors], dim=0).detach().to(device="cpu", dtype=dtype)
    )
    return list(batched.split(lengths))


def _is_unmaterialized_weights(weights: Sequence[TrellisWeightLike]) -> bool:
    return weights[0].device.type == "meta" or in_fake_mode([w.bitstreams for w in weights])


def concat_trellis_rows[T: TrellisWeightLike](weights: Sequence[T]) -> T:
    """Concatenate compatible 2-D untransposed ConvRot Trellis weights along ``dim=0``."""
    if torch.compiler.is_compiling():
        raise NotImplementedError(
            "ConvRotTrellisTensor cat is not supported inside torch.compile; "
            "concatenate weights outside compiled regions"
        )

    first = weights[0]
    cls = type(first)
    device = first.device
    _, metadata = first.__tensor_flatten__()
    shared_uniform_w = shared_uniform_width(weights)
    act_scale = merge_act_per_tensor_scales(
        [w.act_per_tensor_scale for w in weights], prefix=cls.__name__
    )
    total_rows = sum(int(w.shape[0]) for w in weights)

    row_offsets: torch.Tensor | None
    if shared_uniform_w is not None:
        bitstreams = _cat_or_clone([w.bitstreams for w in weights])
        row_offsets = None
    elif _is_unmaterialized_weights(weights):
        bitstreams = _cat_or_clone([w.bitstreams.reshape(-1) for w in weights])
        row_offsets = first.bitstreams.new_empty((total_rows + 1,), dtype=torch.int32)
    else:
        blocks_per_row = int(first.block_scales.shape[1])
        var_weights = [w for w in weights if w.row_offsets is not None]
        var_offsets_iter = iter(
            _fetch_tensors_cpu(
                [cast(torch.Tensor, w.row_offsets) for w in var_weights], device, torch.int64
            )
        )
        cpu_row_offsets: list[torch.Tensor | None] = []
        for weight in weights:
            if weight.row_offsets is None:
                cpu_row_offsets.append(None)
                continue
            offsets_cpu = next(var_offsets_iter)
            validate_row_offsets_values(
                offsets_cpu,
                block_size=None,
                blocks_per_row=blocks_per_row,
                bitstream_bytes=int(weight.bitstreams.numel()),
            )
            cpu_row_offsets.append(offsets_cpu)
        out_offsets, byte_lens, _ = merge_varrow_concat_offsets(
            weights, cpu_row_offsets, total_rows=total_rows, blocks_per_row=blocks_per_row
        )
        bitstreams = _cat_or_clone(
            [
                w.bitstreams.reshape(-1).narrow(0, 0, nb)
                for w, nb in zip(weights, byte_lens, strict=True)
            ]
        )
        row_offsets = out_offsets.to(device=device)

    tensors: dict[str, torch.Tensor] = {
        "bitstreams": bitstreams,
        "block_scales": _cat_or_clone([w.block_scales for w in weights]),
        "scale": _cat_or_clone([w.scale for w in weights]),
    }
    if row_offsets is not None:
        tensors["row_offsets"] = row_offsets
    if act_scale is not None:
        tensors["act_per_tensor_scale"] = act_scale
    return cls.__tensor_unflatten__(tensors, metadata, None, None)


def _export_uniform_flat_bitstreams(weight: TrellisWeightLike) -> torch.Tensor:
    return weight.bitstreams.contiguous().reshape(-1)


def _fetch_eager_stacked_slots(
    weights: Sequence[TrellisWeightLike],
    *,
    device: torch.device,
    stack: bool,
) -> tuple[list[tuple[torch.Tensor, torch.Tensor | None] | None], list[torch.Tensor]]:
    var_weights = [w for w in weights if w.row_offsets is not None]
    var_ro_iter = iter(
        _fetch_tensors_cpu(
            [cast(torch.Tensor, w.row_offsets) for w in var_weights], device, torch.int32
        )
    )
    var_so_iter = (
        iter(())
        if stack
        else iter(
            _fetch_tensors_cpu(
                [cast(torch.Tensor, w.slot_offsets) for w in var_weights], device, torch.int64
            )
        )
    )
    cpu_slots_per_weight: list[tuple[torch.Tensor, torch.Tensor | None] | None] = []
    src_bitstreams: list[torch.Tensor] = []
    for weight in weights:
        if weight.row_offsets is None:
            cpu_slots_per_weight.append(None)
            src_bitstreams.append(_export_uniform_flat_bitstreams(weight))
            continue
        cpu_slots_per_weight.append((next(var_ro_iter), None if stack else next(var_so_iter)))
        src_bitstreams.append(weight.bitstreams)
    return cpu_slots_per_weight, src_bitstreams


def merge_trellis_slots[T: TrellisWeightLike](weights: Sequence[T], *, stack: bool) -> T:
    """Concatenate 3-D (``stack=False``) or stack 2-D (``stack=True``) Trellis weights on dim=0."""
    if torch.compiler.is_compiling():
        op_name, verb = ("stack", "stack") if stack else ("cat", "concatenate")
        raise NotImplementedError(
            f"ConvRotTrellisTensor {op_name} is not supported inside torch.compile; "
            f"{verb} weights outside compiled regions"
        )
    if stack and any(w.act_per_tensor_scale is not None for w in weights):
        raise ValueError("ConvRot Trellis 3-D weights do not support act_per_tensor_scale")

    first = weights[0]
    device = first.device
    shared_uniform_w = shared_uniform_width(weights)
    total_slots = len(weights) if stack else sum(int(w.shape[0]) for w in weights)
    rows = int(first.shape[0 if stack else 1])
    blocks_per_row = int(first.block_scales.shape[1 if stack else 2])

    row_offsets: torch.Tensor | None
    slot_offsets: torch.Tensor | None
    if shared_uniform_w is not None:
        bitstreams = _merge_dim0_tensors([w.bitstreams for w in weights], stack=stack)
        row_offsets = None
        slot_offsets = None
    elif _is_unmaterialized_weights(weights):
        bs_parts = [
            _export_uniform_flat_bitstreams(w) if w.row_offsets is None else w.bitstreams
            for w in weights
        ]
        bitstreams = _cat_or_clone(bs_parts)
        row_offsets = first.bitstreams.new_empty((total_slots, rows + 1), dtype=torch.int32)
        slot_offsets = first.bitstreams.new_empty((total_slots,), dtype=torch.int64)
    else:
        cpu_slots_per_weight, src_bitstreams = _fetch_eager_stacked_slots(
            weights, device=device, stack=stack
        )
        merged_ro, merged_so, bs_runs, _ = merge_stacked_varrow_offsets(
            weights,
            cpu_slots_per_weight,
            rows=rows,
            blocks_per_row=blocks_per_row,
            stack=stack,
            operation="stack" if stack else "cat",
        )
        bs_pieces = [src_bitstreams[idx].narrow(0, off, length) for idx, off, length in bs_runs]
        bitstreams = _cat_or_clone(bs_pieces) if bs_pieces else first.bitstreams.new_empty((0,))
        row_offsets = merged_ro.to(device=device)
        slot_offsets = merged_so.to(device=device)

    _, metadata = first.__tensor_flatten__()
    tensors: dict[str, torch.Tensor] = {
        "bitstreams": bitstreams,
        "block_scales": _merge_dim0_tensors([w.block_scales for w in weights], stack=stack),
        "scale": _merge_dim0_tensors([w.scale for w in weights], stack=stack),
    }
    if row_offsets is not None:
        assert slot_offsets is not None
        tensors["row_offsets"] = row_offsets
        tensors["slot_offsets"] = slot_offsets
    return type(first).__tensor_unflatten__(tensors, metadata, None, None)


__all__ = [
    "concat_trellis_rows",
    "merge_trellis_slots",
    "shard_trellis_weight",
]
