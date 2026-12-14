"""Structural copy operations (sharding and row concatenation) for ConvRot Trellis weights."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Protocol, Self, cast

import torch
from torch._guards import detect_fake_mode
from torch._subclasses.fake_tensor import FakeTensor

from piper_kernels.weights._convrot._quantization import merge_act_per_tensor_scales
from piper_kernels.weights._dispatch import (
    ConcatSlotSpan,
    QuantizedWeight,
    SliceSpan,
    SlotSpan,
    StoragePlan,
    StorageSlotSpec,
    validate_cpu_slot_mapping,
)
from piper_kernels.weights.trellis._layout import stored_bytes_bounds

from .validation import (
    _materialize_uniform_row_offsets,
    _materialize_uniform_slot_offsets,
    row_slice_byte_range,
    validate_cpu_row_offsets,
    validate_row_offsets_values,
    validate_stacked_cpu_slots,
    validate_storage,
)


class _TrellisWeightLike(Protocol):
    bitstreams: torch.Tensor
    block_scales: torch.Tensor
    scale: torch.Tensor
    row_offsets: torch.Tensor
    slot_offsets: torch.Tensor | None
    block_size: int
    group_size: int
    act_per_tensor_scale: torch.Tensor | None
    _uniform_bytes_per_block: int | None

    @property
    def dtype(self) -> torch.dtype: ...

    @property
    def device(self) -> torch.device: ...

    @property
    def ndim(self) -> int: ...

    @property
    def shape(self) -> torch.Size: ...

    def __tensor_flatten__(self) -> tuple[list[str], dict[str, Any]]: ...

    def _export_metadata(self) -> dict[str, object]: ...

    def _export_storage_tensors(self) -> dict[str, torch.Tensor]: ...

    @classmethod
    def __tensor_unflatten__(
        cls,
        tensor_data_dict: Mapping[str, torch.Tensor],
        tensor_attributes: Mapping[str, Any],
        outer_size: object = None,
        outer_stride: object = None,
    ) -> Self: ...


_GPU_GATHER_CHUNK_BYTES = 2 * 1024 * 1024
_INT32_MAX = (1 << 31) - 1


def _read_row_offsets_cpu(
    row_offsets: torch.Tensor,
    *,
    blocks_per_row: int,
    bitstream_bytes: int,
    end: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if row_offsets.device.type == "meta" or isinstance(row_offsets, FakeTensor):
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


def _shard_uniform_trellis(
    weight: _TrellisWeightLike,
    *,
    uniform_w: int,
    blocks_per_row: int,
    dim: int,
    start: int,
    length: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    rows = int(weight.block_scales.shape[0])
    if dim == 0:
        row_bytes = uniform_w * blocks_per_row
        bitstreams = weight.bitstreams.narrow(0, start * row_bytes, length * row_bytes).clone(
            memory_format=torch.contiguous_format
        )
        block_scales = weight.block_scales.narrow(0, start, length)
        scale = weight.scale.narrow(0, start, length)
        row_offsets = _materialize_uniform_row_offsets(length, uniform_w, like=bitstreams)
        return bitstreams, block_scales, scale, row_offsets, uniform_w

    block_start = start // weight.block_size
    block_length = length // weight.block_size
    out_uniform_w = uniform_w
    if block_length == 0:
        out_uniform_w = 0
        bitstreams = weight.bitstreams.new_empty((0,))
        row_offsets = _materialize_uniform_row_offsets(rows, 0, like=bitstreams)
    elif rows == 0 or blocks_per_row == 0:
        bitstreams = weight.bitstreams.new_empty((0,))
        row_offsets = weight.row_offsets.clone(memory_format=torch.contiguous_format)
    else:
        bitstreams = (
            weight.bitstreams.view(rows, blocks_per_row, uniform_w)
            .narrow(1, block_start, block_length)
            .clone(memory_format=torch.contiguous_format)
            .reshape(-1)
        )
        row_offsets = weight.row_offsets.clone(memory_format=torch.contiguous_format)
    block_scales = weight.block_scales.narrow(1, block_start, block_length)
    return bitstreams, block_scales, weight.scale, row_offsets, out_uniform_w


def shard_trellis_weight[T: _TrellisWeightLike](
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
    uniform_w = weight._uniform_bytes_per_block
    out_uniform_w = uniform_w
    if uniform_w is not None:
        bitstreams, block_scales, scale, row_offsets, out_uniform_w = _shard_uniform_trellis(
            weight,
            uniform_w=uniform_w,
            blocks_per_row=blocks_per_row,
            dim=dim,
            start=start,
            length=length,
        )
    elif dim == 0:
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
        block_scales = weight.block_scales.narrow(0, start, length)
        scale = weight.scale.narrow(0, start, length)
        start_offset = int(offsets_cpu[start].item())
        row_offsets = (weight.row_offsets.narrow(0, start, length + 1) - start_offset).to(
            torch.int32
        )
    else:
        _, widths_cpu = _read_row_offsets_cpu(
            weight.row_offsets,
            blocks_per_row=blocks_per_row,
            bitstream_bytes=bitstream_bytes,
        )
        block_start = start // weight.block_size
        block_length = length // weight.block_size
        bitstreams = _gather_variable_row_blocks(
            weight.bitstreams,
            widths_cpu,
            blocks_per_row=blocks_per_row,
            block_start=block_start,
            block_length=block_length,
        )
        block_scales = weight.block_scales.narrow(1, block_start, block_length)
        scale = weight.scale
        row_offsets = weight.row_offsets.clone(memory_format=torch.contiguous_format)
    tensors = {
        "bitstreams": bitstreams,
        "block_scales": block_scales.clone(memory_format=torch.contiguous_format),
        "scale": scale.clone(memory_format=torch.contiguous_format),
        "row_offsets": row_offsets,
    }
    if weight.act_per_tensor_scale is not None:
        tensors["act_per_tensor_scale"] = weight.act_per_tensor_scale.clone(
            memory_format=torch.contiguous_format
        )
    if out_uniform_w is None:
        metadata.pop("_uniform_bytes_per_block", None)
    else:
        metadata["_uniform_bytes_per_block"] = out_uniform_w
    return type(weight).__tensor_unflatten__(tensors, metadata, None, None)


def _cat_or_clone(tensors: Sequence[torch.Tensor]) -> torch.Tensor:
    if len(tensors) == 1:
        return tensors[0].clone(memory_format=torch.contiguous_format)
    return torch.cat(list(tensors), dim=0)


def _fetch_offsets_cpu(
    weights: Sequence[_TrellisWeightLike],
    device: torch.device,
) -> list[torch.Tensor]:
    if device.type == "cpu" or len(weights) <= 1:
        return [w.row_offsets.detach().to(device="cpu", dtype=torch.int64) for w in weights]
    lengths = [int(w.row_offsets.shape[0]) for w in weights]
    batched = (
        torch.cat([w.row_offsets for w in weights], dim=0)
        .detach()
        .to(device="cpu", dtype=torch.int64)
    )
    return list(batched.split(lengths))


def _merge_varrow_entries(
    entries: Sequence[tuple[torch.Tensor, int, int]],
    *,
    total_rows: int,
    blocks_per_row: int,
) -> tuple[torch.Tensor, list[int], int]:
    """Merge per-weight ``(rel_row_ends, width_span, byte_len)`` into concatenated offsets."""
    out_offsets = torch.empty((total_rows + 1,), dtype=torch.int32)
    out_offsets[0] = 0
    byte_lens: list[int] = []
    running_offset = 0
    row_cursor = 0
    for rel_ends, span, byte_len in entries:
        if running_offset + span > _INT32_MAX:
            raise ValueError("ConvRot Trellis concatenated row_offsets exceed int32 range")
        rows = int(rel_ends.numel())
        if rows > 0:
            out_offsets[row_cursor + 1 : row_cursor + rows + 1] = rel_ends + running_offset
        byte_lens.append(byte_len)
        row_cursor += rows
        running_offset += span
    total_bytes = running_offset * blocks_per_row
    if total_bytes % 4 != 0:
        raise ValueError(
            f"ConvRot Trellis bitstreams byte length must be a multiple of 4, got {total_bytes}"
        )
    return out_offsets, byte_lens, total_bytes


def _shared_uniform_width(weights: Sequence[_TrellisWeightLike]) -> int | None:
    first_w = weights[0]._uniform_bytes_per_block
    if first_w is not None and all(w._uniform_bytes_per_block == first_w for w in weights[1:]):
        return first_w
    return None


def concat_trellis_rows[T: _TrellisWeightLike](
    cls: type[T],
    weights: Sequence[T],
) -> T:
    """Concatenate compatible 2-D untransposed ConvRot Trellis weights along ``dim=0``."""
    if torch.compiler.is_compiling():
        raise NotImplementedError(
            "ConvRotTrellisTensor cat is not supported inside torch.compile; "
            "concatenate weights outside compiled regions"
        )

    first = weights[0]
    device = first.device
    _, metadata = first.__tensor_flatten__()
    shared_uniform_w = _shared_uniform_width(weights)
    act_scale = merge_act_per_tensor_scales(
        [w.act_per_tensor_scale for w in weights], prefix=cls.__name__
    )
    total_rows = sum(int(w.shape[0]) for w in weights)

    is_unmaterialized = (
        device.type == "meta"
        or detect_fake_mode() is not None
        or any(isinstance(w.bitstreams, FakeTensor) for w in weights)
    )
    if shared_uniform_w is not None:
        if total_rows * shared_uniform_w > _INT32_MAX:
            raise ValueError("ConvRot Trellis concatenated row_offsets exceed int32 range")
        bitstreams = _cat_or_clone([w.bitstreams for w in weights])
        row_offsets = _materialize_uniform_row_offsets(
            total_rows, shared_uniform_w, like=bitstreams
        )
    elif is_unmaterialized:
        bitstreams = _cat_or_clone([w.bitstreams for w in weights])
        row_offsets = first.row_offsets.new_empty((total_rows + 1,))
    else:
        blocks_per_row = int(first.block_scales.shape[1])
        var_weights = [w for w in weights if w._uniform_bytes_per_block is None]
        var_offsets_iter = iter(_fetch_offsets_cpu(var_weights, device))
        entries: list[tuple[torch.Tensor, int, int]] = []
        for weight in weights:
            if weight._uniform_bytes_per_block is not None:
                entries.append(_uniform_varrow_entry(weight, blocks_per_row=blocks_per_row))
                continue
            offsets_cpu = next(var_offsets_iter)
            validate_row_offsets_values(
                offsets_cpu,
                block_size=None,
                blocks_per_row=blocks_per_row,
                bitstream_bytes=int(weight.bitstreams.numel()),
            )
            base = int(offsets_cpu[0].item())
            span = int(offsets_cpu[-1].item()) - base
            entries.append(((offsets_cpu[1:] - base).to(torch.int32), span, span * blocks_per_row))
        out_offsets, byte_lens, _ = _merge_varrow_entries(
            entries, total_rows=total_rows, blocks_per_row=blocks_per_row
        )
        bitstreams = _cat_or_clone(
            [w.bitstreams.narrow(0, 0, nb) for w, nb in zip(weights, byte_lens, strict=True)]
        )
        row_offsets = out_offsets.to(device=device)

    tensors: dict[str, torch.Tensor] = {
        "bitstreams": bitstreams,
        "block_scales": _cat_or_clone([w.block_scales for w in weights]),
        "scale": _cat_or_clone([w.scale for w in weights]),
        "row_offsets": row_offsets,
    }
    if act_scale is not None:
        tensors["act_per_tensor_scale"] = act_scale
    metadata.pop("_uniform_bytes_per_block", None)
    if shared_uniform_w is not None:
        metadata["_uniform_bytes_per_block"] = shared_uniform_w
    return cls.__tensor_unflatten__(tensors, metadata, None, None)


def _uniform_varrow_entry(
    weight: _TrellisWeightLike,
    *,
    blocks_per_row: int,
) -> tuple[torch.Tensor, int, int]:
    """Promote a uniform Trellis input to a relative variable-row entry."""
    rows = int(weight.shape[0])
    w_bpb = weight._uniform_bytes_per_block
    assert w_bpb is not None
    eff_w = stored_bytes_bounds(weight.block_size)[0] if w_bpb == 0 and rows > 0 else w_bpb
    if rows * eff_w > _INT32_MAX:
        raise ValueError("ConvRot Trellis concatenated row_offsets exceed int32 range")
    rel_ends = torch.arange(1, rows + 1, dtype=torch.int32) * eff_w
    return rel_ends, rows * eff_w, rows * w_bpb * blocks_per_row


def _plan_varrow_concat_entry(
    weight: _TrellisWeightLike,
    cs: Mapping[str, torch.Tensor] | None,
    *,
    blocks_per_row: int,
) -> tuple[torch.Tensor, int, int]:
    """Return ``(relative_row_ends, width_span, bitstream_byte_len)`` for one cat_plan input."""
    rows = int(weight.shape[0])
    if weight._uniform_bytes_per_block is not None:
        validate_cpu_slot_mapping(
            cast(QuantizedWeight, weight), {} if cs is None else cs, operation="cat_plan"
        )
        return _uniform_varrow_entry(weight, blocks_per_row=blocks_per_row)

    if (
        cs is None
        and weight.row_offsets.device.type == "cpu"
        and not isinstance(weight.row_offsets, FakeTensor)
    ):
        cs = {"row_offsets": weight.row_offsets}
    resolved_cs = validate_cpu_slot_mapping(
        cast(QuantizedWeight, weight),
        {} if cs is None else cs,
        expected_names=("row_offsets",),
        operation="cat_plan",
    )
    offsets_cpu = validate_cpu_row_offsets(
        resolved_cs["row_offsets"],
        rows=rows,
        block_size=weight.block_size,
        blocks_per_row=blocks_per_row,
        bitstream_bytes=int(weight.bitstreams.numel()),
        operation="cat_plan",
    )
    base = int(offsets_cpu[0].item())
    span = int(offsets_cpu[-1].item()) - base
    return (offsets_cpu[1:] - base).to(torch.int32), span, span * blocks_per_row


def plan_concat_trellis_rows[T: _TrellisWeightLike](
    cls: type[T],
    weights: Sequence[T],
    *,
    cpu_slots: Sequence[Mapping[str, torch.Tensor] | None] | None,
) -> StoragePlan:
    """Compute a zero-payload-I/O :class:`StoragePlan` concatenating 2-D Trellis rows."""
    first = weights[0]
    shared_uniform_w = _shared_uniform_width(weights)
    act_scale = merge_act_per_tensor_scales(
        [w.act_per_tensor_scale for w in weights], prefix=cls.__name__, clone=False
    )
    total_rows = sum(int(w.shape[0]) for w in weights)
    blocks_per_row = int(first.block_scales.shape[1])
    parts_all: tuple[tuple[int, SliceSpan], ...] = tuple((i, None) for i in range(len(weights)))

    if shared_uniform_w is not None:
        for idx, weight in enumerate(weights):
            cs = None if cpu_slots is None else cpu_slots[idx]
            validate_cpu_slot_mapping(
                cast(QuantizedWeight, weight), {} if cs is None else cs, operation="cat_plan"
            )
        if total_rows * shared_uniform_w > _INT32_MAX:
            raise ValueError("ConvRot Trellis concatenated row_offsets exceed int32 range")
        row_bytes = shared_uniform_w * blocks_per_row
        slots: dict[str, StorageSlotSpec] = {
            "bitstreams": ConcatSlotSpan(parts_all, (total_rows, row_bytes)),
            "block_scales": ConcatSlotSpan(parts_all, (total_rows, blocks_per_row)),
            "scale": ConcatSlotSpan(parts_all, (total_rows, *first.scale.shape[1:])),
        }
        if act_scale is not None:
            slots["act_per_tensor_scale"] = None
        return StoragePlan(slots=slots, metadata=first._export_metadata())

    entries = [
        _plan_varrow_concat_entry(
            weight,
            None if cpu_slots is None else cpu_slots[idx],
            blocks_per_row=blocks_per_row,
        )
        for idx, weight in enumerate(weights)
    ]
    out_offsets, byte_lens, total_bytes = _merge_varrow_entries(
        entries, total_rows=total_rows, blocks_per_row=blocks_per_row
    )
    bs_parts: tuple[tuple[int, SliceSpan], ...] = tuple(
        (idx, SlotSpan(0, (nb,))) for idx, nb in enumerate(byte_lens)
    )
    slots = {
        "bitstreams": ConcatSlotSpan(bs_parts, (total_bytes,)),
        "block_scales": ConcatSlotSpan(parts_all, (total_rows, blocks_per_row)),
        "scale": ConcatSlotSpan(parts_all, (total_rows, *first.scale.shape[1:])),
        "row_offsets": out_offsets,
    }
    if act_scale is not None:
        slots["act_per_tensor_scale"] = None
    return StoragePlan(slots=slots, metadata=first._export_metadata())


def _is_unmaterialized_weights(weights: Sequence[_TrellisWeightLike]) -> bool:
    return (
        weights[0].device.type == "meta"
        or detect_fake_mode() is not None
        or any(isinstance(w.bitstreams, FakeTensor) for w in weights)
    )


def _coalesce_slot_runs(
    slot_offsets_cpu: torch.Tensor,
    slot_byte_lens: torch.Tensor,
    running_bytes: int,
) -> tuple[list[tuple[int, int]], list[int], int]:
    """Coalesce contiguous per-slot byte ranges and assign packed output slot offsets."""
    runs: list[tuple[int, int]] = []
    out_slot_offsets: list[int] = []
    for src_off, nbytes in zip(slot_offsets_cpu.tolist(), slot_byte_lens.tolist(), strict=True):
        out_slot_offsets.append(running_bytes)
        if nbytes <= 0:
            continue
        if runs and runs[-1][0] + runs[-1][1] == src_off:
            prev_off, prev_len = runs[-1]
            runs[-1] = (prev_off, prev_len + nbytes)
        else:
            runs.append((src_off, nbytes))
        running_bytes += nbytes
    return runs, out_slot_offsets, running_bytes


def _uniform_stacked_entry(
    weight: _TrellisWeightLike,
    *,
    num_slots: int,
    rows: int,
    blocks_per_row: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build ``(row_offsets_2d, src_slot_offsets, slot_byte_lens)`` for a uniform input."""
    w_bpb = weight._uniform_bytes_per_block
    assert w_bpb is not None
    eff_w = stored_bytes_bounds(weight.block_size)[0] if w_bpb == 0 and rows > 0 else w_bpb
    cpu_anchor = torch.empty(0, device="cpu")
    ro_2d = _materialize_uniform_row_offsets(rows, eff_w, like=cpu_anchor, num_slots=num_slots)
    slot_bytes = rows * w_bpb * blocks_per_row
    src_so = _materialize_uniform_slot_offsets(num_slots, slot_bytes, like=cpu_anchor)
    byte_lens = torch.full((num_slots,), slot_bytes, dtype=torch.int64)
    return ro_2d, src_so, byte_lens


def _varrow_2d_stacked_entry(
    offsets_cpu: torch.Tensor,
    *,
    blocks_per_row: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Rebase validated 2-D variable-row offsets into a 1-slot 3-D entry."""
    base = int(offsets_cpu[0].item())
    span = int(offsets_cpu[-1].item()) - base
    ro_2d = (offsets_cpu - base).to(torch.int32).unsqueeze(0)
    src_so = torch.zeros((1,), dtype=torch.int64)
    byte_lens = torch.tensor([span * blocks_per_row], dtype=torch.int64)
    return ro_2d, src_so, byte_lens


def _merge_stacked_varrow_entries(
    entries: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    *,
    rows: int,
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor, list[tuple[int, int, int]], int]:
    """Merge per-weight stacked variable-row entries into packed offsets and bitstream runs."""
    row_offset_parts: list[torch.Tensor] = []
    out_slot_offsets: list[int] = []
    bs_runs: list[tuple[int, int, int]] = []
    running_bytes = 0
    for idx, (ro_2d, src_so, byte_lens) in enumerate(entries):
        row_offset_parts.append(ro_2d)
        runs, so_part, running_bytes = _coalesce_slot_runs(src_so, byte_lens, running_bytes)
        out_slot_offsets.extend(so_part)
        for off, length in runs:
            bs_runs.append((idx, off, length))
    slot_align = 8 if block_size == 256 else 4
    if running_bytes % 4 != 0 or any(off % slot_align != 0 for off in out_slot_offsets):
        raise ValueError(
            f"ConvRot Trellis 3-D bitstreams alignment violated for block size {block_size}"
        )
    merged_ro = (
        torch.cat(row_offset_parts, dim=0)
        if row_offset_parts
        else torch.empty((0, rows + 1), dtype=torch.int32)
    )
    merged_so = torch.tensor(out_slot_offsets, dtype=torch.int64)
    return merged_ro, merged_so, bs_runs, running_bytes


def _fetch_stacked_offsets_cpu(
    weights: Sequence[_TrellisWeightLike],
    device: torch.device,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    if device.type == "cpu" or len(weights) <= 1:
        ro_list = [w.row_offsets.detach().to(device="cpu", dtype=torch.int32) for w in weights]
        so_list = [
            cast(torch.Tensor, w.slot_offsets).detach().to(device="cpu", dtype=torch.int64)
            for w in weights
        ]
        return ro_list, so_list
    ro_lens = [int(w.row_offsets.shape[0]) for w in weights]
    so_lens = [int(cast(torch.Tensor, w.slot_offsets).shape[0]) for w in weights]
    ro_batched = (
        torch.cat([w.row_offsets.contiguous() for w in weights], dim=0)
        .detach()
        .to(device="cpu", dtype=torch.int32)
    )
    so_batched = (
        torch.cat([cast(torch.Tensor, w.slot_offsets) for w in weights], dim=0)
        .detach()
        .to(device="cpu", dtype=torch.int64)
    )
    return list(ro_batched.split(ro_lens)), list(so_batched.split(so_lens))


def _unflatten_stacked_trellis[T: _TrellisWeightLike](
    cls: type[T],
    first: T,
    *,
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_offsets: torch.Tensor,
    slot_offsets: torch.Tensor,
    shared_uniform_w: int | None,
) -> T:
    _, metadata = first.__tensor_flatten__()
    metadata.pop("_uniform_bytes_per_block", None)
    if shared_uniform_w is not None:
        metadata["_uniform_bytes_per_block"] = shared_uniform_w
    tensors: dict[str, torch.Tensor] = {
        "bitstreams": bitstreams,
        "block_scales": block_scales,
        "scale": scale,
        "row_offsets": row_offsets,
        "slot_offsets": slot_offsets,
    }
    return cls.__tensor_unflatten__(tensors, metadata, None, None)


def _export_uniform_flat_bitstreams(weight: _TrellisWeightLike) -> torch.Tensor:
    return weight._export_storage_tensors()["bitstreams"].contiguous().reshape(-1)


def concat_trellis_slots[T: _TrellisWeightLike](
    cls: type[T],
    weights: Sequence[T],
) -> T:
    """Concatenate compatible 3-D ConvRot Trellis weights along ``dim=0``."""
    if torch.compiler.is_compiling():
        raise NotImplementedError(
            "ConvRotTrellisTensor cat is not supported inside torch.compile; "
            "concatenate weights outside compiled regions"
        )

    first = weights[0]
    device = first.device
    shared_uniform_w = _shared_uniform_width(weights)
    total_slots = sum(int(w.shape[0]) for w in weights)
    rows = int(first.shape[1])
    blocks_per_row = int(first.block_scales.shape[2])

    if shared_uniform_w is not None:
        row_bytes = shared_uniform_w * blocks_per_row
        bitstreams = _cat_or_clone([_export_uniform_flat_bitstreams(w) for w in weights])
        row_offsets = _materialize_uniform_row_offsets(
            rows, shared_uniform_w, like=bitstreams, num_slots=total_slots
        )
        slot_offsets = _materialize_uniform_slot_offsets(
            total_slots, rows * row_bytes, like=bitstreams
        )
    elif _is_unmaterialized_weights(weights):
        bs_parts = [
            _export_uniform_flat_bitstreams(w)
            if w._uniform_bytes_per_block is not None
            else w.bitstreams
            for w in weights
        ]
        bitstreams = _cat_or_clone(bs_parts)
        row_offsets = first.row_offsets.new_empty((total_slots, rows + 1))
        slot_offsets = first.bitstreams.new_empty((total_slots,), dtype=torch.int64)
    else:
        var_weights = [w for w in weights if w._uniform_bytes_per_block is None]
        var_ro_list, var_so_list = _fetch_stacked_offsets_cpu(var_weights, device)
        var_iter = iter(zip(var_ro_list, var_so_list, strict=True))
        entries: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        src_bitstreams: list[torch.Tensor] = []
        for weight in weights:
            num_slots = int(weight.shape[0])
            if weight._uniform_bytes_per_block is not None:
                entries.append(
                    _uniform_stacked_entry(
                        weight, num_slots=num_slots, rows=rows, blocks_per_row=blocks_per_row
                    )
                )
                src_bitstreams.append(_export_uniform_flat_bitstreams(weight))
                continue
            ro_cpu_i32, so_cpu = next(var_iter)
            offsets_cpu, slot_offsets_cpu = validate_stacked_cpu_slots(
                ro_cpu_i32,
                so_cpu,
                weight_slot_offsets=None,
                num_slots=num_slots,
                rows=rows,
                blocks_per_row=blocks_per_row,
                block_size=weight.block_size,
                bitstream_bytes=int(weight.bitstreams.numel()),
                operation="cat",
            )
            assert slot_offsets_cpu is not None
            entries.append(
                (offsets_cpu.to(torch.int32), slot_offsets_cpu, offsets_cpu[:, -1] * blocks_per_row)
            )
            src_bitstreams.append(weight.bitstreams)
        merged_ro, merged_so, bs_runs, _ = _merge_stacked_varrow_entries(
            entries, rows=rows, block_size=first.block_size
        )
        bs_pieces = [src_bitstreams[idx].narrow(0, off, length) for idx, off, length in bs_runs]
        bitstreams = _cat_or_clone(bs_pieces) if bs_pieces else first.bitstreams.new_empty((0,))
        row_offsets = merged_ro.to(device=device)
        slot_offsets = merged_so.to(device=device)

    return _unflatten_stacked_trellis(
        cls,
        first,
        bitstreams=bitstreams,
        block_scales=_cat_or_clone([w.block_scales for w in weights]),
        scale=_cat_or_clone([w.scale for w in weights]),
        row_offsets=row_offsets,
        slot_offsets=slot_offsets,
        shared_uniform_w=shared_uniform_w,
    )


def stack_trellis_slots[T: _TrellisWeightLike](
    cls: type[T],
    weights: Sequence[T],
) -> T:
    """Stack compatible 2-D untransposed ConvRot Trellis weights into 3-D along ``dim=0``."""
    if torch.compiler.is_compiling():
        raise NotImplementedError(
            "ConvRotTrellisTensor stack is not supported inside torch.compile; "
            "stack weights outside compiled regions"
        )
    if any(w.act_per_tensor_scale is not None for w in weights):
        raise ValueError("ConvRot Trellis 3-D weights do not support act_per_tensor_scale")

    first = weights[0]
    device = first.device
    shared_uniform_w = _shared_uniform_width(weights)
    num_slots = len(weights)
    rows = int(first.shape[0])
    blocks_per_row = int(first.block_scales.shape[1])

    if shared_uniform_w is not None:
        row_bytes = shared_uniform_w * blocks_per_row
        bitstreams = _cat_or_clone([w.bitstreams for w in weights])
        row_offsets = _materialize_uniform_row_offsets(
            rows, shared_uniform_w, like=bitstreams, num_slots=num_slots
        )
        slot_offsets = _materialize_uniform_slot_offsets(
            num_slots, rows * row_bytes, like=bitstreams
        )
    elif _is_unmaterialized_weights(weights):
        bitstreams = _cat_or_clone([w.bitstreams for w in weights])
        row_offsets = first.row_offsets.new_empty((num_slots, rows + 1))
        slot_offsets = first.bitstreams.new_empty((num_slots,), dtype=torch.int64)
    else:
        var_weights = [w for w in weights if w._uniform_bytes_per_block is None]
        var_offsets_iter = iter(_fetch_offsets_cpu(var_weights, device))
        entries: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for weight in weights:
            if weight._uniform_bytes_per_block is not None:
                entries.append(
                    _uniform_stacked_entry(
                        weight, num_slots=1, rows=rows, blocks_per_row=blocks_per_row
                    )
                )
                continue
            offsets_cpu = next(var_offsets_iter)
            validate_row_offsets_values(
                offsets_cpu,
                block_size=weight.block_size,
                blocks_per_row=blocks_per_row,
                bitstream_bytes=int(weight.bitstreams.numel()),
            )
            entries.append(_varrow_2d_stacked_entry(offsets_cpu, blocks_per_row=blocks_per_row))
        merged_ro, merged_so, bs_runs, _ = _merge_stacked_varrow_entries(
            entries, rows=rows, block_size=first.block_size
        )
        bs_pieces = [weights[idx].bitstreams.narrow(0, off, length) for idx, off, length in bs_runs]
        bitstreams = _cat_or_clone(bs_pieces) if bs_pieces else first.bitstreams.new_empty((0,))
        row_offsets = merged_ro.to(device=device)
        slot_offsets = merged_so.to(device=device)

    return _unflatten_stacked_trellis(
        cls,
        first,
        bitstreams=bitstreams,
        block_scales=torch.stack([w.block_scales for w in weights], dim=0),
        scale=torch.stack([w.scale for w in weights], dim=0),
        row_offsets=row_offsets,
        slot_offsets=slot_offsets,
        shared_uniform_w=shared_uniform_w,
    )


def _plan_varrow_3d_entry(
    weight: _TrellisWeightLike,
    cs: Mapping[str, torch.Tensor] | None,
    *,
    rows: int,
    blocks_per_row: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    num_slots = int(weight.shape[0])
    if weight._uniform_bytes_per_block is not None:
        validate_cpu_slot_mapping(
            cast(QuantizedWeight, weight), {} if cs is None else cs, operation="cat_plan"
        )
        return _uniform_stacked_entry(
            weight, num_slots=num_slots, rows=rows, blocks_per_row=blocks_per_row
        )
    if (
        cs is None
        and weight.row_offsets.device.type == "cpu"
        and not isinstance(weight.row_offsets, FakeTensor)
        and weight.slot_offsets is not None
        and weight.slot_offsets.device.type == "cpu"
        and not isinstance(weight.slot_offsets, FakeTensor)
    ):
        cs = {"row_offsets": weight.row_offsets, "slot_offsets": weight.slot_offsets}
    resolved_cs = validate_cpu_slot_mapping(
        cast(QuantizedWeight, weight),
        {} if cs is None else cs,
        expected_names=("row_offsets", "slot_offsets"),
        operation="cat_plan",
    )
    offsets_cpu, slot_offsets_cpu = validate_stacked_cpu_slots(
        resolved_cs["row_offsets"],
        resolved_cs["slot_offsets"],
        weight_slot_offsets=weight.slot_offsets,
        num_slots=num_slots,
        rows=rows,
        blocks_per_row=blocks_per_row,
        block_size=weight.block_size,
        bitstream_bytes=int(weight.bitstreams.numel()),
        operation="cat_plan",
    )
    assert slot_offsets_cpu is not None
    return offsets_cpu.to(torch.int32), slot_offsets_cpu, offsets_cpu[:, -1] * blocks_per_row


def _plan_varrow_stack_entry(
    weight: _TrellisWeightLike,
    cs: Mapping[str, torch.Tensor] | None,
    *,
    rows: int,
    blocks_per_row: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if weight._uniform_bytes_per_block is not None:
        validate_cpu_slot_mapping(
            cast(QuantizedWeight, weight), {} if cs is None else cs, operation="stack_plan"
        )
        return _uniform_stacked_entry(weight, num_slots=1, rows=rows, blocks_per_row=blocks_per_row)
    if (
        cs is None
        and weight.row_offsets.device.type == "cpu"
        and not isinstance(weight.row_offsets, FakeTensor)
    ):
        cs = {"row_offsets": weight.row_offsets}
    resolved_cs = validate_cpu_slot_mapping(
        cast(QuantizedWeight, weight),
        {} if cs is None else cs,
        expected_names=("row_offsets",),
        operation="stack_plan",
    )
    offsets_cpu = validate_cpu_row_offsets(
        resolved_cs["row_offsets"],
        rows=rows,
        block_size=weight.block_size,
        blocks_per_row=blocks_per_row,
        bitstream_bytes=int(weight.bitstreams.numel()),
        operation="stack_plan",
    )
    return _varrow_2d_stacked_entry(offsets_cpu, blocks_per_row=blocks_per_row)


def _build_varrow_3d_bitstream_spec(
    bs_runs: Sequence[tuple[int, int, int]],
    total_bytes: int,
) -> ConcatSlotSpan:
    bs_parts: tuple[tuple[int, SliceSpan], ...] = (
        tuple((idx, SlotSpan(off, (length,))) for idx, off, length in bs_runs)
        if bs_runs
        else ((0, SlotSpan(0, (0,))),)
    )
    return ConcatSlotSpan(bs_parts, (total_bytes,))


def plan_concat_trellis_slots[T: _TrellisWeightLike](
    cls: type[T],
    weights: Sequence[T],
    *,
    cpu_slots: Sequence[Mapping[str, torch.Tensor] | None] | None,
) -> StoragePlan:
    """Compute a zero-payload-I/O :class:`StoragePlan` concatenating 3-D Trellis slots."""
    del cls
    first = weights[0]
    shared_uniform_w = _shared_uniform_width(weights)
    total_slots = sum(int(w.shape[0]) for w in weights)
    rows = int(first.shape[1])
    blocks_per_row = int(first.block_scales.shape[2])
    parts_all: tuple[tuple[int, SliceSpan], ...] = tuple((i, None) for i in range(len(weights)))

    if shared_uniform_w is not None:
        for idx, weight in enumerate(weights):
            cs = None if cpu_slots is None else cpu_slots[idx]
            validate_cpu_slot_mapping(
                cast(QuantizedWeight, weight), {} if cs is None else cs, operation="cat_plan"
            )
        row_bytes = shared_uniform_w * blocks_per_row
        slots: dict[str, StorageSlotSpec] = {
            "bitstreams": ConcatSlotSpan(parts_all, (total_slots, rows, row_bytes)),
            "block_scales": ConcatSlotSpan(parts_all, (total_slots, rows, blocks_per_row)),
            "scale": ConcatSlotSpan(parts_all, (total_slots, rows, 1)),
        }
        return StoragePlan(slots=slots, metadata=first._export_metadata())

    entries = [
        _plan_varrow_3d_entry(
            weight,
            None if cpu_slots is None else cpu_slots[idx],
            rows=rows,
            blocks_per_row=blocks_per_row,
        )
        for idx, weight in enumerate(weights)
    ]
    merged_ro, merged_so, bs_runs, total_bytes = _merge_stacked_varrow_entries(
        entries, rows=rows, block_size=first.block_size
    )
    slots = {
        "bitstreams": _build_varrow_3d_bitstream_spec(bs_runs, total_bytes),
        "block_scales": ConcatSlotSpan(parts_all, (total_slots, rows, blocks_per_row)),
        "scale": ConcatSlotSpan(parts_all, (total_slots, rows, 1)),
        "row_offsets": merged_ro,
        "slot_offsets": merged_so,
    }
    return StoragePlan(slots=slots, metadata=first._export_metadata())


def plan_stack_trellis_slots[T: _TrellisWeightLike](
    cls: type[T],
    weights: Sequence[T],
    *,
    cpu_slots: Sequence[Mapping[str, torch.Tensor] | None] | None,
) -> StoragePlan:
    """Compute a zero-payload-I/O :class:`StoragePlan` stacking 2-D Trellis weights into 3-D."""
    del cls
    if any(w.act_per_tensor_scale is not None for w in weights):
        raise ValueError("ConvRot Trellis 3-D weights do not support act_per_tensor_scale")

    first = weights[0]
    shared_uniform_w = _shared_uniform_width(weights)
    num_slots = len(weights)
    rows = int(first.shape[0])
    blocks_per_row = int(first.block_scales.shape[1])
    bs_scale_parts: tuple[tuple[int, SliceSpan], ...] = tuple(
        (i, SlotSpan(0, (1, rows, blocks_per_row))) for i in range(num_slots)
    )
    scale_parts: tuple[tuple[int, SliceSpan], ...] = tuple(
        (i, SlotSpan(0, (1, rows, 1))) for i in range(num_slots)
    )

    if shared_uniform_w is not None:
        for idx, weight in enumerate(weights):
            cs = None if cpu_slots is None else cpu_slots[idx]
            validate_cpu_slot_mapping(
                cast(QuantizedWeight, weight), {} if cs is None else cs, operation="stack_plan"
            )
        row_bytes = shared_uniform_w * blocks_per_row
        bit_parts: tuple[tuple[int, SliceSpan], ...] = tuple(
            (i, SlotSpan(0, (1, rows, row_bytes))) for i in range(num_slots)
        )
        slots: dict[str, StorageSlotSpec] = {
            "bitstreams": ConcatSlotSpan(bit_parts, (num_slots, rows, row_bytes)),
            "block_scales": ConcatSlotSpan(bs_scale_parts, (num_slots, rows, blocks_per_row)),
            "scale": ConcatSlotSpan(scale_parts, (num_slots, rows, 1)),
        }
        return StoragePlan(slots=slots, metadata=first._export_metadata())

    entries = [
        _plan_varrow_stack_entry(
            weight,
            None if cpu_slots is None else cpu_slots[idx],
            rows=rows,
            blocks_per_row=blocks_per_row,
        )
        for idx, weight in enumerate(weights)
    ]
    merged_ro, merged_so, bs_runs, total_bytes = _merge_stacked_varrow_entries(
        entries, rows=rows, block_size=first.block_size
    )
    slots = {
        "bitstreams": _build_varrow_3d_bitstream_spec(bs_runs, total_bytes),
        "block_scales": ConcatSlotSpan(bs_scale_parts, (num_slots, rows, blocks_per_row)),
        "scale": ConcatSlotSpan(scale_parts, (num_slots, rows, 1)),
        "row_offsets": merged_ro,
        "slot_offsets": merged_so,
    }
    return StoragePlan(slots=slots, metadata=first._export_metadata())


__all__ = [
    "concat_trellis_rows",
    "concat_trellis_slots",
    "plan_concat_trellis_rows",
    "plan_concat_trellis_slots",
    "plan_stack_trellis_slots",
    "shard_trellis_weight",
    "stack_trellis_slots",
]
