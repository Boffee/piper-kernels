"""Structural copy operations (sharding and row concatenation) for ConvRot Trellis weights."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

import torch
from torch._guards import detect_fake_mode
from torch._subclasses.fake_tensor import FakeTensor

from piper_kernels.weights._dispatch import merge_act_per_tensor_scales

if TYPE_CHECKING:
    from .tensor import ConvRotTrellisTensor

_GPU_GATHER_CHUNK_BYTES = 2 * 1024 * 1024
_INT32_MAX = (1 << 31) - 1


def _validate_trellis_row_offsets(
    row_offsets: torch.Tensor,
    *,
    start: int | None = None,
    length: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    from .tensor import validate_row_offsets_values  # noqa: PLC0415

    if not isinstance(row_offsets, torch.Tensor):
        raise TypeError(
            f"ConvRot Trellis row_offsets must be a torch.Tensor, got {type(row_offsets).__name__}"
        )
    if row_offsets.layout is not torch.strided:
        raise ValueError("ConvRot Trellis row_offsets must use strided layout")
    if (
        row_offsets.ndim != 1
        or row_offsets.dtype is not torch.int32
        or int(row_offsets.shape[0]) < 1
    ):
        raise ValueError(
            "ConvRot Trellis row_offsets must be a non-empty 1-D int32 tensor, "
            f"got {row_offsets.dtype} {tuple(row_offsets.shape)}"
        )
    num_rows = int(row_offsets.shape[0]) - 1
    if (
        start is not None
        and length is not None
        and (start < 0 or length <= 0 or start + length > num_rows)
    ):
        raise ValueError("row shard must be a nonempty partition within row_offsets")
    if row_offsets.device.type == "meta" or isinstance(row_offsets, FakeTensor):
        raise NotImplementedError(
            "ConvRot Trellis variable-row byte ranges require materialized row_offsets"
        )
    source_offsets = (
        row_offsets[: start + length + 1]
        if start is not None and length is not None
        else row_offsets
    )
    offsets_cpu = source_offsets.detach().to(device="cpu", dtype=torch.int64)
    widths_cpu = validate_row_offsets_values(offsets_cpu, block_size=None)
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


def shard_trellis_weight(
    weight: ConvRotTrellisTensor,
    dim: int,
    start: int,
    length: int,
) -> ConvRotTrellisTensor:
    """Copy one aligned row or input-channel partition of a 2-D ConvRot Trellis weight."""
    from .tensor import row_slice_byte_range, validate_storage  # noqa: PLC0415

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
    block_start = start // weight.block_size
    block_length = length // weight.block_size
    blocks_per_row = int(weight.block_scales.shape[1])
    if dim == 0:
        offsets_cpu, _ = _validate_trellis_row_offsets(
            weight.row_offsets,
            start=start,
            length=length,
        )
        byte_offset, byte_length = row_slice_byte_range(
            offsets_cpu,
            blocks_per_row=blocks_per_row,
            start=start,
            length=length,
        )
        required_end = byte_offset + byte_length
        if required_end > weight.bitstreams.numel():
            raise ValueError(
                "ConvRot Trellis variable-row bitstreams is shorter than row_offsets requires: "
                f"need {required_end} bytes, got {weight.bitstreams.numel()}"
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
        offsets_cpu, widths_cpu = _validate_trellis_row_offsets(weight.row_offsets)
        total_required = int((offsets_cpu[-1] - offsets_cpu[0]).item()) * blocks_per_row
        if total_required > weight.bitstreams.numel():
            raise ValueError(
                "ConvRot Trellis variable-row bitstreams is shorter than row_offsets requires: "
                f"need {total_required} bytes, got {weight.bitstreams.numel()}"
            )
        bitstreams = _gather_variable_row_blocks(
            weight.bitstreams,
            widths_cpu,
            blocks_per_row=blocks_per_row,
            block_start=block_start,
            block_length=block_length,
        )
        block_scales = weight.block_scales.narrow(1, block_start, block_length)
        scale = weight.scale
        row_offsets = weight.row_offsets
    tensors = {
        "bitstreams": bitstreams,
        "block_scales": block_scales.clone(memory_format=torch.contiguous_format),
        "scale": scale.clone(memory_format=torch.contiguous_format),
        "row_offsets": row_offsets.clone(memory_format=torch.contiguous_format),
    }
    if weight.act_per_tensor_scale is not None:
        tensors["act_per_tensor_scale"] = weight.act_per_tensor_scale.clone(
            memory_format=torch.contiguous_format
        )
    return cast(
        "ConvRotTrellisTensor",
        type(weight).__tensor_unflatten__(tensors, metadata, None, None),
    )


def _cat_or_clone(tensors: Sequence[torch.Tensor]) -> torch.Tensor:
    if len(tensors) == 1:
        return tensors[0].clone(memory_format=torch.contiguous_format)
    return torch.cat(list(tensors), dim=0)


def concat_trellis_rows(
    cls: type[ConvRotTrellisTensor],
    weights: Sequence[ConvRotTrellisTensor],
) -> ConvRotTrellisTensor:
    """Concatenate compatible 2-D untransposed ConvRot Trellis weights along ``dim=0``."""
    from .tensor import validate_bitstream_alignment, validate_row_offsets_values  # noqa: PLC0415

    if torch.compiler.is_compiling():
        raise NotImplementedError(
            "ConvRotTrellisTensor cat is not supported inside torch.compile; "
            "concatenate weights outside compiled regions"
        )

    first = weights[0]
    device = first.device
    _, metadata = first.__tensor_flatten__()
    act_scale = merge_act_per_tensor_scales(weights)

    is_unmaterialized = (
        device.type == "meta"
        or detect_fake_mode() is not None
        or any(isinstance(w.bitstreams, FakeTensor) for w in weights)
    )
    if is_unmaterialized:
        total_rows = sum(int(w.shape[0]) for w in weights)
        bitstreams = _cat_or_clone([w.bitstreams for w in weights])
        block_scales = _cat_or_clone([w.block_scales for w in weights])
        scale = _cat_or_clone([w.scale for w in weights])
        row_offsets = first.row_offsets.new_empty((total_rows + 1,))
    else:
        blocks_per_row = int(first.block_scales.shape[1])
        offsets_parts: list[torch.Tensor] = []
        bitstream_parts: list[torch.Tensor] = []
        running_offset = 0
        for idx, weight in enumerate(weights):
            offsets_cpu = weight.row_offsets.detach().to(device="cpu", dtype=torch.int64)
            validate_row_offsets_values(
                offsets_cpu,
                block_size=None,
                blocks_per_row=blocks_per_row,
                bitstream_bytes=int(weight.bitstreams.numel()),
            )
            base = int(offsets_cpu[0].item())
            span_offsets = int(offsets_cpu[-1].item()) - base
            if running_offset + span_offsets > _INT32_MAX:
                raise ValueError("ConvRot Trellis concatenated row_offsets exceed int32 range")
            active_bytes = span_offsets * blocks_per_row
            rebased = (offsets_cpu - base + running_offset).to(torch.int32)
            offsets_parts.append(rebased if idx == 0 else rebased[1:])
            bitstream_parts.append(weight.bitstreams.narrow(0, 0, active_bytes))
            running_offset += span_offsets
        bitstreams = _cat_or_clone(bitstream_parts)
        validate_bitstream_alignment(bitstreams, prefix="ConvRot Trellis")
        block_scales = _cat_or_clone([w.block_scales for w in weights])
        scale = _cat_or_clone([w.scale for w in weights])
        row_offsets = _cat_or_clone(offsets_parts).to(device=device)

    tensors: dict[str, torch.Tensor] = {
        "bitstreams": bitstreams,
        "block_scales": block_scales,
        "scale": scale,
        "row_offsets": row_offsets,
    }
    if act_scale is not None:
        tensors["act_per_tensor_scale"] = act_scale
    return cast(
        "ConvRotTrellisTensor",
        cls.__tensor_unflatten__(tensors, metadata, None, None),
    )


__all__ = ["concat_trellis_rows", "shard_trellis_weight"]
