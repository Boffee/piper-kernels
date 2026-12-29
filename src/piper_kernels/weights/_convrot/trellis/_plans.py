"""Zero-I/O storage planning, CPU-slot validation, layout alignment, and merge math for Trellis."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch

from piper_kernels._validation import is_fake_tensor
from piper_kernels.weights._convrot.validation import merge_act_per_tensor_scales
from piper_kernels.weights._storage import (
    ConcatSlotSpan,
    GatherSlotSpan,
    SliceSpan,
    SlotSpan,
    StoragePlan,
    StorageSlotSpec,
    fixed_slot_slice_plans,
    merge_slot_spec,
    require_untransposed,
    strided_2d_slot_span,
    validate_col_slice_bounds,
    validate_cpu_slot_mapping,
    validate_empty_cpu_slots,
    validate_row_slice_bounds,
)
from piper_kernels.weights.trellis._layout import (
    stored_bytes_bounds,
    trellis_slot_align,
    uniform_3d_span_bytes,
    validate_uniform_3d_slot_stride,
)

from .validation import (
    TrellisWeightLike,
    row_slice_byte_range,
    validate_cpu_row_offsets,
    validate_stacked_cpu_slots,
)

_INT32_MAX = (1 << 31) - 1


def _effective_uniform_width(uniform_w: int, rows: int, block_size: int) -> int:
    return stored_bytes_bounds(block_size)[0] if uniform_w == 0 and rows > 0 else uniform_w


def _materialize_uniform_row_offsets(
    rows: int,
    bytes_per_block: int,
    *,
    like: torch.Tensor | None = None,
    num_slots: int | None = None,
) -> torch.Tensor:
    if rows * bytes_per_block > _INT32_MAX:
        raise ValueError(
            f"ConvRot Trellis uniform row_offsets exceed int32 range ({rows} * {bytes_per_block})"
        )
    if like is not None and (like.device.type == "meta" or is_fake_tensor(like)):
        shape = (rows + 1,) if num_slots is None else (num_slots, rows + 1)
        return like.new_empty(shape, dtype=torch.int32)
    device = torch.device("cpu") if like is None else like.device
    base = (
        torch.zeros((rows + 1,), dtype=torch.int32, device=device)
        if bytes_per_block == 0
        else torch.arange(
            0, rows * bytes_per_block + 1, bytes_per_block, dtype=torch.int32, device=device
        )
    )
    return base if num_slots is None else base.unsqueeze(0).expand(num_slots, -1).contiguous()


def materialize_uniform_slot_offsets(
    num_slots: int,
    slot_stride: int,
    *,
    like: torch.Tensor | None = None,
) -> torch.Tensor:
    """Materialize uniform 3-D ``slot_offsets`` on CPU or ``like.device`` (meta/fake safe)."""
    if like is not None and (like.device.type == "meta" or is_fake_tensor(like)):
        return like.new_empty((num_slots,), dtype=torch.int64)
    device = torch.device("cpu") if like is None else like.device
    if num_slots == 0 or slot_stride == 0:
        return torch.zeros((num_slots,), dtype=torch.int64, device=device)
    return torch.arange(0, num_slots * slot_stride, slot_stride, dtype=torch.int64, device=device)


def _unpack_uniform_3d_bitstreams(
    bitstreams: torch.Tensor,
    *,
    num_slots: int,
    rows: int,
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    row_bytes = int(bitstreams.shape[2])
    slot_bytes = rows * row_bytes
    if num_slots == 0 or slot_bytes == 0:
        flat_bs = bitstreams.reshape(-1)
        return flat_bs, materialize_uniform_slot_offsets(num_slots, 0, like=flat_bs)
    validate_uniform_3d_slot_stride(
        bitstreams,
        num_slots=num_slots,
        rows=rows,
        row_bytes=row_bytes,
        block_size=block_size,
        prefix="ConvRot Trellis 3-D",
    )
    if bitstreams.is_contiguous():
        slot_stride = slot_bytes
        flat_bs = bitstreams.reshape(-1)
    else:
        slot_stride = int(bitstreams.stride(0))
        span = uniform_3d_span_bytes(num_slots, rows, row_bytes, slot_stride)
        flat_bs = torch.as_strided(bitstreams, (span,), (1,))
    return flat_bs, materialize_uniform_slot_offsets(num_slots, slot_stride, like=flat_bs)


def _auto_cpu_slots(
    weight: object,
    cs: Mapping[str, torch.Tensor] | None,
    *,
    expected_names: tuple[str, ...],
) -> Mapping[str, torch.Tensor] | None:
    if cs is not None or not expected_names:
        return cs
    auto = {
        name: tensor
        for name in expected_names
        if isinstance(tensor := getattr(weight, name), torch.Tensor)
        and tensor.device.type == "cpu"
        and not is_fake_tensor(tensor)
    }
    return auto if len(auto) == len(expected_names) else None


def _resolve_varrow_cpu_slots(
    weight: object,
    cs: Mapping[str, torch.Tensor] | None,
    *,
    expected_names: tuple[str, ...],
    operation: str,
) -> Mapping[str, torch.Tensor]:
    resolved = _auto_cpu_slots(weight, cs, expected_names=expected_names)
    return validate_cpu_slot_mapping(
        weight,
        {} if resolved is None else resolved,
        expected_names=expected_names,
        operation=operation,
    )


def validate_trellis_cpu_slots(
    weight: TrellisWeightLike, cpu_slots: Mapping[str, torch.Tensor]
) -> None:
    """Validate CPU-resident ``row_offsets`` (and optional ``slot_offsets`` for 3-D)."""
    require_untransposed(weight, "validate_cpu_slots")
    weight._validate_storage_for_export()
    if weight.row_offsets is None:
        validate_cpu_slot_mapping(weight, cpu_slots, operation="validate_cpu_slots")
        return
    if weight.ndim == 3:
        validated = validate_cpu_slot_mapping(
            weight,
            cpu_slots,
            expected_names=("row_offsets",),
            optional_names=("slot_offsets",),
            operation="validate_cpu_slots",
        )
        validate_stacked_cpu_slots(
            validated["row_offsets"],
            validated.get("slot_offsets"),
            weight_slot_offsets=weight.slot_offsets,
            num_slots=int(weight.shape[0]),
            rows=int(weight.shape[1]),
            blocks_per_row=int(weight.block_scales.shape[2]),
            block_size=weight.block_size,
            bitstream_bytes=int(weight.bitstreams.numel()),
        )
        return
    validated = validate_cpu_slot_mapping(
        weight,
        cpu_slots,
        expected_names=("row_offsets",),
        operation="validate_cpu_slots",
    )
    validate_cpu_row_offsets(
        validated["row_offsets"],
        rows=int(weight.shape[0]),
        block_size=weight.block_size,
        blocks_per_row=int(weight.block_scales.shape[1]),
        bitstream_bytes=int(weight.bitstreams.numel()),
        operation="validate_cpu_slots",
    )


def plan_trellis_row_slice(
    weight: TrellisWeightLike,
    start: int,
    end: int,
    *,
    cpu_slots: Mapping[str, torch.Tensor] | None = None,
) -> StoragePlan:
    """Compute contiguous spans for 2-D Trellis rows ``[start, end)``."""
    expected_cpu = () if weight.row_offsets is None else ("row_offsets",)
    resolved_cpu_slots = _auto_cpu_slots(weight, cpu_slots, expected_names=expected_cpu)
    _, _, validated_cpu, metadata = validate_row_slice_bounds(
        weight,
        start,
        end,
        cpu_slots=resolved_cpu_slots,
        expected_cpu_slots=expected_cpu,
    )
    length = end - start
    blocks_per_row = int(weight.block_scales.shape[1])
    slots: dict[str, SliceSpan] = {
        "block_scales": SlotSpan(start * blocks_per_row, (length, blocks_per_row)),
        "scale": SlotSpan(start, (length, 1)),
    }
    if weight.row_offsets is None:
        row_bytes = int(weight.bitstreams.shape[1])
        slots["bitstreams"] = SlotSpan(start * row_bytes, (length, row_bytes))
    else:
        offsets_cpu = validate_cpu_row_offsets(
            validated_cpu["row_offsets"],
            rows=int(weight.shape[0]),
            block_size=weight.block_size,
            blocks_per_row=blocks_per_row,
            bitstream_bytes=int(weight.bitstreams.numel()),
            operation="row_slice_plan",
        )
        offset, byte_length = row_slice_byte_range(
            offsets_cpu, blocks_per_row=blocks_per_row, start=start, length=length
        )
        slots["bitstreams"] = SlotSpan(offset, (byte_length,))
        slots["row_offsets"] = SlotSpan(start, (length + 1,))
    if weight.act_per_tensor_scale is not None:
        slots["act_per_tensor_scale"] = None
    return StoragePlan(slots=slots, metadata=metadata)


def plan_trellis_col_slice(
    weight: TrellisWeightLike,
    start: int,
    end: int,
    *,
    cpu_slots: Mapping[str, torch.Tensor] | None = None,
) -> StoragePlan:
    """Compute per-slot spans for 2-D Trellis input columns ``[start, end)``."""
    expected_cpu = () if weight.row_offsets is None else ("row_offsets",)
    resolved_cpu_slots = _auto_cpu_slots(weight, cpu_slots, expected_names=expected_cpu)
    rows, _, validated_cpu, metadata = validate_col_slice_bounds(
        weight,
        start,
        end,
        alignment=weight.group_size,
        cpu_slots=resolved_cpu_slots,
        expected_cpu_slots=expected_cpu,
    )
    length = end - start
    if start % weight.block_size or length % weight.block_size:
        raise ValueError(
            "ConvRotTrellisTensor col_slice_plan requires start and length to align to "
            f"block_size {weight.block_size}, got [{start}, {end})"
        )
    blocks_per_row = int(weight.block_scales.shape[1])
    block_start = start // weight.block_size
    block_end = end // weight.block_size
    block_length = block_end - block_start
    block_scales_span = strided_2d_slot_span(
        rows,
        blocks_per_row,
        block_start,
        block_end,
        shape=(rows, block_length),
    )
    uniform_w = weight._uniform_bpb
    if uniform_w is not None:
        bitstreams_span: SliceSpan = strided_2d_slot_span(
            rows,
            blocks_per_row,
            block_start,
            block_end,
            inner=uniform_w,
            shape=(rows, uniform_w * block_length),
        )
    else:
        offsets_cpu = validate_cpu_row_offsets(
            validated_cpu["row_offsets"],
            rows=rows,
            block_size=weight.block_size,
            blocks_per_row=blocks_per_row,
            bitstream_bytes=int(weight.bitstreams.numel()),
            operation="col_slice_plan",
        )
        widths_cpu = offsets_cpu[1:] - offsets_cpu[:-1]
        width_sum = int((offsets_cpu[-1] - offsets_cpu[0]).item())
        total_out_bytes = width_sum * block_length
        if total_out_bytes == 0:
            bitstreams_span = SlotSpan(0, (0,))
        elif rows == 1 or bool((widths_cpu == widths_cpu[0]).all()):
            bitstreams_span = strided_2d_slot_span(
                rows,
                blocks_per_row,
                block_start,
                block_end,
                inner=int(widths_cpu[0].item()),
                shape=(total_out_bytes,),
            )
        elif block_start == 0 and block_length == blocks_per_row:
            bitstreams_span = SlotSpan(0, (total_out_bytes,))
        else:
            row_starts = (
                (offsets_cpu[:-1] - offsets_cpu[0]) * blocks_per_row + widths_cpu * block_start
            ).contiguous()
            row_lengths = (widths_cpu * block_length).contiguous()
            bitstreams_span = GatherSlotSpan(
                offsets=row_starts,
                lengths=row_lengths,
                shape=(total_out_bytes,),
            )
    slots: dict[str, SliceSpan] = {
        "bitstreams": bitstreams_span,
        "block_scales": block_scales_span,
        "scale": None,
    }
    if uniform_w is None:
        slots["row_offsets"] = None
    if weight.act_per_tensor_scale is not None:
        slots["act_per_tensor_scale"] = None
    return StoragePlan(slots=slots, metadata=metadata)


def plan_trellis_slot_slices(
    weight: TrellisWeightLike,
    indices: Sequence[int],
    *,
    exported: Mapping[str, torch.Tensor],
    cpu_slots: Mapping[str, torch.Tensor] | None,
    metadata: Mapping[str, object],
) -> tuple[StoragePlan, ...]:
    """Compute 3-D→2-D slot slice plans for uniform or variable-row Trellis weights."""
    if weight.row_offsets is None:
        validate_cpu_slot_mapping(
            weight, {} if cpu_slots is None else cpu_slots, operation="slot_slice_plans"
        )
        return fixed_slot_slice_plans(exported, metadata, indices)
    validated_cpu = _resolve_varrow_cpu_slots(
        weight,
        cpu_slots,
        expected_names=("row_offsets", "slot_offsets"),
        operation="slot_slice_plans",
    )
    blocks_per_row = int(weight.block_scales.shape[2])
    offsets_cpu, slot_offsets_cpu = validate_stacked_cpu_slots(
        validated_cpu["row_offsets"],
        validated_cpu["slot_offsets"],
        weight_slot_offsets=weight.slot_offsets,
        num_slots=int(weight.shape[0]),
        rows=int(weight.shape[1]),
        blocks_per_row=blocks_per_row,
        block_size=weight.block_size,
        bitstream_bytes=int(weight.bitstreams.numel()),
        operation="slot_slice_plans",
    )
    assert slot_offsets_cpu is not None
    if not indices:
        return ()
    slot_offsets_list = slot_offsets_cpu.tolist()
    slot_totals_list = (offsets_cpu[:, -1] * blocks_per_row).tolist()

    def _bitstream_slot(index: int) -> dict[str, SliceSpan]:
        byte_length = int(slot_totals_list[index])
        byte_offset = 0 if byte_length == 0 else int(slot_offsets_list[index])
        return {"bitstreams": SlotSpan(byte_offset, (byte_length,))}

    return fixed_slot_slice_plans(
        exported,
        metadata,
        indices,
        skip=frozenset({"bitstreams", "slot_offsets"}),
        extra_slots=_bitstream_slot,
    )


def _needs_align_promotion(
    weight: TrellisWeightLike, target: TrellisWeightLike, *, operation: str
) -> bool:
    if (weight.act_per_tensor_scale is None) != (target.act_per_tensor_scale is None):
        raise ValueError(
            f"ConvRotTrellisTensor {operation} requires matching act_per_tensor_scale "
            "presence between weight and target"
        )
    self_uniform_w = weight._uniform_bpb
    target_uniform_w = target._uniform_bpb
    if target_uniform_w is not None:
        if self_uniform_w == target_uniform_w:
            return False
        src_desc = (
            "variable-row" if self_uniform_w is None else f"uniform ({self_uniform_w} B/block)"
        )
        raise ValueError(
            f"ConvRotTrellisTensor {operation} cannot align {src_desc} weight "
            f"to uniform target ({target_uniform_w} B/block)"
        )
    return self_uniform_w is not None


def _align_uniform_params(weight: TrellisWeightLike) -> tuple[int, int, int | None]:
    uniform_w = weight._uniform_bpb
    assert uniform_w is not None
    rows = int(weight.shape[-2])
    effective_w = _effective_uniform_width(uniform_w, rows, weight.block_size)
    return rows, effective_w, int(weight.shape[0]) if weight.ndim == 3 else None


def align_trellis_storage_layout[T: TrellisWeightLike](weight: T, target: TrellisWeightLike) -> T:
    """Return ``weight`` aligned to ``target``'s uniform/variable-row Trellis layout."""
    if not _needs_align_promotion(weight, target, operation="align_storage_layout"):
        return weight
    rows, effective_w, num_slots = _align_uniform_params(weight)
    row_offsets = _materialize_uniform_row_offsets(
        rows, effective_w, like=weight.bitstreams, num_slots=num_slots
    )
    if num_slots is None:
        flat_bs = weight.bitstreams.reshape(-1)
        slot_offsets: torch.Tensor | None = None
    else:
        flat_bs, slot_offsets = _unpack_uniform_3d_bitstreams(
            weight.bitstreams, num_slots=num_slots, rows=rows, block_size=weight.block_size
        )
    return type(weight)._wrap_unchecked(
        flat_bs,
        weight.block_scales,
        weight.scale,
        row_offsets,
        weight.block_size,
        weight.group_size,
        weight.dtype,
        act_per_tensor_scale=weight.act_per_tensor_scale,
        slot_offsets=slot_offsets,
        transposed=False,
    )


def plan_align_trellis_storage_layout(
    weight: TrellisWeightLike, target: TrellisWeightLike
) -> StoragePlan | None:
    """Return a zero-I/O :class:`StoragePlan` promoting uniform Trellis storage to variable-row."""
    if not _needs_align_promotion(weight, target, operation="align_storage_layout_plan"):
        return None
    rows, effective_w, num_slots = _align_uniform_params(weight)
    row_offsets = _materialize_uniform_row_offsets(rows, effective_w, num_slots=num_slots)
    slots: dict[str, StorageSlotSpec] = {
        "bitstreams": SlotSpan(0, (int(weight.bitstreams.numel()),)),
        "block_scales": None,
        "scale": None,
        "row_offsets": row_offsets,
    }
    if num_slots is not None:
        slots["slot_offsets"] = materialize_uniform_slot_offsets(
            num_slots, rows * int(weight.bitstreams.shape[-1])
        )
    if weight.act_per_tensor_scale is not None:
        slots["act_per_tensor_scale"] = None
    return StoragePlan(slots=slots, metadata=weight._export_metadata())


def shared_uniform_width(weights: Sequence[TrellisWeightLike]) -> int | None:
    """Return the shared uniform bytes/block when every weight uses the same uniform layout."""
    first_w = weights[0]._uniform_bpb
    if first_w is not None and all(w._uniform_bpb == first_w for w in weights[1:]):
        return first_w
    return None


def _varrow_row_entry(offsets_cpu: torch.Tensor) -> tuple[torch.Tensor, int]:
    base = int(offsets_cpu[0].item())
    span = int(offsets_cpu[-1].item()) - base
    return (offsets_cpu[1:] - base).to(torch.int32), span


def _uniform_varrow_entry(weight: TrellisWeightLike) -> tuple[torch.Tensor, int]:
    """Promote a uniform Trellis input to a relative variable-row entry."""
    rows = int(weight.shape[0])
    w_bpb = weight._uniform_bpb
    assert w_bpb is not None
    eff_w = _effective_uniform_width(w_bpb, rows, weight.block_size)
    if rows * eff_w > _INT32_MAX:
        raise ValueError("ConvRot Trellis concatenated row_offsets exceed int32 range")
    rel_ends = torch.arange(1, rows + 1, dtype=torch.int32) * eff_w
    return rel_ends, rows * eff_w


def _merge_varrow_entries(
    entries: Sequence[tuple[torch.Tensor, int]],
    *,
    total_rows: int,
    blocks_per_row: int,
) -> tuple[torch.Tensor, list[int], int]:
    """Merge per-weight ``(rel_row_ends, width_span)`` into concatenated offsets and byte spans."""
    out_offsets = torch.empty((total_rows + 1,), dtype=torch.int32)
    out_offsets[0] = 0
    byte_lens: list[int] = []
    running_offset = 0
    row_cursor = 0
    for rel_ends, span in entries:
        if running_offset + span > _INT32_MAX:
            raise ValueError("ConvRot Trellis concatenated row_offsets exceed int32 range")
        rows = int(rel_ends.numel())
        if rows > 0:
            out_offsets[row_cursor + 1 : row_cursor + rows + 1] = rel_ends + running_offset
        byte_lens.append(span * blocks_per_row)
        row_cursor += rows
        running_offset += span
    total_bytes = running_offset * blocks_per_row
    if total_bytes % 4 != 0:
        raise ValueError(
            f"ConvRot Trellis bitstreams byte length must be a multiple of 4, got {total_bytes}"
        )
    return out_offsets, byte_lens, total_bytes


def merge_varrow_concat_offsets(
    weights: Sequence[TrellisWeightLike],
    cpu_row_offsets: Sequence[torch.Tensor | None],
    *,
    total_rows: int,
    blocks_per_row: int,
) -> tuple[torch.Tensor, list[int], int]:
    """Build concatenated variable-row ``row_offsets`` and per-input bitstream byte lengths."""
    entries: list[tuple[torch.Tensor, int]] = []
    for weight, offsets_cpu in zip(weights, cpu_row_offsets, strict=True):
        if weight.row_offsets is None:
            entries.append(_uniform_varrow_entry(weight))
        else:
            assert offsets_cpu is not None
            entries.append(_varrow_row_entry(offsets_cpu))
    return _merge_varrow_entries(entries, total_rows=total_rows, blocks_per_row=blocks_per_row)


def _validate_plan_concat_row_offsets(
    weight: TrellisWeightLike,
    cs: Mapping[str, torch.Tensor] | None,
    *,
    blocks_per_row: int,
) -> torch.Tensor | None:
    if weight.row_offsets is None:
        validate_cpu_slot_mapping(weight, {} if cs is None else cs, operation="cat_plan")
        return None
    resolved_cs = _resolve_varrow_cpu_slots(
        weight, cs, expected_names=("row_offsets",), operation="cat_plan"
    )
    return validate_cpu_row_offsets(
        resolved_cs["row_offsets"],
        rows=int(weight.shape[0]),
        block_size=weight.block_size,
        blocks_per_row=blocks_per_row,
        bitstream_bytes=int(weight.bitstreams.numel()),
        operation="cat_plan",
    )


def plan_concat_trellis_rows(
    weights: Sequence[TrellisWeightLike],
    *,
    cpu_slots: Sequence[Mapping[str, torch.Tensor] | None] | None,
) -> StoragePlan:
    """Compute a zero-payload-I/O :class:`StoragePlan` concatenating 2-D Trellis rows."""
    first = weights[0]
    shared_uniform_w = shared_uniform_width(weights)
    act_scale = merge_act_per_tensor_scales(
        [w.act_per_tensor_scale for w in weights], prefix=type(first).__name__, clone=False
    )
    total_rows = sum(int(w.shape[0]) for w in weights)
    blocks_per_row = int(first.block_scales.shape[1])
    scale_tail = tuple(int(d) for d in first.scale.shape[1:])
    bs_scale_spec = merge_slot_spec(
        len(weights), total_dim0=total_rows, tail_shape=(blocks_per_row,), stack=False
    )
    scale_spec = merge_slot_spec(
        len(weights), total_dim0=total_rows, tail_shape=scale_tail, stack=False
    )

    if shared_uniform_w is not None:
        validate_empty_cpu_slots(weights, cpu_slots, operation="cat_plan")
        slots: dict[str, StorageSlotSpec] = {
            "bitstreams": merge_slot_spec(
                len(weights),
                total_dim0=total_rows,
                tail_shape=(shared_uniform_w * blocks_per_row,),
                stack=False,
            ),
            "block_scales": bs_scale_spec,
            "scale": scale_spec,
        }
    else:
        cpu_row_offsets = [
            _validate_plan_concat_row_offsets(
                weight,
                None if cpu_slots is None else cpu_slots[idx],
                blocks_per_row=blocks_per_row,
            )
            for idx, weight in enumerate(weights)
        ]
        out_offsets, byte_lens, total_bytes = merge_varrow_concat_offsets(
            weights, cpu_row_offsets, total_rows=total_rows, blocks_per_row=blocks_per_row
        )
        bs_parts: tuple[tuple[int, SliceSpan], ...] = tuple(
            (idx, SlotSpan(0, (nb,))) for idx, nb in enumerate(byte_lens)
        )
        slots = {
            "bitstreams": ConcatSlotSpan(bs_parts, (total_bytes,)),
            "block_scales": bs_scale_spec,
            "scale": scale_spec,
            "row_offsets": out_offsets,
        }
    if act_scale is not None:
        slots["act_per_tensor_scale"] = None
    return StoragePlan(slots=slots, metadata=first._export_metadata())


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
    weight: TrellisWeightLike,
    *,
    num_slots: int,
    rows: int,
    blocks_per_row: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build ``(row_offsets_2d, src_slot_offsets, slot_byte_lens)`` for a uniform input."""
    w_bpb = weight._uniform_bpb
    assert w_bpb is not None
    eff_w = _effective_uniform_width(w_bpb, rows, weight.block_size)
    ro_2d = _materialize_uniform_row_offsets(rows, eff_w, num_slots=num_slots)
    slot_bytes = rows * w_bpb * blocks_per_row
    src_so = materialize_uniform_slot_offsets(num_slots, slot_bytes)
    byte_lens = torch.full((num_slots,), slot_bytes, dtype=torch.int64)
    return ro_2d, src_so, byte_lens


def _varrow_3d_stacked_entry(
    weight: TrellisWeightLike,
    ro_cpu: torch.Tensor,
    so_cpu: torch.Tensor,
    *,
    rows: int,
    blocks_per_row: int,
    operation: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    offsets_cpu, slot_offsets_cpu = validate_stacked_cpu_slots(
        ro_cpu,
        so_cpu,
        weight_slot_offsets=None,
        num_slots=int(weight.shape[0]),
        rows=rows,
        blocks_per_row=blocks_per_row,
        block_size=weight.block_size,
        bitstream_bytes=int(weight.bitstreams.numel()),
        operation=operation,
    )
    assert slot_offsets_cpu is not None
    return offsets_cpu.to(torch.int32), slot_offsets_cpu, offsets_cpu[:, -1] * blocks_per_row


def _varrow_2d_stacked_entry(
    offsets_cpu: torch.Tensor,
    *,
    blocks_per_row: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Rebase validated 2-D variable-row offsets into a 1-slot 3-D entry."""
    base = int(offsets_cpu[0].item())
    span = int(offsets_cpu[-1].item()) - base
    return (
        (offsets_cpu - base).to(torch.int32).unsqueeze(0),
        torch.zeros((1,), dtype=torch.int64),
        torch.tensor([span * blocks_per_row], dtype=torch.int64),
    )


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
    slot_align = trellis_slot_align(block_size)
    if running_bytes % 4 != 0 or any(off % slot_align != 0 for off in out_slot_offsets):
        raise ValueError(
            f"ConvRot Trellis 3-D bitstreams alignment violated for block size {block_size}"
        )
    merged_ro = (
        torch.cat(row_offset_parts, dim=0)
        if row_offset_parts
        else torch.empty((0, rows + 1), dtype=torch.int32)
    )
    return merged_ro, torch.tensor(out_slot_offsets, dtype=torch.int64), bs_runs, running_bytes


def merge_stacked_varrow_offsets(
    weights: Sequence[TrellisWeightLike],
    cpu_slots_per_weight: Sequence[tuple[torch.Tensor, torch.Tensor | None] | None],
    *,
    rows: int,
    blocks_per_row: int,
    stack: bool,
    operation: str,
) -> tuple[torch.Tensor, torch.Tensor, list[tuple[int, int, int]], int]:
    """Validate and merge per-weight stacked variable-row offsets into packed bitstream runs."""
    entries: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for weight, cpu_pair in zip(weights, cpu_slots_per_weight, strict=True):
        if weight.row_offsets is None:
            entries.append(
                _uniform_stacked_entry(
                    weight,
                    num_slots=1 if stack else int(weight.shape[0]),
                    rows=rows,
                    blocks_per_row=blocks_per_row,
                )
            )
            continue
        assert cpu_pair is not None
        ro_cpu, so_cpu = cpu_pair
        if stack:
            offsets_cpu = validate_cpu_row_offsets(
                ro_cpu,
                rows=rows,
                block_size=weight.block_size,
                blocks_per_row=blocks_per_row,
                bitstream_bytes=int(weight.bitstreams.numel()),
                operation=operation,
            )
            entries.append(_varrow_2d_stacked_entry(offsets_cpu, blocks_per_row=blocks_per_row))
        else:
            assert so_cpu is not None
            entries.append(
                _varrow_3d_stacked_entry(
                    weight,
                    ro_cpu,
                    so_cpu,
                    rows=rows,
                    blocks_per_row=blocks_per_row,
                    operation=operation,
                )
            )
    return _merge_stacked_varrow_entries(entries, rows=rows, block_size=weights[0].block_size)


def _resolve_plan_stacked_slots(
    weight: TrellisWeightLike,
    cs: Mapping[str, torch.Tensor] | None,
    *,
    stack: bool,
    operation: str,
) -> tuple[torch.Tensor, torch.Tensor | None] | None:
    if weight.row_offsets is None:
        validate_cpu_slot_mapping(weight, {} if cs is None else cs, operation=operation)
        return None
    if stack:
        resolved_cs = _resolve_varrow_cpu_slots(
            weight, cs, expected_names=("row_offsets",), operation=operation
        )
        return resolved_cs["row_offsets"], None
    resolved_cs = _resolve_varrow_cpu_slots(
        weight, cs, expected_names=("row_offsets", "slot_offsets"), operation=operation
    )
    return resolved_cs["row_offsets"], resolved_cs["slot_offsets"]


def plan_merge_trellis_slots(
    weights: Sequence[TrellisWeightLike],
    *,
    cpu_slots: Sequence[Mapping[str, torch.Tensor] | None] | None,
    stack: bool,
) -> StoragePlan:
    """Compute a zero-I/O :class:`StoragePlan` for 3-D ``cat_plan`` or 2-D ``stack_plan``."""
    if stack and any(w.act_per_tensor_scale is not None for w in weights):
        raise ValueError("ConvRot Trellis 3-D weights do not support act_per_tensor_scale")

    operation = "stack_plan" if stack else "cat_plan"
    first = weights[0]
    shared_uniform_w = shared_uniform_width(weights)
    total_slots = len(weights) if stack else sum(int(w.shape[0]) for w in weights)
    rows = int(first.shape[0 if stack else 1])
    blocks_per_row = int(first.block_scales.shape[1 if stack else 2])
    bs_scale_spec = merge_slot_spec(
        len(weights), total_dim0=total_slots, tail_shape=(rows, blocks_per_row), stack=stack
    )
    scale_spec = merge_slot_spec(
        len(weights), total_dim0=total_slots, tail_shape=(rows, 1), stack=stack
    )

    if shared_uniform_w is not None:
        validate_empty_cpu_slots(weights, cpu_slots, operation=operation)
        slots: dict[str, StorageSlotSpec] = {
            "bitstreams": merge_slot_spec(
                len(weights),
                total_dim0=total_slots,
                tail_shape=(rows, shared_uniform_w * blocks_per_row),
                stack=stack,
            ),
            "block_scales": bs_scale_spec,
            "scale": scale_spec,
        }
        return StoragePlan(slots=slots, metadata=first._export_metadata())

    cpu_slots_per_weight = [
        _resolve_plan_stacked_slots(
            weight,
            None if cpu_slots is None else cpu_slots[idx],
            stack=stack,
            operation=operation,
        )
        for idx, weight in enumerate(weights)
    ]
    merged_ro, merged_so, bs_runs, total_bytes = merge_stacked_varrow_offsets(
        weights,
        cpu_slots_per_weight,
        rows=rows,
        blocks_per_row=blocks_per_row,
        stack=stack,
        operation=operation,
    )
    bs_parts: tuple[tuple[int, SliceSpan], ...] = (
        tuple((idx, SlotSpan(off, (length,))) for idx, off, length in bs_runs)
        if bs_runs
        else ((0, SlotSpan(0, (0,))),)
    )
    slots = {
        "bitstreams": ConcatSlotSpan(bs_parts, (total_bytes,)),
        "block_scales": bs_scale_spec,
        "scale": scale_spec,
        "row_offsets": merged_ro,
        "slot_offsets": merged_so,
    }
    return StoragePlan(slots=slots, metadata=first._export_metadata())


__all__ = [
    "align_trellis_storage_layout",
    "materialize_uniform_slot_offsets",
    "merge_stacked_varrow_offsets",
    "merge_varrow_concat_offsets",
    "plan_align_trellis_storage_layout",
    "plan_concat_trellis_rows",
    "plan_merge_trellis_slots",
    "plan_trellis_col_slice",
    "plan_trellis_row_slice",
    "plan_trellis_slot_slices",
    "shared_uniform_width",
    "validate_trellis_cpu_slots",
]
