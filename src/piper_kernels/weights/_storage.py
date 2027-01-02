"""Declarative zero-copy storage plan types, layout guards, and slice/slot validators."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple, Protocol, TypeGuard

import torch

from piper_kernels._validation import (
    check_tensor_mutability,
    is_fake_tensor,
    reject_autograd,
    require_strided,
    tensors_may_overlap,
)


class WeightStorageLike(Protocol):
    """Static structural view of a quantized weight for storage-plan validation."""

    transposed: bool

    @property
    def device(self) -> torch.device: ...

    @property
    def dtype(self) -> torch.dtype: ...

    @property
    def ndim(self) -> int: ...

    @property
    def shape(self) -> torch.Size: ...

    def _validate_storage_for_export(self) -> None: ...

    def _storage_tensors(self) -> tuple[torch.Tensor, ...]: ...

    def _export_storage_tensors(self) -> dict[str, torch.Tensor]: ...

    def _export_metadata(self) -> dict[str, object]: ...

    def _merge_compatible_metadata(self) -> dict[str, object]: ...


class SlotSpan(NamedTuple):
    """Contiguous element span ``[offset, offset + prod(shape))`` inside a source storage slot."""

    offset: int
    shape: tuple[int, ...]


class StridedSlotSpan(NamedTuple):
    """Uniform 2-D strided element slice across ``num_chunks`` chunks of ``chunk`` elements."""

    offset: int
    chunk: int
    stride: int
    num_chunks: int
    shape: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class GatherSlotSpan:
    """Variable-length per-chunk element gather into a contiguous output tensor."""

    offsets: torch.Tensor
    lengths: torch.Tensor
    shape: tuple[int, ...]

    __hash__ = None  # pyright: ignore[reportAssignmentType]

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, GatherSlotSpan):
            return NotImplemented
        return (
            self.shape == other.shape
            and torch.equal(self.offsets, other.offsets)
            and torch.equal(self.lengths, other.lengths)
        )


type SliceSpan = SlotSpan | StridedSlotSpan | GatherSlotSpan | None


class ConcatSlotSpan(NamedTuple):
    """Concatenate per-input slot slices along ``dim=0`` into ``shape``."""

    parts: tuple[tuple[int, SliceSpan], ...]
    shape: tuple[int, ...]


type StorageSlotSpec = SliceSpan | ConcatSlotSpan | torch.Tensor


@dataclass(frozen=True, slots=True)
class StoragePlan:
    """Declarative per-slot storage transform plan and ``from_storage``-compatible metadata."""

    slots: Mapping[str, StorageSlotSpec]
    metadata: Mapping[str, object]

    __hash__ = None  # pyright: ignore[reportAssignmentType]

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, StoragePlan):
            return NotImplemented
        if dict(self.metadata) != dict(other.metadata) or self.slots.keys() != other.slots.keys():
            return False
        for key, value in self.slots.items():
            other_value = other.slots[key]
            if isinstance(value, torch.Tensor) or isinstance(other_value, torch.Tensor):
                if not (isinstance(value, torch.Tensor) and isinstance(other_value, torch.Tensor)):
                    return False
                if (
                    value.dtype is not other_value.dtype
                    or value.device != other_value.device
                    or value.shape != other_value.shape
                    or not torch.equal(value, other_value)
                ):
                    return False
            elif value != other_value:
                return False
        return True


@dataclass(frozen=True, slots=True, kw_only=True)
class WeightCapabilities:
    """Meta-safe layout capabilities reported by a :class:`QuantizedWeight` instance."""

    direct_execution: bool
    addmm_update: bool = False
    add_update: bool = False
    column_sharding: bool = False


@dataclass(frozen=True, slots=True)
class SlotGrid:
    """2-D spatial mapping of storage slots to ``(row_div, col_div)`` block granularities."""

    axes: Mapping[str, tuple[int | None, int | None]]
    col_align: int = 1
    col_align_label: str = "block size"


def is_plain_tensor(value: object) -> TypeGuard[torch.Tensor]:
    """Return whether ``value`` is a plain (non-wrapper-subclass) ``torch.Tensor``."""
    return isinstance(value, torch.Tensor) and not hasattr(value, "__tensor_flatten__")


def require_untransposed(weight: WeightStorageLike, operation: str) -> None:
    """Reject operations that would interpret a transpose as canonical storage."""
    if weight.transposed:
        raise NotImplementedError(
            f"{type(weight).__name__} {operation} does not support a transposed weight"
        )


# Default bounded-scratch budget for chunked FP32 weight quantization and CPU dequantization
# (4M elements = 16 MiB in FP32, keeping scratch bounded and L2-hot on GPU).
WEIGHT_CHUNK_ELEMENTS = 4 * 1024 * 1024


def plan_slot_row_chunks(
    num_slots: int,
    rows: int,
    cols: int,
    *,
    max_elements: int = WEIGHT_CHUNK_ELEMENTS,
) -> tuple[int, int]:
    """Return ``(slot_chunk, row_chunk)`` bounding chunk size to ``max_elements``."""
    if num_slots <= 0 or rows <= 0 or cols <= 0:
        return (0, 0)
    max_rows = max(1, max_elements // cols)
    row_chunk = min(rows, max_rows)
    slot_chunk = min(num_slots, max(1, max_rows // rows))
    return (slot_chunk, row_chunk)


def iter_slot_row_chunks(
    num_slots: int,
    rows: int,
    cols: int,
    *,
    max_elements: int = WEIGHT_CHUNK_ELEMENTS,
    row_align: int = 1,
) -> Iterator[tuple[int, int, int, int]]:
    """Yield ``(s0, s1, r0, r1)`` chunks bounded to ``max_elements`` total elements.

    Whole slots are batched when ``rows * cols <= max_elements``; otherwise slots are
    visited one at a time in row slices. When ``row_align > 1`` and rows are split, each
    row slice either spans whole ``row_align``-aligned blocks (plus any trailing partial
    block) or stays within a single ``row_align`` block when ``max_elements // cols < row_align``.
    """
    slot_chunk, row_chunk = plan_slot_row_chunks(num_slots, rows, cols, max_elements=max_elements)
    if slot_chunk == 0:
        return
    align = max(1, row_align)
    for s0 in range(0, num_slots, slot_chunk):
        s1 = min(num_slots, s0 + slot_chunk)
        if row_chunk == rows or align == 1:
            for r0 in range(0, rows, row_chunk):
                yield s0, s1, r0, min(rows, r0 + row_chunk)
            continue
        step = (row_chunk // align) * align
        r0 = 0
        while r0 < rows:
            if step > 0:
                r1 = min(rows, r0 + step)
            else:
                r1 = min(rows, r0 + row_chunk, ((r0 // align) + 1) * align)
            yield s0, s1, r0, r1
            r0 = r1


class RowChunk(NamedTuple):
    """Optional slot slice and row slice/gather describing a 2-D/3-D weight chunk."""

    slot_slice: slice | None = None
    row_slice: slice | None = None
    row_indices: torch.Tensor | None = None


FULL_CHUNK = RowChunk()


def select_slot_rows(
    tensor: torch.Tensor,
    chunk: RowChunk = FULL_CHUNK,
    *,
    is_stacked: bool,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Slice or gather 2-D/3-D rows into a 3-D ``[slots, rows, ...]`` view/chunk on ``device``."""
    out = tensor[chunk.slot_slice] if (is_stacked and chunk.slot_slice is not None) else tensor
    row_dim = 1 if is_stacked else 0
    if chunk.row_indices is not None:
        idx = (
            chunk.row_indices
            if chunk.row_indices.device == out.device
            else chunk.row_indices.to(device=out.device)
        )
        out = out.index_select(row_dim, idx)
    elif chunk.row_slice is not None:
        out = out[:, chunk.row_slice] if is_stacked else out[chunk.row_slice]
    if not is_stacked:
        out = out.unsqueeze(0)
    if device is not None and out.device != device:
        out = out.to(device=device)
    return out


def canonicalize_slot_storage(tensor: torch.Tensor, *, stacked: bool) -> torch.Tensor:
    """Reuse contiguous 2-D or slot-contiguous 3-D storage zero-copy; copy otherwise."""
    if stacked:
        return tensor if is_slot_contiguous(tensor) else tensor.contiguous()
    return tensor.contiguous()


def is_slot_contiguous(tensor: torch.Tensor) -> bool:
    """Return whether ``tensor`` is contiguous within each dim-0 slot with disjoint slots."""
    if tensor.is_contiguous():
        return True
    if tensor.ndim < 2:
        return False
    expected: int | torch.SymInt = 1
    for dim in range(tensor.ndim - 1, 0, -1):
        size = tensor.shape[dim]
        if size != 1 and tensor.stride(dim) != expected:
            return False
        expected = expected * size
    if tensor.shape[0] > 1:
        return bool(tensor.stride(0) >= expected)
    return bool(tensor.stride(0) >= 0)


def validate_mapping_keys(
    mapping: object,
    *,
    required: Sequence[str],
    optional: Sequence[str] = (),
    subject: str,
    missing_label: str,
    extra_label: str,
) -> Mapping[str, object]:
    """Validate that ``mapping`` is a ``Mapping`` with all ``required`` and no unexpected keys."""
    if not isinstance(mapping, Mapping):
        raise TypeError(f"{subject} must be a mapping, got {type(mapping).__name__}")
    allowed = set(required) | set(optional)
    missing = [name for name in required if name not in mapping]
    if missing:
        raise ValueError(f"{missing_label}: {missing}")
    extra = sorted(set(mapping) - allowed)
    if extra:
        raise ValueError(f"{extra_label}: {extra}")
    return mapping


def normalize_slot_indices(
    indices: Sequence[int] | None,
    *,
    num_slots: int,
    cls_name: str,
) -> Sequence[int]:
    """Validate and normalize ``slot_slice_plans`` indices against ``[0, num_slots)``."""
    if indices is None:
        return range(num_slots)
    if isinstance(indices, range):
        if len(indices) > 0:
            lo, hi = min(indices[0], indices[-1]), max(indices[0], indices[-1])
            if lo < 0 or hi >= num_slots:
                bad = lo if lo < 0 else hi
                raise ValueError(
                    f"{cls_name} slot_slice_plans requires 0 <= index < {num_slots}, got {bad}"
                )
        return indices
    if not isinstance(indices, Sequence) or isinstance(indices, (str, bytes, bytearray)):
        raise TypeError("slot_slice_plans indices must be a sequence of concrete integers or None")
    resolved = tuple(indices)
    for idx in resolved:
        if type(idx) is not int:
            raise TypeError("slot_slice_plans indices must contain concrete integers")
        if idx < 0 or idx >= num_slots:
            raise ValueError(
                f"{cls_name} slot_slice_plans requires 0 <= index < {num_slots}, got {idx}"
            )
    return resolved


def validate_cpu_slot_mapping(
    weight: object,
    cpu_slots: object,
    *,
    expected_names: Sequence[str] = (),
    optional_names: Sequence[str] = (),
    operation: str = "validate_cpu_slots",
) -> dict[str, torch.Tensor]:
    """Validate a mapping of CPU-resident storage slots required by a weight format."""
    prefix = f"{type(weight).__name__} {operation}"
    checked = validate_mapping_keys(
        cpu_slots,
        required=expected_names,
        optional=optional_names,
        subject=f"{prefix} cpu_slots",
        missing_label=f"{prefix} missing CPU slots",
        extra_label=f"{prefix} received unexpected CPU slots",
    )
    present_names = [
        *expected_names,
        *(name for name in optional_names if name in checked),
    ]
    validated: dict[str, torch.Tensor] = {}
    for name in present_names:
        value = checked[name]
        if not is_plain_tensor(value):
            raise TypeError(f"{prefix} slot {name!r} must be a plain torch.Tensor")
        require_strided(value, name=f"{prefix} slot {name!r}")
        if is_fake_tensor(value) or value.device.type != "cpu":
            raise ValueError(
                f"{prefix} slot {name!r} must be a materialized CPU tensor, got {value.device}"
            )
        validated[name] = value
    return validated


def _validate_2d_slice_bounds(
    weight: WeightStorageLike,
    start: int,
    end: int,
    *,
    axis: int,
    operation: str,
    alignment: int = 1,
    cpu_slots: object = None,
    expected_cpu_slots: Sequence[str] = (),
) -> tuple[int, int, dict[str, torch.Tensor], dict[str, object]]:
    require_untransposed(weight, operation)
    if weight.ndim != 2:
        raise NotImplementedError(f"{type(weight).__name__} {operation} requires a 2-D weight")
    weight._validate_storage_for_export()
    if type(start) is not int or type(end) is not int:
        raise TypeError(f"{operation} start and end must be concrete integers")
    rows, cols = int(weight.shape[0]), int(weight.shape[1])
    limit = rows if axis == 0 else cols
    if start < 0 or end < start or end > limit:
        raise ValueError(
            f"{type(weight).__name__} {operation} requires 0 <= start <= end <= {limit}, "
            f"got [{start}, {end})"
        )
    length = end - start
    if alignment > 1 and (start % alignment or length % alignment):
        raise ValueError(
            f"{type(weight).__name__} {operation} requires start and length to align to "
            f"{alignment}, got [{start}, {end})"
        )
    validated_cpu = validate_cpu_slot_mapping(
        weight,
        {} if cpu_slots is None else cpu_slots,
        expected_names=expected_cpu_slots,
        operation=operation,
    )
    return rows, cols, validated_cpu, dict(weight._export_metadata())


def validate_row_slice_bounds(
    weight: WeightStorageLike,
    start: int,
    end: int,
    *,
    cpu_slots: object = None,
    expected_cpu_slots: Sequence[str] = (),
) -> tuple[int, int, dict[str, torch.Tensor], dict[str, object]]:
    """Validate 2-D untransposed row-slice bounds, storage, and optional CPU slots."""
    return _validate_2d_slice_bounds(
        weight,
        start,
        end,
        axis=0,
        operation="row_slice_plan",
        cpu_slots=cpu_slots,
        expected_cpu_slots=expected_cpu_slots,
    )


def validate_col_slice_bounds(
    weight: WeightStorageLike,
    start: int,
    end: int,
    *,
    alignment: int = 1,
    cpu_slots: object = None,
    expected_cpu_slots: Sequence[str] = (),
) -> tuple[int, int, dict[str, torch.Tensor], dict[str, object]]:
    """Validate 2-D untransposed column-slice bounds, alignment, storage, and optional CPU slots."""
    return _validate_2d_slice_bounds(
        weight,
        start,
        end,
        axis=1,
        operation="col_slice_plan",
        alignment=alignment,
        cpu_slots=cpu_slots,
        expected_cpu_slots=expected_cpu_slots,
    )


def plan_grid_slice(
    weight: WeightStorageLike,
    grid: SlotGrid,
    start: int,
    end: int,
    *,
    axis: int,
    cpu_slots: object = None,
) -> StoragePlan:
    """Build a 2-D row or column ``StoragePlan`` from a weight's declarative :class:`SlotGrid`."""
    operation = "row_slice_plan" if axis == 0 else "col_slice_plan"
    _, _, _, metadata = _validate_2d_slice_bounds(
        weight,
        start,
        end,
        axis=axis,
        operation=operation,
        alignment=1 if axis == 0 else grid.col_align,
        cpu_slots=cpu_slots,
    )
    exported = weight._export_storage_tensors()
    slots: dict[str, StorageSlotSpec] = {}
    for name, (r_div, c_div) in grid.axes.items():
        div = r_div if axis == 0 else c_div
        if div is None:
            slots[name] = None
            continue
        tensor = exported[name]
        s0, s1 = start // div, end // div
        if axis == 0:
            tail = tuple(int(d) for d in tensor.shape[1:])
            slots[name] = SlotSpan(s0 * math.prod(tail), (s1 - s0, *tail))
        else:
            s_rows, s_cols = int(tensor.shape[0]), int(tensor.shape[1])
            slots[name] = strided_2d_slot_span(s_rows, s_cols, s0, s1, shape=(s_rows, s1 - s0))
    return StoragePlan(slots=slots, metadata=metadata)


def shard_grid_slots(
    weight: WeightStorageLike,
    grid: SlotGrid,
    dim: int,
    start: int,
    length: int,
) -> dict[str, torch.Tensor]:
    """Copy one aligned row or column partition for a 2-D grid-aligned weight."""
    if dim == 1 and grid.col_align > 1 and (start % grid.col_align or length % grid.col_align):
        raise ValueError(
            f"input-channel shards must align to {grid.col_align_label} {grid.col_align}"
        )
    exported = weight._export_storage_tensors()
    tensors: dict[str, torch.Tensor] = {}
    for name, (r_div, c_div) in grid.axes.items():
        div = r_div if dim == 0 else c_div
        val = exported[name]
        if div is not None:
            val = val.narrow(dim, start // div, length // div)
        tensors[name] = val.clone(memory_format=torch.contiguous_format)
    return tensors


def merge_dense_slots_dim0(
    weights: Sequence[WeightStorageLike],
    slot_names: Sequence[str],
    *,
    stack: bool,
) -> dict[str, torch.Tensor]:
    """Stack or concatenate dense dim-0 storage slots into fresh contiguous tensors."""
    if stack:
        return {
            name: torch.stack([getattr(w, name) for w in weights], dim=0) for name in slot_names
        }
    if len(weights) == 1:
        first = weights[0]
        return {
            name: getattr(first, name).clone(memory_format=torch.contiguous_format)
            for name in slot_names
        }
    return {name: torch.cat([getattr(w, name) for w in weights], dim=0) for name in slot_names}


def fixed_slot_slice_plans(
    exported: Mapping[str, torch.Tensor],
    metadata: Mapping[str, object],
    indices: Sequence[int],
    *,
    skip: frozenset[str] = frozenset(),
    extra_slots: Callable[[int], Mapping[str, SliceSpan]] | None = None,
) -> tuple[StoragePlan, ...]:
    """Build contiguous 3-D→2-D slot slice plans from leading-dim ``num_slots`` storage tensors."""
    slot_specs = tuple(
        (name, inner_shape, math.prod(inner_shape))
        for name, tensor in exported.items()
        if name not in skip
        for inner_shape in (tuple(int(d) for d in tensor.shape[1:]),)
    )
    plans: list[StoragePlan] = []
    for index in indices:
        slots: dict[str, StorageSlotSpec] = {
            name: SlotSpan(index * inner_numel, inner_shape)
            for name, inner_shape, inner_numel in slot_specs
        }
        if extra_slots is not None:
            slots.update(extra_slots(index))
        plans.append(StoragePlan(slots=slots, metadata=dict(metadata)))
    return tuple(plans)


def strided_2d_slot_span(
    rows: int,
    cols: int,
    start: int,
    end: int,
    *,
    inner: int = 1,
    shape: tuple[int, ...],
) -> SlotSpan | StridedSlotSpan:
    """Return a contiguous :class:`SlotSpan` when possible, else a :class:`StridedSlotSpan`."""
    length = end - start
    if rows == 0 or length == 0 or inner == 0:
        return SlotSpan(0, shape)
    if rows == 1:
        return SlotSpan(start * inner, shape)
    if start == 0 and end == cols:
        return SlotSpan(0, shape)
    return StridedSlotSpan(
        offset=start * inner,
        chunk=length * inner,
        stride=cols * inner,
        num_chunks=rows,
        shape=shape,
    )


def merge_slot_spec(
    num_inputs: int,
    *,
    total_dim0: int,
    tail_shape: tuple[int, ...],
    stack: bool,
) -> ConcatSlotSpan:
    """Build a ``ConcatSlotSpan`` for dim-0 ``cat_plan`` or ``stack_plan`` on dense slots."""
    parts: tuple[tuple[int, SliceSpan], ...] = (
        tuple((i, SlotSpan(0, (1, *tail_shape))) for i in range(num_inputs))
        if stack
        else tuple((i, None) for i in range(num_inputs))
    )
    return ConcatSlotSpan(parts, (total_dim0, *tail_shape))


def plan_dense_merge_dim0(
    weights: Sequence[WeightStorageLike],
    slot_names: Sequence[str],
    *,
    cpu_slots: Sequence[Mapping[str, torch.Tensor] | None] | None,
    stack: bool,
    extra_slots: Mapping[str, StorageSlotSpec] | None = None,
) -> StoragePlan:
    """Build a dim-0 ``cat_plan`` or ``stack_plan`` for dense row/slot-aligned storage slots."""
    validate_empty_cpu_slots(weights, cpu_slots, operation="stack_plan" if stack else "cat_plan")
    first = weights[0]
    first_exported = first._export_storage_tensors()
    total_dim0 = len(weights) if stack else sum(int(w.shape[0]) for w in weights)
    tail = 0 if stack else 1
    slots: dict[str, StorageSlotSpec] = {
        name: merge_slot_spec(
            len(weights),
            total_dim0=total_dim0,
            tail_shape=tuple(int(d) for d in first_exported[name].shape[tail:]),
            stack=stack,
        )
        for name in slot_names
    }
    if extra_slots:
        slots.update(extra_slots)
    return StoragePlan(slots=slots, metadata=first._export_metadata())


def validate_empty_cpu_slots(
    weights: Sequence[object],
    cpu_slots: Sequence[Mapping[str, torch.Tensor] | None] | None,
    *,
    operation: str,
) -> None:
    """Reject unexpected ``cpu_slots`` entries on weights that need no host metadata."""
    for idx, weight in enumerate(weights):
        cs = None if cpu_slots is None else cpu_slots[idx]
        validate_cpu_slot_mapping(weight, {} if cs is None else cs, operation=operation)


def validate_transcode_target(
    source: WeightStorageLike,
    target: torch.Tensor,
    *,
    target_buffers: Sequence[tuple[str, torch.Tensor]] | None = None,
    written_buffers: Sequence[torch.Tensor] | None = None,
) -> None:
    """Validate shape, dtype, device, mutability, autograd, and aliasing for transcode ``out``."""
    cls_name = type(source).__name__
    resolved_buffers: Sequence[tuple[str, torch.Tensor]] = (
        (("out", target),) if target_buffers is None else target_buffers
    )
    for label, buf in resolved_buffers:
        require_strided(buf, name=f"{cls_name} transcode {label}")
    if target_buffers is None and not target.is_contiguous():
        raise ValueError(f"{cls_name} transcode out must be contiguous")
    if tuple(target.shape) != tuple(source.shape):
        raise ValueError(
            f"{cls_name} transcode out shape mismatch: "
            f"expected {tuple(source.shape)}, got {tuple(target.shape)}"
        )
    if target.dtype is not source.dtype:
        raise ValueError(
            f"{cls_name} transcode out dtype mismatch: expected {source.dtype}, got {target.dtype}"
        )
    if target.device != source.device:
        raise ValueError(
            f"{cls_name} transcode requires source and out on the same device, "
            f"got {source.device} and {target.device}"
        )
    buffers = tuple(buf for _, buf in resolved_buffers)
    for label, buf in resolved_buffers:
        check_tensor_mutability(buf, name=f"{cls_name} transcode {label}")
    source_tensors = source._storage_tensors()
    reject_autograd(
        source if isinstance(source, torch.Tensor) else None,
        *source_tensors,
        *buffers,
        operator=f"{cls_name}.transcode",
    )
    for idx, dst in enumerate(buffers):
        for other in buffers[idx + 1 :]:
            if tensors_may_overlap(dst, other, conservative_under_compile=True):
                raise ValueError(
                    f"{cls_name} transcode out storage tensors must not alias each other"
                )
    checked_writes = buffers if written_buffers is None else written_buffers
    for dst in checked_writes:
        if any(
            tensors_may_overlap(dst, src, conservative_under_compile=True) for src in source_tensors
        ):
            raise ValueError(f"{cls_name} transcode out must not alias source storage")


def parse_storage_tensors(
    cls_name: str,
    tensors: object,
    *,
    required_names: Sequence[str],
    optional_names: Sequence[str],
) -> tuple[list[torch.Tensor], dict[str, torch.Tensor | None]]:
    """Validate and unpack required/optional plain storage tensors for ``from_storage``."""
    checked = validate_mapping_keys(
        tensors,
        required=required_names,
        optional=optional_names,
        subject=f"{cls_name} from_storage tensors",
        missing_label=f"{cls_name} from_storage missing required tensors",
        extra_label=f"{cls_name} from_storage received unexpected tensors",
    )
    required: list[torch.Tensor] = []
    for name in required_names:
        value = checked[name]
        if not is_plain_tensor(value):
            raise TypeError(f"{cls_name} from_storage tensor {name!r} must be a plain torch.Tensor")
        required.append(value)

    optional: dict[str, torch.Tensor | None] = {}
    for name in optional_names:
        if name not in checked:
            continue
        value = checked[name]
        if value is not None and not is_plain_tensor(value):
            raise TypeError(
                f"{cls_name} from_storage optional tensor {name!r} must be a plain "
                "torch.Tensor or None"
            )
        optional[name] = value
    return required, optional


def parse_storage_metadata(
    cls_name: str,
    metadata: object,
    *,
    required_names: Sequence[str],
    optional_names: Sequence[str],
) -> tuple[list[Any], dict[str, Any]]:
    """Validate and unpack required/optional non-tensor metadata for ``from_storage``."""
    if not isinstance(metadata, Mapping):
        raise TypeError(
            f"{cls_name} from_storage metadata must be a mapping, got {type(metadata).__name__}"
        )
    if "transposed" in metadata:
        raise ValueError(f"{cls_name} from_storage does not accept transposed weight metadata")
    filtered_optional = [name for name in optional_names if name != "transposed"]
    checked = validate_mapping_keys(
        metadata,
        required=required_names,
        optional=filtered_optional,
        subject=f"{cls_name} from_storage metadata",
        missing_label=f"{cls_name} from_storage missing required metadata",
        extra_label=f"{cls_name} from_storage received unexpected metadata",
    )
    for key, value in checked.items():
        if isinstance(value, torch.Tensor):
            raise TypeError(f"{cls_name} from_storage metadata {key!r} must not contain tensors")
    return (
        [checked[name] for name in required_names],
        {name: checked[name] for name in filtered_optional if name in checked},
    )


def merge_kind(weights: Sequence[WeightStorageLike], *, stack: bool) -> str:
    """Return a human-readable description of a dim-0 weight merge operation."""
    if stack:
        return "2-D to 3-D slot stacking"
    return "3-D slot concatenation" if weights[0].ndim == 3 else "row concatenation"


def validate_shared_merge_attrs(
    cls_name: str,
    weights: Sequence[WeightStorageLike],
    *,
    op_name: str,
) -> None:
    """Verify matching device, logical dtype, and export metadata across merged weights."""
    first = weights[0]
    device = first.device
    dtype = first.dtype
    first_attrs = first._merge_compatible_metadata()
    first_dtypes = {name: tensor.dtype for name, tensor in first._export_storage_tensors().items()}
    for weight in weights:
        weight._validate_storage_for_export()
        if weight.device != device:
            raise ValueError(
                f"{cls_name} {op_name} requires all weights on {device}, got {weight.device}"
            )
        if weight.dtype is not dtype:
            raise ValueError(
                f"{cls_name} {op_name} requires matching logical dtype {dtype}, got {weight.dtype}"
            )
        attrs = weight._merge_compatible_metadata()
        if attrs != first_attrs:
            raise ValueError(
                f"{cls_name} {op_name} requires matching quantization metadata: "
                f"{first_attrs} vs {attrs}"
            )
        for name, tensor in weight._export_storage_tensors().items():
            expected_dtype = first_dtypes.setdefault(name, tensor.dtype)
            if tensor.dtype is not expected_dtype:
                raise ValueError(
                    f"{cls_name} {op_name} requires matching storage dtype for {name!r}: "
                    f"{expected_dtype} vs {tensor.dtype}"
                )


def validate_merge_shapes(
    cls_name: str,
    weights: Sequence[WeightStorageLike],
    *,
    stack: bool,
) -> None:
    """Verify compatible non-merged dimensions across ``cat`` / ``stack`` inputs."""
    op_name = "stack" if stack else "cat"
    first = weights[0]
    slice_start = 0 if stack else 1
    expected = tuple(first.shape[slice_start:])
    scalar_dim = not stack and first.ndim == 2
    label = "shape" if stack else ("in_features" if scalar_dim else "per-slot shape")
    for weight in weights[1:]:
        actual = tuple(weight.shape[slice_start:])
        if actual != expected:
            exp_val: object = expected[0] if scalar_dim else expected
            act_val: object = actual[0] if scalar_dim else actual
            raise ValueError(
                f"{cls_name} {op_name} requires matching {label} {exp_val}, got {act_val}"
            )


def validate_plan_inputs(
    cls_name: str,
    weights: Sequence[WeightStorageLike],
    cpu_slots: Sequence[Mapping[str, torch.Tensor] | None] | None,
    *,
    operation: str,
) -> tuple[Mapping[str, torch.Tensor] | None, ...] | None:
    """Verify contiguous storage and optional per-weight ``cpu_slots`` length for merge plans."""
    for weight in weights:
        exported = weight._export_storage_tensors()
        if any(not tensor.is_contiguous() for tensor in exported.values()):
            raise ValueError(f"{cls_name} {operation} requires contiguous storage")
    if cpu_slots is None:
        return None
    if isinstance(cpu_slots, (str, bytes, bytearray)) or not isinstance(cpu_slots, Sequence):
        raise TypeError(f"{operation} cpu_slots must be a sequence or None")
    resolved = tuple(cpu_slots)
    if len(resolved) != len(weights):
        raise ValueError(
            f"{cls_name} {operation} cpu_slots length ({len(resolved)}) != "
            f"weights length ({len(weights)})"
        )
    return resolved


__all__ = [
    "FULL_CHUNK",
    "WEIGHT_CHUNK_ELEMENTS",
    "ConcatSlotSpan",
    "GatherSlotSpan",
    "RowChunk",
    "SliceSpan",
    "SlotGrid",
    "SlotSpan",
    "StoragePlan",
    "StorageSlotSpec",
    "StridedSlotSpan",
    "WeightCapabilities",
    "WeightStorageLike",
    "canonicalize_slot_storage",
    "fixed_slot_slice_plans",
    "is_plain_tensor",
    "is_slot_contiguous",
    "iter_slot_row_chunks",
    "merge_dense_slots_dim0",
    "merge_kind",
    "merge_slot_spec",
    "normalize_slot_indices",
    "parse_storage_metadata",
    "parse_storage_tensors",
    "plan_dense_merge_dim0",
    "plan_grid_slice",
    "plan_slot_row_chunks",
    "require_untransposed",
    "select_slot_rows",
    "shard_grid_slots",
    "strided_2d_slot_span",
    "validate_col_slice_bounds",
    "validate_cpu_slot_mapping",
    "validate_empty_cpu_slots",
    "validate_mapping_keys",
    "validate_merge_shapes",
    "validate_plan_inputs",
    "validate_row_slice_bounds",
    "validate_shared_merge_attrs",
    "validate_transcode_target",
]
