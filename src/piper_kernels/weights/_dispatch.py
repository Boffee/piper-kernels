"""Shared base class, dispatch helpers, and zero-copy storage boundary for quantized weights."""

from __future__ import annotations

import functools
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple, Self, cast

import torch
from torch.utils._python_dispatch import return_and_correct_aliasing

from piper_kernels._source_hash import package_source_digest
from piper_kernels._validation import is_fake_tensor

if TYPE_CHECKING:
    from torch._ops import OpOverload

_IGNORED_COPY_METADATA = frozenset({"dtype", "transposed"})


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


@functools.cache
def _package_source_hash() -> str:
    """Return a cached SHA-256 digest hex string of all piper_kernels Python modules."""
    return package_source_digest(Path(__file__).resolve().parents[1]).hex()


def require_untransposed(weight: QuantizedWeight, operation: str) -> None:
    """Reject operations that would interpret a transpose as canonical storage."""
    if weight.transposed:
        raise NotImplementedError(
            f"{type(weight).__name__} {operation} does not support a transposed weight"
        )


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


def validate_cpu_slot_mapping(
    weight: QuantizedWeight,
    cpu_slots: object,
    *,
    expected_names: Sequence[str] = (),
    optional_names: Sequence[str] = (),
    operation: str = "validate_cpu_slots",
) -> dict[str, torch.Tensor]:
    """Validate a mapping of CPU-resident storage slots required by a weight format."""
    if not isinstance(cpu_slots, Mapping):
        raise TypeError(
            f"{type(weight).__name__} {operation} cpu_slots must be a mapping, "
            f"got {type(cpu_slots).__name__}"
        )
    allowed = set(expected_names) | set(optional_names)
    missing = [name for name in expected_names if name not in cpu_slots]
    if missing:
        raise ValueError(f"{type(weight).__name__} {operation} missing CPU slots: {missing}")
    extra = sorted(set(cpu_slots) - allowed)
    if extra:
        raise ValueError(
            f"{type(weight).__name__} {operation} received unexpected CPU slots: {extra}"
        )
    present_names = [
        *expected_names,
        *(name for name in optional_names if name in cpu_slots),
    ]
    validated: dict[str, torch.Tensor] = {}
    for name in present_names:
        value = cpu_slots[name]
        if not isinstance(value, torch.Tensor) or isinstance(value, QuantizedWeight):
            raise TypeError(
                f"{type(weight).__name__} {operation} slot {name!r} must be a plain torch.Tensor"
            )
        if value.layout is not torch.strided:
            raise ValueError(
                f"{type(weight).__name__} {operation} slot {name!r} must use strided layout"
            )
        if is_fake_tensor(value) or value.device.type != "cpu":
            raise ValueError(
                f"{type(weight).__name__} {operation} slot {name!r} must be a materialized CPU "
                f"tensor, got {value.device}"
            )
        validated[name] = value
    return validated


def validate_row_slice_bounds(
    weight: QuantizedWeight,
    start: int,
    end: int,
    *,
    cpu_slots: object = None,
    expected_cpu_slots: Sequence[str] = (),
) -> tuple[int, int, dict[str, torch.Tensor], dict[str, object]]:
    """Validate 2-D untransposed row-slice bounds, storage, and optional CPU slots."""
    require_untransposed(weight, "row_slice_plan")
    if weight.ndim != 2:
        raise NotImplementedError(f"{type(weight).__name__} row_slice_plan requires a 2-D weight")
    weight._validate_storage_for_export()
    if type(start) is not int or type(end) is not int:
        raise TypeError("row_slice_plan start and end must be concrete integers")
    rows, cols = int(weight.shape[0]), int(weight.shape[1])
    if start < 0 or end < start or end > rows:
        raise ValueError(
            f"{type(weight).__name__} row_slice_plan requires 0 <= start <= end <= {rows}, "
            f"got [{start}, {end})"
        )
    resolved_cpu_slots = {} if cpu_slots is None else cpu_slots
    validated_cpu = validate_cpu_slot_mapping(
        weight,
        resolved_cpu_slots,
        expected_names=expected_cpu_slots,
        operation="row_slice_plan",
    )
    metadata: dict[str, object] = dict(weight._export_metadata())
    return rows, cols, validated_cpu, metadata


def validate_col_slice_bounds(
    weight: QuantizedWeight,
    start: int,
    end: int,
    *,
    alignment: int = 1,
    cpu_slots: object = None,
    expected_cpu_slots: Sequence[str] = (),
) -> tuple[int, int, dict[str, torch.Tensor], dict[str, object]]:
    """Validate 2-D untransposed column-slice bounds, alignment, storage, and optional CPU slots."""
    require_untransposed(weight, "col_slice_plan")
    if weight.ndim != 2:
        raise NotImplementedError(f"{type(weight).__name__} col_slice_plan requires a 2-D weight")
    weight._validate_storage_for_export()
    if type(start) is not int or type(end) is not int:
        raise TypeError("col_slice_plan start and end must be concrete integers")
    rows, cols = int(weight.shape[0]), int(weight.shape[1])
    if start < 0 or end < start or end > cols:
        raise ValueError(
            f"{type(weight).__name__} col_slice_plan requires 0 <= start <= end <= {cols}, "
            f"got [{start}, {end})"
        )
    length = end - start
    if alignment > 1 and (start % alignment or length % alignment):
        raise ValueError(
            f"{type(weight).__name__} col_slice_plan requires start and length to align to "
            f"{alignment}, got [{start}, {end})"
        )
    resolved_cpu_slots = {} if cpu_slots is None else cpu_slots
    validated_cpu = validate_cpu_slot_mapping(
        weight,
        resolved_cpu_slots,
        expected_names=expected_cpu_slots,
        operation="col_slice_plan",
    )
    metadata: dict[str, object] = dict(weight._export_metadata())
    return rows, cols, validated_cpu, metadata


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
    if rows == 0 or length == 0:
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


def validate_empty_active_args(
    weight: QuantizedWeight,
    target_type: object,
    device: object,
) -> torch.device:
    """Validate ``empty_active`` source state, target class, and destination device."""
    require_untransposed(weight, "empty_active")
    weight._validate_storage_for_export()
    if not isinstance(target_type, type) or not issubclass(target_type, torch.Tensor):
        raise TypeError(
            f"{type(weight).__name__} empty_active target_type must be a torch.Tensor subclass, "
            f"got {target_type!r}"
        )
    if not isinstance(device, (torch.device, str)):
        raise TypeError(
            f"{type(weight).__name__} empty_active device must be torch.device or str, "
            f"got {type(device).__name__}"
        )
    try:
        return torch.device(device)
    except (RuntimeError, ValueError) as error:
        raise ValueError(
            f"{type(weight).__name__} empty_active invalid device: {device!r}"
        ) from error


def validate_transcode_target_type(
    source: QuantizedWeight,
    target: object,
    *,
    supported_types: tuple[type[torch.Tensor], ...],
) -> None:
    """Validate untransposed source storage and check whether ``target`` has a supported type."""
    require_untransposed(source, "transcode_into")
    source._validate_storage_for_export()
    if not isinstance(target, torch.Tensor):
        raise TypeError(
            f"{type(source).__name__} transcode_into target must be a torch.Tensor, "
            f"got {type(target).__name__}"
        )
    if type(target) not in supported_types:
        raise NotImplementedError(
            f"{type(source).__name__} does not support transcoding into {type(target).__name__}"
        )


def _decompose_dispatch(
    func: OpOverload,
    _types: tuple[type, ...],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> object:
    return func.decompose(*args, **kwargs)


def _alias_or_detach_dispatch(
    func: Callable[..., torch.Tensor],
    _types: tuple[type, ...],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> torch.Tensor:
    return cast(
        torch.Tensor,
        return_and_correct_aliasing(
            func,
            args,
            kwargs,
            cast("QuantizedWeight", args[0])._apply_fn_to_data(
                lambda value: func(value, *args[1:], **kwargs)
            ),
        ),
    )


def _compatible_shallow_copy_dispatch(
    _func: Callable[..., object],
    _types: tuple[type, ...],
    args: tuple[Any, ...],
    _kwargs: dict[str, Any],
) -> bool:
    return type(args[0]) is type(args[1]) and args[0].shape == args[1].shape


def unsupported_operation_dispatch(
    func: Callable[..., torch.Tensor],
    _types: tuple[type, ...],
    _args: tuple[Any, ...],
    _kwargs: dict[str, Any],
) -> torch.Tensor:
    """Reject operations without an implementation that preserves quantized weights."""
    raise NotImplementedError(f"Piper quantized weights do not support {func}")


def _explicit_to_copy_args(
    args: tuple[object, ...],
    kwargs: dict[str, object],
) -> tuple[tuple[object, ...], dict[str, object]] | None:
    """Remove an explicit true ``copy`` before parsing ``Tensor.to`` arguments."""
    parsed_args = args
    parsed_kwargs = dict(kwargs)
    if "copy" in parsed_kwargs:
        copy = parsed_kwargs.pop("copy")
    else:
        copy_index = 2 if args and isinstance(args[0], (torch.Tensor, torch.dtype)) else 3
        if len(args) <= copy_index:
            return None
        copy = args[copy_index]
        parsed_args = (*args[:copy_index], *args[copy_index + 1 :])
    if copy is not True:
        return None
    return parsed_args, parsed_kwargs


def _to_copy_dispatch(
    func: Callable[..., torch.Tensor],
    _types: tuple[type, ...],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> torch.Tensor:
    """Preserve quantized storage across logical dtype and device conversion."""
    tensor = cast(QuantizedWeight, args[0])
    format_name = tensor._format_name
    arguments = dict(kwargs)
    dtype = arguments.pop("dtype", tensor.dtype)
    device = arguments.pop("device", tensor.device)
    non_blocking = arguments.pop("non_blocking", False)
    copy = arguments.pop("copy", False)
    memory_format = arguments.pop("memory_format", None)
    tensor._validate_memory_format(memory_format)
    layout = arguments.pop("layout", None)
    pin_memory = arguments.pop("pin_memory", None)
    if arguments:
        raise NotImplementedError(f"unsupported {format_name} conversion arguments: {arguments}")
    if dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError(f"{format_name} logical dtype must be floating point, got {dtype}")
    metadata_only = (
        torch.device(device) == tensor.device
        and dtype is not tensor.dtype
        and not copy
        and memory_format in (None, torch.preserve_format)
        and layout in (None, tensor.layout)
        and pin_memory is None
    )
    moved = (
        tensor
        if metadata_only
        else tensor._apply_fn_to_data(
            lambda value: func(value, device=device, non_blocking=non_blocking)
        )
    )
    if dtype is not moved.dtype:
        moved = moved._rebuild_with_logical_dtype(dtype)
    return cast(
        torch.Tensor,
        return_and_correct_aliasing(func, args, kwargs, moved),
    )


def _copy_dispatch(
    _func: Callable[..., torch.Tensor],
    _types: tuple[type, ...],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> torch.Tensor:
    dst = args[0]
    src = args[1]
    non_blocking = bool(args[2] if len(args) > 2 else kwargs.get("non_blocking", False))
    if type(dst) is not type(src):
        raise NotImplementedError(f"cannot copy {type(src).__name__} into {type(dst).__name__}")
    dst_weight = cast(QuantizedWeight, dst)
    src_weight = cast(QuantizedWeight, src)
    dst_tensors = dst_weight._copy_storage_tensors("copy_")
    src_tensors = src_weight._copy_storage_tensors("copy_")
    if tuple(dst_weight.shape) != tuple(src_weight.shape):
        raise RuntimeError(
            f"shape mismatch in quantized weight copy_: {tuple(dst_weight.shape)} vs "
            f"{tuple(src_weight.shape)}"
        )

    dst_meta = {
        k: v for k, v in dst_weight._export_metadata().items() if k not in _IGNORED_COPY_METADATA
    }
    src_meta = {
        k: v for k, v in src_weight._export_metadata().items() if k not in _IGNORED_COPY_METADATA
    }
    if dst_meta != src_meta:
        raise NotImplementedError(
            f"quantized metadata mismatch in {type(dst_weight).__name__} copy_: "
            f"{dst_meta} vs {src_meta}"
        )
    if set(dst_tensors) != set(src_tensors):
        raise ValueError(
            f"quantized weight storage tensors do not match: {sorted(dst_tensors)} "
            f"vs {sorted(src_tensors)}"
        )
    for name, dst_val in dst_tensors.items():
        src_val = src_tensors[name]
        if dst_val.dtype is not src_val.dtype or tuple(dst_val.shape) != tuple(src_val.shape):
            raise ValueError(
                f"quantized weight storage tensor {name!r} mismatch in "
                f"{type(dst_weight).__name__} copy_: "
                f"{dst_val.dtype} {tuple(dst_val.shape)} vs {src_val.dtype} {tuple(src_val.shape)}"
            )

    for name, dst_val in dst_tensors.items():
        src_val = src_tensors[name]
        if dst_val is not src_val:
            dst_val.copy_(src_val, non_blocking=non_blocking)
    return cast(torch.Tensor, dst_weight)


def _is_pinned_dispatch(
    func: Callable[..., object],
    _types: tuple[type, ...],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> bool:
    weight = cast(QuantizedWeight, args[0])
    names, _ = weight.__tensor_flatten__()
    return all(bool(func(getattr(weight, name), *args[1:], **kwargs)) for name in names)


def _pin_memory_dispatch(
    func: Callable[..., torch.Tensor],
    _types: tuple[type, ...],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> torch.Tensor:
    weight = cast(QuantizedWeight, args[0])
    return cast(
        torch.Tensor,
        weight._apply_fn_to_data(lambda value: func(value, *args[1:], **kwargs)),
    )


def _validate_shared_merge_attrs(
    cls: type[QuantizedWeight],
    weights: tuple[QuantizedWeight, ...],
    *,
    op_name: str,
) -> None:
    first = weights[0]
    device = first.device
    dtype = first.dtype
    first_attrs = first._export_metadata()
    for weight in weights:
        weight._validate_storage_for_export()
        if weight.device != device:
            raise ValueError(
                f"{cls.__name__} {op_name} requires all weights on {device}, got {weight.device}"
            )
        if weight.dtype is not dtype:
            raise ValueError(
                f"{cls.__name__} {op_name} requires matching logical dtype {dtype}, "
                f"got {weight.dtype}"
            )
        attrs = weight._export_metadata()
        if attrs != first_attrs:
            raise ValueError(
                f"{cls.__name__} {op_name} requires matching quantization metadata: "
                f"{first_attrs} vs {attrs}"
            )


def _validate_merge_types(
    tensors: tuple[object, ...],
    *,
    op_verb: str,
    expected_cls: type[QuantizedWeight] | None,
) -> tuple[type[QuantizedWeight], tuple[QuantizedWeight, ...]]:
    first = tensors[0]
    if not isinstance(first, QuantizedWeight):
        other = next((t for t in tensors if isinstance(t, QuantizedWeight)), None)
        if other is not None:
            raise NotImplementedError(
                f"cannot {op_verb} {type(first).__name__} with {type(other).__name__}"
            )
        raise TypeError(f"expected QuantizedWeight entries, got {type(first).__name__}")
    cls = type(first) if expected_cls is None else expected_cls
    if type(first) is not cls:
        raise NotImplementedError(f"cannot {op_verb} {cls.__name__} with {type(first).__name__}")
    for tensor in tensors[1:]:
        if type(tensor) is not cls:
            raise NotImplementedError(
                f"cannot {op_verb} {cls.__name__} with {type(tensor).__name__}"
            )
    return cls, cast(tuple[QuantizedWeight, ...], tensors)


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


def validate_empty_cpu_slots(
    weights: Sequence[QuantizedWeight],
    cpu_slots: Sequence[Mapping[str, torch.Tensor] | None] | None,
    *,
    operation: str,
) -> None:
    """Reject unexpected ``cpu_slots`` entries on weights that need no host metadata."""
    for idx, weight in enumerate(weights):
        cs = None if cpu_slots is None else cpu_slots[idx]
        validate_cpu_slot_mapping(weight, {} if cs is None else cs, operation=operation)


def _merge_kind(weights: Sequence[QuantizedWeight], *, stack: bool) -> str:
    if stack:
        return "2-D to 3-D slot stacking"
    return "3-D slot concatenation" if weights[0].ndim == 3 else "row concatenation"


def _validate_merge_shapes(
    cls: type[QuantizedWeight],
    weights: tuple[QuantizedWeight, ...],
    *,
    stack: bool,
) -> None:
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
                f"{cls.__name__} {op_name} requires matching {label} {exp_val}, got {act_val}"
            )


def _validate_merge_args(
    tensors: tuple[object, ...],
    dim: object,
    *,
    stack: bool,
    expected_cls: type[QuantizedWeight] | None = None,
) -> tuple[type[QuantizedWeight], tuple[QuantizedWeight, ...]]:
    op_name = "stack" if stack else "cat"
    op_verb = "stack" if stack else "concatenate"
    if not tensors:
        raise RuntimeError(f"torch.{op_name}(): expected a non-empty list of Tensors")
    if type(dim) is not int:
        raise TypeError(f"quantized weight {op_name} dim must be a concrete integer")

    cls, weights = _validate_merge_types(tensors, op_verb=op_verb, expected_cls=expected_cls)
    for weight in weights:
        require_untransposed(weight, op_name)
        if stack:
            if weight.ndim != 2:
                raise NotImplementedError(f"{cls.__name__} stack requires 2-D weights")
        elif weight.ndim not in (2, 3):
            raise NotImplementedError(f"{cls.__name__} cat requires 2-D or 3-D weights")

    ndim = weights[0].ndim
    if not stack:
        for weight in weights[1:]:
            if weight.ndim != ndim:
                raise ValueError(
                    f"{cls.__name__} cat requires all weights to have the same ndim, "
                    f"got {ndim} and {weight.ndim}"
                )

    out_ndim = 3 if stack else ndim
    if dim < -out_ndim or dim >= out_ndim:
        target_desc = "stacking 2-D quantized weights" if stack else f"a {ndim}-D quantized weight"
        raise IndexError(f"dimension out of range for {target_desc}")
    if dim % out_ndim != 0:
        axis_desc = "output rows" if out_ndim == 2 else "slots"
        raise NotImplementedError(
            f"{cls.__name__} {op_name} only supports dim=0 ({axis_desc}), got dim={dim}"
        )

    _validate_shared_merge_attrs(cls, weights, op_name=op_name)
    _validate_merge_shapes(cls, weights, stack=stack)
    return cls, weights


def _validate_plan_inputs(
    cls: type[QuantizedWeight],
    weights: tuple[QuantizedWeight, ...],
    cpu_slots: Sequence[Mapping[str, torch.Tensor] | None] | None,
    *,
    operation: str,
) -> tuple[Mapping[str, torch.Tensor] | None, ...] | None:
    for weight in weights:
        exported = weight._export_storage_tensors()
        if any(not tensor.is_contiguous() for tensor in exported.values()):
            raise ValueError(f"{cls.__name__} {operation} requires contiguous storage")
    if cpu_slots is None:
        return None
    if isinstance(cpu_slots, (str, bytes, bytearray)) or not isinstance(cpu_slots, Sequence):
        raise TypeError(f"{operation} cpu_slots must be a sequence or None")
    resolved = tuple(cpu_slots)
    if len(resolved) != len(weights):
        raise ValueError(
            f"{cls.__name__} {operation} cpu_slots length ({len(resolved)}) != "
            f"weights length ({len(weights)})"
        )
    return resolved


def _cat_dispatch(
    _func: Callable[..., torch.Tensor],
    _types: tuple[type, ...],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> torch.Tensor:
    tensors = tuple(args[0])
    dim = args[1] if len(args) > 1 else kwargs.get("dim", 0)
    cls, weights = _validate_merge_args(tensors, dim, stack=False)
    return cls._merge_dim0(weights, stack=False)


def _stack_dispatch(
    _func: Callable[..., torch.Tensor],
    _types: tuple[type, ...],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> torch.Tensor:
    tensors = tuple(args[0])
    dim = args[1] if len(args) > 1 else kwargs.get("dim", 0)
    cls, weights = _validate_merge_args(tensors, dim, stack=True)
    return cls._merge_dim0(weights, stack=True)


class QuantizedWeight(torch.Tensor):
    """Base tensor subclass for Piper quantized weights and zero-copy storage transport.

    Provides format-independent checkpoint transport (:meth:`as_storage`, :meth:`from_storage`,
    :func:`~piper_kernels.weights.encode_weight_metadata` /
    :func:`~piper_kernels.weights.decode_weight_metadata`), meta-safe :attr:`capabilities`,
    offline host validation (:meth:`validate_cpu_slots`), zero-I/O storage planning
    (:meth:`row_slice_plan`, :meth:`col_slice_plan`, :meth:`slot_slice_plans`,
    :meth:`cat_plan`, :meth:`stack_plan`, :meth:`align_storage_layout_plan`),
    :meth:`align_storage_layout`, and :meth:`empty_active` / :meth:`transcode_into`.

    Compatible untransposed 2-D/3-D weights support ``torch.cat`` / ``torch.stack`` along
    ``dim=0`` (owning copy; ``ConvRotTrellisTensor`` rejects ``cat``/``stack`` inside
    ``torch.compile``) and zero-copy ``unsqueeze(0)`` (2-D -> 3-D rejects
    ``act_per_tensor_scale``). Use ``load_state_dict(..., assign=True)`` to preserve wrapped
    storage and register subclasses with ``torch.serialization.safe_globals`` for
    ``weights_only=True``.
    """

    tensor_data_names: ClassVar[tuple[str, ...]]
    tensor_attribute_names: ClassVar[tuple[str, ...]]
    optional_tensor_data_names: ClassVar[tuple[str, ...]] = ()
    optional_tensor_attribute_names: ClassVar[tuple[str, ...]] = ()
    cpu_validated_slots: ClassVar[tuple[str, ...]] = ()
    variable_storage_slots: ClassVar[tuple[tuple[str, str], ...]] = ()
    format_id: ClassVar[str] = ""

    _format_name: ClassVar[str]
    _ATEN_OP_TABLE: ClassVar[dict[Any, Callable[..., Any]]] = {}
    _TORCH_FN_TABLE: ClassVar[dict[Any, Callable[..., Any]]] = {}

    transposed: bool = False

    def __init__(self, *args: object, **kwargs: object) -> None:
        del args, kwargs

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        cls._ATEN_OP_TABLE = {}
        cls._TORCH_FN_TABLE = {}
        for parent in reversed(cls.__bases__):
            if isinstance(parent, type) and issubclass(parent, QuantizedWeight):
                cls._ATEN_OP_TABLE.update(parent._ATEN_OP_TABLE)
                cls._TORCH_FN_TABLE.update(parent._TORCH_FN_TABLE)

    @classmethod
    def implements[Fn: Callable[..., object]](
        cls,
        aten_ops: object | Sequence[object],
    ) -> Callable[[Fn], Fn]:
        """Register an ATen operator handler for this quantized weight subclass."""
        ops = aten_ops if isinstance(aten_ops, (list, tuple)) else [aten_ops]

        def decorator(fn: Fn) -> Fn:
            for op in ops:
                cls._ATEN_OP_TABLE[op] = fn
            return fn

        return decorator

    @classmethod
    def implements_torch_function[Fn: Callable[..., object]](
        cls,
        torch_fns: object | Sequence[object],
    ) -> Callable[[Fn], Fn]:
        """Register a ``__torch_function__`` handler for this quantized weight subclass."""
        fns = torch_fns if isinstance(torch_fns, (list, tuple)) else [torch_fns]

        def decorator(fn: Fn) -> Fn:
            for fn_key in fns:
                cls._TORCH_FN_TABLE[fn_key] = fn
            return fn

        return decorator

    @classmethod
    def __torch_function__(
        cls,
        func: Callable[..., Any],
        types: tuple[type, ...],
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> object:
        # object: dispatched torch functions can return tensors, tuples, bools, or None.
        resolved_kwargs = {} if kwargs is None else kwargs
        handler = cls._TORCH_FN_TABLE.get(func)
        if handler is not None:
            return handler(func, types, args, resolved_kwargs)
        with torch._C.DisableTorchFunctionSubclass():
            return func(*args, **resolved_kwargs)

    @classmethod
    def __torch_dispatch__(
        cls,
        func: OpOverload,
        types: tuple[type, ...],
        args: tuple[Any, ...],
        kwargs: dict[str, Any] | None = None,
    ) -> object:
        """Dispatch registered ATen ops and preserve inference-mode decomposition/view rules."""
        # object: an op returns whatever its schema declares, not only tensors.
        resolved_kwargs = {} if kwargs is None else kwargs
        handler = cls._ATEN_OP_TABLE.get(func)
        if handler is None:
            decomposed = func.decompose(*args, **resolved_kwargs)
            if decomposed is not NotImplemented:
                return decomposed
            arg_types = tuple(type(arg) for arg in args)
            kwarg_types = {key: type(value) for key, value in resolved_kwargs.items()}
            raise NotImplementedError(
                f"{cls.__name__} dispatch: attempting to run unimplemented operator/function: "
                f"{func=}, {types=}, {arg_types=}, {kwarg_types=}"
            )
        if (
            func.is_view
            and torch.is_inference_mode_enabled()
            and args
            and isinstance(args[0], torch.Tensor)
            and not args[0].is_inference()
        ):
            with torch.inference_mode(False):
                return handler(func, types, args, resolved_kwargs)
        return handler(func, types, args, resolved_kwargs)

    def _storage_tensors(self) -> tuple[torch.Tensor, ...]:
        """Return active backing storage tensors without building flatten metadata."""
        if not hasattr(self, "tensor_data_names"):
            raise NotImplementedError(f"{type(self).__name__} must define tensor_data_names")
        tensors = [getattr(self, name) for name in self.tensor_data_names]
        for name in self.optional_tensor_data_names:
            value = getattr(self, name)
            if value is not None:
                tensors.append(value)
        return tuple(tensors)

    def __tensor_flatten__(self) -> tuple[list[str], dict[str, Any]]:
        """Flatten active storage tensors and non-tensor metadata for PyTorch subclasses."""
        if not hasattr(self, "tensor_data_names") or not hasattr(self, "tensor_attribute_names"):
            raise NotImplementedError(
                f"{type(self).__name__} must define tensor_data_names and tensor_attribute_names"
            )
        tensor_names = list(self.tensor_data_names)
        for name in self.optional_tensor_data_names:
            if getattr(self, name) is not None:
                tensor_names.append(name)
        attributes = {name: getattr(self, name) for name in self.tensor_attribute_names}
        for name in self.optional_tensor_attribute_names:
            attributes[name] = getattr(self, name)
        return tensor_names, attributes

    @classmethod
    def __tensor_unflatten__(
        cls,
        tensor_data_dict: Mapping[str, torch.Tensor],
        tensor_attributes: Mapping[str, Any],
        outer_size: object = None,
        outer_stride: object = None,
    ) -> Self:
        """Reconstruct a quantized weight from flattened storage tensors and metadata."""
        del outer_size, outer_stride
        if not hasattr(cls, "tensor_data_names") or not hasattr(cls, "tensor_attribute_names"):
            raise NotImplementedError(
                f"{cls.__name__} must define tensor_data_names and tensor_attribute_names"
            )
        required_tensors = [tensor_data_dict[name] for name in cls.tensor_data_names]
        optional_tensors = {
            name: tensor_data_dict.get(name, None) for name in cls.optional_tensor_data_names
        }
        required_attributes = [tensor_attributes[name] for name in cls.tensor_attribute_names]
        optional_attributes = {
            name: tensor_attributes[name] for name in cls.optional_tensor_attribute_names
        }
        return cls(
            *required_tensors,
            *required_attributes,
            **optional_tensors,
            **optional_attributes,
        )

    def _apply_fn_to_data(self, fn: Callable[[torch.Tensor], torch.Tensor]) -> Self:
        names, attributes = self.__tensor_flatten__()
        tensors = {name: fn(getattr(self, name)) for name in names}
        return type(self).__tensor_unflatten__(tensors, attributes, None, None)

    def _get_to_kwargs(self, *args: object, **kwargs: object) -> dict[str, Any]:
        filtered_args = tuple(arg for arg in args if not isinstance(arg, torch.layout))
        filtered_kwargs = dict(kwargs)
        filtered_kwargs.pop("layout", None)
        # PyTorch's internal C++ _parse_to helper is omitted from type stubs.
        device, dtype, non_blocking, _ = cast(Any, torch._C)._nn._parse_to(
            *filtered_args, **filtered_kwargs
        )
        return {
            "device": self.device if device is None else device,
            "dtype": self.dtype if dtype is None else dtype,
            "non_blocking": non_blocking,
        }

    def __repr__(self, *, tensor_contents: object = None) -> str:
        del tensor_contents
        if not hasattr(self, "tensor_data_names") or not hasattr(self, "tensor_attribute_names"):
            return f"{type(self).__name__}(shape={tuple(self.shape)}, dtype={self.dtype})"
        fields = [
            f"{name}={getattr(self, name)}"
            for name in (
                *self.tensor_data_names,
                *self.tensor_attribute_names,
                *self.optional_tensor_data_names,
                *self.optional_tensor_attribute_names,
            )
        ]
        return f"{type(self).__name__}({', '.join(fields)})"

    def __setstate__(self, state: object) -> None:
        # PyTorch's internal _set_obj_state helper is omitted from type stubs.
        cast(Any, torch)._utils._set_obj_state(self, state)
        cls = type(self)
        for name in (*self.optional_tensor_data_names, *self.optional_tensor_attribute_names):
            if name not in self.__dict__:
                setattr(self, name, getattr(cls, name, None))

    def _validate_storage_for_export(self) -> None:
        raise NotImplementedError(
            f"{type(self).__name__} does not implement quantized storage export"
        )

    def _convrot_prepare_spec(self, *, operator: str) -> tuple[int, torch.Tensor | None]:
        """Validate this weight for ``prepare_for=`` and return ``(group_size, input_scale)``."""
        raise TypeError(
            f"{operator} prepare_for does not support quantized weight type {type(self).__name__}"
        )

    @property
    def capabilities(self) -> WeightCapabilities:
        """Return meta-safe layout capabilities for this quantized weight instance."""
        raise NotImplementedError(
            f"{type(self).__name__} does not implement quantized weight capabilities"
        )

    def validate_cpu_slots(self, cpu_slots: Mapping[str, torch.Tensor]) -> None:
        """Validate host-resident storage slots required before slicing or execution."""
        validate_cpu_slot_mapping(self, cpu_slots, expected_names=())

    def row_slice_plan(
        self,
        start: int,
        end: int,
        *,
        cpu_slots: Mapping[str, torch.Tensor] | None = None,
    ) -> StoragePlan:
        """Compute contiguous per-slot element spans for logical output rows ``[start, end)``."""
        del start, end, cpu_slots
        raise NotImplementedError(
            f"{type(self).__name__} does not implement contiguous row slicing"
        )

    def col_slice_plan(
        self,
        start: int,
        end: int,
        *,
        cpu_slots: Mapping[str, torch.Tensor] | None = None,
    ) -> StoragePlan:
        """Compute per-slot element spans for logical input columns ``[start, end)``."""
        del start, end, cpu_slots
        raise NotImplementedError(f"{type(self).__name__} does not implement column slicing")

    def _slot_slice_plans(
        self,
        indices: Sequence[int],
        *,
        exported: Mapping[str, torch.Tensor],
        cpu_slots: Mapping[str, torch.Tensor] | None,
        metadata: Mapping[str, object],
    ) -> tuple[StoragePlan, ...]:
        del indices, exported, cpu_slots, metadata
        raise NotImplementedError(f"{type(self).__name__} does not implement 3-D slot slicing")

    def slot_slice_plans(
        self,
        indices: Sequence[int] | None = None,
        *,
        cpu_slots: Mapping[str, torch.Tensor] | None = None,
    ) -> tuple[StoragePlan, ...]:
        """Compute contiguous 3-D→2-D slot slice plans for ``indices`` (default all slots)."""
        if type(self)._slot_slice_plans is QuantizedWeight._slot_slice_plans:
            raise NotImplementedError(f"{type(self).__name__} does not implement 3-D slot slicing")
        require_untransposed(self, "slot_slice_plans")
        if self.ndim != 3:
            raise NotImplementedError(
                f"{type(self).__name__} slot_slice_plans requires a 3-D weight"
            )
        self._validate_storage_for_export()
        exported = self._export_storage_tensors()
        if any(not tensor.is_contiguous() for tensor in exported.values()):
            raise ValueError(
                f"{type(self).__name__} slot_slice_plans requires contiguous 3-D storage"
            )
        num_slots = int(self.shape[0])
        resolved_indices: Sequence[int]
        if indices is None:
            resolved_indices = range(num_slots)
        elif isinstance(indices, range):
            if len(indices) > 0:
                lo, hi = min(indices[0], indices[-1]), max(indices[0], indices[-1])
                if lo < 0 or hi >= num_slots:
                    bad = lo if lo < 0 else hi
                    raise ValueError(
                        f"{type(self).__name__} slot_slice_plans requires 0 <= index < "
                        f"{num_slots}, got {bad}"
                    )
            resolved_indices = indices
        else:
            if not isinstance(indices, Sequence) or isinstance(indices, (str, bytes, bytearray)):
                raise TypeError(
                    "slot_slice_plans indices must be a sequence of concrete integers or None"
                )
            resolved_list = tuple(indices)
            for idx in resolved_list:
                if type(idx) is not int:
                    raise TypeError("slot_slice_plans indices must contain concrete integers")
                if idx < 0 or idx >= num_slots:
                    raise ValueError(
                        f"{type(self).__name__} slot_slice_plans requires 0 <= index < "
                        f"{num_slots}, got {idx}"
                    )
            resolved_indices = resolved_list
        return self._slot_slice_plans(
            resolved_indices,
            exported=exported,
            cpu_slots=cpu_slots,
            metadata=self._export_metadata(),
        )

    def _validate_align_target(self, target: QuantizedWeight, *, operation: str) -> None:
        require_untransposed(self, operation)
        self._validate_storage_for_export()
        if not isinstance(target, QuantizedWeight):
            raise TypeError(
                f"{type(self).__name__} {operation} target must be a QuantizedWeight, "
                f"got {type(target).__name__}"
            )
        require_untransposed(target, operation)
        target._validate_storage_for_export()
        if type(target) is not type(self):
            raise ValueError(
                f"{type(self).__name__} {operation} requires matching weight format, "
                f"got {type(target).__name__}"
            )
        weight_meta = self._export_metadata()
        target_meta = target._export_metadata()
        if weight_meta != target_meta:
            raise ValueError(
                f"{type(self).__name__} {operation} requires matching quantization "
                f"metadata: {weight_meta} vs {target_meta}"
            )

    def _align_storage_layout(self, target: QuantizedWeight) -> Self:
        del target
        raise NotImplementedError(
            f"{type(self).__name__} does not implement storage layout alignment"
        )

    def align_storage_layout(self, target: QuantizedWeight) -> Self:
        """Return a weight sharing this weight's storage aligned to ``target``'s storage layout."""
        if type(self)._align_storage_layout is QuantizedWeight._align_storage_layout:
            raise NotImplementedError(
                f"{type(self).__name__} does not implement storage layout alignment"
            )
        self._validate_align_target(target, operation="align_storage_layout")
        return self._align_storage_layout(target)

    def _align_storage_layout_plan(self, target: QuantizedWeight) -> StoragePlan | None:
        del target
        raise NotImplementedError(
            f"{type(self).__name__} does not implement declarative storage layout alignment"
        )

    def align_storage_layout_plan(self, target: QuantizedWeight) -> StoragePlan | None:
        """Return a zero-I/O :class:`StoragePlan` aligning storage to ``target``, or ``None``."""
        if type(self)._align_storage_layout_plan is QuantizedWeight._align_storage_layout_plan:
            raise NotImplementedError(
                f"{type(self).__name__} does not implement declarative storage layout alignment"
            )
        self._validate_align_target(target, operation="align_storage_layout_plan")
        exported = self._export_storage_tensors()
        if any(not tensor.is_contiguous() for tensor in exported.values()):
            raise ValueError(
                f"{type(self).__name__} align_storage_layout_plan requires contiguous storage"
            )
        return self._align_storage_layout_plan(target)

    @classmethod
    def _merge_dim0_plan(
        cls,
        weights: Sequence[QuantizedWeight],
        *,
        cpu_slots: Sequence[Mapping[str, torch.Tensor] | None] | None,
        stack: bool,
    ) -> StoragePlan:
        del cpu_slots
        raise NotImplementedError(
            f"{cls.__name__} does not implement declarative {_merge_kind(weights, stack=stack)}"
        )

    @classmethod
    def _merge_plan(
        cls,
        weights: Sequence[QuantizedWeight],
        dim: int,
        *,
        cpu_slots: Sequence[Mapping[str, torch.Tensor] | None] | None,
        stack: bool,
    ) -> StoragePlan:
        operation = "stack_plan" if stack else "cat_plan"
        if isinstance(weights, (str, bytes, bytearray)) or not isinstance(weights, Sequence):
            raise TypeError(f"{operation} weights must be a sequence of QuantizedWeight")
        resolved_cls, resolved_weights = _validate_merge_args(
            tuple(weights),
            dim,
            stack=stack,
            expected_cls=None if cls is QuantizedWeight else cls,
        )
        if resolved_cls._merge_dim0_plan is QuantizedWeight._merge_dim0_plan:
            kind = _merge_kind(resolved_weights, stack=stack)
            raise NotImplementedError(
                f"{resolved_cls.__name__} does not implement declarative {kind}"
            )
        resolved_cpu_slots = _validate_plan_inputs(
            resolved_cls, resolved_weights, cpu_slots, operation=operation
        )
        return resolved_cls._merge_dim0_plan(
            resolved_weights, cpu_slots=resolved_cpu_slots, stack=stack
        )

    @classmethod
    def cat_plan(
        cls,
        weights: Sequence[QuantizedWeight],
        dim: int = 0,
        *,
        cpu_slots: Sequence[Mapping[str, torch.Tensor] | None] | None = None,
    ) -> StoragePlan:
        """Compute a zero-I/O :class:`StoragePlan` concatenating 2-D or 3-D weights on ``dim=0``."""
        return cls._merge_plan(weights, dim, cpu_slots=cpu_slots, stack=False)

    @classmethod
    def stack_plan(
        cls,
        weights: Sequence[QuantizedWeight],
        dim: int = 0,
        *,
        cpu_slots: Sequence[Mapping[str, torch.Tensor] | None] | None = None,
    ) -> StoragePlan:
        """Compute a zero-I/O :class:`StoragePlan` stacking 2-D weights into 3-D on ``dim=0``."""
        return cls._merge_plan(weights, dim, cpu_slots=cpu_slots, stack=True)

    def empty_active[TargetTensor: torch.Tensor](
        self,
        target_type: type[TargetTensor],
        *,
        device: torch.device | str,
    ) -> TargetTensor:
        """Allocate an uninitialized active target tensor compatible with ``transcode_into``.

        ``target_type=torch.Tensor`` denotes a contiguous unquantized tensor in this weight's
        logical dtype. Subclasses raise ``NotImplementedError`` for unsupported targets.
        """
        validate_empty_active_args(self, target_type, device)
        raise NotImplementedError(
            f"{type(self).__name__} does not support transcoding to {target_type.__name__}"
        )

    def transcode_into(self, target: torch.Tensor) -> None:
        """Transcode this weight's storage into a preallocated compatible ``target`` in place."""
        validate_transcode_target_type(self, target, supported_types=())

    def _export_storage_tensors(self) -> dict[str, torch.Tensor]:
        names, _ = self.__tensor_flatten__()
        return {name: getattr(self, name) for name in names}

    def _export_metadata(self) -> dict[str, object]:
        if not hasattr(self, "tensor_attribute_names"):
            _, attributes = self.__tensor_flatten__()
            return {k: v for k, v in attributes.items() if k != "transposed"}
        metadata: dict[str, object] = {
            name: getattr(self, name) for name in self.tensor_attribute_names
        }
        for name in self.optional_tensor_attribute_names:
            if name != "transposed":
                metadata[name] = getattr(self, name)
        return metadata

    def as_storage(self) -> tuple[dict[str, torch.Tensor], dict[str, object]]:
        """Return canonical zero-copy storage tensors and plain metadata for transport."""
        require_untransposed(self, "as_storage")
        self._validate_storage_for_export()
        return self._export_storage_tensors(), self._export_metadata()

    @classmethod
    def _parse_storage_tensors(
        cls,
        tensors: object,
    ) -> tuple[list[torch.Tensor], dict[str, torch.Tensor | None]]:
        if not isinstance(tensors, Mapping):
            raise TypeError(f"{cls.__name__} from_storage tensors must be a mapping")
        required_names = cls.tensor_data_names
        optional_names = cls.optional_tensor_data_names
        allowed_names = set(required_names) | set(optional_names)
        missing = [name for name in required_names if name not in tensors]
        if missing:
            raise ValueError(f"{cls.__name__} from_storage missing required tensors: {missing}")
        extra = sorted(set(tensors) - allowed_names)
        if extra:
            raise ValueError(f"{cls.__name__} from_storage received unexpected tensors: {extra}")

        required: list[torch.Tensor] = []
        for name in required_names:
            value = tensors[name]
            if not isinstance(value, torch.Tensor) or isinstance(value, QuantizedWeight):
                raise TypeError(
                    f"{cls.__name__} from_storage tensor {name!r} must be a plain torch.Tensor"
                )
            required.append(value)

        optional: dict[str, torch.Tensor | None] = {}
        for name in optional_names:
            if name not in tensors:
                continue
            value = tensors[name]
            if value is not None and (
                not isinstance(value, torch.Tensor) or isinstance(value, QuantizedWeight)
            ):
                raise TypeError(
                    f"{cls.__name__} from_storage optional tensor {name!r} must be a plain "
                    "torch.Tensor or None"
                )
            optional[name] = value
        return required, optional

    @classmethod
    def _parse_storage_metadata(
        cls,
        metadata: object,
    ) -> tuple[list[Any], dict[str, Any]]:
        if not isinstance(metadata, Mapping):
            raise TypeError(f"{cls.__name__} from_storage metadata must be a mapping")
        if "transposed" in metadata:
            raise ValueError(
                f"{cls.__name__} from_storage does not accept transposed weight metadata"
            )
        required_names = cls.tensor_attribute_names
        optional_names = [
            name for name in cls.optional_tensor_attribute_names if name != "transposed"
        ]
        allowed_names = set(required_names) | set(optional_names)
        missing = [name for name in required_names if name not in metadata]
        if missing:
            raise ValueError(f"{cls.__name__} from_storage missing required metadata: {missing}")
        extra = sorted(set(metadata) - allowed_names)
        if extra:
            raise ValueError(f"{cls.__name__} from_storage received unexpected metadata: {extra}")
        for key, value in metadata.items():
            if isinstance(value, torch.Tensor):
                raise TypeError(
                    f"{cls.__name__} from_storage metadata {key!r} must not contain tensors"
                )
        return (
            [metadata[name] for name in required_names],
            {name: metadata[name] for name in optional_names if name in metadata},
        )

    @classmethod
    def from_storage(
        cls,
        tensors: Mapping[str, torch.Tensor],
        metadata: Mapping[str, object],
    ) -> Self:
        """Reconstruct an untransposed quantized weight zero-copy from storage buffers."""
        if cls is QuantizedWeight or not hasattr(cls, "tensor_data_names"):
            raise TypeError("QuantizedWeight.from_storage must be called on a concrete subclass")
        required_tensors, optional_tensors = cls._parse_storage_tensors(tensors)
        required_attrs, optional_attrs = cls._parse_storage_metadata(metadata)
        return cls(
            *required_tensors,
            *required_attrs,
            **optional_tensors,
            **optional_attrs,
        )

    def _validate_memory_format(self, memory_format: object) -> None:
        if memory_format not in (None, torch.preserve_format):
            require_untransposed(self, "to with a different memory format")
            if memory_format is not torch.contiguous_format:
                raise NotImplementedError(
                    f"{self._format_name} only supports contiguous memory format"
                )

    def _rebuild_with_logical_dtype(self, dtype: torch.dtype) -> Self:
        """Rebuild the concrete semantic wrapper while preserving quantized storage."""
        names, attributes = self.__tensor_flatten__()
        tensors = {name: getattr(self, name) for name in names}
        updated = dict(attributes)
        updated["dtype"] = dtype
        return type(self).__tensor_unflatten__(tensors, updated, None, None)

    def _stable_cache_key(self, *extra: object) -> str:
        """Build an AOTAutograd cache fingerprint from flattened storage and metadata."""
        names, attributes = self.__tensor_flatten__()
        tensors = tuple(
            (
                name,
                tuple(tensor.shape),
                tensor.stride(),
                str(tensor.dtype),
                str(tensor.device),
            )
            for name in names
            for tensor in (getattr(self, name),)
        )
        metadata = tuple(
            (key, str(value) if isinstance(value, torch.dtype) else value)
            for key, value in attributes.items()
        )
        return repr(
            (
                _package_source_hash(),
                type(self).__qualname__,
                tuple(self.shape),
                self.stride(),
                str(self.device),
                str(self.dtype),
                self.transposed,
                tensors,
                metadata,
                *extra,
            )
        )

    def _stable_hash_for_caching(self) -> str:
        """Return a metadata fingerprint for AOTAutograd's persistent cache."""
        return self._stable_cache_key()

    def _copy_storage_tensors(self, operation: str) -> dict[str, torch.Tensor]:
        require_untransposed(self, operation)
        self._validate_storage_for_export()
        return self._export_storage_tensors()

    def _transpose(self) -> Self:
        raise NotImplementedError

    def _unsqueeze_slot(self) -> Self:
        raise NotImplementedError(
            f"{type(self).__name__} does not implement 2-D to 3-D slot promotion"
        )

    def _shard(self, dim: int, start: int, length: int) -> Self:
        del dim, start, length
        raise NotImplementedError(
            f"{type(self).__name__} does not implement quantized weight sharding"
        )

    @classmethod
    def _merge_dim0(cls, weights: Sequence[QuantizedWeight], *, stack: bool) -> Self:
        raise NotImplementedError(
            f"{cls.__name__} does not implement {_merge_kind(weights, stack=stack)}"
        )

    def to(self, *args: object, **kwargs: object) -> Self:
        """Preserve explicit-copy semantics hidden by ``aten._to_copy``."""
        self._validate_memory_format(kwargs.get("memory_format"))
        explicit_copy_args = _explicit_to_copy_args(args, kwargs)
        if explicit_copy_args is None:
            return cast(Self, cast(Any, super()).to(*args, **kwargs))
        to_args, to_kwargs = explicit_copy_args
        options = self._get_to_kwargs(*to_args, **to_kwargs)
        dtype = options["dtype"]
        if dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise TypeError(
                f"{self._format_name} logical dtype must be floating point, got {dtype}"
            )
        copied = self._apply_fn_to_data(
            lambda value: value.to(
                device=options["device"], non_blocking=options["non_blocking"], copy=True
            )
        )
        return copied if dtype is copied.dtype else copied._rebuild_with_logical_dtype(dtype)


QuantizedWeight.implements(torch.ops.aten.to.dtype_layout)(_decompose_dispatch)
QuantizedWeight.implements([torch.ops.aten.detach.default, torch.ops.aten.alias.default])(
    _alias_or_detach_dispatch
)
QuantizedWeight.implements(torch.ops.aten._to_copy.default)(_to_copy_dispatch)
QuantizedWeight.implements(torch.ops.aten.copy_.default)(_copy_dispatch)
QuantizedWeight.implements(torch.ops.aten.cat.default)(_cat_dispatch)
QuantizedWeight.implements(torch.ops.aten.cat.out)(unsupported_operation_dispatch)
QuantizedWeight.implements(torch.ops.aten.stack.default)(_stack_dispatch)
QuantizedWeight.implements(torch.ops.aten.stack.out)(unsupported_operation_dispatch)
QuantizedWeight.implements(torch.ops.aten.is_pinned.default)(_is_pinned_dispatch)
QuantizedWeight.implements(torch.ops.aten._pin_memory.default)(_pin_memory_dispatch)
QuantizedWeight.implements_torch_function(torch._has_compatible_shallow_copy_type)(
    _compatible_shallow_copy_dispatch
)


__all__ = [
    "ConcatSlotSpan",
    "GatherSlotSpan",
    "QuantizedWeight",
    "SliceSpan",
    "SlotSpan",
    "StoragePlan",
    "StorageSlotSpec",
    "StridedSlotSpan",
    "WeightCapabilities",
    "fixed_slot_slice_plans",
    "is_slot_contiguous",
    "merge_slot_spec",
    "require_untransposed",
    "strided_2d_slot_span",
    "unsupported_operation_dispatch",
    "validate_col_slice_bounds",
    "validate_cpu_slot_mapping",
    "validate_empty_active_args",
    "validate_empty_cpu_slots",
    "validate_row_slice_bounds",
    "validate_transcode_target_type",
]
