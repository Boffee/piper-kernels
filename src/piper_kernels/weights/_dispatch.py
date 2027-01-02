"""Shared ``QuantizedWeight`` base class and ATen/Torch-function dispatch handlers."""

from __future__ import annotations

import functools
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Self, cast, overload

import torch
from torch.utils._python_dispatch import return_and_correct_aliasing

from piper_kernels._source_hash import package_source_digest
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._validation import (
    SUPPORTED_LOGICAL_DTYPES,
    check_tensor_mutability,
    in_fake_mode,
    is_fake_or_compiling,
    reject_autograd,
    tensors_may_overlap,
)
from piper_kernels.weights._storage import (
    FULL_CHUNK,
    RowChunk,
    SlotGrid,
    StoragePlan,
    WeightCapabilities,
    fixed_slot_slice_plans,
    is_plain_tensor,
    merge_dense_slots_dim0,
    merge_kind,
    normalize_slot_indices,
    parse_storage_metadata,
    parse_storage_tensors,
    plan_dense_merge_dim0,
    plan_grid_slice,
    require_untransposed,
    shard_grid_slots,
    validate_cpu_slot_mapping,
    validate_merge_shapes,
    validate_plan_inputs,
    validate_shared_merge_attrs,
    validate_transcode_target,
)

if TYPE_CHECKING:
    from torch._ops import OpOverload

_IGNORED_COPY_METADATA = frozenset({"dtype", "transposed"})


@functools.cache
def _package_source_hash() -> str:
    """Return a cached SHA-256 digest hex string of all piper_kernels Python modules."""
    return package_source_digest(Path(__file__).resolve().parents[1]).hex()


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


def _same_strided_view(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Return whether ``a`` and ``b`` address identical elements in identical order."""
    if a is b:
        return True
    if is_fake_or_compiling((a, b)) or a.device.type == "meta" or b.device.type == "meta":
        return False
    if a.device != b.device or a.dtype is not b.dtype or tuple(a.shape) != tuple(b.shape):
        return False
    if a.numel() == 0:
        return True
    return a.data_ptr() == b.data_ptr() and all(
        a.stride(d) == b.stride(d) for d, size in enumerate(a.shape) if size > 1
    )


def _validate_copy_overlap(
    cls_name: str,
    dst_items: Sequence[tuple[str, torch.Tensor]],
    src_items: Sequence[tuple[str, torch.Tensor]],
) -> None:
    for idx, (name_a, dst_a) in enumerate(dst_items):
        for name_b, dst_b in dst_items[idx + 1 :]:
            if tensors_may_overlap(dst_a, dst_b):
                raise RuntimeError(
                    f"overlapping destination storage tensors {name_a!r} and {name_b!r} "
                    f"in {cls_name} copy_"
                )
        for name_b, src_b in src_items:
            if name_a == name_b and _same_strided_view(dst_a, src_b):
                continue
            if tensors_may_overlap(dst_a, src_b):
                raise RuntimeError(
                    f"overlapping storage tensors ({name_a!r} and {name_b!r}) in "
                    f"{cls_name} copy_; clone() the source before copying"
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
    dst_items = tuple(dst_tensors.items())
    src_items = tuple(src_tensors.items())
    for name, dst_val in dst_items:
        src_val = src_tensors[name]
        if dst_val.dtype is not src_val.dtype or tuple(dst_val.shape) != tuple(src_val.shape):
            raise ValueError(
                f"quantized weight storage tensor {name!r} mismatch in "
                f"{type(dst_weight).__name__} copy_: "
                f"{dst_val.dtype} {tuple(dst_val.shape)} vs {src_val.dtype} {tuple(src_val.shape)}"
            )
        check_tensor_mutability(
            dst_val,
            name=f"{type(dst_weight).__name__} copy_ {name}",
            allow_non_inference_view=True,
        )
    _validate_copy_overlap(type(dst_weight).__name__, dst_items, src_items)

    for name, dst_val in dst_items:
        src_val = src_tensors[name]
        if not _same_strided_view(dst_val, src_val):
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

    validate_shared_merge_attrs(cls.__name__, weights, op_name=op_name)
    validate_merge_shapes(cls.__name__, weights, stack=stack)
    return cls, weights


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
    :meth:`align_storage_layout`, :meth:`dequantize`, and :meth:`empty_active` /
    :meth:`transcode`.

    Compatible untransposed 2-D/3-D weights support ``torch.cat`` / ``torch.stack`` along
    ``dim=0`` (owning copy; ``ConvRotTrellisTensor`` rejects ``cat``/``stack`` inside
    ``torch.compile``), zero-copy ``unsqueeze(0)`` (2-D -> 3-D rejects
    ``act_per_tensor_scale``), and zero-copy 3-D ``dim=0`` slot indexing (``w[i]`` /
    ``select(0, i)`` -> 2-D view, ``w[a:b]`` / ``narrow(0, ...)`` with ``step=1`` -> 3-D
    view, and ``torch.unbind(w, 0)`` / iteration -> tuple of 2-D views; intermediate views
    trace under ``torch.compile`` while bare compiled returns fail closed via ``as_strided``;
    variable-row ``ConvRotTrellisTensor`` with ``row_offsets`` and shared global-scalar 3-D
    ``Fp8Tensor`` raise ``NotImplementedError``—use :meth:`slot_slice_plans` with
    ``cpu_slots`` instead). Use
    ``load_state_dict(..., assign=True)`` to preserve wrapped storage and register subclasses
    with ``torch.serialization.safe_globals`` for ``weights_only=True``.
    """

    tensor_data_names: ClassVar[tuple[str, ...]]
    tensor_attribute_names: ClassVar[tuple[str, ...]]
    optional_tensor_data_names: ClassVar[tuple[str, ...]] = ()
    optional_tensor_attribute_names: ClassVar[tuple[str, ...]] = ()
    cpu_validated_slots: ClassVar[tuple[str, ...]] = ()
    variable_storage_slots: ClassVar[tuple[tuple[str, str], ...]] = ()
    _transcode_targets: ClassVar[tuple[type[torch.Tensor], ...]] = ()
    format_id: ClassVar[str] = ""

    _format_name: ClassVar[str]
    _is_piper_quantized_weight: ClassVar[bool] = True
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
            result = func(*args, **resolved_kwargs)
            if torch.compiler.is_compiling():
                return result
            # Detach eager 3-D autograd view bases on non-differentiable weights: storage aliasing
            # is preserved, and PyTorch 2.15 Dynamo otherwise emits invalid
            # `<ephemeral: symint_visitor_fn>` guards when compiling (`dynamic=True`) on eager
            # `w[i]` or `w[a:b]` views.
            if (
                isinstance(result, QuantizedWeight)
                and result._base is not None
                and result._base.ndim == 3
            ):
                return torch.ops.aten.detach.default(result)
            if isinstance(result, tuple) and any(
                isinstance(item, QuantizedWeight)
                and item._base is not None
                and item._base.ndim == 3
                for item in result
            ):
                return tuple(
                    torch.ops.aten.detach.default(item)
                    if isinstance(item, QuantizedWeight)
                    and item._base is not None
                    and item._base.ndim == 3
                    else item
                    for item in result
                )
            return result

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

    @classmethod
    def _is_fixed_layout(cls) -> bool:
        return (
            hasattr(cls, "tensor_data_names")
            and hasattr(cls, "tensor_attribute_names")
            and cls._slot_grid is not QuantizedWeight._slot_grid
            and not cls.variable_storage_slots
            and not cls.cpu_validated_slots
        )

    @classmethod
    def _make_wrapper(
        cls,
        logical_shape: Sequence[int],
        *,
        device: torch.device,
        dtype: torch.dtype,
        transposed: bool = False,
    ) -> Self:
        """Validate ``transposed`` and allocate a wrapper subclass tensor."""
        if type(transposed) is not bool:
            raise TypeError(f"{cls._format_name} transposed must be bool")
        shape = tuple(logical_shape)
        if len(shape) != 2 and transposed:
            raise NotImplementedError(f"{cls._format_name} transpose requires a 2-D weight")
        return torch.Tensor._make_wrapper_subclass(
            cls,
            shape[::-1] if transposed else shape,
            strides=(1, max(1, shape[1])) if transposed else None,
            device=device,
            dtype=dtype,
            requires_grad=False,
        )

    def _slot_grid(self) -> SlotGrid | None:
        return None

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
        grid = self._slot_grid()
        if grid is None:
            raise NotImplementedError(
                f"{type(self).__name__} does not implement contiguous row slicing"
            )
        return plan_grid_slice(self, grid, start, end, axis=0, cpu_slots=cpu_slots)

    def col_slice_plan(
        self,
        start: int,
        end: int,
        *,
        cpu_slots: Mapping[str, torch.Tensor] | None = None,
    ) -> StoragePlan:
        """Compute per-slot element spans for logical input columns ``[start, end)``."""
        grid = self._slot_grid()
        if grid is None:
            raise NotImplementedError(f"{type(self).__name__} does not implement column slicing")
        return plan_grid_slice(self, grid, start, end, axis=1, cpu_slots=cpu_slots)

    def _slot_slice_plans(
        self,
        indices: Sequence[int],
        *,
        exported: Mapping[str, torch.Tensor],
        cpu_slots: Mapping[str, torch.Tensor] | None,
        metadata: Mapping[str, object],
    ) -> tuple[StoragePlan, ...]:
        if not type(self)._is_fixed_layout():
            raise NotImplementedError(f"{type(self).__name__} does not implement 3-D slot slicing")
        validate_cpu_slot_mapping(
            self, {} if cpu_slots is None else cpu_slots, operation="slot_slice_plans"
        )
        return fixed_slot_slice_plans(exported, metadata, indices)

    def slot_slice_plans(
        self,
        indices: Sequence[int] | None = None,
        *,
        cpu_slots: Mapping[str, torch.Tensor] | None = None,
    ) -> tuple[StoragePlan, ...]:
        """Compute contiguous 3-D→2-D slot slice plans for ``indices`` (default all slots)."""
        is_default = type(self)._slot_slice_plans is QuantizedWeight._slot_slice_plans
        if is_default and not type(self)._is_fixed_layout():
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
        resolved_indices = normalize_slot_indices(
            indices, num_slots=int(self.shape[0]), cls_name=type(self).__name__
        )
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
        weight_meta = self._merge_compatible_metadata()
        target_meta = target._merge_compatible_metadata()
        if weight_meta != target_meta:
            raise ValueError(
                f"{type(self).__name__} {operation} requires matching quantization "
                f"metadata: {weight_meta} vs {target_meta}"
            )
        if self.ndim != target.ndim and {self.ndim, target.ndim} != {2, 3}:
            raise ValueError(
                f"{type(self).__name__} {operation} cannot align {self.ndim}-D weight "
                f"to {target.ndim}-D target"
            )
        variable_slots = {
            slot for pair in type(self).variable_storage_slots for slot in pair
        } | set(type(self).cpu_validated_slots)
        self_tensors = self._export_storage_tensors()
        target_tensors = target._export_storage_tensors()
        self_fixed = set(self_tensors) - variable_slots
        target_fixed = set(target_tensors) - variable_slots
        if self_fixed != target_fixed:
            diff = ", ".join(sorted(self_fixed ^ target_fixed))
            raise ValueError(
                f"{type(self).__name__} {operation} requires matching {diff} "
                "presence between weight and target"
            )
        for name in sorted(self_fixed):
            if self_tensors[name].dtype is not target_tensors[name].dtype:
                raise ValueError(
                    f"{type(self).__name__} {operation} requires matching storage dtype for "
                    f"{name!r}: {self_tensors[name].dtype} vs {target_tensors[name].dtype}"
                )

    def _align_storage_layout(self, target: QuantizedWeight) -> Self:
        del target
        return self

    def align_storage_layout(self, target: QuantizedWeight) -> Self:
        """Return a weight sharing this weight's storage aligned to ``target``'s storage layout."""
        is_default = type(self)._align_storage_layout is QuantizedWeight._align_storage_layout
        if is_default and not type(self)._is_fixed_layout():
            raise NotImplementedError(
                f"{type(self).__name__} does not implement storage layout alignment"
            )
        self._validate_align_target(target, operation="align_storage_layout")
        return self._align_storage_layout(target)

    def _align_storage_layout_plan(self, target: QuantizedWeight) -> StoragePlan | None:
        del target
        return None

    def align_storage_layout_plan(self, target: QuantizedWeight) -> StoragePlan | None:
        """Return a zero-I/O :class:`StoragePlan` aligning storage to ``target``, or ``None``."""
        is_default = (
            type(self)._align_storage_layout_plan is QuantizedWeight._align_storage_layout_plan
        )
        if is_default and not type(self)._is_fixed_layout():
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
    def _is_dense_dim0_mergeable(cls, weights: Sequence[QuantizedWeight], *, stack: bool) -> bool:
        if not cls._is_fixed_layout() or cls.optional_tensor_data_names:
            return False
        if stack or weights[0].ndim == 3:
            return True
        grid = weights[0]._slot_grid()
        return grid is not None and all(r_div == 1 for r_div, _ in grid.axes.values())

    @classmethod
    def _merge_dim0_plan(
        cls,
        weights: Sequence[QuantizedWeight],
        *,
        cpu_slots: Sequence[Mapping[str, torch.Tensor] | None] | None,
        stack: bool,
    ) -> StoragePlan:
        if cls._is_dense_dim0_mergeable(weights, stack=stack):
            return plan_dense_merge_dim0(
                weights, cls.tensor_data_names, cpu_slots=cpu_slots, stack=stack
            )
        raise NotImplementedError(
            f"{cls.__name__} does not implement declarative {merge_kind(weights, stack=stack)}"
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
        if (
            resolved_cls._merge_dim0_plan is QuantizedWeight._merge_dim0_plan
            and not resolved_cls._is_dense_dim0_mergeable(resolved_weights, stack=stack)
        ):
            kind = merge_kind(resolved_weights, stack=stack)
            raise NotImplementedError(
                f"{resolved_cls.__name__} does not implement declarative {kind}"
            )
        resolved_cpu_slots = validate_plan_inputs(
            resolved_cls.__name__, resolved_weights, cpu_slots, operation=operation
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

    def _is_unmaterialized(self, *extra: torch.Tensor) -> bool:
        """Return whether storage is meta or standalone FakeTensor (outside torch.compile)."""
        if self.device.type == "meta":
            return True
        return (
            in_fake_mode((*extra, *self._storage_tensors())) and not torch.compiler.is_compiling()
        )

    def _transcode_into(self, target: torch.Tensor) -> None:
        raise NotImplementedError(
            f"{type(self).__name__} does not support transcoding into {type(target).__name__}"
        )

    def _dequantize_chunk_fp32(
        self,
        chunk: RowChunk = FULL_CHUNK,
        *,
        device: torch.device,
    ) -> torch.Tensor:
        """Dequantize a 2-D/3-D chunk into 3-D FP32 ``[slots, rows, in]`` on ``device``."""
        del chunk, device
        raise NotImplementedError(
            f"{type(self).__name__} does not support chunked high-precision quantization"
        )

    def _rotated_chunk_fp32(
        self,
        chunk: RowChunk = FULL_CHUNK,
        *,
        group_size: int,
        device: torch.device,
    ) -> torch.Tensor | None:
        """Optionally return a chunk already in ConvRot ``group_size`` FP32 basis."""
        del chunk, group_size, device
        return None

    def _empty_active_target(
        self,
        target_type: type[torch.Tensor],
        *,
        device: torch.device,
    ) -> torch.Tensor:
        del device
        raise NotImplementedError(
            f"{type(self).__name__} does not support transcoding to {target_type.__name__}"
        )

    def _validate_dequantized(self, out: torch.Tensor) -> None:
        """Optional eager-only post-dequantization check (e.g. finiteness validation)."""
        del out

    def _require_dense_transcode_device(self, *, operation: str) -> None:
        if (
            self.device.type != "cpu"
            and not AcceleratorTarget.from_device(self.device).is_supported
        ):
            raise ValueError(
                f"{type(self).__name__} {operation} requires CPU or a supported CUDA/ROCm GPU, "
                f"got {self.device}"
            )

    def dequantize(self, output_dtype: torch.dtype | None = None) -> torch.Tensor:
        """Recover the logical weight as a floating-point tensor in ``output_dtype``."""
        if torch.Tensor not in self._transcode_targets:
            raise NotImplementedError(f"{type(self).__name__} does not implement dequantization")
        resolved_dtype = self.dtype if output_dtype is None else output_dtype
        if resolved_dtype not in SUPPORTED_LOGICAL_DTYPES:
            raise ValueError(
                f"{self._format_name} dequantization output dtype must be float16, bfloat16, or "
                f"float32, got {resolved_dtype}"
            )
        canonical = self._transpose() if self.transposed else self
        canonical._validate_storage_for_export()
        reject_autograd(
            canonical,
            *canonical._storage_tensors(),
            operator=f"{type(self).__name__}.dequantize",
        )
        unmaterialized = canonical._is_unmaterialized()
        if not unmaterialized:
            canonical._require_dense_transcode_device(operation="dequantize")
        out = torch.empty(tuple(canonical.shape), dtype=resolved_dtype, device=canonical.device)
        if out.numel() > 0 and not unmaterialized:
            canonical._transcode_into(out)
            if not torch.compiler.is_compiling():
                canonical._validate_dequantized(out)
        return out.t() if self.transposed else out

    def _resolve_transcode_target_type(
        self, target_type: object, *, operation: str
    ) -> type[torch.Tensor]:
        if not isinstance(target_type, type) or not issubclass(target_type, torch.Tensor):
            raise TypeError(
                f"{type(self).__name__} {operation} target_type must be a torch.Tensor "
                f"subclass, got {target_type!r}"
            )
        if target_type not in self._transcode_targets:
            raise NotImplementedError(
                f"{type(self).__name__} does not support transcoding to {target_type.__name__}"
            )
        return target_type

    def _validate_transcode_target_out(self, target: torch.Tensor) -> None:
        del target

    def _validate_transcode_out(self, out: object) -> torch.Tensor:
        if not isinstance(out, torch.Tensor):
            raise TypeError(
                f"{type(self).__name__} transcode out must be a torch.Tensor, "
                f"got {type(out).__name__}"
            )
        out_type = torch.Tensor if is_plain_tensor(out) else type(out)
        if out_type not in self._transcode_targets:
            raise NotImplementedError(
                f"{type(self).__name__} does not support transcoding into {type(out).__name__}"
            )
        if out_type is torch.Tensor:
            validate_transcode_target(self, out)
        else:
            self._validate_transcode_target_out(out)
        return out

    def empty_active[TargetTensor: torch.Tensor](
        self,
        target_type: type[TargetTensor],
        *,
        device: torch.device | str,
    ) -> TargetTensor:
        """Allocate an uninitialized active target tensor compatible with ``transcode(out=...)``.

        ``target_type=torch.Tensor`` allocates a contiguous unquantized tensor in this weight's
        logical dtype and shape (supporting ``"meta"``, ``"cpu"``, CUDA, and ROCm). Subclasses
        raise ``NotImplementedError`` for unsupported targets. Compiled graphs should preallocate
        targets outside ``torch.compile`` and pass them to ``transcode(out=...)``.
        """
        require_untransposed(self, "empty_active")
        self._validate_storage_for_export()
        resolved = self._resolve_transcode_target_type(target_type, operation="empty_active")
        if not isinstance(device, (torch.device, str)):
            raise TypeError(
                f"{type(self).__name__} empty_active device must be torch.device or str, "
                f"got {type(device).__name__}"
            )
        try:
            target_device = torch.device(device)
        except (RuntimeError, ValueError) as error:
            raise ValueError(
                f"{type(self).__name__} empty_active invalid device: {device!r}"
            ) from error
        if resolved is torch.Tensor:
            return cast(
                TargetTensor,
                torch.empty(tuple(self.shape), dtype=self.dtype, device=target_device),
            )
        return cast(TargetTensor, self._empty_active_target(resolved, device=target_device))

    @overload
    def transcode[TargetTensor: torch.Tensor](
        self,
        target_type: type[TargetTensor],
        *,
        out: None = None,
    ) -> TargetTensor: ...

    @overload
    def transcode[TargetTensor: torch.Tensor](
        self,
        target_type: None = None,
        *,
        out: TargetTensor,
    ) -> TargetTensor: ...

    def transcode(
        self,
        target_type: type[torch.Tensor] | None = None,
        *,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Transcode this weight into ``target_type`` or in place into a preallocated ``out``.

        Pass either ``target_type`` (allocating via :meth:`empty_active` on ``self.device``) or
        keyword-only ``out`` (mutating a compatible preallocated target in place with zero
        additional output allocation and zero GPU host synchronization), not both. Inside
        ``torch.compile(fullgraph=True)``, use :meth:`dequantize` or preallocated
        ``transcode(out=...)`` (Dynamo rejects ``type`` arguments on tensor subclass methods).
        """
        if (target_type is None) == (out is None):
            if out is None:
                raise TypeError(
                    f"{type(self).__name__} transcode requires either target_type or out"
                )
            raise ValueError(
                f"{type(self).__name__} transcode accepts either target_type or out, not both"
            )
        require_untransposed(self, "transcode")
        self._validate_storage_for_export()
        if out is None:
            resolved = self._resolve_transcode_target_type(target_type, operation="transcode")
            reject_autograd(
                self, *self._storage_tensors(), operator=f"{type(self).__name__}.transcode"
            )
            if resolved is torch.Tensor:
                if not self._is_unmaterialized():
                    self._require_dense_transcode_device(operation="transcode")
                target = torch.empty(tuple(self.shape), dtype=self.dtype, device=self.device)
            else:
                target = self._empty_active_target(resolved, device=self.device)
        else:
            target = self._validate_transcode_out(out)
            if is_plain_tensor(target) and not self._is_unmaterialized(target):
                self._require_dense_transcode_device(operation="transcode")
        if is_plain_tensor(target):
            if target.numel() > 0 and not self._is_unmaterialized(target):
                self._transcode_into(target)
        else:
            self._transcode_into(target)
        return target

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

    def _merge_compatible_metadata(self) -> dict[str, object]:
        return self._export_metadata()

    def as_storage(self) -> tuple[dict[str, torch.Tensor], dict[str, object]]:
        """Return canonical zero-copy storage tensors and plain metadata for transport."""
        require_untransposed(self, "as_storage")
        self._validate_storage_for_export()
        return self._export_storage_tensors(), self._export_metadata()

    @classmethod
    def from_storage(
        cls,
        tensors: Mapping[str, torch.Tensor],
        metadata: Mapping[str, object],
    ) -> Self:
        """Reconstruct an untransposed quantized weight zero-copy from storage buffers."""
        if cls is QuantizedWeight or not hasattr(cls, "tensor_data_names"):
            raise TypeError("QuantizedWeight.from_storage must be called on a concrete subclass")
        required_tensors, optional_tensors = parse_storage_tensors(
            cls.__name__,
            tensors,
            required_names=cls.tensor_data_names,
            optional_names=cls.optional_tensor_data_names,
        )
        required_attrs, optional_attrs = parse_storage_metadata(
            cls.__name__,
            metadata,
            required_names=cls.tensor_attribute_names,
            optional_names=cls.optional_tensor_attribute_names,
        )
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
        if not (
            hasattr(self, "tensor_data_names")
            and hasattr(self, "tensor_attribute_names")
            and "transposed" in self.optional_tensor_attribute_names
        ):
            raise NotImplementedError
        if self.ndim != 2:
            name = getattr(self, "_format_name", type(self).__name__)
            raise NotImplementedError(f"{name} transpose requires a 2-D weight")
        names, attributes = self.__tensor_flatten__()
        updated = dict(attributes)
        updated["transposed"] = not self.transposed
        return type(self).__tensor_unflatten__(
            {name: getattr(self, name) for name in names}, updated, None, None
        )

    def _unsqueeze_slot(self) -> Self:
        if not type(self)._is_fixed_layout():
            raise NotImplementedError(
                f"{type(self).__name__} does not implement 2-D to 3-D slot promotion"
            )
        return self._apply_fn_to_data(lambda value: value.unsqueeze(0))

    def _require_slot_indexing(self, operation: str) -> None:
        if not type(self)._is_fixed_layout():
            raise NotImplementedError(
                f"{type(self).__name__} does not implement 3-D slot {operation}"
            )

    def _select_slot(self, index: int | torch.SymInt) -> Self:
        self._require_slot_indexing("selection")
        return self._apply_fn_to_data(lambda value: torch.ops.aten.select.int(value, 0, index))

    def _slice_slots(
        self, start: int | torch.SymInt | None, end: int | torch.SymInt | None
    ) -> Self:
        self._require_slot_indexing("slicing")
        return self._apply_fn_to_data(
            lambda value: torch.ops.aten.slice.Tensor(value, 0, start, end, 1)
        )

    def _shard(self, dim: int, start: int, length: int) -> Self:
        grid = self._slot_grid()
        if grid is None:
            raise NotImplementedError(
                f"{type(self).__name__} does not implement quantized weight sharding"
            )
        _, metadata = self.__tensor_flatten__()
        tensors = shard_grid_slots(self, grid, dim, start, length)
        return type(self).__tensor_unflatten__(tensors, metadata, None, None)

    @classmethod
    def _merge_dim0(cls, weights: Sequence[QuantizedWeight], *, stack: bool) -> Self:
        if cls._is_dense_dim0_mergeable(weights, stack=stack):
            _, metadata = weights[0].__tensor_flatten__()
            tensors = merge_dense_slots_dim0(weights, cls.tensor_data_names, stack=stack)
            return cls.__tensor_unflatten__(tensors, metadata, None, None)
        raise NotImplementedError(
            f"{cls.__name__} does not implement {merge_kind(weights, stack=stack)}"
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
    "QuantizedWeight",
    "unsupported_operation_dispatch",
]
