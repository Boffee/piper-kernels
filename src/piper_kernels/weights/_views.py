"""Views and storage layout guards shared by quantized weight wrappers."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

import torch
from torch._prims_common import infer_size
from torch.utils._python_dispatch import return_and_correct_aliasing

from piper_kernels.weights._dispatch import QuantizedWeight
from piper_kernels.weights._storage import require_untransposed


def _transpose_dispatch(
    func: Callable[..., torch.Tensor],
    _types: tuple[type, ...],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> torch.Tensor:
    weight = cast("QuantizedWeight", args[0])
    if weight.ndim != 2:
        raise NotImplementedError(f"{type(weight).__name__} transpose requires a 2-D weight")
    swap = True
    if func is torch.ops.aten.transpose.int:
        dim0, dim1 = args[1:3]
        if dim0 not in (-2, -1, 0, 1) or dim1 not in (-2, -1, 0, 1):
            raise IndexError("dimension out of range for a 2-D quantized weight")
        swap = dim0 % 2 != dim1 % 2
    elif func is torch.ops.aten.permute.default:
        dims = args[1]
        if len(dims) != 2 or any(dim not in (-2, -1, 0, 1) for dim in dims):
            raise ValueError("quantized weight permute requires both matrix dimensions")
        dims = tuple(dim % 2 for dim in dims)
        if dims not in ((0, 1), (1, 0)):
            raise ValueError("quantized weight permute requires distinct dimensions")
        swap = dims == (1, 0)
    viewed = weight._transpose() if swap else weight._apply_fn_to_data(torch.ops.aten.alias.default)
    return cast(torch.Tensor, return_and_correct_aliasing(func, args, kwargs, viewed))


def _validate_slot_dim(
    weight: QuantizedWeight,
    dim: object,
    operation: str,
    *,
    expected_ndim: int,
    role: str,
) -> None:
    if type(dim) is not int:
        raise TypeError(f"quantized weight {operation} dim must be a concrete integer")
    require_untransposed(weight, operation)
    if weight.ndim != expected_ndim:
        raise NotImplementedError(
            f"{type(weight).__name__} {operation} requires a {expected_ndim}-D weight"
        )
    if dim not in (-3, -2, -1, 0, 1, 2):
        raise IndexError(f"dimension out of range for a {expected_ndim}-D quantized weight")
    if dim % 3 != 0:
        raise NotImplementedError(
            f"{type(weight).__name__} {operation} only supports dim=0 ({role}), got dim={dim}"
        )


def _unsqueeze_dispatch(
    func: Callable[..., torch.Tensor],
    _types: tuple[type, ...],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> torch.Tensor:
    weight = cast("QuantizedWeight", args[0])
    dim = args[1]
    _validate_slot_dim(weight, dim, "unsqueeze", expected_ndim=2, role="slot promotion")
    weight._validate_storage_for_export()
    viewed = weight._unsqueeze_slot()
    return cast(torch.Tensor, return_and_correct_aliasing(func, args, kwargs, viewed))


def _select_dispatch(
    func: Callable[..., torch.Tensor],
    _types: tuple[type, ...],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> torch.Tensor:
    weight = cast("QuantizedWeight", args[0])
    dim = args[1] if len(args) > 1 else kwargs["dim"]
    index = args[2] if len(args) > 2 else kwargs["index"]
    _validate_slot_dim(weight, dim, "select", expected_ndim=3, role="slot indexing")
    weight._validate_storage_for_export()
    viewed = weight._select_slot(index)
    return cast(torch.Tensor, return_and_correct_aliasing(func, args, kwargs, viewed))


def _slice_dispatch(
    func: Callable[..., torch.Tensor],
    _types: tuple[type, ...],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> torch.Tensor:
    weight = cast("QuantizedWeight", args[0])
    dim = args[1] if len(args) > 1 else kwargs.get("dim", 0)
    start = args[2] if len(args) > 2 else kwargs.get("start")
    end = args[3] if len(args) > 3 else kwargs.get("end")
    step = args[4] if len(args) > 4 else kwargs.get("step", 1)
    _validate_slot_dim(weight, dim, "slice", expected_ndim=3, role="slot indexing")
    if type(step) is int and step <= 0:
        raise ValueError("slice step must be greater than zero")
    if type(step) is not int or step != 1:
        raise NotImplementedError(
            f"{type(weight).__name__} slice only supports step=1, got step={step}"
        )
    weight._validate_storage_for_export()
    viewed = weight._slice_slots(start, end)
    return cast(torch.Tensor, return_and_correct_aliasing(func, args, kwargs, viewed))


def _unbind_dispatch(
    func: Callable[..., tuple[torch.Tensor, ...]],
    _types: tuple[type, ...],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> tuple[torch.Tensor, ...]:
    weight = cast("QuantizedWeight", args[0])
    dim = args[1] if len(args) > 1 else kwargs.get("dim", 0)
    _validate_slot_dim(weight, dim, "unbind", expected_ndim=3, role="slot indexing")
    weight._validate_storage_for_export()
    weight._require_slot_indexing("unbind")
    viewed = [weight._select_slot(i) for i in range(int(weight.shape[0]))]
    return tuple(cast(list[torch.Tensor], return_and_correct_aliasing(func, args, kwargs, viewed)))


def _same_shape_view_dispatch(
    func: Callable[..., torch.Tensor],
    _types: tuple[type, ...],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> torch.Tensor:
    """Create a fresh wrapper without changing its quantized storage layout."""
    tensor = cast(QuantizedWeight, args[0])
    size = args[1].shape if func is torch.ops.aten.view_as.default else args[1]
    shape = infer_size(size, tensor.numel())
    if shape == tuple(tensor.shape):
        return _alias(func, args, kwargs)
    raise NotImplementedError(
        f"{type(tensor).__name__} only supports same-shape views; "
        f"cannot view {tuple(tensor.shape)} as {shape}"
    )


def _as_strided_dispatch(
    func: Callable[..., torch.Tensor],
    _types: tuple[type, ...],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> torch.Tensor:
    """Support AOTAutograd replay of aliases, transposes, and 2-D to 3-D slot promotions.

    3-D ``dim=0`` slot views are intentionally not replayed via ``as_strided``: wrapper
    subclasses hold a zero outer ``storage_offset`` (PyTorch 2.15's ``gen_alias_from_base``
    double-adds non-zero outer offsets across ``__tensor_unflatten__``), so failing closed
    prevents silent wrong-slot aliasing when returning a bare view from ``torch.compile``
    while intermediate slot views inside compiled compute graphs trace directly.
    """
    tensor = cast(QuantizedWeight, args[0])
    shape, strides = args[1:3]
    offset = args[3] if len(args) > 3 else kwargs.get("storage_offset")
    same_offset = offset is None or offset == tensor.storage_offset()
    if (
        tensor.ndim == 2
        and tuple(shape) == tuple(reversed(tensor.shape))
        and tuple(strides) == tuple(reversed(tensor.stride()))
        and same_offset
    ):
        viewed = tensor._transpose()
        return cast(torch.Tensor, return_and_correct_aliasing(func, args, kwargs, viewed))
    if (
        tensor.ndim == 2
        and not tensor.transposed
        and tuple(shape) == (1, *tensor.shape)
        and tuple(strides)[1:] == tensor.stride()
        and same_offset
    ):
        tensor._validate_storage_for_export()
        viewed = tensor._unsqueeze_slot()
        return cast(torch.Tensor, return_and_correct_aliasing(func, args, kwargs, viewed))
    if tuple(shape) != tuple(tensor.shape) or tuple(strides) != tensor.stride() or not same_offset:
        raise NotImplementedError(
            f"{type(tensor).__name__} only supports as_strided for an unchanged layout "
            "or a matrix transpose (or 2-D to 3-D slot promotion), with unchanged storage offset"
        )
    return _alias(func, args, kwargs)


def _alias(
    func: Callable[..., torch.Tensor],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> torch.Tensor:
    tensor = cast(QuantizedWeight, args[0])
    # Rebuild through the concrete class so alias views preserve quantization metadata.
    viewed = tensor._apply_fn_to_data(torch.ops.aten.alias.default)
    return cast(torch.Tensor, return_and_correct_aliasing(func, args, kwargs, viewed))


def _contiguous_dispatch(
    func: Callable[..., torch.Tensor],
    _types: tuple[type, ...],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> torch.Tensor:
    weight = cast("QuantizedWeight", args[0])
    require_untransposed(weight, "contiguous")
    return weight._apply_fn_to_data(lambda value: func(value, *args[1:], **kwargs))


def _clone_dispatch(
    func: Callable[..., torch.Tensor],
    _types: tuple[type, ...],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> torch.Tensor:
    weight = cast("QuantizedWeight", args[0])
    if kwargs.get("memory_format") not in (None, torch.preserve_format):
        require_untransposed(weight, "clone with a different memory format")
    return weight._apply_fn_to_data(lambda value: func(value, **kwargs))


def register_view_ops(cls: type[QuantizedWeight]) -> None:
    """Preserve wrappers through views and reject unsupported layout changes."""
    aten = torch.ops.aten
    cls.implements([aten.view.default, aten.view_as.default])(_same_shape_view_dispatch)
    cls.implements(aten.as_strided.default)(_as_strided_dispatch)
    cls.implements([aten.t.default, aten.transpose.int, aten.permute.default])(_transpose_dispatch)
    cls.implements(aten.unsqueeze.default)(_unsqueeze_dispatch)
    cls.implements(aten.clone.default)(_clone_dispatch)
    cls.implements(aten.contiguous.default)(_contiguous_dispatch)
    cls.implements_torch_function(torch.Tensor.contiguous)(_contiguous_dispatch)
    cls.implements(aten.select.int)(_select_dispatch)
    cls.implements(aten.slice.Tensor)(_slice_dispatch)
    cls.implements(aten.unbind.int)(_unbind_dispatch)


__all__ = ["register_view_ops"]
