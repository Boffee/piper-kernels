"""Helpers shared by linear tensor-subclass dispatchers."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import torch

from piper_kernels.ops._linear import _bias


def bind_linear_arguments(
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> tuple[Any, Any, Any]:
    """Bind ``linear(input, weight, bias=None)`` positional and keyword forms."""
    parameter_names = ("input", "weight", "bias")
    if len(args) > len(parameter_names):
        raise TypeError(f"linear() expected at most 3 positional arguments, got {len(args)}")

    bound = dict(zip(parameter_names, args, strict=False))
    for name, value in kwargs.items():
        if name not in parameter_names:
            raise TypeError(f"linear() got an unexpected keyword argument {name!r}")
        if name in bound:
            raise TypeError(f"linear() got multiple values for argument {name!r}")
        bound[name] = value

    missing = [name for name in parameter_names[:2] if name not in bound]
    if missing:
        names = " and ".join(repr(name) for name in missing)
        raise TypeError(f"linear() missing required argument: {names}")
    return bound["input"], bound["weight"], bound.get("bias")


def linear_autocast_dtype(input: torch.Tensor) -> torch.dtype | None:  # noqa: A002
    """Return the active autocast dtype for a linear input, if any."""
    device_type = input.device.type
    if not torch.amp.autocast_mode.is_autocast_available(device_type):
        return None
    if not torch.is_autocast_enabled(device_type):
        return None
    return torch.get_autocast_dtype(device_type)


def apply_linear_autocast(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    weight: torch.Tensor,
    bias: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Apply the active autocast dtype at a semantic linear boundary.

    PyTorch may invoke a public semantic function directly or redispatch ``linear``
    after converting its operands. Quantized wrappers implement ``_to_copy`` so either
    route changes only their logical compute dtype, not their quantized storage dtype.
    """
    dtype = linear_autocast_dtype(input)
    if dtype is None:
        return input, weight, bias

    device_type = input.device.type

    def cast_if_eligible(tensor: torch.Tensor) -> torch.Tensor:
        if (
            tensor.is_floating_point()
            and tensor.device.type == device_type
            and tensor.dtype is not torch.float64
        ):
            return tensor.to(dtype=dtype)
        return tensor

    return (
        cast_if_eligible(input),
        cast_if_eligible(weight),
        None if bias is None else cast_if_eligible(bias),
    )


def empty_linear_output(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    out_features: int,
    reduction_units: int,
    bias: torch.Tensor | None,
) -> torch.Tensor | None:
    """Return an empty or zero-reduction output tensor when a linear projection has no MAC work."""
    leading_shape = input.shape[:-1]
    if math.prod(leading_shape) == 0 or out_features == 0:
        return input.new_empty((*leading_shape, out_features))
    if reduction_units == 0:
        if bias is None:
            return input.new_zeros((*leading_shape, out_features))
        return bias.to(input.dtype).expand(*leading_shape, out_features).clone()
    return None


def validate_linear_operands(
    input: torch.Tensor,  # noqa: A002
    *,
    out_features: int,
    expected_features: int,
    weight_device: torch.device,
    dtype: torch.dtype,
    scale: torch.Tensor,
    bias: torch.Tensor | None,
    extra_grad_tensor: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Validate input, bias, and autograd contracts shared by ConvRot linears."""
    if input.ndim == 0 or input.shape[-1] != expected_features:
        actual = 0 if input.ndim == 0 else input.shape[-1]
        raise ValueError(
            f"ConvRot linear input has {actual} features, expected {expected_features}"
        )
    if input.device != weight_device:
        raise ValueError(
            f"ConvRot input and weight must share a device, got {input.device}/{weight_device}"
        )
    if input.dtype is not dtype:
        raise ValueError(
            f"ConvRot input must match the weight's logical dtype, got {input.dtype}/{dtype}"
        )
    if input.layout is not torch.strided:
        raise ValueError("ConvRot input must use strided layout")

    if bias is not None:
        if not isinstance(bias, torch.Tensor):
            raise TypeError(
                f"ConvRot linear bias must be a tensor or None, got {type(bias).__name__}"
            )
        expected_bias_shape = (out_features,)
        if tuple(bias.shape) != expected_bias_shape:
            raise ValueError(
                f"ConvRot linear bias must have shape {expected_bias_shape}, "
                f"got {tuple(bias.shape)}"
            )
        if bias.device != input.device:
            raise ValueError(
                "ConvRot input, weight, and bias must share a device, "
                f"got {input.device}/{weight_device}/{bias.device}"
            )
        _bias.validate_dtype(bias, "ConvRot linear")
        if bias.layout is not torch.strided:
            raise ValueError("ConvRot linear bias must use strided layout")

    if torch.is_grad_enabled() and (
        input.requires_grad
        or scale.requires_grad
        or (extra_grad_tensor is not None and extra_grad_tensor.requires_grad)
        or (bias is not None and bias.requires_grad)
    ):
        raise RuntimeError(
            "ConvRot linear does not support autograd; detach its inputs or use no_grad"
        )
    return None if bias is None else bias.contiguous()


def group_multi_projection_chunks(
    out_tensors: Sequence[torch.Tensor],
    biases: Sequence[torch.Tensor | None],
    *,
    max_projs: int = 4,
) -> list[list[int]]:
    """Partition non-empty projections into chunks of <= ``max_projs`` with matching bias dtype."""
    chunks: list[list[int]] = []
    cur: list[int] = []
    cur_bias_dtype: torch.dtype | None = None
    for idx, (tensor, bias) in enumerate(zip(out_tensors, biases, strict=True)):
        if tensor.shape[0] == 0:
            continue
        bias_dtype = None if bias is None else bias.dtype
        conflict = (
            cur_bias_dtype is not None
            and bias_dtype is not None
            and bias_dtype is not cur_bias_dtype
        )
        if len(cur) >= max_projs or conflict:
            chunks.append(cur)
            cur = []
            cur_bias_dtype = None
        cur.append(idx)
        if bias_dtype is not None:
            cur_bias_dtype = bias_dtype
    if cur:
        chunks.append(cur)
    return chunks


__all__ = [
    "apply_linear_autocast",
    "bind_linear_arguments",
    "empty_linear_output",
    "group_multi_projection_chunks",
    "linear_autocast_dtype",
    "validate_linear_operands",
]
