"""Pure, format-agnostic linear metadata, autocast, and projection-chunk helpers.

Kept strictly free of weight subclasses, RMSNorm, and collectives so sub-feature
dispatchers, references, and attention projection validators can share them
without pulling in unrelated domains.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import torch

from piper_kernels._validation import reject_autograd as _reject_autograd
from piper_kernels.weights._dispatch import QuantizedWeight

SUPPORTED_BIAS_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def autocast_effective_dtype(
    tensor: torch.Tensor,
    device_type: str,
    autocast_dtype: torch.dtype | None,
) -> torch.dtype:
    """Return the effective compute dtype for ``tensor`` under optional autocast."""
    if (
        autocast_dtype is not None
        and tensor.is_floating_point()
        and tensor.device.type == device_type
        and tensor.dtype is not torch.float64
    ):
        return autocast_dtype
    return tensor.dtype


def cast_for_autocast(tensor: torch.Tensor, target_dtype: torch.dtype) -> torch.Tensor:
    """Cast ``tensor`` to ``target_dtype`` when they differ."""
    return tensor if tensor.dtype is target_dtype else tensor.to(dtype=target_dtype)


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
    return (
        cast_for_autocast(input, autocast_effective_dtype(input, device_type, dtype)),
        cast_for_autocast(weight, autocast_effective_dtype(weight, device_type, dtype)),
        None
        if bias is None
        else cast_for_autocast(bias, autocast_effective_dtype(bias, device_type, dtype)),
    )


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


def validate_bias_dtype(bias: torch.Tensor, name: str) -> None:
    """Require a floating bias dtype supported by every Piper linear epilogue."""
    if bias.dtype not in SUPPORTED_BIAS_DTYPES:
        raise ValueError(f"{name} bias dtype must be FP16, BF16, or FP32, got {bias.dtype}")


def validate_bias_metadata(
    bias: torch.Tensor | None,
    *,
    out_features: int | torch.SymInt,
    device: torch.device,
    bias_dtype: torch.dtype | None,
    name: str,
    unquantized_dtype: torch.dtype | None = None,
) -> None:
    """Validate optional 1-D linear bias metadata against weight shape, device, and dtype."""
    if bias is None:
        return
    if not isinstance(bias, torch.Tensor) or isinstance(bias, QuantizedWeight):
        raise TypeError(
            f"{name} bias must be an unquantized tensor or None, got {type(bias).__name__}"
        )
    if tuple(bias.shape) != (out_features,):
        raise ValueError(f"{name} bias must have shape {(out_features,)}, got {tuple(bias.shape)}")
    if bias.device != device:
        raise ValueError(f"{name} bias must share device {device}, got {bias.device}")
    effective_dtype = bias.dtype if bias_dtype is None else bias_dtype
    if unquantized_dtype is not None:
        if effective_dtype is not unquantized_dtype:
            raise ValueError(
                f"{name} bias dtype {effective_dtype} must match weight dtype {unquantized_dtype}"
            )
    elif effective_dtype not in SUPPORTED_BIAS_DTYPES:
        validate_bias_dtype(bias, name)
    if bias.layout is not torch.strided:
        raise ValueError(f"{name} bias must use strided layout")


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

    validate_bias_metadata(
        bias,
        out_features=out_features,
        device=input.device,
        bias_dtype=None,
        name="ConvRot linear",
    )

    _reject_autograd(input, scale, extra_grad_tensor, bias, operator="ConvRot linear")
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
    "SUPPORTED_BIAS_DTYPES",
    "apply_linear_autocast",
    "autocast_effective_dtype",
    "bind_linear_arguments",
    "cast_for_autocast",
    "empty_linear_output",
    "group_multi_projection_chunks",
    "linear_autocast_dtype",
    "validate_bias_dtype",
    "validate_bias_metadata",
    "validate_linear_operands",
]
