"""ConvRot INT8 linear ``custom_op`` schemas, fake impls, and ``F.linear`` dispatch."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import torch
from torch._subclasses.fake_tensor import FakeTensor

from piper_kernels._input_activations import (
    input_activation_width,
    validate_activation_spec,
)
from piper_kernels.weights._convrot.int8.tensor import ConvRotInt8Tensor

from . import dispatch
from .validation import (
    validate_linear_dispatch_args,
    validate_linear_storage_call,
    validate_multi_args,
)


@torch.library.custom_op("piper_kernels::convrot_int8_linear", mutates_args=())
def convrot_int8_linear(  # noqa: PLR0913, PLR0917
    input: torch.Tensor,  # noqa: A002
    weight_qdata: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
    group_size: int,
    activation: str | None = None,
    input_scale: torch.Tensor | None = None,
    up_first: bool = False,
    gate_bound: float | None = None,
    up_bound: float | None = None,
    gate_alpha: float | None = None,
    up_bias: float | None = None,
) -> torch.Tensor:
    """Dispatch the stable linear operation to a supported implementation."""
    act = validate_activation_spec(
        activation,
        up_first=up_first,
        gate_bound=gate_bound,
        up_bound=up_bound,
        gate_alpha=gate_alpha,
        up_bias=up_bias,
    )
    return dispatch.require_linear_backend(input).linear(
        input,
        weight_qdata,
        weight_scale,
        bias,
        group_size,
        act.activation_fn,
        input_scale,
        up_first=act.up_first,
        gate_bound=act.gate_bound,
        up_bound=act.up_bound,
        gate_alpha=act.gate_alpha,
        up_bias=act.up_bias,
    )


@convrot_int8_linear.register_fake
def _linear_fake(
    input: torch.Tensor,  # noqa: A002
    _weight_qdata: torch.Tensor,
    weight_scale: torch.Tensor,
    _bias: torch.Tensor | None,
    _group_size: int,
    activation: str | None = None,
    _input_scale: torch.Tensor | None = None,
    up_first: bool = False,
    gate_bound: float | None = None,
    up_bound: float | None = None,
    gate_alpha: float | None = None,
    up_bias: float | None = None,
) -> torch.Tensor:
    validate_activation_spec(
        activation,
        up_first=up_first,
        gate_bound=gate_bound,
        up_bound=up_bound,
        gate_alpha=gate_alpha,
        up_bias=up_bias,
    )
    return input.new_empty((*input.shape[:-1], weight_scale.shape[0]))


@torch.library.custom_op("piper_kernels::convrot_int8_prepare_input", mutates_args=())
def prepare_input(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    group_size: int,
    activation: str | None = None,
    input_scale: torch.Tensor | None = None,
    up_first: bool = False,
    gate_bound: float | None = None,
    up_bound: float | None = None,
    gate_alpha: float | None = None,
    up_bias: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dispatch the stable prepare_input operation to a supported implementation."""
    act = validate_activation_spec(
        activation,
        up_first=up_first,
        gate_bound=gate_bound,
        up_bound=up_bound,
        gate_alpha=gate_alpha,
        up_bias=up_bias,
    )
    return dispatch.select_preparation_backend(input).prepare_input(
        input,
        group_size,
        act.activation_fn,
        input_scale,
        up_first=act.up_first,
        gate_bound=act.gate_bound,
        up_bound=act.up_bound,
        gate_alpha=act.gate_alpha,
        up_bias=act.up_bias,
    )


@prepare_input.register_fake
def _prepare_input_fake(
    input: torch.Tensor,  # noqa: A002
    _group_size: int,
    activation: str | None = None,
    _input_scale: torch.Tensor | None = None,
    up_first: bool = False,
    gate_bound: float | None = None,
    up_bound: float | None = None,
    gate_alpha: float | None = None,
    up_bias: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    act = validate_activation_spec(
        activation,
        up_first=up_first,
        gate_bound=gate_bound,
        up_bound=up_bound,
        gate_alpha=gate_alpha,
        up_bias=up_bias,
    )
    input_width = input.shape[-1] // input_activation_width(act.activation_fn)
    return (
        input.new_empty((*input.shape[:-1], input_width), dtype=torch.int8),
        input.new_empty(input.shape[:-1], dtype=torch.float32),
    )


@torch.library.custom_op("piper_kernels::convrot_int8_linear_prepared", mutates_args=())
def linear_prepared(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    weight_qdata: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
    logical_dtype: torch.dtype,
) -> torch.Tensor:
    """Dispatch the stable linear_prepared operation to a supported implementation."""
    return dispatch.require_linear_backend(input_qdata).linear_prepared(
        input_qdata, input_scale, weight_qdata, weight_scale, bias, logical_dtype
    )


@linear_prepared.register_fake
def _linear_prepared_fake(
    input_qdata: torch.Tensor,
    _input_scale: torch.Tensor,
    weight_qdata: torch.Tensor,
    _weight_scale: torch.Tensor,
    _bias: torch.Tensor | None,
    logical_dtype: torch.dtype,
) -> torch.Tensor:
    return input_qdata.new_empty(
        (*input_qdata.shape[:-1], weight_qdata.shape[0]),
        dtype=logical_dtype,
    )


@torch.library.custom_op("piper_kernels::convrot_int8_linear_projections", mutates_args=())
def linear_projections(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    weight_qdata: Sequence[torch.Tensor],
    weight_scales: Sequence[torch.Tensor],
    biases: Sequence[torch.Tensor | None],
    logical_dtype: torch.dtype,
) -> list[torch.Tensor]:
    """Dispatch sibling prepared ConvRot INT8 projections sharing one INT8 activation."""
    validate_multi_args(
        input_qdata, input_scale, weight_qdata, weight_scales, biases, logical_dtype
    )
    leading = input_qdata.shape[:-1]
    if input_qdata.device.type == "meta":
        return [
            input_qdata.new_empty((*leading, wq.shape[0]), dtype=logical_dtype)
            for wq in weight_qdata
        ]
    return dispatch.require_linear_backend(input_qdata).linear_prepared_multi(
        input_qdata,
        input_scale,
        weight_qdata,
        weight_scales,
        biases,
        logical_dtype,
    )


@linear_projections.register_fake
def _linear_projections_fake(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    weight_qdata: Sequence[torch.Tensor],
    weight_scales: Sequence[torch.Tensor],
    biases: Sequence[torch.Tensor | None],
    logical_dtype: torch.dtype,
) -> list[torch.Tensor]:
    validate_multi_args(
        input_qdata, input_scale, weight_qdata, weight_scales, biases, logical_dtype
    )
    leading = input_qdata.shape[:-1]
    return [
        input_qdata.new_empty((*leading, wq.shape[0]), dtype=logical_dtype) for wq in weight_qdata
    ]


def linear(  # noqa: PLR0913
    input: torch.Tensor,  # noqa: A002
    qdata: torch.Tensor,
    scale: torch.Tensor,
    dtype: torch.dtype,
    group_size: int,
    bias: torch.Tensor | None = None,
    *,
    activation_fn: str | None = None,
    input_scale: torch.Tensor | None = None,
    up_first: bool = False,
    gate_bound: float | None = None,
    up_bound: float | None = None,
    gate_alpha: float | None = None,
    up_bias: float | None = None,
) -> torch.Tensor:
    """Apply raw ConvRot INT8 storage to a floating-point activation.

    ``qdata`` stores the two-dimensional INT8 weight in its rotated basis,
    and ``scale`` contains one float32 value per output channel. This is the
    internal storage-level ABI. Consumers should call
    :func:`torch.nn.functional.linear` with a ``ConvRotInt8Tensor`` weight.
    """
    act, bias = validate_linear_storage_call(
        input,
        qdata,
        scale,
        dtype,
        group_size,
        bias,
        activation_fn=activation_fn,
        input_scale=input_scale,
        up_first=up_first,
        gate_bound=gate_bound,
        up_bound=up_bound,
        gate_alpha=gate_alpha,
        up_bias=up_bias,
    )
    if input.device.type == "meta":
        return input.new_empty((*input.shape[:-1], qdata.shape[0]))
    if input.device.type != "cuda":
        raise ValueError(
            f"ConvRot INT8 linear requires a supported CUDA or ROCm GPU, got {input.device}"
        )
    is_compiling = torch.compiler.is_compiling()
    if not is_compiling and isinstance(input, FakeTensor):
        return convrot_int8_linear(
            input,
            qdata,
            scale,
            bias,
            group_size,
            act.activation_fn,
            input_scale,
            act.up_first,
            act.gate_bound,
            act.up_bound,
            act.gate_alpha,
            act.up_bias,
        )
    backend = dispatch.require_linear_backend(input)
    if is_compiling:
        return convrot_int8_linear(
            input,
            qdata,
            scale,
            bias,
            group_size,
            act.activation_fn,
            input_scale,
            act.up_first,
            act.gate_bound,
            act.up_bound,
            act.gate_alpha,
            act.up_bias,
        )
    return backend.linear(
        input,
        qdata,
        scale,
        bias,
        group_size,
        act.activation_fn,
        input_scale,
        up_first=act.up_first,
        gate_bound=act.gate_bound,
        up_bound=act.up_bound,
        gate_alpha=act.gate_alpha,
        up_bias=act.up_bias,
    )


@ConvRotInt8Tensor.implements(torch.ops.aten.linear.default)
@ConvRotInt8Tensor.implements_torch_function(torch.nn.functional.linear)
def linear_dispatch(
    _func: Callable[..., torch.Tensor],
    _types: tuple[type, ...],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> torch.Tensor:
    """Apply a ConvRot INT8 linear projection via ``torch.nn.functional.linear``."""
    converted_input, converted_weight, bias = validate_linear_dispatch_args(args, kwargs)
    return linear(
        converted_input,
        converted_weight.qdata,
        converted_weight.scale,
        converted_weight.dtype,
        converted_weight.group_size,
        bias,
        input_scale=converted_weight.act_per_tensor_scale,
    )


__all__ = [
    "convrot_int8_linear",
    "linear",
    "linear_dispatch",
    "linear_prepared",
    "linear_projections",
    "prepare_input",
]
