"""ConvRot INT8 linear ``custom_op`` schemas, fake impls, and ``F.linear`` dispatch."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import torch

from piper_kernels._input_activations import ActivationSpec, input_activation_width
from piper_kernels._validation import PrevalidationSlot, is_fake_or_compiling
from piper_kernels.weights._convrot.int8.tensor import ConvRotInt8Tensor

from . import dispatch
from .validation import (
    validate_convrot_int8_linear_op,
    validate_linear_dispatch_args,
    validate_linear_prepared_op,
    validate_linear_storage_call,
    validate_multi_args,
    validate_prepare_input_op,
)

_PREVALIDATED_INT8_LINEAR: PrevalidationSlot[ActivationSpec] = PrevalidationSlot(
    "convrot_int8_linear_validated_act"
)
_PREVALIDATED_INT8_PREPARED: PrevalidationSlot[bool] = PrevalidationSlot(
    "convrot_int8_linear_prepared_validated"
)
_PREVALIDATED_INT8_MULTI: PrevalidationSlot[bool] = PrevalidationSlot(
    "convrot_int8_linear_multi_validated"
)


def _require_backend_if_real_or_compiling(
    tensor: torch.Tensor,
    non_null: Sequence[torch.Tensor],
) -> None:
    if tensor.device.type == "cuda" and (
        torch.compiler.is_compiling() or not is_fake_or_compiling(non_null)
    ):
        dispatch.require_linear_backend(tensor)


def _empty_prepared_outputs(
    input: torch.Tensor,  # noqa: A002
    act: ActivationSpec,
) -> tuple[torch.Tensor, torch.Tensor]:
    input_width = input.shape[-1] // input_activation_width(act.activation_fn)
    return (
        input.new_empty((*input.shape[:-1], input_width), dtype=torch.int8),
        input.new_empty(input.shape[:-1], dtype=torch.float32),
    )


def _empty_multi_outputs(
    input_qdata: torch.Tensor,
    weight_qdata: Sequence[torch.Tensor],
    logical_dtype: torch.dtype,
) -> list[torch.Tensor]:
    leading = input_qdata.shape[:-1]
    return [
        input_qdata.new_empty((*leading, wq.shape[0]), dtype=logical_dtype) for wq in weight_qdata
    ]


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
    non_null = tuple(
        t for t in (input, weight_qdata, weight_scale, bias, input_scale) if t is not None
    )
    cached_act = _PREVALIDATED_INT8_LINEAR.consume(non_null)
    if cached_act is not None:
        act = cached_act
    else:
        act = validate_convrot_int8_linear_op(
            input,
            weight_qdata,
            weight_scale,
            bias,
            group_size,
            activation,
            input_scale,
            up_first=up_first,
            gate_bound=gate_bound,
            up_bound=up_bound,
            gate_alpha=gate_alpha,
            up_bias=up_bias,
            symbolic=is_fake_or_compiling(non_null),
        )
    if input.device.type == "meta":
        return input.new_empty((*input.shape[:-1], weight_scale.shape[0]))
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
def _linear_fake(  # noqa: PLR0913, PLR0917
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
    validate_convrot_int8_linear_op(
        input,
        weight_qdata,
        weight_scale,
        bias,
        group_size,
        activation,
        input_scale,
        up_first=up_first,
        gate_bound=gate_bound,
        up_bound=up_bound,
        gate_alpha=gate_alpha,
        up_bias=up_bias,
        symbolic=True,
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
    non_null = (input, input_scale) if input_scale is not None else (input,)
    act = validate_prepare_input_op(
        input,
        group_size,
        activation,
        input_scale,
        up_first=up_first,
        gate_bound=gate_bound,
        up_bound=up_bound,
        gate_alpha=gate_alpha,
        up_bias=up_bias,
        symbolic=is_fake_or_compiling(non_null),
    )
    if input.device.type == "meta":
        return _empty_prepared_outputs(input, act)
    return dispatch.require_linear_backend(input).prepare_input(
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
    group_size: int,
    activation: str | None = None,
    input_scale: torch.Tensor | None = None,
    up_first: bool = False,
    gate_bound: float | None = None,
    up_bound: float | None = None,
    gate_alpha: float | None = None,
    up_bias: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    act = validate_prepare_input_op(
        input,
        group_size,
        activation,
        input_scale,
        up_first=up_first,
        gate_bound=gate_bound,
        up_bound=up_bound,
        gate_alpha=gate_alpha,
        up_bias=up_bias,
        symbolic=True,
    )
    return _empty_prepared_outputs(input, act)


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
    non_null = tuple(
        t for t in (input_qdata, input_scale, weight_qdata, weight_scale, bias) if t is not None
    )
    if _PREVALIDATED_INT8_PREPARED.consume(non_null) is None:
        validate_linear_prepared_op(
            input_qdata,
            input_scale,
            weight_qdata,
            weight_scale,
            bias,
            logical_dtype,
            symbolic=is_fake_or_compiling(non_null),
        )
    if input_qdata.device.type == "meta":
        return input_qdata.new_empty(
            (*input_qdata.shape[:-1], weight_qdata.shape[0]),
            dtype=logical_dtype,
        )
    return dispatch.require_linear_backend(input_qdata).linear_prepared(
        input_qdata, input_scale, weight_qdata, weight_scale, bias, logical_dtype
    )


@linear_prepared.register_fake
def _linear_prepared_fake(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    weight_qdata: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
    logical_dtype: torch.dtype,
) -> torch.Tensor:
    validate_linear_prepared_op(
        input_qdata,
        input_scale,
        weight_qdata,
        weight_scale,
        bias,
        logical_dtype,
        symbolic=True,
    )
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
    non_null = (
        input_qdata,
        input_scale,
        *weight_qdata,
        *weight_scales,
        *(b for b in biases if b is not None),
    )
    if _PREVALIDATED_INT8_MULTI.consume(non_null) is None:
        validate_multi_args(
            input_qdata,
            input_scale,
            weight_qdata,
            weight_scales,
            biases,
            logical_dtype,
            symbolic=is_fake_or_compiling(non_null),
        )
    if input_qdata.device.type == "meta":
        return _empty_multi_outputs(input_qdata, weight_qdata, logical_dtype)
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
        input_qdata,
        input_scale,
        weight_qdata,
        weight_scales,
        biases,
        logical_dtype,
        symbolic=True,
    )
    return _empty_multi_outputs(input_qdata, weight_qdata, logical_dtype)


def run_prepared_linear(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    weight_qdata: torch.Tensor,
    weight_scale: torch.Tensor,
    canonical_bias: torch.Tensor | None,
    logical_dtype: torch.dtype,
) -> torch.Tensor:
    """Execute pre-validated prepared ConvRot INT8 linear through the registered custom op."""
    non_null = tuple(
        t
        for t in (input_qdata, input_scale, weight_qdata, weight_scale, canonical_bias)
        if t is not None
    )
    _require_backend_if_real_or_compiling(input_qdata, non_null)
    with _PREVALIDATED_INT8_PREPARED.bind(non_null, True):
        return linear_prepared(
            input_qdata,
            input_scale,
            weight_qdata,
            weight_scale,
            canonical_bias,
            logical_dtype,
        )


def run_linear_projections(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    weight_qdata: Sequence[torch.Tensor],
    weight_scales: Sequence[torch.Tensor],
    biases: Sequence[torch.Tensor | None],
    logical_dtype: torch.dtype,
) -> list[torch.Tensor]:
    """Execute pre-validated sibling ConvRot INT8 projections via the registered custom op."""
    non_null = (
        input_qdata,
        input_scale,
        *weight_qdata,
        *weight_scales,
        *(b for b in biases if b is not None),
    )
    _require_backend_if_real_or_compiling(input_qdata, non_null)
    with _PREVALIDATED_INT8_MULTI.bind(non_null, True):
        return linear_projections(
            input_qdata,
            input_scale,
            weight_qdata,
            weight_scales,
            biases,
            logical_dtype,
        )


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
    non_null = tuple(t for t in (input, qdata, scale, bias, input_scale) if t is not None)
    _require_backend_if_real_or_compiling(input, non_null)
    with _PREVALIDATED_INT8_LINEAR.bind(non_null, act):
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
    "run_linear_projections",
    "run_prepared_linear",
]
