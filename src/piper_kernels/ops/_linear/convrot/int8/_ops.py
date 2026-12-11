"""Stable ConvRot INT8 custom-op schemas with runtime implementation selection.

Fake implementations describe shared tensor contracts without selecting hardware.
Runtime bodies resolve implementations at dispatch time.
"""

# Explicit custom-op schemas take flat tensor arguments required by torch.library.
# ruff: noqa: PLR0913, PLR0917

from collections.abc import Sequence

import torch

from piper_kernels._input_activations import (
    input_activation_width,
    validate_activation_spec,
)
from piper_kernels._validation import reject_autograd

from . import dispatch


@torch.library.custom_op("piper_kernels::convrot_int8_linear", mutates_args=())
def linear(
    input: torch.Tensor,  # noqa: A002
    weight_qdata: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
    group_size: int,
    activation_fn: str | None = None,
    input_scale: torch.Tensor | None = None,
    up_first: bool = False,
    gate_bound: float | None = None,
    up_bound: float | None = None,
    gate_alpha: float | None = None,
    up_bias: float | None = None,
) -> torch.Tensor:
    """Dispatch the stable linear operation to a supported implementation."""
    act = validate_activation_spec(
        activation_fn,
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


@linear.register_fake
def _linear_fake(
    input: torch.Tensor,  # noqa: A002
    _weight_qdata: torch.Tensor,
    weight_scale: torch.Tensor,
    _bias: torch.Tensor | None,
    _group_size: int,
    activation_fn: str | None = None,
    _input_scale: torch.Tensor | None = None,
    up_first: bool = False,
    gate_bound: float | None = None,
    up_bound: float | None = None,
    gate_alpha: float | None = None,
    up_bias: float | None = None,
) -> torch.Tensor:
    validate_activation_spec(
        activation_fn,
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
    activation_fn: str | None = None,
    input_scale: torch.Tensor | None = None,
    up_first: bool = False,
    gate_bound: float | None = None,
    up_bound: float | None = None,
    gate_alpha: float | None = None,
    up_bias: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dispatch the stable prepare_input operation to a supported implementation."""
    act = validate_activation_spec(
        activation_fn,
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
    activation_fn: str | None = None,
    _input_scale: torch.Tensor | None = None,
    up_first: bool = False,
    gate_bound: float | None = None,
    up_bound: float | None = None,
    gate_alpha: float | None = None,
    up_bias: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    act = validate_activation_spec(
        activation_fn,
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


def _validate_int8_multi_args(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    weight_qdata: Sequence[torch.Tensor],
    weight_scales: Sequence[torch.Tensor],
    biases: Sequence[torch.Tensor | None],
    logical_dtype: torch.dtype,
) -> None:
    count = len(weight_qdata)
    if count == 0 or len(weight_scales) != count or len(biases) != count:
        raise ValueError(
            "ConvRot INT8 linear_projections requires non-empty matching projection sequences"
        )
    if input_qdata.dtype is not torch.int8:
        raise ValueError(f"Prepared ConvRot INT8 input must be int8, got {input_qdata.dtype}")
    if input_scale.dtype is not torch.float32:
        raise ValueError(
            f"Prepared ConvRot INT8 input_scale must be float32, got {input_scale.dtype}"
        )
    if logical_dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(
            "Prepared ConvRot INT8 linear requires float16, bfloat16, or float32 "
            f"logical_dtype, got {logical_dtype}"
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
    reject_autograd(input_scale, *weight_scales, *biases, operator="ConvRot linear")
    _validate_int8_multi_args(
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
    reject_autograd(input_scale, *weight_scales, *biases, operator="ConvRot linear")
    _validate_int8_multi_args(
        input_qdata, input_scale, weight_qdata, weight_scales, biases, logical_dtype
    )
    leading = input_qdata.shape[:-1]
    return [
        input_qdata.new_empty((*leading, wq.shape[0]), dtype=logical_dtype) for wq in weight_qdata
    ]


__all__ = ["linear", "linear_prepared", "linear_projections", "prepare_input"]
