"""Stable ConvRot INT8 custom-op schemas with runtime implementation selection.

Fake implementations describe shared tensor contracts without selecting hardware.
Runtime bodies resolve implementations again, including after compiler rewrites.
"""

import torch

from piper_kernels._input_activations import input_activation_width, validate_up_first

from . import _backend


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
) -> torch.Tensor:
    """Dispatch the stable linear operation to a supported implementation."""
    validate_up_first(up_first)
    return _backend.require_linear_backend(input).linear(
        input,
        weight_qdata,
        weight_scale,
        bias,
        group_size,
        activation_fn,
        input_scale,
        up_first=up_first,
    )


@linear.register_fake
def _linear_fake(
    input: torch.Tensor,  # noqa: A002
    _weight_qdata: torch.Tensor,
    weight_scale: torch.Tensor,
    _bias: torch.Tensor | None,
    _group_size: int,
    _activation_fn: str | None = None,
    _input_scale: torch.Tensor | None = None,
    up_first: bool = False,
) -> torch.Tensor:
    validate_up_first(up_first)
    return input.new_empty((*input.shape[:-1], weight_scale.shape[0]))


@torch.library.custom_op("piper_kernels::convrot_int8_prepare_input", mutates_args=())
def prepare_input(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    group_size: int,
    activation_fn: str | None = None,
    input_scale: torch.Tensor | None = None,
    up_first: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dispatch the stable prepare_input operation to a supported implementation."""
    validate_up_first(up_first)
    input_activation_width(activation_fn)
    return _backend.select_preparation_backend(input).prepare_input(
        input, group_size, activation_fn, input_scale, up_first=up_first
    )


@prepare_input.register_fake
def _prepare_input_fake(
    input: torch.Tensor,  # noqa: A002
    _group_size: int,
    activation_fn: str | None = None,
    _input_scale: torch.Tensor | None = None,
    up_first: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    validate_up_first(up_first)
    input_width = input.shape[-1] // input_activation_width(activation_fn)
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
    return _backend.require_linear_backend(input_qdata).linear_prepared(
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


__all__ = ["linear", "linear_prepared", "prepare_input"]
