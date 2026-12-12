"""ConvRot Trellis linear ``custom_op`` schemas, fake impls, and ``F.linear`` dispatch."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import torch

from piper_kernels._triton import runtime
from piper_kernels.weights._convrot.trellis import ConvRotTrellisTensor

from . import dispatch as trellis_dispatch
from .validation import (
    validate_linear_dispatch_args,
    validate_multi_args,
    validate_prepared_linear_args,
)


@torch.library.custom_op("piper_kernels::convrot_trellis_linear", mutates_args=())
def linear(
    input: torch.Tensor,  # noqa: A002
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_offsets: torch.Tensor,
    bias: torch.Tensor | None,
    block_size: int,
    group_size: int,
    input_scale: torch.Tensor | None = None,
    logical_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Dispatch the stable ConvRot Trellis linear op to Triton.

    When ``input_scale`` is supplied, ``input`` is an already rotated and quantized
    ``int8`` activation matching ``piper_kernels::convrot_int8_prepare_input`` and
    ``logical_dtype`` selects the floating-point output dtype.
    """
    if input_scale is not None:
        resolved_dtype = validate_prepared_linear_args(input, logical_dtype, check_input_dtype=True)
        if input.device.type == "meta":
            return input.new_empty((*input.shape[:-1], block_scales.shape[0]), dtype=resolved_dtype)
        if not runtime.supports_device(input.device):
            raise ValueError(
                f"ConvRot Trellis linear requires a supported CUDA or ROCm GPU, got {input.device}"
            )
        return trellis_dispatch.linear_prepared(
            input,
            input_scale,
            bitstreams,
            block_scales,
            scale,
            row_offsets,
            bias,
            block_size,
            resolved_dtype,
        )
    if input.device.type == "meta":
        return input.new_empty((*input.shape[:-1], block_scales.shape[0]))
    if not runtime.supports_device(input.device):
        raise ValueError(
            f"ConvRot Trellis linear requires a supported CUDA or ROCm GPU, got {input.device}"
        )
    return trellis_dispatch.linear(
        input,
        bitstreams,
        block_scales,
        scale,
        row_offsets,
        bias,
        block_size,
        group_size,
    )


@linear.register_fake
def _linear_fake(
    input: torch.Tensor,  # noqa: A002
    _bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    _scale: torch.Tensor,
    _row_offsets: torch.Tensor,
    _bias: torch.Tensor | None,
    _block_size: int,
    _group_size: int,
    input_scale: torch.Tensor | None = None,
    logical_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    if input_scale is not None:
        resolved_dtype = validate_prepared_linear_args(
            input, logical_dtype, check_input_dtype=False
        )
        return input.new_empty((*input.shape[:-1], block_scales.shape[0]), dtype=resolved_dtype)
    return input.new_empty((*input.shape[:-1], block_scales.shape[0]))


@torch.library.custom_op("piper_kernels::convrot_trellis_linear_projections", mutates_args=())
def linear_projections(
    input: torch.Tensor,  # noqa: A002
    input_scale: torch.Tensor,
    bitstreams: Sequence[torch.Tensor],
    block_scales: Sequence[torch.Tensor],
    scales: Sequence[torch.Tensor],
    row_offsets: Sequence[torch.Tensor],
    biases: Sequence[torch.Tensor | None],
    block_size: int,
    logical_dtype: torch.dtype,
) -> list[torch.Tensor]:
    """Dispatch sibling prepared ConvRot Trellis linear projections sharing one INT8 activation."""
    validate_multi_args(
        input,
        input_scale,
        bitstreams,
        block_scales,
        scales,
        row_offsets,
        biases,
        logical_dtype,
    )
    leading = input.shape[:-1]
    if input.device.type == "meta":
        return [
            input.new_empty((*leading, bsc.shape[0]), dtype=logical_dtype) for bsc in block_scales
        ]
    if not runtime.supports_device(input.device):
        raise ValueError(
            f"ConvRot Trellis linear requires a supported CUDA or ROCm GPU, got {input.device}"
        )
    return trellis_dispatch.linear_prepared_multi(
        input,
        input_scale,
        bitstreams,
        block_scales,
        scales,
        row_offsets,
        biases,
        block_size,
        logical_dtype,
    )


@linear_projections.register_fake
def _linear_projections_fake(
    input: torch.Tensor,  # noqa: A002
    input_scale: torch.Tensor,
    bitstreams: Sequence[torch.Tensor],
    block_scales: Sequence[torch.Tensor],
    scales: Sequence[torch.Tensor],
    row_offsets: Sequence[torch.Tensor],
    biases: Sequence[torch.Tensor | None],
    _block_size: int,
    logical_dtype: torch.dtype,
) -> list[torch.Tensor]:
    validate_multi_args(
        input,
        input_scale,
        bitstreams,
        block_scales,
        scales,
        row_offsets,
        biases,
        logical_dtype,
    )
    leading = input.shape[:-1]
    return [input.new_empty((*leading, bsc.shape[0]), dtype=logical_dtype) for bsc in block_scales]


@ConvRotTrellisTensor.implements(torch.ops.aten.linear.default)
@ConvRotTrellisTensor.implements_torch_function(torch.nn.functional.linear)
def linear_dispatch(
    _func: Callable[..., torch.Tensor],
    _types: tuple[type, ...],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> torch.Tensor:
    """Apply a ConvRot Trellis linear projection via ``torch.nn.functional.linear``."""
    converted_input, converted_weight, canonical_bias = validate_linear_dispatch_args(args, kwargs)
    return linear(
        converted_input,
        converted_weight.bitstreams,
        converted_weight.block_scales,
        converted_weight.scale,
        converted_weight.row_offsets,
        canonical_bias,
        converted_weight.block_size,
        converted_weight.group_size,
    )


__all__ = [
    "linear",
    "linear_dispatch",
    "linear_projections",
]
