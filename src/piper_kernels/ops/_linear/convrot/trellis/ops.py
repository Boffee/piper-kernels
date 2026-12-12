"""ConvRot Trellis linear ``custom_op`` schemas, fake impls, and ``F.linear`` dispatch."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import torch

from piper_kernels._validation import PrevalidationSlot, is_fake_or_compiling
from piper_kernels.weights._convrot.trellis import ConvRotTrellisTensor

from . import dispatch as trellis_dispatch
from .validation import (
    require_supported_trellis_device,
    validate_linear_dispatch_args,
    validate_multi_args,
    validate_trellis_linear_op,
)

_PREVALIDATED_TRELLIS_LINEAR: PrevalidationSlot[torch.dtype] = PrevalidationSlot(
    "convrot_trellis_linear_validated_dtype"
)
_PREVALIDATED_TRELLIS_MULTI: PrevalidationSlot[bool] = PrevalidationSlot(
    "convrot_trellis_multi_validated"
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
    non_null = tuple(
        t
        for t in (input, bitstreams, block_scales, scale, row_offsets, bias, input_scale)
        if t is not None
    )
    cached_dtype = _PREVALIDATED_TRELLIS_LINEAR.consume(non_null)
    if cached_dtype is not None:
        resolved_dtype = cached_dtype
    else:
        symbolic = is_fake_or_compiling(non_null)
        resolved_dtype = validate_trellis_linear_op(
            input,
            bitstreams,
            block_scales,
            scale,
            row_offsets,
            bias,
            block_size,
            group_size,
            input_scale,
            logical_dtype,
            symbolic=symbolic,
            check_target=not symbolic,
        )
    if input.device.type == "meta":
        return input.new_empty((*input.shape[:-1], block_scales.shape[0]), dtype=resolved_dtype)
    if input_scale is not None:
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
    resolved_dtype = validate_trellis_linear_op(
        input,
        bitstreams,
        block_scales,
        scale,
        row_offsets,
        bias,
        block_size,
        group_size,
        input_scale,
        logical_dtype,
        symbolic=True,
        check_target=False,
    )
    return input.new_empty((*input.shape[:-1], block_scales.shape[0]), dtype=resolved_dtype)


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
    non_null = (
        input,
        input_scale,
        *bitstreams,
        *block_scales,
        *scales,
        *row_offsets,
        *(b for b in biases if b is not None),
    )
    if _PREVALIDATED_TRELLIS_MULTI.consume(non_null) is None:
        symbolic = is_fake_or_compiling(non_null)
        validate_multi_args(
            input,
            input_scale,
            bitstreams,
            block_scales,
            scales,
            row_offsets,
            biases,
            block_size,
            logical_dtype,
            symbolic=symbolic,
            check_target=not symbolic,
        )
    leading = input.shape[:-1]
    if input.device.type == "meta":
        return [
            input.new_empty((*leading, bsc.shape[0]), dtype=logical_dtype) for bsc in block_scales
        ]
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
    block_size: int,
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
        block_size,
        logical_dtype,
        symbolic=True,
        check_target=False,
    )
    leading = input.shape[:-1]
    return [input.new_empty((*leading, bsc.shape[0]), dtype=logical_dtype) for bsc in block_scales]


def run_prepared_linear(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    weight: ConvRotTrellisTensor,
    canonical_bias: torch.Tensor | None,
) -> torch.Tensor:
    """Execute pre-validated prepared ConvRot Trellis linear through the registered custom op."""
    non_null = tuple(
        t
        for t in (
            input_qdata,
            weight.bitstreams,
            weight.block_scales,
            weight.scale,
            weight.row_offsets,
            canonical_bias,
            input_scale,
        )
        if t is not None
    )
    require_supported_trellis_device(
        input_qdata.device, check_target=not is_fake_or_compiling(non_null)
    )
    with _PREVALIDATED_TRELLIS_LINEAR.bind(non_null, weight.dtype):
        return linear(
            input_qdata,
            weight.bitstreams,
            weight.block_scales,
            weight.scale,
            weight.row_offsets,
            canonical_bias,
            weight.block_size,
            weight.group_size,
            input_scale,
            weight.dtype,
        )


def run_linear_projections(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    weights: Sequence[ConvRotTrellisTensor],
    biases: Sequence[torch.Tensor | None],
    *,
    block_size: int,
    logical_dtype: torch.dtype,
) -> list[torch.Tensor]:
    """Execute pre-validated sibling ConvRot Trellis projections via the registered custom op."""
    bitstreams = [w.bitstreams for w in weights]
    block_scales = [w.block_scales for w in weights]
    scales = [w.scale for w in weights]
    row_offsets = [w.row_offsets for w in weights]
    non_null = (
        input_qdata,
        input_scale,
        *bitstreams,
        *block_scales,
        *scales,
        *row_offsets,
        *(b for b in biases if b is not None),
    )
    require_supported_trellis_device(
        input_qdata.device, check_target=not is_fake_or_compiling(non_null)
    )
    with _PREVALIDATED_TRELLIS_MULTI.bind(non_null, True):
        return linear_projections(
            input_qdata,
            input_scale,
            bitstreams,
            block_scales,
            scales,
            row_offsets,
            biases,
            block_size,
            logical_dtype,
        )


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
    non_null = tuple(
        t
        for t in (
            converted_input,
            converted_weight.bitstreams,
            converted_weight.block_scales,
            converted_weight.scale,
            converted_weight.row_offsets,
            canonical_bias,
        )
        if t is not None
    )
    with _PREVALIDATED_TRELLIS_LINEAR.bind(non_null, converted_weight.dtype):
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
    "run_linear_projections",
    "run_prepared_linear",
]
