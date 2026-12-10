"""Stable ConvRot Trellis custom-op schema with runtime backend dispatch."""

from collections.abc import Sequence

import torch

from piper_kernels._triton import runtime
from piper_kernels._validation import reject_autograd

from . import dispatch as trellis_dispatch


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
        if input.dtype is not torch.int8:
            raise ValueError(f"Prepared ConvRot Trellis input must be int8, got {input.dtype}")
        if logical_dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise ValueError(
                "Prepared ConvRot Trellis linear requires float16, bfloat16, or float32 "
                f"logical_dtype, got {logical_dtype}"
            )
        if input.device.type == "meta":
            return input.new_empty((*input.shape[:-1], block_scales.shape[0]), dtype=logical_dtype)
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
            logical_dtype,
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
        if logical_dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise ValueError(
                "Prepared ConvRot Trellis linear requires float16, bfloat16, or float32 "
                f"logical_dtype, got {logical_dtype}"
            )
        return input.new_empty((*input.shape[:-1], block_scales.shape[0]), dtype=logical_dtype)
    return input.new_empty((*input.shape[:-1], block_scales.shape[0]))


def _validate_trellis_multi_args(
    input: torch.Tensor,  # noqa: A002
    input_scale: torch.Tensor,
    bitstreams: Sequence[torch.Tensor],
    block_scales: Sequence[torch.Tensor],
    scales: Sequence[torch.Tensor],
    row_offsets: Sequence[torch.Tensor],
    biases: Sequence[torch.Tensor | None],
    logical_dtype: torch.dtype,
) -> None:
    count = len(bitstreams)
    if (
        count == 0
        or len(block_scales) != count
        or len(scales) != count
        or len(row_offsets) != count
        or len(biases) != count
    ):
        raise ValueError(
            "ConvRot Trellis linear_projections requires non-empty matching projection sequences"
        )
    if input.dtype is not torch.int8:
        raise ValueError(f"Prepared ConvRot Trellis input must be int8, got {input.dtype}")
    if input_scale.dtype is not torch.float32:
        raise ValueError(
            f"Prepared ConvRot Trellis input_scale must be float32, got {input_scale.dtype}"
        )
    if logical_dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(
            "Prepared ConvRot Trellis linear requires float16, bfloat16, or float32 "
            f"logical_dtype, got {logical_dtype}"
        )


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
    reject_autograd(input_scale, *scales, *block_scales, *biases, operator="ConvRot linear")
    _validate_trellis_multi_args(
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
    reject_autograd(input_scale, *scales, *block_scales, *biases, operator="ConvRot linear")
    _validate_trellis_multi_args(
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


__all__ = ["linear", "linear_projections"]
