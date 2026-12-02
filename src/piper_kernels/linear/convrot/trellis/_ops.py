"""Stable ConvRot Trellis custom-op schema with runtime backend dispatch."""

import torch

from piper_kernels._triton import runtime


@torch.library.custom_op("piper_kernels::convrot_trellis_linear", mutates_args=())
def linear(
    input: torch.Tensor,  # noqa: A002
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_offsets: torch.Tensor | None,
    bias: torch.Tensor | None,
    block_size: int,
    group_size: int,
    input_scale: torch.Tensor | None = None,
    logical_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Dispatch the stable ConvRot Trellis linear op to Triton or the portable reference.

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
        if runtime.supports_device(input.device):
            from . import triton as trellis_triton  # noqa: PLC0415

            return trellis_triton.linear_prepared(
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
        from . import reference  # noqa: PLC0415

        return reference.linear_w8a8_prepared(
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
    if runtime.supports_device(input.device):
        from . import triton as trellis_triton  # noqa: PLC0415

        return trellis_triton.linear(
            input,
            bitstreams,
            block_scales,
            scale,
            row_offsets,
            bias,
            block_size,
            group_size,
        )
    from . import reference  # noqa: PLC0415

    return reference.linear_a16(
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
    _row_offsets: torch.Tensor | None,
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


__all__ = ["linear"]
