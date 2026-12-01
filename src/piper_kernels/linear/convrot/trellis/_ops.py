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
) -> torch.Tensor:
    """Dispatch the stable ConvRot Trellis linear op to Triton or the portable reference."""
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
) -> torch.Tensor:
    return input.new_empty((*input.shape[:-1], block_scales.shape[0]))


__all__ = ["linear"]
