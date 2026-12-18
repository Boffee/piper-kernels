"""Portable INT8 ConvRot reference implementation."""

import math

import torch

from piper_kernels._input_activations import apply_activation, validate_activation_args
from piper_kernels.weights._convrot._quantization import dynamic_quantize_rows
from piper_kernels.weights._convrot._rotation import rotate_groups


def prepare_input(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    group_size: int,
    input_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate and quantize a linear input using dynamic or static input scaling."""
    input_2d = input.reshape(math.prod(input.shape[:-1]), input.shape[-1])
    rotated = rotate_groups(input_2d.float(), group_size)
    if input_scale is None:
        input_qdata, row_scales = dynamic_quantize_rows(rotated)
    else:
        input_qdata = (rotated / input_scale).round().clamp(-128, 127).to(torch.int8)
        row_scales = input_scale.expand(input_2d.shape[0]).clone()
    return input_qdata.reshape(input.shape), row_scales.reshape(input.shape[:-1])


def linear_prepared(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    weight_qdata: torch.Tensor,
    weight_scale: torch.Tensor,
    logical_dtype: torch.dtype,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply a ConvRot weight to an already rotated and quantized linear input."""
    leading_shape = input_qdata.shape[:-1]
    in_features = input_qdata.shape[-1]
    rows = math.prod(leading_shape)
    input_2d = input_qdata.reshape(rows, in_features)
    if input_qdata.device.type == "cpu":
        # Keep operands in INT8 while accumulating in INT32; ordinary INT8 @ overflows.
        accumulated = torch._int_mm(input_2d, weight_qdata.T)
    else:
        # Float32 represents each INT8 product exactly. Only very long reductions
        # can round the integer sum, which is preferable to rejecting the shape.
        accumulated = input_2d.float() @ weight_qdata.T.float()

    # Reuse the FP32 accumulator for the epilogue. Out-of-place broadcasts retain
    # multiple full [rows, out_features] temporaries, which is prohibitive for
    # large reference workloads even though the final BF16 output itself fits.
    result = accumulated.to(torch.float32)
    result.mul_(input_scale.reshape(-1, 1).to(torch.float32))
    result.mul_(weight_scale.reshape(1, -1).to(torch.float32))
    if bias is not None:
        result.add_(bias.to(torch.float32))
    return result.to(logical_dtype).reshape(*leading_shape, weight_qdata.shape[0])


def linear(  # noqa: PLR0913
    input: torch.Tensor,  # noqa: A002
    weight_qdata: torch.Tensor,
    weight_scale: torch.Tensor,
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
    input_softcap: float | None = None,
) -> torch.Tensor:
    """Run the portable PyTorch ConvRot W8A8 linear implementation."""
    prepared_input = apply_activation(
        input,
        validate_activation_args(
            activation_fn,
            up_first=up_first,
            gate_bound=gate_bound,
            up_bound=up_bound,
            gate_alpha=gate_alpha,
            up_bias=up_bias,
            input_softcap=input_softcap,
        ),
    )
    input_qdata, row_scales = prepare_input(prepared_input, group_size, input_scale)
    return linear_prepared(
        input_qdata,
        row_scales,
        weight_qdata,
        weight_scale,
        input.dtype,
        bias,
    )


__all__ = [
    "linear",
    "linear_prepared",
    "prepare_input",
]
