"""Generic activation preparation without a tuned linear backend."""

from __future__ import annotations

import torch

from piper_kernels._input_activations import apply_input_activation, input_activation_width
from piper_kernels._triton import runtime
from piper_kernels.weights._convrot._rotation import validate_group_size
from piper_kernels.weights._convrot.int8._quantization import validate_activation_scale
from piper_kernels.weights._convrot.int8.triton import quantize_input
from piper_kernels.weights._convrot.triton import rotate_input

from . import reference


def _use_triton(value: torch.Tensor) -> bool:
    # Bound live row storage; wider GPU rows still work through ordinary PyTorch on GPU.
    return value.numel() != 0 and value.shape[-1] <= 16384 and runtime.supports_device(value.device)


def _prepare_input_triton(
    input: torch.Tensor,  # noqa: A002
    group_size: int,
    input_scale: torch.Tensor | None = None,
    *,
    out: tuple[torch.Tensor, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Use separate rotation and row quantization to bound fused live storage."""
    width = input.shape[-1]
    value = input.resolve_neg().resolve_conj().reshape(-1, width).contiguous()
    if value.shape[0] == 0:
        return out
    rotated = torch.empty(value.shape, device=value.device, dtype=torch.float32)
    rotate_input(value, rotated, group_size, num_warps=4)
    quantize_input(rotated, out[0], out[1], input_scale=input_scale, num_warps=4)
    return out


def prepare_input(
    input: torch.Tensor,  # noqa: A002
    group_size: int,
    activation_fn: str | None = None,
    input_scale: torch.Tensor | None = None,
    *,
    up_first: bool = False,
    gate_bound: float | None = None,
    up_bound: float | None = None,
    gate_alpha: float | None = None,
    up_bias: float | None = None,
    out: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate and quantize on a supported GPU without requiring a tuned INT8 matrix backend."""
    validate_group_size(group_size)
    validate_activation_scale(input_scale, input.device)
    if input.ndim == 0 or input.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("ConvRot preparation requires floating-point input with a feature axis")
    width_factor = input_activation_width(activation_fn)
    if input.shape[-1] % width_factor or (input.shape[-1] // width_factor) % group_size:
        raise ValueError("ConvRot preparation width must be divisible by group size")
    shapes = ((*input.shape[:-1], input.shape[-1] // width_factor), input.shape[:-1])
    dtypes = (torch.int8, torch.float32)
    if out is not None and any(
        output.shape != shape
        or output.dtype != dtype
        or output.device != input.device
        or not output.is_contiguous()
        for output, shape, dtype in zip(out, shapes, dtypes, strict=True)
    ):
        raise ValueError("ConvRot preparation output storage is incompatible")
    if input.device.type != "cuda" or not runtime.supports_device(input.device):
        raise ValueError(
            f"ConvRot INT8 preparation requires a supported CUDA or ROCm GPU, got {input.device}"
        )
    value = apply_input_activation(
        input,
        activation_fn,
        up_first=up_first,
        gate_bound=gate_bound,
        up_bound=up_bound,
        gate_alpha=gate_alpha,
        up_bias=up_bias,
    ).contiguous()
    if out is None:
        out = (
            torch.empty(shapes[0], dtype=dtypes[0], device=value.device),
            torch.empty(shapes[1], dtype=dtypes[1], device=value.device),
        )
    if value.numel() == 0:
        if input_scale is None:
            out[1].fill_(1e-30)
        else:
            out[1].copy_(input_scale)
    elif _use_triton(value):
        _prepare_input_triton(value, group_size, input_scale, out=out)
    else:
        prepared = reference.prepare_input(value, group_size, input_scale)
        for output, prepared_value in zip(out, prepared, strict=True):
            output.copy_(prepared_value)
    return out


__all__ = ["prepare_input"]
