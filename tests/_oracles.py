"""Shared portable reference and oracle helpers for tests."""

from __future__ import annotations

import math

import torch
from _accelerators import ensure_nvfp4_linear_ops
from torch.nn import functional as F  # noqa: N812


def _rotate_groups_butterfly(value: torch.Tensor, group_size: int) -> torch.Tensor:
    features = value.shape[-1]
    compute = value.float() if value.dtype in (torch.float16, torch.bfloat16) else value
    rotated = compute.reshape(math.prod(value.shape[:-1]), features // group_size, group_size)
    stride = 1
    while stride < group_size:
        stage = rotated.reshape(*rotated.shape[:-1], group_size // (4 * stride), 4, stride)
        first, second, third, fourth = (stage * 0.5).unbind(-2)
        p = first + second
        q = first - second
        r = third + fourth
        s = third - fourth
        rotated = torch.stack((p + s, p - s, q + r, r - q), dim=-2).reshape(rotated.shape)
        stride *= 4
    return rotated.to(dtype=value.dtype).reshape(value.shape)


def rotate_groups(tensor: torch.Tensor, group_size: int) -> torch.Tensor:
    """Apply normalized regular H4 Hadamard rotation along the last dimension."""
    if tensor.device.type == "cpu":
        return _rotate_groups_butterfly(tensor, group_size)
    h4 = torch.tensor(
        ((1, 1, 1, -1), (1, 1, -1, 1), (1, -1, 1, 1), (-1, 1, 1, 1)),
        device=tensor.device,
        dtype=tensor.dtype,
    )
    hadamard = h4
    while hadamard.shape[0] < group_size:
        hadamard = torch.kron(hadamard, h4)
    hadamard = hadamard / (group_size**0.5)
    return (
        tensor.reshape(*tensor.shape[:-1], tensor.shape[-1] // group_size, group_size) @ hadamard
    ).reshape_as(tensor)


def apply_activation(
    value: torch.Tensor,
    activation: str | None,
    *,
    dtype: torch.dtype | None = None,
    up_first: bool = False,
) -> torch.Tensor:
    """Apply supported input activation functions in FP32 and cast to ``dtype`` if given."""
    if activation is None:
        return value if dtype is None else value.to(dtype)
    if activation == "gelu_tanh":
        result = F.gelu(value.float(), approximate="tanh")
    elif activation == "swiglu":
        first, second = value.float().chunk(2, dim=-1)
        up, gate = (first, second) if up_first else (second, first)
        result = up * F.silu(gate)
    else:
        raise ValueError(f"unsupported activation: {activation}")
    return result if dtype is None else result.to(dtype)


def dynamic_quantize_rows(value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize final-dimension rows symmetrically to signed INT8."""
    scale = (value.float().abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-30)
    qdata = (value.float() / scale).round().clamp(-128, 127).to(torch.int8)
    return qdata, scale


def nvfp4_scale_shape(rows: int, features: int) -> torch.Size:
    """Return swizzled NVFP4 block-scale shape matching ``PiperNVFP4Tensor``."""
    return torch.Size((((rows + 127) // 128) * 32, ((features + 63) // 64) * 16))


def per_tensor_amax_to_scale(amax: torch.Tensor) -> torch.Tensor:
    """Convert an absolute-maximum tensor to an NVFP4 per-tensor scale."""
    return amax.to(torch.float32) / (448.0 * 6.0)


def prepare_nvfp4_input(*args, **kwargs):
    """Register and call ``torch.ops.piper_kernels.nvfp4_prepare_input``."""
    ensure_nvfp4_linear_ops()
    return torch.ops.piper_kernels.nvfp4_prepare_input(*args, **kwargs)


def nvfp4_linear_prepared(*args):
    """Register and call ``torch.ops.piper_kernels.nvfp4_linear_prepared``."""
    ensure_nvfp4_linear_ops()
    return torch.ops.piper_kernels.nvfp4_linear_prepared(*args)
