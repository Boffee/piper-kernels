"""Shared portable reference and oracle helpers for tests."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import TypeVar

import torch
from torch.nn import functional as F  # noqa: N812
from torch.profiler import ProfilerActivity, profile
from torch.utils._python_dispatch import TorchDispatchMode

_T = TypeVar("_T")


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
    input_softcap: float | None = None,
) -> torch.Tensor:
    """Apply supported input activation functions in FP32 and cast to ``dtype`` if given."""
    if activation is None:
        return value if dtype is None else value.to(dtype)
    if activation in ("gelu", "gelu_tanh", "relu2"):
        x = value.float()
        if input_softcap is not None:
            x = input_softcap * torch.tanh(x / input_softcap)
        if activation == "gelu":
            result = F.gelu(x, approximate="none")
        elif activation == "gelu_tanh":
            result = F.gelu(x, approximate="tanh")
        else:
            r = F.relu(x)
            result = r * r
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


def make_rope(
    seq_len: int,
    rotary_dim: int,
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build contiguous ``(cos, sin)`` RoPE tables of shape ``(seq_len, rotary_dim)``."""
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)[:, None]
    inv = torch.linspace(0.01, 0.25, rotary_dim // 2, device=device, dtype=torch.float32)[None, :]
    angles = pos * inv
    cos = torch.cat((angles.cos(), angles.cos()), dim=-1).to(dtype).contiguous()
    sin = torch.cat((angles.sin(), angles.sin()), dim=-1).to(dtype).contiguous()
    return cos, sin


def standard_dtype_tolerance(dtype: torch.dtype) -> tuple[float, float]:
    """Return ``(rtol, atol)`` tolerances for standard BF16/FP16/FP32 kernel parity tests."""
    if dtype is torch.bfloat16:
        return 1e-2, 1e-2
    if dtype is torch.float16:
        return 2e-3, 2e-3
    return 1e-5, 1e-5


class InputCastCounter(TorchDispatchMode):
    """Count floating-point dtype conversions of a tracked dense input tensor."""

    def __init__(self, target: torch.Tensor) -> None:
        super().__init__()
        self._target_id = id(target)
        self.count = 0

    def __torch_dispatch__(
        self,
        func: Callable[..., _T],
        types: tuple[type, ...],
        args: tuple[object, ...] = (),
        kwargs: dict[str, object] | None = None,
    ) -> _T:
        if (
            func in (torch.ops.aten._to_copy.default, torch.ops.aten.to.dtype)
            and args
            and id(args[0]) == self._target_id
        ):
            self.count += 1
        return func(*args, **(kwargs or {}))


def profile_allocations(fn: Callable[[], torch.Tensor]) -> tuple[torch.Tensor, int, int]:
    """Return ``(result, max_single_alloc_bytes, total_alloc_bytes)`` across CPU and device."""
    with (
        torch.inference_mode(),
        profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof,
    ):
        result = fn()
    events = prof.events()
    max_alloc = max(
        (max(event.self_cpu_memory_usage, event.self_device_memory_usage) for event in events),
        default=0,
    )
    total_alloc = sum(
        max(0, event.self_cpu_memory_usage) + max(0, event.self_device_memory_usage)
        for event in events
    )
    return result, int(max_alloc), int(total_alloc)
