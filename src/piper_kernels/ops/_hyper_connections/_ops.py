"""Boundary validation and dispatch for Hyper-Connections stream operators."""

from __future__ import annotations

import torch
from torch._guards import detect_fake_mode

from piper_kernels._triton import runtime
from piper_kernels._validation import require_strided as _require_strided

from . import triton as hc_triton
from .reference import hc_gate_mix_reference

_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _validate_hc_gate_mix(gate: torch.Tensor, x: torch.Tensor) -> None:
    _require_strided(x, name="x", allow_neg_conj=True)
    _require_strided(gate, name="gate", allow_neg_conj=True)
    if x.ndim < 2:
        raise ValueError(
            f"x must have shape [..., num_groups, hidden_dim] with ndim >= 2, got {tuple(x.shape)}"
        )
    if x.dtype not in _SUPPORTED_DTYPES:
        raise ValueError(f"x dtype must be float16, bfloat16, or float32, got {x.dtype}")
    num_groups, hidden_dim = x.shape[-2], x.shape[-1]
    if isinstance(num_groups, torch.SymInt):
        torch._check(num_groups >= 1, lambda: "hc_gate_mix requires num_groups >= 1")
    elif num_groups < 1:
        raise ValueError(f"hc_gate_mix requires num_groups >= 1, got {num_groups}")
    if gate.device != x.device:
        raise ValueError(f"gate must be on {x.device}, got {gate.device}")
    if gate.dtype not in (x.dtype, torch.float32):
        raise ValueError(f"gate dtype must match x ({x.dtype}) or float32, got {gate.dtype}")
    flat_shape = (*x.shape[:-2], num_groups * hidden_dim)
    if tuple(gate.shape) not in (tuple(x.shape), flat_shape):
        raise ValueError(
            f"gate shape {tuple(gate.shape)} must match x shape {tuple(x.shape)} "
            f"or flattened shape {flat_shape}"
        )


def hc_gate_mix(gate: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Compute FP32-accumulated ``(sigmoid(gate) * x).mean(dim=-2)`` over Hyper-Connection streams.

    Args:
        gate: Gate logits of shape ``[..., num_groups, hidden_dim]`` or flattened
            ``[..., num_groups * hidden_dim]`` on ``x.device`` with dtype matching ``x``
            or ``float32``.
        x: Stream activations (typically grouped-normed hidden states) of shape
            ``[..., num_groups, hidden_dim]`` in ``float16``, ``bfloat16``, or ``float32``
            with ``num_groups >= 1``.

    Returns:
        Mixed activations of shape ``[..., hidden_dim]`` in ``x.dtype``. Runs a single
        fused Triton kernel on supported GPUs (eager, CUDA Graph, and ``torch.compile``),
        with GPU PyTorch fallback for autograd and non-Triton layouts.
    """
    _validate_hc_gate_mix(gate, x)
    if x.device.type not in ("cuda", "meta"):
        raise ValueError(f"hc_gate_mix requires a supported CUDA or ROCm GPU, got {x.device}")
    out_shape = (*x.shape[:-2], x.shape[-1])
    needs_grad = torch.is_grad_enabled() and (x.requires_grad or gate.requires_grad)
    if (x.device.type == "meta" or x.numel() == 0) and not needs_grad:
        return torch.empty(out_shape, dtype=x.dtype, device=x.device)
    is_compiling = torch.compiler.is_compiling()
    is_standalone_fake = (not is_compiling) and (detect_fake_mode((gate, x)) is not None)
    if (
        x.device.type == "cuda"
        and not is_compiling
        and not is_standalone_fake
        and not needs_grad
        and not runtime.supports_device(x.device)
    ):
        raise ValueError(f"hc_gate_mix requires a supported CUDA or ROCm GPU, got {x.device}")
    hidden_dim = x.shape[-1]
    triton_ok = (
        (x.device.type == "cuda")
        and (not needs_grad)
        and (not is_standalone_fake)
        and (not isinstance(hidden_dim, torch.SymInt))
        and (x.stride(-1) == 1)
        and (gate.stride(-1) == 1)
    )
    if triton_ok and not is_compiling:
        triton_ok = not (x.is_neg() or x.is_conj() or gate.is_neg() or gate.is_conj())
    if triton_ok:
        if is_compiling:
            x = torch.resolve_neg(torch.resolve_conj(x))
            gate = torch.resolve_neg(torch.resolve_conj(gate))
        if hc_triton.can_launch_hc_gate_mix(gate, x):
            return hc_triton.hc_gate_mix_triton(gate, x)
    return hc_gate_mix_reference(gate, x)


__all__ = [
    "hc_gate_mix",
]
