"""Triton-free portable PyTorch reference for generalized single-stream RMSNorm."""

from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext

import torch
from torch.nn import functional as F  # noqa: N812

from .validation import NormGateType


def _autocast_disabled(device: torch.device) -> AbstractContextManager[object]:
    if torch.amp.is_autocast_available(device.type):
        return torch.amp.autocast(device_type=device.type, enabled=False)
    return nullcontext()


def rms_norm_reference(
    x: torch.Tensor,
    weight: torch.Tensor | None = None,
    *,
    gate: torch.Tensor | None = None,
    gate_type: NormGateType = "silu",
    norm_before_gate: bool = True,
    eps: float = 1e-6,
    weight_offset: float = 0.0,
    residual: torch.Tensor | None = None,
) -> torch.Tensor:
    """Portable FP32-accumulated reference for plain, grouped, gated, and residual-add RMSNorm."""
    with _autocast_disabled(x.device):
        if x.numel() == 0:
            out = x.new_zeros(x.shape, dtype=torch.float32)
            if x.requires_grad:
                out = out + (x.to(torch.float32) * 0.0).sum()
            if weight is not None:
                out = out + weight.to(torch.float32) * 0.0
            if gate is not None:
                out = out + gate.to(torch.float32) * 0.0
            return out.to(x.dtype)

        if residual is not None:
            updated = (residual.to(torch.float32) + x.to(torch.float32)).to(residual.dtype)
            residual.copy_(updated)
            x_f32 = updated.to(torch.float32)
        else:
            x_f32 = x.to(torch.float32)
        gate_act: torch.Tensor | None = None
        if gate is not None:
            gate_f32 = gate.to(torch.float32)
            gate_act = F.silu(gate_f32) if gate_type == "silu" else torch.sigmoid(gate_f32)
            if not norm_before_gate:
                x_f32 = x_f32 * gate_act
        inv_rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + eps)
        out = x_f32 * inv_rms
        if weight is not None:
            scale = weight.to(torch.float32)
            # Avoid branching on SymFloat under torch.compile(dynamic=True).
            if torch.compiler.is_compiling() or weight_offset != 0.0:
                scale = scale + weight_offset
            out = out * scale
        if gate_act is not None and norm_before_gate:
            out = out * gate_act
        return out.to(x.dtype)


__all__ = [
    "NormGateType",
    "rms_norm_reference",
]
