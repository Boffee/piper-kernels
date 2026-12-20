"""Triton-free portable PyTorch reference for generalized single-stream RMSNorm."""

from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext

import torch
from torch.nn import functional as F  # noqa: N812

from .validation import Norm, NormGateType


def _autocast_disabled(device: torch.device) -> AbstractContextManager[object]:
    if torch.amp.is_autocast_available(device.type):
        return torch.amp.autocast(device_type=device.type, enabled=False)
    return nullcontext()


def _apply_rms_norm_f32(x_f32: torch.Tensor, norm: Norm) -> torch.Tensor:
    """Apply ungated FP32 RMSNorm from a validated ``Norm.rms`` config."""
    inv_rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + norm._eps_value)
    out = x_f32 * inv_rms
    weight = norm._weight
    if weight is not None:
        scale = weight.to(device=x_f32.device, dtype=torch.float32)
        offset = norm._weight_offset_value
        # Avoid branching on SymFloat under torch.compile(dynamic=True).
        if torch.compiler.is_compiling() or isinstance(offset, torch.SymFloat) or offset != 0.0:
            scale = scale + offset
        out = out * scale
    return out


def _empty_rms_norm_output(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    gate: torch.Tensor | None,
) -> torch.Tensor:
    out = x.new_zeros(x.shape, dtype=torch.float32)
    if x.requires_grad:
        out = out + (x.to(torch.float32) * 0.0).sum()
    if weight is not None:
        out = out + weight.to(torch.float32) * 0.0
    if gate is not None:
        out = out + gate.to(torch.float32) * 0.0
    return out.to(x.dtype)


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
    input_norm: Norm | None = None,
    has_rms_norm: bool = True,
) -> torch.Tensor:
    """Portable FP32-accumulated reference for plain, grouped, gated, and sandwich-norm RMSNorm."""
    with _autocast_disabled(x.device):
        if x.numel() == 0:
            return _empty_rms_norm_output(
                x, weight if has_rms_norm else None, gate if has_rms_norm else None
            )

        x_f32 = x.to(torch.float32)
        if input_norm is not None:
            x_f32 = _apply_rms_norm_f32(x_f32, input_norm)
        if residual is not None:
            updated = (residual.to(torch.float32) + x_f32).to(residual.dtype)
            residual.copy_(updated)
            if not has_rms_norm:
                return updated
            x_f32 = updated.to(torch.float32)
        elif not has_rms_norm:
            return x_f32.to(x.dtype)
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
