"""Triton-free portable PyTorch reference for generalized RMSNorm."""

from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext
from typing import Literal

import torch
from torch.nn import functional as F  # noqa: N812

from .validation import Norm, NormGateType

type ResidualScaleMode = Literal["identity", "hc_sigmoid"]


def _autocast_disabled(device: torch.device) -> AbstractContextManager[object]:
    if torch.amp.is_autocast_available(device.type):
        return torch.amp.autocast(device_type=device.type, enabled=False)
    return nullcontext()


def apply_residual_combine_reference(
    x: torch.Tensor,
    residual: torch.Tensor,
    *,
    residual_scale: torch.Tensor | None,
    residual_scale_mode: ResidualScaleMode,
    residual_aux: torch.Tensor | None,
    residual_aux_gate: torch.Tensor | None,
) -> torch.Tensor:
    """In-place FP32-accumulated residual combine returning the rounded stream tensor as FP32."""
    delta_f32 = x.to(torch.float32)
    if residual_aux is not None:
        aux_f32 = residual_aux.to(torch.float32)
        if residual_aux_gate is not None:
            ag_f32 = residual_aux_gate.to(torch.float32)
            if ag_f32.ndim == x.ndim - 1:
                ag_f32 = ag_f32.unsqueeze(-1)
            aux_f32 = torch.sigmoid(ag_f32) * aux_f32
        delta_f32 = delta_f32 + aux_f32
    if residual_scale is not None:
        scale_f32 = residual_scale.to(torch.float32)
        if residual_scale_mode == "hc_sigmoid":
            scale_f32 = 2.0 * torch.sigmoid(scale_f32 / residual.shape[-2])
        delta_f32 = delta_f32.unsqueeze(-2) * scale_f32.unsqueeze(-1)
    updated = (residual.to(torch.float32) + delta_f32).to(residual.dtype)
    residual.copy_(updated)
    return updated.to(torch.float32)


def rms_norm_reference(  # noqa: PLR0913
    x: torch.Tensor,
    weight: torch.Tensor | None = None,
    *,
    gate: torch.Tensor | None = None,
    gate_type: NormGateType = "silu",
    norm_before_gate: bool = True,
    eps: float = 1e-6,
    weight_offset: float = 0.0,
    residual: torch.Tensor | None = None,
    residual_scale: torch.Tensor | None = None,
    residual_scale_mode: ResidualScaleMode = "identity",
    residual_aux: torch.Tensor | None = None,
    residual_aux_gate: torch.Tensor | None = None,
) -> torch.Tensor:
    """Portable FP32-accumulated reference for plain, grouped, gated, and residual-add RMSNorm."""
    out_shape = residual.shape if residual is not None else x.shape
    with _autocast_disabled(x.device):
        if x.numel() == 0 or (residual is not None and residual.numel() == 0):
            out = x.new_zeros(out_shape, dtype=torch.float32)
            if x.requires_grad:
                out = out + (x.to(torch.float32) * 0.0).sum()
            if weight is not None:
                out = out + weight.to(torch.float32) * 0.0
            if gate is not None:
                out = out + gate.to(torch.float32) * 0.0
            return out.to(x.dtype)

        if residual is not None:
            x_f32 = apply_residual_combine_reference(
                x,
                residual,
                residual_scale=residual_scale,
                residual_scale_mode=residual_scale_mode,
                residual_aux=residual_aux,
                residual_aux_gate=residual_aux_gate,
            )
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


def apply_rms_norm_reference(
    x: torch.Tensor,
    norm: Norm,
    *,
    residual: torch.Tensor | None = None,
    residual_scale: torch.Tensor | None = None,
    residual_scale_mode: ResidualScaleMode = "identity",
    residual_aux: torch.Tensor | None = None,
    residual_aux_gate: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply :func:`rms_norm_reference` from a validated :class:`Norm` specification."""
    return rms_norm_reference(
        x,
        norm._weight,
        gate=norm._gate,
        gate_type=norm._gate_type,
        norm_before_gate=norm._norm_before_gate,
        eps=norm._eps_value,
        weight_offset=norm._weight_offset_value,
        residual=residual,
        residual_scale=residual_scale,
        residual_scale_mode=residual_scale_mode,
        residual_aux=residual_aux,
        residual_aux_gate=residual_aux_gate,
    )


__all__ = [
    "NormGateType",
    "ResidualScaleMode",
    "apply_residual_combine_reference",
    "apply_rms_norm_reference",
    "rms_norm_reference",
]
