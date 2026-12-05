"""Triton-free portable PyTorch references for Hyper-Connections stream operators.

Every reference accumulates in FP32 under disabled autocast and avoids host
readbacks so CPU execution, numerical verification, and compiler tracing share
one exact mathematical contract.
"""

from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext

import torch


def _autocast_disabled(device: torch.device) -> AbstractContextManager[object]:
    if torch.amp.is_autocast_available(device.type):
        return torch.amp.autocast(device_type=device.type, enabled=False)
    return nullcontext()


def hc_gate_mix_reference(
    gate: torch.Tensor,
    x: torch.Tensor,
) -> torch.Tensor:
    """Portable FP32-accumulated reference for ``(sigmoid(gate) * x).mean(dim=-2)``."""
    with _autocast_disabled(x.device):
        num_groups, hidden_dim = x.shape[-2], x.shape[-1]
        gate_view = (
            gate.unflatten(-1, (num_groups, hidden_dim)) if gate.ndim == x.ndim - 1 else gate
        )
        if x.numel() == 0:
            out = x.new_zeros((*x.shape[:-2], hidden_dim), dtype=torch.float32)
            if x.requires_grad:
                out = out + (x.to(torch.float32) * 0.0).sum()
            if gate.requires_grad:
                out = out + (gate_view.to(torch.float32) * 0.0).sum()
            return out.to(x.dtype)
        mixed = (torch.sigmoid(gate_view.to(torch.float32)) * x.to(torch.float32)).mean(dim=-2)
        return mixed.to(x.dtype)


__all__ = [
    "hc_gate_mix_reference",
]
