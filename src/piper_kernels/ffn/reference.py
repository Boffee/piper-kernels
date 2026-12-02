"""Pure-PyTorch reference FFN and residual arithmetic (Triton-free)."""

from __future__ import annotations

import torch
from torch.nn import functional as F  # noqa: N812

from piper_kernels._input_activations import InputActivation


def dense_ffn_slice(
    input_slice: torch.Tensor,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    gate_up_bias: torch.Tensor | None,
    down_bias: torch.Tensor | None,
    activation_fn: InputActivation,
    up_first: bool,
) -> torch.Tensor:
    """Compute one dense FFN slice using FP32 activation math with full autograd support."""
    projected = F.linear(input_slice, gate_up_weight, gate_up_bias)
    if activation_fn == "gelu_tanh":
        activated = F.gelu(projected.float(), approximate="tanh").to(projected.dtype)
    else:
        first, second = projected.float().chunk(2, dim=-1)
        gate, up = (second, first) if up_first else (first, second)
        activated = (F.silu(gate) * up).to(projected.dtype)
    return F.linear(activated, down_weight, down_bias)


def apply_residual(
    projection: torch.Tensor,
    *,
    residual: torch.Tensor | None,
    residual_gate: torch.Tensor | None,
    residual_gate_indices: torch.Tensor | None,
    python_indexing: bool,
    out: torch.Tensor | None,
) -> torch.Tensor:
    """Apply optional gated/indexed FP32 residual addition and optional copy into ``out``."""
    if residual is None:
        if out is None:
            return projection
        out.copy_(projection)
        return out
    if residual_gate is None:
        result = (residual.float() + projection.float()).to(projection.dtype)
    elif residual_gate_indices is not None:
        indices = (
            torch.where(
                residual_gate_indices < 0,
                residual_gate_indices + residual_gate.shape[0],
                residual_gate_indices,
            )
            if python_indexing
            else residual_gate_indices
        )
        selected = residual_gate.index_select(0, indices).reshape(projection.shape)
        result = (residual.float() + selected.float() * projection.float()).to(projection.dtype)
    else:
        result = (residual.float() + residual_gate.float() * projection.float()).to(
            projection.dtype
        )
    if out is None:
        return result
    out.copy_(result)
    return out


__all__ = ["apply_residual", "dense_ffn_slice"]
