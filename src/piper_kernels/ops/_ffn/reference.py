"""Pure-PyTorch reference FFN and residual arithmetic (Triton-free)."""

from __future__ import annotations

import torch
from torch.nn import functional as F  # noqa: N812

from piper_kernels._input_activations import InputActivation
from piper_kernels._residual import apply_optional_residual as apply_residual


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


__all__ = ["apply_residual", "dense_ffn_slice"]
