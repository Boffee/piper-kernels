"""Pure-PyTorch reference FFN, pre-norm, and residual arithmetic (Triton-free)."""

from __future__ import annotations

import torch
from torch.nn import functional as F  # noqa: N812

from piper_kernels._input_activations import Activation
from piper_kernels._norm.reference import apply_grouped_norm_reference as apply_ffn_norm_reference
from piper_kernels._residual import apply_optional_residual as apply_residual


def ffn_slice(
    input_slice: torch.Tensor,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    gate_up_bias: torch.Tensor | None,
    down_bias: torch.Tensor | None,
    activation: Activation,
) -> torch.Tensor:
    """Compute one unquantized FFN slice with FP32 (FP64 for float64) activation math."""
    projected = F.linear(input_slice, gate_up_weight, gate_up_bias)
    activated = activation(projected)
    return F.linear(activated, down_weight, down_bias)


__all__ = [
    "apply_ffn_norm_reference",
    "apply_residual",
    "ffn_slice",
]
