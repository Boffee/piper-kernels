"""Pure-PyTorch reference FFN and residual arithmetic (Triton-free)."""

from __future__ import annotations

import torch
from torch.nn import functional as F  # noqa: N812

from piper_kernels._input_activations import ActivationSpec, apply_activation_spec
from piper_kernels._residual import apply_optional_residual as apply_residual


def dense_ffn_slice(
    input_slice: torch.Tensor,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    gate_up_bias: torch.Tensor | None,
    down_bias: torch.Tensor | None,
    activation: ActivationSpec,
) -> torch.Tensor:
    """Compute one dense FFN slice using FP32 activation math with full autograd support."""
    projected = F.linear(input_slice, gate_up_weight, gate_up_bias)
    activated = apply_activation_spec(projected, activation).to(projected.dtype)
    return F.linear(activated, down_weight, down_bias)


__all__ = ["apply_residual", "dense_ffn_slice"]
