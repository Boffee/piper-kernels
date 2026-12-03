"""Reusable PyTorch inference operators, quantized weights, and GPU collectives."""

from __future__ import annotations

from . import attention, collectives, ops, weights
from .attention import (
    SparsePiperAttention,
    piper_attention,
    piper_attention_decode,
    projected_attention,
    sparse_piper_coarse_residual,
)
from .ops import (
    causal_conv1d,
    conv3d,
    ffn,
    gated_delta_net,
    linear_prepared,
    linear_projections,
    moe_ffn,
    prepare_input,
    rms_norm,
    softplus_decay_gates,
)

__all__ = [
    "SparsePiperAttention",
    "attention",
    "causal_conv1d",
    "collectives",
    "conv3d",
    "ffn",
    "gated_delta_net",
    "linear_prepared",
    "linear_projections",
    "moe_ffn",
    "ops",
    "piper_attention",
    "piper_attention_decode",
    "prepare_input",
    "projected_attention",
    "rms_norm",
    "softplus_decay_gates",
    "sparse_piper_coarse_residual",
    "weights",
]
