"""Reusable recurrent and sequence operators (causal conv1d, Gated DeltaNet, RMSNorm, gates)."""

from __future__ import annotations

from ._gdn_ops import gated_delta_net, softplus_decay_gates
from ._ops import (
    ConvActivation,
    NormGateType,
    ResidualScaleMode,
    causal_conv1d,
    hc_gate_mix,
    rms_norm,
)

__all__ = [
    "ConvActivation",
    "NormGateType",
    "ResidualScaleMode",
    "causal_conv1d",
    "gated_delta_net",
    "hc_gate_mix",
    "rms_norm",
    "softplus_decay_gates",
]
