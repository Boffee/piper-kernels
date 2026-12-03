"""Inference compute operators (linear, FFN, MoE, Conv3D, norms, and recurrent ops)."""

from __future__ import annotations

from ._conv3d._ops import SpatialPaddingMode, conv3d
from ._ffn._ops import ffn
from ._linear._ops import (
    LinearProjectionSpec,
    PreparedInput,
    PreparedInputFormat,
    linear_prepared,
    linear_projections,
    prepare_input,
)
from ._moe._functional import MoEActivation, MoEWeightFormat, MoEWeights, moe_ffn
from ._recurrent._gdn_ops import gated_delta_net, softplus_decay_gates
from ._recurrent._ops import ConvActivation, NormGateType, causal_conv1d, rms_norm

__all__ = [
    "ConvActivation",
    "LinearProjectionSpec",
    "MoEActivation",
    "MoEWeightFormat",
    "MoEWeights",
    "NormGateType",
    "PreparedInput",
    "PreparedInputFormat",
    "SpatialPaddingMode",
    "causal_conv1d",
    "conv3d",
    "ffn",
    "gated_delta_net",
    "linear_prepared",
    "linear_projections",
    "moe_ffn",
    "prepare_input",
    "rms_norm",
    "softplus_decay_gates",
]
