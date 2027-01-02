"""Inference compute operators (linear, FFN, MoE, Conv3D, norms, and recurrent ops)."""

from __future__ import annotations

from piper_kernels._input_activations import (
    Activation,
    PreparedActivation,
    PreparedActivationFormat,
)
from piper_kernels._norm import Norm, NormGateType, norm
from piper_kernels._triton.runtime import GraphWorkspace
from piper_kernels._validation import unfused_linear_inputs

from ._candidate_selector import candidate_selector
from ._conv3d import SpatialPaddingMode, conv3d
from ._dynamic_conv import grouped_dynamic_conv1d
from ._ffn import ffn
from ._hyper_connections import (
    ResidualScaleMode,
    SinkhornMode,
    hc_gate_mix,
    hc_prepare,
    mhc_prepare,
    stream_combine,
    stream_step,
)
from ._linear import (
    LinearProjectionSpec,
    linear,
    linear_projections,
    prepare_input,
)
from ._moe import moe_ffn
from ._moe_router import MoERouterScoring, moe_router
from ._projected_recurrent import projected_gated_delta_net
from ._recurrent import causal_conv1d, gated_delta_net, softplus_decay_gates
from ._sampling import speculative_verify, top_k_top_p_sample, vocab_topk

__all__ = [
    "Activation",
    "GraphWorkspace",
    "LinearProjectionSpec",
    "MoERouterScoring",
    "Norm",
    "NormGateType",
    "PreparedActivation",
    "PreparedActivationFormat",
    "ResidualScaleMode",
    "SinkhornMode",
    "SpatialPaddingMode",
    "candidate_selector",
    "causal_conv1d",
    "conv3d",
    "ffn",
    "gated_delta_net",
    "grouped_dynamic_conv1d",
    "hc_gate_mix",
    "hc_prepare",
    "linear",
    "linear_projections",
    "mhc_prepare",
    "moe_ffn",
    "moe_router",
    "norm",
    "prepare_input",
    "projected_gated_delta_net",
    "softplus_decay_gates",
    "speculative_verify",
    "stream_combine",
    "stream_step",
    "top_k_top_p_sample",
    "unfused_linear_inputs",
    "vocab_topk",
]
