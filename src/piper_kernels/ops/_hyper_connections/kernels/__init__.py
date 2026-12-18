"""Pure-Triton shared kernels for Hyper-Connections and multi-stream residual ops."""

from __future__ import annotations

from .hc_prepare import (
    hc_down_m1_kernel,
    hc_down_tc_kernel,
    hc_up_mix_m1_kernel,
    hc_up_mix_packed_tc_kernel,
)
from .hc_prepare_int8 import (
    hc_down_int8_tc_kernel,
    hc_prep_int8_streams_kernel,
    hc_reduce_rot_quant_kernel,
    hc_up_mix_int8_tc_kernel,
)
from .hc_prologue import hc_prologue_kernel
from .mhc import (
    hc_gate_mix_kernel,
    mhc_rms_proj_kernel,
    mhc_sinkhorn_kernel,
)
from .stream import (
    stream_combine_kernel,
    stream_combine_norm_kernel,
    stream_step_kernel,
    stream_step_norm_kernel,
)

__all__ = [
    "hc_down_int8_tc_kernel",
    "hc_down_m1_kernel",
    "hc_down_tc_kernel",
    "hc_gate_mix_kernel",
    "hc_prep_int8_streams_kernel",
    "hc_prologue_kernel",
    "hc_reduce_rot_quant_kernel",
    "hc_up_mix_int8_tc_kernel",
    "hc_up_mix_m1_kernel",
    "hc_up_mix_packed_tc_kernel",
    "mhc_rms_proj_kernel",
    "mhc_sinkhorn_kernel",
    "stream_combine_kernel",
    "stream_combine_norm_kernel",
    "stream_step_kernel",
    "stream_step_norm_kernel",
]
