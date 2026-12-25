"""NVIDIA SM8x/SM12x V2 autotuning stages for Hyper-Connections."""

from __future__ import annotations

from piper_kernels.ops._hyper_connections._nvidia import backend as nv_backend
from piper_kernels.ops._hyper_connections._nvidia import tuning as nv_tuning
from piper_kernels.ops._hyper_connections._nvidia.kernels import (
    hc_down_int8_m1_nvidia_kernel,
    hc_up_mix_int8_m1_nvidia_kernel,
)

from ._harness import register_shared_stages

(
    M1_DOWN,
    M1_UP,
    TC_DOWN,
    TC_UP,
    TC_MAX_ROWS,
    INT8_M1_DOWN,
    INT8_M1_UP,
    INT8_TC_DOWN,
    INT8_TC_UP,
    INT8_TC_MAX_ROWS,
    MHC_PROJ,
) = register_shared_stages(
    backends=("cuda",),
    tuning=nv_tuning,
    make_backend=nv_backend.make_backend,
    vendor_label="NVIDIA",
    int8_m1_down_kernel=hc_down_int8_m1_nvidia_kernel,
    int8_m1_up_kernel=hc_up_mix_int8_m1_nvidia_kernel,
)

__all__ = [
    "INT8_M1_DOWN",
    "INT8_M1_UP",
    "INT8_TC_DOWN",
    "INT8_TC_MAX_ROWS",
    "INT8_TC_UP",
    "M1_DOWN",
    "M1_UP",
    "MHC_PROJ",
    "TC_DOWN",
    "TC_MAX_ROWS",
    "TC_UP",
]
