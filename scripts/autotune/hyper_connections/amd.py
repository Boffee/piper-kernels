"""AMD RDNA4 HIP V2 autotuning stages for Hyper-Connections."""

from __future__ import annotations

from piper_kernels.ops._hyper_connections._amd import backend as amd_backend
from piper_kernels.ops._hyper_connections._amd import tuning as amd_tuning
from piper_kernels.ops._hyper_connections._amd.kernels import (
    hc_down_int8_m1_amd_kernel,
    hc_up_mix_int8_m1_amd_kernel,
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
    backends=("hip",),
    tuning=amd_tuning,
    make_backend=amd_backend.make_backend,
    vendor_label="AMD RDNA4",
    int8_m1_down_kernel=hc_down_int8_m1_amd_kernel,
    int8_m1_up_kernel=hc_up_mix_int8_m1_amd_kernel,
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
