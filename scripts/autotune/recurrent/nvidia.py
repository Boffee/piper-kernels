"""NVIDIA SM8x/SM12x V2 autotuning stages for recurrent ops."""

from __future__ import annotations

from piper_kernels.ops._recurrent._nvidia import backend as nv_backend
from piper_kernels.ops._recurrent._nvidia import tuning as nv_tuning

from ._harness import register_shared_stages

(
    CONV1D_STEP,
    CONV1D_PREFILL,
    GDN_RECURRENT,
    SPLIT_V_NORM_MAX_SEQ_LEN,
    GDN_CHUNK_WY,
    GDN_CHUNK_SCAN,
    GDN_CHUNK_OUTPUT,
) = register_shared_stages(
    backends=("cuda",),
    tuning=nv_tuning,
    make_backend=nv_backend.make_backend,
    vendor_label="NVIDIA",
)

__all__ = [
    "CONV1D_PREFILL",
    "CONV1D_STEP",
    "GDN_CHUNK_OUTPUT",
    "GDN_CHUNK_SCAN",
    "GDN_CHUNK_WY",
    "GDN_RECURRENT",
    "SPLIT_V_NORM_MAX_SEQ_LEN",
]
