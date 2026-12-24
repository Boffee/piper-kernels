"""NVIDIA SM8x/SM12x V2 autotuning stages for ``cache``."""

from __future__ import annotations

from piper_kernels.cache._slot_cache._nvidia import backend as nv_backend
from piper_kernels.cache._slot_cache._nvidia import tuning as nv_tuning

from ._harness import register_shared_stages

EWMA, S3_FIFO, TRANSFER = register_shared_stages(
    backends=("cuda",),
    tuning=nv_tuning,
    make_backend=nv_backend.make_backend,
    vendor_label="NVIDIA",
)

__all__ = ["EWMA", "S3_FIFO", "TRANSFER"]
