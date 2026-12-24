"""AMD RDNA4 V2 autotuning stages for ``cache``."""

from __future__ import annotations

from piper_kernels.cache._slot_cache._amd import backend as amd_backend
from piper_kernels.cache._slot_cache._amd import tuning as amd_tuning

from ._harness import register_shared_stages

EWMA, S3_FIFO, TRANSFER = register_shared_stages(
    backends=("hip",),
    tuning=amd_tuning,
    make_backend=amd_backend.make_backend,
    vendor_label="AMD RDNA4",
)

__all__ = ["EWMA", "S3_FIFO", "TRANSFER"]
