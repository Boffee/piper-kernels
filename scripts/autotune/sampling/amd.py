"""AMD RDNA4 V2 autotuning stages for vocabulary sampling and verification."""

from __future__ import annotations

from piper_kernels.ops._sampling._amd import backend as amd_backend
from piper_kernels.ops._sampling._amd import tuning as amd_tuning

from ._harness import register_shared_stages

STATS, COMPACT, REDUCE, FALLBACK = register_shared_stages(
    backends=("hip",),
    tuning=amd_tuning,
    make_backend=amd_backend.make_backend,
    vendor_label="AMD RDNA4",
)

__all__ = ["COMPACT", "FALLBACK", "REDUCE", "STATS"]
