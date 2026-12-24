"""NVIDIA SM8x/SM12x V2 autotuning stages for vocabulary sampling and verification."""

from __future__ import annotations

from piper_kernels.ops._sampling._nvidia import backend as nv_backend
from piper_kernels.ops._sampling._nvidia import tuning as nv_tuning

from ._harness import register_shared_stages

STATS, COMPACT, REDUCE, FALLBACK = register_shared_stages(
    backends=("cuda",),
    tuning=nv_tuning,
    make_backend=nv_backend.make_backend,
    vendor_label="NVIDIA",
)

__all__ = ["COMPACT", "FALLBACK", "REDUCE", "STATS"]
