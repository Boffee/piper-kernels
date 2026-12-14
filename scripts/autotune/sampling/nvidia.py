"""NVIDIA Model C autotuning stages for vocabulary sampling and speculative verification."""

from __future__ import annotations

from piper_kernels.ops._sampling._nvidia import backend as nv_backend
from piper_kernels.ops._sampling._nvidia import tuning as nv_tuning

from ..engine import VendorPlugin
from ._harness import register_shared_stages

_NV = VendorPlugin(("cuda",), nv_tuning, nv_tuning.resolve_arch_tuning, nv_backend.make_backend)

PIPELINE, FALLBACK = register_shared_stages(_NV, vendor_label="NVIDIA", ctas_per_sm=(1, 2, 4))

__all__ = ["FALLBACK", "PIPELINE"]
