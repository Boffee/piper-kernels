"""AMD RDNA4 Model C autotuning stages for vocabulary sampling and speculative verification."""

from __future__ import annotations

from piper_kernels.ops._sampling._amd import backend as amd_backend
from piper_kernels.ops._sampling._amd import tuning as amd_tuning

from ..engine import VendorPlugin
from ._harness import register_shared_stages

_AMD = VendorPlugin(("hip",), amd_tuning, amd_tuning.resolve_arch_tuning, amd_backend.make_backend)

PIPELINE, FALLBACK = register_shared_stages(_AMD, vendor_label="AMD RDNA4", ctas_per_sm=(4, 8, 12))

__all__ = ["FALLBACK", "PIPELINE"]
