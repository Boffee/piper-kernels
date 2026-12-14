"""AMD RDNA4 Model C autotuning stages for ``SlotCache``."""

from __future__ import annotations

from piper_kernels.cache._slot_cache._amd import backend as amd_backend
from piper_kernels.cache._slot_cache._amd import tuning as amd_tuning

from ..engine import VendorPlugin
from ._harness import register_shared_stages

_AMD = VendorPlugin(("hip",), amd_tuning, amd_tuning.resolve_arch_tuning, amd_backend.make_backend)

EWMA, S3_FIFO, TRANSFER, WAVES = register_shared_stages(_AMD, vendor_label="AMD RDNA4")

__all__ = ["EWMA", "S3_FIFO", "TRANSFER", "WAVES"]
