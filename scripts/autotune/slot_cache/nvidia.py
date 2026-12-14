"""NVIDIA Model C autotuning stages for ``SlotCache``."""

from __future__ import annotations

from piper_kernels.cache._slot_cache._nvidia import backend as nv_backend
from piper_kernels.cache._slot_cache._nvidia import tuning as nv_tuning

from ..engine import VendorPlugin
from ._harness import build_pdl_harness, register_shared_stages

_NV = VendorPlugin(("cuda",), nv_tuning, nv_tuning.resolve_arch_tuning, nv_backend.make_backend)

EWMA, S3_FIFO, TRANSFER, WAVES = register_shared_stages(_NV, vendor_label="NVIDIA")

USE_PDL = _NV.register_pdl_stage(
    stage_id="slot_cache.use_pdl",
    description=(
        "Tune NVIDIA Programmatic Dependent Launch (PDL) overlap between directory planners "
        "and UVA byte-slab transfer kernels."
    ),
    enable_reason="PDL planner -> transfer launch overlap",
    prepare=_NV.prepare_field("use_pdl", build_pdl_harness),
)

__all__ = ["EWMA", "S3_FIFO", "TRANSFER", "USE_PDL", "WAVES"]
