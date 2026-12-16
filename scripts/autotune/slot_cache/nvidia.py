"""NVIDIA Model C autotuning stages for ``cache``."""

from __future__ import annotations

from piper_kernels.cache._slot_cache._nvidia import backend as nv_backend
from piper_kernels.cache._slot_cache._nvidia import tuning as nv_tuning

from ..engine import VendorPlugin
from ._harness import build_pdl_harness, register_shared_stages

_NV = VendorPlugin(("cuda",), nv_tuning, nv_tuning.resolve_arch_tuning, nv_backend.make_backend)

EWMA, S3_FIFO, TRANSFER = register_shared_stages(_NV, vendor_label="NVIDIA")

USE_PDL = _NV.register_pdl_stage(
    stage_id="slot_cache.use_pdl",
    description=(
        "Tune NVIDIA Programmatic Dependent Launch (PDL) overlap between S3-FIFO planners "
        "and UVA byte-slab transfer kernels, plus EWMA wave-plan -> wave-map chains."
    ),
    enable_reason="PDL planner -> transfer and wave-plan -> wave-map launch overlap",
    prepare=_NV.prepare_field("use_pdl", build_pdl_harness),
    use_cuda_graph=False,
)

__all__ = ["EWMA", "S3_FIFO", "TRANSFER", "USE_PDL"]
