"""NVIDIA Model C autotuning stages for ``SlotCache``."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.cache._slot_cache._nvidia import backend as nv_backend
from piper_kernels.cache._slot_cache._nvidia import tuning as nv_tuning
from piper_kernels.cache._slot_cache.contracts import SlotCacheBackend

from ..engine import FixedCandidate, Guard, StageDefinition, register_stage
from ._harness import build_pdl_harness, make_stage_prepare, register_shared_stages


def _bind_nv(target: AcceleratorTarget) -> Callable[[str, object], SlotCacheBackend]:
    prod = nv_tuning.resolve_arch_tuning(target)
    if prod is None:
        raise ValueError(f"Unsupported NVIDIA target {target}")
    return lambda field, cfg: nv_backend.make_backend(replace(prod, **{field: cfg}))


EWMA, S3_FIFO, TRANSFER, WAVES = register_shared_stages(
    backends=("cuda",),
    vendor_label="NVIDIA",
    tuning=nv_tuning,
    bind_target=_bind_nv,
)

USE_PDL = register_stage(
    StageDefinition[str, bool](
        stage_id="slot_cache.use_pdl",
        backends=("cuda",),
        description=(
            "Tune NVIDIA Programmatic Dependent Launch (PDL) overlap between directory planners "
            "and UVA byte-slab transfer kernels."
        ),
        tuning=nv_tuning,
        patch_field="use_pdl",
        shapes=("use_pdl",),
        space=(
            FixedCandidate(False, reason="standard launch (PDL disabled)"),
            FixedCandidate(
                True,
                reason="PDL planner -> transfer launch overlap",
                when=Guard("requires hardware PDL support", lambda t, _s: t.supports_pdl),
            ),
        ),
        spill_key=lambda _s, on: on,
        prod_cfg=lambda arch, _s: arch.use_pdl,
        build_patch=lambda rep: rep.results[0].winner,
        candidate_patch=lambda _s, on: on,
        prepare=make_stage_prepare(
            field="use_pdl",
            bind_target=_bind_nv,
            build_harness=lambda dev, tgt, be: build_pdl_harness(dev, tgt, make_be=be),
        ),
        coarse_anchor_only=False,
    )
)

__all__ = ["EWMA", "S3_FIFO", "TRANSFER", "USE_PDL", "WAVES"]
