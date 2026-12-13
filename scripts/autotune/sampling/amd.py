"""AMD RDNA4 Model C autotuning stages for vocabulary sampling and speculative verification."""

from __future__ import annotations

from dataclasses import asdict, replace
from functools import cache

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops._sampling._amd import backend as amd_backend
from piper_kernels.ops._sampling._amd import tuning as amd_tuning
from piper_kernels.ops._sampling._tuning import FallbackConfig, PipelineConfig

from ..engine import CandidateFamily, Refine, StageDefinition, StageHarness, register_stage
from ._harness import FALLBACK_SPACE, build_fallback_harness, build_pipeline_harness


def _prepare_amd_pipeline(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[str, PipelineConfig]:
    prod = amd_tuning.resolve_arch_tuning(target)
    if prod is None:
        raise ValueError(f"Unsupported AMD target {target}")
    make_be = cache(lambda cfg: amd_backend.make_backend(replace(prod, pipeline=cfg)))
    return build_pipeline_harness(dev, target, make_be=make_be)


def _prepare_amd_fallback(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[str, FallbackConfig]:
    prod = amd_tuning.resolve_arch_tuning(target)
    if prod is None:
        raise ValueError(f"Unsupported AMD target {target}")
    make_be = cache(lambda cfg: amd_backend.make_backend(replace(prod, fallback=cfg)))
    return build_fallback_harness(dev, target, make_be=make_be)


PIPELINE = register_stage(
    StageDefinition[str, PipelineConfig](
        stage_id="sampling.pipeline",
        backends=("hip",),
        description=(
            "Tune AMD RDNA4 sampling pipeline (block_v, ctas_per_sm, stage1/compact/reduce warps) "
            "across greedy, stochastic top-k/top-p, and speculative verify workloads."
        ),
        tuning=amd_tuning,
        patch_field="pipeline",
        shapes=("pipeline",),
        space=(
            CandidateFamily(
                PipelineConfig,
                axes={
                    "block_v": (1024, 2048, 4096),
                    "ctas_per_sm": (4, 8, 12),
                    "stage1_warps": (4, 8),
                    "compact_warps": Refine((4, 8), coarse=4),
                    "reduce_warps": Refine((4, 8), coarse=4),
                },
            ),
        ),
        spill_key=lambda _s, c: (c.block_v, c.stage1_warps, c.compact_warps, c.reduce_warps),
        prod_cfg=lambda arch, _s: arch.pipeline,
        build_patch=lambda rep: asdict(rep.results[0].winner),
        candidate_patch=lambda _s, cfg: asdict(cfg),
        prepare=_prepare_amd_pipeline,
        coarse_anchor_only=False,
    )
)

FALLBACK = register_stage(
    StageDefinition[str, FallbackConfig](
        stage_id="sampling.fallback",
        backends=("hip",),
        description=(
            "Tune AMD RDNA4 exact radix/CDF fallback (block_v, warps) on flat-tie workloads "
            "exercising sample_stage5 and verify_stage4b/5b fallback kernels."
        ),
        tuning=amd_tuning,
        patch_field="fallback",
        shapes=("fallback",),
        space=FALLBACK_SPACE,
        spill_key=lambda _s, c: c,
        prod_cfg=lambda arch, _s: arch.fallback,
        build_patch=lambda rep: asdict(rep.results[0].winner),
        candidate_patch=lambda _s, cfg: asdict(cfg),
        prepare=_prepare_amd_fallback,
        coarse_anchor_only=False,
    )
)

__all__ = ["FALLBACK", "PIPELINE"]
