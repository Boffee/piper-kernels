"""AMD RDNA4 V2 autotune stages for Unified K64 Piper Attention."""

from __future__ import annotations

from dataclasses import replace

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._tuning import (
    TileConfig,
    TraitTable,
    TraitValue,
    WarpTileConfig,
    WaveSchedule,
    WaveTile,
)
from piper_kernels.attention._piper._amd import backend as amd_backend
from piper_kernels.attention._piper._amd import tuning as amd_tuning

from .._v2 import register_trait_stage, register_wave_schedule_stage
from ..engine import StageHarness, resolve_prod_tuning
from ._harness import (
    AttentionWorkloadSpec,
    build_attention_trait_harness,
    build_minmax_wave_harness,
)


def _amd_attention_workloads(head_dim: int) -> tuple[AttentionWorkloadSpec, ...]:
    return (
        AttentionWorkloadSpec(
            batch=1, heads=8, kv_heads=4, seq=16384, head_dim=head_dim, keep_ratio=0.25
        ),
        AttentionWorkloadSpec(
            batch=1, heads=8, kv_heads=4, seq=32768, head_dim=head_dim, keep_ratio=0.25
        ),
        AttentionWorkloadSpec(
            batch=1, heads=8, kv_heads=4, seq=16384, head_dim=head_dim, keep_ratio=1.0
        ),
        AttentionWorkloadSpec(
            batch=1,
            heads=8,
            kv_heads=4,
            seq=16384,
            head_dim=head_dim,
            keep_ratio=1.0,
            window_mode="causal",
            return_lse=True,
        ),
    )


def _prepare_amd_minmax(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[tuple[int, int], TileConfig]:
    prod = resolve_prod_tuning(amd_tuning.resolve_arch_tuning, target)

    def _make_be(cfg: TileConfig) -> amd_backend.AmdBackend:
        return amd_backend.make_backend(
            replace(prod, minmax_score=WaveSchedule(tiles=(WaveTile(config=cfg),)))
        )

    return build_minmax_wave_harness(dev, target, make_be=_make_be, seed_base=160)


def _prepare_amd_attention(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[tuple[TraitValue, ...], WarpTileConfig]:
    prod = resolve_prod_tuning(amd_tuning.resolve_arch_tuning, target)

    def _make_be(head_dim: int, cfg: WarpTileConfig) -> amd_backend.AmdBackend:
        entries = {**prod.attention.entries, (head_dim,): cfg}
        return amd_backend.make_backend(
            replace(prod, attention=TraitTable(traits=("head_dim",), entries=entries))
        )

    return build_attention_trait_harness(
        dev,
        target,
        base_backend=amd_backend.BACKEND,
        workloads_for_head_dim=_amd_attention_workloads,
        make_be=_make_be,
        seed_base=260,
    )


MINMAX_SCORE = register_wave_schedule_stage(
    stage_id="piper_attention.minmax_score",
    backends=("hip",),
    description=(
        "Tune AMD RDNA4 FP32 min/max routing-score WaveSchedule[TileConfig] "
        "with wave_cost calibration."
    ),
    tuning=amd_tuning,
    stage_field="minmax_score",
    prepare=_prepare_amd_minmax,
    use_cuda_graph=False,
)

ATTENTION = register_trait_stage(
    stage_id="piper_attention.attention",
    backends=("hip",),
    description=(
        "Tune AMD RDNA4 pinned-VOPD Gluon unified Piper attention TraitTable[WarpTileConfig] "
        "across WGP/CU mode and paired-K128 scheduling."
    ),
    tuning=amd_tuning,
    stage_field="attention",
    prepare=_prepare_amd_attention,
    use_cuda_graph=False,
)

__all__ = ["ATTENTION", "MINMAX_SCORE"]
