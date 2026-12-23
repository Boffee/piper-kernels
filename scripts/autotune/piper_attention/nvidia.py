"""NVIDIA SM8x and SM12x V2 autotune stages for Unified K64 Piper Attention."""

from __future__ import annotations

from dataclasses import replace

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._tuning import (
    BlockConfig,
    TileConfig,
    TraitTable,
    TraitValue,
    WarpTileConfig,
    WaveSchedule,
    WaveTile,
)
from piper_kernels.attention._piper._nvidia import backend as nv_backend
from piper_kernels.attention._piper._nvidia import tuning as nv_tuning

from .._v2 import register_trait_stage, register_wave_schedule_stage
from ..engine import StageHarness, resolve_prod_tuning
from ._harness import (
    AttentionWorkloadSpec,
    build_attention_trait_harness,
    build_minmax_wave_harness,
    build_prep_trait_harness,
)


def _attention_workloads(head_dim: int) -> tuple[AttentionWorkloadSpec, ...]:
    return (
        AttentionWorkloadSpec(
            batch=1, heads=8, kv_heads=4, seq=16384, head_dim=head_dim, keep_ratio=0.25
        ),
        AttentionWorkloadSpec(
            batch=1,
            heads=8,
            kv_heads=4,
            seq=65536,
            head_dim=head_dim,
            keep_ratio=0.25,
            dense_query_suffix_blocks=2,
        ),
        AttentionWorkloadSpec(
            batch=1, heads=8, kv_heads=4, seq=65536, head_dim=head_dim, keep_ratio=1.0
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


def _prepare_nv_minmax(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[tuple[int, int], TileConfig]:
    prod = resolve_prod_tuning(nv_tuning.resolve_arch_tuning, target)

    def _make_be(cfg: TileConfig) -> nv_backend.NvidiaBackend:
        return nv_backend.make_backend(
            replace(prod, minmax_score=WaveSchedule(tiles=(WaveTile(config=cfg),)))
        )

    return build_minmax_wave_harness(dev, target, make_be=_make_be, seed_base=110)


def _prepare_nv_attention(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[tuple[TraitValue, ...], WarpTileConfig]:
    prod = resolve_prod_tuning(nv_tuning.resolve_arch_tuning, target)

    def _make_be(head_dim: int, cfg: WarpTileConfig) -> nv_backend.NvidiaBackend:
        entries = {**prod.attention.entries, (head_dim,): cfg}
        return nv_backend.make_backend(
            replace(prod, attention=TraitTable(traits=("head_dim",), entries=entries))
        )

    return build_attention_trait_harness(
        dev,
        target,
        base_backend=nv_backend.BACKEND,
        workloads_for_head_dim=_attention_workloads,
        make_be=_make_be,
        seed_base=210,
    )


def _prepare_nv_prep(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[tuple[TraitValue, ...], BlockConfig]:
    prod = resolve_prod_tuning(nv_tuning.resolve_arch_tuning, target)

    def _make_be(head_dim: int, cfg: BlockConfig) -> nv_backend.NvidiaBackend:
        entries = {**prod.prep.entries, (head_dim,): cfg}
        return nv_backend.make_backend(
            replace(prod, prep=TraitTable(traits=("head_dim",), entries=entries))
        )

    return build_prep_trait_harness(dev, target, make_be=_make_be, seed_base=310)


MINMAX_SCORE = register_wave_schedule_stage(
    stage_id="piper_attention.minmax_score",
    backends=("cuda",),
    description=(
        "Tune NVIDIA SM8x/SM12x FP32 min/max routing-score WaveSchedule[TileConfig] "
        "with wave_cost calibration."
    ),
    tuning=nv_tuning,
    stage_field="minmax_score",
    prepare=_prepare_nv_minmax,
)

ATTENTION = register_trait_stage(
    stage_id="piper_attention.attention",
    backends=("cuda",),
    description=(
        "Tune NVIDIA Unified K64/K128 direct-MMA cp.async Gluon Piper attention "
        "TraitTable[WarpTileConfig] across D=64/128/256."
    ),
    tuning=nv_tuning,
    stage_field="attention",
    prepare=_prepare_nv_attention,
    use_cuda_graph=False,
)

PREP = register_trait_stage(
    stage_id="piper_attention.prep",
    backends=("cuda",),
    description=(
        "Tune NVIDIA fused Q/K summary preparation TraitTable[BlockConfig] warps across "
        "D=64/128/256."
    ),
    tuning=nv_tuning,
    stage_field="prep",
    prepare=_prepare_nv_prep,
    use_cuda_graph=False,
)

__all__ = ["ATTENTION", "MINMAX_SCORE", "PREP"]
