"""AMD RDNA4 Model C autotuning stages for Sparse Piper Attention."""

from __future__ import annotations

from dataclasses import replace
from functools import cache

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._sparse_piper._amd import backend as amd_backend
from piper_kernels.attention._sparse_piper._amd import tuning as amd_tuning
from piper_kernels.attention._sparse_piper._amd.kernels import sparse_piper_attention_amd_kernel
from piper_kernels.attention._sparse_piper._tuning import (
    MinmaxScoreConfig,
    MinmaxScoreRule,
    MinmaxScoreTuning,
)
from piper_kernels.attention._sparse_piper.kernels import sparse_piper_minmax_scores_kernel

from ..engine import (
    CandidateFamily,
    Refine,
    StageDefinition,
    StageHarness,
    StageReport,
    collapse_runs,
    register_stage,
)
from ._harness import (
    AttentionWorkloadSpec,
    build_attention_harness,
    build_minmax_score_harness,
)

_AMD_MINMAX_SHAPES: tuple[int, ...] = (16, 64, 127, 128, 256)
_AMD_ATTENTION_SHAPES: tuple[int, ...] = (64, 128)


def _amd_attention_workloads(head_dim: int) -> tuple[AttentionWorkloadSpec, ...]:
    return (
        AttentionWorkloadSpec(
            batch=1, heads=4, kv_heads=2, seq=512, head_dim=head_dim, keep_ratio=0.5
        ),
        AttentionWorkloadSpec(
            batch=1, heads=4, kv_heads=2, seq=2048, head_dim=head_dim, keep_ratio=0.25
        ),
    )


def _amd_minmax_prod_cfg(
    arch: amd_tuning.AmdArchTuning,
    q_blocks: int,
) -> MinmaxScoreConfig:
    cfg = amd_tuning.match_minmax_score_config(arch.minmax_score, query_blocks=q_blocks)
    if cfg is None:
        raise ValueError(f"AMD minmax_score rule returned None for query_blocks={q_blocks}")
    return cfg


def _amd_minmax_candidate_rule(
    shape: int,
    cfg: MinmaxScoreConfig,
) -> MinmaxScoreRule:
    return MinmaxScoreRule(max_query_blocks=shape, cfg=cfg)


def _build_amd_minmax_rules(
    rep: StageReport[int, MinmaxScoreConfig],
) -> tuple[MinmaxScoreRule, ...]:
    runs = collapse_runs([(r.shape, r.winner) for r in rep.results])
    return tuple(MinmaxScoreRule(max_query_blocks=bound, cfg=cfg) for bound, cfg in runs)


def _amd_attention_candidate_rule(
    head_dim: int,
    cfg: amd_tuning.AmdAttentionConfig,
) -> amd_tuning.AmdAttentionRule:
    return amd_tuning.AmdAttentionRule(d=head_dim, cfg=cfg)


def _build_amd_attention_rules(
    rep: StageReport[int, amd_tuning.AmdAttentionConfig],
) -> tuple[amd_tuning.AmdAttentionRule, ...]:
    return tuple(amd_tuning.AmdAttentionRule(d=r.shape, cfg=r.winner) for r in rep.results)


def _prepare_amd_minmax(
    dev: torch.device,
    target: AcceleratorTarget,
) -> StageHarness[int, MinmaxScoreConfig]:
    prod = amd_tuning.resolve_arch_tuning(target)
    if prod is None:
        raise ValueError(f"Unsupported AMD target {target}")
    make_be = cache(
        lambda cfg: amd_backend.make_backend(
            replace(prod, minmax_score=MinmaxScoreTuning(rules=(MinmaxScoreRule(cfg=cfg),)))
        )
    )
    return build_minmax_score_harness(
        dev,
        target,
        kernel=sparse_piper_minmax_scores_kernel,
        make_be=make_be,
        seed_base=160,
    )


def _prepare_amd_attention(
    dev: torch.device,
    target: AcceleratorTarget,
) -> StageHarness[int, amd_tuning.AmdAttentionConfig]:
    prod = amd_tuning.resolve_arch_tuning(target)
    if prod is None:
        raise ValueError(f"Unsupported AMD target {target}")
    make_be = cache(
        lambda cfg: amd_backend.make_backend(
            replace(
                prod,
                attention=amd_tuning.AmdAttentionTuning(
                    rules=(
                        amd_tuning.AmdAttentionRule(d=64, cfg=cfg),
                        amd_tuning.AmdAttentionRule(d=128, cfg=cfg),
                    )
                ),
            )
        )
    )
    return build_attention_harness(
        dev,
        target,
        base_backend=amd_backend.BACKEND,
        workloads_for_shape=_amd_attention_workloads,
        kernel=sparse_piper_attention_amd_kernel,
        make_be=make_be,
        seed_base=260,
    )


MINMAX_SCORE = register_stage(
    StageDefinition[int, MinmaxScoreConfig](
        stage_id="sparse_piper.minmax_score",
        backends=("hip",),
        description=(
            "Tune AMD RDNA4 FP32 min/max routing-score tile geometry and LDS-only fence "
            "policy across query-block regimes."
        ),
        tuning=amd_tuning,
        rules_field="minmax_score",
        shapes=_AMD_MINMAX_SHAPES,
        space=(
            CandidateFamily(
                MinmaxScoreConfig,
                name="MinmaxScoreConfig[rdna4]",
                axes={
                    "block_m": (32, 64, 128),
                    "block_n": (32, 64),
                    "block_k": (16, 32),
                    "lds_only_fences": (True, False),
                },
            ),
        ),
        spill_key=lambda _s, c: c,
        prod_cfg=_amd_minmax_prod_cfg,
        build_rules=_build_amd_minmax_rules,
        candidate_rule=_amd_minmax_candidate_rule,
        prepare=_prepare_amd_minmax,
        coarse_anchor_only=False,
    )
)

ATTENTION = register_stage(
    StageDefinition[int, amd_tuning.AmdAttentionConfig](
        stage_id="sparse_piper.attention",
        backends=("hip",),
        description=(
            "Tune AMD RDNA4 wave32 Gluon sparse-attention pipelining, fence policy, and "
            "occupancy hints for D64 and D128."
        ),
        tuning=amd_tuning,
        rules_field="attention",
        shapes=_AMD_ATTENTION_SHAPES,
        space=(
            CandidateFamily(
                amd_tuning.AmdAttentionConfig,
                name="AmdAttentionConfig[rdna4]",
                axes={
                    "num_warps": 4,
                    "num_stages": (1, 2),
                    "unpinned_warp_pipeline": (True, False),
                    "lds_only_fences": (True, False),
                    "waves_per_eu": Refine((None, "4,8", "6,8"), coarse=None),
                },
            ),
        ),
        spill_key=lambda d, c: (d, c),
        prod_cfg=lambda arch, d: amd_tuning.match_attention_rule(arch.attention, head_dim=d),
        build_rules=_build_amd_attention_rules,
        candidate_rule=_amd_attention_candidate_rule,
        prepare=_prepare_amd_attention,
        coarse_anchor_only=False,
    )
)

__all__ = ["ATTENTION", "MINMAX_SCORE"]
