"""AMD RDNA4 Model C autotuning stages for Unified K64 Piper Attention."""

from __future__ import annotations

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._piper._amd import backend as amd_backend
from piper_kernels.attention._piper._amd import tuning as amd_tuning
from piper_kernels.attention._piper._tuning import MinmaxScoreConfig

from ..engine import (
    CandidateFamily,
    Guard,
    StageDefinition,
    StageHarness,
    StageReport,
    VendorPlugin,
    register_stage,
)
from ._harness import (
    AttentionWorkloadSpec,
    build_attention_harness,
    register_minmax_score_stage,
)

_AMD = VendorPlugin(
    backends=("hip",),
    tuning=amd_tuning,
    resolve=amd_tuning.resolve_arch_tuning,
    make_backend=amd_backend.make_backend,
)

_AMD_MINMAX_SHAPES: tuple[int, ...] = (16, 64, 127, 128, 256)
_AMD_ATTENTION_SHAPES: tuple[int, ...] = (64, 128, 256)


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


def _amd_attention_override_rules(
    cfg: amd_tuning.AmdAttentionConfig,
) -> tuple[amd_tuning.AmdAttentionRule, ...]:
    d256_cfg = (
        amd_tuning.AmdAttentionConfig(wgp_mode=cfg.wgp_mode, paired_k128=False)
        if cfg.paired_k128
        else cfg
    )
    return (
        amd_tuning.AmdAttentionRule(d=64, cfg=cfg),
        amd_tuning.AmdAttentionRule(d=128, cfg=cfg),
        amd_tuning.AmdAttentionRule(d=256, cfg=d256_cfg),
    )


def _build_amd_attention_rules(
    rep: StageReport[int, amd_tuning.AmdAttentionConfig],
) -> tuple[amd_tuning.AmdAttentionRule, ...]:
    return tuple(amd_tuning.AmdAttentionRule(d=r.shape, cfg=r.winner) for r in rep.results)


def _prepare_amd_attention(
    dev: torch.device,
    target: AcceleratorTarget,
) -> StageHarness[int, amd_tuning.AmdAttentionConfig]:
    make_be = _AMD.rules_backend(target, "attention", _amd_attention_override_rules)
    return build_attention_harness(
        dev,
        target,
        base_backend=amd_backend.BACKEND,
        workloads_for_shape=_amd_attention_workloads,
        make_be=make_be,
        seed_base=260,
    )


MINMAX_SCORE = register_minmax_score_stage(
    _AMD,
    description=(
        "Tune AMD RDNA4 FP32 min/max routing-score tile geometry and LDS-only fence "
        "policy across query-block regimes."
    ),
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
    seed_base=160,
)

ATTENTION = register_stage(
    StageDefinition[int, amd_tuning.AmdAttentionConfig](
        stage_id="piper_attention.attention",
        backends=_AMD.backends,
        description=(
            "Tune AMD RDNA4 pinned-VOPD Gluon unified Piper attention workgroup mode "
            "(WGP vs CU) and paired-K128 scheduling across sparse and dense workloads."
        ),
        tuning=_AMD.tuning,
        rules_field="attention",
        shapes=_AMD_ATTENTION_SHAPES,
        space=(
            CandidateFamily(
                amd_tuning.AmdAttentionConfig,
                name="AmdAttentionConfig[d64_d128]",
                when=Guard("D64/D128 RDNA4 Piper attention", lambda _t, d: d in (64, 128)),
                axes={
                    "wgp_mode": (True, False),
                    "paired_k128": (False, True),
                },
            ),
            CandidateFamily(
                amd_tuning.AmdAttentionConfig,
                name="AmdAttentionConfig[d256]",
                when=Guard("D256 RDNA4 Piper attention", lambda _t, d: d == 256),
                axes={
                    "wgp_mode": (True, False),
                    "paired_k128": False,
                },
            ),
        ),
        spill_key=lambda d, c: (d, c),
        prod_cfg=lambda arch, d: amd_tuning.match_attention_rule(arch.attention, head_dim=d),
        build_rules=_build_amd_attention_rules,
        candidate_rule=lambda head_dim, cfg: amd_tuning.AmdAttentionRule(d=head_dim, cfg=cfg),
        prepare=_prepare_amd_attention,
        coarse_anchor_only=False,
    )
)

__all__ = ["ATTENTION", "MINMAX_SCORE"]
