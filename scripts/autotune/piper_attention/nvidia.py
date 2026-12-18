"""NVIDIA SM8x and SM12x Model C autotuning stages for Unified K64 Piper Attention."""

from __future__ import annotations

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._piper._nvidia import backend as nv_backend
from piper_kernels.attention._piper._nvidia import tuning as nv_tuning
from piper_kernels.attention._piper._tuning import MinmaxScoreConfig

from ..engine import (
    CandidateFamily,
    FixedCandidate,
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
    build_prep_harness,
    register_minmax_score_stage,
)

_NV = VendorPlugin(
    backends=("cuda",),
    tuning=nv_tuning,
    resolve=nv_tuning.resolve_arch_tuning,
    make_backend=nv_backend.make_backend,
)

_NV_MINMAX_SHAPES: tuple[int, ...] = (16, 64, 128, 256, 1024)
_NV_ATTENTION_SHAPES: tuple[int, ...] = (64, 128, 256)

_NV_PREP_WORKLOADS: tuple[AttentionWorkloadSpec, ...] = (
    AttentionWorkloadSpec(batch=1, heads=4, kv_heads=2, seq=512, head_dim=64, keep_ratio=0.5),
    AttentionWorkloadSpec(batch=1, heads=4, kv_heads=2, seq=1024, head_dim=64, keep_ratio=0.5),
    AttentionWorkloadSpec(batch=1, heads=4, kv_heads=2, seq=1024, head_dim=64, keep_ratio=1.0),
    AttentionWorkloadSpec(batch=1, heads=4, kv_heads=2, seq=2048, head_dim=64, keep_ratio=0.5),
    AttentionWorkloadSpec(batch=1, heads=4, kv_heads=2, seq=256, head_dim=128, keep_ratio=0.5),
    AttentionWorkloadSpec(batch=1, heads=4, kv_heads=2, seq=512, head_dim=128, keep_ratio=0.5),
    AttentionWorkloadSpec(batch=1, heads=4, kv_heads=2, seq=1024, head_dim=128, keep_ratio=0.5),
    AttentionWorkloadSpec(batch=1, heads=4, kv_heads=2, seq=256, head_dim=256, keep_ratio=0.5),
    AttentionWorkloadSpec(batch=1, heads=4, kv_heads=2, seq=512, head_dim=256, keep_ratio=0.5),
    AttentionWorkloadSpec(batch=1, heads=4, kv_heads=2, seq=1024, head_dim=256, keep_ratio=0.5),
)

_NV_PREP_SPARSE_PROBES: tuple[AttentionWorkloadSpec, ...] = (
    _NV_PREP_WORKLOADS[3],  # D64 seq=2048 sparse
    _NV_PREP_WORKLOADS[6],  # D128 seq=1024 sparse
    _NV_PREP_WORKLOADS[9],  # D256 seq=1024 sparse
)

_NV_PREP_ATTENTION_PROBES: tuple[AttentionWorkloadSpec, ...] = (
    _NV_PREP_WORKLOADS[0],  # D64 sparse
    _NV_PREP_WORKLOADS[2],  # D64 full-keep
)


def _attention_workloads(head_dim: int) -> tuple[AttentionWorkloadSpec, ...]:
    return (
        AttentionWorkloadSpec(
            batch=1,
            heads=8,
            kv_heads=4,
            seq=16384,
            head_dim=head_dim,
            keep_ratio=0.25,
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
            batch=1,
            heads=8,
            kv_heads=4,
            seq=65536,
            head_dim=head_dim,
            keep_ratio=1.0,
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


def _build_nv_attention_rules(
    rep: StageReport[int, nv_tuning.NvidiaAttentionConfig],
) -> tuple[nv_tuning.NvidiaAttentionRule, ...]:
    return tuple(nv_tuning.NvidiaAttentionRule(d=r.shape, cfg=r.winner) for r in rep.results)


def _nv_attention_override_rules(
    cfg: nv_tuning.NvidiaAttentionConfig,
) -> tuple[nv_tuning.NvidiaAttentionRule, ...]:
    d256_cfg = (
        nv_tuning.NvidiaAttentionConfig(paired_k128=False, max_registers=cfg.max_registers)
        if cfg.paired_k128
        else cfg
    )
    return (
        nv_tuning.NvidiaAttentionRule(d=64, cfg=cfg),
        nv_tuning.NvidiaAttentionRule(d=128, cfg=cfg),
        nv_tuning.NvidiaAttentionRule(d=256, cfg=d256_cfg),
    )


def _prepare_nv_attention(
    dev: torch.device,
    target: AcceleratorTarget,
) -> StageHarness[int, nv_tuning.NvidiaAttentionConfig]:
    make_be = _NV.rules_backend(target, "attention", _nv_attention_override_rules)
    return build_attention_harness(
        dev,
        target,
        base_backend=nv_backend.BACKEND,
        workloads_for_shape=_attention_workloads,
        make_be=make_be,
        seed_base=210,
    )


def _nv_prep_spill_workloads(
    cfg: nv_tuning.NvidiaPrepConfig,
) -> tuple[AttentionWorkloadSpec, ...]:
    fused_specs = tuple(
        spec
        for spec in _NV_PREP_SPARSE_PROBES
        if nv_tuning.match_use_fused_prep(
            cfg,
            head_dim=spec.head_dim,
            sequence_length=spec.seq,
        )
    )
    return (*_NV_PREP_ATTENTION_PROBES, *fused_specs)


MINMAX_SCORE = register_minmax_score_stage(
    _NV,
    description=(
        "Tune NVIDIA FP32 min/max routing-score tiles vs. PyTorch fallback across "
        "query-block regimes on SM8x and SM12x."
    ),
    shapes=_NV_MINMAX_SHAPES,
    space=(
        FixedCandidate(None, reason="PyTorch minmax score fallback"),
        CandidateFamily(
            MinmaxScoreConfig,
            name="MinmaxScoreConfig[cuda]",
            axes={
                "block_m": (32, 64, 128),
                "block_n": (32, 64),
                "block_k": (16, 32),
                "lds_only_fences": False,
            },
        ),
    ),
    seed_base=110,
    allow_none=True,
)

ATTENTION = register_stage(
    StageDefinition[int, nv_tuning.NvidiaAttentionConfig](
        stage_id="piper_attention.attention",
        backends=_NV.backends,
        description=(
            "Tune NVIDIA Unified K64/K128 direct-MMA cp.async Gluon Piper attention "
            "paired-K128 scheduling and register caps across sparse and dense causal+LSE "
            "workloads (D=64/128/256)."
        ),
        tuning=_NV.tuning,
        rules_field="attention",
        shapes=_NV_ATTENTION_SHAPES,
        space=(
            CandidateFamily(
                nv_tuning.NvidiaAttentionConfig,
                name="NvidiaAttentionConfig[d64]",
                when=Guard("D64 direct-MMA Piper attention", lambda _t, d: d == 64),
                axes={
                    "paired_k128": (False, True),
                    "max_registers": (None, 128, 168),
                },
            ),
            CandidateFamily(
                nv_tuning.NvidiaAttentionConfig,
                name="NvidiaAttentionConfig[d128]",
                when=Guard("D128 direct-MMA Piper attention", lambda _t, d: d == 128),
                axes={
                    "paired_k128": (False, True),
                    "max_registers": (None, 192, 248),
                },
            ),
            CandidateFamily(
                nv_tuning.NvidiaAttentionConfig,
                name="NvidiaAttentionConfig[d256]",
                when=Guard("D256 direct-MMA Piper attention", lambda _t, d: d == 256),
                axes={
                    "paired_k128": False,
                    "max_registers": None,
                },
            ),
        ),
        spill_key=lambda d, c: (d, c),
        prod_cfg=lambda arch, d: nv_tuning.match_attention_rule(arch.attention, head_dim=d),
        build_rules=_build_nv_attention_rules,
        candidate_rule=lambda head_dim, cfg: nv_tuning.NvidiaAttentionRule(d=head_dim, cfg=cfg),
        prepare=_prepare_nv_attention,
        coarse_anchor_only=False,
    )
)

PREP = _NV.register_field_stage(
    stage_id="piper_attention.prep",
    description="Tune NVIDIA fused Q/K summary sequence crossovers across D=64/128/256.",
    patch_field="prep",
    space=(
        CandidateFamily(
            nv_tuning.NvidiaPrepConfig,
            name="NvidiaPrepConfig[unified_k64]",
            axes={
                "fused_prep_min_seq_d64": (0, 1024, 2048),
                "fused_prep_min_seq_d128": (0, 512, 1024),
                "fused_prep_min_seq_d256": (0, 512, 1024),
            },
        ),
    ),
    spill_key=lambda _s, c: (
        c.fused_prep_min_seq_d64 <= 2048,
        c.fused_prep_min_seq_d128 <= 2048,
        c.fused_prep_min_seq_d256 <= 2048,
    ),
    prepare=_NV.prepare_field(
        "prep",
        lambda dev, target, make_be: build_prep_harness(
            dev,
            target,
            workloads=_NV_PREP_WORKLOADS,
            spill_workloads=_nv_prep_spill_workloads,
            make_be=make_be,
            seed_base=310,
        ),
    ),
)

__all__ = ["ATTENTION", "MINMAX_SCORE", "PREP"]
