"""AMD RDNA4 Model C autotuning stages for sparse ConvRot INT8 Q/K/V projections."""

from __future__ import annotations

from dataclasses import replace
from functools import cache

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._kernels.sparse_piper.layout import ValueFormat
from piper_kernels.attention._projected.convrot.int8_sparse_piper._amd import (
    backend as amd_backend,
)
from piper_kernels.attention._projected.convrot.int8_sparse_piper._amd import (
    tuning as amd_tuning,
)
from piper_kernels.attention._projected.convrot.int8_sparse_piper._amd.kernels import (
    int8_sparse_piper_project_key_amd_kernel,
    int8_sparse_piper_project_query_amd_kernel,
    int8_sparse_piper_project_value_amd_kernel,
)
from piper_kernels.attention._projected.convrot.int8_sparse_piper.contracts import (
    ProjectionOperation,
)
from piper_kernels.attention._projected.convrot.int8_sparse_piper.kernels import (
    int8_sparse_piper_project_key_kernel,
    int8_sparse_piper_project_query_kernel,
    int8_sparse_piper_project_value_kernel,
)

from ..engine import (
    CandidateFamily,
    Guard,
    Refine,
    StageDefinition,
    StageHarness,
    StageReport,
    register_stage,
)
from ._harness import SparseProjectionShape, build_projection_harness

_AMD_SHAPES: tuple[SparseProjectionShape, ...] = (
    (64, True),
    (64, False),
    (128, True),
    (128, False),
)

_TRITON_KERNELS: dict[ProjectionOperation, object] = {
    "query": int8_sparse_piper_project_query_kernel,
    "key": int8_sparse_piper_project_key_kernel,
    "value": int8_sparse_piper_project_value_kernel,
}
_GLUON_KERNELS: dict[ProjectionOperation, object] = {
    "query": int8_sparse_piper_project_query_amd_kernel,
    "key": int8_sparse_piper_project_key_amd_kernel,
    "value": int8_sparse_piper_project_value_amd_kernel,
}


def _stage_tuning(
    arch: amd_tuning.AmdArchTuning,
    operation: ProjectionOperation,
) -> amd_tuning.AmdProjectionTuning:
    if operation == "query":
        return arch.query
    if operation == "key":
        return arch.key
    return arch.value


def _amd_candidate_rule(
    shape: SparseProjectionShape,
    cfg: amd_tuning.AmdProjectionConfig,
) -> amd_tuning.AmdProjectionRule:
    head_dim, gluon_eligible = shape
    return amd_tuning.AmdProjectionRule(head_dim=head_dim, gluon_eligible=gluon_eligible, cfg=cfg)


def _build_amd_rules(
    rep: StageReport[SparseProjectionShape, amd_tuning.AmdProjectionConfig],
) -> tuple[amd_tuning.AmdProjectionRule, ...]:
    by_shape = {r.shape: r.winner for r in rep.results}
    rules: list[amd_tuning.AmdProjectionRule] = []
    for head_dim in (64, 128):
        w_gluon = by_shape[(head_dim, True)]
        w_fallback = by_shape[(head_dim, False)]
        if w_gluon != w_fallback:
            rules.append(
                amd_tuning.AmdProjectionRule(head_dim=head_dim, gluon_eligible=True, cfg=w_gluon)
            )
        rules.append(amd_tuning.AmdProjectionRule(head_dim=head_dim, cfg=w_fallback))
    return tuple(rules)


def _amd_space(
    operation: ProjectionOperation,
) -> tuple[CandidateFamily[amd_tuning.AmdProjectionConfig], ...]:
    triton_block_m: int | tuple[int, ...] = 64 if operation == "query" else (64, 128)
    gluon_coarse_waves: str | None = "6,8" if operation == "key" else None
    return (
        CandidateFamily(
            amd_tuning.AmdProjectionConfig,
            name=f"AmdProjectionConfig[gluon_{operation}]",
            when=Guard("AMD RDNA4 Gluon eligible projection", lambda _t, s: s[1]),
            axes={
                "kernel": "gluon",
                "block_m": 128,
                "block_k": 64,
                "num_warps": 8,
                "num_stages": 2,
                "group_m": 8,
                "lds_only_fences": (True, False),
                "waves_per_eu": Refine((None, "4,8", "6,8"), coarse=gluon_coarse_waves),
            },
            derive={"heads_per_program": lambda _t, s, _f: 128 // s[0]},
        ),
        CandidateFamily(
            amd_tuning.AmdProjectionConfig,
            name=f"AmdProjectionConfig[triton_{operation}]",
            axes={
                "kernel": "triton",
                "block_m": triton_block_m,
                "block_k": (64, 128),
                "heads_per_program": (1, 2),
                "num_warps": (4, 8),
                "num_stages": Refine((1, 2, 3), coarse=2),
                "group_m": (0, 8),
                "lds_only_fences": (True, False),
                "waves_per_eu": None,
            },
        ),
    )


def _prepare_amd_stage(
    operation: ProjectionOperation,
    dev: torch.device,
    target: AcceleratorTarget,
    *,
    seed_base: int,
) -> StageHarness[SparseProjectionShape, amd_tuning.AmdProjectionConfig]:
    prod = amd_tuning.resolve_arch_tuning(target)
    if prod is None:
        raise ValueError(f"Unsupported AMD target {target}")
    base_stage = _stage_tuning(prod, operation)

    def _make_be(
        cfg: amd_tuning.AmdProjectionConfig,
    ) -> amd_backend.AmdSparseProjectionBackend:
        if cfg.kernel == "triton":
            rules = (
                amd_tuning.AmdProjectionRule(head_dim=64, cfg=cfg),
                amd_tuning.AmdProjectionRule(head_dim=128, cfg=cfg),
            )
        else:
            d = 128 // cfg.heads_per_program
            rules = (
                amd_tuning.AmdProjectionRule(head_dim=d, gluon_eligible=True, cfg=cfg),
                *base_stage.rules,
            )
        patched = replace(prod, **{operation: amd_tuning.AmdProjectionTuning(rules=rules)})
        return amd_backend.make_backend(patched)

    return build_projection_harness(
        dev,
        target,
        operation=operation,
        value_format=ValueFormat.AMD_WMMA,
        triton_kernel=_TRITON_KERNELS[operation],
        gluon_kernel=_GLUON_KERNELS[operation],
        uses_gluon=lambda cfg: cfg.kernel == "gluon",
        make_be=cache(_make_be),
        seed_base=seed_base,
    )


def _register_amd_stage(
    operation: ProjectionOperation,
    *,
    seed_base: int,
) -> StageDefinition[SparseProjectionShape, amd_tuning.AmdProjectionConfig]:
    return register_stage(
        StageDefinition[SparseProjectionShape, amd_tuning.AmdProjectionConfig](
            stage_id=f"convrot_int8_sparse_piper.{operation}",
            backends=("hip",),
            description=(
                f"Tune AMD RDNA4 ConvRot INT8 sparse-Piper {operation} projection "
                "between Gluon wave32 and Triton fallback schedules."
            ),
            tuning=amd_tuning,
            rules_field=operation,
            shapes=_AMD_SHAPES,
            space=_amd_space(operation),
            spill_key=lambda s, c: (s[0], c),
            prod_cfg=lambda arch, s, _op=operation: amd_tuning.match_projection_rule(
                _stage_tuning(arch, _op),
                head_dim=s[0],
                gluon_eligible=s[1],
            ),
            build_rules=_build_amd_rules,
            candidate_rule=_amd_candidate_rule,
            prepare=lambda dev, target, _op=operation, _seed=seed_base: _prepare_amd_stage(
                _op, dev, target, seed_base=_seed
            ),
            coarse_anchor_only=False,
        )
    )


QUERY = _register_amd_stage("query", seed_base=2100)
KEY = _register_amd_stage("key", seed_base=2200)
VALUE = _register_amd_stage("value", seed_base=2300)

__all__ = ["KEY", "QUERY", "VALUE"]
