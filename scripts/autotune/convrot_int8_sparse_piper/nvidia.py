"""NVIDIA SM8x and SM12x Model C autotuning stages for sparse ConvRot INT8 Q/K/V projections."""

from __future__ import annotations

from dataclasses import replace
from functools import cache

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._kernels.sparse_piper.layout import ValueFormat
from piper_kernels.attention._projected.convrot.int8_sparse_piper._nvidia import (
    backend as nv_backend,
)
from piper_kernels.attention._projected.convrot.int8_sparse_piper._nvidia import (
    tuning as nv_tuning,
)
from piper_kernels.attention._projected.convrot.int8_sparse_piper._nvidia.kernels import (
    int8_sparse_piper_project_key_nvidia_kernel,
    int8_sparse_piper_project_query_nvidia_kernel,
    int8_sparse_piper_project_value_nvidia_kernel,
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

_NV_SHAPES: tuple[SparseProjectionShape, ...] = (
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
    "query": int8_sparse_piper_project_query_nvidia_kernel,
    "key": int8_sparse_piper_project_key_nvidia_kernel,
    "value": int8_sparse_piper_project_value_nvidia_kernel,
}


def _stage_tuning(
    arch: nv_tuning.NvidiaArchTuning,
    operation: ProjectionOperation,
) -> nv_tuning.NvidiaProjectionTuning:
    if operation == "query":
        return arch.query
    if operation == "key":
        return arch.key
    return arch.value


def _nv_candidate_rule(
    shape: SparseProjectionShape,
    cfg: nv_tuning.NvidiaProjectionConfig,
) -> nv_tuning.NvidiaProjectionRule:
    head_dim, gluon_eligible = shape
    return nv_tuning.NvidiaProjectionRule(head_dim=head_dim, gluon_eligible=gluon_eligible, cfg=cfg)


def _build_nv_rules(
    rep: StageReport[SparseProjectionShape, nv_tuning.NvidiaProjectionConfig],
) -> tuple[nv_tuning.NvidiaProjectionRule, ...]:
    by_shape = {r.shape: r.winner for r in rep.results}
    w64 = by_shape[(64, False)]
    w128_gluon = by_shape[(128, True)]
    w128_fallback = by_shape[(128, False)]
    rules: list[nv_tuning.NvidiaProjectionRule] = []
    if w128_gluon != w128_fallback:
        rules.append(
            nv_tuning.NvidiaProjectionRule(head_dim=128, gluon_eligible=True, cfg=w128_gluon)
        )
    rules.append(nv_tuning.NvidiaProjectionRule(head_dim=128, cfg=w128_fallback))
    rules.append(nv_tuning.NvidiaProjectionRule(head_dim=64, cfg=w64))
    return tuple(rules)


def _nv_space(
    operation: ProjectionOperation,
) -> tuple[CandidateFamily[nv_tuning.NvidiaProjectionConfig], ...]:
    triton_block_m: int | tuple[int, ...] = 64 if operation == "query" else (64, 128)
    return (
        CandidateFamily(
            nv_tuning.NvidiaProjectionConfig,
            name=f"NvidiaProjectionConfig[gluon_tma_{operation}]",
            when=Guard(
                "SM12x TMA Gluon D128 projection",
                lambda t, s: t.supports_tma and s == (128, True),
            ),
            axes={
                "kernel": "gluon_tma",
                "block_m": 128,
                "block_k": 64,
                "heads_per_program": 1,
                "num_warps": 4,
                "num_stages": 3,
                "group_m": 0,
                "round_rsqrt_to_nearest": True,
            },
        ),
        CandidateFamily(
            nv_tuning.NvidiaProjectionConfig,
            name=f"NvidiaProjectionConfig[gluon_async_copy_{operation}]",
            when=Guard(
                "NVIDIA cp.async Gluon D128 projection",
                lambda _t, s: s == (128, True),
            ),
            axes={
                "kernel": "gluon_async_copy",
                "block_m": 128,
                "block_k": 64,
                "heads_per_program": 1,
                "num_warps": 4,
                "num_stages": 3,
                "group_m": 0,
                "round_rsqrt_to_nearest": True,
            },
        ),
        CandidateFamily(
            nv_tuning.NvidiaProjectionConfig,
            name=f"NvidiaProjectionConfig[triton_{operation}]",
            axes={
                "kernel": "triton",
                "block_m": triton_block_m,
                "block_k": (64, 128),
                "heads_per_program": (1, 2),
                "num_warps": (4, 8),
                "num_stages": Refine((2, 3, 4), coarse=3),
                "group_m": (0, 8),
                "round_rsqrt_to_nearest": True,
            },
        ),
    )


def _prepare_nv_stage(
    operation: ProjectionOperation,
    dev: torch.device,
    target: AcceleratorTarget,
    *,
    seed_base: int,
) -> StageHarness[SparseProjectionShape, nv_tuning.NvidiaProjectionConfig]:
    prod = nv_tuning.resolve_arch_tuning(target)
    if prod is None:
        raise ValueError(f"Unsupported NVIDIA target {target}")
    base_stage = _stage_tuning(prod, operation)

    def _make_be(
        cfg: nv_tuning.NvidiaProjectionConfig,
    ) -> nv_backend.NvidiaSparseProjectionBackend:
        if cfg.kernel == "triton":
            rules = (
                nv_tuning.NvidiaProjectionRule(head_dim=64, cfg=cfg),
                nv_tuning.NvidiaProjectionRule(head_dim=128, cfg=cfg),
            )
        else:
            rules = (
                nv_tuning.NvidiaProjectionRule(head_dim=128, gluon_eligible=True, cfg=cfg),
                *base_stage.rules,
            )
        patched = replace(prod, **{operation: nv_tuning.NvidiaProjectionTuning(rules=rules)})
        return nv_backend.make_backend(patched)

    return build_projection_harness(
        dev,
        target,
        operation=operation,
        value_format=ValueFormat.TRANSPOSED,
        triton_kernel=_TRITON_KERNELS[operation],
        gluon_kernel=_GLUON_KERNELS[operation],
        uses_gluon=lambda cfg: cfg.kernel != "triton",
        make_be=cache(_make_be),
        seed_base=seed_base,
    )


def _register_nv_stage(
    operation: ProjectionOperation,
    *,
    seed_base: int,
) -> StageDefinition[SparseProjectionShape, nv_tuning.NvidiaProjectionConfig]:
    return register_stage(
        StageDefinition[SparseProjectionShape, nv_tuning.NvidiaProjectionConfig](
            stage_id=f"convrot_int8_sparse_piper.{operation}",
            backends=("cuda",),
            description=(
                f"Tune NVIDIA SM8x/SM12x ConvRot INT8 sparse-Piper {operation} projection "
                "between Gluon TMA/cp.async and Triton fallback schedules."
            ),
            tuning=nv_tuning,
            rules_field=operation,
            shapes=_NV_SHAPES,
            space=_nv_space(operation),
            spill_key=lambda s, c: (s[0], c),
            prod_cfg=lambda arch, s, _op=operation: nv_tuning.match_projection_rule(
                _stage_tuning(arch, _op),
                head_dim=s[0],
                gluon_eligible=s[1],
            ),
            build_rules=_build_nv_rules,
            candidate_rule=_nv_candidate_rule,
            prepare=lambda dev, target, _op=operation, _seed=seed_base: _prepare_nv_stage(
                _op, dev, target, seed_base=_seed
            ),
            coarse_anchor_only=False,
        )
    )


QUERY = _register_nv_stage("query", seed_base=1100)
KEY = _register_nv_stage("key", seed_base=1200)
VALUE = _register_nv_stage("value", seed_base=1300)

__all__ = ["KEY", "QUERY", "VALUE"]
