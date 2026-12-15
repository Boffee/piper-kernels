"""AMD RDNA4 Model C autotuning stages for sparse ConvRot INT8 Q/K/V projections."""

from __future__ import annotations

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

from ..engine import CandidateFamily, Guard, Refine, StageReport, VendorPlugin
from ._harness import SparseProjectionShape, SparseProjectionVendor, register_projection_stage

_AMD_SHAPES: tuple[SparseProjectionShape, ...] = (
    (64, True),
    (64, False),
    (128, True),
    (128, False),
)

_GLUON_KERNELS: dict[ProjectionOperation, object] = {
    "query": int8_sparse_piper_project_query_amd_kernel,
    "key": int8_sparse_piper_project_key_amd_kernel,
    "value": int8_sparse_piper_project_value_amd_kernel,
}


def _amd_override_rules(
    cfg: amd_tuning.AmdProjectionConfig,
) -> amd_tuning.AmdProjectionRule | tuple[amd_tuning.AmdProjectionRule, ...]:
    if cfg.kernel == "triton":
        return (
            amd_tuning.AmdProjectionRule(head_dim=64, cfg=cfg),
            amd_tuning.AmdProjectionRule(head_dim=128, cfg=cfg),
        )
    return amd_tuning.AmdProjectionRule(
        head_dim=128 // cfg.heads_per_program, gluon_eligible=True, cfg=cfg
    )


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
            where=(
                Guard(
                    "RDNA4 wave32 Triton D128 block_n=256 spills VGPRs under 64-bit offsets",
                    lambda _t, s, c: s[0] * c.heads_per_program <= 128,
                ),
            ),
        ),
    )


_AMD_VENDOR = SparseProjectionVendor(
    plugin=VendorPlugin(
        backends=("hip",),
        tuning=amd_tuning,
        resolve=amd_tuning.resolve_arch_tuning,
        make_backend=amd_backend.make_backend,
    ),
    gluon_kernels=_GLUON_KERNELS,
    value_format=ValueFormat.AMD_WMMA,
    shapes=_AMD_SHAPES,
    space=_amd_space,
    match_rule=lambda stage, d, g: amd_tuning.match_projection_rule(
        stage, head_dim=d, gluon_eligible=g
    ),
    make_rules=_amd_override_rules,
    build_rules=_build_amd_rules,
    candidate_rule=lambda s, c: amd_tuning.AmdProjectionRule(
        head_dim=s[0], gluon_eligible=s[1], cfg=c
    ),
    description=lambda op: (
        f"Tune AMD RDNA4 ConvRot INT8 sparse-Piper {op} projection "
        "between Gluon wave32 and Triton fallback schedules."
    ),
)

QUERY = register_projection_stage("query", vendor=_AMD_VENDOR, seed_base=2100)
KEY = register_projection_stage("key", vendor=_AMD_VENDOR, seed_base=2200)
VALUE = register_projection_stage("value", vendor=_AMD_VENDOR, seed_base=2300)

__all__ = ["KEY", "QUERY", "VALUE"]
