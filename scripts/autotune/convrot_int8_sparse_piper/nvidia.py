"""NVIDIA SM8x and SM12x Model C autotuning stages for sparse ConvRot INT8 Q/K/V projections."""

from __future__ import annotations

from piper_kernels.attention._projected.convrot.int8_sparse_piper._nvidia import (
    backend as nv_backend,
)
from piper_kernels.attention._projected.convrot.int8_sparse_piper._nvidia import (
    tuning as nv_tuning,
)
from piper_kernels.attention._projected.convrot.int8_sparse_piper.contracts import (
    ProjectionOperation,
)

from ..engine import CandidateFamily, Guard, Refine, StageReport, VendorPlugin
from ._harness import SparseProjectionShape, SparseProjectionVendor, register_projection_stage

_NV_SHAPES: tuple[SparseProjectionShape, ...] = (
    (64, False),
    (128, True),
    (128, False),
)


def _nv_override_rules(
    cfg: nv_tuning.NvidiaProjectionConfig,
) -> nv_tuning.NvidiaProjectionRule | tuple[nv_tuning.NvidiaProjectionRule, ...]:
    if cfg.kernel == "triton":
        return (
            nv_tuning.NvidiaProjectionRule(head_dim=64, cfg=cfg),
            nv_tuning.NvidiaProjectionRule(head_dim=128, cfg=cfg),
        )
    return nv_tuning.NvidiaProjectionRule(head_dim=128, gluon_eligible=True, cfg=cfg)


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


_NV_VENDOR = SparseProjectionVendor(
    plugin=VendorPlugin(
        backends=("cuda",),
        tuning=nv_tuning,
        resolve=nv_tuning.resolve_arch_tuning,
        make_backend=nv_backend.make_backend,
    ),
    packed_amd=False,
    shapes=_NV_SHAPES,
    space=_nv_space,
    match_rule=lambda stage, d, g: nv_tuning.match_projection_rule(
        stage, head_dim=d, gluon_eligible=g
    ),
    make_rules=_nv_override_rules,
    build_rules=_build_nv_rules,
    candidate_rule=lambda s, c: nv_tuning.NvidiaProjectionRule(
        head_dim=s[0], gluon_eligible=s[1], cfg=c
    ),
    description=lambda op: (
        f"Tune NVIDIA SM8x/SM12x ConvRot INT8 sparse-Piper {op} projection "
        "between Gluon TMA/cp.async and Triton fallback schedules."
    ),
)

# NVIDIA Gluon D128 sparse Q/K programs run at the 255-register ceiling with a 32-byte
# spill budget matching ``tests/_nvidia_resources.PROJECTION_SPILL_STORE_BUDGET_BYTES``
# (dense ``emit_summaries=False`` compiles with 0 spills on SM80/SM89/SM120).
_NVIDIA_QK_MAX_SPILL_BYTES = 32

QUERY = register_projection_stage(
    "query",
    vendor=_NV_VENDOR,
    seed_base=1100,
    max_spill_bytes=_NVIDIA_QK_MAX_SPILL_BYTES,
)
KEY = register_projection_stage(
    "key",
    vendor=_NV_VENDOR,
    seed_base=1200,
    max_spill_bytes=_NVIDIA_QK_MAX_SPILL_BYTES,
)
VALUE = register_projection_stage("value", vendor=_NV_VENDOR, seed_base=1300)

__all__ = ["KEY", "QUERY", "VALUE"]
