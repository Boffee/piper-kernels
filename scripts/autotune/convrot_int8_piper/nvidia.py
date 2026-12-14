"""NVIDIA SM89/SM12x Model C autotuning stages for dense ConvRot INT8 Piper projections."""

from __future__ import annotations

from piper_kernels.attention._projected.convrot.int8_piper._nvidia import backend as nv_backend
from piper_kernels.attention._projected.convrot.int8_piper._nvidia import kernels as nv_kernels
from piper_kernels.attention._projected.convrot.int8_piper._nvidia import tuning as nv_tuning
from piper_kernels.attention._projected.convrot.int8_piper.contracts import ProjectionOperation

from ..engine import CandidateFamily, Guard, Refine, StageReport, VendorPlugin
from ._harness import DenseProjectionVendor, register_projection_stage

type NvidiaProjectionShape = tuple[int, bool]

NVIDIA_PROJECTION_SHAPES: tuple[NvidiaProjectionShape, ...] = (
    (64, False),
    (128, True),
    (128, False),
)

_NVIDIA_GLUON_GUARD = Guard(
    "NVIDIA Gluon covers aligned D128 only",
    lambda _t, s: s == (128, True),
)
_NVIDIA_TMA_GUARD = Guard(
    "gluon_tma requires TMA hardware (SM90+)",
    lambda t, _s, c: c.kernel != "gluon_tma" or t.supports_tma,
)


def _nvidia_space(
    *,
    tune_value_mean_block_n: bool,
) -> tuple[CandidateFamily[nv_tuning.NvidiaProjectionConfig], ...]:
    mean_n: int | Refine = Refine((32, 64), coarse=32) if tune_value_mean_block_n else 32
    return (
        CandidateFamily(
            nv_tuning.NvidiaProjectionConfig,
            axes={
                "kernel": ("gluon_async_copy", "gluon_tma"),
                "block_m": 128,
                "block_k": 64,
                "heads_per_program": 1,
                "num_warps": 4,
                "num_stages": 3,
                "group_m": 0,
                "round_rsqrt_to_nearest": True,
                "value_mean_block_n": mean_n,
            },
            when=_NVIDIA_GLUON_GUARD,
            where=(_NVIDIA_TMA_GUARD,),
            name="NvidiaProjectionConfig[gluon]",
        ),
        CandidateFamily(
            nv_tuning.NvidiaProjectionConfig,
            axes={
                "kernel": "triton",
                "block_m": 64,
                "block_k": (64, 128),
                "heads_per_program": (1, 2),
                "num_warps": (4, 8),
                "num_stages": Refine((2, 3, 4), coarse=3),
                "group_m": (0, 8),
                "round_rsqrt_to_nearest": True,
                "value_mean_block_n": mean_n,
            },
            name="NvidiaProjectionConfig[triton]",
        ),
    )


NVIDIA_QK_SPACE = _nvidia_space(tune_value_mean_block_n=False)
NVIDIA_VALUE_SPACE = _nvidia_space(tune_value_mean_block_n=True)


def build_nvidia_projection_rules(
    report: StageReport[NvidiaProjectionShape, nv_tuning.NvidiaProjectionConfig],
) -> tuple[nv_tuning.NvidiaProjectionRule, ...]:
    """Compress the 3 ``(head_dim, gluon_eligible)`` NVIDIA winners losslessly."""
    winners = {res.shape: res.winner for res in report.results}
    d64_cfg = winners[(64, False)]
    d128_gluon_cfg = winners[(128, True)]
    d128_triton_cfg = winners[(128, False)]
    rules: list[nv_tuning.NvidiaProjectionRule] = []
    if d128_gluon_cfg != d128_triton_cfg:
        rules.append(
            nv_tuning.NvidiaProjectionRule(
                head_dim=128,
                gluon_eligible=True,
                cfg=d128_gluon_cfg,
            )
        )
    if d64_cfg != d128_triton_cfg:
        rules.append(
            nv_tuning.NvidiaProjectionRule(
                head_dim=64,
                cfg=d64_cfg,
            )
        )
    rules.append(nv_tuning.NvidiaProjectionRule(cfg=d128_triton_cfg))
    return tuple(rules)


_NVIDIA_GLUON_KERNELS: dict[ProjectionOperation, object] = {
    "query": nv_kernels.int8_piper_project_query_nvidia_kernel,
    "key": nv_kernels.int8_piper_project_key_nvidia_kernel,
    "value": nv_kernels.int8_piper_project_value_nvidia_kernel,
}

_NVIDIA_VENDOR = DenseProjectionVendor(
    plugin=VendorPlugin(
        backends=("cuda",),
        tuning=nv_tuning,
        resolve=nv_tuning.resolve_arch_tuning,
        make_backend=nv_backend.make_backend,
    ),
    gluon_kernels=_NVIDIA_GLUON_KERNELS,
    qk_quantization="per_thread",
    shapes=NVIDIA_PROJECTION_SHAPES,
    match_rule=lambda stage, d, g: nv_tuning.match_projection_rule(
        stage, head_dim=d, gluon_eligible=g
    ),
    build_rules=build_nvidia_projection_rules,
    candidate_rule=lambda s, c: nv_tuning.NvidiaProjectionRule(
        head_dim=s[0], gluon_eligible=s[1], cfg=c
    ),
    description=lambda op: (
        f"Tune NVIDIA dense ConvRot INT8 {op} projection rules across "
        "(head_dim, gluon_eligible) regimes with PTX spill verification."
    ),
)

QUERY = register_projection_stage(
    "query", vendor=_NVIDIA_VENDOR, space=NVIDIA_QK_SPACE, seed_base=100
)
KEY = register_projection_stage("key", vendor=_NVIDIA_VENDOR, space=NVIDIA_QK_SPACE, seed_base=200)
VALUE = register_projection_stage(
    "value", vendor=_NVIDIA_VENDOR, space=NVIDIA_VALUE_SPACE, seed_base=300
)

__all__ = [
    "KEY",
    "NVIDIA_PROJECTION_SHAPES",
    "NVIDIA_QK_SPACE",
    "NVIDIA_VALUE_SPACE",
    "QUERY",
    "VALUE",
    "NvidiaProjectionShape",
    "build_nvidia_projection_rules",
]
