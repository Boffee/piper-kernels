"""AMD RDNA4 Model C autotuning stages for dense ConvRot INT8 Piper projections."""

from __future__ import annotations

from piper_kernels.attention._projected.convrot.int8_piper._amd import backend as amd_backend
from piper_kernels.attention._projected.convrot.int8_piper._amd import kernels as amd_kernels
from piper_kernels.attention._projected.convrot.int8_piper._amd import tuning as amd_tuning
from piper_kernels.attention._projected.convrot.int8_piper.contracts import ProjectionOperation

from ..engine import CandidateFamily, Guard, Refine, StageReport, VendorPlugin
from ._harness import DenseProjectionVendor, register_projection_stage

type AmdProjectionShape = tuple[int, bool]

AMD_PROJECTION_SHAPES: tuple[AmdProjectionShape, ...] = (
    (64, True),
    (64, False),
    (128, True),
    (128, False),
)

AMD_PROJECTION_SPACE: tuple[CandidateFamily[amd_tuning.AmdProjectionConfig], ...] = (
    CandidateFamily(
        amd_tuning.AmdProjectionConfig,
        axes={
            "kernel": "gluon",
            "block_m": 128,
            "block_k": 64,
            "num_warps": 8,
            "num_stages": 2,
            "group_m": 8,
            "lds_only_fences": True,
            "waves_per_eu": (None, "4,8", "6,8", "8,8"),
        },
        derive={"heads_per_program": lambda _t, s, _f: 128 // s[0]},
        when=Guard("AMD Gluon requires aligned gluon_eligible operands", lambda _t, s: s[1]),
        name="AmdProjectionConfig[gluon]",
    ),
    CandidateFamily(
        amd_tuning.AmdProjectionConfig,
        axes={
            "kernel": "triton",
            "block_m": 64,
            "block_k": (64, 128),
            "heads_per_program": (1, 2),
            "num_warps": (4, 8),
            "num_stages": Refine((1, 2, 3), coarse=2),
            "group_m": (0, 8),
            "lds_only_fences": True,
            "waves_per_eu": None,
        },
        name="AmdProjectionConfig[triton]",
    ),
)


def build_amd_projection_rules(
    report: StageReport[AmdProjectionShape, amd_tuning.AmdProjectionConfig],
) -> tuple[amd_tuning.AmdProjectionRule, ...]:
    """Compress all 4 ``(head_dim, gluon_eligible)`` AMD winners losslessly."""
    winners = {res.shape: res.winner for res in report.results}
    d64_gluon = winners[(64, True)]
    d64_triton = winners[(64, False)]
    d128_gluon = winners[(128, True)]
    d128_triton = winners[(128, False)]
    rules: list[amd_tuning.AmdProjectionRule] = []
    if d64_gluon != d64_triton:
        rules.append(
            amd_tuning.AmdProjectionRule(
                head_dim=64,
                gluon_eligible=True,
                cfg=d64_gluon,
            )
        )
    if d128_gluon != d128_triton:
        rules.append(
            amd_tuning.AmdProjectionRule(
                head_dim=128,
                gluon_eligible=True,
                cfg=d128_gluon,
            )
        )
    if d64_triton != d128_triton:
        rules.append(
            amd_tuning.AmdProjectionRule(
                head_dim=64,
                cfg=d64_triton,
            )
        )
    rules.append(amd_tuning.AmdProjectionRule(cfg=d128_triton))
    return tuple(rules)


_AMD_GLUON_KERNELS: dict[ProjectionOperation, object] = {
    "query": amd_kernels.int8_piper_project_query_amd_kernel,
    "key": amd_kernels.int8_piper_project_key_amd_kernel,
    "value": amd_kernels.int8_piper_project_value_amd_kernel,
}

_AMD_VENDOR = DenseProjectionVendor(
    plugin=VendorPlugin(
        backends=("hip",),
        tuning=amd_tuning,
        resolve=amd_tuning.resolve_arch_tuning,
        make_backend=amd_backend.make_backend,
    ),
    gluon_kernels=_AMD_GLUON_KERNELS,
    qk_quantization="per_warp",
    shapes=AMD_PROJECTION_SHAPES,
    match_rule=lambda stage, d, g: amd_tuning.match_projection_rule(
        stage, head_dim=d, gluon_eligible=g
    ),
    build_rules=build_amd_projection_rules,
    candidate_rule=lambda s, c: amd_tuning.AmdProjectionRule(
        head_dim=s[0], gluon_eligible=s[1], cfg=c
    ),
    description=lambda op: (
        f"Tune AMD RDNA4 dense ConvRot INT8 {op} projection rules across "
        "(head_dim, gluon_eligible) regimes with AMDGPU VGPR+SGPR spill verification."
    ),
)

QUERY = register_projection_stage(
    "query", vendor=_AMD_VENDOR, space=AMD_PROJECTION_SPACE, seed_base=400
)
KEY = register_projection_stage(
    "key", vendor=_AMD_VENDOR, space=AMD_PROJECTION_SPACE, seed_base=500
)
VALUE = register_projection_stage(
    "value", vendor=_AMD_VENDOR, space=AMD_PROJECTION_SPACE, seed_base=600
)

__all__ = [
    "AMD_PROJECTION_SHAPES",
    "AMD_PROJECTION_SPACE",
    "KEY",
    "QUERY",
    "VALUE",
    "AmdProjectionShape",
    "build_amd_projection_rules",
]
