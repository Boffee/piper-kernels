"""AMD RDNA4 Model C autotuning stages for dense ConvRot INT8 Piper projections."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from functools import cache

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._projected.convrot.int8_piper import kernels as shared_kernels
from piper_kernels.attention._projected.convrot.int8_piper._amd import backend as amd_backend
from piper_kernels.attention._projected.convrot.int8_piper._amd import kernels as amd_kernels
from piper_kernels.attention._projected.convrot.int8_piper._amd import tuning as amd_tuning
from piper_kernels.attention._projected.convrot.int8_piper.contracts import (
    DenseProjectionPlan,
    ProjectionOperation,
)

from ..engine import (
    CandidateFamily,
    Guard,
    Refine,
    StageDefinition,
    StageHarness,
    StageReport,
    register_stage,
    triton_spills,
)
from ._harness import (
    ProjectionFixture,
    make_projection_checker,
    make_projection_fixture,
    projection_workloads,
    spill_probe_workloads,
    workload_plan_inputs,
)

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


def _amd_kernel_for(operation: ProjectionOperation, kernel_name: str) -> object:
    if kernel_name == "triton":
        if operation == "query":
            return shared_kernels.int8_piper_project_query_kernel
        if operation == "key":
            return shared_kernels.int8_piper_project_key_kernel
        return shared_kernels.int8_piper_project_value_kernel
    if operation == "query":
        return amd_kernels.int8_piper_project_query_amd_kernel
    if operation == "key":
        return amd_kernels.int8_piper_project_key_amd_kernel
    return amd_kernels.int8_piper_project_value_amd_kernel


def _make_amd_prepare(
    operation: ProjectionOperation,
    *,
    seed_base: int,
) -> Callable[
    [torch.device, AcceleratorTarget],
    StageHarness[AmdProjectionShape, amd_tuning.AmdProjectionConfig],
]:
    def _prepare(
        dev: torch.device,
        target: AcceleratorTarget,
    ) -> StageHarness[AmdProjectionShape, amd_tuning.AmdProjectionConfig]:
        prod = amd_tuning.resolve_arch_tuning(target)
        if prod is None:
            raise ValueError(f"Unsupported AMD dense ConvRot Piper target {target}")
        reference_by_shape: dict[tuple[int, ...], torch.Tensor] = {}

        @cache
        def _backend_and_plan(
            shape: AmdProjectionShape,
            cfg: amd_tuning.AmdProjectionConfig,
        ) -> tuple[amd_backend.AmdDenseProjectionBackend, DenseProjectionPlan]:
            head_dim, gluon_eligible = shape
            stage_obj = getattr(prod, operation)
            rule = amd_tuning.AmdProjectionRule(
                head_dim=head_dim,
                gluon_eligible=gluon_eligible,
                cfg=cfg,
            )
            custom_arch = replace(
                prod,
                **{operation: replace(stage_obj, rules=(rule, *stage_obj.rules))},
            )
            be = amd_backend.make_backend(custom_arch)
            wl = projection_workloads(head_dim, gluon_eligible, qk_quantization="per_warp")[0]
            plan = be.plan_projection(
                target,
                workload_plan_inputs(wl, operation, operands_aligned=gluon_eligible),
            )
            return be, plan

        @cache
        def _spill_fixtures(shape: AmdProjectionShape) -> tuple[ProjectionFixture, ...]:
            head_dim, gluon_eligible = shape
            return tuple(
                make_projection_fixture(
                    dev,
                    wl,
                    operation,
                    seed=seed_base + 500 + head_dim + int(gluon_eligible) * 10 + idx,
                    packed_amd=True,
                    compute_reference=False,
                )
                for idx, wl in enumerate(
                    spill_probe_workloads(head_dim, gluon_eligible, qk_quantization="per_warp")
                )
            )

        def spills(shape: AmdProjectionShape, cfg: amd_tuning.AmdProjectionConfig) -> int:
            be, plan = _backend_and_plan(shape, cfg)
            fixtures = _spill_fixtures(shape)
            kernel = _amd_kernel_for(operation, cfg.kernel)
            probes: list[Callable[[], object]] = [
                (lambda f=fix: f.run_with(be, target=target, plan=plan)) for fix in fixtures
            ]
            return triton_spills(kernel, probes, include_amd_sgpr=True)

        def runners(
            shape: AmdProjectionShape,
        ) -> list[Callable[[amd_tuning.AmdProjectionConfig], torch.Tensor]]:
            head_dim, gluon_eligible = shape
            out_runners: list[Callable[[amd_tuning.AmdProjectionConfig], torch.Tensor]] = []
            for idx, wl in enumerate(
                projection_workloads(head_dim, gluon_eligible, qk_quantization="per_warp")
            ):
                fix = make_projection_fixture(
                    dev,
                    wl,
                    operation,
                    seed=seed_base + head_dim + int(gluon_eligible) * 10 + idx,
                    packed_amd=True,
                    compute_reference=(idx == 0),
                )
                if fix.reference_codes is not None:
                    reference_by_shape[tuple(fix.reference_codes.shape)] = fix.reference_codes

                def _make_runner(
                    f: ProjectionFixture = fix,
                    sh: AmdProjectionShape = shape,
                ) -> Callable[[amd_tuning.AmdProjectionConfig], torch.Tensor]:
                    def _run(cfg: amd_tuning.AmdProjectionConfig) -> torch.Tensor:
                        be, plan = _backend_and_plan(sh, cfg)
                        return f.run_with(be, target=target, plan=plan)

                    return _run

                out_runners.append(_make_runner())
            return out_runners

        return StageHarness(
            runners=runners,
            spills=spills,
            check=make_projection_checker(reference_by_shape),
        )

    return _prepare


def _register_amd_stage(
    operation: ProjectionOperation,
    *,
    seed_base: int,
) -> StageDefinition[AmdProjectionShape, amd_tuning.AmdProjectionConfig]:
    return register_stage(
        StageDefinition[AmdProjectionShape, amd_tuning.AmdProjectionConfig](
            stage_id=f"convrot_int8_piper.{operation}",
            backends=("hip",),
            description=(
                f"Tune AMD RDNA4 dense ConvRot INT8 {operation} projection rules across "
                "(head_dim, gluon_eligible) regimes with AMDGPU VGPR+SGPR spill verification."
            ),
            tuning=amd_tuning,
            rules_field=operation,
            shapes=AMD_PROJECTION_SHAPES,
            space=AMD_PROJECTION_SPACE,
            spill_key=lambda s, c: (s[0], c),
            prod_cfg=lambda arch, s, op=operation: amd_tuning.match_projection_rule(
                getattr(arch, op),
                head_dim=s[0],
                gluon_eligible=s[1],
            ),
            build_rules=build_amd_projection_rules,
            candidate_rule=lambda s, c: amd_tuning.AmdProjectionRule(
                head_dim=s[0],
                gluon_eligible=s[1],
                cfg=c,
            ),
            prepare=_make_amd_prepare(operation, seed_base=seed_base),
            coarse_anchor_only=False,
        )
    )


QUERY = _register_amd_stage("query", seed_base=400)
KEY = _register_amd_stage("key", seed_base=500)
VALUE = _register_amd_stage("value", seed_base=600)

__all__ = [
    "AMD_PROJECTION_SHAPES",
    "AMD_PROJECTION_SPACE",
    "KEY",
    "QUERY",
    "VALUE",
    "AmdProjectionShape",
    "build_amd_projection_rules",
]
