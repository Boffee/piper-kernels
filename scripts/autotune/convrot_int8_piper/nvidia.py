"""NVIDIA SM89/SM12x Model C autotuning stages for dense ConvRot INT8 Piper projections."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from functools import cache

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._projected.convrot.int8_piper import kernels as shared_kernels
from piper_kernels.attention._projected.convrot.int8_piper._nvidia import backend as nv_backend
from piper_kernels.attention._projected.convrot.int8_piper._nvidia import kernels as nv_kernels
from piper_kernels.attention._projected.convrot.int8_piper._nvidia import tuning as nv_tuning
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


def _nvidia_kernel_for(operation: ProjectionOperation, kernel_name: str) -> object:
    if kernel_name == "triton":
        if operation == "query":
            return shared_kernels.int8_piper_project_query_kernel
        if operation == "key":
            return shared_kernels.int8_piper_project_key_kernel
        return shared_kernels.int8_piper_project_value_kernel
    if operation == "query":
        return nv_kernels.int8_piper_project_query_nvidia_kernel
    if operation == "key":
        return nv_kernels.int8_piper_project_key_nvidia_kernel
    return nv_kernels.int8_piper_project_value_nvidia_kernel


def _make_nvidia_prepare(
    operation: ProjectionOperation,
    *,
    seed_base: int,
) -> Callable[
    [torch.device, AcceleratorTarget],
    StageHarness[NvidiaProjectionShape, nv_tuning.NvidiaProjectionConfig],
]:
    def _prepare(
        dev: torch.device,
        target: AcceleratorTarget,
    ) -> StageHarness[NvidiaProjectionShape, nv_tuning.NvidiaProjectionConfig]:
        prod = nv_tuning.resolve_arch_tuning(target)
        if prod is None:
            raise ValueError(f"Unsupported NVIDIA dense ConvRot Piper target {target}")
        reference_by_shape: dict[tuple[int, ...], torch.Tensor] = {}

        @cache
        def _backend_and_plan(
            shape: NvidiaProjectionShape,
            cfg: nv_tuning.NvidiaProjectionConfig,
        ) -> tuple[nv_backend.NvidiaDenseProjectionBackend, DenseProjectionPlan]:
            head_dim, gluon_eligible = shape
            stage_obj = getattr(prod, operation)
            rule = nv_tuning.NvidiaProjectionRule(
                head_dim=head_dim,
                gluon_eligible=gluon_eligible,
                cfg=cfg,
            )
            custom_arch = replace(
                prod,
                **{operation: replace(stage_obj, rules=(rule, *stage_obj.rules))},
            )
            be = nv_backend.make_backend(custom_arch)
            wl = projection_workloads(head_dim, gluon_eligible, qk_quantization="per_thread")[0]
            plan = be.plan_projection(
                target,
                workload_plan_inputs(wl, operation, operands_aligned=gluon_eligible),
            )
            return be, plan

        @cache
        def _spill_fixtures(shape: NvidiaProjectionShape) -> tuple[ProjectionFixture, ...]:
            head_dim, gluon_eligible = shape
            return tuple(
                make_projection_fixture(
                    dev,
                    wl,
                    operation,
                    seed=seed_base + 500 + head_dim + int(gluon_eligible) * 10 + idx,
                    packed_amd=False,
                    compute_reference=False,
                )
                for idx, wl in enumerate(
                    spill_probe_workloads(head_dim, gluon_eligible, qk_quantization="per_thread")
                )
            )

        def spills(shape: NvidiaProjectionShape, cfg: nv_tuning.NvidiaProjectionConfig) -> int:
            be, plan = _backend_and_plan(shape, cfg)
            fixtures = _spill_fixtures(shape)
            kernel = _nvidia_kernel_for(operation, cfg.kernel)
            probes: list[Callable[[], object]] = [
                (lambda f=fix: f.run_with(be, target=target, plan=plan)) for fix in fixtures
            ]
            return triton_spills(kernel, probes)

        def runners(
            shape: NvidiaProjectionShape,
        ) -> list[Callable[[nv_tuning.NvidiaProjectionConfig], torch.Tensor]]:
            head_dim, gluon_eligible = shape
            out_runners: list[Callable[[nv_tuning.NvidiaProjectionConfig], torch.Tensor]] = []
            for idx, wl in enumerate(
                projection_workloads(head_dim, gluon_eligible, qk_quantization="per_thread")
            ):
                fix = make_projection_fixture(
                    dev,
                    wl,
                    operation,
                    seed=seed_base + head_dim + int(gluon_eligible) * 10 + idx,
                    packed_amd=False,
                    compute_reference=(idx == 0),
                )
                if fix.reference_codes is not None:
                    reference_by_shape[tuple(fix.reference_codes.shape)] = fix.reference_codes

                def _make_runner(
                    f: ProjectionFixture = fix,
                    sh: NvidiaProjectionShape = shape,
                ) -> Callable[[nv_tuning.NvidiaProjectionConfig], torch.Tensor]:
                    def _run(cfg: nv_tuning.NvidiaProjectionConfig) -> torch.Tensor:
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


def _register_nvidia_stage(
    operation: ProjectionOperation,
    *,
    space: tuple[CandidateFamily[nv_tuning.NvidiaProjectionConfig], ...],
    seed_base: int,
) -> StageDefinition[NvidiaProjectionShape, nv_tuning.NvidiaProjectionConfig]:
    return register_stage(
        StageDefinition[NvidiaProjectionShape, nv_tuning.NvidiaProjectionConfig](
            stage_id=f"convrot_int8_piper.{operation}",
            backends=("cuda",),
            description=(
                f"Tune NVIDIA dense ConvRot INT8 {operation} projection rules across "
                "(head_dim, gluon_eligible) regimes with PTX spill verification."
            ),
            tuning=nv_tuning,
            rules_field=operation,
            shapes=NVIDIA_PROJECTION_SHAPES,
            space=space,
            spill_key=lambda s, c: (s[0], c),
            prod_cfg=lambda arch, s, op=operation: nv_tuning.match_projection_rule(
                getattr(arch, op),
                head_dim=s[0],
                gluon_eligible=s[1],
            ),
            build_rules=build_nvidia_projection_rules,
            candidate_rule=lambda s, c: nv_tuning.NvidiaProjectionRule(
                head_dim=s[0],
                gluon_eligible=s[1],
                cfg=c,
            ),
            prepare=_make_nvidia_prepare(operation, seed_base=seed_base),
            coarse_anchor_only=False,
        )
    )


QUERY = _register_nvidia_stage("query", space=NVIDIA_QK_SPACE, seed_base=100)
KEY = _register_nvidia_stage("key", space=NVIDIA_QK_SPACE, seed_base=200)
VALUE = _register_nvidia_stage("value", space=NVIDIA_VALUE_SPACE, seed_base=300)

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
