"""Shared workloads, fixtures, and reference parity checks for dense ConvRot Piper autotuning."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import cache
from typing import Any, Protocol

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._kernels.qk_quantization.int8.sage.reference import (
    QKQuantizationGranularity,
)
from piper_kernels.attention._projected.convrot.int8_piper import kernels as shared_kernels
from piper_kernels.attention._projected.convrot.int8_piper.contracts import (
    DenseKeyOperands,
    DenseProjectionBackend,
    DenseProjectionInputs,
    DenseProjectionPlan,
    DenseQueryOperands,
    DenseValueOperands,
    KeyOutput,
    ProjectionOperation,
    QueryOutput,
    ValueOutput,
)
from piper_kernels.attention._projected.convrot.int8_piper.reference import (
    reference_project_key,
    reference_project_query,
    reference_project_value,
)
from piper_kernels.attention._projected.convrot.int8_piper.validation import (
    allocate_key_outputs,
    allocate_query_outputs,
    allocate_value_outputs,
)

from ..engine import (
    RulesBuilder,
    SpaceEntry,
    StageDefinition,
    StageHarness,
    VendorPlugin,
    default_int8_parity,
    max_kernel_spills,
    register_stage,
)

type ProjectionShape = tuple[int, bool]

_TRITON_KERNELS: dict[ProjectionOperation, object] = {
    "query": shared_kernels.int8_piper_project_query_kernel,
    "key": shared_kernels.int8_piper_project_key_kernel,
    "value": shared_kernels.int8_piper_project_value_kernel,
}


class _ProjectionConfig(Protocol):
    @property
    def kernel(self) -> str: ...


@dataclass(frozen=True, slots=True)
class DenseProjectionVendor[ArchT, BackendT: DenseProjectionBackend, CfgT: _ProjectionConfig]:
    """Vendor-specific hooks shared across dense ConvRot INT8 Q/K/V projection stages."""

    plugin: VendorPlugin[ArchT, BackendT]
    gluon_kernels: Mapping[ProjectionOperation, object]
    qk_quantization: QKQuantizationGranularity
    shapes: tuple[ProjectionShape, ...]
    match_rule: Callable[[Any, int, bool], CfgT]
    build_rules: RulesBuilder
    candidate_rule: Callable[[ProjectionShape, CfgT], object]
    description: Callable[[ProjectionOperation], str]


@dataclass(frozen=True, slots=True)
class ProjectionWorkload:
    """One dense ConvRot INT8 Q/K/V projection benchmark workload."""

    batch: int
    sequence: int
    heads: int
    head_dim: int
    input_features: int
    rotary_dim: int
    qk_quantization: QKQuantizationGranularity
    with_bias: bool = True
    affine: bool = True


@dataclass(frozen=True, slots=True)
class ProjectionFixture:
    """Pre-allocated GPU operands, output buffers, and optional reference codes."""

    workload: ProjectionWorkload
    operation: ProjectionOperation
    input_qdata: torch.Tensor
    input_scale: torch.Tensor
    weight_qdata: torch.Tensor
    weight_scale: torch.Tensor
    norm_weight: torch.Tensor | None
    cos: torch.Tensor
    sin: torch.Tensor
    bias: torch.Tensor | None
    norm_epsilon: float
    softmax_scale: float
    query_out: QueryOutput | None = None
    key_out: KeyOutput | None = None
    value_out: ValueOutput | None = None
    reference_codes: torch.Tensor | None = None

    def plan_inputs(self, *, operands_aligned: bool) -> DenseProjectionInputs:
        """Build pure-CPU ``DenseProjectionInputs`` matching this fixture."""
        return workload_plan_inputs(
            self.workload,
            self.operation,
            operands_aligned=operands_aligned,
        )

    def run_with(
        self,
        backend: DenseProjectionBackend,
        *,
        target: AcceleratorTarget,
        plan: DenseProjectionPlan,
    ) -> torch.Tensor:
        """Execute this fixture's operation under ``plan`` and return the INT8 codes tensor."""
        if self.operation == "query":
            assert self.query_out is not None
            backend.project_query(
                DenseQueryOperands(
                    input_qdata=self.input_qdata,
                    input_scale=self.input_scale,
                    weight_qdata=self.weight_qdata,
                    weight_scale=self.weight_scale,
                    norm_weight=self.norm_weight,
                    cos=self.cos,
                    sin=self.sin,
                    norm_epsilon=self.norm_epsilon,
                    softmax_scale=self.softmax_scale,
                    out=self.query_out,
                    bias=self.bias,
                ),
                target=target,
                plan=plan,
            )
            return self.query_out[0]
        if self.operation == "key":
            assert self.key_out is not None
            backend.project_key(
                DenseKeyOperands(
                    input_qdata=self.input_qdata,
                    input_scale=self.input_scale,
                    weight_qdata=self.weight_qdata,
                    weight_scale=self.weight_scale,
                    norm_weight=self.norm_weight,
                    cos=self.cos,
                    sin=self.sin,
                    norm_epsilon=self.norm_epsilon,
                    out=self.key_out,
                    bias=self.bias,
                ),
                target=target,
                plan=plan,
            )
            return self.key_out[0]
        assert self.value_out is not None
        backend.project_value(
            DenseValueOperands(
                input_qdata=self.input_qdata,
                input_scale=self.input_scale,
                weight_qdata=self.weight_qdata,
                weight_scale=self.weight_scale,
                is_causal=False,
                out=self.value_out,
                bias=self.bias,
            ),
            target=target,
            plan=plan,
        )
        return self.value_out[0]


def workload_plan_inputs(
    workload: ProjectionWorkload,
    operation: ProjectionOperation,
    *,
    operands_aligned: bool,
) -> DenseProjectionInputs:
    """Build pure-CPU ``DenseProjectionInputs`` for ``workload`` and ``operation``."""
    return DenseProjectionInputs(
        operation=operation,
        head_dim=workload.head_dim,
        input_features=workload.input_features,
        heads=workload.heads,
        rotary_dim=0 if operation == "value" else workload.rotary_dim,
        operands_aligned=operands_aligned,
        per_thread_scales=workload.qk_quantization == "per_thread",
    )


def projection_workloads(
    head_dim: int,
    gluon_eligible: bool,
    *,
    qk_quantization: QKQuantizationGranularity,
) -> tuple[ProjectionWorkload, ...]:
    """Return representative dense ConvRot INT8 projection workloads for one regime."""
    if head_dim == 64:
        in_features = 2048 if gluon_eligible else 2080
        return (
            ProjectionWorkload(
                batch=1,
                sequence=2048,
                heads=32,
                head_dim=64,
                input_features=in_features,
                rotary_dim=48,
                qk_quantization=qk_quantization,
                with_bias=True,
                affine=True,
            ),
            ProjectionWorkload(
                batch=1,
                sequence=4096,
                heads=32,
                head_dim=64,
                input_features=in_features,
                rotary_dim=64,
                qk_quantization=qk_quantization,
                with_bias=False,
                affine=True,
            ),
        )
    in_short = 4096 if gluon_eligible else 4128
    in_wide = 5376 if gluon_eligible else 5408
    return (
        ProjectionWorkload(
            batch=1,
            sequence=2048,
            heads=16,
            head_dim=128,
            input_features=in_short,
            rotary_dim=96,
            qk_quantization=qk_quantization,
            with_bias=True,
            affine=True,
        ),
        ProjectionWorkload(
            batch=1,
            sequence=4096,
            heads=24,
            head_dim=128,
            input_features=in_wide,
            rotary_dim=96,
            qk_quantization=qk_quantization,
            with_bias=False,
            affine=True,
        ),
    )


def spill_probe_workloads(
    head_dim: int,
    gluon_eligible: bool,
    *,
    qk_quantization: QKQuantizationGranularity,
) -> tuple[ProjectionWorkload, ...]:
    """Return compact full-tile and ragged-tail workloads for spill inspection."""
    in_features = (
        (2048 if head_dim == 64 else 5376) if gluon_eligible else (2080 if head_dim == 64 else 5408)
    )
    heads = 32 if head_dim == 64 else 16
    rotary_dim = 48 if head_dim == 64 else 96
    return (
        ProjectionWorkload(
            batch=1,
            sequence=256,
            heads=heads,
            head_dim=head_dim,
            input_features=in_features,
            rotary_dim=rotary_dim,
            qk_quantization=qk_quantization,
            with_bias=False,
            affine=True,
        ),
        ProjectionWorkload(
            batch=1,
            sequence=193,
            heads=heads,
            head_dim=head_dim,
            input_features=in_features,
            rotary_dim=rotary_dim,
            qk_quantization=qk_quantization,
            with_bias=True,
            affine=False,
        ),
    )


def make_projection_fixture(
    dev: torch.device,
    workload: ProjectionWorkload,
    operation: ProjectionOperation,
    *,
    seed: int,
    packed_amd: bool,
    compute_reference: bool = False,
) -> ProjectionFixture:
    """Allocate deterministic dense ConvRot projection tensors and optional FP32 reference."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    out_features = workload.heads * workload.head_dim
    input_qdata = torch.randint(
        -127,
        128,
        (workload.batch, workload.sequence, workload.input_features),
        generator=gen,
        dtype=torch.int8,
    ).to(dev)
    input_scale = (
        torch.rand((workload.batch, workload.sequence), generator=gen, dtype=torch.float32) * 0.01
        + 0.001
    ).to(dev)
    weight_qdata = torch.randint(
        -127,
        128,
        (out_features, workload.input_features),
        generator=gen,
        dtype=torch.int8,
    ).to(dev)
    weight_scale = (
        torch.rand((out_features, 1), generator=gen, dtype=torch.float32) * 0.01 + 0.001
    ).to(dev)
    norm_weight = (
        (torch.rand(workload.head_dim, generator=gen, dtype=torch.float32) + 0.5).to(
            device=dev, dtype=torch.bfloat16
        )
        if workload.affine
        else None
    )
    angles = (
        torch.rand((workload.sequence, workload.rotary_dim), generator=gen, dtype=torch.float32)
        * (2.0 * torch.pi)
    ).to(dev)
    cos = angles.cos().contiguous()
    sin = angles.sin().contiguous()
    bias = (
        torch.randn(out_features, generator=gen, dtype=torch.float32).to(
            device=dev, dtype=torch.bfloat16
        )
        if workload.with_bias
        else None
    )
    norm_epsilon = 1e-6
    softmax_scale = workload.head_dim**-0.5
    shape = (workload.batch, workload.sequence, workload.heads, workload.head_dim)

    query_out: QueryOutput | None = None
    key_out: KeyOutput | None = None
    value_out: ValueOutput | None = None
    reference_codes: torch.Tensor | None = None

    if operation == "query":
        query_out = allocate_query_outputs(input_qdata, shape, workload.qk_quantization)
        if compute_reference:
            reference_codes, _ = reference_project_query(
                input_qdata,
                input_scale,
                weight_qdata,
                weight_scale,
                norm_weight,
                cos,
                sin,
                norm_epsilon,
                softmax_scale,
                head_dim=workload.head_dim,
                qk_quantization=workload.qk_quantization,
                bias=bias,
            )
    elif operation == "key":
        key_out = allocate_key_outputs(input_qdata, shape, workload.qk_quantization)
        if compute_reference:
            reference_codes, _, _ = reference_project_key(
                input_qdata,
                input_scale,
                weight_qdata,
                weight_scale,
                norm_weight,
                cos,
                sin,
                norm_epsilon,
                head_dim=workload.head_dim,
                qk_quantization=workload.qk_quantization,
                bias=bias,
            )
    else:
        value_out = allocate_value_outputs(input_qdata, shape)
        if compute_reference:
            reference_codes, _, _ = reference_project_value(
                input_qdata,
                input_scale,
                weight_qdata,
                weight_scale,
                head_dim=workload.head_dim,
                bias=bias,
                packed_amd=packed_amd,
            )

    return ProjectionFixture(
        workload=workload,
        operation=operation,
        input_qdata=input_qdata,
        input_scale=input_scale,
        weight_qdata=weight_qdata,
        weight_scale=weight_scale,
        norm_weight=norm_weight,
        cos=cos,
        sin=sin,
        bias=bias,
        norm_epsilon=norm_epsilon,
        softmax_scale=softmax_scale,
        query_out=query_out,
        key_out=key_out,
        value_out=value_out,
        reference_codes=reference_codes,
    )


def make_projection_checker(
    reference_by_shape: dict[tuple[int, ...], torch.Tensor],
) -> Callable[[torch.Tensor, torch.Tensor], bool]:
    """Verify INT8 projection codes against both production baseline and FP32 reference."""

    def _check(prod_ref: torch.Tensor, cand_out: torch.Tensor) -> bool:
        if not default_int8_parity(prod_ref, cand_out):
            return False
        ref_exact = reference_by_shape.get(tuple(cand_out.shape))
        return ref_exact is None or default_int8_parity(ref_exact, cand_out)

    return _check


def make_projection_prepare[ArchT, BackendT: DenseProjectionBackend, CfgT: _ProjectionConfig](
    operation: ProjectionOperation,
    *,
    vendor: DenseProjectionVendor[ArchT, BackendT, CfgT],
    seed_base: int,
) -> Callable[[torch.device, AcceleratorTarget], StageHarness[ProjectionShape, CfgT]]:
    """Build a lazy Model C ``prepare`` harness for one dense ConvRot projection stage."""

    def _prepare(
        dev: torch.device,
        target: AcceleratorTarget,
    ) -> StageHarness[ProjectionShape, CfgT]:
        is_amd = target.is_amd_hip
        reference_by_shape: dict[tuple[int, ...], torch.Tensor] = {}

        make_be = vendor.plugin.rules_backend(
            target,
            operation,
            vendor.candidate_rule,
            prepend=True,
        )

        @cache
        def _backend_and_plan(
            shape: ProjectionShape,
            cfg: CfgT,
        ) -> tuple[DenseProjectionBackend, DenseProjectionPlan]:
            head_dim, gluon_eligible = shape
            be = make_be(shape, cfg)
            wl = projection_workloads(
                head_dim, gluon_eligible, qk_quantization=vendor.qk_quantization
            )[0]
            plan = be.plan_projection(
                target,
                workload_plan_inputs(wl, operation, operands_aligned=gluon_eligible),
            )
            return be, plan

        @cache
        def _spill_fixtures(shape: ProjectionShape) -> tuple[ProjectionFixture, ...]:
            head_dim, gluon_eligible = shape
            return tuple(
                make_projection_fixture(
                    dev,
                    wl,
                    operation,
                    seed=seed_base + 500 + head_dim + int(gluon_eligible) * 10 + idx,
                    packed_amd=is_amd,
                    compute_reference=False,
                )
                for idx, wl in enumerate(
                    spill_probe_workloads(
                        head_dim, gluon_eligible, qk_quantization=vendor.qk_quantization
                    )
                )
            )

        def spills(shape: ProjectionShape, cfg: CfgT) -> int:
            be, plan = _backend_and_plan(shape, cfg)
            fixtures = _spill_fixtures(shape)
            kernel = (
                _TRITON_KERNELS[operation]
                if cfg.kernel == "triton"
                else vendor.gluon_kernels[operation]
            )
            probes: list[Callable[[], object]] = [
                (lambda f=fix: f.run_with(be, target=target, plan=plan)) for fix in fixtures
            ]
            return max_kernel_spills(target, [(kernel, probes)])

        def runners(shape: ProjectionShape) -> list[Callable[[CfgT], torch.Tensor]]:
            head_dim, gluon_eligible = shape
            out_runners: list[Callable[[CfgT], torch.Tensor]] = []
            for idx, wl in enumerate(
                projection_workloads(
                    head_dim, gluon_eligible, qk_quantization=vendor.qk_quantization
                )
            ):
                fix = make_projection_fixture(
                    dev,
                    wl,
                    operation,
                    seed=seed_base + head_dim + int(gluon_eligible) * 10 + idx,
                    packed_amd=is_amd,
                    compute_reference=(idx == 0),
                )
                if fix.reference_codes is not None:
                    reference_by_shape[tuple(fix.reference_codes.shape)] = fix.reference_codes

                def _run(
                    cfg: CfgT,
                    f: ProjectionFixture = fix,
                    sh: ProjectionShape = shape,
                ) -> torch.Tensor:
                    be, plan = _backend_and_plan(sh, cfg)
                    return f.run_with(be, target=target, plan=plan)

                out_runners.append(_run)
            return out_runners

        return StageHarness(
            runners=runners,
            spills=spills,
            check=make_projection_checker(reference_by_shape),
        )

    return _prepare


def register_projection_stage[ArchT, BackendT: DenseProjectionBackend, CfgT: _ProjectionConfig](
    operation: ProjectionOperation,
    *,
    vendor: DenseProjectionVendor[ArchT, BackendT, CfgT],
    space: tuple[SpaceEntry[CfgT], ...],
    seed_base: int,
) -> StageDefinition[ProjectionShape, CfgT]:
    """Register one dense ConvRot INT8 projection stage (query, key, or value)."""
    return register_stage(
        StageDefinition[ProjectionShape, CfgT](
            stage_id=f"convrot_int8_piper.{operation}",
            backends=vendor.plugin.backends,
            description=vendor.description(operation),
            tuning=vendor.plugin.tuning,
            rules_field=operation,
            shapes=vendor.shapes,
            space=space,
            spill_key=lambda s, c: (s[0], c),
            prod_cfg=lambda arch, s, op=operation: vendor.match_rule(getattr(arch, op), s[0], s[1]),
            build_rules=vendor.build_rules,
            candidate_rule=vendor.candidate_rule,
            prepare=make_projection_prepare(operation, vendor=vendor, seed_base=seed_base),
            coarse_anchor_only=False,
        )
    )


__all__ = [
    "DenseProjectionVendor",
    "ProjectionFixture",
    "ProjectionShape",
    "ProjectionWorkload",
    "make_projection_checker",
    "make_projection_fixture",
    "make_projection_prepare",
    "projection_workloads",
    "register_projection_stage",
    "spill_probe_workloads",
    "workload_plan_inputs",
]
