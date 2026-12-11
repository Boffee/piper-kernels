"""AMD gfx1200/gfx1201 Model C autotuning stage definitions for ConvRot INT8 W8A8 linear."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from functools import cache

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops._linear.convrot.int8 import triton as shared_triton
from piper_kernels.ops._linear.convrot.int8._amd import backend as amd_backend
from piper_kernels.ops._linear.convrot.int8._amd import tuning as amd_tuning
from piper_kernels.ops._linear.convrot.int8.contracts import LinearExecutionPlan

from ..engine import (
    CandidateFamily,
    Guard,
    Refine,
    StageDefinition,
    StageHarness,
    StageReport,
    compress_rules,
    register_stage,
    resolve_tuning_arch,
    triton_spills,
)
from ._harness import PreparedInt8Fixture, make_prepared_int8_fixture

# (rows, wide_k_8192) sweep grid matching AmdGemmRule axes:
# - rows <= 64 short batches + large rows at standard K
# - (1024, True) tests 8192-multiple K with >= 64 output tiles
_AMD_GEMM_SHAPES: tuple[tuple[int, bool], ...] = (
    (16, False),
    (32, False),
    (64, False),
    (128, False),
    (256, False),
    (512, False),
    (1024, False),
    (1024, True),
)


def _amd_gemm_workloads(wide_k_8192: bool) -> tuple[tuple[int, int], ...]:
    if wide_k_8192:
        return ((4096, 8192), (8192, 8192))
    return ((4096, 4096), (14336, 5376))


def _match_amd_gemm_prod(
    arch: amd_tuning.AmdArchTuning, shape: tuple[int, bool]
) -> amd_tuning.AmdGemmConfig:
    rows, wide_k_8192 = shape
    in_features = 8192 if wide_k_8192 else 5376
    out_features = 4096 if wide_k_8192 else 14336
    return amd_tuning.match_gemm_config(
        arch, in_features=in_features, rows=rows, out_features=out_features
    )


def build_amd_gemm_rules(
    report: StageReport[tuple[int, bool], amd_tuning.AmdGemmConfig],
) -> tuple[amd_tuning.AmdGemmRule, ...]:
    """Compress winning AMD RDNA4 GEMM configs into minimal ``AmdGemmRule`` rows."""
    std_results = [r for r in report.results if not r.shape[1]]
    wide_k_results = [r for r in report.results if r.shape[1]]
    compressed = compress_rules(std_results, exact_key=lambda _s: 0, range_key=lambda s: s[0])
    rules: list[amd_tuning.AmdGemmRule] = []
    for _, max_rows, cfg in compressed:
        if max_rows is not None:
            rules.append(amd_tuning.AmdGemmRule(max_rows=max_rows, cfg=cfg))
    catchall_cfg = compressed[-1][2] if compressed else report.results[-1].winner
    if wide_k_results:
        wide_k_cfg = wide_k_results[-1].winner
        if wide_k_cfg != catchall_cfg:
            rules.append(amd_tuning.AmdGemmRule(wide_k_8192=True, cfg=wide_k_cfg))
    rules.append(amd_tuning.AmdGemmRule(cfg=catchall_cfg))
    return tuple(rules)


def _validate_amd_gemm_cand(
    target: AcceleratorTarget,
    shape: tuple[int, bool],
    cfg: amd_tuning.AmdGemmConfig,
) -> None:
    base = amd_tuning.resolve_arch_tuning(target)
    if base is None:
        raise ValueError(f"Unsupported AMD target {target}")
    arch_name = resolve_tuning_arch(amd_tuning, target)
    rows, wide_k_8192 = shape
    rule = (
        amd_tuning.AmdGemmRule(wide_k_8192=True, cfg=cfg)
        if wide_k_8192
        else amd_tuning.AmdGemmRule(max_rows=rows, cfg=cfg)
    )
    amd_tuning.validate_tuning(
        replace(base, gemm=replace(base.gemm, rules=(rule, base.gemm.rules[-1]))),
        arch=arch_name,
    )


def _prepare_amd_gemm(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[tuple[int, bool], amd_tuning.AmdGemmConfig]:
    prod = amd_tuning.resolve_arch_tuning(target)
    if prod is None:
        raise ValueError(f"Unsupported AMD target {target}")

    @cache
    def make_be(cfg: amd_tuning.AmdGemmConfig) -> amd_backend.AmdBackend:
        return amd_backend.make_backend(
            replace(prod, gemm=replace(prod.gemm, rules=(amd_tuning.AmdGemmRule(cfg=cfg),)))
        )

    @cache
    def resolve_plan(cfg: amd_tuning.AmdGemmConfig, in_features: int) -> LinearExecutionPlan:
        return make_be(cfg).select_execution_plan(target, in_features=in_features)

    @cache
    def _spill_fixture(m: int, n: int, k: int) -> PreparedInt8Fixture:
        return make_prepared_int8_fixture(
            dev, rows=m, out_features=n, in_features=k, seed=720 + m + n + k
        )

    def spills(_shape: tuple[int, bool], cfg: amd_tuning.AmdGemmConfig) -> int:
        be = make_be(cfg)
        # Probe both short K (seed=0) and long K=4096 with >=64 tiles (accumulator_seed=0x155555 on
        # gfx1201), plus ragged N/K and biased/unbiased variants.
        probe_shapes = [(max(64, cfg.block_m), 512, 256), (max(64, cfg.block_m) + 1, 513, 272)]
        if prod.gemm.use_int8_accumulator_seed:
            probe_shapes.append((max(128, cfg.block_m) * 4, max(256, cfg.block_n) * 16, 4096))
        probes: list[Callable[[], object]] = []
        for m, n, k in probe_shapes:
            fix = _spill_fixture(m, n, k)
            plan = resolve_plan(cfg, k)
            for ops in (fix.operands, fix.bias_operands):
                probes.append(
                    lambda f=fix, o=ops, p=plan: be.launch_prepared_linear(
                        o, logical_dtype=f.dtype, execution_plan=p, target=target
                    )
                )
        return triton_spills(shared_triton.int8_matmul_kernel, probes, include_amd_sgpr=True)

    def runners(
        shape: tuple[int, bool],
    ) -> list[Callable[[amd_tuning.AmdGemmConfig], torch.Tensor]]:
        rows, wide_k_8192 = shape
        out: list[Callable[[amd_tuning.AmdGemmConfig], torch.Tensor]] = []
        for n, k in _amd_gemm_workloads(wide_k_8192):
            fix = make_prepared_int8_fixture(
                dev, rows=rows, out_features=n, in_features=k, seed=200 + rows + n + k
            )

            def _make_runner(
                f: PreparedInt8Fixture = fix, width: int = k
            ) -> Callable[[amd_tuning.AmdGemmConfig], torch.Tensor]:
                def _run(cfg: amd_tuning.AmdGemmConfig) -> torch.Tensor:
                    make_be(cfg).launch_prepared_linear(
                        f.operands,
                        logical_dtype=f.dtype,
                        execution_plan=resolve_plan(cfg, width),
                        target=target,
                    )
                    return f.operands.output

                return _run

            out.append(_make_runner())
        return out

    return StageHarness(runners=runners, spills=spills)


GEMM = register_stage(
    StageDefinition[tuple[int, bool], amd_tuning.AmdGemmConfig](
        stage_id="convrot_int8_linear.gemm",
        backends=("hip",),
        description=(
            "Tune AMD RDNA4 ConvRot INT8 gemm.rules across short/large batches and 8K-wide K "
            "with AMDGPU spill verification."
        ),
        tuning=amd_tuning,
        rules_field="gemm",
        shapes=_AMD_GEMM_SHAPES,
        space=(
            CandidateFamily(
                amd_tuning.AmdGemmConfig,
                axes={
                    "block_m": (16, 32, 64, 128),
                    "block_n": (32, 64, 128, 256),
                    "block_k": (32, 64, 128, 256),
                    "num_warps": (4, 8),
                    "num_stages": Refine((1, 2, 3), coarse=2),
                    "group_m": Refine((0, 8), coarse=8),
                },
                where=(
                    Guard(
                        "accumulator VGPRs/lane <= 128 (RDNA4 wave32 256-VGPR file)",
                        lambda _t, _s, c: (c.block_m * c.block_n) // (32 * c.num_warps) <= 128,
                    ),
                ),
            ),
        ),
        spill_key=lambda _s, c: (
            c.block_m,
            c.block_n,
            c.block_k,
            c.num_warps,
            c.num_stages,
            c.group_m > 0,
        ),
        prod_cfg=_match_amd_gemm_prod,
        build_rules=build_amd_gemm_rules,
        validate_candidate=_validate_amd_gemm_cand,
        prepare=_prepare_amd_gemm,
    )
)
