"""AMD gfx1200/gfx1201 Model C autotuning stage definitions for ConvRot Trellis W8A8 linear."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from functools import cache

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops._linear._splitk import device_sm_count
from piper_kernels.ops._linear.convrot.trellis._amd import backend as amd_backend
from piper_kernels.ops._linear.convrot.trellis._amd import kernels as amd_kernels
from piper_kernels.ops._linear.convrot.trellis._amd import tuning as amd_tuning
from piper_kernels.ops._linear.convrot.trellis.contracts import LinearPlanInputs

from ..engine import (
    CandidateFamily,
    Refine,
    StageDefinition,
    StageHarness,
    StageReport,
    compress_rules,
    register_stage,
    resolve_tuning_arch,
    triton_spills,
)
from ._harness import PreparedLinearFixture, fixture_plan_inputs, make_prepared_fixture

# (rows, div128, is_catchall) mirroring the 14 rule tiers in _amd/tuning.json:
# - rows <= 384: split by div128 (block_size=256 vs block_size=64)
# - rows == 512: narrow-N div128=True (N < 4096) vs catch-all (wide-N / div128=False)
_AMD_GEMM_SHAPES: tuple[tuple[int, bool, bool], ...] = (
    *((r, div128, False) for r in (16, 32, 64, 128, 256, 384) for div128 in (True, False)),
    (512, True, False),
    (512, False, True),
)

# (block_size, out_features, in_features) regimes for the AMD GEMV vs WMMA GEMM max_rows crossover.
_AMD_GEMV_SHAPES: tuple[tuple[int, int, int], ...] = (
    (256, 2048, 512),
    (256, 4096, 1024),
    (256, 4096, 4096),
    (128, 2048, 4096),
    (128, 4096, 4096),
    (128, 8192, 4096),
    (64, 2048, 4096),
    (64, 4096, 4096),
)


# ---------------------------------------------------------------------------
# AMD LDS W8A8 WMMA GEMM (writable -> gemm.rules)
# ---------------------------------------------------------------------------


def _match_amd_gemm_prod(
    arch: amd_tuning.AmdArchTuning, shape: tuple[int, bool, bool]
) -> amd_tuning.AmdGemmTileConfig:
    rows, div128, is_catchall = shape
    block_size = 256 if div128 else 64
    out_features = 4096 if is_catchall else 2048
    return amd_tuning.match_gemm_tile(
        arch, rows=rows, block_size=block_size, out_features=out_features
    )


def build_amd_gemm_rules(
    report: StageReport[tuple[int, bool, bool], amd_tuning.AmdGemmTileConfig],
) -> tuple[amd_tuning.AmdGemmTileRule, ...]:
    """Compress winning AMD WMMA tile configs into minimal ordered ``AmdGemmTileRule`` rows."""
    finite_res = [r for r in report.results if r.shape[0] <= 384]
    max_finite_m = max((r.shape[0] for r in finite_res), default=384)
    compressed = compress_rules(finite_res, exact_key=lambda s: s[1], range_key=lambda s: s[0])
    finite_rules = [
        amd_tuning.AmdGemmTileRule(
            max_rows=max_finite_m if bound is None else bound,
            div128=div128,
            cfg=cfg,
        )
        for div128, bound, cfg in compressed
    ]
    finite_rules.sort(key=lambda r: (r.max_rows or 0, not bool(r.div128)))

    by_shape = {r.shape: r.winner for r in report.results}
    catchall_cfg = by_shape.get((512, False, True), report.results[-1].winner)
    narrow_cfg = by_shape.get((512, True, False))
    tail_rules: list[amd_tuning.AmdGemmTileRule] = []
    if narrow_cfg is not None and narrow_cfg != catchall_cfg:
        tail_rules.append(
            amd_tuning.AmdGemmTileRule(div128=True, max_out_features_lt=4096, cfg=narrow_cfg)
        )
    tail_rules.append(amd_tuning.AmdGemmTileRule(cfg=catchall_cfg))
    return (*finite_rules, *tail_rules)


def _validate_amd_gemm_cand(
    target: AcceleratorTarget,
    shape: tuple[int, bool, bool],
    cfg: amd_tuning.AmdGemmTileConfig,
) -> None:
    base = amd_tuning.resolve_arch_tuning(target)
    if base is None:
        raise ValueError(f"Unsupported AMD target {target}")
    arch_name = resolve_tuning_arch(amd_tuning, target)
    rows, div128, is_catchall = shape
    if is_catchall:
        rules = (amd_tuning.AmdGemmTileRule(cfg=cfg),)
    elif rows <= 384:
        rules = (
            amd_tuning.AmdGemmTileRule(max_rows=rows, div128=div128, cfg=cfg),
            base.gemm.rules[-1],
        )
    else:
        rules = (
            amd_tuning.AmdGemmTileRule(div128=True, max_out_features_lt=4096, cfg=cfg),
            base.gemm.rules[-1],
        )
    amd_tuning.validate_tuning(
        replace(base, gemm=replace(base.gemm, rules=rules)),
        arch=arch_name,
    )


def _amd_gemm_workloads(shape: tuple[int, bool, bool]) -> tuple[tuple[int, int, int], ...]:
    _rows, div128, is_catchall = shape
    if is_catchall:
        return ((4096, 4096, 256), (4096, 4096, 64), (8192, 4096, 256))
    if div128:
        return ((2048, 4096, 256), (2048, 8192, 256), (2048, 4096, 128))
    return ((4096, 4096, 64), (4096, 8192, 64))


def _prepare_amd_gemm(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[tuple[int, bool, bool], amd_tuning.AmdGemmTileConfig]:
    prod = amd_tuning.resolve_arch_tuning(target)
    if prod is None:
        raise ValueError(f"Unsupported AMD target {target}")
    num_sms = max(1, device_sm_count(dev))

    @cache
    def make_be(cfg: amd_tuning.AmdGemmTileConfig) -> amd_backend.AmdBackend:
        return amd_backend.make_backend(
            replace(
                prod,
                gemm=replace(prod.gemm, rules=(amd_tuning.AmdGemmTileRule(cfg=cfg),)),
            )
        )

    spill_fixtures: dict[bool, PreparedLinearFixture] = {
        True: make_prepared_fixture(
            dev, rows=64, out_features=1024, in_features=2048, block_size=256, seed=710
        ),
        False: make_prepared_fixture(
            dev, rows=64, out_features=1024, in_features=2048, block_size=64, seed=711
        ),
    }

    def spills(shape: tuple[int, bool, bool], cfg: amd_tuning.AmdGemmTileConfig) -> int:
        div128 = shape[1] and not shape[2]
        fix = spill_fixtures[div128]
        inp = fixture_plan_inputs(target, fix, num_sms=num_sms)
        plan = make_be(cfg).plan_prepared(inp)
        if plan.kernel is None:
            raise RuntimeError(f"AMD GEMM candidate {cfg} did not plan for spill probe")
        kernel_fn = plan.kernel.launch
        return triton_spills(
            amd_kernels.trellis_gluon_w8a8_kernel,
            lambda: kernel_fn(
                fix.input_qdata,
                fix.input_scale,
                fix.bitstreams,
                fix.block_scales,
                fix.scale,
                fix.row_offsets,
                None,
                fix.output,
            ),
        )

    def runners(
        shape: tuple[int, bool, bool],
    ) -> list[Callable[[amd_tuning.AmdGemmTileConfig], torch.Tensor]]:
        rows = shape[0]
        pairs = [
            (
                fix := make_prepared_fixture(
                    dev,
                    rows=rows,
                    out_features=n,
                    in_features=k,
                    block_size=bs,
                    seed=200 + rows + n + k + bs,
                ),
                fixture_plan_inputs(target, fix, num_sms=num_sms),
            )
            for n, k, bs in _amd_gemm_workloads(shape)
        ]

        def _make_run(
            fix: PreparedLinearFixture, inp: LinearPlanInputs
        ) -> Callable[[amd_tuning.AmdGemmTileConfig], torch.Tensor]:
            def _run(cfg: amd_tuning.AmdGemmTileConfig) -> torch.Tensor:
                plan = make_be(cfg).plan_prepared(inp)
                if plan.kernel is None:
                    raise RuntimeError(f"AMD GEMM candidate {cfg} did not plan for {inp}")
                plan.kernel.launch(
                    fix.input_qdata,
                    fix.input_scale,
                    fix.bitstreams,
                    fix.block_scales,
                    fix.scale,
                    fix.row_offsets,
                    None,
                    fix.output,
                )
                return fix.output

            return _run

        return [_make_run(fix, inp) for fix, inp in pairs]

    return StageHarness(runners=runners, spills=spills)


GEMM = register_stage(
    StageDefinition[tuple[int, bool, bool], amd_tuning.AmdGemmTileConfig](
        stage_id="trellis_linear.gemm",
        backends=("hip",),
        description=(
            "Tune AMD gemm.rules across M=16..512 and div128/non-div128 regimes with spill checks."
        ),
        tuning=amd_tuning,
        rules_field="gemm",
        shapes=_AMD_GEMM_SHAPES,
        space=(
            CandidateFamily(
                amd_tuning.AmdGemmTileConfig,
                axes={
                    "block_m": lambda _t, s: (
                        (16,)
                        if s[0] <= 16
                        else (
                            (16, 32)
                            if s[0] <= 32
                            else (
                                (32, 64)
                                if s[0] <= 64
                                else (
                                    (64, 128)
                                    if s[0] <= 128
                                    else ((128, 256) if s[0] <= 384 else (256, 512))
                                )
                            )
                        )
                    ),
                    "block_n": (32, 64, 128),
                    ("num_warps", "warps_m"): (
                        (4, 1),
                        (4, 2),
                        (8, 2),
                        (8, 4),
                        (16, 4),
                        (16, 8),
                        (32, 16),
                    ),
                    "block_k": lambda _t, s: (128,) if (s[1] and not s[2]) else (64,),
                    "num_stages": lambda _t, s: (1,) if s[2] else (1, 2),
                    "evict_b": Refine((False, True), coarse=lambda _t, s, _v: s[0] <= 64),
                    "group_m": Refine(
                        (0, 4, 8),
                        coarse=lambda _t, s, _v: 0 if s[0] <= 64 else (4 if s[0] <= 384 else 8),
                    ),
                },
            ),
        ),
        spill_key=lambda s, c: (
            s[1] and not s[2],
            c.block_m,
            c.block_n,
            c.warps_m,
            c.num_warps,
            c.block_k,
            c.num_stages,
            c.evict_b,
            c.group_m > 0,
        ),
        prod_cfg=_match_amd_gemm_prod,
        build_rules=build_amd_gemm_rules,
        validate_candidate=_validate_amd_gemm_cand,
        prepare=_prepare_amd_gemm,
    )
)


# ---------------------------------------------------------------------------
# AMD GEMV vs WMMA GEMM batch crossover (report-only -> gemv.rules)
# ---------------------------------------------------------------------------


def _match_amd_gemv_prod(
    arch: amd_tuning.AmdArchTuning, shape: tuple[int, int, int]
) -> amd_tuning.AmdGemvBoundaryConfig:
    bs, n, k = shape
    return amd_tuning.AmdGemvBoundaryConfig(
        max_rows=amd_tuning.match_gemv_max_rows(arch, out_features=n, in_features=k, block_size=bs)
    )


def _validate_amd_gemv_cand(
    target: AcceleratorTarget,
    shape: tuple[int, int, int],
    cfg: amd_tuning.AmdGemvBoundaryConfig,
) -> None:
    base = amd_tuning.resolve_arch_tuning(target)
    if base is None:
        raise ValueError(f"Unsupported AMD target {target}")
    arch_name = resolve_tuning_arch(amd_tuning, target)
    rule = amd_tuning.AmdGemvMaxRowsRule(block_size=shape[0], cfg=cfg)
    amd_tuning.validate_tuning(
        replace(base, gemv=replace(base.gemv, rules=(rule,))),
        arch=arch_name,
    )


def _prepare_amd_gemv(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[tuple[int, int, int], amd_tuning.AmdGemvBoundaryConfig]:
    prod = amd_tuning.resolve_arch_tuning(target)
    if prod is None:
        raise ValueError(f"Unsupported AMD target {target}")
    num_sms = max(1, device_sm_count(dev))

    @cache
    def make_be(bs: int, cfg: amd_tuning.AmdGemvBoundaryConfig) -> amd_backend.AmdBackend:
        return amd_backend.make_backend(
            replace(
                prod,
                gemv=replace(
                    prod.gemv,
                    rules=(amd_tuning.AmdGemvMaxRowsRule(block_size=bs, cfg=cfg),),
                ),
            )
        )

    def runners(
        shape: tuple[int, int, int],
    ) -> list[Callable[[amd_tuning.AmdGemvBoundaryConfig], torch.Tensor]]:
        bs, n, k = shape
        pairs = [
            (
                fix := make_prepared_fixture(
                    dev,
                    rows=m,
                    out_features=n,
                    in_features=k,
                    block_size=bs,
                    seed=400 + m + bs + n + k,
                ),
                fixture_plan_inputs(target, fix, num_sms=num_sms),
            )
            for m in (2, 4, 6, 8)
        ]

        def _make_run(
            fix: PreparedLinearFixture, inp: LinearPlanInputs
        ) -> Callable[[amd_tuning.AmdGemvBoundaryConfig], torch.Tensor]:
            def _run(cfg: amd_tuning.AmdGemvBoundaryConfig) -> torch.Tensor:
                plan = make_be(bs, cfg).plan_prepared(inp)
                if plan.kernel is None:
                    raise RuntimeError(f"AMD GEMV boundary {cfg} did not plan for {inp}")
                plan.kernel.launch(
                    fix.input_qdata,
                    fix.input_scale,
                    fix.bitstreams,
                    fix.block_scales,
                    fix.scale,
                    fix.row_offsets,
                    None,
                    fix.output,
                )
                return fix.output

            return _run

        return [_make_run(fix, inp) for fix, inp in pairs]

    return StageHarness(runners=runners)


GEMV = register_stage(
    StageDefinition(
        stage_id="trellis_linear.gemv",
        backends=("hip",),
        description=(
            "Tune AMD gemv.rules GEMV vs WMMA GEMM max_rows crossover across bs=64/128/256."
        ),
        tuning=amd_tuning,
        rules_field=None,
        shapes=_AMD_GEMV_SHAPES,
        space=(
            CandidateFamily(
                amd_tuning.AmdGemvBoundaryConfig,
                axes={"max_rows": (1, 2, 4, 8)},
            ),
        ),
        prod_cfg=_match_amd_gemv_prod,
        validate_candidate=_validate_amd_gemv_cand,
        prepare=_prepare_amd_gemv,
    )
)
