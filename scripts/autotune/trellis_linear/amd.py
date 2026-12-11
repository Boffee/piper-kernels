"""AMD gfx1200/gfx1201 Model C autotuning stage definitions for ConvRot Trellis W8A8 linear."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from functools import cache

import torch

from piper_kernels._triton.targets import RDNA4_INT8_ACCUMULATOR_SEED, AcceleratorTarget
from piper_kernels.ops._linear._splitk import device_sm_count
from piper_kernels.ops._linear.convrot.trellis._amd import backend as amd_backend
from piper_kernels.ops._linear.convrot.trellis._amd import kernels as amd_kernels
from piper_kernels.ops._linear.convrot.trellis._amd import launch as amd_launch
from piper_kernels.ops._linear.convrot.trellis._amd import tuning as amd_tuning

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
from ._harness import (
    PreparedLinearFixture,
    fixture_plan_inputs,
    make_cached_plan_runner,
    make_prepared_fixture,
)

# (rows, tier) mirroring the 14 rule tiers in _amd/tuning.json:
# - rows <= 384: "div128" (block_size=128/256) vs "non_div128" (block_size=64)
# - rows == 512: "div128" (narrow-N < 4096) vs "catchall" (wide-N & non-div128)
_AMD_GEMM_SHAPES: tuple[tuple[int, str], ...] = (
    *((r, tier) for r in (16, 32, 64, 128, 256, 384) for tier in ("div128", "non_div128")),
    (512, "div128"),
    (512, "catchall"),
)

_AMD_SPLITK_ROW_CUTOFFS: tuple[int, ...] = tuple(
    sorted({a.gemm.splitk_max_rows for a in amd_tuning.ARCH_TUNINGS.values()})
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
    arch: amd_tuning.AmdArchTuning, shape: tuple[int, str]
) -> amd_tuning.AmdGemmTileConfig:
    rows, tier = shape
    block_size = 256 if tier == "div128" else 64
    out_features = 4096 if tier == "catchall" else 2048
    return amd_tuning.match_gemm_tile(
        arch, rows=rows, block_size=block_size, out_features=out_features
    )


def build_amd_gemm_rules(
    report: StageReport[tuple[int, str], amd_tuning.AmdGemmTileConfig],
) -> tuple[amd_tuning.AmdGemmTileRule, ...]:
    """Compress winning AMD WMMA tile configs into minimal ordered ``AmdGemmTileRule`` rows."""
    finite_res = [r for r in report.results if r.shape[0] <= 384]
    max_finite_m = max((r.shape[0] for r in finite_res), default=384)
    compressed = compress_rules(finite_res, exact_key=lambda s: s[1], range_key=lambda s: s[0])
    finite_rules = [
        amd_tuning.AmdGemmTileRule(
            max_rows=max_finite_m if bound is None else bound,
            div128=(tier == "div128"),
            cfg=cfg,
        )
        for tier, bound, cfg in compressed
    ]
    finite_rules.sort(key=lambda r: (r.max_rows or 0, not bool(r.div128)))

    by_shape = {r.shape: r.winner for r in report.results}
    catchall_cfg = by_shape.get((512, "catchall"), report.results[-1].winner)
    narrow_cfg = by_shape.get((512, "div128"))
    tail_rules: list[amd_tuning.AmdGemmTileRule] = []
    if narrow_cfg is not None and narrow_cfg != catchall_cfg:
        tail_rules.append(
            amd_tuning.AmdGemmTileRule(div128=True, max_out_features_lt=4096, cfg=narrow_cfg)
        )
    tail_rules.append(amd_tuning.AmdGemmTileRule(cfg=catchall_cfg))
    return (*finite_rules, *tail_rules)


def _validate_amd_gemm_cand(
    target: AcceleratorTarget,
    shape: tuple[int, str],
    cfg: amd_tuning.AmdGemmTileConfig,
) -> None:
    base = amd_tuning.resolve_arch_tuning(target)
    if base is None:
        raise ValueError(f"Unsupported AMD target {target}")
    arch_name = resolve_tuning_arch(amd_tuning, target)
    rows, tier = shape
    if tier == "catchall":
        rules = (amd_tuning.AmdGemmTileRule(cfg=cfg),)
    elif rows <= 384:
        rules = (
            amd_tuning.AmdGemmTileRule(max_rows=rows, div128=(tier == "div128"), cfg=cfg),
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


def _amd_gemm_workloads(rows: int, tier: str) -> tuple[tuple[int, int, int], ...]:
    if tier == "catchall":
        return (
            (8192, 4096, 256),
            (4096, 8192, 256),
            (4096, 4096, 256),
            (4096, 4096, 64),
        )
    if tier == "div128":
        if rows > 384:
            # Matches the narrow-N (out_features < 4096) div128 rule tier.
            return ((2048, 4096, 256), (2048, 8192, 256), (2048, 4096, 128))
        # Ordered with square (4096, 4096, 256) at anchor index len // 2.
        # (2048, 8192, 256) exercises M<=32 Split-K alongside square, wide-N, and bs=128.
        return (
            (2048, 8192, 256),
            (8192, 4096, 256),
            (4096, 4096, 256),
            (4096, 4096, 128),
        )
    # Ordered with square (4096, 4096, 64) at anchor index len // 2.
    return ((8192, 4096, 64), (4096, 4096, 64), (2048, 8192, 64))


def _prepare_amd_gemm(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[tuple[int, str], amd_tuning.AmdGemmTileConfig]:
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

    spill_fixtures: dict[int, PreparedLinearFixture] = {
        bs: make_prepared_fixture(
            dev, rows=64, out_features=1024, in_features=2048, block_size=bs, seed=710 + bs
        )
        for bs in (256, 128, 64)
    }

    def spills(shape: tuple[int, str], cfg: amd_tuning.AmdGemmTileConfig) -> int:
        rows, tier = shape
        # Probe every block_size, split_k, and accumulator_seed specialization reachable by this
        # rule tier (including k_chunks=4 bs=256 on catchall, write_raw_int32 split_k=2 for small M,
        # and RDNA4_INT8_ACCUMULATOR_SEED on gfx1201 K>=4096 workloads).
        block_sizes = (
            (256, 64) if tier == "catchall" else ((256, 128) if tier == "div128" else (64,))
        )
        split_ks = (1, 2) if rows <= prod.gemm.splitk_max_rows else (1,)
        seeds = (0, RDNA4_INT8_ACCUMULATOR_SEED) if prod.gemm.use_int8_accumulator_seed else (0,)
        probes: list[Callable[[], object]] = []
        for bs in block_sizes:
            fix = spill_fixtures[bs]
            for sk in split_ks:
                for seed in seeds:
                    spec = amd_launch.AmdGemmLaunch(
                        block_m=cfg.block_m,
                        block_n=cfg.block_n,
                        warps_m=cfg.warps_m,
                        num_warps=cfg.num_warps,
                        block_k=cfg.block_k,
                        split_k=sk,
                        group_m=0 if sk > 1 else cfg.group_m,
                        num_stages=cfg.num_stages,
                        evict_b=cfg.evict_b,
                        accumulator_seed=seed,
                    )
                    probes.append(
                        lambda f=fix, s=spec: amd_launch.launch_gemm(
                            f.input_qdata,
                            f.input_scale,
                            f.bitstreams,
                            f.block_scales,
                            f.scale,
                            f.row_offsets,
                            None,
                            f.output,
                            spec=s,
                        )
                    )
        return triton_spills(amd_kernels.trellis_gluon_w8a8_kernel, probes, include_amd_sgpr=True)

    def runners(
        shape: tuple[int, str],
    ) -> list[Callable[[amd_tuning.AmdGemmTileConfig], torch.Tensor]]:
        rows, tier = shape
        out: list[Callable[[amd_tuning.AmdGemmTileConfig], torch.Tensor]] = []
        for n, k, bs in _amd_gemm_workloads(rows, tier):
            fix = make_prepared_fixture(
                dev,
                rows=rows,
                out_features=n,
                in_features=k,
                block_size=bs,
                seed=200 + rows + n + k + bs,
            )
            inp = fixture_plan_inputs(target, fix, num_sms=num_sms)
            out.append(make_cached_plan_runner(make_be, fix, inp, label="AMD GEMM"))
        return out

    return StageHarness(runners=runners, spills=spills)


GEMM = register_stage(
    StageDefinition[tuple[int, str], amd_tuning.AmdGemmTileConfig](
        stage_id="trellis_linear.gemm",
        backends=("hip",),
        description=(
            "Tune AMD gemm.rules across M=16..512 and div128/non_div128/catchall with spill checks."
        ),
        tuning=amd_tuning,
        rules_field="gemm",
        shapes=_AMD_GEMM_SHAPES,
        space=(
            CandidateFamily(
                amd_tuning.AmdGemmTileConfig,
                axes={
                    "block_m": (16, 32, 64, 128, 256, 512),
                    "block_n": (32, 64, 128, 256),
                    ("num_warps", "warps_m"): (
                        (4, 1),
                        (4, 2),
                        (8, 1),
                        (8, 2),
                        (8, 4),
                        (16, 4),
                        (16, 8),
                        (32, 8),
                        (32, 16),
                    ),
                    "block_k": (64, 128),
                    "num_stages": (1, 2),
                    "evict_b": Refine((False, True), coarse=False),
                    "group_m": Refine((0, 4, 8), coarse=0),
                },
                where=(
                    Guard(
                        "block_m <= rows (avoid zero-padded dummy M-tiles)",
                        lambda _t, s, c: c.block_m <= s[0],
                    ),
                    Guard(
                        "block_k <= 64 when bs=64 can match (block_size // block_k >= 1)",
                        lambda _t, s, c: s[1] == "div128" or c.block_k <= 64,
                    ),
                    Guard(
                        "accumulator VGPRs/lane <= 64 (RDNA4 wave32 256-VGPR file; >=128 spills)",
                        lambda _t, _s, c: (c.block_m * c.block_n) // (32 * c.num_warps) <= 64,
                    ),
                ),
            ),
        ),
        spill_key=lambda s, c: (
            s[1],
            tuple(s[0] <= cutoff for cutoff in _AMD_SPLITK_ROW_CUTOFFS),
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
        out: list[Callable[[amd_tuning.AmdGemvBoundaryConfig], torch.Tensor]] = []
        for m in (2, 4, 6, 8):
            fix = make_prepared_fixture(
                dev,
                rows=m,
                out_features=n,
                in_features=k,
                block_size=bs,
                seed=400 + m + bs + n + k,
            )
            inp = fixture_plan_inputs(target, fix, num_sms=num_sms)
            out.append(
                make_cached_plan_runner(
                    lambda cfg, _bs=bs: make_be(_bs, cfg), fix, inp, label="AMD GEMV"
                )
            )
        return out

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
        coarse_anchor_only=False,
    )
)
