"""NVIDIA SM80+ Model C autotuning stage definitions for ConvRot Trellis W8A8 linear."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import cache

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops._linear._splitk import device_sm_count
from piper_kernels.ops._linear.convrot.trellis._nvidia import backend as nv_backend
from piper_kernels.ops._linear.convrot.trellis._nvidia import kernels as nv_kernels
from piper_kernels.ops._linear.convrot.trellis._nvidia import launch as nv_launch
from piper_kernels.ops._linear.convrot.trellis._nvidia import tuning as nv_tuning
from piper_kernels.ops._linear.convrot.trellis.contracts import LinearPlanInputs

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
from ._harness import PreparedLinearFixture, fixture_plan_inputs, make_prepared_fixture

# Representative LLM GEMM projections: square, wide-N gate+up, wide-K down, and bs=128 large.
_NVIDIA_GEMM_WORKLOADS: tuple[tuple[int, int, int], ...] = (
    (4096, 4096, 256),
    (12288, 4096, 256),
    (4096, 12288, 256),
    (8192, 8192, 128),
)
_NVIDIA_GEMM_SHAPES: tuple[int, ...] = (16, 32, 64, 128, 256)

# Decode GEMV sweep shapes: (block_size, rows, out_features, in_features) covering low/mid/high-N
# and narrow/wide-K regimes to inform the follow-up declarative gemv.rules table.
_NVIDIA_GEMV_SHAPES: tuple[tuple[int, int, int, int], ...] = tuple(
    (256, m, n, k)
    for n, k in (
        (1024, 4096),
        (4096, 4096),
        (4096, 8192),
        (12288, 4096),
        (12288, 8192),
    )
    for m in (1, 2, 4, 8)
) + tuple((128, m, n, 4096) for n in (1024, 4096, 12288) for m in (1, 4, 8))


# ---------------------------------------------------------------------------
# NVIDIA SMEM W8A8 mma_v2 GEMM (writable -> gemm.rules)
# ---------------------------------------------------------------------------


def _match_nv_gemm_prod(
    arch: nv_tuning.NvidiaArchTuning, rows: int
) -> nv_tuning.NvidiaGemmRegimeConfig:
    return next(r.cfg for r in arch.gemm.rules if rows <= r.max_rows)


def build_nvidia_gemm_rules(
    report: StageReport[int, nv_tuning.NvidiaGemmRegimeConfig],
) -> tuple[nv_tuning.NvidiaGemmRule, ...]:
    """Compress winning batch-regime GEMM configs into monotonic ``NvidiaGemmRule`` rows."""
    rows = compress_rules(report.results, exact_key=lambda _s: 0, range_key=lambda s: s)
    max_rows = max(r.shape for r in report.results)
    return tuple(
        nv_tuning.NvidiaGemmRule(max_rows=max_rows if bound is None else bound, cfg=cfg)
        for _, bound, cfg in rows
    )


def _validate_nv_gemm_cand(
    target: AcceleratorTarget,
    rows: int,
    cfg: nv_tuning.NvidiaGemmRegimeConfig,
) -> None:
    base = nv_tuning.resolve_arch_tuning(target)
    if base is None:
        raise ValueError(f"Unsupported NVIDIA target {target}")
    arch_name = resolve_tuning_arch(nv_tuning, target)
    rule = nv_tuning.NvidiaGemmRule(max_rows=max(rows, base.gemm.max_rows), cfg=cfg)
    nv_tuning.validate_tuning(
        replace(base, gemm=replace(base.gemm, rules=(rule,))),
        arch=arch_name,
    )


def _prepare_nv_gemm(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[int, nv_tuning.NvidiaGemmRegimeConfig]:
    prod = nv_tuning.resolve_arch_tuning(target)
    if prod is None:
        raise ValueError(f"Unsupported NVIDIA target {target}")
    num_sms = max(1, device_sm_count(dev))

    @cache
    def make_be(cfg: nv_tuning.NvidiaGemmRegimeConfig) -> nv_backend.NvidiaBackend:
        # Force all batch regimes up to gemm.max_rows onto the GEMM kernel during sweeping.
        rule = nv_tuning.NvidiaGemmRule(max_rows=prod.gemm.max_rows, cfg=cfg)
        return nv_backend.make_backend(
            replace(
                prod,
                gemm=replace(prod.gemm, rules=(rule,), l2_small_weight_max_rows=None),
            )
        )

    spill_fixtures: dict[int, PreparedLinearFixture] = {
        bs: make_prepared_fixture(
            dev, rows=64, out_features=1024, in_features=2048, block_size=bs, seed=700 + bs
        )
        for bs in (256, 128)
    }

    def spills(_rows: int, cfg: nv_tuning.NvidiaGemmRegimeConfig) -> int:
        probes: list[Callable[[], object]] = []
        split_ks = (1, 2) if cfg.max_split_k > 1 else (1,)
        for bs, fix in spill_fixtures.items():
            maxnreg = prod.gemm.bs256_maxnreg if bs == 256 else None
            for sk in split_ks:
                spec = nv_launch.NvidiaGemmLaunch(
                    block_m=cfg.block_m,
                    block_n=cfg.block_n,
                    block_k=128,
                    warps_m=cfg.warps_m,
                    warps_n=cfg.warps_n,
                    split_k=sk,
                    maxnreg=maxnreg,
                )
                probes.append(
                    lambda f=fix, s=spec: nv_launch.launch_gemm(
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
        return triton_spills(nv_kernels.trellis_gluon_w8a8_kernel, probes)

    def runners(rows: int) -> list[Callable[[nv_tuning.NvidiaGemmRegimeConfig], torch.Tensor]]:
        pairs = [
            (
                fix := make_prepared_fixture(
                    dev,
                    rows=rows,
                    out_features=n,
                    in_features=k,
                    block_size=bs,
                    seed=100 + rows + n + k + bs,
                ),
                fixture_plan_inputs(target, fix, num_sms=num_sms),
            )
            for n, k, bs in _NVIDIA_GEMM_WORKLOADS
        ]

        def _make_run(
            fix: PreparedLinearFixture, inp: LinearPlanInputs
        ) -> Callable[[nv_tuning.NvidiaGemmRegimeConfig], torch.Tensor]:
            def _run(cfg: nv_tuning.NvidiaGemmRegimeConfig) -> torch.Tensor:
                plan = make_be(cfg).plan_prepared(inp)
                if plan.kernel is None:
                    raise RuntimeError(f"NVIDIA GEMM candidate {cfg} did not plan for {inp}")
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
    StageDefinition[int, nv_tuning.NvidiaGemmRegimeConfig](
        stage_id="trellis_linear.gemm",
        backends=("cuda",),
        description=(
            "Tune NVIDIA gemm.rules across M=16..256 and 4 LLM shapes with bs=256/128 ptxas spills."
        ),
        tuning=nv_tuning,
        rules_field="gemm",
        shapes=_NVIDIA_GEMM_SHAPES,
        space=(
            CandidateFamily(
                nv_tuning.NvidiaGemmRegimeConfig,
                axes={
                    "block_m": lambda _t, m: (
                        (16,)
                        if m <= 16
                        else ((16, 32) if m <= 32 else ((32, 64) if m <= 64 else (64, 128)))
                    ),
                    "block_n": (32, 64, 128),
                    "warps_m": (1, 2, 4),
                    "warps_n": (2, 4),
                    "cta_mult": Refine(
                        (1, 2, 3, 4, 8),
                        coarse=lambda _t, m, _v: (
                            8 if m <= 16 else (4 if m <= 32 else (3 if m <= 64 else 1))
                        ),
                    ),
                    "max_split_k": Refine(
                        (1, 2, 4, 8),
                        coarse=lambda _t, m, _v: 8 if m <= 16 else (4 if m <= 64 else 2),
                    ),
                    "max_part_bytes": Refine(
                        (16 * 1024 * 1024, 32 * 1024 * 1024),
                        coarse=lambda _t, m, _v: 32 * 1024 * 1024 if m == 64 else 16 * 1024 * 1024,
                    ),
                },
                where=(
                    Guard(
                        "total warps in 4..16 (optimal SMEM/occupancy envelope)",
                        lambda _t, _m, c: 4 <= c.warps_m * c.warps_n <= 16,
                    ),
                ),
            ),
        ),
        spill_key=lambda _m, c: (c.block_m, c.block_n, c.warps_m, c.warps_n, c.max_split_k > 1),
        prod_cfg=_match_nv_gemm_prod,
        build_rules=build_nvidia_gemm_rules,
        validate_candidate=_validate_nv_gemm_cand,
        prepare=_prepare_nv_gemm,
    )
)


# ---------------------------------------------------------------------------
# NVIDIA dp4a W8A8 GEMV (report-only sweep to design clean gemv.rules)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class NvidiaGemvCandidate:
    """Candidate leaf knobs for NVIDIA ``dp4a`` W8A8 GEMV exploration."""

    warps_n: int
    rows_per_warp: int
    warps_k: int
    split_k: int
    maxnreg: int | None = None


def _canonical_nv_sms(arch: nv_tuning.NvidiaArchTuning) -> int:
    if arch.use_pdl:
        return 170 if arch.scratch.tma_large_weight_decoded_bytes is not None else 48
    if arch.gemv.max_rpw_bs128 == 2:
        return 128
    return 108


def _match_nv_gemv_prod(
    arch: nv_tuning.NvidiaArchTuning, shape: tuple[int, int, int, int]
) -> NvidiaGemvCandidate:
    bs, rows, n, k = shape
    inp = LinearPlanInputs(
        target=AcceleratorTarget("cuda", "sm120" if arch.use_pdl else "sm80"),
        rows=rows,
        out_features=n,
        in_features=k,
        block_size=bs,
        num_sms=_canonical_nv_sms(arch),
    )
    plan = nv_backend.make_backend(arch).plan_prepared(inp)
    if plan.kernel is None or not isinstance(plan.kernel.config, nv_launch.NvidiaGemvLaunch):
        raise RuntimeError(f"Production NVIDIA GEMV failed to plan for {shape}")
    spec = plan.kernel.config
    return NvidiaGemvCandidate(
        warps_n=spec.warps_n,
        rows_per_warp=spec.rows_per_warp,
        warps_k=spec.warps_k,
        split_k=spec.split_k,
        maxnreg=spec.maxnreg,
    )


def _validate_nv_gemv_cand(
    _target: AcceleratorTarget,
    shape: tuple[int, int, int, int],
    cfg: NvidiaGemvCandidate,
) -> None:
    bs, _rows, _n, k = shape
    bpr = k // bs
    if cfg.warps_n not in (1, 2) or cfg.rows_per_warp not in (1, 2, 4):
        raise ValueError(f"Invalid GEMV warp/rpw shape {cfg}")
    if cfg.warps_k not in (1, 2, 4, 8, 16) or cfg.split_k not in (1, 2, 4, 8):
        raise ValueError(f"Invalid GEMV warps_k/split_k {cfg}")
    if cfg.warps_k > 1 and (
        cfg.warps_n != 1 or cfg.rows_per_warp != 1 or bpr % cfg.warps_k != 0 or bpr < cfg.warps_k
    ):
        raise ValueError(f"K-parallel GEMV requires warps_n=1, rpw=1, bpr%warps_k==0: {cfg}")
    if cfg.split_k > 1 and (cfg.warps_n != 1 or (bpr // cfg.warps_k) < cfg.split_k):
        raise ValueError(f"Split-K GEMV requires warps_n=1 and enough K blocks: {cfg}")
    if cfg.maxnreg is not None and not 32 <= cfg.maxnreg <= 255:
        raise ValueError(f"Invalid maxnreg={cfg.maxnreg}")


def _prepare_nv_gemv(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[tuple[int, int, int, int], NvidiaGemvCandidate]:
    prod = nv_tuning.resolve_arch_tuning(target)
    if prod is None:
        raise ValueError(f"Unsupported NVIDIA target {target}")

    def _to_launch(rows: int, cfg: NvidiaGemvCandidate) -> nv_launch.NvidiaGemvLaunch:
        num_warps = cfg.warps_k if cfg.warps_k > 1 else cfg.warps_n
        return nv_launch.NvidiaGemvLaunch(
            block_m=rows,
            block_k=128,
            num_warps=num_warps,
            rows_per_warp=cfg.rows_per_warp,
            split_k=cfg.split_k,
            warps_k=cfg.warps_k,
            maxnreg=cfg.maxnreg,
            use_pdl=prod.use_pdl,
        )

    @cache
    def _spill_fixture(bs: int, rows: int) -> PreparedLinearFixture:
        return make_prepared_fixture(
            dev, rows=rows, out_features=1024, in_features=4096, block_size=bs, seed=900 + bs + rows
        )

    def spills(shape: tuple[int, int, int, int], cfg: NvidiaGemvCandidate) -> int:
        bs, rows, _, _ = shape
        fix = _spill_fixture(bs, rows)
        spec = _to_launch(rows, cfg)
        return triton_spills(
            nv_kernels.trellis_dp4a_w8a8_gemv_kernel,
            lambda: nv_launch.launch_gemv(
                fix.input_qdata,
                fix.input_scale,
                fix.bitstreams,
                fix.block_scales,
                fix.scale,
                fix.row_offsets,
                None,
                fix.output,
                spec=spec,
            ),
        )

    def runners(
        shape: tuple[int, int, int, int],
    ) -> list[Callable[[NvidiaGemvCandidate], torch.Tensor]]:
        bs, rows, n, k = shape
        fix = make_prepared_fixture(
            dev, rows=rows, out_features=n, in_features=k, block_size=bs, seed=300 + bs + rows + n
        )

        def _run(cfg: NvidiaGemvCandidate) -> torch.Tensor:
            nv_launch.launch_gemv(
                fix.input_qdata,
                fix.input_scale,
                fix.bitstreams,
                fix.block_scales,
                fix.scale,
                fix.row_offsets,
                None,
                fix.output,
                spec=_to_launch(rows, cfg),
            )
            return fix.output

        return [_run]

    return StageHarness(runners=runners, spills=spills)


GEMV = register_stage(
    StageDefinition(
        stage_id="trellis_linear.gemv",
        backends=("cuda",),
        description=(
            "Sweep NVIDIA dp4a GEMV (warps_n, rpw, warps_k, split_k, maxnreg) with ptxas spills."
        ),
        tuning=nv_tuning,
        rules_field=None,
        shapes=_NVIDIA_GEMV_SHAPES,
        space=(
            CandidateFamily(
                NvidiaGemvCandidate,
                name="NvidiaGemvCandidate[row_parallel]",
                axes={
                    "warps_n": (1, 2),
                    "rows_per_warp": (1, 2, 4),
                    "warps_k": 1,
                    "split_k": Refine((1, 2, 4), coarse=1),
                    "maxnreg": Refine((None, 64, 80, 96), coarse=None),
                },
                where=(
                    Guard(
                        "block_n = warps_n * rows_per_warp <= 4 and split_k requires warps_n == 1",
                        lambda _t, _s, c: (
                            c.warps_n * c.rows_per_warp <= 4 and (c.split_k == 1 or c.warps_n == 1)
                        ),
                    ),
                ),
            ),
            CandidateFamily(
                NvidiaGemvCandidate,
                name="NvidiaGemvCandidate[k_parallel]",
                when=Guard(
                    "K-parallel warps target low/mid-N (<= 4096) with >= 4 K blocks",
                    lambda _t, s: s[2] <= 4096 and (s[3] // s[0]) >= 4,
                ),
                axes={
                    "warps_n": 1,
                    "rows_per_warp": 1,
                    "warps_k": lambda _t, s: tuple(
                        wk
                        for wk in (2, 4, 8, 16)
                        if (s[3] // s[0]) % wk == 0 and (s[3] // s[0]) >= 2 * wk
                    ),
                    "split_k": Refine((1, 2, 4), coarse=1),
                    "maxnreg": Refine((None, 64, 80, 96), coarse=None),
                },
            ),
        ),
        spill_key=lambda s, c: (
            s[0],
            s[1],
            c.warps_n,
            c.rows_per_warp,
            c.warps_k,
            c.split_k > 1,
            c.maxnreg,
        ),
        prod_cfg=_match_nv_gemv_prod,
        validate_candidate=_validate_nv_gemv_cand,
        prepare=_prepare_nv_gemv,
    )
)
