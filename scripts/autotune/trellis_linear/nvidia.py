"""NVIDIA SM80+ Model C autotuning stage definitions for ConvRot Trellis W8A8 linear."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, replace
from functools import cache

import torch
from triton.backends.compiler import GPUTarget

from piper_kernels._triton.targets import AcceleratorTarget, device_sm_count
from piper_kernels.ops._linear.convrot.int8 import dispatch as convrot_int8_dispatch
from piper_kernels.ops._linear.convrot.trellis import dispatch as trellis_dispatch
from piper_kernels.ops._linear.convrot.trellis._nvidia import backend as nv_backend
from piper_kernels.ops._linear.convrot.trellis._nvidia import kernels as nv_kernels
from piper_kernels.ops._linear.convrot.trellis._nvidia import launch as nv_launch
from piper_kernels.ops._linear.convrot.trellis._nvidia import tuning as nv_tuning

from .._precompile import is_capturing
from ..engine import (
    CandidateFamily,
    FixedCandidate,
    Guard,
    Refine,
    StageDefinition,
    StageHarness,
    StageReport,
    bound_sort_key,
    compiled_spills,
    compress_crossover_threshold,
    compress_rules,
    prune_subsumed_rules,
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

# Representative LLM GEMM projections: square, wide-N gate+up, wide-K down, and bs=128 large.
_NVIDIA_GEMM_WORKLOADS: tuple[tuple[int, int, int], ...] = (
    (4096, 4096, 256),
    (12288, 4096, 256),
    (4096, 12288, 256),
    (8192, 8192, 128),
)
_NVIDIA_GEMM_SHAPES: tuple[int, ...] = (16, 32, 64, 128, 256)

# Decode GEMV rule buckets: (block_size, rows, max_n_per_sm) covering all 3 block sizes,
# batch regimes 1..8, and tiny/low/mid/high-N output parallelism tiers (None = catch-all).
_NVIDIA_GEMV_N_PER_SM_TIERS: tuple[int | None, ...] = (2, 8, 32, None)
_NVIDIA_GEMV_SHAPES: tuple[tuple[int, int, int | None], ...] = tuple(
    (bs, rows, n_per_sm)
    for bs in (256, 128, 64)
    for n_per_sm in _NVIDIA_GEMV_N_PER_SM_TIERS
    for rows in (1, 2, 4, 8)
)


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
        for bs in (256, 128, 64)
    }
    spill_bias = torch.zeros(1024, device=dev, dtype=torch.bfloat16)

    def spills(_rows: int, cfg: nv_tuning.NvidiaGemmRegimeConfig) -> int:
        probes: list[Callable[[], object]] = []
        split_ks = (1, 2) if cfg.max_split_k > 1 else (1,)
        for bs, fix in spill_fixtures.items():
            maxnreg = prod.gemm.bs256_maxnreg if bs == 256 else None
            block_k = 128 if bs in (128, 256) else 64
            for sk in split_ks:
                spec = nv_launch.NvidiaGemmLaunch(
                    block_m=cfg.block_m,
                    block_n=cfg.block_n,
                    block_k=block_k,
                    warps_m=cfg.warps_m,
                    warps_n=cfg.warps_n,
                    split_k=sk,
                    maxnreg=maxnreg,
                )
                for b in (None, spill_bias):
                    probes.append(
                        lambda f=fix, bias_arg=b, s=spec: nv_launch.launch_gemm(
                            f.input_qdata,
                            f.input_scale,
                            f.bitstreams,
                            f.block_scales,
                            f.scale,
                            f.row_offsets,
                            bias_arg,
                            f.output,
                            spec=s,
                        )
                    )
        return triton_spills(nv_kernels.trellis_w8a8_gemm_nvidia_kernel, probes)

    def runners(rows: int) -> list[Callable[[nv_tuning.NvidiaGemmRegimeConfig], torch.Tensor]]:
        out: list[Callable[[nv_tuning.NvidiaGemmRegimeConfig], torch.Tensor]] = []
        for n, k, bs in _NVIDIA_GEMM_WORKLOADS:
            fix = make_prepared_fixture(
                dev,
                rows=rows,
                out_features=n,
                in_features=k,
                block_size=bs,
                seed=100 + rows + n + k + bs,
            )
            inp = fixture_plan_inputs(target, fix, num_sms=num_sms)
            out.append(make_cached_plan_runner(make_be, fix, inp, label="NVIDIA GEMM"))
        return out

    return StageHarness(runners=runners, spills=spills)


GEMM = register_stage(
    StageDefinition[int, nv_tuning.NvidiaGemmRegimeConfig](
        stage_id="trellis_linear.gemm",
        backends=("cuda",),
        description=(
            "Tune NVIDIA gemm.rules across M=16..256 and 4 LLM shapes with bs=256/128/64 spills."
        ),
        tuning=nv_tuning,
        rules_field="gemm",
        shapes=_NVIDIA_GEMM_SHAPES,
        space=(
            CandidateFamily(
                nv_tuning.NvidiaGemmRegimeConfig,
                axes={
                    "block_m": (16, 32, 64, 128, 256),
                    "block_n": (32, 64, 128, 256),
                    "warps_m": (1, 2, 4, 8),
                    "warps_n": (1, 2, 4),
                    "cta_mult": Refine((1, 2, 3, 4, 8), coarse=4),
                    "max_split_k": Refine((1, 2, 4, 8), coarse=4),
                    "max_part_bytes": Refine(
                        (16 * 1024 * 1024, 32 * 1024 * 1024),
                        coarse=16 * 1024 * 1024,
                    ),
                },
                where=(
                    Guard(
                        "block_m <= rows (avoid zero-padded dummy M-tiles)",
                        lambda _t, m, c: c.block_m <= m,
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
# NVIDIA dp4a W8A8 GEMV (writable -> gemv.rules)
# ---------------------------------------------------------------------------


def _match_nv_gemv_prod(
    arch: nv_tuning.NvidiaArchTuning, shape: tuple[int, int, int | None]
) -> nv_tuning.NvidiaGemvConfig:
    bs, rows, n_per_sm = shape
    return nv_tuning.match_gemv_config(
        arch,
        block_size=bs,
        rows=rows,
        out_features=10_000 if n_per_sm is None else n_per_sm,
        num_sms=1,
    )


def build_nvidia_gemv_rules(
    report: StageReport[tuple[int, int, int | None], nv_tuning.NvidiaGemvConfig],
) -> tuple[nv_tuning.NvidiaGemvRule, ...]:
    """Compress winning ``(block_size, rows, max_n_per_sm)`` configs into minimal rules."""
    compressed = compress_rules(
        report.results,
        exact_key=lambda s: (s[0], s[2]),
        range_key=lambda s: s[1],
    )
    ordered = sorted(
        compressed,
        key=lambda row: (
            -row[0][0],
            bound_sort_key(row[0][1]),
            bound_sort_key(row[1]),
        ),
    )
    rules = prune_subsumed_rules(
        [
            nv_tuning.NvidiaGemvRule(block_size=bs, max_rows=bound, max_n_per_sm=n_per_sm, cfg=cfg)
            for (bs, n_per_sm), bound, cfg in ordered
        ],
        exact=lambda r: r.block_size,
        bounds=lambda r: (r.max_rows, r.max_n_per_sm),
        cfg=lambda r: r.cfg,
    )
    if not rules:
        raise ValueError("build_nvidia_gemv_rules received empty results")
    # Promote the final rule to the unconditional catch-all required by validate_tuning().
    rules[-1] = nv_tuning.NvidiaGemvRule(cfg=rules[-1].cfg)
    return tuple(rules)


def _nv_gemv_out_features(n_per_sm: int | None, num_sms: int) -> int:
    if n_per_sm is None:
        return max(4096, ((72 * num_sms + 512) // 1024) * 1024)
    target_n = int(0.75 * n_per_sm * num_sms)
    rounded = max(64, ((target_n + 32) // 64) * 64)
    return min(rounded, n_per_sm * num_sms)


def _nv_gemv_ks(block_size: int, n_per_sm: int | None) -> tuple[int, ...]:
    if n_per_sm == 2:
        # Include bpr=256 (k_tiles=16 at warps_k=16) so tiny-N actually exercises Split-K.
        return (32 * block_size, 256 * block_size)
    if block_size == 256:
        return (4096, 8192)
    if block_size == 128:
        return (4096, 8192)
    return (2048, 4096)


def _make_multi_gemv_spill_probe(
    target: AcceleratorTarget, *, use_pdl: bool
) -> Callable[[int, int, int, int, int], int]:
    """Build a memoized multi-projection GEMV offline spill probe matching CI zero-spill checks."""
    assert target.architecture is not None
    assert target.architecture.startswith("sm")
    gpu_target = GPUTarget("cuda", int(target.architecture.removeprefix("sm")), 32)
    captured: set[tuple[int, int, int, int, int]] = set()
    memo: dict[tuple[int, int, int, int, int], int] = {}

    def _probe(bs: int, rows: int, num_warps: int, rows_per_warp: int, warps_k: int) -> int:
        key = (bs, rows, num_warps, rows_per_warp, warps_k)
        capturing = is_capturing()
        if capturing:
            if key in captured:
                return 0
            captured.add(key)
        elif key in memo:
            return memo[key]

        multi_spec = nv_launch.NvidiaGemvLaunch(
            block_m=rows,
            block_k=128,
            num_warps=num_warps,
            rows_per_warp=rows_per_warp,
            split_k=1,
            warps_k=warps_k,
            maxnreg=None,
            use_pdl=use_pdl,
        )
        compiled = nv_launch.compile_gemv_multi(
            gpu_target,
            torch.bfloat16,
            torch.float32,
            spec=multi_spec,
            num_projs=4,
            block_size=bs,
        )
        worst = 0 if compiled is None else compiled_spills(compiled)
        if not capturing:
            memo[key] = worst
        return worst

    return _probe


def _prepare_nv_gemv(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[tuple[int, int, int | None], nv_tuning.NvidiaGemvConfig]:
    prod = nv_tuning.resolve_arch_tuning(target)
    if prod is None:
        raise ValueError(f"Unsupported NVIDIA target {target}")
    num_sms = max(1, device_sm_count(dev))
    multi_spills = _make_multi_gemv_spill_probe(target, use_pdl=prod.use_pdl)

    @cache
    def make_be(cfg: nv_tuning.NvidiaGemvConfig) -> nv_backend.NvidiaBackend:
        return nv_backend.make_backend(
            replace(prod, gemv=replace(prod.gemv, rules=(nv_tuning.NvidiaGemvRule(cfg=cfg),)))
        )

    @cache
    def _spill_fixture(bs: int, rows: int) -> tuple[PreparedLinearFixture, torch.Tensor]:
        fix = make_prepared_fixture(
            dev,
            rows=rows,
            out_features=256,
            in_features=max(4096, 32 * bs),
            block_size=bs,
            seed=900 + bs + rows,
        )
        bias = torch.zeros(256, device=dev, dtype=torch.bfloat16)
        return fix, bias

    def spills(shape: tuple[int, int, int | None], cfg: nv_tuning.NvidiaGemvConfig) -> int:
        bs, rows, _ = shape
        fix, bias = _spill_fixture(bs, rows)
        num_warps = cfg.warps_k if cfg.warps_k > 1 else cfg.warps_n
        base_spec = nv_launch.NvidiaGemvLaunch(
            block_m=rows,
            block_k=128,
            num_warps=num_warps,
            rows_per_warp=cfg.rows_per_warp,
            split_k=1,
            warps_k=cfg.warps_k,
            maxnreg=cfg.maxnreg,
            use_pdl=prod.use_pdl,
        )
        # Probe unbiased (with cfg.maxnreg), biased unsplit (maxnreg=None per _gemv_effective_spec),
        # and split_k=2 (unbiased + biased, both preserving cfg.maxnreg) when max_split_k > 1 so
        # every compiled GEMV specialization is zero-spill.
        probe_cases: list[tuple[torch.Tensor | None, nv_launch.NvidiaGemvLaunch]] = [
            (None, base_spec),
            (bias, replace(base_spec, maxnreg=None)),
        ]
        if cfg.max_split_k > 1:
            splitk_spec = replace(base_spec, split_k=2)
            probe_cases.append((None, splitk_spec))
            probe_cases.append((bias, splitk_spec))
        probes: list[Callable[[], object]] = [
            lambda f=fix, b=probe_bias, s=spec: nv_launch.launch_gemv(
                f.input_qdata,
                f.input_scale,
                f.bitstreams,
                f.block_scales,
                f.scale,
                f.row_offsets,
                b,
                f.output,
                spec=s,
            )
            for probe_bias, spec in probe_cases
        ]
        single_spills = triton_spills(nv_kernels.trellis_dp4a_w8a8_gemv_nvidia_kernel, probes)
        return max(single_spills, multi_spills(bs, rows, num_warps, cfg.rows_per_warp, cfg.warps_k))

    def runners(
        shape: tuple[int, int, int | None],
    ) -> list[Callable[[nv_tuning.NvidiaGemvConfig], torch.Tensor]]:
        bs, rows, n_per_sm = shape
        out_features = _nv_gemv_out_features(n_per_sm, num_sms)
        out: list[Callable[[nv_tuning.NvidiaGemvConfig], torch.Tensor]] = []
        for k in _nv_gemv_ks(bs, n_per_sm):
            fix = make_prepared_fixture(
                dev,
                rows=rows,
                out_features=out_features,
                in_features=k,
                block_size=bs,
                seed=300 + bs + rows + out_features + k,
            )
            inp = fixture_plan_inputs(target, fix, num_sms=num_sms)
            out.append(make_cached_plan_runner(make_be, fix, inp, label="NVIDIA GEMV"))
        return out

    return StageHarness(runners=runners, spills=spills)


GEMV = register_stage(
    StageDefinition[tuple[int, int, int | None], nv_tuning.NvidiaGemvConfig](
        stage_id="trellis_linear.gemv",
        backends=("cuda",),
        description=(
            "Tune NVIDIA gemv.rules across bs=64/128/256, M=1..8, and n_per_sm tiers with spills."
        ),
        tuning=nv_tuning,
        rules_field="gemv",
        shapes=_NVIDIA_GEMV_SHAPES,
        space=(
            CandidateFamily(
                nv_tuning.NvidiaGemvConfig,
                name="NvidiaGemvConfig[row_parallel]",
                axes={
                    "warps_n": (1, 2, 4),
                    "rows_per_warp": (1, 2, 4),
                    "warps_k": 1,
                    "max_split_k": (1, 2, 4),
                    "maxnreg": Refine((None, 64, 80, 96), coarse=None),
                },
            ),
            CandidateFamily(
                nv_tuning.NvidiaGemvConfig,
                name="NvidiaGemvConfig[k_parallel]",
                axes={
                    "warps_n": 1,
                    "rows_per_warp": (1, 2, 4),
                    "warps_k": (2, 4, 8, 16),
                    "max_split_k": (1, 2, 4),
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
            c.max_split_k > 1,
            c.maxnreg,
        ),
        prod_cfg=_match_nv_gemv_prod,
        build_rules=build_nvidia_gemv_rules,
        candidate_rule=lambda s, c: nv_tuning.NvidiaGemvRule(
            block_size=s[0], max_rows=s[1], max_n_per_sm=s[2], cfg=c
        ),
        prepare=_prepare_nv_gemv,
    )
)


# ---------------------------------------------------------------------------
# NVIDIA Decode GEMV PDL Flag (writable -> use_pdl)
# ---------------------------------------------------------------------------

_NVIDIA_PDL_WORKLOADS: tuple[tuple[int, int, int, int], ...] = (
    (1, 4096, 4096, 256),
    (2, 4096, 4096, 256),
    (4, 4096, 4096, 256),
    (1, 4096, 4096, 128),
    (4, 4096, 4096, 128),
)


def _prepare_nv_use_pdl(dev: torch.device, target: AcceleratorTarget) -> StageHarness[str, bool]:
    prod = nv_tuning.resolve_arch_tuning(target)
    if prod is None:
        raise ValueError(f"Unsupported NVIDIA target {target}")
    num_sms = max(1, device_sm_count(dev))

    @cache
    def make_be(use_pdl: bool) -> nv_backend.NvidiaBackend:
        return nv_backend.make_backend(replace(prod, use_pdl=use_pdl))

    @cache
    def _spill_fixture(bs: int, rows: int) -> tuple[PreparedLinearFixture, torch.Tensor]:
        fix = make_prepared_fixture(
            dev,
            rows=rows,
            out_features=256,
            in_features=max(4096, 32 * bs),
            block_size=bs,
            seed=930 + bs + rows,
        )
        return fix, torch.zeros(256, device=dev, dtype=torch.bfloat16)

    def spills(_shape: str, use_pdl: bool) -> int:
        multi_spills = _make_multi_gemv_spill_probe(target, use_pdl=use_pdl)
        probes: list[Callable[[], object]] = []
        worst_multi = 0
        for bs, rows in ((256, 1), (256, 4), (128, 1), (128, 4)):
            fix, bias = _spill_fixture(bs, rows)
            cfg = nv_tuning.match_gemv_config(
                prod, block_size=bs, rows=rows, out_features=4096, num_sms=num_sms
            )
            num_warps = cfg.warps_k if cfg.warps_k > 1 else cfg.warps_n
            base_spec = nv_launch.NvidiaGemvLaunch(
                block_m=rows,
                block_k=128,
                num_warps=num_warps,
                rows_per_warp=cfg.rows_per_warp,
                split_k=1,
                warps_k=cfg.warps_k,
                maxnreg=cfg.maxnreg,
                use_pdl=use_pdl,
            )
            for probe_bias, spec in (
                (None, base_spec),
                (bias, replace(base_spec, maxnreg=None)),
            ):
                probes.append(
                    lambda f=fix, b=probe_bias, s=spec: nv_launch.launch_gemv(
                        f.input_qdata,
                        f.input_scale,
                        f.bitstreams,
                        f.block_scales,
                        f.scale,
                        f.row_offsets,
                        b,
                        f.output,
                        spec=s,
                    )
                )
            worst_multi = max(
                worst_multi,
                multi_spills(bs, rows, num_warps, cfg.rows_per_warp, cfg.warps_k),
            )
        single_spills = triton_spills(nv_kernels.trellis_dp4a_w8a8_gemv_nvidia_kernel, probes)
        return max(single_spills, worst_multi)

    def runners(_shape: str) -> list[Callable[[bool], torch.Tensor]]:
        out: list[Callable[[bool], torch.Tensor]] = []
        for idx, (rows, n, k, bs) in enumerate(_NVIDIA_PDL_WORKLOADS):
            gen = torch.Generator(device=dev).manual_seed(500 + idx)
            x = torch.randn((rows, k), generator=gen, device=dev, dtype=torch.bfloat16) * 0.1
            int8_be = convrot_int8_dispatch.select_linear_backend(x, target=target)
            if int8_be is None:
                raise ValueError(f"Unsupported NVIDIA ConvRot INT8 target {target}")
            fix = make_prepared_fixture(
                dev, rows=rows, out_features=n, in_features=k, block_size=bs, seed=510 + idx
            )

            def _make_runner(
                inp_x: torch.Tensor = x,
                f: PreparedLinearFixture = fix,
                be_int8: convrot_int8_dispatch.LinearBackend = int8_be,
                block_size: int = bs,
            ) -> Callable[[bool], torch.Tensor]:
                def _run(use_pdl: bool) -> torch.Tensor:
                    q_data, q_scale = be_int8.prepare_input(inp_x, block_size, target=target)
                    return trellis_dispatch.linear_prepared(
                        q_data,
                        q_scale,
                        f.bitstreams,
                        f.block_scales,
                        f.scale,
                        f.row_offsets,
                        None,
                        block_size,
                        inp_x.dtype,
                        target=target,
                        backend=make_be(use_pdl),
                    )

                return _run

            out.append(_make_runner())
        return out

    return StageHarness(runners=runners, spills=spills)


USE_PDL = register_stage(
    StageDefinition[str, bool](
        stage_id="trellis_linear.use_pdl",
        backends=("cuda",),
        description=(
            "Tune NVIDIA top-level use_pdl flag for decode producer->GEMV overlap with spill check."
        ),
        tuning=nv_tuning,
        patch_field="use_pdl",
        shapes=("decode",),
        space=(
            FixedCandidate(False, reason="standard launch (PDL disabled)"),
            FixedCandidate(
                True,
                reason="PDL gdc_wait + gdc_launch_dependents",
                when=Guard("requires hardware PDL support", lambda t, _s: t.supports_pdl),
            ),
        ),
        spill_key=lambda _s, on: on,
        prod_cfg=lambda arch, _s: arch.use_pdl,
        build_patch=lambda rep: rep.results[0].winner,
        candidate_patch=lambda _s, on: on,
        prepare=_prepare_nv_use_pdl,
        coarse_anchor_only=False,
    )
)


# ---------------------------------------------------------------------------
# NVIDIA L2 Small-Weight GEMM Crossover (writable -> gemm.l2_small_weight_max_rows)
# ---------------------------------------------------------------------------

_NVIDIA_L2_SMALL_WORKLOADS: tuple[tuple[int, int, int], ...] = (
    (4096, 4096, 256),
    (4096, 2048, 256),
    (4096, 4096, 128),
)


def _build_nv_gemm_l2_crossover_patch(
    report: StageReport[int, bool],
) -> dict[str, int | None]:
    cutoff = compress_crossover_threshold(report.results, key=int)
    max_m = max(r.shape for r in report.results)
    return {"l2_small_weight_max_rows": None if cutoff >= max_m else max(9, cutoff)}


def _prepare_nv_gemm_l2_crossover(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[int, bool]:
    prod = nv_tuning.resolve_arch_tuning(target)
    if prod is None:
        raise ValueError(f"Unsupported NVIDIA target {target}")

    @cache
    def make_be(rows: int, use_fused: bool) -> nv_backend.NvidiaBackend:
        limit = None if use_fused else max(9, rows // 2)
        return nv_backend.make_backend(
            replace(prod, gemm=replace(prod.gemm, l2_small_weight_max_rows=limit))
        )

    def runners(rows: int) -> list[Callable[[bool], torch.Tensor]]:
        out: list[Callable[[bool], torch.Tensor]] = []
        for idx, (n, k, bs) in enumerate(_NVIDIA_L2_SMALL_WORKLOADS):
            fix = make_prepared_fixture(
                dev,
                rows=rows,
                out_features=n,
                in_features=k,
                block_size=bs,
                seed=620 + rows + idx,
            )

            def _make_runner(
                f: PreparedLinearFixture = fix, m: int = rows
            ) -> Callable[[bool], torch.Tensor]:
                def _run(use_fused: bool) -> torch.Tensor:
                    return trellis_dispatch.linear_prepared(
                        f.input_qdata,
                        f.input_scale,
                        f.bitstreams,
                        f.block_scales,
                        f.scale,
                        f.row_offsets,
                        None,
                        f.block_size,
                        f.output.dtype,
                        target=target,
                        backend=make_be(m, use_fused),
                    )

                return _run

            out.append(_make_runner())
        return out

    return StageHarness(runners=runners)


GEMM_L2_CROSSOVER = register_stage(
    StageDefinition[int, bool](
        stage_id="trellis_linear.gemm_l2_crossover",
        backends=("cuda",),
        description=(
            "Tune NVIDIA gemm.l2_small_weight_max_rows crossover for fused GEMM vs scratch decode."
        ),
        tuning=nv_tuning,
        patch_field="gemm",
        shapes=_NVIDIA_GEMM_SHAPES,
        space=(
            FixedCandidate(True, reason="fused SMEM W8A8 GEMM"),
            FixedCandidate(False, reason="chunked scratch-decode + ConvRot INT8 fallback"),
        ),
        prod_cfg=lambda arch, m: (
            m <= nv_tuning.gemm_max_rows(arch, out_features=4096, in_features=4096)
        ),
        build_patch=_build_nv_gemm_l2_crossover_patch,
        candidate_patch=lambda m, use_fused: {
            "l2_small_weight_max_rows": (None if m >= 256 else m) if use_fused else max(9, m // 2)
        },
        prepare=_prepare_nv_gemm_l2_crossover,
        coarse_anchor_only=False,
    )
)


# ---------------------------------------------------------------------------
# NVIDIA TMA Scratch-Decode Budget Overrides (writable -> scratch)
# ---------------------------------------------------------------------------

_NVIDIA_SCRATCH_WORKLOADS: tuple[tuple[int, int, int, int], ...] = tuple(
    (rows, n, k, bs)
    for rows in (384, 512, 768)
    for n, k, bs in ((8192, 4096, 256), (16384, 8192, 256))
)


def _prepare_nv_scratch(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[str, nv_tuning.NvidiaScratchTuning]:
    prod = nv_tuning.resolve_arch_tuning(target)
    if prod is None:
        raise ValueError(f"Unsupported NVIDIA target {target}")

    @cache
    def make_be(cfg: nv_tuning.NvidiaScratchTuning) -> nv_backend.NvidiaBackend:
        return nv_backend.make_backend(replace(prod, scratch=cfg))

    def runners(_shape: str) -> list[Callable[[nv_tuning.NvidiaScratchTuning], torch.Tensor]]:
        out: list[Callable[[nv_tuning.NvidiaScratchTuning], torch.Tensor]] = []
        for idx, (rows, n, k, bs) in enumerate(_NVIDIA_SCRATCH_WORKLOADS):
            fix = make_prepared_fixture(
                dev,
                rows=rows,
                out_features=n,
                in_features=k,
                block_size=bs,
                seed=740 + idx,
            )

            def _make_runner(
                f: PreparedLinearFixture = fix,
            ) -> Callable[[nv_tuning.NvidiaScratchTuning], torch.Tensor]:
                def _run(cfg: nv_tuning.NvidiaScratchTuning) -> torch.Tensor:
                    return trellis_dispatch.linear_prepared(
                        f.input_qdata,
                        f.input_scale,
                        f.bitstreams,
                        f.block_scales,
                        f.scale,
                        f.row_offsets,
                        None,
                        f.block_size,
                        f.output.dtype,
                        target=target,
                        backend=make_be(cfg),
                    )

                return _run

            out.append(_make_runner())
        return out

    return StageHarness(runners=runners)


SCRATCH = register_stage(
    StageDefinition[str, nv_tuning.NvidiaScratchTuning](
        stage_id="trellis_linear.scratch",
        backends=("cuda",),
        description=(
            "Tune NVIDIA scratch TMA decode-budget overrides on chunked fallback workloads."
        ),
        tuning=nv_tuning,
        patch_field="scratch",
        shapes=("scratch",),
        space=(
            FixedCandidate(
                nv_tuning.NvidiaScratchTuning(),
                reason="default scratch budget (TMA overrides disabled)",
            ),
            CandidateFamily(
                nv_tuning.NvidiaScratchTuning,
                when=Guard("requires TMA hardware", lambda t, _s: t.supports_tma),
                axes={
                    "tma_large_weight_decoded_bytes": (64 * 1024 * 1024, 128 * 1024 * 1024),
                    "tma_large_weight_max_small_batch": (64, 128, 256),
                    "tma_min_row_tile_product": (4608, 9216, 18432),
                },
            ),
        ),
        prod_cfg=lambda arch, _s: arch.scratch,
        build_patch=lambda rep: asdict(rep.results[0].winner),
        candidate_patch=lambda _s, cfg: asdict(cfg),
        prepare=_prepare_nv_scratch,
        coarse_anchor_only=False,
    )
)

__all__ = [
    "GEMM",
    "GEMM_L2_CROSSOVER",
    "GEMV",
    "SCRATCH",
    "USE_PDL",
    "build_nvidia_gemm_rules",
    "build_nvidia_gemv_rules",
]
