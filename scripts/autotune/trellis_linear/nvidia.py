"""NVIDIA SM80+ V2 autotuning stage definitions for ConvRot Trellis W8A8 linear."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from functools import cache

import torch
from triton.backends.compiler import GPUTarget

from piper_kernels._triton.targets import AcceleratorTarget, device_multiprocessor_count
from piper_kernels._tuning import (
    DispatchThreshold,
    TraitTable,
    TraitValue,
    WarpTileConfig,
    WaveSchedule,
    WaveTile,
)
from piper_kernels.ops._linear.convrot.trellis._nvidia import backend as nv_backend
from piper_kernels.ops._linear.convrot.trellis._nvidia import launch as nv_launch
from piper_kernels.ops._linear.convrot.trellis._nvidia import tuning as nv_tuning

from .._precompile import is_capturing
from .._v2 import (
    make_wave_calibrator,
    register_threshold_stage,
    register_trait_stage,
    register_wave_schedule_stage,
)
from ..engine import (
    ColdWeightRing,
    StageHarness,
    all_launched_spills,
    compiled_spills,
    resolve_prod_tuning,
    run_cold_weight_ring,
)
from ._harness import (
    PreparedLinearFixture,
    build_gemm_max_rows_harness,
    build_gemv_max_rows_harness,
    fixture_plan_inputs,
    make_cached_plan_runner,
    make_prepared_fixture,
)

# Canonical SMEM W8A8 GEMM tile geometries; select_splitk_tile picks among them at runtime.
_NVIDIA_GEMM_TILE_SHAPES: tuple[tuple[int, int], ...] = (
    (16, 32),
    (32, 32),
    (32, 64),
    (64, 64),
    (128, 64),
    (256, 64),
)
_GEMM_CALIB_WAVES = 4
_GEMM_CALIB_K = 4096
_GEMM_CALIB_BLOCK_SIZE = 256
_GEMM_SPILL_DIMS = (64, 1024, 2048)
_GEMM_SPILL_BLOCK_SIZES = (256, 128, 64)

# Representative decode workloads (rows, out_features, in_features) spanning narrow..wide N.
_NVIDIA_GEMV_WORKLOADS: tuple[tuple[int, int, int], ...] = (
    (1, 256, 4096),
    (4, 1024, 4096),
    (1, 4096, 4096),
    (4, 4096, 4096),
    (8, 4096, 4096),
    (1, 12288, 4096),
    (4, 12288, 4096),
    (8, 12288, 4096),
    (4, 14336, 5376),
)


# ---------------------------------------------------------------------------
# NVIDIA SMEM W8A8 mma_v2 GEMM (writable -> gemm)
# ---------------------------------------------------------------------------


def _prepare_nv_gemm(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[tuple[int, int], WarpTileConfig]:
    prod = resolve_prod_tuning(nv_tuning.resolve_arch_tuning, target)
    num_sms = max(1, device_multiprocessor_count(dev))

    max_gemm_bm = max(bm for bm, _ in _NVIDIA_GEMM_TILE_SHAPES)

    @cache
    def make_be(cfg: WarpTileConfig) -> nv_backend.NvidiaBackend:
        return nv_backend.make_backend(
            replace(
                prod,
                gemm=WaveSchedule(tiles=(WaveTile(cfg),)),
                gemv_max_rows=DispatchThreshold(limit=0),
                gemm_max_rows=DispatchThreshold(limit=max(prod.gemm_max_rows.limit, max_gemm_bm)),
            )
        )

    spill_rows, spill_out, spill_in = _GEMM_SPILL_DIMS
    spill_fixtures: dict[int, PreparedLinearFixture] = {
        bs: make_prepared_fixture(
            dev, rows=spill_rows, out_features=spill_out, in_features=spill_in, block_size=bs
        )
        for bs in _GEMM_SPILL_BLOCK_SIZES
    }
    spill_bias = torch.zeros(spill_out, device=dev, dtype=torch.bfloat16)
    assert target.architecture is not None
    assert target.architecture.startswith("sm")
    gpu_target = GPUTarget("cuda", int(target.architecture.removeprefix("sm")), 32)
    multi_captured: set[tuple[nv_launch.NvidiaGemmLaunch, int]] = set()
    multi_memo: dict[tuple[nv_launch.NvidiaGemmLaunch, int], int] = {}

    def _multi_gemm_spills(spec: nv_launch.NvidiaGemmLaunch, bs: int) -> int:
        key = (spec, bs)
        capturing = is_capturing()
        if capturing:
            if key in multi_captured:
                return 0
            multi_captured.add(key)
        elif key in multi_memo:
            return multi_memo[key]
        worst = 0
        for has_roff in (True, False):
            compiled = nv_launch.compile_spec(
                gpu_target,
                torch.bfloat16,
                torch.float32,
                spec=spec,
                block_size=bs,
                num_projs=4,
                has_row_offsets=has_roff,
            )
            worst = max(worst, 0 if compiled is None else compiled_spills(compiled))
        if not capturing:
            multi_memo[key] = worst
        return worst

    def spills(_shape: tuple[int, int], cfg: WarpTileConfig) -> int:
        probes: list[Callable[[], object]] = []
        worst_multi = 0
        split_ks = (1, 2) if cfg.block_m <= nv_tuning.GEMM_SPLITK_MAX_BLOCK_M else (1,)
        for bs, fix in spill_fixtures.items():
            block_k = min(cfg.block_k, bs)
            uniform_bs = fix.bitstreams.view(fix.block_scales.shape[0], -1)
            for sk in split_ks:
                spec = nv_launch.NvidiaGemmLaunch(
                    block_m=cfg.block_m,
                    block_n=cfg.block_n,
                    block_k=block_k,
                    warps_m=cfg.warps_m,
                    warps_n=cfg.warps_n,
                    split_k=sk,
                    maxnreg=cfg.maxnreg if bs == 256 else None,
                )
                for bs_arg, roff_arg in ((fix.bitstreams, fix.row_offsets), (uniform_bs, None)):
                    for b in (None, spill_bias):
                        probes.append(
                            lambda f=fix, bs_t=bs_arg, roff=roff_arg, bias_arg=b, s=spec: (
                                nv_launch.launch_gemm(
                                    f.input_qdata,
                                    f.input_scale,
                                    bs_t,
                                    f.block_scales,
                                    f.scale,
                                    roff,
                                    bias_arg,
                                    f.output,
                                    spec=s,
                                )
                            )
                        )
                worst_multi = max(worst_multi, _multi_gemm_spills(spec, bs))
        return max(all_launched_spills(target, probes), worst_multi)

    ring = ColdWeightRing(dev, dtype=torch.uint8)

    def runners(
        shape: tuple[int, int],
    ) -> list[Callable[[WarpTileConfig], torch.Tensor]]:
        bm, bn = shape
        fix = make_prepared_fixture(
            dev,
            rows=bm,
            out_features=_GEMM_CALIB_WAVES * bn * num_sms,
            in_features=_GEMM_CALIB_K,
            block_size=_GEMM_CALIB_BLOCK_SIZE,
        )
        inp = fixture_plan_inputs(target, fix, num_sms=num_sms)
        return [
            make_cached_plan_runner(
                make_be,
                fix,
                inp,
                label="NVIDIA GEMM",
                expected_plan="gemm",
                bitstream_ring=ring.views(fix.bitstreams) or None,
            )
        ]

    def _cal_probe(
        cfg: WarpTileConfig, base_ctas: int, split_k: int, k: int | None
    ) -> tuple[Callable[[], object], int]:
        eff_k = _GEMM_CALIB_K if k is None else k
        fix = make_prepared_fixture(
            dev,
            rows=cfg.block_m,
            out_features=base_ctas * cfg.block_n,
            in_features=eff_k,
            block_size=_GEMM_CALIB_BLOCK_SIZE,
            seed=600 + cfg.block_m + cfg.block_n + base_ctas + split_k + eff_k,
        )
        spec = nv_launch.NvidiaGemmLaunch(
            block_m=cfg.block_m,
            block_n=cfg.block_n,
            block_k=min(cfg.block_k, _GEMM_CALIB_BLOCK_SIZE),
            warps_m=cfg.warps_m,
            warps_n=cfg.warps_n,
            split_k=split_k,
            maxnreg=cfg.maxnreg,
        )
        views = ring.views(fix.bitstreams, max_slots=2048)

        def _step(bs_t: torch.Tensor) -> torch.Tensor:
            nv_launch.launch_gemm(
                fix.input_qdata,
                fix.input_scale,
                bs_t,
                fix.block_scales,
                fix.scale,
                fix.row_offsets,
                None,
                fix.output,
                spec=spec,
            )
            return fix.output

        if not views:
            return lambda: _step(fix.bitstreams), 1
        return lambda: run_cold_weight_ring(views, _step), len(views)

    return StageHarness(
        runners=runners,
        spills=spills,
        calibrate=make_wave_calibrator(
            num_mps=num_sms,
            make_probe=_cal_probe,
            k_ref=_GEMM_CALIB_K,
            supports_split_k=lambda cfg: cfg.block_m <= nv_tuning.GEMM_SPLITK_MAX_BLOCK_M,
        ),
    )


GEMM = register_wave_schedule_stage(
    stage_id="trellis_linear.gemm",
    backends=("cuda",),
    description=(
        "Tune NVIDIA Trellis gemm WaveSchedule[WarpTileConfig] with 2-term hardware "
        "occupancy and Split-K calibration under cold-DRAM CUDA Graphs."
    ),
    tuning=nv_tuning,
    stage_field="gemm",
    tile_shapes=_NVIDIA_GEMM_TILE_SHAPES,
    prune_dominated=False,
    prepare=_prepare_nv_gemm,
    use_cuda_graph=True,
    cold_l2=False,
)


# ---------------------------------------------------------------------------
# NVIDIA dp4a W8A8 GEMV TraitTable (writable -> gemv)
# ---------------------------------------------------------------------------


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
        compiled = nv_launch.compile_spec(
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
) -> StageHarness[tuple[TraitValue, ...], WarpTileConfig]:
    prod = resolve_prod_tuning(nv_tuning.resolve_arch_tuning, target)
    num_sms = max(1, device_multiprocessor_count(dev))
    use_pdl = target.supports_pdl
    multi_spills = _make_multi_gemv_spill_probe(target, use_pdl=use_pdl)

    max_gemv_rows = max(rows for rows, _, _ in _NVIDIA_GEMV_WORKLOADS)

    @cache
    def make_be(bs: int, cfg: WarpTileConfig) -> nv_backend.NvidiaBackend:
        entries = dict(prod.gemv.entries)
        entries[(bs,)] = cfg
        return nv_backend.make_backend(
            replace(
                prod,
                gemv=TraitTable(traits=prod.gemv.traits, entries=entries),
                gemv_max_rows=DispatchThreshold(limit=max(prod.gemv_max_rows.limit, max_gemv_rows)),
            )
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
        return fix, torch.zeros(256, device=dev, dtype=torch.bfloat16)

    def spills(key: tuple[TraitValue, ...], cfg: WarpTileConfig) -> int:
        bs = int(key[0])
        base_rpw = cfg.block_n // cfg.warps_n
        # Cover every runtime-reachable (rows_per_warp, warps_k) pair produced by analytical
        # occupancy scaling: saturated base_rpw (wk=1), medium-N rpw=2 (wk=1, 2), and narrow-N
        # rpw=1 (wk=1, 2, 4, 8, 16).
        regime_pairs: list[tuple[int, int]] = [(base_rpw, 1)]
        if base_rpw >= 4:
            regime_pairs.append((2, 1))
        if base_rpw >= 2:
            regime_pairs.extend([(2, 2), (1, 1)])
        regime_pairs.extend([(1, 2), (1, 4), (1, 8), (1, 16)])

        probes: list[Callable[[], object]] = []
        worst_multi = 0
        for rows in (1, 4, 8):
            fix, bias = _spill_fixture(bs, rows)
            uniform_bs = fix.bitstreams.view(fix.block_scales.shape[0], -1)
            for rpw, wk in regime_pairs:
                base_spec = nv_launch.NvidiaGemvLaunch(
                    block_m=rows,
                    block_k=cfg.block_k,
                    num_warps=wk,
                    rows_per_warp=rpw,
                    split_k=1,
                    warps_k=wk,
                    maxnreg=cfg.maxnreg if wk == 1 else None,
                    use_pdl=use_pdl,
                )
                probe_cases: list[tuple[torch.Tensor | None, nv_launch.NvidiaGemvLaunch]] = [
                    (None, base_spec),
                    (bias, replace(base_spec, maxnreg=None)),
                ]
                # Cover both saturated-wk=16 Split-K and odd/2x-odd bpr Split-K on wk in {1, 2}.
                if (rpw, wk) in ((base_rpw, 1), (2, 2), (1, 16)):
                    sk_spec = replace(base_spec, split_k=2, maxnreg=None)
                    probe_cases.append((None, sk_spec))
                    probe_cases.append((bias, sk_spec))
                for bs_arg, roff_arg in ((fix.bitstreams, fix.row_offsets), (uniform_bs, None)):
                    for probe_bias, spec in probe_cases:
                        probes.append(
                            lambda f=fix, bs_t=bs_arg, roff=roff_arg, b=probe_bias, s=spec: (
                                nv_launch.launch_gemv(
                                    f.input_qdata,
                                    f.input_scale,
                                    bs_t,
                                    f.block_scales,
                                    f.scale,
                                    roff,
                                    b,
                                    f.output,
                                    spec=s,
                                )
                            )
                        )
                worst_multi = max(worst_multi, multi_spills(bs, rows, wk, rpw, wk))
        return max(all_launched_spills(target, probes), worst_multi)

    ring = ColdWeightRing(dev, dtype=torch.uint8, seed=399)

    def runners(
        key: tuple[TraitValue, ...],
    ) -> list[Callable[[WarpTileConfig], torch.Tensor]]:
        bs = int(key[0])
        out: list[Callable[[WarpTileConfig], torch.Tensor]] = []
        for idx, (rows, n, k) in enumerate(_NVIDIA_GEMV_WORKLOADS):
            fix = make_prepared_fixture(
                dev,
                rows=rows,
                out_features=n,
                in_features=k,
                block_size=bs,
                seed=300 + bs + idx * 17,
            )
            inp = fixture_plan_inputs(target, fix, num_sms=num_sms)
            out.append(
                make_cached_plan_runner(
                    lambda cfg, _bs=bs: make_be(_bs, cfg),
                    fix,
                    inp,
                    label="NVIDIA GEMV",
                    expected_plan="gemv",
                    bitstream_ring=ring.views(fix.bitstreams, max_slots=48),
                )
            )
        return out

    return StageHarness(runners=runners, spills=spills)


GEMV = register_trait_stage(
    stage_id="trellis_linear.gemv",
    backends=("cuda",),
    description=(
        "Tune NVIDIA Trellis gemv TraitTable[WarpTileConfig] per block_size "
        "under cold-L2 CUDA Graphs with zero-spill verification."
    ),
    tuning=nv_tuning,
    stage_field="gemv",
    prepare=_prepare_nv_gemv,
    use_cuda_graph=True,
    cold_l2=False,
)


# ---------------------------------------------------------------------------
# NVIDIA GEMV -> GEMM & GEMM -> Scratch Row Crossovers
# ---------------------------------------------------------------------------

GEMV_MAX_ROWS = register_threshold_stage(
    stage_id="trellis_linear.gemv_max_rows",
    backends=("cuda",),
    description=(
        "Tune NVIDIA dp4a Trellis decode GEMV vs SMEM mma_v2 GEMM row crossover "
        "under cold-L2 CUDA Graphs."
    ),
    tuning=nv_tuning,
    stage_field="gemv_max_rows",
    enable_reason="use dp4a Trellis decode GEMV",
    disable_reason="use SMEM mma_v2 Trellis GEMM",
    prepare=lambda dev, target: build_gemv_max_rows_harness(
        dev,
        target,
        resolve=nv_tuning.resolve_arch_tuning,
        make_backend=nv_backend.make_backend,
        label="NVIDIA GEMV/GEMM crossover",
    ),
    use_cuda_graph=True,
    cold_l2=False,
)

GEMM_MAX_ROWS = register_threshold_stage(
    stage_id="trellis_linear.gemm_max_rows",
    backends=("cuda",),
    description=(
        "Tune NVIDIA fused SMEM mma_v2 Trellis GEMM vs scratch-decode + ConvRotInt8 crossover."
    ),
    tuning=nv_tuning,
    stage_field="gemm_max_rows",
    enable_reason="use fused SMEM mma_v2 Trellis GEMM",
    disable_reason="use chunked scratch-decode + ConvRotInt8 GEMM",
    prepare=lambda dev, target: build_gemm_max_rows_harness(
        dev,
        target,
        resolve=nv_tuning.resolve_arch_tuning,
        make_backend=nv_backend.make_backend,
    ),
    use_cuda_graph=False,
    cold_l2=True,
)

__all__ = [
    "GEMM",
    "GEMM_MAX_ROWS",
    "GEMV",
    "GEMV_MAX_ROWS",
]
