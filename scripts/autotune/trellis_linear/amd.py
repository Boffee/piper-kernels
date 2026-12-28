"""AMD gfx1200/gfx1201 V2 autotuning stage definitions for ConvRot Trellis W8A8 linear."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from functools import cache

import torch
from triton.backends.compiler import GPUTarget

from piper_kernels._triton._amd.accumulator_seed import (
    GFX1201_INT8_ACCUMULATOR_SEED,
    gfx1201_int8_accumulator_seed,
)
from piper_kernels._triton.targets import (
    AcceleratorTarget,
    device_multiprocessor_count,
)
from piper_kernels._tuning import (
    DispatchThreshold,
    TraitTable,
    TraitValue,
    WarpTileConfig,
    WaveSchedule,
    WaveTile,
)
from piper_kernels.ops._linear.convrot.trellis._amd import backend as amd_backend
from piper_kernels.ops._linear.convrot.trellis._amd import launch as amd_launch
from piper_kernels.ops._linear.convrot.trellis._amd import tuning as amd_tuning

from .._v2 import (
    make_wave_calibrator,
    register_fixed_stage,
    register_threshold_stage,
    register_trait_stage,
    register_wave_schedule_stage,
)
from ..engine import (
    ColdWeightRing,
    StageHarness,
    all_launched_spills,
    compiled_spills,
    is_capturing,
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

# Canonical LDS W8A8 WMMA GEMM tile geometries calibrated on exact-wave workloads.
_AMD_GEMM_TILE_SHAPES: tuple[tuple[int, int], ...] = (
    (16, 64),
    (32, 32),
    (64, 32),
    (64, 64),
    (128, 32),
    (128, 64),
    (256, 64),
    (512, 128),
)
# lcm(1, 2, 3, 4, 6) eliminates tail-wave quantization bias against 3-CTA/WGP and 3-CTA/CU kernels.
_GEMM_CALIB_WAVES = 12
_GEMM_CALIB_K = 4096
_GEMM_CALIB_BLOCK_SIZE = 256
_GEMM_SPILL_DIMS = (64, 1024, 2048)
_GEMM_SPILL_BLOCK_SIZES = (256, 128, 64)


# ---------------------------------------------------------------------------
# AMD LDS W8A8 WMMA GEMM (writable -> gemm)
# ---------------------------------------------------------------------------


def _prepare_amd_gemm(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[tuple[int, int], WarpTileConfig]:
    prod = resolve_prod_tuning(amd_tuning.resolve_arch_tuning, target)
    num_sms = max(1, device_multiprocessor_count(dev))

    max_gemm_bm = max(bm for bm, _ in _AMD_GEMM_TILE_SHAPES)

    @cache
    def make_be(cfg: WarpTileConfig) -> amd_backend.AmdBackend:
        return amd_backend.make_backend(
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
    use_seed = gfx1201_int8_accumulator_seed(target, 4096, 64) > 0
    multi_probe = _make_amd_multi_spill_probe(target)

    def spills(_shape: tuple[int, int], cfg: WarpTileConfig) -> int:
        probes: list[Callable[[], object]] = []
        worst_multi = 0
        seeds = (0, GFX1201_INT8_ACCUMULATOR_SEED) if use_seed else (0,)
        for bs, fix in spill_fixtures.items():
            block_k = amd_tuning.gemm_tile_block_k(cfg, bs, arch=target.architecture)
            uniform_bs = fix.bitstreams.view(fix.block_scales.shape[0], -1)
            for sk in (1, 2):
                for seed in seeds:
                    spec = amd_launch.AmdGemmLaunch(
                        block_m=cfg.block_m,
                        block_n=cfg.block_n,
                        warps_m=cfg.warps_m,
                        num_warps=cfg.num_warps,
                        block_k=block_k,
                        split_k=sk,
                        num_stages=cfg.num_stages,
                        accumulator_seed=seed,
                    )
                    for bs_arg, roff_arg in (
                        (fix.bitstreams, fix.row_offsets),
                        (uniform_bs, None),
                    ):
                        for b in (None, spill_bias):
                            probes.append(
                                lambda f=fix, bs_t=bs_arg, roff=roff_arg, bias_arg=b, s=spec: (
                                    amd_launch.launch_gemm(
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
                    worst_multi = max(worst_multi, multi_probe(spec, bs, spill_in))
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
                label="AMD GEMM",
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
        blocks_per_row = eff_k // _GEMM_CALIB_BLOCK_SIZE
        blks_per_split = (blocks_per_row + split_k - 1) // split_k
        split_reduction = (
            eff_k if split_k <= 1 else min(eff_k, blks_per_split * _GEMM_CALIB_BLOCK_SIZE)
        )
        spec = amd_launch.AmdGemmLaunch(
            block_m=cfg.block_m,
            block_n=cfg.block_n,
            warps_m=cfg.warps_m,
            num_warps=cfg.num_warps,
            block_k=amd_tuning.gemm_tile_block_k(
                cfg, _GEMM_CALIB_BLOCK_SIZE, arch=target.architecture
            ),
            split_k=split_k,
            num_stages=cfg.num_stages,
            accumulator_seed=gfx1201_int8_accumulator_seed(
                target, split_reduction, base_ctas * split_k
            ),
        )
        views = ring.views(fix.bitstreams, max_slots=2048)

        def _step(bs_t: torch.Tensor) -> torch.Tensor:
            amd_launch.launch_gemm(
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
        ),
    )


GEMM = register_wave_schedule_stage(
    stage_id="trellis_linear.gemm",
    backends=("hip",),
    description=(
        "Tune AMD RDNA4 Trellis gemm WaveSchedule[WarpTileConfig] with 2-term hardware "
        "occupancy and Split-K calibration under cold-DRAM HIP Graphs."
    ),
    tuning=amd_tuning,
    stage_field="gemm",
    tile_shapes=_AMD_GEMM_TILE_SHAPES,
    prune_dominated=False,
    prepare=_prepare_amd_gemm,
    use_cuda_graph=True,
    cold_l2=False,
)


# ---------------------------------------------------------------------------
# AMD Prepared W8A8 GEMV (writable -> gemv TraitTable + gemv_lds WarpTileConfig)
# ---------------------------------------------------------------------------


def _make_prepared_probe(
    launch_fn: Callable[..., object],
    fix: PreparedLinearFixture,
    bitstreams: torch.Tensor,
    row_offsets: torch.Tensor | None,
    bias: torch.Tensor | None,
    spec: object,
) -> Callable[[], object]:
    return lambda f=fix, bs_t=bitstreams, roff=row_offsets, b=bias, s=spec: launch_fn(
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


def _append_layout_probes(
    probes: list[Callable[[], object]],
    launch_fn: Callable[..., object],
    fix: PreparedLinearFixture,
    cases: tuple[tuple[torch.Tensor | None, object], ...],
) -> None:
    uniform_bs = fix.bitstreams.view(fix.block_scales.shape[0], -1)
    for bs_t, roff in ((fix.bitstreams, fix.row_offsets), (uniform_bs, None)):
        for bias, spec in cases:
            probes.append(_make_prepared_probe(launch_fn, fix, bs_t, roff, bias, spec))


def _make_amd_multi_spill_probe(
    target: AcceleratorTarget,
) -> Callable[[amd_launch.AmdLaunchSpec, int, int], int]:
    """Build a memoized 4-projection offline spill probe for AMD multi-GEMV and multi-GEMM."""
    assert target.architecture is not None
    gpu_target = GPUTarget("hip", target.architecture, 32)
    captured: set[tuple[object, int, int]] = set()
    memo: dict[tuple[object, int, int], int] = {}

    def _probe(spec: amd_launch.AmdLaunchSpec, bs: int, k: int) -> int:
        key = (spec, bs, k)
        capturing = is_capturing()
        if capturing:
            if key in captured:
                return 0
            captured.add(key)
        elif key in memo:
            return memo[key]

        worst = 0
        for has_roff in (True, False):
            compiled = amd_launch.compile_spec(
                gpu_target,
                torch.bfloat16,
                torch.float32,
                spec=spec,
                block_size=bs,
                in_features=k,
                num_projs=4,
                has_row_offsets=has_roff,
            )
            worst = max(worst, compiled_spills(compiled, include_amd_sgpr=True))
        if not capturing:
            memo[key] = worst
        return worst

    return _probe


def _probe_amd_wave_spills(
    target: AcceleratorTarget,
    fixture_fn: Callable[[int, int, int], tuple[PreparedLinearFixture, torch.Tensor]],
    multi_probe: Callable[[amd_launch.AmdLaunchSpec, int, int], int],
    bs: int,
    cfg: WarpTileConfig,
) -> int:
    probes: list[Callable[[], object]] = []
    worst_multi = 0
    k = max(4096, 32 * bs)
    for rows in (1, 4, 8):
        fix, bias = fixture_fn(bs, rows, k)
        base_spec = amd_launch.AmdGemvLaunch(
            block_m=rows, grid_n=256, split_k=1, unroll_k=cfg.num_stages
        )
        _append_layout_probes(
            probes,
            amd_launch.launch_gemv,
            fix,
            (
                (None, base_spec),
                (bias, base_spec),
                (None, replace(base_spec, split_k=2)),
                (bias, replace(base_spec, split_k=2)),
            ),
        )
        worst_multi = max(worst_multi, multi_probe(base_spec, bs, k))
    return max(all_launched_spills(target, probes), worst_multi)


def _probe_amd_lds_spills(
    target: AcceleratorTarget,
    fixture_fn: Callable[[int, int, int], tuple[PreparedLinearFixture, torch.Tensor]],
    multi_probe: Callable[[amd_launch.AmdLaunchSpec, int, int], int],
    cfg: WarpTileConfig,
) -> int:
    probes: list[Callable[[], object]] = []
    peak_rpw = cfg.block_n // cfg.warps_n
    worst_multi = 0
    for rows, ks in ((1, (1024, 4096, 8192, 16384)), (4, (4096, 8192, 16384)), (8, (4096,))):
        for k in ks:
            bpr = k // 256
            tile_b = amd_tuning.resolve_lds_tile_b(bpr, rows)
            # Runtime steps rows_per_warp down toward 1 at mid-N and forces 1 on tiled LDS;
            # probe both rpw=1 (multi_row=False) and peak_rpw (multi_row=True when > 1).
            rpws = (1,) if (tile_b > 0 or peak_rpw == 1) else (1, peak_rpw)
            fix, bias = fixture_fn(256, rows, k)
            nw = amd_tuning.clamp_lds_warps(bpr, cfg.warps_n)
            for rpw in rpws:
                spec = amd_launch.AmdGemvLdsLaunch(
                    block_m=rows, num_warps=nw, rows_per_warp=rpw, tile_b=tile_b
                )
                _append_layout_probes(
                    probes, amd_launch.launch_gemv_multiwarp_lds, fix, ((None, spec), (bias, spec))
                )
                worst_multi = max(worst_multi, multi_probe(spec, 256, k))
    return max(all_launched_spills(target, probes), worst_multi)


def _prepare_amd_gemv(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[tuple[TraitValue, ...], WarpTileConfig]:
    prod = resolve_prod_tuning(amd_tuning.resolve_arch_tuning, target)
    num_sms = max(1, device_multiprocessor_count(dev))
    calib_n = 128 * num_sms

    @cache
    def make_be(bs: int, cfg: WarpTileConfig) -> amd_backend.AmdBackend:
        entries = {**prod.gemv.entries, (bs,): cfg}
        return amd_backend.make_backend(
            replace(
                prod,
                gemv=TraitTable(traits=prod.gemv.traits, entries=entries),
                gemv_max_rows=DispatchThreshold(
                    limit=max(prod.gemv_max_rows.limit, amd_tuning.GEMV_MULTIWARP_MAX_ROWS)
                ),
            )
        )

    @cache
    def _spill_fixture(bs: int, rows: int, k: int) -> tuple[PreparedLinearFixture, torch.Tensor]:
        fix = make_prepared_fixture(
            dev, rows=rows, out_features=256, in_features=k, block_size=bs, seed=910 + bs + rows + k
        )
        return fix, torch.zeros(256, device=dev, dtype=torch.bfloat16)

    ring = ColdWeightRing(dev, dtype=torch.uint8)
    multi_probe = _make_amd_multi_spill_probe(target)

    def runners(
        key: tuple[TraitValue, ...],
    ) -> list[Callable[[WarpTileConfig], torch.Tensor]]:
        bs = int(key[0])
        # At bs=256, wave runs for rows>4 & bpr>16 (e.g. M=6 K=5376/8192) or 4B-aligned bitstreams.
        workloads: tuple[tuple[int, int, int], ...] = (
            ((6, 5376, 8), (6, 8192, 8), (1, 4096, 4))
            if bs == 256
            else ((1, 4096, 8), (4, 4096, 8))
        )
        out: list[Callable[[WarpTileConfig], torch.Tensor]] = []
        for rows, k, align in workloads:
            fix = make_prepared_fixture(
                dev,
                rows=rows,
                out_features=calib_n,
                in_features=k,
                block_size=bs,
                seed=400 + bs + rows * 31 + k + align,
            )
            inp = fixture_plan_inputs(target, fix, num_sms=num_sms)
            if align < 8:
                inp = replace(inp, bs_len_align=align)
            out.append(
                make_cached_plan_runner(
                    lambda cfg, _bs=bs: make_be(_bs, cfg),
                    fix,
                    inp,
                    label="AMD GEMV",
                    expected_plan="gemv",
                    bitstream_ring=ring.views(fix.bitstreams, max_slots=48),
                )
            )
        return out

    return StageHarness(
        runners=runners,
        spills=lambda key, cfg: _probe_amd_wave_spills(
            target, _spill_fixture, multi_probe, int(key[0]), cfg
        ),
    )


def _prepare_amd_gemv_lds(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[str, WarpTileConfig]:
    prod = resolve_prod_tuning(amd_tuning.resolve_arch_tuning, target)
    num_sms = max(1, device_multiprocessor_count(dev))
    calib_n = 128 * num_sms

    @cache
    def make_be(cfg: WarpTileConfig) -> amd_backend.AmdBackend:
        return amd_backend.make_backend(
            replace(
                prod,
                gemv_lds=cfg,
                gemv_max_rows=DispatchThreshold(
                    limit=max(prod.gemv_max_rows.limit, amd_tuning.GEMV_MULTIWARP_MAX_ROWS)
                ),
            )
        )

    @cache
    def _spill_fixture(bs: int, rows: int, k: int) -> tuple[PreparedLinearFixture, torch.Tensor]:
        fix = make_prepared_fixture(
            dev, rows=rows, out_features=256, in_features=k, block_size=bs, seed=940 + bs + rows + k
        )
        return fix, torch.zeros(256, device=dev, dtype=torch.bfloat16)

    ring = ColdWeightRing(dev, dtype=torch.uint8)
    multi_probe = _make_amd_multi_spill_probe(target)

    def runners(_shape: str) -> list[Callable[[WarpTileConfig], torch.Tensor]]:
        out: list[Callable[[WarpTileConfig], torch.Tensor]] = []
        for rows, k in ((1, 4096), (2, 5376), (4, 4096), (1, 8192)):
            fix = make_prepared_fixture(
                dev,
                rows=rows,
                out_features=calib_n,
                in_features=k,
                block_size=256,
                seed=450 + rows * 31 + k + calib_n,
            )
            inp = fixture_plan_inputs(target, fix, num_sms=num_sms)
            out.append(
                make_cached_plan_runner(
                    make_be,
                    fix,
                    inp,
                    label="AMD GEMV LDS",
                    expected_plan="gemv_multiwarp",
                    bitstream_ring=ring.views(fix.bitstreams, max_slots=48),
                )
            )
        return out

    return StageHarness(
        runners=runners,
        spills=lambda _s, cfg: _probe_amd_lds_spills(target, _spill_fixture, multi_probe, cfg),
    )


GEMV = register_trait_stage(
    stage_id="trellis_linear.gemv",
    backends=("hip",),
    description=(
        "Tune AMD RDNA4 Trellis 1-warp wave gemv TraitTable[WarpTileConfig] per block_size "
        "under cold-DRAM HIP Graphs with zero-spill verification."
    ),
    tuning=amd_tuning,
    stage_field="gemv",
    prepare=_prepare_amd_gemv,
    use_cuda_graph=True,
    cold_l2=False,
)

GEMV_LDS = register_fixed_stage(
    stage_id="trellis_linear.gemv_lds",
    backends=("hip",),
    description=(
        "Tune AMD RDNA4 Trellis bs=256 multi-warp LDS gemv_lds WarpTileConfig "
        "under cold-DRAM HIP Graphs with zero-spill verification."
    ),
    tuning=amd_tuning,
    stage_field="gemv_lds",
    prepare=_prepare_amd_gemv_lds,
    use_cuda_graph=True,
    cold_l2=False,
)


# ---------------------------------------------------------------------------
# AMD GEMV -> GEMM & GEMM -> Scratch Row Crossovers
# ---------------------------------------------------------------------------

GEMV_MAX_ROWS = register_threshold_stage(
    stage_id="trellis_linear.gemv_max_rows",
    backends=("hip",),
    description=(
        "Tune AMD RDNA4 dot4 Trellis decode GEMV vs LDS WMMA GEMM row crossover "
        "under cold-DRAM HIP Graphs."
    ),
    tuning=amd_tuning,
    stage_field="gemv_max_rows",
    enable_reason="use dot4 Trellis decode GEMV",
    disable_reason="use LDS WMMA Trellis GEMM",
    prepare=lambda dev, target: build_gemv_max_rows_harness(
        dev,
        target,
        resolve=amd_tuning.resolve_arch_tuning,
        make_backend=amd_backend.make_backend,
        label="AMD GEMV/GEMM crossover",
    ),
    use_cuda_graph=True,
    cold_l2=False,
)

GEMM_MAX_ROWS = register_threshold_stage(
    stage_id="trellis_linear.gemm_max_rows",
    backends=("hip",),
    description=(
        "Tune AMD RDNA4 fused LDS WMMA Trellis GEMM vs scratch-decode + ConvRotInt8 crossover."
    ),
    tuning=amd_tuning,
    stage_field="gemm_max_rows",
    enable_reason="use fused LDS WMMA Trellis GEMM",
    disable_reason="use chunked scratch-decode + ConvRotInt8 GEMM",
    prepare=lambda dev, target: build_gemm_max_rows_harness(
        dev,
        target,
        resolve=amd_tuning.resolve_arch_tuning,
        make_backend=amd_backend.make_backend,
    ),
    use_cuda_graph=False,
    cold_l2=True,
)

__all__ = [
    "GEMM",
    "GEMM_MAX_ROWS",
    "GEMV",
    "GEMV_LDS",
    "GEMV_MAX_ROWS",
]
