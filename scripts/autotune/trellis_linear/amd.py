"""AMD gfx1200/gfx1201 V2 autotuning stage definitions for ConvRot Trellis W8A8 linear."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from functools import cache

import torch

from piper_kernels._triton.targets import (
    GFX1201_INT8_ACCUMULATOR_SEED,
    AcceleratorTarget,
    device_multiprocessor_count,
    gfx1201_int8_accumulator_seed,
)
from piper_kernels._tuning import DispatchThreshold, WarpTileConfig, WaveSchedule, WaveTile
from piper_kernels.ops._linear.convrot.trellis._amd import backend as amd_backend
from piper_kernels.ops._linear.convrot.trellis._amd import launch as amd_launch
from piper_kernels.ops._linear.convrot.trellis._amd import tuning as amd_tuning

from .._v2 import register_threshold_stage, register_wave_schedule_stage
from ..engine import (
    ColdWeightRing,
    StageHarness,
    all_launched_spills,
    resolve_prod_tuning,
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
# Canonical prepared AMD GEMV variant/tile entries calibrated for select_splitk_tile.
_AMD_GEMV_TILE_SHAPES: tuple[tuple[str, int, int], ...] = (
    ("splitk", 8, 1),
    ("lds", 8, 8),
    ("lds", 8, 16),
    ("lds", 8, 32),
    ("wave", 8, 1),
)
_GEMM_CALIB_WAVES = 4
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
    n_wide = _GEMM_CALIB_WAVES * max(bn for _, bn in _AMD_GEMM_TILE_SHAPES) * num_sms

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

    def spills(_shape: tuple[int, int], cfg: WarpTileConfig) -> int:
        probes: list[Callable[[], object]] = []
        split_ks = (1, 2) if cfg.block_m <= amd_tuning.GEMM_SPLITK_MAX_BLOCK_M else (1,)
        seeds = (0, GFX1201_INT8_ACCUMULATOR_SEED) if use_seed else (0,)
        for bs, fix in spill_fixtures.items():
            block_k = amd_tuning.gemm_tile_block_k(cfg, bs)
            uniform_bs = fix.bitstreams.view(fix.block_scales.shape[0], -1)
            for sk in split_ks:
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
        return all_launched_spills(target, probes)

    ring = ColdWeightRing(dev, dtype=torch.uint8)

    def runners(
        shape: tuple[int, int],
    ) -> list[Callable[[WarpTileConfig], torch.Tensor]]:
        bm, _bn = shape
        fix = make_prepared_fixture(
            dev,
            rows=bm,
            out_features=n_wide,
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
                bitstream_ring=ring.views(fix.bitstreams),
            )
        ]

    return StageHarness(runners=runners, spills=spills)


GEMM = register_wave_schedule_stage(
    stage_id="trellis_linear.gemm",
    backends=("hip",),
    description=(
        "Tune AMD RDNA4 Trellis gemm WaveSchedule[WarpTileConfig] and wave_cost "
        "under cold-DRAM HIP Graphs."
    ),
    tuning=amd_tuning,
    stage_field="gemm",
    tile_shapes=_AMD_GEMM_TILE_SHAPES,
    work_scale=lambda tile: float(tile.block_n),
    prune_dominated=False,
    prepare=_prepare_amd_gemm,
    use_cuda_graph=True,
    cold_l2=False,
)


# ---------------------------------------------------------------------------
# AMD Prepared W8A8 GEMV WaveSchedule (writable -> gemv: splitk / lds / wave)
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


def _probe_amd_gemv_spills(
    target: AcceleratorTarget,
    fixture_fn: Callable[[int, int, int], tuple[PreparedLinearFixture, torch.Tensor]],
    cfg: WarpTileConfig,
) -> int:
    probes: list[Callable[[], object]] = []
    if cfg.variant == "splitk":
        for rows in (1, 4, 8):
            for k in (2048, 4096, 8192):
                bpr = k // 256
                wk = amd_tuning.resolve_splitk_warps(bpr, cfg.warps_k)
                if wk <= 0:
                    continue
                fix, bias = fixture_fn(256, rows, k)
                spec = amd_launch.AmdGemvSplitkLaunch(
                    block_m=rows, num_warps=wk, bpw_k=amd_tuning.resolve_splitk_bpw(bpr, wk)
                )
                _append_layout_probes(
                    probes,
                    amd_launch.launch_gemv_multiwarp_splitk,
                    fix,
                    ((None, spec), (bias, spec)),
                )
        return all_launched_spills(target, probes)

    if cfg.variant == "lds":
        rpw = cfg.block_n // cfg.warps_n
        for rows, ks in ((1, (1024, 4096, 8192)), (4, (4096, 8192)), (8, (4096,))):
            for k in ks:
                bpr = k // 256
                tile_b = amd_tuning.resolve_lds_tile_b(bpr, rows)
                fix, bias = fixture_fn(256, rows, k)
                spec = amd_launch.AmdGemvLdsLaunch(
                    block_m=rows,
                    num_warps=amd_tuning.clamp_lds_warps(bpr, cfg.warps_n),
                    rows_per_warp=1 if tile_b > 0 else rpw,
                    tile_b=tile_b,
                )
                _append_layout_probes(
                    probes, amd_launch.launch_gemv_multiwarp_lds, fix, ((None, spec), (bias, spec))
                )
        return all_launched_spills(target, probes)

    for bs in (256, 128, 64):
        for rows in (1, 4, 8):
            fix, bias = fixture_fn(bs, rows, max(4096, 32 * bs))
            base_spec = amd_launch.AmdGemvLaunch(
                block_m=rows, grid_n=256, split_k=1, unroll_k=cfg.num_stages
            )
            _append_layout_probes(
                probes,
                amd_launch.launch_gemv,
                fix,
                ((None, base_spec), (bias, base_spec), (None, replace(base_spec, split_k=2))),
            )
    return all_launched_spills(target, probes)


def _prepare_amd_gemv(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[tuple[str, int, int], WarpTileConfig]:
    prod = resolve_prod_tuning(amd_tuning.resolve_arch_tuning, target)
    num_sms = max(1, device_multiprocessor_count(dev))
    # 128 * num_sms is an exact multiple of (block_n * target_waves) for every legal
    # splitk / lds / wave candidate, giving zero wave-tail bias across all variants.
    calib_n = 128 * num_sms

    @cache
    def make_be(cfg: WarpTileConfig) -> amd_backend.AmdBackend:
        return amd_backend.make_backend(
            replace(
                prod,
                gemv=WaveSchedule(tiles=(WaveTile(cfg),)),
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

    def runners(
        shape: tuple[str, int, int],
    ) -> list[Callable[[WarpTileConfig], torch.Tensor]]:
        expected = "gemv" if shape[0] == "wave" else "gemv_multiwarp"
        out: list[Callable[[WarpTileConfig], torch.Tensor]] = []
        # Include K=8192 (bpr=32) alongside K=4096 (bpr=16) so splitk warps_k in {4, 8, 16}
        # resolve to distinct warp counts without aliasing.
        for rows, k in ((1, 4096), (4, 4096), (1, 8192)):
            fix = make_prepared_fixture(
                dev,
                rows=rows,
                out_features=calib_n,
                in_features=k,
                block_size=256,
                seed=400 + rows * 31 + k + calib_n,
            )
            inp = fixture_plan_inputs(target, fix, num_sms=num_sms)
            out.append(
                make_cached_plan_runner(make_be, fix, inp, label="AMD GEMV", expected_plan=expected)
            )
        return out

    return StageHarness(
        runners=runners,
        spills=lambda _s, cfg: _probe_amd_gemv_spills(target, _spill_fixture, cfg),
    )


GEMV = register_wave_schedule_stage(
    stage_id="trellis_linear.gemv",
    backends=("hip",),
    description=(
        "Tune AMD RDNA4 Trellis gemv WaveSchedule[WarpTileConfig] (splitk / lds / wave) "
        "and wave_cost under HIP Graphs."
    ),
    tuning=amd_tuning,
    stage_field="gemv",
    tile_shapes=_AMD_GEMV_TILE_SHAPES,
    work_scale=lambda tile: float(tile.block_n),
    prune_dominated=False,
    prepare=_prepare_amd_gemv,
    use_cuda_graph=True,
    cold_l2=True,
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
    "GEMV_MAX_ROWS",
]
