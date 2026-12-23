"""AMD gfx1200/gfx1201 Model C autotuning stage definitions for ConvRot Trellis W8A8 linear."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
from functools import cache

import torch

from piper_kernels._triton.targets import (
    GFX1201_INT8_ACCUMULATOR_SEED,
    AcceleratorTarget,
    device_sm_count,
)
from piper_kernels.ops._linear.convrot.trellis._amd import backend as amd_backend
from piper_kernels.ops._linear.convrot.trellis._amd import kernels as amd_kernels
from piper_kernels.ops._linear.convrot.trellis._amd import launch as amd_launch
from piper_kernels.ops._linear.convrot.trellis._amd import tuning as amd_tuning

from ..engine import (
    CandidateFamily,
    ColdWeightRing,
    Guard,
    ShapeResult,
    StageDefinition,
    StageHarness,
    StageReport,
    VendorPlugin,
    all_launched_spills,
    bound_sort_key,
    compress_rules,
    prune_subsumed_rules,
    register_stage,
    triton_spills,
)
from ._harness import (
    PreparedLinearFixture,
    fixture_plan_inputs,
    make_cached_plan_runner,
    make_prepared_fixture,
    register_scratch_stage,
)

_AMD = VendorPlugin(
    backends=("hip",),
    tuning=amd_tuning,
    resolve=amd_tuning.resolve_arch_tuning,
    make_backend=amd_backend.make_backend,
)

# Canonical LDS W8A8 WMMA GEMM tile geometries; the occupancy-cost selector picks at runtime.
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

type _AmdGemvShape = tuple[int, int, int | None, int | None]

# Prepared AMD GEMV sweep regimes: (block_size, rows, max_n_per_sm, max_in_features).
# - bs=256 M=1: shallow-K (<=2048), mid-K (<=4096), deep-K tiny/mid/wide-N
# - bs=256 M=2..8: whole-LDS (<=4096) vs deep-K (>4096) tiny/mid/wide-N
# - wave (bs=128/64 + bs=256 fallback): tiny-N deep-K Split-K (n_per_sm=4) vs general N catch-all
_AMD_GEMV_SHAPES: tuple[_AmdGemvShape, ...] = (
    (256, 1, 8, 2048),
    (256, 1, None, 2048),
    (256, 1, 8, None),
    (256, 1, None, 4096),
    (256, 1, 192, None),
    (256, 1, None, None),
    (256, 2, None, 4096),
    (256, 4, None, 4096),
    (256, 4, 8, None),
    (256, 4, None, None),
    (256, 6, None, 4096),
    (256, 6, None, None),
    (256, 8, None, 4096),
    (256, 8, 8, None),
    (256, 8, None, None),
    (128, 1, 4, None),
    (128, 1, None, None),
    (64, 1, 4, None),
    (64, 1, None, None),
)


# ---------------------------------------------------------------------------
# AMD LDS W8A8 WMMA GEMM tile palette (writable -> gemm.tiles)
# ---------------------------------------------------------------------------


def _match_amd_gemm_tile_prod(
    arch: amd_tuning.AmdArchTuning, shape: tuple[int, int]
) -> amd_tuning.AmdGemmTileConfig:
    bm, bn = shape
    for tile in arch.gemm.tiles:
        if (tile.block_m, tile.block_n) == (bm, bn):
            return replace(tile, cta_cost=1.0)
    raise ValueError(f"AMD gemm.tiles is missing canonical shape {(bm, bn)}")


def _build_amd_gemm_tiles_patch(
    report: StageReport[tuple[int, int], amd_tuning.AmdGemmTileConfig],
) -> dict[str, tuple[amd_tuning.AmdGemmTileConfig, ...]]:
    """Attach normalized per-CTA relative costs measured on exact-wave wide-N workloads."""
    if not report.results:
        raise ValueError("_build_amd_gemm_tiles_patch received empty results")
    # Every shape runs the same exact-wave unsplit (N=4*128*num_sms, K=4096, bs=256) matrix with
    # M=block_m (m_tiles=1, n_tiles=N/block_n), so per-CTA time scales with winner_ms * block_n.
    raw = [res.winner_ms * res.winner.block_n for res in report.results]
    base = raw[0]
    if not (0.0 < base < float("inf")):
        raise ValueError(f"_build_amd_gemm_tiles_patch got non-finite/non-positive base {base}")
    return {
        "tiles": tuple(
            replace(res.winner, cta_cost=max(0.01, round(cost / base, 2)))
            for res, cost in zip(report.results, raw, strict=True)
        )
    }


def _prepare_amd_gemm(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[tuple[int, int], amd_tuning.AmdGemmTileConfig]:
    prod = _AMD.resolve_prod(target)
    num_sms = max(1, device_sm_count(dev))
    # 4 * 128 * num_sms gives exact integer waves and split_k=1 for every block_n in {32, 64, 128}
    # and num_warps in {4, 8, 16, 32}, avoiding wave-tail bias in cta_cost measurements.
    n_wide = 4 * 128 * num_sms

    @cache
    def make_be(cfg: amd_tuning.AmdGemmTileConfig) -> amd_backend.AmdBackend:
        return amd_backend.make_backend(replace(prod, gemm=replace(prod.gemm, tiles=(cfg,))))

    spill_fixtures: dict[int, PreparedLinearFixture] = {
        bs: make_prepared_fixture(
            dev, rows=64, out_features=1024, in_features=2048, block_size=bs, seed=710 + bs
        )
        for bs in (256, 128, 64)
    }
    spill_bias = torch.zeros(1024, device=dev, dtype=torch.bfloat16)

    def spills(_shape: tuple[int, int], cfg: amd_tuning.AmdGemmTileConfig) -> int:
        probes: list[Callable[[], object]] = []
        split_ks = (1, 2) if cfg.block_m <= amd_tuning.GEMM_SPLITK_MAX_BLOCK_M else (1,)
        seeds = (0, GFX1201_INT8_ACCUMULATOR_SEED) if prod.gemm.use_int8_accumulator_seed else (0,)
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

    ring = ColdWeightRing(dev, dtype=torch.uint8, seed=199)

    def runners(
        shape: tuple[int, int],
    ) -> list[Callable[[amd_tuning.AmdGemmTileConfig], torch.Tensor]]:
        bm, _bn = shape
        # 4.5-bpw (144 B/block, 2304 B/row at K=4096) avoids RDNA4's 1024 B GDDR6 channel-aliasing
        # stride on uniform 4.0-bpw (2048 B/row) so cta_cost reflects true tile throughput.
        fix = make_prepared_fixture(
            dev,
            rows=bm,
            out_features=n_wide,
            in_features=4096,
            block_size=256,
            code_bits=4.5,
            seed=250,
        )
        inp = fixture_plan_inputs(target, fix, num_sms=num_sms)
        return [
            make_cached_plan_runner(
                make_be,
                fix,
                inp,
                label="AMD GEMM",
                bitstream_ring=ring.views(fix.bitstreams, max_slots=16),
            )
        ]

    return StageHarness(runners=runners, spills=spills)


GEMM = register_stage(
    StageDefinition[tuple[int, int], amd_tuning.AmdGemmTileConfig](
        stage_id="trellis_linear.gemm",
        backends=("hip",),
        description=(
            "Tune AMD gemm.tiles warp layout, stages, and per-CTA costs under cold-DRAM HIP Graphs."
        ),
        tuning=amd_tuning,
        patch_field="gemm",
        shapes=_AMD_GEMM_TILE_SHAPES,
        space=(
            CandidateFamily(
                amd_tuning.AmdGemmTileConfig,
                name="AmdGemmTileConfig",
                axes={
                    "block_m": lambda _t, s: (s[0],),
                    "block_n": lambda _t, s: (s[1],),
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
                    "num_stages": (1, 2),
                },
                where=(
                    Guard(
                        "accumulator VGPRs/lane <= 64 (RDNA4 wave32 256-VGPR file; >=128 spills)",
                        lambda _t, _s, c: (c.block_m * c.block_n) // (32 * c.num_warps) <= 64,
                    ),
                ),
            ),
        ),
        spill_key=lambda _s, c: (c.block_m, c.block_n, c.warps_m, c.num_warps, c.num_stages),
        prod_cfg=_match_amd_gemm_tile_prod,
        build_patch=_build_amd_gemm_tiles_patch,
        candidate_patch=lambda _s, c: {"tiles": (c,)},
        prepare=_prepare_amd_gemm,
        coarse_anchor_only=False,
        use_cuda_graph=True,
        cold_l2=False,
    )
)


# ---------------------------------------------------------------------------
# AMD Prepared W8A8 GEMV (writable -> gemv.rules: splitk / lds / wave)
# ---------------------------------------------------------------------------


def _match_amd_gemv_prod(
    arch: amd_tuning.AmdArchTuning, shape: _AmdGemvShape
) -> amd_tuning.AmdGemvConfig:
    bs, rows, n_per_sm, max_k = shape
    out_features = 10_000 if n_per_sm is None else n_per_sm
    if max_k is not None:
        in_features = max_k
    elif n_per_sm == 4:
        in_features = 65536 if bs == 256 else 32768
    elif bs == 256 and rows <= amd_tuning.GEMV_MULTIWARP_MAX_ROWS:
        in_features = 8192
    else:
        in_features = 4096
    return amd_tuning.match_gemv_config(
        arch,
        block_size=bs,
        rows=rows,
        out_features=out_features,
        in_features=in_features,
        num_sms=1,
    )


def _prune_amd_gemv_rules(rules: Sequence[amd_tuning.AmdGemvRule]) -> list[amd_tuning.AmdGemvRule]:
    return prune_subsumed_rules(
        rules,
        exact=lambda r: r.block_size,
        bounds=lambda r: (r.max_rows, r.max_n_per_sm, r.max_in_features),
        cfg=lambda r: r.cfg,
    )


def _build_multiwarp_gemv_rules(
    mw_res: list[ShapeResult[_AmdGemvShape, amd_tuning.AmdGemvConfig]],
) -> tuple[list[amd_tuning.AmdGemvRule], list[amd_tuning.AmdGemvRule]]:
    def _to_rule(r: ShapeResult[_AmdGemvShape, amd_tuning.AmdGemvConfig]) -> amd_tuning.AmdGemvRule:
        return amd_tuning.AmdGemvRule(
            block_size=256,
            max_rows=r.shape[1],
            max_n_per_sm=r.shape[2],
            max_in_features=r.shape[3],
            cfg=r.winner,
        )

    def _sort_key(
        r: ShapeResult[_AmdGemvShape, amd_tuning.AmdGemvConfig],
    ) -> tuple[int, int, int, int, int]:
        _, rows, max_n, max_k = r.shape
        n_unb, n_val = bound_sort_key(max_n)
        if max_k == 2048:
            return (0, rows, n_unb, n_val, 0)
        if rows == 1 and max_k is None and max_n == 8:
            return (1, 0, 0, 0, 0)
        if max_k is not None:
            return (2, max_k, rows, n_unb, n_val)
        return (3, n_unb, n_val, rows, 0)

    # Order shadow-free: K<=2048 -> M=1 tiny-N deep-K -> K<=4096 (by M) -> deep-K (by N, then M).
    # Peel trailing wide-N deep-K wave fallbacks so they compress with the wave catch-all.
    ordered = sorted(mw_res, key=_sort_key)
    split = len(ordered)
    while (
        split > 0
        and ordered[split - 1].shape[2] is None
        and ordered[split - 1].shape[3] is None
        and isinstance(ordered[split - 1].winner, amd_tuning.AmdGemvWaveConfig)
    ):
        split -= 1
    return (
        _prune_amd_gemv_rules([_to_rule(r) for r in ordered[:split]]),
        [_to_rule(r) for r in ordered[split:]],
    )


def _build_wave_gemv_rules(
    wave_res: list[ShapeResult[_AmdGemvShape, amd_tuning.AmdGemvConfig]],
    deep_wide_wave: Sequence[amd_tuning.AmdGemvRule],
) -> list[amd_tuning.AmdGemvRule]:
    compressed = compress_rules(
        wave_res, exact_key=lambda s: (s[0], s[2]), range_key=lambda s: s[1]
    )
    default_bs = min((bs for (bs, _), _, _ in compressed), default=None)
    # Emit narrow-N (max_n_per_sm is not None) wave rules before bs=256 wide-N deep-K wave rules
    # and wide-N wave rules, with specific block_size tiers ahead of the block_size=None catch-all,
    # then let wildcard-aware prune_subsumed_rules collapse all redundant entries shadow-free.
    ordered = sorted(
        compressed,
        key=lambda row: (
            0 if row[0][1] is not None else 1,
            0 if row[0][0] != default_bs else 1,
            -row[0][0],
            bound_sort_key(row[0][1]),
            bound_sort_key(row[1]),
        ),
    )
    raw = [
        amd_tuning.AmdGemvRule(
            block_size=None if bs == default_bs else bs,
            max_rows=bound,
            max_n_per_sm=n_tier,
            cfg=cfg,
        )
        for (bs, n_tier), bound, cfg in ordered
    ]
    narrow = [r for r in raw if r.max_n_per_sm is not None]
    wide = [r for r in raw if r.max_n_per_sm is None]
    return _prune_amd_gemv_rules([*narrow, *deep_wide_wave, *wide])


def build_amd_gemv_rules(
    report: StageReport[_AmdGemvShape, amd_tuning.AmdGemvConfig],
) -> tuple[amd_tuning.AmdGemvRule, ...]:
    """Compress winning AMD prepared GEMV configs into minimal ordered ``AmdGemvRule`` rows."""
    mw_res = [
        r
        for r in report.results
        if r.shape[0] == 256 and r.shape[1] <= amd_tuning.GEMV_MULTIWARP_MAX_ROWS
    ]
    wave_res = [
        r
        for r in report.results
        if not (r.shape[0] == 256 and r.shape[1] <= amd_tuning.GEMV_MULTIWARP_MAX_ROWS)
    ]
    mw_rules, deep_wide_wave_rules = _build_multiwarp_gemv_rules(mw_res)
    wave_rules = _build_wave_gemv_rules(wave_res, deep_wide_wave_rules)
    rules = [*mw_rules, *wave_rules]
    if not rules or not isinstance(rules[-1].cfg, amd_tuning.AmdGemvWaveConfig):
        rules.append(amd_tuning.AmdGemvRule(cfg=amd_tuning.AmdGemvWaveConfig()))
    else:
        rules[-1] = amd_tuning.AmdGemvRule(cfg=rules[-1].cfg)
    return tuple(rules)


# Representative (n_per_sm_mult, in_features) pairs per AMD GEMV regime.
# Tiny-N (n=4) uses deep K to exceed TRELLIS_SPLITK_MIN_WEIGHT_BYTES (2 MiB) and exercise Split-K;
# general wave tiers include n=64 (2048 on 32 WGPs) so max_split_k=1 vs >1 is measured directly.
_AMD_GEMV_WORKLOAD_SPECS: dict[_AmdGemvShape, tuple[tuple[int, int], ...]] = {
    (256, 1, 8, 2048): ((8, 1024), (8, 2048)),
    (256, 1, None, 2048): ((64, 2048), (128, 2048), (256, 2048)),
    (256, 1, 8, None): ((4, 4096), (8, 4096), (8, 6656), (8, 8192), (8, 19968)),
    (256, 1, None, 4096): ((64, 3840), (128, 4096), (256, 4096)),
    (256, 1, 192, None): ((64, 6656), (145, 6656), (168, 5376)),
    (256, 1, None, None): ((208, 19968), (256, 8192), (1024, 6656)),
    (256, 2, None, 4096): ((64, 3072), (64, 4096), (128, 4096), (256, 4096)),
    (256, 4, None, 4096): ((64, 3840), (64, 4096), (128, 4096), (256, 4096)),
    (256, 4, 8, None): ((8, 6656), (8, 8192), (8, 19968)),
    (256, 4, None, None): ((145, 6656), (256, 8192), (208, 19968), (1024, 6656)),
    (256, 6, None, 4096): ((64, 2048), (192, 2048), (64, 4096), (128, 4096), (256, 4096)),
    (256, 6, None, None): ((128, 6656), (208, 19968)),
    (256, 8, None, 4096): ((64, 2048), (192, 2048), (64, 4096), (128, 4096), (256, 4096)),
    (256, 8, 8, None): ((8, 6656), (8, 8192), (8, 19968)),
    (256, 8, None, None): ((128, 6656), (208, 19968)),
    (128, 1, 4, None): ((4, 32768),),
    (128, 1, None, None): ((64, 4096), (256, 4096), (256, 8192)),
    (64, 1, 4, None): ((4, 32768),),
    (64, 1, None, None): ((64, 2048), (256, 2048), (256, 4096)),
}


def _amd_gemv_workloads(shape: _AmdGemvShape, num_sms: int) -> tuple[tuple[int, int], ...]:
    """Return representative ``(out_features, in_features)`` pairs for one AMD GEMV regime."""
    return tuple((max(64, n_mult * num_sms), k) for n_mult, k in _AMD_GEMV_WORKLOAD_SPECS[shape])


def _splitk_warps_k_canonical(shape: _AmdGemvShape, warps_k: int) -> bool:
    """Reject ``warps_k`` aliases that resolve identically to another candidate on ``shape``."""
    _, rows, _, max_k = shape
    if max_k == 2048:
        return warps_k in (2, 4, 8)
    if max_k == 4096:
        return warps_k in (4, 8)
    return warps_k in ((4, 8, 16) if rows == 1 else (8, 16))


def _make_prepared_probe(
    launch_fn: Callable[..., object],
    fix: PreparedLinearFixture,
    bias: torch.Tensor | None,
    spec: object,
) -> Callable[[], object]:
    return lambda f=fix, b=bias, s=spec: launch_fn(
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


def _probe_amd_gemv_spills(
    fixture_fn: Callable[[int, int, int], tuple[PreparedLinearFixture, torch.Tensor]],
    shape: _AmdGemvShape,
    cfg: amd_tuning.AmdGemvConfig,
) -> int:
    bs, rows, _, max_k = shape
    block_m = rows
    if isinstance(cfg, amd_tuning.AmdGemvSplitkConfig):
        probe_ks: tuple[int, ...] = (
            (2048,)
            if max_k == 2048
            else ((3072, 4096) if max_k == 4096 else (4096, 6656, 8192, 19968))
        )
        probes: list[Callable[[], object]] = []
        for k in probe_ks:
            bpr = k // 256
            wk = amd_tuning.resolve_splitk_warps(bpr, cfg.warps_k)
            if wk <= 0:
                continue
            fix, bias = fixture_fn(256, rows, k)
            spec = amd_launch.AmdGemvSplitkLaunch(
                block_m=block_m, num_warps=wk, bpw_k=amd_tuning.resolve_splitk_bpw(bpr, wk)
            )
            probes.extend(
                _make_prepared_probe(amd_launch.launch_gemv_multiwarp_splitk, fix, pb, spec)
                for pb in (None, bias)
            )
        return triton_spills(
            amd_kernels.trellis_int8_dot4_splitk_gemv_amd_kernel, probes, include_amd_sgpr=True
        )

    if isinstance(cfg, amd_tuning.AmdGemvLdsConfig):
        probe_ks = (
            (768, 1024, 2048)
            if max_k == 2048
            else ((3840, 4096) if max_k == 4096 else (6656, 8192, 19968))
        )
        probes = []
        for k in probe_ks:
            bpr = k // 256
            tile_b = amd_tuning.resolve_lds_tile_b(bpr, rows)
            fix, bias = fixture_fn(256, rows, k)
            spec = amd_launch.AmdGemvLdsLaunch(
                block_m=block_m,
                num_warps=amd_tuning.clamp_lds_warps(bpr, cfg.num_warps),
                rows_per_warp=1 if tile_b > 0 else cfg.rows_per_warp,
                tile_b=tile_b,
            )
            probes.extend(
                _make_prepared_probe(amd_launch.launch_gemv_multiwarp_lds, fix, pb, spec)
                for pb in (None, bias)
            )
        return triton_spills(
            amd_kernels.trellis_int8_dot4_lds_gemv_amd_kernel, probes, include_amd_sgpr=True
        )

    fix, bias = fixture_fn(bs, rows, max(4096, 32 * bs))
    base_spec = amd_launch.AmdGemvLaunch(
        block_m=block_m, grid_n=256, split_k=1, unroll_k=cfg.unroll_k
    )
    wave_cases: list[tuple[torch.Tensor | None, amd_launch.AmdGemvLaunch]] = [
        (None, base_spec),
        (bias, base_spec),
    ]
    if cfg.max_split_k > 1:
        wave_cases.append((None, replace(base_spec, split_k=2)))
    probes = [
        _make_prepared_probe(amd_launch.launch_gemv, fix, pb, spec) for pb, spec in wave_cases
    ]
    return triton_spills(
        amd_kernels.trellis_int8_dot4_gemv_amd_kernel, probes, include_amd_sgpr=True
    )


def _amd_gemv_rules(cfg: amd_tuning.AmdGemvConfig) -> tuple[amd_tuning.AmdGemvRule, ...]:
    if isinstance(cfg, amd_tuning.AmdGemvWaveConfig):
        return (amd_tuning.AmdGemvRule(cfg=cfg),)
    return (
        amd_tuning.AmdGemvRule(
            block_size=256, max_rows=amd_tuning.GEMV_MULTIWARP_MAX_ROWS, cfg=cfg
        ),
        amd_tuning.AmdGemvRule(cfg=amd_tuning.AmdGemvWaveConfig()),
    )


def _prepare_amd_gemv(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[_AmdGemvShape, amd_tuning.AmdGemvConfig]:
    make_be = _AMD.rules_backend(target, "gemv", _amd_gemv_rules)
    num_sms = max(1, device_sm_count(dev))

    @cache
    def _spill_fixture(bs: int, rows: int, k: int) -> tuple[PreparedLinearFixture, torch.Tensor]:
        fix = make_prepared_fixture(
            dev, rows=rows, out_features=256, in_features=k, block_size=bs, seed=910 + bs + rows + k
        )
        return fix, torch.zeros(256, device=dev, dtype=torch.bfloat16)

    def runners(shape: _AmdGemvShape) -> list[Callable[[amd_tuning.AmdGemvConfig], torch.Tensor]]:
        bs, rows, _, _ = shape
        out: list[Callable[[amd_tuning.AmdGemvConfig], torch.Tensor]] = []
        for n, k in _amd_gemv_workloads(shape, num_sms):
            fix = make_prepared_fixture(
                dev,
                rows=rows,
                out_features=n,
                in_features=k,
                block_size=bs,
                seed=400 + bs + rows + n + k,
            )
            inp = fixture_plan_inputs(target, fix, num_sms=num_sms)
            out.append(make_cached_plan_runner(make_be, fix, inp, label="AMD GEMV"))
        return out

    return StageHarness(
        runners=runners,
        spills=lambda s, c: _probe_amd_gemv_spills(_spill_fixture, s, c),
    )


GEMV = register_stage(
    StageDefinition[_AmdGemvShape, amd_tuning.AmdGemvConfig](
        stage_id="trellis_linear.gemv",
        backends=("hip",),
        description=(
            "Tune AMD gemv.rules (splitk / lds / wave) across bs=64/128/256, M=1..8, and N/K tiers."
        ),
        tuning=amd_tuning,
        rules_field="gemv",
        shapes=_AMD_GEMV_SHAPES,
        space=(
            CandidateFamily(
                amd_tuning.AmdGemvSplitkConfig,
                name="AmdGemvSplitkConfig",
                when=Guard(
                    "multi-warp intra-CTA Split-K requires bs=256 and rows <= 8",
                    lambda _t, s: s[0] == 256 and s[1] <= amd_tuning.GEMV_MULTIWARP_MAX_ROWS,
                ),
                axes={"warps_k": (2, 4, 8, 16)},
                where=(
                    Guard(
                        "skip warps_k aliases that resolve identically on this K regime",
                        lambda _t, s, c: _splitk_warps_k_canonical(s, c.warps_k),
                    ),
                ),
            ),
            CandidateFamily(
                amd_tuning.AmdGemvLdsConfig,
                name="AmdGemvLdsConfig",
                when=Guard(
                    "multi-warp LDS x_q requires bs=256 and (rows <= 4 or K <= 4096)",
                    lambda _t, s: (
                        s[0] == 256
                        and s[1] <= amd_tuning.GEMV_MULTIWARP_MAX_ROWS
                        and (s[1] <= 4 or (s[3] is not None and s[3] <= 4096))
                    ),
                ),
                axes={"num_warps": (4, 8, 16), "rows_per_warp": (1, 2, 4)},
            ),
            CandidateFamily(
                amd_tuning.AmdGemvWaveConfig,
                name="AmdGemvWaveConfig",
                axes={"unroll_k": (1, 2, 4), "max_split_k": (1, 2, 4, 8)},
            ),
        ),
        spill_key=lambda s, c: (s[0], s[1], s[3], c),
        prod_cfg=_match_amd_gemv_prod,
        build_rules=build_amd_gemv_rules,
        candidate_rule=lambda s, c: amd_tuning.AmdGemvRule(
            block_size=s[0], max_rows=s[1], max_n_per_sm=s[2], max_in_features=s[3], cfg=c
        ),
        prepare=_prepare_amd_gemv,
        coarse_anchor_only=False,
        use_cuda_graph=True,
    )
)


# ---------------------------------------------------------------------------
# AMD Infinity Cache Scratch-Decode Budget (writable -> scratch)
# ---------------------------------------------------------------------------

_AMD_SCRATCH_WORKLOADS: tuple[tuple[int, int, int, int], ...] = (
    (384, 8192, 12288, 32),
    (640, 8192, 4096, 256),
    (640, 8192, 12288, 256),
)


SCRATCH = register_scratch_stage(
    _AMD,
    description=(
        "Tune AMD scratch decode-budget sizing for Infinity Cache chunked fallback workloads."
    ),
    space=(
        CandidateFamily(
            amd_tuning.AmdScratchTuning,
            name="AmdScratchTuning[uniform]",
            axes={
                "default_bytes": (16 * 1024 * 1024, 32 * 1024 * 1024, 64 * 1024 * 1024),
                "large_bytes": (16 * 1024 * 1024, 32 * 1024 * 1024, 64 * 1024 * 1024),
                "large_min_rows": None,
                "large_min_in_features": 0,
            },
            where=(
                Guard(
                    "uniform budget keeps large_bytes == default_bytes",
                    lambda _t, _s, c: c.large_bytes == c.default_bytes,
                ),
            ),
        ),
        CandidateFamily(
            amd_tuning.AmdScratchTuning,
            name="AmdScratchTuning[tiered]",
            axes={
                "default_bytes": (16 * 1024 * 1024, 32 * 1024 * 1024),
                "large_bytes": (64 * 1024 * 1024,),
                "large_min_rows": (256, 512, 1024),
                "large_min_in_features": (0, 4096, 8192),
            },
        ),
    ),
    workloads=_AMD_SCRATCH_WORKLOADS,
    seed_base=780,
)

__all__ = [
    "GEMM",
    "GEMV",
    "SCRATCH",
    "build_amd_gemv_rules",
]
