"""AMD gfx1200/gfx1201 Model C autotuning stage definitions for ConvRot Trellis W8A8 linear."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, replace
from functools import cache

import torch

from piper_kernels._triton.targets import (
    GFX1201_INT8_ACCUMULATOR_SEED,
    AcceleratorTarget,
    device_sm_count,
)
from piper_kernels.ops._linear.convrot.trellis import dispatch as trellis_dispatch
from piper_kernels.ops._linear.convrot.trellis._amd import backend as amd_backend
from piper_kernels.ops._linear.convrot.trellis._amd import kernels as amd_kernels
from piper_kernels.ops._linear.convrot.trellis._amd import launch as amd_launch
from piper_kernels.ops._linear.convrot.trellis._amd import tuning as amd_tuning
from piper_kernels.ops._linear.convrot.trellis.contracts import (
    LinearPlanInputs,
    UnpreparedLaunchFn,
)

from ..engine import (
    CandidateFamily,
    Guard,
    Refine,
    ShapeResult,
    StageDefinition,
    StageHarness,
    StageReport,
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

type _AmdGemvShape = tuple[int, int, int | None, int | None]

# Prepared AMD GEMV sweep regimes: (block_size, rows, max_n_per_sm, max_in_features).
# - bs=256 M=1: shallow-K tiny-N vs wide-N, deep-K mid-N (<=128/SM) vs wide-N
# - bs=256 M=2..4: LDS-eligible (K<=4096) vs deep-K (K>4096, Split-K vs wave)
# - wave (bs=256/128/64): tiny-N deep-K Split-K (n_per_sm=4) vs general N catch-all
_AMD_GEMV_SHAPES: tuple[_AmdGemvShape, ...] = (
    (256, 1, 16, 2048),
    (256, 1, None, 2048),
    (256, 1, 128, None),
    (256, 1, None, None),
    (256, 2, None, 4096),
    (256, 4, None, 4096),
    (256, 4, None, None),
    (256, 8, 4, None),
    (256, 8, None, None),
    (128, 1, 4, None),
    (128, 1, None, None),
    (64, 1, 4, None),
    (64, 1, None, None),
)

# Unprepared fused ConvRot H4(256) + INT8 quant + GEMV regimes: (in_features, rows, max_n_per_sm).
# Batch splits follow kernel rotation-pass boundaries (rows_parallel = num_warps // (K // 256)):
# K=1024 is 1-pass for M<=4; K=2048 splits at M<=2 vs M<=4; K=4096 splits at M=1 vs M<=4.
_AMD_GEMV_FUSED_ROWS: dict[int, tuple[int, ...]] = {
    1024: (4,),
    2048: (2, 4),
    4096: (1, 4),
}
_AMD_GEMV_FUSED_SHAPES: tuple[tuple[int, int, int | None], ...] = tuple(
    (k, r, n_tier)
    for k in amd_tuning.GEMV_FUSED_IN_FEATURES
    for r in _AMD_GEMV_FUSED_ROWS[k]
    for n_tier in (32, 64, 128, None)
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


def _amd_gemm_candidate_rule(
    shape: tuple[int, str],
    cfg: amd_tuning.AmdGemmTileConfig,
) -> amd_tuning.AmdGemmTileRule:
    rows, tier = shape
    if tier == "catchall":
        return amd_tuning.AmdGemmTileRule(cfg=cfg)
    if rows <= 384:
        return amd_tuning.AmdGemmTileRule(max_rows=rows, div128=(tier == "div128"), cfg=cfg)
    return amd_tuning.AmdGemmTileRule(div128=True, max_out_features_lt=4096, cfg=cfg)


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
        # and GFX1201_INT8_ACCUMULATOR_SEED on gfx1201 K>=4096 workloads).
        block_sizes = (
            (256, 64) if tier == "catchall" else ((256, 128) if tier == "div128" else (64,))
        )
        split_ks = (1, 2) if rows <= prod.gemm.splitk_max_rows else (1,)
        seeds = (0, GFX1201_INT8_ACCUMULATOR_SEED) if prod.gemm.use_int8_accumulator_seed else (0,)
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
        return triton_spills(
            amd_kernels.trellis_w8a8_gemm_amd_kernel, probes, include_amd_sgpr=True
        )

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
        candidate_rule=_amd_gemm_candidate_rule,
        prepare=_prepare_amd_gemm,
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


def _build_multiwarp_gemv_rules(
    mw_res: list[ShapeResult[_AmdGemvShape, amd_tuning.AmdGemvConfig]],
) -> list[amd_tuning.AmdGemvRule]:
    ordered = sorted(
        mw_res,
        key=lambda r: (r.shape[1], bound_sort_key(r.shape[3]), bound_sort_key(r.shape[2])),
    )
    # For M>1, LDS is already ABI-restricted to bpr<=16 (K<=4096), so omitting max_in_features=4096
    # on M>1 LDS rules keeps M>1 K>4096 falling through to Split-K while also giving multi-proj
    # M=1 K>4096 (allow_splitk=False) a fast LDS match without a separate fallback rule.
    raw = [
        amd_tuning.AmdGemvRule(
            block_size=256,
            max_rows=r.shape[1],
            max_n_per_sm=r.shape[2],
            max_in_features=(
                None
                if r.shape[1] > 1
                and r.shape[3] == 4096
                and isinstance(r.winner, amd_tuning.AmdGemvLdsConfig)
                else r.shape[3]
            ),
            cfg=r.winner,
        )
        for r in ordered
    ]
    return prune_subsumed_rules(
        raw,
        exact=lambda r: r.block_size,
        bounds=lambda r: (r.max_rows, r.max_n_per_sm, r.max_in_features),
        cfg=lambda r: r.cfg,
    )


def _build_wave_gemv_rules(
    wave_res: list[ShapeResult[_AmdGemvShape, amd_tuning.AmdGemvConfig]],
) -> list[amd_tuning.AmdGemvRule]:
    if not wave_res:
        return []
    compressed = compress_rules(
        wave_res, exact_key=lambda s: (s[0], s[2]), range_key=lambda s: s[1]
    )
    by_bs: dict[int, list[tuple[int | None, int | None, amd_tuning.AmdGemvConfig]]] = {}
    for (bs, n_tier), bound, cfg in sorted(
        compressed,
        key=lambda row: (-row[0][0], bound_sort_key(row[0][1]), bound_sort_key(row[1])),
    ):
        by_bs.setdefault(bs, []).append((bound, n_tier, cfg))
    # Prune within each block_size, then emit non-default block_size tiers before the universal
    # block_size=None tail (sharing the smallest block_size's wave pattern across matching tiers).
    pruned_by_bs = {
        bs: [
            (r.max_rows, r.max_n_per_sm, r.cfg)
            for r in prune_subsumed_rules(
                [
                    amd_tuning.AmdGemvRule(block_size=bs, max_rows=b, max_n_per_sm=n, cfg=c)
                    for b, n, c in entries
                ],
                exact=lambda r: r.block_size,
                bounds=lambda r: (r.max_rows, r.max_n_per_sm),
                cfg=lambda r: r.cfg,
            )
        ]
        for bs, entries in by_bs.items()
    }
    default_entries = pruned_by_bs[min(pruned_by_bs)]
    out: list[amd_tuning.AmdGemvRule] = []
    for bs in sorted(pruned_by_bs, reverse=True):
        if pruned_by_bs[bs] == default_entries:
            continue
        out.extend(
            amd_tuning.AmdGemvRule(block_size=bs, max_rows=b, max_n_per_sm=n, cfg=c)
            for b, n, c in pruned_by_bs[bs]
        )
    out.extend(
        amd_tuning.AmdGemvRule(max_rows=b, max_n_per_sm=n, cfg=c) for b, n, c in default_entries
    )
    return out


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
    rules = [*_build_multiwarp_gemv_rules(mw_res), *_build_wave_gemv_rules(wave_res)]
    if not rules or not isinstance(rules[-1].cfg, amd_tuning.AmdGemvWaveConfig):
        rules.append(amd_tuning.AmdGemvRule(cfg=amd_tuning.AmdGemvWaveConfig()))
    else:
        rules[-1] = amd_tuning.AmdGemvRule(cfg=rules[-1].cfg)
    return tuple(rules)


# Representative (n_per_sm_mult, in_features) pairs per AMD GEMV regime.
# Tiny-N (n=4) uses deep K to exceed TRELLIS_SPLITK_MIN_WEIGHT_BYTES (2 MiB) and exercise Split-K;
# general wave tiers include n=64 (2048 on 32 WGPs) so max_split_k=1 vs >1 is measured directly.
_AMD_GEMV_WORKLOAD_SPECS: dict[_AmdGemvShape, tuple[tuple[int, int], ...]] = {
    (256, 1, 16, 2048): ((16, 1024), (16, 2048)),
    (256, 1, None, 2048): ((64, 2048), (128, 2048), (256, 2048)),
    (256, 1, 128, None): ((64, 4096), (128, 4096), (64, 8192), (128, 8192)),
    (256, 1, None, None): ((256, 4096), (256, 8192)),
    (256, 2, None, 4096): ((64, 3072), (64, 4096), (128, 4096), (256, 4096)),
    (256, 4, None, 4096): ((64, 3072), (64, 4096), (128, 4096), (256, 4096)),
    (256, 4, None, None): ((16, 8192), (64, 8192), (256, 8192), (64, 12288)),
    (256, 8, 4, None): ((4, 65536),),
    (256, 8, None, None): ((64, 4096), (256, 4096), (256, 8192)),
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
    block_m = amd_tuning.gemv_block_m(rows)
    if isinstance(cfg, amd_tuning.AmdGemvSplitkConfig):
        probe_ks: tuple[int, ...] = (
            (2048,)
            if max_k == 2048
            else ((3072, 4096) if max_k == 4096 else (4096, 6144, 8192, 12288))
        )
        probes: list[Callable[[], object]] = []
        for k in probe_ks:
            bpr = k // 256
            wk = amd_tuning.resolve_splitk_warps(bpr, cfg.warps_k)
            if wk <= 0:
                continue
            fix, bias = fixture_fn(256, rows, k)
            spec = amd_launch.AmdGemvSplitkLaunch(block_m=block_m, num_warps=wk, bpw_k=bpr // wk)
            probes.extend(
                _make_prepared_probe(amd_launch.launch_gemv_multiwarp_splitk, fix, pb, spec)
                for pb in (None, bias)
            )
        return triton_spills(amd_kernels.trellis_int8_dot4_splitk_gemv_amd_kernel, probes)

    if isinstance(cfg, amd_tuning.AmdGemvLdsConfig):
        probe_ks = (
            (1024, 2048)
            if max_k == 2048
            else ((3072, 4096) if max_k == 4096 else ((4096, 8192) if rows == 1 else (4096,)))
        )
        probes = []
        for k in probe_ks:
            fix, bias = fixture_fn(256, rows, k)
            spec = amd_launch.AmdGemvLdsLaunch(
                block_m=block_m,
                num_warps=amd_tuning.clamp_lds_warps(k // 256, cfg.num_warps),
                rows_per_warp=cfg.rows_per_warp,
            )
            probes.extend(
                _make_prepared_probe(amd_launch.launch_gemv_multiwarp_lds, fix, pb, spec)
                for pb in (None, bias)
            )
        return triton_spills(amd_kernels.trellis_int8_dot4_lds_gemv_amd_kernel, probes)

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


def _prepare_amd_gemv(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[_AmdGemvShape, amd_tuning.AmdGemvConfig]:
    prod = amd_tuning.resolve_arch_tuning(target)
    if prod is None:
        raise ValueError(f"Unsupported AMD target {target}")
    num_sms = max(1, device_sm_count(dev))

    @cache
    def make_be(cfg: amd_tuning.AmdGemvConfig) -> amd_backend.AmdBackend:
        catchall = amd_tuning.AmdGemvRule(cfg=amd_tuning.AmdGemvWaveConfig())
        rules: tuple[amd_tuning.AmdGemvRule, ...] = (
            (amd_tuning.AmdGemvRule(cfg=cfg),)
            if isinstance(cfg, amd_tuning.AmdGemvWaveConfig)
            else (amd_tuning.AmdGemvRule(block_size=256, max_rows=4, cfg=cfg), catchall)
        )
        return amd_backend.make_backend(replace(prod, gemv=replace(prod.gemv, rules=rules)))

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
                    "multi-warp intra-CTA Split-K requires bs=256 and rows <= 4",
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
                    "multi-warp LDS x_q requires bs=256, rows <= 4, and K <= 4096 when rows > 1",
                    lambda _t, s: (
                        s[0] == 256
                        and s[1] <= amd_tuning.GEMV_MULTIWARP_MAX_ROWS
                        and (s[1] == 1 or s[3] is not None)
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
    )
)


# ---------------------------------------------------------------------------
# AMD Unprepared Fused ConvRot + Quant + GEMV (writable -> gemv_fused.rules)
# ---------------------------------------------------------------------------


def _match_amd_gemv_fused_prod(
    arch: amd_tuning.AmdArchTuning, shape: tuple[int, int, int | None]
) -> amd_tuning.AmdGemvFusedConfig:
    in_features, rows, n_per_sm = shape
    return amd_tuning.match_gemv_fused_config(
        arch,
        in_features=in_features,
        rows=rows,
        out_features=10_000 if n_per_sm is None else n_per_sm,
        num_sms=1,
    )


def build_amd_gemv_fused_rules(
    report: StageReport[tuple[int, int, int | None], amd_tuning.AmdGemvFusedConfig],
) -> tuple[amd_tuning.AmdGemvFusedRule, ...]:
    """Compress winning AMD fused rotquant GEMV configs into minimal ``AmdGemvFusedRule`` rows."""
    max_r_by_k: dict[int, int] = {}
    for res in report.results:
        max_r_by_k[res.shape[0]] = max(max_r_by_k.get(res.shape[0], 0), res.shape[1])
    ordered = sorted(
        report.results,
        key=lambda r: (
            r.shape[0],
            bound_sort_key(None if r.shape[1] == max_r_by_k[r.shape[0]] else r.shape[1]),
            bound_sort_key(r.shape[2]),
        ),
    )
    raw = [
        amd_tuning.AmdGemvFusedRule(
            in_features=r.shape[0],
            max_rows=None if r.shape[1] == max_r_by_k[r.shape[0]] else r.shape[1],
            max_n_per_sm=r.shape[2],
            cfg=r.winner,
        )
        for r in ordered
    ]
    return tuple(
        prune_subsumed_rules(
            raw,
            exact=lambda r: r.in_features,
            bounds=lambda r: (r.max_rows, r.max_n_per_sm),
            cfg=lambda r: r.cfg,
        )
    )


def _amd_gemv_fused_out_features(n_per_sm: int | None, num_sms: int) -> tuple[int, ...]:
    if n_per_sm == 32:
        return (max(256, 16 * num_sms), max(512, 32 * num_sms))
    if n_per_sm == 64:
        return (max(512, 48 * num_sms), max(1024, 64 * num_sms))
    if n_per_sm == 128:
        return (max(1024, 96 * num_sms), max(2048, 128 * num_sms))
    return (
        max(4096, 192 * num_sms),
        max(4096, 256 * num_sms),
        max(8192, min(12288, 384 * num_sms)),
    )


def _make_fused_runner(
    make_be: Callable[[int, int, amd_tuning.AmdGemvFusedConfig], amd_backend.AmdBackend],
    x: torch.Tensor,
    fix: PreparedLinearFixture,
    inp: LinearPlanInputs,
) -> Callable[[amd_tuning.AmdGemvFusedConfig], torch.Tensor]:
    @cache
    def _resolve(cfg: amd_tuning.AmdGemvFusedConfig) -> UnpreparedLaunchFn:
        plan = make_be(inp.in_features, inp.rows, cfg).plan_unprepared(inp)
        if plan is None:
            raise RuntimeError(f"AMD GEMV fused candidate {cfg} did not plan for {inp}")
        return plan.launch

    def _run(cfg: amd_tuning.AmdGemvFusedConfig) -> torch.Tensor:
        _resolve(cfg)(
            x, fix.bitstreams, fix.block_scales, fix.scale, fix.row_offsets, None, fix.output
        )
        return fix.output

    return _run


def _prepare_amd_gemv_fused(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[tuple[int, int, int | None], amd_tuning.AmdGemvFusedConfig]:
    prod = amd_tuning.resolve_arch_tuning(target)
    if prod is None:
        raise ValueError(f"Unsupported AMD target {target}")
    num_sms = max(1, device_sm_count(dev))

    @cache
    def make_be(
        in_features: int, rows: int, cfg: amd_tuning.AmdGemvFusedConfig
    ) -> amd_backend.AmdBackend:
        rule = amd_tuning.AmdGemvFusedRule(in_features=in_features, max_rows=rows, cfg=cfg)
        return amd_backend.make_backend(
            replace(prod, gemv_fused=replace(prod.gemv_fused, rules=(rule, *prod.gemv_fused.rules)))
        )

    @cache
    def _spill_fixture(
        in_features: int, rows: int
    ) -> tuple[torch.Tensor, PreparedLinearFixture, torch.Tensor]:
        gen = torch.Generator(device=dev).manual_seed(950 + in_features + rows)
        x = torch.randn((rows, in_features), generator=gen, device=dev, dtype=torch.bfloat16) * 0.1
        fix = make_prepared_fixture(
            dev,
            rows=rows,
            out_features=256,
            in_features=in_features,
            block_size=256,
            seed=960 + in_features + rows,
        )
        return x, fix, torch.zeros(256, device=dev, dtype=torch.bfloat16)

    def spills(shape: tuple[int, int, int | None], cfg: amd_tuning.AmdGemvFusedConfig) -> int:
        in_features, rows, _ = shape
        x, fix, bias = _spill_fixture(in_features, rows)
        cta_n = cfg.num_warps * cfg.rows_per_warp
        spec = amd_launch.AmdGemvFusedLaunch(
            block_m=amd_tuning.gemv_block_m(rows),
            num_warps=cfg.num_warps,
            rows_per_warp=cfg.rows_per_warp,
            grid_n=(256 + cta_n - 1) // cta_n,
        )
        probes = [
            lambda b=pb: amd_launch.launch_gemv_fused(
                x,
                fix.bitstreams,
                fix.block_scales,
                fix.scale,
                fix.row_offsets,
                b,
                fix.output,
                spec=spec,
            )
            for pb in (None, bias)
        ]
        return triton_spills(amd_kernels.trellis_fused_rotquant_gemv_amd_kernel, probes)

    def runners(
        shape: tuple[int, int, int | None],
    ) -> list[Callable[[amd_tuning.AmdGemvFusedConfig], torch.Tensor]]:
        in_features, rows, n_per_sm = shape
        out: list[Callable[[amd_tuning.AmdGemvFusedConfig], torch.Tensor]] = []
        for n in _amd_gemv_fused_out_features(n_per_sm, num_sms):
            gen = torch.Generator(device=dev).manual_seed(600 + in_features + rows + n)
            x = (
                torch.randn((rows, in_features), generator=gen, device=dev, dtype=torch.bfloat16)
                * 0.1
            )
            fix = make_prepared_fixture(
                dev,
                rows=rows,
                out_features=n,
                in_features=in_features,
                block_size=256,
                seed=610 + in_features + rows + n,
            )
            inp = replace(fixture_plan_inputs(target, fix, num_sms=num_sms), group_size=256)
            out.append(_make_fused_runner(make_be, x, fix, inp))
        return out

    return StageHarness(runners=runners, spills=spills)


GEMV_FUSED = register_stage(
    StageDefinition[tuple[int, int, int | None], amd_tuning.AmdGemvFusedConfig](
        stage_id="trellis_linear.gemv_fused",
        backends=("hip",),
        description=(
            "Tune AMD gemv_fused.rules across K=1024/2048/4096, M=1..4, and N/SM tiers with spills."
        ),
        tuning=amd_tuning,
        rules_field="gemv_fused",
        shapes=_AMD_GEMV_FUSED_SHAPES,
        space=(
            CandidateFamily(
                amd_tuning.AmdGemvFusedConfig,
                axes={"num_warps": (16, 32), "rows_per_warp": (1, 2, 4, 8, 12)},
            ),
        ),
        spill_key=lambda s, c: (s[0], s[1], c.num_warps),
        prod_cfg=_match_amd_gemv_fused_prod,
        build_rules=build_amd_gemv_fused_rules,
        candidate_rule=lambda s, c: amd_tuning.AmdGemvFusedRule(
            in_features=s[0], max_rows=s[1], max_n_per_sm=s[2], cfg=c
        ),
        prepare=_prepare_amd_gemv_fused,
        coarse_anchor_only=False,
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


def _prepare_amd_scratch(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[str, amd_tuning.AmdScratchTuning]:
    prod = amd_tuning.resolve_arch_tuning(target)
    if prod is None:
        raise ValueError(f"Unsupported AMD target {target}")

    @cache
    def make_be(cfg: amd_tuning.AmdScratchTuning) -> amd_backend.AmdBackend:
        return amd_backend.make_backend(replace(prod, scratch=cfg))

    def runners(_shape: str) -> list[Callable[[amd_tuning.AmdScratchTuning], torch.Tensor]]:
        out: list[Callable[[amd_tuning.AmdScratchTuning], torch.Tensor]] = []
        for idx, (rows, n, k, bs) in enumerate(_AMD_SCRATCH_WORKLOADS):
            fix = make_prepared_fixture(
                dev,
                rows=rows,
                out_features=n,
                in_features=k,
                block_size=bs,
                seed=780 + idx,
            )

            def _make_runner(
                f: PreparedLinearFixture = fix,
            ) -> Callable[[amd_tuning.AmdScratchTuning], torch.Tensor]:
                def _run(cfg: amd_tuning.AmdScratchTuning) -> torch.Tensor:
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
    StageDefinition[str, amd_tuning.AmdScratchTuning](
        stage_id="trellis_linear.scratch",
        backends=("hip",),
        description=(
            "Tune AMD scratch decode-budget sizing for Infinity Cache chunked fallback workloads."
        ),
        tuning=amd_tuning,
        patch_field="scratch",
        shapes=("scratch",),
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
        prod_cfg=lambda arch, _s: arch.scratch,
        build_patch=lambda rep: asdict(rep.results[0].winner),
        candidate_patch=lambda _s, cfg: asdict(cfg),
        prepare=_prepare_amd_scratch,
        coarse_anchor_only=False,
    )
)

__all__ = [
    "GEMM",
    "GEMV",
    "GEMV_FUSED",
    "SCRATCH",
    "build_amd_gemm_rules",
    "build_amd_gemv_fused_rules",
    "build_amd_gemv_rules",
]
