"""NVIDIA SM80+ Model C autotuning stage definitions for ConvRot Trellis W8A8 linear."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import replace
from functools import cache

import torch
from triton.backends.compiler import GPUTarget

from piper_kernels._triton.targets import AcceleratorTarget, device_multiprocessor_count
from piper_kernels.ops._linear.convrot.int8 import dispatch as convrot_int8_dispatch
from piper_kernels.ops._linear.convrot.trellis import dispatch as trellis_dispatch
from piper_kernels.ops._linear.convrot.trellis._nvidia import backend as nv_backend
from piper_kernels.ops._linear.convrot.trellis._nvidia import launch as nv_launch
from piper_kernels.ops._linear.convrot.trellis._nvidia import tuning as nv_tuning

from .._precompile import is_capturing
from ..engine import (
    CandidateFamily,
    ColdWeightRing,
    FixedCandidate,
    Guard,
    Refine,
    StageDefinition,
    StageHarness,
    StageReport,
    VendorPlugin,
    all_launched_spills,
    bound_sort_key,
    compiled_spills,
    compress_crossover_threshold,
    normalize_tile_cta_costs,
    prune_subsumed_rules,
    register_stage,
)
from ._harness import (
    PreparedLinearFixture,
    fixture_plan_inputs,
    make_cached_plan_runner,
    make_prepared_fixture,
    register_scratch_stage,
)

_NV = VendorPlugin(
    backends=("cuda",),
    tuning=nv_tuning,
    resolve=nv_tuning.resolve_arch_tuning,
    make_backend=nv_backend.make_backend,
)

# Canonical SMEM W8A8 GEMM tile geometries; the wave-cost selector picks among them at runtime.
_NVIDIA_GEMM_ROW_TIERS: tuple[int, ...] = (16, 32, 64, 128, 256)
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
_GEMM_SPILL_DIMS = (64, 1024, 2048)  # (rows, out_features, in_features)
_GEMM_SPILL_BLOCK_SIZES = (256, 128, 64)
_GEMM_BLOCK_K_BY_BS: dict[int, int] = {64: 64, 128: 128, 256: 128}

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
# NVIDIA SMEM W8A8 mma_v2 GEMM tile palette (writable -> gemm.tiles)
# ---------------------------------------------------------------------------


def _match_nv_gemm_tile_prod(
    arch: nv_tuning.NvidiaArchTuning, shape: tuple[int, int]
) -> nv_tuning.NvidiaGemmTileConfig:
    bm, bn = shape
    for tile in arch.gemm.tiles:
        if (tile.block_m, tile.block_n) == (bm, bn):
            return replace(tile, cta_cost=1.0)
    raise ValueError(f"NVIDIA gemm.tiles is missing canonical shape {(bm, bn)}")


def _build_nv_gemm_tiles_patch(
    report: StageReport[tuple[int, int], nv_tuning.NvidiaGemmTileConfig],
) -> dict[str, tuple[nv_tuning.NvidiaGemmTileConfig, ...]]:
    """Attach normalized per-CTA relative costs measured on exact-wave wide-N workloads."""
    # Every shape runs M=block_m (m_tiles=1) on the same wide-N matrix, so per-CTA time scales
    # directly with winner_ms * block_n with zero wave-tail bias.
    return normalize_tile_cta_costs(
        report,
        work_scale=lambda t: t.block_n,
        label="_build_nv_gemm_tiles_patch",
    )


def _prepare_nv_gemm(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[tuple[int, int], nv_tuning.NvidiaGemmTileConfig]:
    prod = _NV.resolve_prod(target)
    num_sms = max(1, device_multiprocessor_count(dev))
    # Derive exact-wave output width directly from the widest palette tile (no wave-tail bias).
    n_wide = _GEMM_CALIB_WAVES * max(bn for _, bn in _NVIDIA_GEMM_TILE_SHAPES) * num_sms

    @cache
    def make_be(cfg: nv_tuning.NvidiaGemmTileConfig) -> nv_backend.NvidiaBackend:
        return nv_backend.make_backend(
            replace(prod, gemm=replace(prod.gemm, tiles=(cfg,), l2_small_weight_max_rows=None))
        )

    spill_rows, spill_out, spill_in = _GEMM_SPILL_DIMS
    spill_fixtures: dict[int, PreparedLinearFixture] = {
        bs: make_prepared_fixture(
            dev,
            rows=spill_rows,
            out_features=spill_out,
            in_features=spill_in,
            block_size=bs,
        )
        for bs in _GEMM_SPILL_BLOCK_SIZES
    }
    spill_bias = torch.zeros(spill_out, device=dev, dtype=torch.bfloat16)

    def spills(_shape: tuple[int, int], cfg: nv_tuning.NvidiaGemmTileConfig) -> int:
        probes: list[Callable[[], object]] = []
        split_ks = (1, 2) if cfg.block_m <= nv_tuning.GEMM_SPLITK_MAX_BLOCK_M else (1,)
        for bs, fix in spill_fixtures.items():
            maxnreg = prod.gemm.bs256_maxnreg if bs == _GEMM_CALIB_BLOCK_SIZE else None
            block_k = _GEMM_BLOCK_K_BY_BS[bs]
            uniform_bs = fix.bitstreams.view(fix.block_scales.shape[0], -1)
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
        return all_launched_spills(target, probes)

    ring = ColdWeightRing(dev, dtype=torch.uint8)

    def runners(
        shape: tuple[int, int],
    ) -> list[Callable[[nv_tuning.NvidiaGemmTileConfig], torch.Tensor]]:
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
                label="NVIDIA GEMM",
                bitstream_ring=ring.views(fix.bitstreams),
            )
        ]

    return StageHarness(runners=runners, spills=spills)


GEMM = register_stage(
    StageDefinition[tuple[int, int], nv_tuning.NvidiaGemmTileConfig](
        stage_id="trellis_linear.gemm",
        backends=("cuda",),
        description=(
            "Tune NVIDIA gemm.tiles warp layout and per-CTA costs under cold-L2 CUDA Graphs."
        ),
        tuning=nv_tuning,
        patch_field="gemm",
        shapes=_NVIDIA_GEMM_TILE_SHAPES,
        space=(
            CandidateFamily(
                nv_tuning.NvidiaGemmTileConfig,
                name="NvidiaGemmTileConfig",
                axes={
                    "block_m": lambda _t, s: (s[0],),
                    "block_n": lambda _t, s: (s[1],),
                    # warps_m in {1,2,4} x warps_n=4 spans 4..16 warps with <=16 rows/warp.
                    "warps_m": (1, 2, 4),
                    "warps_n": (4,),
                },
            ),
        ),
        spill_key=lambda _s, c: (c.block_m, c.block_n, c.warps_m, c.warps_n),
        prod_cfg=_match_nv_gemm_tile_prod,
        build_patch=_build_nv_gemm_tiles_patch,
        candidate_patch=lambda _s, c: {"tiles": (c,)},
        prepare=_prepare_nv_gemm,
        coarse_anchor_only=False,
        use_cuda_graph=True,
        cold_l2=False,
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
    """Losslessly compress ``(block_size, rows, max_n_per_sm)`` winners into minimal rules."""
    if not report.results:
        raise ValueError("build_nvidia_gemv_rules received empty results")
    by_shape = {r.shape: r.winner for r in report.results}
    all_bs = tuple(sorted({bs for bs, _, _ in by_shape}, reverse=True))
    row_vals = sorted({rows for _, rows, _ in by_shape})
    max_rows = row_vals[-1]
    n_tiers = sorted({n for _, _, n in by_shape}, key=bound_sort_key)
    raw: list[nv_tuning.NvidiaGemvRule] = []
    for n_per_sm in n_tiers:
        for rows in row_vals:
            r_bound = None if rows == max_rows else rows
            present = [
                (bs, by_shape[(bs, rows, n_per_sm)])
                for bs in all_bs
                if (bs, rows, n_per_sm) in by_shape
            ]
            if not present:
                continue
            cfgs = {cfg for _, cfg in present}
            is_last_cell = n_per_sm == n_tiers[-1] and rows == max_rows
            if len(cfgs) == 1 and len(present) == len(all_bs):
                raw.append(
                    nv_tuning.NvidiaGemvRule(
                        block_size=None,
                        max_rows=r_bound,
                        max_n_per_sm=None if is_last_cell else n_per_sm,
                        cfg=present[0][1],
                    )
                )
            elif is_last_cell:
                counts = Counter(cfg for _, cfg in present)
                catch_cfg = max(present, key=lambda item: (counts[item[1]], -item[0]))[1]
                for bs, cfg in present:
                    if cfg != catch_cfg:
                        raw.append(nv_tuning.NvidiaGemvRule(block_size=bs, cfg=cfg))
                raw.append(nv_tuning.NvidiaGemvRule(cfg=catch_cfg))
            else:
                for bs, cfg in present:
                    raw.append(
                        nv_tuning.NvidiaGemvRule(
                            block_size=bs,
                            max_rows=r_bound,
                            max_n_per_sm=n_per_sm,
                            cfg=cfg,
                        )
                    )
    return tuple(
        prune_subsumed_rules(
            raw,
            exact=lambda r: (r.block_size,),
            bounds=lambda r: (r.max_rows, r.max_n_per_sm),
            cfg=lambda r: r.cfg,
        )
    )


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
) -> StageHarness[tuple[int, int, int | None], nv_tuning.NvidiaGemvConfig]:
    prod = _NV.resolve_prod(target)
    num_sms = max(1, device_multiprocessor_count(dev))
    multi_spills = _make_multi_gemv_spill_probe(target, use_pdl=prod.use_pdl)
    make_be = _NV.rules_backend(target, "gemv", lambda cfg: nv_tuning.NvidiaGemvRule(cfg=cfg))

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
        single_spills = all_launched_spills(target, probes)
        return max(single_spills, multi_spills(bs, rows, num_warps, cfg.rows_per_warp, cfg.warps_k))

    ring = ColdWeightRing(dev, dtype=torch.uint8, seed=399)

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
            out.append(
                make_cached_plan_runner(
                    make_be,
                    fix,
                    inp,
                    label="NVIDIA GEMV",
                    bitstream_ring=ring.views(fix.bitstreams, max_slots=48),
                )
            )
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
        # Cold-weight rotating ring + hot activation in unrolled CUDA Graph mirrors LLM decode.
        use_cuda_graph=True,
        cold_l2=False,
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
    prod = _NV.resolve_prod(target)
    num_sms = max(1, device_multiprocessor_count(dev))
    make_be = _NV.field_backend(target, "use_pdl")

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
        single_spills = all_launched_spills(target, probes)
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

            def _run(
                use_pdl: bool,
                inp_x: torch.Tensor = x,
                f: PreparedLinearFixture = fix,
                be_int8: convrot_int8_dispatch.LinearBackend = int8_be,
                block_size: int = bs,
            ) -> torch.Tensor:
                # ConvRot Hadamard rotation group_size is {16, 64, 256}, distinct from Trellis
                # block_size (128 or 256).
                q_data, q_scale = be_int8.prepare_input(inp_x, 256, target=target)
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

            out.append(_run)
        return out

    return StageHarness(runners=runners, spills=spills)


USE_PDL = _NV.register_pdl_stage(
    stage_id="trellis_linear.use_pdl",
    description=(
        "Tune NVIDIA top-level use_pdl flag for decode producer->GEMV overlap with spill check."
    ),
    shape="decode",
    enable_reason="PDL gdc_wait + gdc_launch_dependents",
    prepare=_prepare_nv_use_pdl,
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
    prod = _NV.resolve_prod(target)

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

            def _run(
                use_fused: bool,
                f: PreparedLinearFixture = fix,
                m: int = rows,
            ) -> torch.Tensor:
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

            out.append(_run)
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
        shapes=_NVIDIA_GEMM_ROW_TIERS,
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

# 96 MiB (12288x8192) and 192 MiB (16384x12288) weights cross both 64 MiB and 128 MiB TMA
# thresholds and all tma_min_row_tile_product tiers (4608, 9216, 18432) for rows 384..768,
# while bs=32 small-batch rows 64..256 bypass fused GEMM to exercise
# tma_large_weight_max_small_batch (64, 128, 256).
_NVIDIA_SCRATCH_WORKLOADS: tuple[tuple[int, int, int, int], ...] = (
    *(
        (rows, n, k, bs)
        for rows in (384, 512, 768)
        for n, k, bs in ((12288, 8192, 256), (16384, 12288, 256))
    ),
    *((rows, 16384, 12288, 32) for rows in (64, 128, 256)),
)


SCRATCH = register_scratch_stage(
    _NV,
    description="Tune NVIDIA scratch TMA decode-budget overrides on chunked fallback workloads.",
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
    workloads=_NVIDIA_SCRATCH_WORKLOADS,
    seed_base=740,
)

__all__ = [
    "GEMM",
    "GEMM_L2_CROSSOVER",
    "GEMV",
    "SCRATCH",
    "USE_PDL",
    "build_nvidia_gemv_rules",
]
