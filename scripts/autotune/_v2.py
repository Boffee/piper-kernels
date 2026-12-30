"""Generic V2 autotuner stage builders driven directly by L0 ``TuningSchema`` declarations.

Eliminates duplicated search-space constants and hand-written ``build_patch`` / ``prod_cfg`` /
``validate_candidate`` glue across V2 closed-vocabulary operators.
"""

from __future__ import annotations

import itertools
import statistics
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from functools import cache
from types import ModuleType
from typing import Any, cast

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._tuning import (
    MAX_WAVE_SCHEDULE_TILES,
    BlockConfig,
    BlockSpec,
    DispatchThreshold,
    LeafConfig,
    LeafSpec,
    StageSpec,
    ThresholdSpec,
    TileConfig,
    TileSpec,
    TraitTable,
    TraitTableSpec,
    TraitValue,
    TuningSchema,
    WarpTileConfig,
    WarpTileSpec,
    WaveSchedule,
    WaveScheduleSpec,
    WaveTile,
)

from ._io import StageReport, WaveTileCalibration
from ._registry import (
    AdaptiveThresholdSearch,
    ParityBaseline,
    StageDefinition,
    StageHarness,
    register_stage,
    resolve_prod_tuning,
)

_WAVE_COST_PRECISION = 2
_SPLIT_COST_PRECISION = 3
_WAVE_COST_FLOOR = 0.01
# Minimum (t_hi - t_lo) span before accepting a wave-slope pair so ~2 us hardware timer ticks
# stay below ~3% quantization error on fast kernels (e.g. hc_up, minmax_score).
_MIN_SLOPE_SPAN_MS = 0.06

type WaveTileShape = tuple[int, int] | tuple[str | None, int, int]


def _default_tile_work_scale(tile: TileConfig | WarpTileConfig) -> float:
    """Default per-wave work scale for fixed-problem calibration: tile output area ``bm * bn``."""
    return float(tile.block_m * tile.block_n)


def _require_schema(tuning_mod: ModuleType) -> TuningSchema[Any]:
    schema = getattr(tuning_mod, "SCHEMA", None)
    if not isinstance(schema, TuningSchema):
        raise TypeError(
            f"{tuning_mod.__name__} must export a TuningSchema as SCHEMA for V2 autotune builders"
        )
    return schema


def _require_stage_spec[SpecT: StageSpec](
    tuning_mod: ModuleType, stage_field: str, expected: type[SpecT] | tuple[type[Any], ...]
) -> SpecT:
    schema = _require_schema(tuning_mod)
    if stage_field not in schema.stages:
        raise KeyError(f"{tuning_mod.__name__}.SCHEMA has no stage {stage_field!r}")
    spec = schema.stages[stage_field]
    if not isinstance(spec, expected):
        raise TypeError(
            f"{tuning_mod.__name__}.SCHEMA.stages[{stage_field!r}] is "
            f"{type(spec).__name__}, expected {expected}"
        )
    return cast(SpecT, spec)


def _format_leaf_axes(spec: LeafSpec, *, pinned: Sequence[str] = ()) -> str:
    parts = [
        f"{name}={vals!r}"
        for name, vals in spec.axes().items()
        if name not in pinned and (len(vals) > 1 or vals != (None,))
    ]
    return f"Spec: {type(spec).__name__}({', '.join(parts)})"


def _leaf_candidates(spec: LeafSpec) -> Callable[[AcceleratorTarget, Any], tuple[Any, ...]]:
    axes = spec.axes()
    names = tuple(axes)
    all_cands: tuple[Any, ...] = tuple(
        spec.config_cls(**dict(zip(names, combo, strict=True)))
        for combo in itertools.product(*axes.values())
    )
    return lambda _target, _shape: all_cands


def _shape_bm(shape: WaveTileShape) -> int:
    return shape[1] if len(shape) == 3 else shape[0]


def _shape_bn(shape: WaveTileShape) -> int:
    return shape[2] if len(shape) == 3 else shape[1]


def _wave_tile_candidates(
    spec: TileSpec | WarpTileSpec,
    *,
    multi_variant: bool,
) -> Callable[[AcceleratorTarget, WaveTileShape], list[Any]]:
    axes = spec.axes()
    pinned = {"block_m", "block_n", *({"variant"} if multi_variant else ())}
    free_names = tuple(name for name in axes if name not in pinned)
    free_combos = tuple(itertools.product(*(axes[name] for name in free_names)))

    def _cands(_target: AcceleratorTarget, shape: WaveTileShape) -> list[Any]:
        fixed: dict[str, Any] = {"block_m": _shape_bm(shape), "block_n": _shape_bn(shape)}
        if multi_variant:
            fixed["variant"] = shape[0]
        return [
            spec.config_cls(**fixed, **dict(zip(free_names, combo, strict=True)))
            for combo in free_combos
        ]

    return _cands


def _default_wave_tile_shapes(
    spec: TileSpec | WarpTileSpec,
    *,
    multi_variant: bool,
) -> Callable[[AcceleratorTarget], tuple[WaveTileShape, ...]]:
    def _shapes(target: AcceleratorTarget) -> tuple[WaveTileShape, ...]:
        seen: list[WaveTileShape] = []
        seen_set: set[WaveTileShape] = set()
        for cand in spec.iter_candidates(arch=target.architecture):
            key: WaveTileShape = (
                (cand.variant, cand.block_m, cand.block_n)
                if multi_variant
                else (cand.block_m, cand.block_n)
            )
            if key not in seen_set:
                seen_set.add(key)
                seen.append(key)
        return tuple(seen)

    return _shapes


def _select_frontier_subset[TileT: (TileConfig, WarpTileConfig)](
    scored: list[tuple[TileT, float, WaveTileCalibration | None]],
    max_tiles: int,
) -> list[tuple[TileT, float, WaveTileCalibration | None]]:
    """Trim a cost-ordered frontier to ``max_tiles``, keeping min-cost + max-throughput anchors."""
    ordered = sorted(scored, key=lambda item: (item[1], -(item[0].block_m * item[0].block_n)))
    if len(ordered) <= max_tiles:
        return ordered
    if max_tiles <= 1:
        return ordered[:1]

    def _tput_key(idx: int) -> tuple[float, int, float]:
        tile, cost, _cal = ordered[idx]
        area = tile.block_m * tile.block_n
        return (area / cost, area, -cost)

    best_tput_idx = max(range(len(ordered)), key=_tput_key)
    chosen: set[int] = {0, best_tput_idx}
    while len(chosen) < max_tiles:
        next_idx = max(
            (i for i in range(len(ordered)) if i not in chosen),
            key=lambda i: (min(abs(i - c) for c in chosen), _tput_key(i)),
        )
        chosen.add(next_idx)
    return [ordered[i] for i in sorted(chosen)]


def _splitk_probe_splits(
    k_ref: int,
    block_k: int,
    *,
    cta_ms: float,
    wave_ms: float,
    align_three: bool = False,
) -> tuple[int, ...]:
    """Return saturated occupancy-aligned Split-K probe points with >=4 K-tiles/CTA (min 2)."""
    ref_k_tiles = max(1, (k_ref + max(1, block_k) - 1) // max(1, block_k))
    # When occupancy verification confirmed multiple-of-3 alignment (e.g. 3/6/12 CTAs/SM) and
    # ref_k_tiles divides 6 cleanly with >=4 K-tiles/CTA at s=12 (ref_k_tiles>=48), probe
    # {6, 12, 24} (never sub-knee s=3 < 4) so Split-K stays free of off-grid quantization.
    if align_three and ref_k_tiles % 6 == 0 and ref_k_tiles >= 48:
        grid: tuple[int, ...] = (6, 12, 24)
        ext = 48
    else:
        grid = (2, 4, 8, 16)
        ext = 32
    legal = tuple(s for s in grid if 4 * s <= ref_k_tiles)
    if len(legal) < 2:
        legal = grid[:2]
    sat = tuple(s for s in legal if s * wave_ms >= cta_ms)
    if len(sat) < 2 and ref_k_tiles >= 4 * ext:
        legal = (*legal, ext)
        sat = tuple(s for s in legal if s * wave_ms >= cta_ms)
    return sat if len(sat) >= 2 else legal[-2:]


def _detect_align_three(
    step: int,
    *,
    k_ref: int,
    block_k: int,
    launch_ms: float,
    measured_waves: Mapping[int, float],
    time_wave: Callable[[int], float],
) -> bool:
    """Return True when ``w_2`` hits an occupancy cliff that 3-aligned ``w_3`` avoids.

    For multiple-of-3 measurement rungs ``step in (12, 24)``, compare per-wave body cost at
    ``w_3 = step // 2`` (6 or 12) vs ``w_2 = (step * 2) // 3`` (8 or 16, ratio ``4 / 3``).
    Smooth or power-of-2 occupancies (1, 2, 4, 8, 16, 32) satisfy ``body(w_2)/w_2 <=
    body(w_3)/w_3``; only multiple-of-3 occupancies (3, 6, 12) spike at ``w_2`` while staying
    exact at ``w_3``.
    """
    ref_k_tiles = max(1, (k_ref + max(1, block_k) - 1) // max(1, block_k))
    if step % 3 != 0 or ref_k_tiles % 6 != 0 or ref_k_tiles < 48:
        return False
    w_3 = step // 2
    w_2 = (step * 2) // 3
    t_w3 = measured_waves[w_3] if w_3 in measured_waves else time_wave(w_3)
    t_w2 = measured_waves[w_2] if w_2 in measured_waves else time_wave(w_2)
    body_w3 = max(1e-9, t_w3 - launch_ms)
    body_w2 = max(1e-9, t_w2 - launch_ms)
    return (body_w2 / w_2) > 1.05 * (body_w3 / w_3)


def _has_split_cal(cal: WaveTileCalibration | None) -> bool:
    return (
        cal is not None
        and cal.k_ref is not None
        and cal.split_fixed_ms is not None
        and cal.split_slope_ms is not None
    )


def _fit_splitk_nnls(points: Sequence[tuple[int, float]]) -> tuple[float, float]:
    """Exact N-point non-negative least squares for ``R(s) = a + b * s`` (``a, b >= 0``)."""
    n = len(points)
    sum_s = sum(s for s, _ in points)
    sum_s2 = sum(s * s for s, _ in points)
    sum_r = sum(r for _, r in points)
    sum_sr = sum(s * r for s, r in points)
    candidates: list[tuple[float, float]] = [(0.0, 0.0)]
    if sum_r > 0.0:
        candidates.append((sum_r / n, 0.0))
    if sum_sr > 0.0:
        candidates.append((0.0, sum_sr / sum_s2))
    det = n * sum_s2 - sum_s * sum_s
    if det > 0.0:
        a = (sum_s2 * sum_r - sum_s * sum_sr) / det
        b = (n * sum_sr - sum_s * sum_r) / det
        if a >= 0.0 and b >= 0.0:
            candidates.append((a, b))
    return min(candidates, key=lambda ab: sum((ab[0] + ab[1] * s - r) ** 2 for s, r in points))


def _calibrate_k_depth_and_splitk(
    time_fn: Callable[[int, int, int | None], float],
    *,
    eff_mps: int,
    block_k: int,
    k_ref: int,
    wave_ms: float,
    cta_ms: float,
    align_three: bool,
    fit_splitk: bool,
    split_fixed_base_ctas: int | None = None,
) -> tuple[float, float | None, float | None, int | None]:
    """Refine ``cta_ms`` with ``w=1`` K-depth lower bound and fit N-point saturated Split-K."""
    bk = max(1, block_k)
    ref_k_tiles = max(1, (k_ref + bk - 1) // bk)
    k_red = max(4 * bk, k_ref // 4)
    k_red_tiles = max(1, (k_red + bk - 1) // bk)
    if k_red_tiles >= ref_k_tiles and not fit_splitk:
        return cta_ms, None, None, None
    t_kref_1 = time_fn(eff_mps, 1, k_ref)
    if k_red_tiles < ref_k_tiles:
        t_kred_1 = time_fn(eff_mps, 1, k_red)
        # Both y-intercept-stripped Stage-1 t_1 (c_pipe + c_K - transient) and w=1 K-depth diff
        # (pure K-scaling c_K, immune to multi-wave activation L2 spills) lower-bound true cta_ms.
        cta_ms = max(cta_ms, (t_kref_1 - t_kred_1) / (1.0 - k_red_tiles / ref_k_tiles))
    if not fit_splitk:
        return cta_ms, None, None, None
    probe_s = _splitk_probe_splits(
        k_ref, bk, cta_ms=cta_ms, wave_ms=wave_ms, align_three=align_three
    )

    def _body(s: int) -> float:
        # At base_ctas == eff_mps, sm_waves == s; Little's-Law roofline is max(cta, s*w).
        return max(cta_ms, s * wave_ms) * (((ref_k_tiles + s - 1) // s) / ref_k_tiles)

    b1 = _body(1)
    points = [(s, (time_fn(eff_mps, s, k_ref) - t_kref_1) + (b1 - _body(s))) for s in probe_s]
    split_fixed_ms, split_slope_ms = _fit_splitk_nnls(points)
    if split_fixed_base_ctas is not None and split_fixed_ms > 0.0:
        # For ops whose split_k=1 path skips reduce, 1-wave probing folds base_ctas-proportional
        # output-write work into the s=0 intercept. Probing at low base_ctas with identical
        # K-tiles/CTA (k_ref vs k_ref // s) in <= 1 SM wave isolates true constant launch overhead
        # and transfers the 1-wave write residual into split_slope via constrained 1-D NNLS.
        s_cap = max(
            (s for s in probe_s if s * split_fixed_base_ctas <= eff_mps and k_ref % s == 0),
            default=0,
        )
        if s_cap > 0:
            low_fixed = max(
                0.0,
                time_fn(split_fixed_base_ctas, s_cap, k_ref)
                - time_fn(split_fixed_base_ctas, 1, k_ref // s_cap),
            )
            if low_fixed < split_fixed_ms:
                split_fixed_ms = low_fixed
                sum_s2 = sum(s * s for s, _ in points)
                split_slope_ms = max(0.0, sum(s * (r - split_fixed_ms) for s, r in points) / sum_s2)
    return cta_ms, split_fixed_ms, split_slope_ms, probe_s[-1]


def make_wave_calibrator[TileT: (TileConfig, WarpTileConfig)](
    *,
    num_mps: int,
    make_probe: Callable[[TileT, int, int, int | None], tuple[Callable[[], object], int]],
    k_ref: int | None = None,
    supports_split_k: Callable[[TileT], bool] | None = None,
    split_fixed_base_ctas: int | None = None,
) -> Callable[[object, TileT, Callable[[Callable[[], object]], float]], WaveTileCalibration]:
    """Build a post-tournament 2-term hardware calibrator for a ``WaveSchedule`` stage.

    ``make_probe(cfg, base_ctas, split_k, k)`` returns ``(run_fn, num_launches)``; ``k`` is
    ``None`` for roofline probes and an explicit depth (``k_ref`` / ``k_red``) for K-depth and
    Split-K probes. Measures saturated marginal slope ``wave_ms`` across ``(4, 8) -> (12, 24) ->
    (16, 32) -> (24, 48) -> (32, 64)`` waves (exact multiples of ``{1, 2, 3, 4, 6, 8, 12, 16, 24,
    32}`` CTAs/SM, skipping off-grid rungs once saturated and requiring an effective timer span
    ``>= 60 us`` to beat hardware clock ticks), bounds single-wave body latency ``cta_ms`` from
    both Stage-1 y-intercept stripping and ``w=1`` K-depth difference, and fits
    ``(split_fixed_ms, split_slope_ms)`` via N-point NNLS over saturated legal splits.
    """
    if split_fixed_base_ctas is not None and split_fixed_base_ctas <= 0:
        raise ValueError(
            f"split_fixed_base_ctas must be positive or None, got {split_fixed_base_ctas!r}"
        )
    eff_mps = max(1, num_mps)
    wave_pairs: tuple[tuple[int, int], ...] = ((4, 8), (12, 24), (16, 32), (24, 48), (32, 64))

    def _calibrate(
        _shape: object,
        cfg: TileT,
        measure_ms: Callable[[Callable[[], object]], float],
    ) -> WaveTileCalibration:
        def _time_with_launches(base_ctas: int, split_k: int, k: int | None) -> tuple[float, int]:
            run_fn, n_launches = make_probe(cfg, base_ctas, split_k, k)
            n = max(1, n_launches)
            return measure_ms(run_fn) / n, n

        t_1, _ = _time_with_launches(eff_mps, 1, None)
        measured_waves: dict[int, float] = {1: t_1}
        fallback: tuple[int, int, float, float, bool] | None = None
        occ_step: int | None = None
        w_lo, w_hi = wave_pairs[0]
        t_lo = t_hi = t_1
        for w_lo, w_hi in wave_pairs:
            # Once a saturated linear rung is found, only step to exact multiples of its w_lo
            # when widening the timer span so off-grid rungs never alias ceil(w / occ).
            if fallback is not None and fallback[4] and w_lo % fallback[0] != 0:
                continue
            t_lo, n_lo = _time_with_launches(w_lo * eff_mps, 1, None)
            t_hi, n_hi = _time_with_launches(w_hi * eff_mps, 1, None)
            measured_waves[w_lo] = t_lo
            measured_waves[w_hi] = t_hi
            # 1.6 = 8/5 is the exact 2-wave dual of linear's 1.75 = 7/4 at launch/cta = 2/3.
            sat = t_lo >= 1.6 * t_1
            linear = t_hi >= 1.75 * t_lo
            # Track best fallback: prefer saturated linear pairs, and within the same tier require
            # non-degrading T(2w)/T(w) so off-grid (16, 32) on occ=3/12 never degrades (12, 24).
            better = fallback is None or (
                (sat and not fallback[4])
                or (sat == fallback[4] and t_hi * fallback[2] >= 0.95 * fallback[3] * t_lo)
            )
            if linear and better:
                fallback = (w_lo, w_hi, t_lo, t_hi, sat)
                if sat and occ_step is None:
                    occ_step = w_lo
                if sat and (t_hi - t_lo) * min(n_lo, n_hi) >= _MIN_SLOPE_SPAN_MS:
                    break
        if fallback is not None:
            w_lo, w_hi, t_lo, t_hi, _ = fallback
        if t_hi > t_lo:
            wave_ms = (t_hi - t_lo) / (w_hi - w_lo)
            # Strip constant kernel-launch/epilogue y-intercept so cta_ms captures pure
            # Little's-Law concurrency floor (never dropped at w>=2 or divided by split_k).
            launch_ms = max(0.0, t_lo - w_lo * wave_ms)
            cta_ms = max(wave_ms, t_1 - launch_ms)
        else:
            launch_ms = 0.0
            wave_ms = t_hi / w_hi
            cta_ms = max(t_1, wave_ms)

        split_fixed_ms: float | None = None
        split_slope_ms: float | None = None
        split_max_s: int | None = None
        if k_ref is not None:
            fit_splitk = supports_split_k is None or supports_split_k(cfg)
            align_three = fit_splitk and _detect_align_three(
                occ_step if occ_step is not None else w_lo,
                k_ref=k_ref,
                block_k=cfg.block_k,
                launch_ms=launch_ms,
                measured_waves=measured_waves,
                time_wave=lambda w: _time_with_launches(w * eff_mps, 1, None)[0],
            )
            cta_ms, split_fixed_ms, split_slope_ms, split_max_s = _calibrate_k_depth_and_splitk(
                lambda base_ctas, split_k, k: _time_with_launches(base_ctas, split_k, k)[0],
                eff_mps=eff_mps,
                block_k=cfg.block_k,
                k_ref=k_ref,
                wave_ms=wave_ms,
                cta_ms=cta_ms,
                align_three=align_three,
                fit_splitk=fit_splitk,
                split_fixed_base_ctas=split_fixed_base_ctas,
            )

        return WaveTileCalibration(
            wave_ms=wave_ms,
            cta_ms=cta_ms,
            split_fixed_ms=split_fixed_ms,
            split_slope_ms=split_slope_ms,
            k_ref=k_ref if split_fixed_ms is not None else None,
            split_max_s=split_max_s,
        )

    return _calibrate


def _splitk_dominates(
    tile_a: TileConfig | WarpTileConfig,
    cal_a: WaveTileCalibration | None,
    tile_b: TileConfig | WarpTileConfig,
    cal_b: WaveTileCalibration | None,
    *,
    wave_ratio: int = 1,
) -> bool:
    if cal_a is None or cal_a.split_slope_ms is None:
        return True
    if cal_b is None or cal_b.split_slope_ms is None:
        return False
    return (
        tile_b.block_k <= tile_a.block_k
        and cal_b.split_slope_ms * wave_ratio <= cal_a.split_slope_ms
    )


def _tile_dominated(
    tile_a: TileConfig | WarpTileConfig,
    cost_a: float,
    cal_a: WaveTileCalibration | None,
    tile_b: TileConfig | WarpTileConfig,
    cost_b: float,
    cal_b: WaveTileCalibration | None,
) -> bool:
    if tile_a.variant != tile_b.variant:
        return False
    area_a = tile_a.block_m * tile_a.block_n
    area_b = tile_b.block_m * tile_b.block_n
    cta_a = cal_a.cta_ms if (cal_a is not None and cal_a.cta_ms is not None) else cost_a
    cta_b = cal_b.cta_ms if (cal_b is not None and cal_b.cta_ms is not None) else cost_b
    # For Little's-Law roofline max(cta, w * wave), dominance over all w >= 1 reduces to
    # w=1 floor (max(cta_b, ratio * cost_b) <= cta_a) and slope (ratio * cost_b <= cost_a).
    if tile_b.block_m >= tile_a.block_m and tile_b.block_n >= tile_a.block_n and area_b > area_a:
        return (
            cost_b <= cost_a and cta_b <= cta_a and _splitk_dominates(tile_a, cal_a, tile_b, cal_b)
        )
    if (
        tile_a.block_m % tile_b.block_m == 0
        and tile_a.block_n % tile_b.block_n == 0
        and area_a > area_b
        and cost_a * area_b > cost_b * area_a
    ):
        ratio = area_a // area_b
        return max(cta_b, ratio * cost_b) <= cta_a and _splitk_dominates(
            tile_a, cal_a, tile_b, cal_b, wave_ratio=ratio
        )
    return False


def _to_wave_tile[TileT: (TileConfig, WarpTileConfig)](
    tile: TileT,
    cost: float,
    cal: WaveTileCalibration | None,
    min_cost: float,
) -> WaveTile[TileT]:
    wave_cost = max(_WAVE_COST_FLOOR, round(cost / min_cost, _WAVE_COST_PRECISION))
    if cal is None:
        return WaveTile(config=tile, wave_cost=wave_cost)
    cta_cost = (
        None
        if cal.cta_ms is None
        else max(wave_cost, round(cal.cta_ms / min_cost, _WAVE_COST_PRECISION))
    )
    split_slope = (
        max(0.0, round(cal.split_slope_ms / min_cost, _SPLIT_COST_PRECISION))
        if _has_split_cal(cal) and cal.split_slope_ms is not None
        else None
    )
    return WaveTile(
        config=tile,
        wave_cost=wave_cost,
        cta_cost=cta_cost,
        split_slope=split_slope,
    )


def build_wave_schedule[ShapeT, TileT: (TileConfig, WarpTileConfig)](
    report: StageReport[ShapeT, TileT],
    *,
    max_tiles: int = MAX_WAVE_SCHEDULE_TILES,
    prune_dominated: bool = True,
    label: str = "build_wave_schedule",
) -> WaveSchedule[TileT]:
    """Build a normalized, Pareto-pruned :class:`WaveSchedule` from per-tile-shape winners."""
    if not report.results:
        raise ValueError(f"{label} received empty results")
    has_cal = any(res.calibration is not None for res in report.results)
    if has_cal and not all(res.calibration is not None for res in report.results):
        raise ValueError(f"{label} received mixed calibrated and uncalibrated results")

    scored: list[tuple[TileT, float, WaveTileCalibration | None]] = []
    for res in report.results:
        cal = res.calibration
        cost = (
            float(cal.wave_ms)
            if cal is not None
            else float(res.winner_ms) * _default_tile_work_scale(res.winner)
        )
        if not (0.0 < cost < float("inf")):
            raise ValueError(f"{label} received invalid cost {cost!r} for {res.winner!r}")
        scored.append((res.winner, cost, cal))

    split_cals = [cal for _, _, cal in scored if _has_split_cal(cal) and cal is not None]
    k_refs = {cal.k_ref for cal in split_cals if cal.k_ref is not None}
    if len(k_refs) > 1:
        raise ValueError(f"{label} received inconsistent calibration k_ref values {sorted(k_refs)}")
    k_ref = next(iter(k_refs), None)
    shared_sf_ms: float | None = None
    if split_cals and k_ref is not None:
        # Large tiles whose partial buffers spill cache at high split_k yield convex R(s) whose
        # NNLS intercept clamps at 0.0; aggregate interior positive fits when present so
        # boundary-clamped tiles do not collapse the shared Split-K fixed floor.
        sf_vals = [cal.split_fixed_ms for cal in split_cals if cal.split_fixed_ms is not None]
        pos_sf_vals = [v for v in sf_vals if v > 0.0]
        shared_sf_ms = float(statistics.median(pos_sf_vals or sf_vals))
        projected: list[tuple[TileT, float, WaveTileCalibration | None]] = []
        for tile, cost, cal in scored:
            eff_cal = cal
            if (
                _has_split_cal(cal)
                and cal is not None
                and cal.split_fixed_ms is not None
                and cal.split_slope_ms is not None
            ):
                s_hi = (
                    cal.split_max_s
                    if cal.split_max_s is not None
                    else _splitk_probe_splits(
                        k_ref,
                        tile.block_k,
                        cta_ms=cost if cal.cta_ms is None else cal.cta_ms,
                        wave_ms=cost,
                    )[-1]
                )
                # Preserve R(s_hi) monotonically across tiles sharing block_k.
                ss = max(0.0, cal.split_slope_ms + (cal.split_fixed_ms - shared_sf_ms) / s_hi)
                eff_cal = replace(cal, split_slope_ms=ss)
            projected.append((tile, cost, eff_cal))
        scored = projected

    if prune_dominated:
        scored = [
            (tile_a, cost_a, cal_a)
            for idx, (tile_a, cost_a, cal_a) in enumerate(scored)
            if not any(
                idx != jdx and _tile_dominated(tile_a, cost_a, cal_a, tile_b, cost_b, cal_b)
                for jdx, (tile_b, cost_b, cal_b) in enumerate(scored)
            )
        ]

    if len(scored) > max_tiles:
        scored = _select_frontier_subset(scored, max_tiles)

    min_cost = min(cost for _, cost, _ in scored)
    built = tuple(_to_wave_tile(tile, cost, cal, min_cost) for tile, cost, cal in scored)
    has_split = (
        k_ref is not None
        and shared_sf_ms is not None
        and any(wt.split_slope is not None for wt in built)
    )
    split_fixed = (
        max(0.0, round(shared_sf_ms / min_cost, _SPLIT_COST_PRECISION))
        if has_split and shared_sf_ms is not None
        else None
    )
    return WaveSchedule(tiles=built, k_ref=k_ref if has_split else None, split_fixed=split_fixed)


def prepare_fixed_field[CfgT: (BlockConfig, TileConfig, WarpTileConfig), BackendT](
    *,
    tuning: ModuleType,
    make_backend: Callable[[Any], BackendT],
    stage_field: str,
    build_harness: Callable[
        [torch.device, AcceleratorTarget, Callable[[CfgT], BackendT]],
        StageHarness[str, CfgT],
    ],
) -> Callable[[torch.device, AcceleratorTarget], StageHarness[str, CfgT]]:
    """Build a ``prepare`` callback binding ``stage_field`` overrides into ``make_backend``."""

    def _prep(dev: torch.device, target: AcceleratorTarget) -> StageHarness[str, CfgT]:
        prod = resolve_prod_tuning(tuning.resolve_arch_tuning, target)

        @cache
        def _make_be(cfg: CfgT) -> BackendT:
            return make_backend(replace(prod, **{stage_field: cfg}))

        return build_harness(dev, target, _make_be)

    return _prep


def prepare_trait_field[CfgT: (BlockConfig, TileConfig, WarpTileConfig), BackendT](
    *,
    tuning: ModuleType,
    make_backend: Callable[[Any], BackendT],
    stage_field: str,
    build_harness: Callable[
        [torch.device, AcceleratorTarget, Callable[[tuple[TraitValue, ...], CfgT], BackendT]],
        StageHarness[tuple[TraitValue, ...], CfgT],
    ],
) -> Callable[[torch.device, AcceleratorTarget], StageHarness[tuple[TraitValue, ...], CfgT]]:
    """Build a ``prepare`` callback binding ``TraitTable`` entry overrides into ``make_backend``."""

    def _prep(
        dev: torch.device, target: AcceleratorTarget
    ) -> StageHarness[tuple[TraitValue, ...], CfgT]:
        prod = resolve_prod_tuning(tuning.resolve_arch_tuning, target)
        table: TraitTable[CfgT] = getattr(prod, stage_field)

        @cache
        def _make_be(trait_key: tuple[TraitValue, ...], cfg: CfgT) -> BackendT:
            entries = {**table.entries, trait_key: cfg}
            return make_backend(
                replace(prod, **{stage_field: TraitTable(traits=table.traits, entries=entries)})
            )

        return build_harness(dev, target, _make_be)

    return _prep


def register_fixed_stage[CfgT: (BlockConfig, TileConfig, WarpTileConfig)](
    *,
    stage_id: str,
    backends: tuple[str, ...],
    description: str,
    tuning: ModuleType,
    stage_field: str,
    prepare: Callable[[torch.device, AcceleratorTarget], StageHarness[str, CfgT]],
    use_cuda_graph: bool = True,
    cold_l2: bool = True,
) -> StageDefinition[str, CfgT]:
    """Register a single-config V2 autotune stage driven by a leaf ``StageSpec``."""
    spec = _require_stage_spec(tuning, stage_field, (BlockSpec, TileSpec, WarpTileSpec))
    spec_desc = (_format_leaf_axes(spec),)
    return register_stage(
        StageDefinition[str, CfgT](
            stage_id=stage_id,
            backends=backends,
            description=description,
            tuning=tuning,
            patch_field=stage_field,
            shapes=(stage_field,),
            candidates=_leaf_candidates(spec),
            describe_space=spec_desc,
            spill_key=lambda _s, cfg: cfg,
            prod_cfg=lambda arch, _s: getattr(arch, stage_field),
            build_patch=lambda rep: rep.results[0].winner,
            validate_candidate=lambda target, _s, cfg: spec.validate(
                cfg, arch=target.architecture, label=f"{stage_id}"
            ),
            prepare=prepare,
            use_cuda_graph=use_cuda_graph,
            cold_l2=cold_l2,
        )
    )


def register_trait_stage[CfgT: (BlockConfig, TileConfig, WarpTileConfig)](
    *,
    stage_id: str,
    backends: tuple[str, ...],
    description: str,
    tuning: ModuleType,
    stage_field: str,
    prepare: Callable[
        [torch.device, AcceleratorTarget], StageHarness[tuple[TraitValue, ...], CfgT]
    ],
    use_cuda_graph: bool = True,
    cold_l2: bool = True,
) -> StageDefinition[tuple[TraitValue, ...], CfgT]:
    """Register a compile-time ``TraitTable`` V2 autotune stage driven by ``TraitTableSpec``."""
    spec = _require_stage_spec(tuning, stage_field, TraitTableSpec)
    spec_desc = (f"Traits: {spec.traits!r}", _format_leaf_axes(spec.leaf))

    def _validate(target: AcceleratorTarget, key: tuple[TraitValue, ...], cfg: LeafConfig) -> None:
        spec.leaf.validate(cfg, arch=target.architecture, label=f"{stage_id}{key!r}")
        if spec.key_check is not None:
            spec.key_check(key, cfg, target.architecture)

    return register_stage(
        StageDefinition[tuple[TraitValue, ...], CfgT](
            stage_id=stage_id,
            backends=backends,
            description=description,
            tuning=tuning,
            patch_field=stage_field,
            shapes=spec.keys,
            candidates=_leaf_candidates(spec.leaf),
            describe_space=spec_desc,
            spill_key=lambda key, cfg: (key, cfg),
            prod_cfg=lambda arch, key: getattr(arch, stage_field).entries[key],
            build_patch=lambda rep: TraitTable(
                traits=spec.traits,
                entries={res.shape: res.winner for res in rep.results},
            ),
            validate_candidate=_validate,
            prepare=prepare,
            use_cuda_graph=use_cuda_graph,
            cold_l2=cold_l2,
        )
    )


def register_wave_schedule_stage[TileT: (TileConfig, WarpTileConfig), ShapeT: WaveTileShape](
    *,
    stage_id: str,
    backends: tuple[str, ...],
    description: str,
    tuning: ModuleType,
    stage_field: str,
    prepare: Callable[[torch.device, AcceleratorTarget], StageHarness[ShapeT, TileT]],
    tile_shapes: Sequence[ShapeT] | Callable[[AcceleratorTarget], Sequence[ShapeT]] | None = None,
    prune_dominated: bool = True,
    use_cuda_graph: bool = True,
    cold_l2: bool = True,
) -> StageDefinition[ShapeT, TileT]:
    """Register a ``WaveSchedule`` V2 autotune stage driven by ``WaveScheduleSpec``."""
    spec = _require_stage_spec(tuning, stage_field, WaveScheduleSpec)
    tile_spec = spec.tile
    multi_variant = len(tile_spec.variant_values) > 1
    shapes_arg: Any = (
        _default_wave_tile_shapes(tile_spec, multi_variant=multi_variant)
        if tile_shapes is None
        else tile_shapes
    )
    pinned = ("block_m", "block_n", *({"variant"} if multi_variant else ()))
    spec_desc = (_format_leaf_axes(tile_spec, pinned=pinned),)

    def _prod_tile(arch: object, shape: ShapeT) -> TileT | ParityBaseline[TileT]:
        schedule: WaveSchedule[TileT] = getattr(arch, stage_field)
        for entry in schedule.tiles:
            if len(shape) == 3:
                if (entry.config.variant, entry.config.block_m, entry.config.block_n) == shape:
                    return entry.config
            elif (entry.config.block_m, entry.config.block_n) == shape:
                return entry.config
        # Use the smallest-area shipped tile as a guaranteed-legal parity baseline.
        ref_tile = min(
            schedule.tiles,
            key=lambda t: (
                t.config.block_m * t.config.block_n,
                float("inf") if t.wave_cost is None else t.wave_cost,
            ),
        ).config
        return ParityBaseline(ref_tile)

    return register_stage(
        StageDefinition[ShapeT, TileT](
            stage_id=stage_id,
            backends=backends,
            description=description,
            tuning=tuning,
            patch_field=stage_field,
            shapes=shapes_arg,
            candidates=_wave_tile_candidates(tile_spec, multi_variant=multi_variant),
            describe_space=spec_desc,
            spill_key=lambda _s, cfg: cfg,
            prod_cfg=_prod_tile,
            build_patch=lambda rep: build_wave_schedule(
                rep,
                max_tiles=spec.max_tiles,
                prune_dominated=prune_dominated,
                label=stage_id,
            ),
            validate_candidate=lambda target, _s, cfg: tile_spec.validate(
                cfg, arch=target.architecture, label=stage_id
            ),
            prepare=prepare,
            use_cuda_graph=use_cuda_graph,
            cold_l2=cold_l2,
        )
    )


def register_threshold_stage(  # noqa: PLR0913
    *,
    stage_id: str,
    backends: tuple[str, ...],
    description: str,
    tuning: ModuleType,
    stage_field: str,
    prepare: Callable[[torch.device, AcceleratorTarget], StageHarness[int, bool]],
    min_probe: int | None = None,
    max_probe: int = 4096,
    bisect_steps: int = 2,
    enable_reason: str = "enable gated fast path",
    disable_reason: str = "disable gated fast path",
    use_cuda_graph: bool = True,
    cold_l2: bool = True,
    register: bool = True,
) -> StageDefinition[int, bool]:
    """Build (and by default register) an adaptive ``DispatchThreshold`` V2 stage."""
    spec = _require_stage_spec(tuning, stage_field, ThresholdSpec)
    search = AdaptiveThresholdSearch(
        min_limit=spec.min_limit,
        max_limit=spec.max_limit,
        min_probe=spec.min_limit + 1 if min_probe is None else min_probe,
        max_probe=max_probe,
        bisect_steps=bisect_steps,
    )
    spec_desc = (f"Threshold (False: {disable_reason}; True: {enable_reason})",)
    endpoint_shapes = (
        (search.min_probe,)
        if search.min_probe == search.upper_probe
        else (search.min_probe, search.upper_probe)
    )

    def _validate(target: AcceleratorTarget, pt: int, enabled: bool) -> None:
        spec.validate(
            DispatchThreshold(limit=pt if enabled else spec.min_limit),
            arch=target.architecture,
            label=stage_id,
        )

    defn = StageDefinition[int, bool](
        stage_id=stage_id,
        backends=backends,
        description=description,
        tuning=tuning,
        patch_field=stage_field,
        shapes=endpoint_shapes,
        candidates=lambda _target, _pt: (False, True),
        describe_space=spec_desc,
        spill_key=lambda pt, enabled: (pt, enabled),
        prod_cfg=lambda arch, pt: getattr(arch, stage_field).allows(
            pt, min_value=spec.min_limit + 1
        ),
        build_patch=lambda rep: search.resolve_patch(rep.results),
        validate_candidate=_validate,
        prepare=prepare,
        use_cuda_graph=use_cuda_graph,
        cold_l2=cold_l2,
        threshold_search=search,
    )
    return register_stage(defn) if register else defn


__all__ = [
    "build_wave_schedule",
    "make_wave_calibrator",
    "prepare_fixed_field",
    "prepare_trait_field",
    "register_fixed_stage",
    "register_threshold_stage",
    "register_trait_stage",
    "register_wave_schedule_stage",
]
