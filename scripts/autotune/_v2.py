"""Generic V2 autotuner stage builders driven directly by L0 ``TuningSchema`` declarations.

Eliminates duplicated search-space constants and hand-written ``build_patch`` / ``prod_cfg`` /
``validate_candidate`` glue across V2 closed-vocabulary operators.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Sequence
from dataclasses import replace
from functools import cache
from types import ModuleType
from typing import Any, cast

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._tuning import (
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
    ParityBaseline,
    StageDefinition,
    StageHarness,
    compress_crossover_threshold,
    register_stage,
    resolve_prod_tuning,
)
from ._space import CandidateFamily, FixedCandidate, Guard, SpaceEntry

_WAVE_COST_PRECISION = 2
_SPLIT_COST_PRECISION = 3
_WAVE_COST_FLOOR = 0.01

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


def _leaf_space(spec: LeafSpec) -> tuple[CandidateFamily[Any], ...]:
    axes: dict[str | tuple[str, ...], Any] = {**spec.axes()}
    return (CandidateFamily(spec.config_cls, axes=axes),)


def _shape_bm(shape: WaveTileShape) -> int:
    return shape[1] if len(shape) == 3 else shape[0]


def _shape_bn(shape: WaveTileShape) -> int:
    return shape[2] if len(shape) == 3 else shape[1]


def _wave_tile_space(
    spec: TileSpec | WarpTileSpec,
    *,
    multi_variant: bool,
) -> tuple[CandidateFamily[Any], ...]:
    axes: dict[str | tuple[str, ...], Any] = {
        **spec.axes(),
        "block_m": lambda _t, shape: (_shape_bm(shape),),
        "block_n": lambda _t, shape: (_shape_bn(shape),),
    }
    if multi_variant:
        axes["variant"] = lambda _t, shape: (shape[0],)
    return (CandidateFamily(spec.config_cls, axes=axes),)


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


def make_wave_calibrator[TileT: (TileConfig, WarpTileConfig)](
    *,
    num_mps: int,
    make_probe: Callable[[TileT, int, int, int | None], tuple[Callable[[], object], int]],
    k_ref: int | None = None,
    supports_split_k: Callable[[TileT], bool] | None = None,
) -> Callable[[object, TileT, Callable[[Callable[[], object]], float]], WaveTileCalibration]:
    """Build a post-tournament 2-term hardware calibrator for a ``WaveSchedule`` stage.

    ``make_probe(cfg, base_ctas, split_k, k)`` returns ``(run_fn, num_launches)``; ``k`` is
    ``None`` for full-depth roofline probes and an explicit reduced depth for Split-K probes.
    Measures 1-wave latency ``cta_ms``, saturated marginal slope ``wave_ms`` (doubling
    ``(4, 8) -> (8, 16) -> (16, 32)`` waves until past the latency knee and in the linear
    regime), and—when ``k_ref`` is set—fits ``(split_fixed_ms, split_slope_ms)`` at 1 full
    MP-wave via 2-point NNLS over ``s = 1, 2, 4`` with exact launch/Stage-2 cancellation.
    """
    eff_mps = max(1, num_mps)

    def _calibrate(
        _shape: object,
        cfg: TileT,
        measure_ms: Callable[[Callable[[], object]], float],
    ) -> WaveTileCalibration:
        def _time(base_ctas: int, split_k: int, k: int | None) -> float:
            run_fn, n_launches = make_probe(cfg, base_ctas, split_k, k)
            return measure_ms(run_fn) / max(1, n_launches)

        t_1 = _time(eff_mps, 1, None)
        w_lo, w_hi = 4, 8
        t_lo = _time(w_lo * eff_mps, 1, None)
        t_hi = _time(w_hi * eff_mps, 1, None)
        while w_hi < 32 and (t_lo < 2.0 * t_1 or t_hi < 1.5 * t_lo):
            w_lo, t_lo = w_hi, t_hi
            w_hi *= 2
            t_hi = _time(w_hi * eff_mps, 1, None)
        wave_ms = (t_hi - t_lo) / (w_hi - w_lo) if t_hi > t_lo else t_hi / w_hi
        cta_ms = max(t_1, wave_ms)

        split_fixed_ms: float | None = None
        split_slope_ms: float | None = None
        if k_ref is not None and (supports_split_k is None or supports_split_k(cfg)):
            bk = max(1, cfg.block_k)
            k_red = max(4 * bk, k_ref // 4)
            times = {s: _time(eff_mps, s, k_red) for s in (1, 2, 4)}
            k_tiles = (k_red + bk - 1) // bk
            ref_k_tiles = (k_ref + bk - 1) // bk

            def _body(s: int) -> float:
                # At base_ctas == eff_mps, sm_waves == s; Little's-Law roofline is max(cta, s*w).
                return max(cta_ms, s * wave_ms) * (((k_tiles + s - 1) // s) / ref_k_tiles)

            b1 = _body(1)
            r2 = (times[2] - times[1]) + (b1 - _body(2))
            r4 = (times[4] - times[1]) + (b1 - _body(4))
            # Exact 2-point non-negative least squares for R(s) = a + b * s at s in (2, 4).
            if r4 > 2.0 * r2:
                split_fixed_ms = 0.0
                split_slope_ms = max(0.0, (r2 + 2.0 * r4) / 10.0)
            elif r4 >= r2:
                split_slope_ms = (r4 - r2) / 2.0
                split_fixed_ms = max(0.0, r2 - 2.0 * split_slope_ms)
            else:
                split_slope_ms = 0.0
                split_fixed_ms = max(0.0, 0.5 * (r2 + r4))

        return WaveTileCalibration(
            wave_ms=wave_ms,
            cta_ms=cta_ms,
            split_fixed_ms=split_fixed_ms,
            split_slope_ms=split_slope_ms,
            k_ref=k_ref if split_fixed_ms is not None else None,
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
    if cal_a is None or cal_a.split_fixed_ms is None or cal_a.split_slope_ms is None:
        return True
    if cal_b is None or cal_b.split_fixed_ms is None or cal_b.split_slope_ms is None:
        return False
    return (
        tile_b.block_k <= tile_a.block_k
        and cal_b.split_fixed_ms <= cal_a.split_fixed_ms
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
) -> tuple[WaveTile[TileT], int | None]:
    wave_cost = max(_WAVE_COST_FLOOR, round(cost / min_cost, _WAVE_COST_PRECISION))
    if cal is None:
        return WaveTile(config=tile, wave_cost=wave_cost), None
    cta_cost = (
        None
        if cal.cta_ms is None
        else max(wave_cost, round(cal.cta_ms / min_cost, _WAVE_COST_PRECISION))
    )
    has_split = cal.split_fixed_ms is not None and cal.split_slope_ms is not None
    split_fixed = (
        max(0.0, round(cal.split_fixed_ms / min_cost, _SPLIT_COST_PRECISION))
        if has_split and cal.split_fixed_ms is not None
        else None
    )
    split_slope = (
        max(0.0, round(cal.split_slope_ms / min_cost, _SPLIT_COST_PRECISION))
        if has_split and cal.split_slope_ms is not None
        else None
    )
    return (
        WaveTile(
            config=tile,
            wave_cost=wave_cost,
            cta_cost=cta_cost,
            split_fixed=split_fixed,
            split_slope=split_slope,
        ),
        cal.k_ref if has_split else None,
    )


def build_wave_schedule[ShapeT, TileT: (TileConfig, WarpTileConfig)](
    report: StageReport[ShapeT, TileT],
    *,
    work_scale: Callable[[TileT], float] = _default_tile_work_scale,
    max_tiles: int = 8,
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
            else float(res.winner_ms) * float(work_scale(res.winner))
        )
        if not (0.0 < cost < float("inf")):
            raise ValueError(f"{label} received invalid cost {cost!r} for {res.winner!r}")
        scored.append((res.winner, cost, cal))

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
    built = [_to_wave_tile(tile, cost, cal, min_cost) for tile, cost, cal in scored]
    k_refs = {k_ref for _, k_ref in built if k_ref is not None}
    if len(k_refs) > 1:
        raise ValueError(f"{label} received inconsistent calibration k_ref values {sorted(k_refs)}")
    return WaveSchedule(tiles=tuple(wt for wt, _ in built), k_ref=next(iter(k_refs), None))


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
    shape_label: str | None = None,
    use_cuda_graph: bool = True,
    cold_l2: bool = True,
    max_spill_bytes: int = 0,
) -> StageDefinition[str, CfgT]:
    """Register a single-config V2 autotune stage driven by a leaf ``StageSpec``."""
    spec = _require_stage_spec(tuning, stage_field, (BlockSpec, TileSpec, WarpTileSpec))
    label = stage_field if shape_label is None else shape_label
    return register_stage(
        StageDefinition[str, CfgT](
            stage_id=stage_id,
            backends=backends,
            description=description,
            tuning=tuning,
            patch_field=stage_field,
            shapes=(label,),
            space=_leaf_space(spec),
            spill_key=lambda _s, cfg: cfg,
            prod_cfg=lambda arch, _s: getattr(arch, stage_field),
            build_patch=lambda rep: rep.results[0].winner,
            validate_candidate=lambda target, _s, cfg: spec.validate(
                cfg, arch=target.architecture, label=f"{stage_id}"
            ),
            prepare=prepare,
            coarse_anchor_only=False,
            use_cuda_graph=use_cuda_graph,
            cold_l2=cold_l2,
            max_spill_bytes=max_spill_bytes,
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
    spill_key: Callable[[tuple[TraitValue, ...], CfgT], Hashable] | None = None,
    use_cuda_graph: bool = True,
    cold_l2: bool = True,
    max_spill_bytes: int = 0,
) -> StageDefinition[tuple[TraitValue, ...], CfgT]:
    """Register a compile-time ``TraitTable`` V2 autotune stage driven by ``TraitTableSpec``."""
    spec = _require_stage_spec(tuning, stage_field, TraitTableSpec)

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
            space=_leaf_space(spec.leaf),
            spill_key=(lambda key, cfg: (key, cfg)) if spill_key is None else spill_key,
            prod_cfg=lambda arch, key: getattr(arch, stage_field).entries[key],
            build_patch=lambda rep: TraitTable(
                traits=spec.traits,
                entries={res.shape: res.winner for res in rep.results},
            ),
            validate_candidate=_validate,
            prepare=prepare,
            coarse_anchor_only=False,
            use_cuda_graph=use_cuda_graph,
            cold_l2=cold_l2,
            max_spill_bytes=max_spill_bytes,
        )
    )


def register_wave_schedule_stage[TileT: (TileConfig, WarpTileConfig), ShapeT: WaveTileShape](  # noqa: PLR0913
    *,
    stage_id: str,
    backends: tuple[str, ...],
    description: str,
    tuning: ModuleType,
    stage_field: str,
    prepare: Callable[[torch.device, AcceleratorTarget], StageHarness[ShapeT, TileT]],
    tile_shapes: Sequence[ShapeT] | Callable[[AcceleratorTarget], Sequence[ShapeT]] | None = None,
    work_scale: Callable[[TileT], float] = _default_tile_work_scale,
    prune_dominated: bool = True,
    use_cuda_graph: bool = True,
    cold_l2: bool = True,
    max_spill_bytes: int = 0,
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
            key=lambda t: (t.config.block_m * t.config.block_n, t.wave_cost),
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
            space=_wave_tile_space(tile_spec, multi_variant=multi_variant),
            spill_key=lambda _s, cfg: cfg,
            prod_cfg=_prod_tile,
            build_patch=lambda rep: build_wave_schedule(
                rep,
                work_scale=work_scale,
                max_tiles=spec.max_tiles,
                prune_dominated=prune_dominated,
                label=stage_id,
            ),
            validate_candidate=lambda target, _s, cfg: tile_spec.validate(
                cfg, arch=target.architecture, label=stage_id
            ),
            prepare=prepare,
            coarse_anchor_only=False,
            use_cuda_graph=use_cuda_graph,
            cold_l2=cold_l2,
            max_spill_bytes=max_spill_bytes,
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
    enable_reason: str = "enable gated fast path",
    disable_reason: str = "disable gated fast path",
    use_cuda_graph: bool = True,
    cold_l2: bool = True,
    max_spill_bytes: int = 0,
) -> StageDefinition[int, bool]:
    """Register a monotonic crossover ``DispatchThreshold`` V2 stage driven by ``ThresholdSpec``."""
    spec = _require_stage_spec(tuning, stage_field, ThresholdSpec)
    if not spec.candidate_limits:
        raise ValueError(
            f"{tuning.__name__}.SCHEMA.stages[{stage_field!r}] must declare candidate_limits"
        )
    if any(pt <= spec.min_limit for pt in spec.candidate_limits):
        raise ValueError(
            f"{tuning.__name__}.SCHEMA.stages[{stage_field!r}].candidate_limits "
            f"must all exceed min_limit={spec.min_limit}"
        )

    def _can_enable(target: AcceleratorTarget, pt: int) -> bool:
        try:
            spec.validate(DispatchThreshold(limit=pt), arch=target.architecture, label=stage_id)
        except ValueError:
            return False
        return True

    space: tuple[SpaceEntry[bool], ...] = (
        FixedCandidate(False, reason=disable_reason),
        FixedCandidate(
            True,
            reason=enable_reason,
            when=Guard("ThresholdSpec hardware/range check", _can_enable),
        ),
    )

    def _validate(target: AcceleratorTarget, pt: int, enabled: bool) -> None:
        spec.validate(
            DispatchThreshold(limit=pt if enabled else spec.min_limit),
            arch=target.architecture,
            label=stage_id,
        )

    return register_stage(
        StageDefinition[int, bool](
            stage_id=stage_id,
            backends=backends,
            description=description,
            tuning=tuning,
            patch_field=stage_field,
            shapes=spec.candidate_limits,
            space=space,
            spill_key=lambda pt, enabled: (pt, enabled),
            prod_cfg=lambda arch, pt: spec.min_limit < pt <= getattr(arch, stage_field).limit,
            build_patch=lambda rep: DispatchThreshold(
                limit=compress_crossover_threshold(rep.results, key=int, disabled=spec.min_limit)
            ),
            validate_candidate=_validate,
            prepare=prepare,
            coarse_anchor_only=False,
            use_cuda_graph=use_cuda_graph,
            cold_l2=cold_l2,
            max_spill_bytes=max_spill_bytes,
        )
    )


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
