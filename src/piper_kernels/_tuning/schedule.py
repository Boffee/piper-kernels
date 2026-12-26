"""Universal runtime wave-occupancy tile and 1-D block scheduling planners."""

from __future__ import annotations

from collections.abc import Callable

from .configs import (
    WAVE_COST_SCALE,
    TileConfig,
    TileLike,
    WarpTileConfig,
    WaveSchedule,
    WaveTile,
    analytical_wave_cost,
)

# Fixed-point integer Split-K overhead matching 0.002 * WAVE_COST_SCALE (legacy 1-term fallback).
_SPLIT_K_OVERHEAD_SCALED = 2_000


def _wave_body_scaled(sm_waves: int, cost_scaled: int, cta_scaled: int | None) -> int:
    """Return exact integer Little's-Law roofline body ``max(cta, sm_waves * wave)``."""
    work = sm_waves * cost_scaled
    return work if cta_scaled is None else max(cta_scaled, work)


def select_tile[TileT: (TileConfig, WarpTileConfig)](
    schedule: WaveSchedule[TileT],
    *,
    rows: int,
    cols: int,
    num_multiprocessors: int,
    batch: int = 1,
    predicate: Callable[[TileT], bool] | None = None,
) -> TileT:
    """Select the tile minimizing 2-term Little's-Law roofline latency.

    Uses precomputed integer fixed-point costs so ``torch.compile(dynamic=True)`` avoids
    ``SymFloat`` graph restarts. Unmeasured tiles fall back to the deterministic analytical
    roofline prior ``sqrt((block_m * block_n) / min_area)``; omitting ``cta_cost`` reduces
    identically to ``ceil(ctas / num_multiprocessors) * wave_cost``.
    """
    eff_rows = max(1, rows)
    eff_cols = max(1, cols)
    eff_batch = max(1, batch)
    wave_slots = max(1, num_multiprocessors)

    best: TileT | None = None
    best_key: tuple[int, int, int] | None = None
    for entry, cost_scaled in zip(schedule.tiles, schedule._scaled_costs, strict=True):
        cfg = entry.config
        if predicate is not None and not predicate(cfg):
            continue
        ctas = (
            eff_batch
            * ((eff_rows + cfg.block_m - 1) // cfg.block_m)
            * ((eff_cols + cfg.block_n - 1) // cfg.block_n)
        )
        waves = (ctas + wave_slots - 1) // wave_slots
        key = (
            _wave_body_scaled(waves, cost_scaled, entry._scaled_cta_cost),
            cost_scaled,
            -(cfg.block_m * cfg.block_n),
        )
        if best_key is None or key < best_key:
            best = cfg
            best_key = key
    if best is None:
        raise ValueError("No eligible tile found in WaveSchedule")
    return best


def clamp_pow2_block_size(
    max_block_size: int,
    *,
    items: int,
    parallel_groups: int = 1,
    num_multiprocessors: int = 1,
    target_ctas_per_mp: int = 0,
) -> int:
    """Step a power-of-two 1-D CTA block size down until grid occupancy saturates the GPU."""
    if max_block_size <= 1 or items <= 1 or parallel_groups <= 0:
        return 1
    block_size = max_block_size
    while block_size > items and block_size > 1:
        block_size //= 2
    if target_ctas_per_mp <= 0:
        return max(1, block_size)
    target_ctas = max(1, num_multiprocessors) * target_ctas_per_mp
    while block_size > 1 and (items // block_size) * parallel_groups < target_ctas:
        block_size //= 2
    return block_size


def _split_k_candidates(limit: int, *, pow2: bool) -> list[int]:
    if not pow2:
        return list(range(1, limit + 1))
    out: list[int] = []
    s = 1
    while s <= limit:
        out.append(s)
        s <<= 1
    return out


def _splitk_wave_cost_num(
    *,
    base_ctas: int,
    total_k_tiles: int,
    split_k: int,
    num_mps: int,
    target_waves: int,
    cost_scaled: int,
    cta_scaled: int | None = None,
) -> int:
    """Return exact integer numerator for Split-K cost over ``total_k_tiles`` (no ``k_ref``)."""
    sm_waves = (base_ctas * split_k + num_mps - 1) // num_mps
    k_tiles_per_cta = (total_k_tiles + split_k - 1) // split_k
    split_overhead = 0 if split_k == 1 else _SPLIT_K_OVERHEAD_SCALED * (split_k - 1)
    if cta_scaled is None:
        eff_waves = max(target_waves, sm_waves)
        return eff_waves * (k_tiles_per_cta * cost_scaled + split_overhead * total_k_tiles)
    body = _wave_body_scaled(sm_waves, cost_scaled, cta_scaled)
    return body * k_tiles_per_cta + sm_waves * split_overhead * total_k_tiles


def _best_split_k(
    *,
    base_ctas: int,
    total_k_tiles: int,
    limit: int,
    num_mps: int,
    target_waves: int,
    cost_scaled: int,
    pow2: bool,
    cta_scaled: int | None = None,
) -> tuple[int, int]:
    if limit <= 1 or (cta_scaled is None and base_ctas >= num_mps * target_waves):
        return (
            1,
            _splitk_wave_cost_num(
                base_ctas=base_ctas,
                total_k_tiles=total_k_tiles,
                split_k=1,
                num_mps=num_mps,
                target_waves=target_waves,
                cost_scaled=cost_scaled,
                cta_scaled=cta_scaled,
            ),
        )
    best_s = 1
    best_num: int | None = None
    for s in _split_k_candidates(limit, pow2=pow2):
        num = _splitk_wave_cost_num(
            base_ctas=base_ctas,
            total_k_tiles=total_k_tiles,
            split_k=s,
            num_mps=num_mps,
            target_waves=target_waves,
            cost_scaled=cost_scaled,
            cta_scaled=cta_scaled,
        )
        if best_num is None or num < best_num:
            best_s = s
            best_num = num
    assert best_num is not None
    return best_s, best_num


def _calibrated_splitk_cost_rat[TileT: (TileConfig, WarpTileConfig)](
    tile: WaveTile[TileT],
    *,
    base_ctas: int,
    total_k_tiles: int,
    ref_k_tiles: int,
    split_k: int,
    num_mps: int,
    cost_scaled: int,
    split_fixed_scaled: int,
) -> tuple[int, int]:
    """Return exact integer rational ``(num, den)`` for 2-term roofline + Split-K reduction."""
    sm_waves = (base_ctas * split_k + num_mps - 1) // num_mps
    k_num = (total_k_tiles + split_k - 1) // split_k
    body = _wave_body_scaled(sm_waves, cost_scaled, tile._scaled_cta_cost)
    if split_k == 1:
        return body * k_num, ref_k_tiles
    ss = 0 if tile._scaled_split_slope is None else tile._scaled_split_slope
    return (
        body * k_num * num_mps
        + (split_fixed_scaled * num_mps + ss * split_k * base_ctas) * ref_k_tiles,
        ref_k_tiles * num_mps,
    )


def _best_calibrated_split_k[TileT: (TileConfig, WarpTileConfig)](
    tile: WaveTile[TileT],
    *,
    base_ctas: int,
    total_k_tiles: int,
    ref_k_tiles: int,
    limit: int,
    num_mps: int,
    cost_scaled: int,
    split_fixed_scaled: int | None,
    pow2: bool,
) -> tuple[int, int, int]:
    cands = (
        [1]
        if (limit <= 1 or split_fixed_scaled is None or tile._scaled_split_slope is None)
        else _split_k_candidates(limit, pow2=pow2)
    )
    sf_scaled = 0 if split_fixed_scaled is None else split_fixed_scaled
    best_s = 1
    best_num: int | None = None
    best_den = 1
    for s in cands:
        num, den = _calibrated_splitk_cost_rat(
            tile,
            base_ctas=base_ctas,
            total_k_tiles=total_k_tiles,
            ref_k_tiles=ref_k_tiles,
            split_k=s,
            num_mps=num_mps,
            cost_scaled=cost_scaled,
            split_fixed_scaled=sf_scaled,
        )
        if best_num is None or num * best_den < best_num * den:
            best_s, best_num, best_den = s, num, den
    assert best_num is not None
    return best_s, best_num, best_den


def plan_split_k(
    tile: TileLike | tuple[int, int, int],
    *,
    rows: int,
    cols: int,
    k: int,
    num_multiprocessors: int,
    target_waves: int = 1,
    batch: int = 1,
    min_k_per_split: int = 1,
    max_splits: int = 8,
    pow2: bool = False,
) -> int:
    """Choose analytical Split-K / Split-KV factor minimizing wave-completion + reduction cost.

    Accepts a ``TileConfig``/``WarpTileConfig`` or a ``(block_m, block_n, block_k)`` tuple and
    picks the smallest ``s`` in ``1..limit`` minimizing wave-completion + reduction cost.
    """
    block_m, block_n, block_k = (
        tile if isinstance(tile, tuple) else (tile.block_m, tile.block_n, tile.block_k)
    )
    if min(block_m, block_n, block_k, target_waves, min_k_per_split, max_splits) <= 0:
        raise ValueError(
            "block dims, target_waves, min_k_per_split, and max_splits must be positive, got "
            f"{(block_m, block_n, block_k, target_waves, min_k_per_split, max_splits)!r}"
        )
    if min(rows, cols, k, batch) <= 0:
        return 1

    total_k_tiles = (k + block_k - 1) // block_k
    limit = min(max_splits, total_k_tiles, max(1, k // min_k_per_split))
    num_mps = max(1, num_multiprocessors)
    base_ctas = batch * ((rows + block_m - 1) // block_m) * ((cols + block_n - 1) // block_n)
    best_s, _ = _best_split_k(
        base_ctas=base_ctas,
        total_k_tiles=total_k_tiles,
        limit=limit,
        num_mps=num_mps,
        target_waves=target_waves,
        cost_scaled=WAVE_COST_SCALE,
        pow2=pow2,
    )
    return best_s


def select_splitk_tile[TileT: (TileConfig, WarpTileConfig)](
    schedule: WaveSchedule[TileT],
    *,
    rows: int,
    cols: int,
    k: int,
    num_multiprocessors: int,
    target_warps_per_mp: int = 0,
    batch: int = 1,
    max_splits: int | Callable[[TileT], int] = 8,
    pow2: bool = False,
    predicate: Callable[[TileT], bool] | None = None,
) -> tuple[TileT, int]:
    """Jointly select ``(tile, split_k)`` minimizing unified Split-K wave-completion time.

    Uses exact integer rational arithmetic so ``torch.compile(dynamic=True)`` avoids
    ``SymFloat`` graph restarts. When ``schedule.k_ref`` is present, evaluates the measured
    2-term Little's-Law roofline (scaled by ``K / k_ref``) plus
    ``schedule.split_fixed + tile.split_slope * s * (base_ctas / num_mps)`` reduction, ignoring
    ``target_warps_per_mp``; tiles omitting ``split_slope`` remain eligible at ``split_k = 1``.
    Otherwise falls back to the legacy 1-term model.
    """
    if target_warps_per_mp < 0 or (isinstance(max_splits, int) and max_splits <= 0):
        raise ValueError(
            "target_warps_per_mp must be non-negative and max_splits positive, got "
            f"{(target_warps_per_mp, max_splits)!r}"
        )
    eff_rows = max(1, rows)
    eff_cols = max(1, cols)
    eff_k = max(1, k)
    eff_batch = max(1, batch)
    num_mps = max(1, num_multiprocessors)
    k_ref = schedule.k_ref

    best: tuple[TileT, int] | None = None
    best_rat: tuple[int, int] | None = None
    best_tie: tuple[int, int, int] | None = None
    for entry, cost_scaled in zip(schedule.tiles, schedule._scaled_costs, strict=True):
        cfg = entry.config
        if predicate is not None and not predicate(cfg):
            continue
        base_ctas = (
            eff_batch
            * ((eff_rows + cfg.block_m - 1) // cfg.block_m)
            * ((eff_cols + cfg.block_n - 1) // cfg.block_n)
        )
        tile_max_splits = max_splits if isinstance(max_splits, int) else max_splits(cfg)
        if tile_max_splits <= 0:
            raise ValueError(f"max_splits must be positive for {cfg!r}, got {tile_max_splits!r}")
        if cfg.block_k > 0:
            total_k_tiles = (eff_k + cfg.block_k - 1) // cfg.block_k
            tile_limit = min(tile_max_splits, total_k_tiles)
            ref_k_tiles = (k_ref + cfg.block_k - 1) // cfg.block_k if k_ref is not None else 1
        else:
            total_k_tiles = eff_k if k_ref is not None else 1
            tile_limit = 1
            ref_k_tiles = k_ref if k_ref is not None else 1
        if k_ref is not None:
            split_k, time_num, time_den = _best_calibrated_split_k(
                entry,
                base_ctas=base_ctas,
                total_k_tiles=total_k_tiles,
                ref_k_tiles=ref_k_tiles,
                limit=tile_limit,
                num_mps=num_mps,
                cost_scaled=cost_scaled,
                split_fixed_scaled=schedule._scaled_split_fixed,
                pow2=pow2,
            )
        else:
            tile_target_waves = (
                max(1, target_warps_per_mp // max(1, cfg.num_warps))
                if target_warps_per_mp > 0
                else 1
            )
            split_k, time_num = _best_split_k(
                base_ctas=base_ctas,
                total_k_tiles=total_k_tiles,
                limit=tile_limit,
                num_mps=num_mps,
                target_waves=tile_target_waves,
                cost_scaled=cost_scaled,
                pow2=pow2,
                cta_scaled=entry._scaled_cta_cost,
            )
            time_den = total_k_tiles
        tie = (split_k, cost_scaled, -(cfg.block_m * cfg.block_n))
        if best_rat is None or best_tie is None:
            is_better = True
        else:
            lhs = time_num * best_rat[1]
            rhs = best_rat[0] * time_den
            is_better = lhs < rhs or (lhs == rhs and tie < best_tie)
        if is_better:
            best = (cfg, split_k)
            best_rat = (time_num, time_den)
            best_tie = tie
    if best is None:
        raise ValueError("No eligible tile found in WaveSchedule")
    return best


__all__ = [
    "analytical_wave_cost",
    "clamp_pow2_block_size",
    "plan_split_k",
    "select_splitk_tile",
    "select_tile",
]
