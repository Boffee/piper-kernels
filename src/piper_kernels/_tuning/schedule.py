"""Universal runtime wave-occupancy tile and 1-D block scheduling planners."""

from __future__ import annotations

import math
from collections.abc import Callable

from .configs import TileConfig, TileLike, WarpTileConfig, WaveSchedule


def analytical_wave_cost(tile: TileLike, min_area: int) -> float:
    """Return the deterministic roofline wave-cost prior ``sqrt(area / min_area)``."""
    if min_area <= 0:
        raise ValueError(f"min_area must be positive, got {min_area!r}")
    return math.sqrt((tile.block_m * tile.block_n) / min_area)


def select_tile[TileT: (TileConfig, WarpTileConfig)](
    schedule: WaveSchedule[TileT],
    *,
    rows: int,
    cols: int,
    num_multiprocessors: int,
    batch: int = 1,
    predicate: Callable[[TileT], bool] | None = None,
) -> TileT:
    """Select the tile minimizing ``ceil(ctas / num_multiprocessors) * cost``.

    When an unmeasured ``WaveTile`` omits ``wave_cost`` (``None``), its cost falls back to
    the deterministic analytical roofline prior ``sqrt((block_m * block_n) / min_area)``.
    """
    eff_rows = max(1, rows)
    eff_cols = max(1, cols)
    eff_batch = max(1, batch)
    wave_slots = max(1, num_multiprocessors)
    min_area: int | None = None

    best: TileT | None = None
    best_key: tuple[float, float, int] | None = None
    for entry in schedule.tiles:
        cfg = entry.config
        if predicate is not None and not predicate(cfg):
            continue
        ctas = (
            eff_batch
            * ((eff_rows + cfg.block_m - 1) // cfg.block_m)
            * ((eff_cols + cfg.block_n - 1) // cfg.block_n)
        )
        waves = (ctas + wave_slots - 1) // wave_slots
        if entry.wave_cost is not None:
            cost = float(entry.wave_cost)
        else:
            if min_area is None:
                min_area = min(e.config.block_m * e.config.block_n for e in schedule.tiles)
            cost = analytical_wave_cost(cfg, min_area)
        key = (waves * cost, cost, -(cfg.block_m * cfg.block_n))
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


__all__ = [
    "analytical_wave_cost",
    "clamp_pow2_block_size",
    "select_tile",
]
