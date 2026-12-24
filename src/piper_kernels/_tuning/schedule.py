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
    min_area = min((e.config.block_m * e.config.block_n for e in schedule.tiles), default=1)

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
        cost = (
            float(entry.wave_cost)
            if entry.wave_cost is not None
            else analytical_wave_cost(cfg, min_area)
        )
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


_SPLIT_K_WAVE_OVERHEAD = 0.002


def _split_k_candidates(limit: int, *, pow2: bool) -> list[int]:
    if not pow2:
        return list(range(1, limit + 1))
    out: list[int] = []
    s = 1
    while s <= limit:
        out.append(s)
        s <<= 1
    return out


def _splitk_wave_cost(
    *,
    base_ctas: int,
    total_k_tiles: int,
    split_k: int,
    num_mps: int,
    target_waves: int,
    wave_cost: float,
) -> float:
    """Return dimensionless wave-time cost for ``(base_ctas, total_k_tiles, split_k)``.

    Models both per-SM latency hiding (up to ``target_waves`` resident CTAs/SM) and SM-wave tail
    quantization on ``num_mps`` physical SMs/CUs, plus a ``block_k``-invariant per-split
    reduction/partials overhead in fractional 1-wave units.
    """
    sm_waves = (base_ctas * split_k + num_mps - 1) // num_mps
    eff_waves = max(target_waves, sm_waves)
    k_tiles_per_cta = (total_k_tiles + split_k - 1) // split_k
    k_frac = k_tiles_per_cta / total_k_tiles
    split_overhead = 0.0 if split_k == 1 else _SPLIT_K_WAVE_OVERHEAD * (split_k - 1)
    return eff_waves * (k_frac * wave_cost + split_overhead)


def _best_split_k(
    *,
    base_ctas: int,
    total_k_tiles: int,
    limit: int,
    num_mps: int,
    target_waves: int,
    wave_cost: float,
    pow2: bool,
) -> tuple[int, float]:
    if limit <= 1 or base_ctas >= num_mps * target_waves:
        return (
            1,
            _splitk_wave_cost(
                base_ctas=base_ctas,
                total_k_tiles=total_k_tiles,
                split_k=1,
                num_mps=num_mps,
                target_waves=target_waves,
                wave_cost=wave_cost,
            ),
        )
    best_s = 1
    best_cost = float("inf")
    for s in _split_k_candidates(limit, pow2=pow2):
        cost = _splitk_wave_cost(
            base_ctas=base_ctas,
            total_k_tiles=total_k_tiles,
            split_k=s,
            num_mps=num_mps,
            target_waves=target_waves,
            wave_cost=wave_cost,
        )
        if cost < best_cost:
            best_s = s
            best_cost = cost
    return best_s, best_cost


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

    Accepts a ``TileConfig``/``WarpTileConfig`` or ``(block_m, block_n, block_k)`` tuple.
    Returns ``1`` whenever ``base_ctas >= num_multiprocessors * target_waves`` (GPU already
    saturated and latency-hidden); otherwise minimizes the ``block_k``-invariant dimensionless
    wave-time objective ``eff_waves(s) * (ceil(K_tiles / s) / K_tiles + 0.002 * (s - 1))``.
    Breaks ties in favor of smaller ``s``.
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
        wave_cost=1.0,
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

    Uses the exact same dimensionless wave-time objective as :func:`plan_split_k` across every
    eligible tile in ``schedule``. When ``target_warps_per_mp > 0``, derives each tile's
    latency-hiding CTA target as ``max(1, target_warps_per_mp // tile.num_warps)`` so 8-warp
    tiles target half as many resident CTAs/CU as 4-warp tiles. ``max_splits`` may be a positive
    integer or a per-tile callable returning a positive Split-K cap (e.g. ``1`` for tiles that
    only run unsplit). Reduces identically to :func:`select_tile` when ``max_splits == 1`` and
    ``target_warps_per_mp == 0``.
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
    min_area = min((e.config.block_m * e.config.block_n for e in schedule.tiles), default=1)

    best: tuple[TileT, int] | None = None
    best_key: tuple[float, int, float, int] | None = None
    for entry in schedule.tiles:
        cfg = entry.config
        if predicate is not None and not predicate(cfg):
            continue
        eff_bk = cfg.block_k if cfg.block_k > 0 else eff_k
        total_k_tiles = (eff_k + eff_bk - 1) // eff_bk
        base_ctas = (
            eff_batch
            * ((eff_rows + cfg.block_m - 1) // cfg.block_m)
            * ((eff_cols + cfg.block_n - 1) // cfg.block_n)
        )
        tile_target_waves = (
            max(1, target_warps_per_mp // max(1, cfg.num_warps)) if target_warps_per_mp > 0 else 1
        )
        cost = (
            float(entry.wave_cost)
            if entry.wave_cost is not None
            else analytical_wave_cost(cfg, min_area)
        )
        tile_max_splits = max_splits if isinstance(max_splits, int) else max_splits(cfg)
        if tile_max_splits <= 0:
            raise ValueError(f"max_splits must be positive for {cfg!r}, got {tile_max_splits!r}")
        split_k, total_time = _best_split_k(
            base_ctas=base_ctas,
            total_k_tiles=total_k_tiles,
            limit=min(tile_max_splits, total_k_tiles),
            num_mps=num_mps,
            target_waves=tile_target_waves,
            wave_cost=cost,
            pow2=pow2,
        )
        key = (total_time, split_k, cost, -(cfg.block_m * cfg.block_n))
        if best_key is None or key < best_key:
            best = (cfg, split_k)
            best_key = key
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
