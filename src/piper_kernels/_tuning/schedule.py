"""Universal runtime wave-occupancy tile and 1-D block scheduling planners."""

from __future__ import annotations

from collections.abc import Callable

from .configs import (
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


def select_paired_tiles[TileT: (TileConfig, WarpTileConfig)](
    schedule: WaveSchedule[TileT],
    *,
    m_tiles_for_bm: Callable[[int], int],
    up_shape: tuple[int, int],
    down_shape: tuple[int, int],
    num_multiprocessors: int,
    up_eligible: bool = True,
    down_eligible: bool = True,
    shared_tile: bool = False,
    fallback_block_m: int = 16,
) -> tuple[int, TileT | None, TileT | None]:
    """Select K-weighted paired ``(up, down)`` tiles sharing ``block_m`` by 2-term wave cost.

    ``up_shape`` and ``down_shape`` are ``(out_cols, reduction_k)`` pairs. Weighting each
    projection body by its exact integer reduction depth ``k`` ensures asymmetric SwiGLU MoE
    shapes (``H -> 2*I -> H``) are scored proportionally to actual work while keeping
    ``torch.compile(fullgraph=True, dynamic=True)`` free of ``SymFloat`` restarts.
    """
    if not schedule.tiles or not (up_eligible or down_eligible):
        return fallback_block_m, None, None

    wave_slots = max(1, num_multiprocessors)
    eff_up_cols, eff_up_k = max(1, up_shape[0]), max(1, up_shape[1])
    eff_dn_cols, eff_dn_k = max(1, down_shape[0]), max(1, down_shape[1])

    def _proj_body(entry: WaveTile[TileT], cost_scaled: int, *, m_tiles: int, out_cols: int) -> int:
        ctas = max(1, m_tiles) * ((out_cols + entry.config.block_n - 1) // entry.config.block_n)
        waves = (ctas + wave_slots - 1) // wave_slots
        return _wave_body_scaled(waves, cost_scaled, entry._scaled_cta_cost)

    if shared_tile and up_eligible and down_eligible:
        best_shared: tuple[tuple[int, int, int], TileT] | None = None
        for entry, cost_scaled in zip(schedule.tiles, schedule._scaled_costs, strict=True):
            cfg = entry.config
            m_tiles = m_tiles_for_bm(cfg.block_m)
            u_body = _proj_body(entry, cost_scaled, m_tiles=m_tiles, out_cols=eff_up_cols)
            d_body = _proj_body(entry, cost_scaled, m_tiles=m_tiles, out_cols=eff_dn_cols)
            key = (u_body * eff_up_k + d_body * eff_dn_k, cost_scaled, -(cfg.block_m * cfg.block_n))
            if best_shared is None or key < best_shared[0]:
                best_shared = (key, cfg)
        assert best_shared is not None
        return best_shared[1].block_m, best_shared[1], best_shared[1]

    def _best_for_bm(bm: int, out_cols: int) -> tuple[tuple[int, int, int], TileT] | None:
        m_tiles = m_tiles_for_bm(bm)
        best: tuple[tuple[int, int, int], TileT] | None = None
        for entry, cost_scaled in zip(schedule.tiles, schedule._scaled_costs, strict=True):
            cfg = entry.config
            if cfg.block_m != bm:
                continue
            body = _proj_body(entry, cost_scaled, m_tiles=m_tiles, out_cols=out_cols)
            key = (body, cost_scaled, -(cfg.block_m * cfg.block_n))
            if best is None or key < best[0]:
                best = (key, cfg)
        return best

    if up_eligible and down_eligible:
        best_pair: tuple[tuple[int, int, int], int, TileT, TileT] | None = None
        for bm in dict.fromkeys(e.config.block_m for e in schedule.tiles):
            up_pick = _best_for_bm(bm, eff_up_cols)
            dn_pick = _best_for_bm(bm, eff_dn_cols)
            if up_pick is None or dn_pick is None:
                continue
            u_key, u_cfg = up_pick
            d_key, d_cfg = dn_pick
            pair_key = (
                u_key[0] * eff_up_k + d_key[0] * eff_dn_k,
                u_key[1] * eff_up_k + d_key[1] * eff_dn_k,
                u_key[2] + d_key[2],
            )
            if best_pair is None or pair_key < best_pair[0]:
                best_pair = (pair_key, bm, u_cfg, d_cfg)
        if best_pair is None:
            return fallback_block_m, None, None
        return best_pair[1], best_pair[2], best_pair[3]

    bm = fallback_block_m
    up_cfg = None if (not up_eligible or (u := _best_for_bm(bm, eff_up_cols)) is None) else u[1]
    dn_cfg = None if (not down_eligible or (d := _best_for_bm(bm, eff_dn_cols)) is None) else d[1]
    return bm, up_cfg, dn_cfg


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


def row_reduction_num_warps(block_elems: int, *, dual_read: bool = False) -> int:
    """Return concrete warp count ``2..16`` for a single-pass row-reduction kernel.

    Maps ``block_elems`` in ``<=256 -> 2``, ``<=1024 -> 4``, ``<=4096 -> 8``, ``>4096 -> 16``
    (halving the 16-warp threshold to ``>2048`` when ``dual_read=True`` holds two live row
    vectors in registers).
    """
    if block_elems <= 256:
        return 2
    if block_elems <= 1024:
        return 4
    if block_elems <= (2048 if dual_read else 4096):
        return 8
    return 16


def _split_k_candidates(limit: int, total_k_tiles: int, *, pow2: bool) -> list[int]:
    if pow2:
        out: list[int] = []
        s = 1
        while s <= limit:
            out.append(s)
            s <<= 1
        return out
    if limit <= 32:
        return list(range(1, limit + 1))
    if total_k_tiles <= 1:
        return [1]
    # Every optimal split_k minimizes s within its ceil(total_k_tiles / s) quotient bucket.
    # Enumerate s <= root directly, then emit depth-1 bucket starts (T - 1) // q + 1 for
    # remaining quotients q (no recurrence on s, avoiding SymPy expression blowup in Dynamo).
    root = 32
    while root < limit and root * root < total_k_tiles:
        root <<= 1
    root = min(root, limit)
    out = list(range(1, root + 1))
    if root >= limit:
        return out
    q_hi = (total_k_tiles - 1) // (root + 1) + 1
    q_lo = max(1, (total_k_tiles - 1) // limit + 1)
    prev = root
    for q in range(q_hi, q_lo - 1, -1):
        s = (total_k_tiles - 1) // q + 1
        if s > limit:
            break
        if s > prev:
            out.append(s)
            prev = s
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
    extra_waves = max(0, sm_waves - target_waves)
    split_overhead = 0 if split_k == 1 else (_SPLIT_K_OVERHEAD_SCALED * extra_waves + 1)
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
    for s in _split_k_candidates(limit, total_k_tiles, pow2=pow2):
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
        else _split_k_candidates(limit, total_k_tiles, pow2=pow2)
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
    """Choose wave-capped Split-K / Split-KV factor minimizing K-tiles/CTA within ``target_waves``.

    Accepts a ``TileConfig``/``WarpTileConfig`` or a ``(block_m, block_n, block_k)`` tuple and
    picks the smallest ``s`` in ``1..limit`` minimizing ``ceil(total_k_tiles / s)`` without
    spilling past the ``num_multiprocessors * target_waves`` CTA budget.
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
    num_mps = max(1, num_multiprocessors)
    base_ctas = batch * ((rows + block_m - 1) // block_m) * ((cols + block_n - 1) // block_n)
    max_for_wave = (num_mps * target_waves) // base_ctas
    limit = min(max_splits, total_k_tiles, k // min_k_per_split, max_for_wave)
    if limit <= 1:
        return 1
    if not pow2:
        k_tiles_per_cta = (total_k_tiles + limit - 1) // limit
        return (total_k_tiles + k_tiles_per_cta - 1) // k_tiles_per_cta
    best_p = 1
    while (best_p << 1) <= limit:
        best_p <<= 1
    return best_p


def _splitk_tile_geometry(
    tile: TileConfig | WarpTileConfig,
    *,
    eff_rows: int,
    eff_cols: int,
    eff_k: int,
    eff_batch: int,
    k_ref: int | None,
) -> tuple[int, int, int]:
    """Return ``(base_ctas, total_k_tiles, ref_k_tiles)`` shared by Split-K planners."""
    base_ctas = (
        eff_batch
        * ((eff_rows + tile.block_m - 1) // tile.block_m)
        * ((eff_cols + tile.block_n - 1) // tile.block_n)
    )
    if tile.block_k > 0:
        total_k_tiles = (eff_k + tile.block_k - 1) // tile.block_k
        ref_k_tiles = (k_ref + tile.block_k - 1) // tile.block_k if k_ref is not None else 1
    else:
        total_k_tiles = eff_k if k_ref is not None else 1
        ref_k_tiles = k_ref if k_ref is not None else 1
    return base_ctas, total_k_tiles, ref_k_tiles


def splitk_tile_cost[TileT: (TileConfig, WarpTileConfig)](
    schedule: WaveSchedule[TileT],
    tile: TileT,
    *,
    rows: int,
    cols: int,
    k: int,
    split_k: int,
    num_multiprocessors: int,
    batch: int = 1,
    target_warps_per_mp: int = 0,
    uncalibrated_k_ref: int | None = None,
) -> tuple[int, int]:
    """Return exact integer rational ``(num, den)`` Split-K cost for one ``(tile, split_k)``.

    Matches :func:`select_splitk_tile`'s 2-term calibrated roofline when ``schedule.k_ref`` is
    set, or its legacy 1-term model otherwise. Pass ``uncalibrated_k_ref`` to normalize
    uncalibrated costs against a fixed reference reduction depth (enabling cross-``k`` or
    auxiliary-kernel cost comparisons).
    """
    if (
        split_k <= 0
        or target_warps_per_mp < 0
        or (uncalibrated_k_ref is not None and uncalibrated_k_ref <= 0)
    ):
        raise ValueError(
            "split_k and uncalibrated_k_ref must be positive and target_warps_per_mp non-negative, "
            f"got {(split_k, target_warps_per_mp, uncalibrated_k_ref)!r}"
        )
    matched_entry: WaveTile[TileT] | None = None
    matched_cost = 0
    for entry, cost_scaled in zip(schedule.tiles, schedule._scaled_costs, strict=True):
        if entry.config == tile:
            matched_entry = entry
            matched_cost = cost_scaled
            break
    if matched_entry is None:
        raise ValueError(f"Tile {tile!r} not found in WaveSchedule")

    k_ref = schedule.k_ref
    if split_k > 1 and (
        tile.block_k <= 0
        or (
            k_ref is not None
            and (schedule._scaled_split_fixed is None or matched_entry._scaled_split_slope is None)
        )
    ):
        raise ValueError(f"split_k={split_k} is not supported for non-splittable tile {tile!r}")

    eff_k_ref = k_ref if k_ref is not None else uncalibrated_k_ref
    base_ctas, total_k_tiles, ref_k_tiles = _splitk_tile_geometry(
        tile,
        eff_rows=max(1, rows),
        eff_cols=max(1, cols),
        eff_k=max(1, k),
        eff_batch=max(1, batch),
        k_ref=eff_k_ref,
    )
    num_mps = max(1, num_multiprocessors)
    if k_ref is not None:
        sf_scaled = 0 if schedule._scaled_split_fixed is None else schedule._scaled_split_fixed
        return _calibrated_splitk_cost_rat(
            matched_entry,
            base_ctas=base_ctas,
            total_k_tiles=total_k_tiles,
            ref_k_tiles=ref_k_tiles,
            split_k=split_k,
            num_mps=num_mps,
            cost_scaled=matched_cost,
            split_fixed_scaled=sf_scaled,
        )
    tile_target_waves = (
        max(1, target_warps_per_mp // max(1, tile.num_warps)) if target_warps_per_mp > 0 else 1
    )
    num = _splitk_wave_cost_num(
        base_ctas=base_ctas,
        total_k_tiles=total_k_tiles,
        split_k=split_k,
        num_mps=num_mps,
        target_waves=tile_target_waves,
        cost_scaled=matched_cost,
        cta_scaled=matched_entry._scaled_cta_cost,
    )
    return num, total_k_tiles if uncalibrated_k_ref is None else ref_k_tiles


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
        tile_max_splits = max_splits if isinstance(max_splits, int) else max_splits(cfg)
        if tile_max_splits <= 0:
            raise ValueError(f"max_splits must be positive for {cfg!r}, got {tile_max_splits!r}")
        base_ctas, total_k_tiles, ref_k_tiles = _splitk_tile_geometry(
            cfg,
            eff_rows=eff_rows,
            eff_cols=eff_cols,
            eff_k=eff_k,
            eff_batch=eff_batch,
            k_ref=k_ref,
        )
        tile_limit = min(tile_max_splits, total_k_tiles) if cfg.block_k > 0 else 1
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
    "row_reduction_num_warps",
    "select_paired_tiles",
    "select_splitk_tile",
    "select_tile",
    "splitk_tile_cost",
]
