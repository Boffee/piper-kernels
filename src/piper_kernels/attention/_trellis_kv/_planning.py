"""Shared Triton-free pure integer geometry and V2 wave planning for Trellis KV attention."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from piper_kernels._tuning import (
    BlockConfig,
    DispatchThreshold,
    TileConfig,
    WaveSchedule,
    WaveTile,
    plan_split_k,
    select_splitk_tile,
)

from .contracts import (
    EMPTY_KWARGS,
    FUSED_TAIL_MAX_SEQ_Q,
    SPARSE_UNION_HASH_MAX_RATIO,
    SPARSE_UNION_SHARED_MIN_ROWS,
    SPLIT_K_WORKSPACE_BYTES,
    AttentionInputs,
    AttentionPlan,
    FrozenPassPlan,
    HashUnionPlan,
)

if TYPE_CHECKING:
    import torch

# Fixed-point scale matching WaveSchedule._scaled_costs (1_000_000 = 1.0 wave).
_COST_SCALE = 1_000_000
_DECODE_M0_BM = 16
_MIN_MODE1_BM = 64
_UNION_MAX_GROUP_Q_HASH = 32
_UNION_MAX_GROUP_Q_BITONIC = 16
_BITONIC_MIN_BLOCK_TOKENS = 2
# Physical KV-token-equivalent cost (referenced to D=128, 8192-token wave = 1.0) of the
# separate sparse-union builder kernel (NOT split-K'd) + optional fallback_m0 launch:
# hash union inserts (group_q * max_blocks) entries via SMEM CAS; bitonic sort is ~3x heavier.
_BUILDER_REF_TOKENS = 8192
_HASH_UNION_ENTRY_DIV = 12
_BITONIC_UNION_ENTRY_DIV = 4
_UNION_LAUNCH_FIXED_TOKENS = 256
_FALLBACK_LAUNCH_FIXED_TOKENS = 128
# Matches piper_kernels._tuning.schedule._SPLIT_K_OVERHEAD_SCALED (0.002 * WAVE_COST_SCALE).
_UNCALIB_SPLIT_OVERHEAD_SCALED = 2_000
_TAIL_MAX_SPLITS = 16
_MIN_REDUCE_BLOCK_S = 4


def cdiv(a: int, b: int) -> int:
    """Return integer ceiling division ``ceil(a / b)`` without importing Triton."""
    return (a + b - 1) // b


def _next_power_of_2(n: int) -> int:
    return 1 << (n - 1).bit_length() if n > 1 else 1


def resolve_reduce_config(
    cfg: BlockConfig,
    *,
    has_frozen: bool,
    split_k: int,
    min_warps: int = 1,
) -> tuple[int, int]:
    """Derive ``(block_s, num_warps)`` monotonically from a single ceiling ``BlockConfig``."""
    eff_sk = split_k if has_frozen else 1
    block_s = min(cfg.block_size, _next_power_of_2(max(_MIN_REDUCE_BLOCK_S, eff_sk)))
    warps = max(min_warps, min(cfg.num_warps, max(1, block_s // _MIN_REDUCE_BLOCK_S)))
    return block_s, warps


@dataclass(frozen=True, slots=True)
class BaseGeometry:
    """Pre-tuning shape geometry derived purely from ``AttentionInputs``."""

    gqa: int
    pack_gqa_tail: bool
    h_eff_tail: int
    m_real_tail: int
    blks_per_page: int
    max_valid_blk: int
    wants_union: bool
    use_per_query_frozen: bool
    pack_gqa_frozen: bool
    h_eff_frozen: int
    total_tokens: int
    total_rows: int


@dataclass(frozen=True, slots=True)
class FrozenGeometry:
    """Frozen-stage padding, sparse-union capacity, bitonic warps, and Split-KV geometry."""

    use_sparse_union: bool
    frozen_group_q: int
    n_union_groups: int
    u_cap: int
    use_hash_union: bool
    needs_fallback: bool
    bitonic_union_pad: int
    bitonic_union_warps: int
    m_pad: int
    m_out: int
    m_pad_per_q: int
    m_out_per_q: int
    m_blocks: int


@dataclass(frozen=True, slots=True)
class PreparedStages:
    """Shared geometry and V2 schedule selections prepared before vendor launch assembly."""

    base: BaseGeometry
    frozen: FrozenGeometry
    frozen_cfg: TileConfig | None
    fallback_cfg: TileConfig | None
    eff_split_k: int
    tail_cfg: TileConfig
    use_fused_small_tail: bool
    m_pad_tail: int
    m_blocks_tail: int
    tail_split_k: int


def compute_base_geometry(inp: AttentionInputs) -> BaseGeometry:
    """Compute vendor-neutral pre-tuning geometry from ``AttentionInputs``."""
    gqa = inp.q_heads // inp.kv_heads
    # PACK_GQA packs (q, gqa) into one M-tile when seq_q < 64 so low-M kernels fill tensor cores.
    pack_gqa_tail = inp.seq_q < _MIN_MODE1_BM
    h_eff_tail = inp.kv_heads if pack_gqa_tail else inp.q_heads
    m_real_tail = (gqa * inp.seq_q) if pack_gqa_tail else inp.seq_q
    blks_per_page = inp.page_tokens // inp.block_tokens
    max_valid_blk = inp.max_pages * blks_per_page
    wants_union = (
        inp.has_frozen
        and 0 < max_valid_blk < (1 << 27)
        and (max_valid_blk * inp.block_tokens) <= (1 << 29)
        and (inp.sparse_per_query or (inp.has_sparse_window and inp.seq_q > 1))
    )
    use_per_query_frozen = inp.is_sparse and (
        inp.sparse_per_query or (inp.has_sparse_window and inp.seq_q > 1)
    )
    pack_gqa_frozen = True if use_per_query_frozen else pack_gqa_tail
    h_eff_frozen = inp.kv_heads if use_per_query_frozen else h_eff_tail
    total_tokens = inp.batch * inp.seq_q
    return BaseGeometry(
        gqa=gqa,
        pack_gqa_tail=pack_gqa_tail,
        h_eff_tail=h_eff_tail,
        m_real_tail=m_real_tail,
        blks_per_page=blks_per_page,
        max_valid_blk=max_valid_blk,
        wants_union=wants_union,
        use_per_query_frozen=use_per_query_frozen,
        pack_gqa_frozen=pack_gqa_frozen,
        h_eff_frozen=h_eff_frozen,
        total_tokens=total_tokens,
        total_rows=total_tokens * inp.q_heads,
    )


def _empty_frozen_geometry(inp: AttentionInputs) -> FrozenGeometry:
    return FrozenGeometry(
        use_sparse_union=False,
        frozen_group_q=1,
        n_union_groups=1,
        u_cap=inp.max_blocks,
        use_hash_union=False,
        needs_fallback=False,
        bitonic_union_pad=32,
        bitonic_union_warps=4,
        m_pad=1,
        m_out=1,
        m_pad_per_q=1,
        m_out_per_q=1,
        m_blocks=0,
    )


def _find_fallback_m0(schedule: WaveSchedule[TileConfig], *, gqa: int) -> TileConfig | None:
    """Return the lowest-cost MODE 0 (``block_m == 16``) fallback tile, or ``None``."""
    if gqa > _DECODE_M0_BM:
        return None
    m0_tiles = [e for e in schedule.tiles if e.config.block_m == _DECODE_M0_BM]
    if not m0_tiles:
        return None
    return min(
        m0_tiles,
        key=lambda e: (1.0 if e.wave_cost is None else e.wave_cost, e.config.block_k),
    ).config


def _raw_union_est_blocks(max_blocks: int, group_q: int) -> int:
    """Estimate active per-query union block count before ``u_cap`` clamping.

    Consecutive sliding-window / top-K queries overlap heavily (~1/64 growth per extra query
    in the group, i.e. ~1.12x at ``group_q=8`` and ~1.48x at ``group_q=32``).
    """
    return max(max_blocks, max_blocks + (max_blocks * max(0, group_q - 1)) // 64)


def _estimate_frozen_k_tokens(
    inp: AttentionInputs,
    *,
    use_sparse_union: bool,
    frozen_group_q: int,
    u_cap: int,
) -> int:
    """Estimate active frozen KV tokens for Split-KV and sparse-union tile planning."""
    if inp.is_sparse:
        if use_sparse_union and inp.sparse_per_query:
            est_blks = min(u_cap, _raw_union_est_blocks(inp.max_blocks, frozen_group_q))
        else:
            est_blks = inp.max_blocks
        return max(1, est_blks) * inp.block_tokens
    hint_pages = inp.max_pages
    if inp.frozen_left >= 0:
        hint_pages = min(hint_pages, cdiv(inp.seq_q + inp.frozen_left, inp.page_tokens))
    return max(1, hint_pages) * inp.page_tokens


def _resolve_union_caps(
    inp: AttentionInputs,
    union: tuple[int, int, int, bool],
    *,
    hash_max_dups: int,
) -> tuple[int, bool, bool]:
    """Return ``(u_cap, use_hash_union, needs_fallback)`` for one sparse-union candidate."""
    group_q, _ubm, max_ratio, wants_hash = union
    u_cap = min(group_q * inp.max_blocks, max_ratio * inp.max_blocks)
    use_hash = bool(wants_hash and hash_max_dups > 0)
    needs_fb = inp.sparse_per_query and (
        (u_cap < (group_q * inp.max_blocks)) or (use_hash and inp.max_blocks > hash_max_dups)
    )
    return u_cap, use_hash, needs_fb


def _m_out_for_tile(
    inp: AttentionInputs,
    base: BaseGeometry,
    *,
    bm: int,
    union: tuple[int, int, int, bool] | None,
    hash_max_dups: int,
) -> int:
    """Compute exact output rows per ``(B, H_eff)`` for workspace Split-K bounding."""
    if union is not None:
        group_q = union[0]
        _, _, needs_fb = _resolve_union_caps(inp, union, hash_max_dups=hash_max_dups)
        return cdiv(inp.seq_q, group_q) * bm + (_DECODE_M0_BM if needs_fb else 0)
    use_compact = bm == _DECODE_M0_BM
    if base.use_per_query_frozen:
        m_pad_per_q = cdiv(base.gqa, bm) * bm
        return inp.seq_q * (base.gqa if use_compact else m_pad_per_q)
    m_real = base.m_real_tail
    return m_real if use_compact else cdiv(m_real, bm) * bm


def _select_from_schedule(
    schedule: WaveSchedule[TileConfig],
    *,
    rows: int,
    cols: int,
    k_tokens: int,
    grid_batch: int,
    num_mps: int,
    max_splits: int | Callable[[TileConfig], int],
    target_warps_per_mp: int,
    uncalibrated_prefill_min_k_per_split: int = 1,
    predicate: Callable[[TileConfig], bool] | None = None,
) -> tuple[TileConfig, int]:
    """Select ``(tile, split_k)`` using 2-term calibrated costs or analytical roofline fallback."""
    if schedule.k_ref is not None:
        return select_splitk_tile(
            schedule,
            rows=rows,
            cols=cols,
            k=k_tokens,
            batch=grid_batch,
            num_multiprocessors=num_mps,
            max_splits=max_splits,
            predicate=predicate,
        )
    chosen, _ = select_splitk_tile(
        schedule,
        rows=rows,
        cols=cols,
        k=k_tokens,
        batch=grid_batch,
        num_multiprocessors=num_mps,
        target_warps_per_mp=0,
        max_splits=max_splits,
        predicate=predicate,
    )
    tile_limit = max_splits if isinstance(max_splits, int) else max_splits(chosen)
    target_waves = max(1, target_warps_per_mp // max(1, chosen.num_warps))
    min_k = (
        uncalibrated_prefill_min_k_per_split
        if chosen.variant == "prefill_m1" and uncalibrated_prefill_min_k_per_split > 1
        else 1
    )
    eff_sk = plan_split_k(
        chosen,
        rows=rows,
        cols=cols,
        k=k_tokens,
        batch=grid_batch,
        num_multiprocessors=num_mps,
        target_waves=target_waves,
        min_k_per_split=min_k,
        max_splits=tile_limit,
    )
    return chosen, eff_sk


def _entry_cost_rational(
    schedule: WaveSchedule[TileConfig],
    entry: WaveTile[TileConfig],
    cost_scaled: int,
    *,
    base_ctas: int,
    k_tokens: int,
    split_k: int,
    num_mps: int,
    target_warps_per_mp: int,
) -> tuple[int, int]:
    """Return exact integer rational ``(num, den)`` cost of running ``(entry, split_k)``."""
    cfg = entry.config
    total_k_tiles = max(1, cdiv(k_tokens, cfg.block_k))
    k_num = cdiv(total_k_tiles, split_k)
    sm_waves = cdiv(base_ctas * split_k, num_mps)
    cta_scaled = entry._scaled_cta_cost
    if schedule.k_ref is not None:
        work = sm_waves * cost_scaled
        body = work if cta_scaled is None else max(cta_scaled, work)
        ref_k_tiles = max(1, cdiv(schedule.k_ref, cfg.block_k))
        if split_k == 1:
            return body * k_num, ref_k_tiles
        sf_scaled = 0 if schedule._scaled_split_fixed is None else schedule._scaled_split_fixed
        ss_scaled = 0 if entry._scaled_split_slope is None else entry._scaled_split_slope
        return (
            body * k_num * num_mps
            + (sf_scaled * num_mps + ss_scaled * split_k * base_ctas) * ref_k_tiles,
            ref_k_tiles * num_mps,
        )
    # Uncalibrated fallback mirrors plan_split_k's Little's-Law model (eff_waves + split overhead).
    target_waves = max(1, target_warps_per_mp // max(1, cfg.num_warps))
    extra_waves = max(0, sm_waves - target_waves)
    split_overhead = 0 if split_k == 1 else (_UNCALIB_SPLIT_OVERHEAD_SCALED * extra_waves + 1)
    ref_k_tiles = max(1, cdiv(_BUILDER_REF_TOKENS, cfg.block_k))
    if cta_scaled is None:
        eff_waves = max(target_waves, sm_waves)
        return eff_waves * (k_num * cost_scaled + split_overhead * total_k_tiles), ref_k_tiles
    body = max(cta_scaled, sm_waves * cost_scaled)
    return body * k_num + sm_waves * split_overhead * total_k_tiles, ref_k_tiles


def _candidate_union_spec(
    *,
    bm: int,
    gqa: int,
    seq_q: int,
    max_blocks: int,
    per_query: bool,
    block_tokens: int,
    hash_max_ucap: int,
    bitonic_max_pad: int,
) -> tuple[int, int, int, bool] | None:
    """Return ``(group_q, block_m, max_ratio, use_hash)`` if hardware capacity permits ``bm``."""
    spec: tuple[int, int, int, bool] | None = None
    if bm < _MIN_MODE1_BM or gqa < 1 or seq_q < 1 or max_blocks < 1:
        return None
    if not per_query:
        if seq_q * gqa >= SPARSE_UNION_SHARED_MIN_ROWS and max_blocks <= bitonic_max_pad:
            group_q = min(_UNION_MAX_GROUP_Q_HASH, bm // gqa, seq_q)
            if group_q >= 2:
                spec = (group_q, bm, 1, False)
    elif max_blocks * 2 <= hash_max_ucap:
        group_q = min(_UNION_MAX_GROUP_Q_HASH, bm // gqa, seq_q)
        ratio = min(group_q, SPARSE_UNION_HASH_MAX_RATIO, hash_max_ucap // max_blocks)
        if group_q >= 2 and ratio >= 2:
            spec = (group_q, bm, ratio, True)
    elif (
        block_tokens >= _BITONIC_MIN_BLOCK_TOKENS
        and max_blocks * 2 <= bitonic_max_pad
        and bm == _MIN_MODE1_BM
    ):
        group_q = min(_UNION_MAX_GROUP_Q_BITONIC, bm // gqa, seq_q, bitonic_max_pad // max_blocks)
        ratio = min(group_q, 2)
        if group_q >= 2 and ratio >= 2:
            spec = (group_q, bm, ratio, False)
    return spec


def _add_union_builder_cost(
    attn_cost: tuple[int, int],
    *,
    u_batch: int,
    num_mps: int,
    entries: int,
    use_hash: bool,
    needs_fb: bool,
    k_ref: int | None,
    head_dim: int,
) -> tuple[int, int]:
    """Add separate non-split-K sparse-union builder (+ optional fallback) launch cost."""
    # Builder runs on u_batch CTAs (never split-K'd) over 32-bit block IDs (independent of D,
    # so its wave fraction scales inversely with head_dim).
    builder_waves = cdiv(u_batch, num_mps)
    entry_tok = entries // (_HASH_UNION_ENTRY_DIV if use_hash else _BITONIC_UNION_ENTRY_DIV)
    launch_tok = _UNION_LAUNCH_FIXED_TOKENS + (_FALLBACK_LAUNCH_FIXED_TOKENS if needs_fb else 0)
    b_num = builder_waves * (launch_tok + entry_tok) * _COST_SCALE
    b_den = (k_ref or _BUILDER_REF_TOKENS) * max(1, head_dim // 128)
    return attn_cost[0] * b_den + b_num * attn_cost[1], attn_cost[1] * b_den


def _select_frozen_with_optional_union(  # noqa: PLR0913
    inp: AttentionInputs,
    base: BaseGeometry,
    *,
    frozen_schedule: WaveSchedule[TileConfig],
    sparse_union: BlockConfig,
    hash_max_ucap: int,
    hash_max_dups: int,
    num_mps: int,
    decode_max_splits: int,
    prefill_max_splits: int,
    target_warps_per_mp: int,
    uncalibrated_prefill_min_k_per_split: int,
) -> tuple[tuple[int, int, int, bool] | None, TileConfig, int, TileConfig | None]:
    """Jointly pick sparse-union grouping (or non-union), frozen tile, split_k, and fallback."""
    entry_by_cfg = {
        e.config: (e, cost)
        for e, cost in zip(frozen_schedule.tiles, frozen_schedule._scaled_costs, strict=True)
    }

    def _max_splits_for(union: tuple[int, int, int, bool] | None) -> Callable[[TileConfig], int]:
        def _fn(cfg: TileConfig) -> int:
            m_out = _m_out_for_tile(
                inp, base, bm=cfg.block_m, union=union, hash_max_dups=hash_max_dups
            )
            bps = inp.batch * base.h_eff_frozen * m_out * inp.head_dim * 4
            mem_cap = max(1, SPLIT_K_WORKSPACE_BYTES // max(1, bps))
            cfg_cap = decode_max_splits if cfg.variant == "decode_m0" else prefill_max_splits
            return min(cfg_cap, mem_cap)

        return _fn

    # 1. Non-union baseline (always legal). When rows fit inside a single compact decode_m0 tile,
    # stay on decode_m0 (zero 4x-64x M-padding, compact m_out, and full PDL chain support).
    nu_rows = base.gqa if base.use_per_query_frozen else base.m_real_tail
    nu_batch = inp.batch * base.h_eff_frozen * (inp.seq_q if base.use_per_query_frozen else 1)
    nu_k = _estimate_frozen_k_tokens(
        inp, use_sparse_union=False, frozen_group_q=1, u_cap=inp.max_blocks
    )
    has_m0 = any(e.config.variant == "decode_m0" for e in frozen_schedule.tiles)
    nu_pred = (
        (lambda c: c.variant == "decode_m0") if (has_m0 and nu_rows <= _DECODE_M0_BM) else None
    )
    best_cfg, best_sk = _select_from_schedule(
        frozen_schedule,
        rows=nu_rows,
        cols=inp.head_dim,
        k_tokens=nu_k,
        grid_batch=nu_batch,
        num_mps=num_mps,
        max_splits=_max_splits_for(None),
        target_warps_per_mp=target_warps_per_mp,
        uncalibrated_prefill_min_k_per_split=uncalibrated_prefill_min_k_per_split,
        predicate=nu_pred,
    )
    if not base.wants_union:
        return None, best_cfg, best_sk, None

    nu_entry, nu_cost_scaled = entry_by_cfg[best_cfg]
    best_cost = _entry_cost_rational(
        frozen_schedule,
        nu_entry,
        nu_cost_scaled,
        base_ctas=nu_batch * cdiv(nu_rows, best_cfg.block_m),
        k_tokens=nu_k,
        split_k=best_sk,
        num_mps=num_mps,
        target_warps_per_mp=target_warps_per_mp,
    )
    best_union: tuple[int, int, int, bool] | None = None
    best_fb: TileConfig | None = None
    fallback_m0 = _find_fallback_m0(frozen_schedule, gqa=base.gqa)

    # 2. Compete every legal MODE 1 tile (block_m >= 64) in frozen_schedule via the same cost model.
    candidate_bms = sorted(
        {e.config.block_m for e in frozen_schedule.tiles if e.config.block_m >= _MIN_MODE1_BM}
    )
    for bm in candidate_bms:
        cand_union = _candidate_union_spec(
            bm=bm,
            gqa=base.gqa,
            seq_q=inp.seq_q,
            max_blocks=inp.max_blocks,
            per_query=inp.sparse_per_query,
            block_tokens=inp.block_tokens,
            hash_max_ucap=hash_max_ucap,
            bitonic_max_pad=sparse_union.block_size,
        )
        if cand_union is None:
            continue
        group_q = cand_union[0]
        # Avoid padding an oversized MODE 1 tile when a smaller legal tile fits the same group.
        if any(smaller < bm and group_q * base.gqa <= smaller for smaller in candidate_bms):
            continue
        u_cap, use_hash, needs_fb = _resolve_union_caps(
            inp, cand_union, hash_max_dups=hash_max_dups
        )
        if needs_fb and fallback_m0 is None:
            continue

        u_batch = inp.batch * base.h_eff_frozen * cdiv(inp.seq_q, group_q)
        u_k = _estimate_frozen_k_tokens(
            inp, use_sparse_union=True, frozen_group_q=group_q, u_cap=u_cap
        )
        u_cfg, u_sk = _select_from_schedule(
            frozen_schedule,
            rows=bm,
            cols=inp.head_dim,
            k_tokens=u_k,
            grid_batch=u_batch,
            num_mps=num_mps,
            max_splits=_max_splits_for(cand_union),
            target_warps_per_mp=target_warps_per_mp,
            uncalibrated_prefill_min_k_per_split=uncalibrated_prefill_min_k_per_split,
            predicate=lambda c, target_bm=bm: c.block_m == target_bm,
        )
        overflow_tok = (
            max(0, _raw_union_est_blocks(inp.max_blocks, group_q) - u_cap) * inp.block_tokens * 2
            if inp.sparse_per_query
            else 0
        )
        u_entry, u_cost_scaled = entry_by_cfg[u_cfg]
        u_cost = _add_union_builder_cost(
            _entry_cost_rational(
                frozen_schedule,
                u_entry,
                u_cost_scaled,
                base_ctas=u_batch,
                k_tokens=u_k + overflow_tok,
                split_k=u_sk,
                num_mps=num_mps,
                target_warps_per_mp=target_warps_per_mp,
            ),
            u_batch=u_batch,
            num_mps=num_mps,
            entries=(group_q * inp.max_blocks) if inp.sparse_per_query else inp.max_blocks,
            use_hash=use_hash or (not inp.sparse_per_query),
            needs_fb=needs_fb,
            k_ref=frozen_schedule.k_ref,
            head_dim=inp.head_dim,
        )
        if u_cost[0] * best_cost[1] < best_cost[0] * u_cost[1]:
            best_cost = u_cost
            best_union = cand_union
            best_cfg = u_cfg
            best_sk = u_sk
            best_fb = fallback_m0 if needs_fb else None

    return best_union, best_cfg, best_sk, best_fb


def compute_frozen_geometry(
    inp: AttentionInputs,
    base: BaseGeometry,
    *,
    union: tuple[int, int, int, bool] | None,
    frozen_bm: int,
    hash_max_dups: int,
    sparse_union_max_warps: int,
) -> FrozenGeometry:
    """Compute frozen-stage M-padding, sparse-union capacity, fallback, and tile counts."""
    use_sparse_union = union is not None
    use_compact_m_out = (frozen_bm == _DECODE_M0_BM) and (not use_sparse_union)

    frozen_group_q = 1
    n_union_groups = 1
    u_cap = inp.max_blocks
    use_hash_union = False
    needs_fallback = False
    bitonic_union_pad = 32
    bitonic_union_warps = 4

    if union is not None:
        frozen_group_q = union[0]
        if frozen_bm < _MIN_MODE1_BM or frozen_group_q * base.gqa > frozen_bm:
            raise ValueError(
                f"Sparse-union group ({frozen_group_q} * gqa={base.gqa}) "
                f"exceeds frozen MODE 1 tile block_m={frozen_bm}"
            )
        n_union_groups = cdiv(inp.seq_q, frozen_group_q)
        u_cap, use_hash_union, needs_fallback = _resolve_union_caps(
            inp, union, hash_max_dups=hash_max_dups
        )
        if not use_hash_union:
            raw_items = (
                (frozen_group_q * inp.max_blocks) if inp.sparse_per_query else inp.max_blocks
            )
            bitonic_union_pad = max(32, _next_power_of_2(raw_items))
            bitonic_union_warps = min(sparse_union_max_warps, max(4, bitonic_union_pad // 256))
        m_pad_per_q = frozen_bm
        m_out_per_q = m_pad_per_q
        m_blocks = n_union_groups
        # Trailing 16 guard rows keep MODE 0 fallback's 16-row Q loads strictly in-bounds.
        m_pad = n_union_groups * frozen_bm + (_DECODE_M0_BM if needs_fallback else 0)
        m_out = m_pad
    elif base.use_per_query_frozen:
        m_blocks_per_q = cdiv(base.gqa, frozen_bm)
        m_pad_per_q = m_blocks_per_q * frozen_bm
        m_out_per_q = base.gqa if use_compact_m_out else m_pad_per_q
        m_blocks = inp.seq_q * m_blocks_per_q
        m_pad = inp.seq_q * m_pad_per_q
        m_out = inp.seq_q * m_out_per_q
    else:
        m_pad_per_q = 1
        m_out_per_q = 1
        m_pad = cdiv(base.m_real_tail, frozen_bm) * frozen_bm
        m_out = base.m_real_tail if use_compact_m_out else m_pad
        m_blocks = m_pad // frozen_bm

    return FrozenGeometry(
        use_sparse_union=use_sparse_union,
        frozen_group_q=frozen_group_q,
        n_union_groups=n_union_groups,
        u_cap=u_cap,
        use_hash_union=use_hash_union,
        needs_fallback=needs_fallback,
        bitonic_union_pad=bitonic_union_pad,
        bitonic_union_warps=bitonic_union_warps,
        m_pad=m_pad,
        m_out=m_out,
        m_pad_per_q=m_pad_per_q,
        m_out_per_q=m_out_per_q,
        m_blocks=m_blocks,
    )


def prepare_attention_stages(  # noqa: PLR0913 - unified 1-shot stage planner
    inp: AttentionInputs,
    *,
    frozen_schedule: WaveSchedule[TileConfig],
    tail_schedule: WaveSchedule[TileConfig],
    sparse_union: BlockConfig,
    fused_tail_max_cap: DispatchThreshold,
    hash_max_ucap: int,
    hash_max_dups: int,
    num_mps: int,
    decode_max_splits: int,
    prefill_max_splits: int,
    frozen_target_warps_per_mp: int,
    tail_target_warps_per_mp: int,
    uncalibrated_prefill_min_k_per_split: int = 1,
) -> PreparedStages:
    """Resolve shared sparse-union, frozen, fallback, and live-tail plans from V2 schedules."""
    base = compute_base_geometry(inp)
    eff_mps = max(1, num_mps)

    frozen_cfg: TileConfig | None = None
    fallback_cfg: TileConfig | None = None
    eff_split_k = 1
    if inp.has_frozen:
        union, frozen_cfg, eff_split_k, fallback_cfg = _select_frozen_with_optional_union(
            inp,
            base,
            frozen_schedule=frozen_schedule,
            sparse_union=sparse_union,
            hash_max_ucap=hash_max_ucap,
            hash_max_dups=hash_max_dups,
            num_mps=eff_mps,
            decode_max_splits=decode_max_splits,
            prefill_max_splits=prefill_max_splits,
            target_warps_per_mp=frozen_target_warps_per_mp,
            uncalibrated_prefill_min_k_per_split=uncalibrated_prefill_min_k_per_split,
        )
        fg = compute_frozen_geometry(
            inp,
            base,
            union=union,
            frozen_bm=frozen_cfg.block_m,
            hash_max_dups=hash_max_dups,
            sparse_union_max_warps=sparse_union.num_warps,
        )
    else:
        fg = _empty_frozen_geometry(inp)

    use_fused_small_tail = (
        inp.has_tail
        and (inp.seq_q <= FUSED_TAIL_MAX_SEQ_Q)
        and (inp.tail_cap <= fused_tail_max_cap.limit)
    )
    if inp.has_tail and not use_fused_small_tail:
        tail_cfg, tail_split_k = _select_from_schedule(
            tail_schedule,
            rows=base.m_real_tail,
            cols=inp.head_dim,
            k_tokens=inp.tail_cap,
            grid_batch=inp.batch * base.h_eff_tail,
            num_mps=eff_mps,
            max_splits=_TAIL_MAX_SPLITS,
            target_warps_per_mp=tail_target_warps_per_mp,
        )
        m_pad_tail = cdiv(base.m_real_tail, tail_cfg.block_m) * tail_cfg.block_m
        m_blocks_tail = m_pad_tail // tail_cfg.block_m
    else:
        tail_cfg = tail_schedule.tiles[0].config
        m_pad_tail, m_blocks_tail, tail_split_k = 1, 0, 1

    return PreparedStages(
        base=base,
        frozen=fg,
        frozen_cfg=frozen_cfg,
        fallback_cfg=fallback_cfg,
        eff_split_k=eff_split_k,
        tail_cfg=tail_cfg,
        use_fused_small_tail=use_fused_small_tail,
        m_pad_tail=m_pad_tail,
        m_blocks_tail=m_blocks_tail,
        tail_split_k=tail_split_k,
    )


def build_attention_plan(  # noqa: PLR0913 - final plan assembly
    prep: PreparedStages,
    *,
    accel_backend: Literal["cuda", "hip"],
    frozen_pass: FrozenPassPlan | None,
    fallback_pass: FrozenPassPlan | None,
    hash_union: HashUnionPlan | None,
    reduce_block_s: int,
    reduce_num_warps: int,
    use_last_cta_quant: bool = False,
    pdl_epilogue_max_tokens: int = 0,
    prep_kwargs: Mapping[str, object] = EMPTY_KWARGS,
    tail_kwargs: Mapping[str, object] = EMPTY_KWARGS,
    reduce_kwargs: Mapping[str, object] = EMPTY_KWARGS,
    run_pre_reduce: (
        Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor, int]] | None
    ) = None,
) -> AttentionPlan:
    """Assemble a flat 1-shot ``AttentionPlan`` from prepared stages and vendor choices."""
    base = prep.base
    fg = prep.frozen
    tail = prep.tail_cfg
    return AttentionPlan(
        accel_backend=accel_backend,
        gqa=base.gqa,
        total_tokens=base.total_tokens,
        total_rows=base.total_rows,
        blks_per_page=base.blks_per_page,
        max_valid_blk=base.max_valid_blk,
        pack_gqa_tail=base.pack_gqa_tail,
        h_eff_tail=base.h_eff_tail,
        use_per_query_frozen=base.use_per_query_frozen,
        pack_gqa_frozen=base.pack_gqa_frozen,
        h_eff_frozen=base.h_eff_frozen,
        use_sparse_union=fg.use_sparse_union,
        frozen_group_q=fg.frozen_group_q,
        n_union_groups=fg.n_union_groups,
        u_cap=fg.u_cap,
        m_pad=fg.m_pad,
        m_out=fg.m_out,
        m_pad_per_q=fg.m_pad_per_q,
        m_out_per_q=fg.m_out_per_q,
        m_blocks=fg.m_blocks,
        eff_split_k=prep.eff_split_k,
        frozen_pass=frozen_pass,
        fallback_pass=fallback_pass,
        hash_union=hash_union,
        bitonic_union_pad=fg.bitonic_union_pad,
        bitonic_union_warps=fg.bitonic_union_warps,
        use_fused_small_tail=prep.use_fused_small_tail,
        tail_block_m=tail.block_m,
        tail_block_n=tail.block_k,
        tail_num_warps=tail.num_warps,
        tail_num_stages=tail.num_stages,
        m_pad_tail=prep.m_pad_tail,
        m_blocks_tail=prep.m_blocks_tail,
        tail_split_k=prep.tail_split_k,
        reduce_block_s=reduce_block_s,
        reduce_num_warps=reduce_num_warps,
        use_last_cta_quant=use_last_cta_quant,
        pdl_epilogue_max_tokens=pdl_epilogue_max_tokens,
        prep_kwargs=prep_kwargs,
        tail_kwargs=tail_kwargs,
        reduce_kwargs=reduce_kwargs,
        run_pre_reduce=run_pre_reduce,
    )


__all__ = [
    "BaseGeometry",
    "FrozenGeometry",
    "PreparedStages",
    "build_attention_plan",
    "cdiv",
    "compute_base_geometry",
    "compute_frozen_geometry",
    "prepare_attention_stages",
    "resolve_reduce_config",
]
