"""Shared Triton-free tiling, occupancy, and radix plan builders for ``sparse_indexer``."""

from __future__ import annotations

from dataclasses import dataclass

from piper_kernels._tuning import BlockConfig, TraitTable, clamp_pow2_block_size

from .contracts import (
    PARALLEL_HIST_MAX_TOP_K,
    SINGLE_TILE_MAX_K,
    SINGLE_TILE_TWO_HALF_MAX_K,
    SparseIndexerRadixInputs,
    SparseIndexerRadixPlan,
)

# Cap transient candidate workspace (cand_u + cand_ids = 8 bytes/entry) to 32 MiB across vendors.
CAND_WORKSPACE_MAX_BYTES = 32 * 1024 * 1024
# Parallel LDS-atomic radix uses 11-bit top histograms (2048 bins = 8 KiB SMEM/LDS) everywhere.
PARALLEL_HIST_BITS = 11
# Single-tile 4x8-bit radix register budget: 16 uint32 elements per lane (= 512 per warp32).
_SINGLE_TILE_ELEMS_PER_WARP = 512


def next_power_of_2(n: int) -> int:
    """Return the smallest power of two ``>= n`` (minimum ``1``)."""
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def floor_power_of_2(n: int) -> int:
    """Return the largest power of two ``<= n`` (minimum ``1``)."""
    if n <= 1:
        return 1
    return 1 << (n.bit_length() - 1)


def resolve_qh_tiling(q_chunk: int, h_idx: int) -> tuple[int, int]:
    """Choose ``(block_q, block_h)`` tile sizes for query rows and indexer heads."""
    if h_idx <= 4:
        return (4 if q_chunk <= 4 else 16), 4
    if h_idx <= 8:
        return (2 if q_chunk <= 2 else 8), 8
    if h_idx <= 16:
        return (1 if q_chunk == 1 else 4), 16
    if h_idx <= 32:
        return (1 if q_chunk == 1 else 2), 32
    return 1, 64


def resolve_score_block_k(tuned_block_k: int, *, k_blocks: int, single_h_chunk: bool) -> int:
    """Clamp score K-tile to 64 for multi-H reduction or tiny ``k_blocks <= 64``."""
    if not single_h_chunk or k_blocks <= 64:
        return min(tuned_block_k, 64)
    return tuned_block_k


def resolve_score_block_d(d_idx: int, *, is_int8: bool, max_block_d: int) -> int:
    """Resolve ``BLOCK_D`` for ``sparse_indexer_score_kernel`` (INT8 requires ``>= 32``)."""
    if is_int8:
        return max_block_d if d_idx >= max_block_d else 32
    return max_block_d if d_idx >= max_block_d else max(16, next_power_of_2(d_idx))


def resolve_int8_q_subs(
    *,
    batch: int,
    q_chunk: int,
    block_q: int,
    k_blocks: int,
    block_k: int,
    eff_cus: int,
    max_q_subs: int,
) -> int:
    """Choose analytical K-reuse ``q_subs`` keeping ``>= 2`` CTAs per compute unit."""
    q_tiles = q_chunk // block_q
    k_tiles = (k_blocks + block_k - 1) // block_k
    if q_tiles < 2 or k_tiles < 2 or max_q_subs <= 1:
        return 1
    q_subs = min(max_q_subs, floor_power_of_2(q_tiles))
    target_ctas = max(1, eff_cus) * 2
    while q_subs > 1 and max(1, batch) * (q_tiles // q_subs) * k_tiles < target_ctas:
        q_subs //= 2
    return q_subs


def resolve_single_tile_block_n(k_blocks: int) -> int:
    """Return power-of-two ``BLOCK_N`` (256..16384) covering ``k_blocks`` in one tile."""
    return max(256, next_power_of_2(k_blocks))


def resolve_single_tile_warps(block_n: int, *, max_warps: int) -> int:
    """Return register-budget warp count ``clamp(block_n // 512, 4, max_warps)``."""
    return max(4, min(max_warps, block_n // _SINGLE_TILE_ELEMS_PER_WARP))


def resolve_score_hist_head_dim_bucket(d_idx: int) -> int:
    """Map ``d_idx`` onto the ``score_hist`` ``head_dim`` trait bucket (128 or 256)."""
    return 128 if d_idx <= 128 else 256


def resolve_finalize_reg_cap(top_k: int) -> int:
    """Return in-register candidate capacity tier (``2048`` for ``top_k <= 512``, else ``4096``)."""
    return 4096 if top_k > 512 else 2048


def resolve_score_hist_splits(
    num_k_tiles: int,
    *,
    num_rows: int,
    eff_cus: int,
    target_waves: int,
    max_splits: int = 512,
) -> int:
    """Resolve wave-filling K-splits for atomic-histogram decode ``score_hist``."""
    eff_rows = max(1, num_rows)
    target_ctas = max(1, eff_cus) * max(1, target_waves)
    tiles_per_cta = max(1, (num_k_tiles * eff_rows + target_ctas - 1) // target_ctas)
    return min(max_splits, max(1, (num_k_tiles + tiles_per_cta - 1) // tiles_per_cta))


def resolve_parallel_radix_geometry(
    scan_cfg: BlockConfig,
    *,
    num_rows: int,
    k_blocks: int,
    eff_cus: int,
    target_warps_per_cu: int,
) -> tuple[int, int]:
    """Resolve ``(block_n, num_splits)`` via occupancy clamping and hardware wave-filling."""
    eff_rows = max(1, num_rows)
    block_n = max(
        1024,
        clamp_pow2_block_size(
            scan_cfg.block_size,
            items=k_blocks,
            parallel_groups=eff_rows,
            num_multiprocessors=eff_cus,
            target_ctas_per_mp=1,
        ),
    )
    split_cap = max(16, min(128, 128 // eff_rows))
    target_waves = max(1, target_warps_per_cu // max(1, scan_cfg.num_warps))
    target_ctas = max(128, eff_cus * target_waves)
    by_cus = max(2, (target_ctas + eff_rows - 1) // eff_rows)
    num_splits = max(2, min(split_cap, k_blocks // block_n, by_cus))
    return block_n, num_splits


def resolve_parallel_cand_cap(
    num_rows: int,
    k_blocks: int,
    top_k: int,
    *,
    topk_mult: int,
    max_bytes: int = CAND_WORKSPACE_MAX_BYTES,
) -> int:
    """Resolve bounded per-row candidate workspace capacity for parallel radix."""
    mem_cap = max_bytes // (8 * max(1, num_rows))
    return min(k_blocks, max(2 * top_k, min(max(16384, topk_mult * top_k), mem_cap)))


@dataclass(frozen=True, slots=True)
class RadixVendorPolicy:
    """Fixed vendor hardware constants governing radix wave-filling and decode score+hist."""

    target_warps_per_cu: int
    single_tile_max_warps: int
    cand_topk_mult: int
    fused_score_hist_max_h: int
    fuse_hist_in_score: bool
    lds_only_fences: bool = False


def build_radix_plan(
    score_hist_table: TraitTable[BlockConfig],
    radix_scan: BlockConfig,
    radix_finalize_table: TraitTable[BlockConfig],
    inputs: SparseIndexerRadixInputs,
    policy: RadixVendorPolicy,
    *,
    eff_cus: int,
    use_pdl: bool = False,
) -> SparseIndexerRadixPlan:
    """Build a complete single-tile or parallel LDS-atomic radix and decode score+hist plan."""
    num_rows = max(1, inputs.max_chunk_rows)
    k_blocks = inputs.k_blocks
    top_k = inputs.top_k
    q_chunk = inputs.q_chunk
    can_fuse_q1 = q_chunk == 1
    fuse_hist_in_score = policy.fuse_hist_in_score

    score_hist_cfg = score_hist_table.select(
        head_dim=resolve_score_hist_head_dim_bucket(inputs.d_idx)
    )
    fused_bk = score_hist_cfg.block_size
    num_k_tiles = (k_blocks + fused_bk - 1) // fused_bk

    single_tile_max_k = (
        SINGLE_TILE_MAX_K
        if (fuse_hist_in_score and can_fuse_q1 and top_k <= 512)
        else SINGLE_TILE_TWO_HALF_MAX_K
    )

    if k_blocks <= single_tile_max_k:
        block_n = resolve_single_tile_block_n(k_blocks)
        num_splits = 1
        cand_cap = 0
        per_row_cap = max(1, eff_cus // num_rows)
        if fuse_hist_in_score:
            per_row_cap = min(128, per_row_cap)
        fused_splits = min(per_row_cap, max(1, num_k_tiles)) if can_fuse_q1 else 0
        single_tile_warps = resolve_single_tile_warps(
            block_n, max_warps=policy.single_tile_max_warps
        )
    else:
        block_n, num_splits = resolve_parallel_radix_geometry(
            radix_scan,
            num_rows=num_rows,
            k_blocks=k_blocks,
            eff_cus=eff_cus,
            target_warps_per_cu=policy.target_warps_per_cu,
        )
        cand_cap = (
            resolve_parallel_cand_cap(num_rows, k_blocks, top_k, topk_mult=policy.cand_topk_mult)
            if top_k <= PARALLEL_HIST_MAX_TOP_K
            else 0
        )
        if not can_fuse_q1:
            fused_splits = 0
        elif fuse_hist_in_score:
            fused_splits = resolve_score_hist_splits(
                num_k_tiles,
                num_rows=num_rows,
                eff_cus=eff_cus,
                target_waves=2,
                max_splits=512,
            )
        else:
            fused_splits = min(max(1, eff_cus // num_rows), max(1, num_k_tiles))
        single_tile_warps = 4

    reg_cap = resolve_finalize_reg_cap(top_k)
    fin_cfg = radix_finalize_table.select(block_size=reg_cap)
    return SparseIndexerRadixPlan(
        num_splits=num_splits,
        cand_cap=cand_cap,
        block_n=block_n,
        finalize_block_n=fin_cfg.block_size,
        finalize_reg_cap=reg_cap,
        hist_warps=radix_scan.num_warps,
        filter_warps=radix_scan.num_warps,
        finalize_warps=fin_cfg.num_warps,
        single_tile_warps=single_tile_warps,
        hist_bits=PARALLEL_HIST_BITS,
        fused_score_hist_splits=fused_splits,
        fused_score_hist_max_h=policy.fused_score_hist_max_h if fused_splits > 0 else 0,
        fused_score_hist_block_k=fused_bk,
        fused_score_hist_warps=score_hist_cfg.num_warps,
        fused_score_hist_stages=score_hist_cfg.num_stages,
        fuse_hist_in_score=fuse_hist_in_score,
        use_pdl=use_pdl,
        lds_only_fences=policy.lds_only_fences,
    )


__all__ = [
    "CAND_WORKSPACE_MAX_BYTES",
    "PARALLEL_HIST_BITS",
    "RadixVendorPolicy",
    "build_radix_plan",
    "floor_power_of_2",
    "next_power_of_2",
    "resolve_finalize_reg_cap",
    "resolve_int8_q_subs",
    "resolve_parallel_cand_cap",
    "resolve_parallel_radix_geometry",
    "resolve_qh_tiling",
    "resolve_score_block_d",
    "resolve_score_block_k",
    "resolve_score_hist_head_dim_bucket",
    "resolve_score_hist_splits",
    "resolve_single_tile_block_n",
    "resolve_single_tile_warps",
]
