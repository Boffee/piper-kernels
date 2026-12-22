"""Shared Triton-free tuning helpers and tiling math for ``sparse_indexer``."""

from __future__ import annotations

from .contracts import SINGLE_TILE_MAX_K

SCORE_BLOCK_K_VALUES: tuple[int, ...] = (64, 128)
SCORE_STAGE_VALUES: tuple[int, ...] = (1, 2, 3, 4)
WARP_COUNTS: tuple[int, ...] = (4, 8)
RADIX_BLOCK_N_VALUES: tuple[int, ...] = (1024, 2048)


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


def resolve_score_block_d(
    d_idx: int,
    *,
    is_int8: bool,
    is_fp32: bool,
    float_max_block_d: int,
) -> int:
    """Resolve ``BLOCK_D`` for ``sparse_indexer_score_kernel`` (INT8 vs floating-point)."""
    if is_int8:
        return 64 if d_idx >= 64 else 32
    max_bd = min(32, float_max_block_d) if is_fp32 else float_max_block_d
    return max_bd if d_idx >= max_bd else max(16, next_power_of_2(d_idx))


def resolve_single_cta_block_n(
    k_blocks: int,
    *,
    max_single_tile_k: int = SINGLE_TILE_MAX_K,
) -> int:
    """Return ``BLOCK_N`` for 1-CTA radix (full row up to ``max_single_tile_k``, else 2048)."""
    if k_blocks <= max_single_tile_k:
        return max(256, next_power_of_2(k_blocks))
    return 2048


def resolve_single_cta_warps(k_blocks: int, single_cta_block_n: int) -> int:
    """Return zero-spill warp count for 1-CTA radix (16w at 8K, 8w at 4K, 4w otherwise)."""
    if k_blocks <= single_cta_block_n:
        if single_cta_block_n >= 8192:
            return 16
        if single_cta_block_n > 2048:
            return 8
    return 4


def resolve_single_cta_cand_cap(
    max_chunk_rows: int,
    k_blocks: int,
    top_k: int,
    *,
    max_bytes: int,
    max_single_tile_k: int = SINGLE_TILE_MAX_K,
) -> int:
    """Resolve bounded per-row candidate capacity for 2-pass 1-CTA radix (0 when single-tile)."""
    if k_blocks <= max_single_tile_k:
        return 0
    mem_cap = max_bytes // (8 * max(1, max_chunk_rows))
    desired_cap = max(4096, 4 * top_k)
    cand_cap = min(k_blocks, desired_cap, mem_cap)
    return 0 if cand_cap < top_k else cand_cap


def resolve_parallel_cand_cap(
    rows: int,
    k_blocks: int,
    top_k: int,
    *,
    topk_mult: int,
    max_bytes: int,
) -> int:
    """Resolve bounded per-row candidate workspace capacity for parallel radix."""
    mem_cap = max_bytes // (8 * max(1, rows))
    return min(k_blocks, max(2 * top_k, min(max(16384, topk_mult * top_k), mem_cap)))


def validate_int_choice(
    value: object,
    allowed: tuple[int, ...],
    *,
    label: str,
    field_name: str,
) -> None:
    """Validate that ``value`` is a concrete ``int`` belonging to ``allowed``."""
    if type(value) is not int or value not in allowed:
        raise ValueError(f"{label}: {field_name} must be in {allowed}, got {value!r}")


def validate_int_bounds(
    value: object,
    *,
    minimum: int,
    maximum: int | None = None,
    label: str,
    field_name: str,
) -> None:
    """Validate that ``value`` is a concrete ``int`` within ``[minimum, maximum]``."""
    if type(value) is not int or value < minimum or (maximum is not None and value > maximum):
        bounds = f">= {minimum}" if maximum is None else f"in [{minimum}, {maximum}]"
        raise ValueError(f"{label}: {field_name} must be {bounds}, got {value!r}")


__all__ = [
    "RADIX_BLOCK_N_VALUES",
    "SCORE_BLOCK_K_VALUES",
    "SCORE_STAGE_VALUES",
    "WARP_COUNTS",
    "floor_power_of_2",
    "next_power_of_2",
    "resolve_parallel_cand_cap",
    "resolve_qh_tiling",
    "resolve_score_block_d",
    "resolve_single_cta_block_n",
    "resolve_single_cta_cand_cap",
    "resolve_single_cta_warps",
    "validate_int_bounds",
    "validate_int_choice",
]
