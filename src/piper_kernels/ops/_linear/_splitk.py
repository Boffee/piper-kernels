"""Shared Triton-free Split-K sizing helpers."""

from __future__ import annotations

# Largest K avoiding signed int32 wrap on 128 x 128 worst-case int8 products.
INT8_MAX_REDUCTION_WIDTH = (2**31 - 1) // (128 * 128)


def select_split_k(
    num_sms: int,
    *,
    output_tiles: int,
    k_tiles: int,
    weight_bytes: int,
    min_weight_bytes: int,
    max_split_k: int,
    cta_multiplier: int = 1,
    min_k_tiles: int = 8,
    min_tiles_per_split: int = 4,
    round_up: bool = True,
) -> int:
    """Choose a bounded Split-K factor from output parallelism, K depth, and SM count."""
    if num_sms <= 0 or output_tiles < 1 or k_tiles < min_k_tiles or weight_bytes < min_weight_bytes:
        return 1
    target_ctas = max(1, cta_multiplier * num_sms)
    if output_tiles >= target_ctas:
        return 1
    desired = (
        (target_ctas + output_tiles - 1) // output_tiles
        if round_up
        else target_ctas // output_tiles
    )
    max_for_k = max(1, k_tiles // min_tiles_per_split)
    upper = min(desired, max_for_k, max_split_k)
    return int(max(1, upper))


__all__ = [
    "INT8_MAX_REDUCTION_WIDTH",
    "select_split_k",
]
