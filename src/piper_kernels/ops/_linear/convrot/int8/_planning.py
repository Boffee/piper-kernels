"""Shared Triton-free Split-K planning helpers for ConvRot INT8 linear."""

from __future__ import annotations

from piper_kernels._triton.targets import INT8_MAX_REDUCTION_WIDTH
from piper_kernels._tuning import plan_split_k

_INT8_SPLITK_MAX_ROWS = 16
_INT8_MAX_SPLIT_K = 16
_INT8_MIN_SPLITK_WEIGHT_BYTES = 8 * 1024 * 1024
_INT8_SPLITK_MIN_K_TILES = 8
_INT8_SPLITK_MIN_TILES_PER_SPLIT = 4
_INT8_SPLITK_PARTIAL_RATIO_DIVISOR = 64


def select_int8_split_k(
    num_sms: int,
    *,
    rows: int,
    out_features: int,
    in_features: int,
    block_m: int,
    block_n: int,
    block_k: int,
    group_m: int = 0,
) -> int:
    """Select the single-wave Split-K factor for an INT8 matmul workload given an SM/WGP count."""
    if (
        num_sms <= 0
        or not (0 < rows <= _INT8_SPLITK_MAX_ROWS and group_m == 0 and out_features > 0)
        or not (0 < in_features <= INT8_MAX_REDUCTION_WIDTH)
    ):
        return 1
    weight_bytes = out_features * in_features
    k_tiles = (in_features + block_k - 1) // block_k
    if weight_bytes < _INT8_MIN_SPLITK_WEIGHT_BYTES or k_tiles < _INT8_SPLITK_MIN_K_TILES:
        return 1
    output_tiles = ((rows + block_m - 1) // block_m) * ((out_features + block_n - 1) // block_n)
    max_for_wave = num_sms // output_tiles
    if max_for_wave < 2:
        return 1
    max_for_partial = max(1, in_features // (_INT8_SPLITK_PARTIAL_RATIO_DIVISOR * rows))
    return plan_split_k(
        (block_m, block_n, block_k),
        rows=rows,
        cols=out_features,
        k=in_features,
        num_multiprocessors=num_sms,
        target_waves=1,
        min_k_per_split=_INT8_SPLITK_MIN_TILES_PER_SPLIT * block_k,
        max_splits=min(_INT8_MAX_SPLIT_K, max_for_partial, max_for_wave),
    )


__all__ = [
    "select_int8_split_k",
]
