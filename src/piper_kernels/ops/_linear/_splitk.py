"""Shared Triton-free Split-K sizing and SM-count lookup helpers."""

from __future__ import annotations

import torch

from piper_kernels._triton.targets import AcceleratorTarget, gfx1201_int8_accumulator_seed

_SM_COUNT_CACHE: dict[int, int] = {}

# Largest K avoiding signed int32 wrap on 128 x 128 worst-case int8 products.
INT8_MAX_REDUCTION_WIDTH = (2**31 - 1) // (128 * 128)
INT8_MAX_SPLIT_K = 16
INT8_SPLITK_MAX_ROWS = 16
INT8_MIN_SPLITK_WEIGHT_BYTES = 8 * 1024 * 1024
INT8_SPLITK_MIN_K_TILES = 8
INT8_SPLITK_MIN_TILES_PER_SPLIT = 4
INT8_SPLITK_PARTIAL_RATIO_DIVISOR = 64


def device_sm_count(device: torch.device | int) -> int:
    """Return cached multiprocessor count for a CUDA/ROCm device, or ``0`` if unavailable."""
    if isinstance(device, torch.device):
        if device.type != "cuda":
            return 0
        if device.index is not None:
            device_index = int(device.index)
        elif not torch.cuda.is_available():
            return 0
        else:
            device_index = torch.cuda.current_device()
    else:
        device_index = int(device)
    cached = _SM_COUNT_CACHE.get(device_index)
    if cached is not None:
        return cached
    if not torch.cuda.is_available():
        return 0
    count = getattr(torch.cuda.get_device_properties(device_index), "multi_processor_count", None)
    if type(count) is not int or count <= 0:
        return 0
    _SM_COUNT_CACHE[device_index] = count
    return count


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


def select_int8_split_k(
    num_sms: int,
    *,
    rows: int,
    out_features: int,
    in_features: int,
    block_m: int,
    block_n: int,
    block_k: int,
    paired: bool = False,
    group_m: int = 0,
) -> int:
    """Select the Split-K factor for an INT8 matmul workload given an SM count."""
    if (
        not (0 < rows <= INT8_SPLITK_MAX_ROWS and group_m == 0 and out_features > 0)
        or in_features <= 0
        or in_features > INT8_MAX_REDUCTION_WIDTH
    ):
        return 1
    output_tiles = (
        ((rows + block_m - 1) // block_m)
        * ((out_features + block_n - 1) // block_n)
        * (2 if paired else 1)
    )
    k_tiles = (in_features + block_k - 1) // block_k
    max_for_partial = max(1, in_features // (INT8_SPLITK_PARTIAL_RATIO_DIVISOR * rows))
    return select_split_k(
        num_sms,
        output_tiles=output_tiles,
        k_tiles=k_tiles,
        weight_bytes=out_features * in_features * (2 if paired else 1),
        min_weight_bytes=INT8_MIN_SPLITK_WEIGHT_BYTES,
        max_split_k=min(INT8_MAX_SPLIT_K, max_for_partial),
        cta_multiplier=1,
        min_k_tiles=INT8_SPLITK_MIN_K_TILES,
        min_tiles_per_split=INT8_SPLITK_MIN_TILES_PER_SPLIT,
        round_up=False,
    )


def splitk_accumulator_seed(
    target: AcceleratorTarget | None,
    *,
    rows: int,
    out_features: int,
    in_features: int,
    block_m: int,
    block_n: int,
    block_k: int,
    paired: bool,
    split_k: int,
) -> int:
    """Return the RDNA4 accumulator zero-crossing seed for the largest K slice."""
    if target is None or not target.is_amd_hip:
        return 0
    output_tiles = (
        ((rows + block_m - 1) // block_m)
        * ((out_features + block_n - 1) // block_n)
        * (2 if paired else 1)
    )
    k_tiles = (in_features + block_k - 1) // block_k
    max_tiles_per_split = (k_tiles + split_k - 1) // split_k
    split_reduction = min(in_features, max_tiles_per_split * block_k)
    return gfx1201_int8_accumulator_seed(target, split_reduction, output_tiles * split_k)


__all__ = [
    "INT8_MAX_REDUCTION_WIDTH",
    "INT8_MAX_SPLIT_K",
    "INT8_MIN_SPLITK_WEIGHT_BYTES",
    "INT8_SPLITK_MAX_ROWS",
    "INT8_SPLITK_MIN_K_TILES",
    "INT8_SPLITK_MIN_TILES_PER_SPLIT",
    "INT8_SPLITK_PARTIAL_RATIO_DIVISOR",
    "device_sm_count",
    "select_int8_split_k",
    "select_split_k",
    "splitk_accumulator_seed",
]
