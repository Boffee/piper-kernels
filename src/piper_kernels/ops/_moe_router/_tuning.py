"""Shared Triton-free tuning schemas, validation helpers, and Split-K math for ``moe_router``."""

from __future__ import annotations

from dataclasses import dataclass

from .contracts import TRITON_MAX_EXPERTS, TRITON_MAX_SHARED, TRITON_MAX_TOP_K

# Minimum 4 warps (= 1024 elems/chunk) keeps single-pass 8-chunk warp32 ConvRot row prep
# active across all supported hidden sizes up to 8192 without a separate prep launch.
ROUTER_WARP_COUNTS: tuple[int, ...] = (4, 8, 16)


def next_pow2(n: int) -> int:
    """Return the smallest power of two ``>= n`` (minimum ``1``)."""
    return 1 << (n - 1).bit_length() if n > 1 else 1


def floor_pow2(n: int) -> int:
    """Return the largest power of two ``<= n`` (minimum ``1``)."""
    return 1 << (n.bit_length() - 1) if n > 1 else 1


def fits_triton_topk(num_experts: int, top_k: int, num_shared_experts: int) -> bool:
    """Return whether ``(num_experts, top_k, num_shared_experts)`` fits register-resident top-k."""
    return (
        num_experts <= TRITON_MAX_EXPERTS
        and top_k <= TRITON_MAX_TOP_K
        and num_shared_experts <= TRITON_MAX_SHARED
    )


def compute_split_k(
    *,
    hidden_size: int,
    rows: int,
    block_m: int,
    block_k: int,
    num_n_tiles: int,
    target_ctas: int,
    max_sk: int,
) -> tuple[int, int]:
    """Return ``(split_k, total_k_tiles)`` clamped to a power of two within ``[1, max_sk]``."""
    total_k_tiles = max(1, (hidden_size + block_k - 1) // block_k)
    num_m_tiles = (rows + block_m - 1) // block_m
    base_ctas = max(1, num_n_tiles * num_m_tiles)
    raw_sk = max(1, (target_ctas + base_ctas - 1) // base_ctas)
    split_k = floor_pow2(min(max_sk, raw_sk, total_k_tiles))
    return split_k, total_k_tiles


@dataclass(frozen=True, slots=True)
class TopKConfig:
    """Stage-2 register-resident reduction and ``tl.topk`` warp schedule."""

    small_e_warps: int
    large_e_warps: int


def validate_topk_config(cfg: TopKConfig, *, label: str = "topk") -> None:
    """Validate physical and ABI invariants for a ``TopKConfig``."""
    if type(cfg.small_e_warps) is not int or cfg.small_e_warps not in ROUTER_WARP_COUNTS:
        raise ValueError(
            f"{label}: small_e_warps must be in {ROUTER_WARP_COUNTS}, got {cfg.small_e_warps!r}"
        )
    if type(cfg.large_e_warps) is not int or cfg.large_e_warps not in ROUTER_WARP_COUNTS:
        raise ValueError(
            f"{label}: large_e_warps must be in {ROUTER_WARP_COUNTS}, got {cfg.large_e_warps!r}"
        )


def resolve_simt_dims(
    *,
    rows: int,
    num_experts: int,
    num_shared_gates: int,
    hidden_size: int,
    is_fp32_weight: bool,
    multi_row_max_block_k: int,
    target_ctas: int,
    force_block_m_one: bool = False,
) -> tuple[int, int, int]:
    """Resolve ``(block_m, block_k, split_k)`` for Stage-1 Split-K SIMT routing."""
    block_m = 1 if (rows == 1 or force_block_m_one) else min(16, next_pow2(rows))
    max_block_k = (512 if is_fp32_weight else 1024) if block_m == 1 else multi_row_max_block_k
    block_k = min(max_block_k, max(64, next_pow2(hidden_size)))
    num_n_tiles = num_experts + num_shared_gates
    max_sk = 8 if (hidden_size >= 4096 and rows <= 16) else (4 if rows <= 16 else 2)
    split_k, _ = compute_split_k(
        hidden_size=hidden_size,
        rows=rows,
        block_m=block_m,
        block_k=block_k,
        num_n_tiles=num_n_tiles,
        target_ctas=target_ctas,
        max_sk=max_sk,
    )
    return block_m, block_k, split_k


def resolve_topk_dims(
    cfg: TopKConfig,
    *,
    num_experts: int,
    top_k: int,
    num_shared_experts: int,
) -> tuple[int, int, int, int]:
    """Resolve ``(block_e, block_k, block_s, num_warps)`` for Stage-2 top-k selection."""
    block_e = max(16, next_pow2(num_experts))
    # Minimum block_k/block_s=2 avoids size-1 arange/vector edge cases when k == 1.
    block_k = max(2, next_pow2(top_k))
    block_s = max(2, next_pow2(max(1, num_shared_experts)))
    num_warps = cfg.large_e_warps if block_e >= 2048 else cfg.small_e_warps
    return block_e, block_k, block_s, num_warps


__all__ = [
    "ROUTER_WARP_COUNTS",
    "TopKConfig",
    "compute_split_k",
    "fits_triton_topk",
    "floor_pow2",
    "next_pow2",
    "resolve_simt_dims",
    "resolve_topk_dims",
    "validate_topk_config",
]
