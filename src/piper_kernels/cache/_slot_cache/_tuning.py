"""Shared Triton-free tuning schemas, validation helpers, and transfer geometry math."""

from __future__ import annotations

from dataclasses import dataclass

WARP_COUNTS: tuple[int, ...] = (1, 2, 4, 8, 16)
SCAN_BLOCK_SIZES: tuple[int, ...] = (64, 128, 256, 512, 1024)
S3_BLOCK_SIZES: tuple[int, ...] = (128, 256, 512, 1024)
TRANSFER_BLOCK_WORDS: tuple[int, ...] = (256, 512, 1024, 2048, 4096, 8192)
MAX_TRANSFER_GRID_LIMIT = 4096


def next_pow2(n: int) -> int:
    """Return the smallest power of two ``>= n`` (minimum ``1``)."""
    return 1 << (n - 1).bit_length() if n > 1 else 1


@dataclass(frozen=True, slots=True)
class EwmaConfig:
    """Shared EWMA fetch and rebalance directory planner launch knobs."""

    small_block_scan: int
    small_warps: int
    large_block_scan: int
    large_warps: int
    rebalance_block: int
    rebalance_warps: int


@dataclass(frozen=True, slots=True)
class S3FifoConfig:
    """Shared S3-FIFO fetch and put directory planner launch knobs."""

    block: int
    batch_w: int
    scan_w: int
    num_warps: int


@dataclass(frozen=True, slots=True)
class TransferConfig:
    """Shared UVA byte-slab transfer and write-through geometry knobs."""

    small_warps: int
    medium_block_words: int
    large_block_words: int
    large_warps: int
    max_grid: int


@dataclass(frozen=True, slots=True)
class WavesConfig:
    """Shared wave planning and transient scratch staging launch knobs."""

    plan_small_block_scan: int
    plan_small_warps: int
    plan_large_block_scan: int
    plan_large_warps: int
    stage_block: int
    stage_warps: int


_DEFAULT_TRANSFER_CONFIG = TransferConfig(
    small_warps=4,
    medium_block_words=1024,
    large_block_words=4096,
    large_warps=8,
    max_grid=512,
)


def _require_in_ints(
    value: object,
    allowed: tuple[int, ...],
    *,
    label: str,
    field: str,
) -> None:
    if type(value) is not int or value not in allowed:
        raise ValueError(f"{label}: {field} must be in {allowed}, got {value!r}")


def validate_ewma_config(cfg: EwmaConfig, *, label: str = "ewma") -> None:
    """Validate physical and ABI invariants for an ``EwmaConfig``."""
    _require_in_ints(cfg.small_block_scan, SCAN_BLOCK_SIZES, label=label, field="small_block_scan")
    _require_in_ints(cfg.small_warps, WARP_COUNTS, label=label, field="small_warps")
    _require_in_ints(cfg.large_block_scan, SCAN_BLOCK_SIZES, label=label, field="large_block_scan")
    _require_in_ints(cfg.large_warps, WARP_COUNTS, label=label, field="large_warps")
    _require_in_ints(cfg.rebalance_block, SCAN_BLOCK_SIZES, label=label, field="rebalance_block")
    _require_in_ints(cfg.rebalance_warps, WARP_COUNTS, label=label, field="rebalance_warps")


def validate_s3_fifo_config(cfg: S3FifoConfig, *, label: str = "s3_fifo") -> None:
    """Validate physical and ABI invariants for an ``S3FifoConfig``."""
    _require_in_ints(cfg.block, S3_BLOCK_SIZES, label=label, field="block")
    _require_in_ints(cfg.batch_w, S3_BLOCK_SIZES, label=label, field="batch_w")
    _require_in_ints(cfg.scan_w, S3_BLOCK_SIZES, label=label, field="scan_w")
    _require_in_ints(cfg.num_warps, WARP_COUNTS, label=label, field="num_warps")


def validate_transfer_config(cfg: TransferConfig, *, label: str = "transfer") -> None:
    """Validate physical and ABI invariants for a ``TransferConfig``."""
    _require_in_ints(cfg.small_warps, WARP_COUNTS, label=label, field="small_warps")
    _require_in_ints(
        cfg.medium_block_words,
        TRANSFER_BLOCK_WORDS,
        label=label,
        field="medium_block_words",
    )
    _require_in_ints(
        cfg.large_block_words,
        TRANSFER_BLOCK_WORDS,
        label=label,
        field="large_block_words",
    )
    _require_in_ints(cfg.large_warps, WARP_COUNTS, label=label, field="large_warps")
    if type(cfg.max_grid) is not int or not (1 <= cfg.max_grid <= MAX_TRANSFER_GRID_LIMIT):
        raise ValueError(
            f"{label}: max_grid must be an int in [1, {MAX_TRANSFER_GRID_LIMIT}], "
            f"got {cfg.max_grid!r}"
        )


def validate_waves_config(cfg: WavesConfig, *, label: str = "waves") -> None:
    """Validate physical and ABI invariants for a ``WavesConfig``."""
    _require_in_ints(
        cfg.plan_small_block_scan,
        SCAN_BLOCK_SIZES,
        label=label,
        field="plan_small_block_scan",
    )
    _require_in_ints(cfg.plan_small_warps, WARP_COUNTS, label=label, field="plan_small_warps")
    _require_in_ints(
        cfg.plan_large_block_scan,
        SCAN_BLOCK_SIZES,
        label=label,
        field="plan_large_block_scan",
    )
    _require_in_ints(cfg.plan_large_warps, WARP_COUNTS, label=label, field="plan_large_warps")
    _require_in_ints(cfg.stage_block, SCAN_BLOCK_SIZES, label=label, field="stage_block")
    _require_in_ints(cfg.stage_warps, WARP_COUNTS, label=label, field="stage_warps")


def resolve_query_tile_dims(
    num_requested: int,
    *,
    small_block_scan: int,
    small_warps: int,
    large_block_scan: int,
    large_warps: int,
) -> tuple[int, int, bool, int]:
    """Resolve ``(block_q, block_scan, multi_tile, num_warps)`` from ``num_requested``."""
    if num_requested <= 16:
        return 16, small_block_scan, False, small_warps
    if num_requested <= 64:
        return 64, small_block_scan, False, small_warps
    if num_requested <= 512:
        return 512, large_block_scan, False, large_warps
    return 512, large_block_scan, True, large_warps


def select_transfer_geometry(
    slot_bytes: int,
    cfg: TransferConfig = _DEFAULT_TRANSFER_CONFIG,
) -> tuple[int, int, int]:
    """Choose ``(block_words, tiles_per_item, num_warps)`` from ``slot_bytes`` and ``cfg``."""
    words = max(1, slot_bytes // 4)
    if words <= 1024:
        return max(64, next_pow2(words)), 1, cfg.small_warps
    block_w = cfg.medium_block_words if words <= 4096 else cfg.large_block_words
    return block_w, (words + block_w - 1) // block_w, cfg.large_warps


__all__ = [
    "MAX_TRANSFER_GRID_LIMIT",
    "S3_BLOCK_SIZES",
    "SCAN_BLOCK_SIZES",
    "TRANSFER_BLOCK_WORDS",
    "WARP_COUNTS",
    "EwmaConfig",
    "S3FifoConfig",
    "TransferConfig",
    "WavesConfig",
    "next_pow2",
    "resolve_query_tile_dims",
    "select_transfer_geometry",
    "validate_ewma_config",
    "validate_s3_fifo_config",
    "validate_transfer_config",
    "validate_waves_config",
]
