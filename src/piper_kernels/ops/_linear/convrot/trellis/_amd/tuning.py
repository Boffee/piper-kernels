"""AMD gfx1200/gfx1201 ConvRot Trellis linear tuning schema, invariants, and JSON loader.

Per-GPU tuning data lives in sibling ``tuning.json`` (loaded once at import time into frozen
typed dataclasses via :func:`piper_kernels._tuning_io.load_arch_tunings`).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._tuning_io import load_arch_tunings

_VALID_BLOCK_SIZES = (16, 32, 64, 128, 256)
_RDNA4_LDS_CAP_BYTES = 65_536
_VALID_WMMA_WARP_SHAPES: frozenset[tuple[int, int]] = frozenset(
    {(4, 1), (4, 2), (8, 1), (8, 2), (8, 4), (16, 4), (16, 8), (32, 8), (32, 16)}
)


@dataclass(frozen=True, slots=True)
class AmdGemvBoundaryConfig:
    """Static batch-size crossover leaf for AMD W8A8 GEMV vs WMMA GEMM."""

    max_rows: int


@dataclass(frozen=True, slots=True)
class AmdGemvMaxRowsRule:
    """First-match rule narrowing the AMD W8A8 GEMV vs WMMA GEMM batch crossover."""

    block_size: int
    cfg: AmdGemvBoundaryConfig
    max_in_features: int | None = None
    min_out_features: int = 0


@dataclass(frozen=True, slots=True)
class AmdGemvTuning:
    """Static parameters and crossover rule table for AMD wave32 W8A8 GEMV."""

    rules: tuple[AmdGemvMaxRowsRule, ...]
    max_rows: int = 8
    unroll_k: int = 2
    wave_grid_pad_offset: int = 256
    wide_m_max_pad_n: int = 4352


@dataclass(frozen=True, slots=True)
class AmdGemmTileConfig:
    """Static tile leaf knobs for AMD LDS W8A8 WMMA GEMM."""

    block_m: int
    block_n: int
    warps_m: int
    num_warps: int
    block_k: int
    num_stages: int
    evict_b: bool
    group_m: int


@dataclass(frozen=True, slots=True)
class AmdGemmTileRule:
    """First-match tile rule for AMD LDS W8A8 WMMA GEMM."""

    cfg: AmdGemmTileConfig
    max_rows: int | None = None
    div128: bool | None = None
    max_out_features_lt: int | None = None


@dataclass(frozen=True, slots=True)
class AmdGemmTuning:
    """Static parameters and tile rule table for AMD LDS W8A8 WMMA GEMM."""

    rules: tuple[AmdGemmTileRule, ...]
    use_int8_accumulator_seed: bool = False
    max_rows: int = 512
    splitk_max_rows: int = 32
    splitk_min_in_features: int = 8192
    splitk_min_blocks_per_row: int = 8
    splitk_target_warps_per_sm: int = 16
    splitk_max: int = 4


@dataclass(frozen=True, slots=True)
class AmdScratchTuning:
    """Static scratch-decode cache budget for AMD Infinity Cache sizing."""

    default_bytes: int
    large_bytes: int
    large_min_rows: int | None = None
    large_min_in_features: int = 0


@dataclass(frozen=True, slots=True)
class AmdArchTuning:
    """Complete per-GPU AMD tuning table for ConvRot Trellis linear."""

    gemv: AmdGemvTuning
    gemm: AmdGemmTuning
    scratch: AmdScratchTuning


def _is_power_of_2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def validate_tuning(tuning: AmdArchTuning, *, arch: str | None = None) -> None:
    """Validate physical, ABI, and table-completeness invariants for an AMD tuning table."""
    label = arch or "amd"
    gv = tuning.gemv
    if (
        not 1 <= gv.max_rows <= 8
        or gv.unroll_k <= 0
        or gv.wave_grid_pad_offset < 0
        or gv.wide_m_max_pad_n < 0
    ):
        raise ValueError(f"{label}: invalid gemv bounds: {gv}")
    for rule in gv.rules:
        if (
            rule.block_size not in _VALID_BLOCK_SIZES
            or not 1 <= rule.cfg.max_rows <= gv.max_rows
            or rule.min_out_features < 0
            or (rule.max_in_features is not None and rule.max_in_features <= 0)
        ):
            raise ValueError(f"{label}: gemv.rules entry out of bounds: {rule}")

    gm = tuning.gemm
    if (
        gm.max_rows <= gv.max_rows
        or gm.splitk_max < 1
        or gm.splitk_max_rows < 0
        or gm.splitk_min_in_features < 0
        or gm.splitk_min_blocks_per_row <= 0
        or gm.splitk_target_warps_per_sm <= 0
        or not gm.rules
    ):
        raise ValueError(f"{label}: invalid gemm bounds or empty rules: {gm}")
    for rule in gm.rules:
        cfg = rule.cfg
        lds_bytes = cfg.num_stages * (cfg.block_m + cfg.block_n) * cfg.block_k
        if (
            (rule.max_rows is not None and rule.max_rows <= 0)
            or (rule.max_out_features_lt is not None and rule.max_out_features_lt <= 0)
            or not _is_power_of_2(cfg.block_m)
            or not _is_power_of_2(cfg.block_n)
            or cfg.block_k not in (64, 128)
            or (cfg.num_warps, cfg.warps_m) not in _VALID_WMMA_WARP_SHAPES
            or cfg.block_m < 16 * cfg.warps_m
            or cfg.block_n < max(16, 4 * cfg.num_warps)
            or cfg.num_stages not in (1, 2)
            or (rule.div128 is not False and cfg.block_k == 64 and cfg.num_stages > 1)
            or lds_bytes > _RDNA4_LDS_CAP_BYTES
            or cfg.group_m < 0
        ):
            raise ValueError(f"{label}: invalid AmdGemmTileRule {rule}")
    last = gm.rules[-1]
    if last.max_rows is not None or last.div128 is not None or last.max_out_features_lt is not None:
        raise ValueError(f"{label}: gemm.rules must end with an unconditional catch-all rule")

    sc = tuning.scratch
    if (
        sc.default_bytes <= 0
        or sc.large_bytes < sc.default_bytes
        or sc.large_min_in_features < 0
        or (sc.large_min_rows is not None and sc.large_min_rows <= 0)
    ):
        raise ValueError(f"{label}: invalid scratch budget {sc}")


TUNING_DATA_PATH = Path(__file__).with_name("tuning.json")
ARCH_TUNINGS: Mapping[str, AmdArchTuning] = load_arch_tunings(TUNING_DATA_PATH, AmdArchTuning)


def resolve_arch_tuning(target: AcceleratorTarget) -> AmdArchTuning | None:
    """Resolve the per-GPU AMD tuning table for ``target``, or ``None`` if unsupported."""
    if target.is_hip_architecture("gfx1200"):
        return ARCH_TUNINGS["gfx1200"]
    if target.is_hip_architecture("gfx1201"):
        return ARCH_TUNINGS["gfx1201"]
    return None


def match_gemv_max_rows(
    tuning: AmdArchTuning,
    *,
    out_features: int,
    in_features: int,
    block_size: int,
) -> int:
    """Resolve the AMD W8A8 GEMV vs WMMA GEMM batch-size boundary."""
    for rule in tuning.gemv.rules:
        if (
            rule.block_size == block_size
            and out_features >= rule.min_out_features
            and (rule.max_in_features is None or in_features <= rule.max_in_features)
        ):
            return rule.cfg.max_rows
    return tuning.gemv.max_rows


def match_gemm_tile(
    tuning: AmdArchTuning,
    *,
    rows: int,
    block_size: int,
    out_features: int,
) -> AmdGemmTileConfig:
    """Match the first AMD LDS W8A8 WMMA tile config for ``(rows, block_size, out_features)``."""
    div128 = block_size % 128 == 0
    for rule in tuning.gemm.rules:
        if (
            (rule.max_rows is None or rows <= rule.max_rows)
            and (rule.div128 is None or rule.div128 == div128)
            and (rule.max_out_features_lt is None or out_features < rule.max_out_features_lt)
        ):
            return rule.cfg
    return tuning.gemm.rules[-1].cfg


__all__ = [
    "ARCH_TUNINGS",
    "TUNING_DATA_PATH",
    "AmdArchTuning",
    "AmdGemmTileConfig",
    "AmdGemmTileRule",
    "AmdGemmTuning",
    "AmdGemvBoundaryConfig",
    "AmdGemvMaxRowsRule",
    "AmdGemvTuning",
    "AmdScratchTuning",
    "match_gemm_tile",
    "match_gemv_max_rows",
    "resolve_arch_tuning",
    "validate_tuning",
]
