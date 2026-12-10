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


@dataclass(frozen=True, slots=True)
class AmdGemvBoundaryConfig:
    """Static batch-size crossover leaf for AMD INT8 GEMV vs Gluon WMMA."""

    max_rows: int


@dataclass(frozen=True, slots=True)
class AmdGemvMaxRowsRule:
    """First-match rule narrowing the AMD INT8 GEMV vs Gluon WMMA batch crossover."""

    block_size: int
    cfg: AmdGemvBoundaryConfig
    max_in_features: int | None = None
    min_out_features: int = 0


@dataclass(frozen=True, slots=True)
class AmdInt8GemvTuning:
    """Static parameters and crossover rule table for AMD wave32 INT8 GEMV."""

    rules: tuple[AmdGemvMaxRowsRule, ...]
    max_rows: int = 8
    unroll_k: int = 2
    wave_grid_pad_offset: int = 256
    wide_m_max_pad_n: int = 4352


@dataclass(frozen=True, slots=True)
class AmdGluonTileConfig:
    """Static tile leaf knobs for AMD Gluon LDS W8A8 WMMA."""

    block_m: int
    block_n: int
    warps_m: int
    num_warps: int
    block_k: int
    num_stages: int
    evict_b: bool
    group_m: int


@dataclass(frozen=True, slots=True)
class AmdGluonTileRule:
    """First-match tile rule for AMD Gluon LDS W8A8 WMMA."""

    cfg: AmdGluonTileConfig
    max_rows: int | None = None
    div128: bool | None = None
    max_out_features_lt: int | None = None


@dataclass(frozen=True, slots=True)
class AmdGluonTuning:
    """Static parameters and tile rule table for AMD Gluon LDS W8A8 WMMA."""

    rules: tuple[AmdGluonTileRule, ...]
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

    int8_gemv: AmdInt8GemvTuning
    gluon: AmdGluonTuning
    scratch: AmdScratchTuning


def _is_power_of_2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def validate_tuning(tuning: AmdArchTuning, *, arch: str | None = None) -> None:
    """Validate physical, ABI, and table-completeness invariants for an AMD tuning table."""
    label = arch or "amd"
    ig = tuning.int8_gemv
    if (
        not 1 <= ig.max_rows <= 8
        or ig.unroll_k <= 0
        or ig.wave_grid_pad_offset < 0
        or ig.wide_m_max_pad_n < 0
    ):
        raise ValueError(f"{label}: invalid int8_gemv bounds: {ig}")
    for rule in ig.rules:
        if (
            rule.block_size not in _VALID_BLOCK_SIZES
            or not 1 <= rule.cfg.max_rows <= ig.max_rows
            or rule.min_out_features < 0
            or (rule.max_in_features is not None and rule.max_in_features <= 0)
        ):
            raise ValueError(f"{label}: int8_gemv.rules entry out of bounds: {rule}")

    g = tuning.gluon
    if (
        g.max_rows <= ig.max_rows
        or g.splitk_max < 1
        or g.splitk_max_rows < 0
        or g.splitk_min_in_features < 0
        or g.splitk_min_blocks_per_row <= 0
        or g.splitk_target_warps_per_sm <= 0
        or not g.rules
    ):
        raise ValueError(f"{label}: invalid gluon bounds or empty rules: {g}")
    for rule in g.rules:
        cfg = rule.cfg
        if (
            not _is_power_of_2(cfg.block_m)
            or not _is_power_of_2(cfg.block_n)
            or cfg.block_k not in (64, 128)
            or not _is_power_of_2(cfg.warps_m)
            or not _is_power_of_2(cfg.num_warps)
            or cfg.warps_m > cfg.num_warps
            or cfg.num_warps > 32
            or cfg.num_stages <= 0
            or cfg.group_m < 0
        ):
            raise ValueError(f"{label}: invalid AmdGluonTileRule {rule}")
    last = g.rules[-1]
    if last.max_rows is not None or last.div128 is not None or last.max_out_features_lt is not None:
        raise ValueError(f"{label}: gluon.rules must end with an unconditional catch-all rule")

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
    """Resolve the AMD INT8 GEMV vs Gluon W8A8 batch-size boundary."""
    for rule in tuning.int8_gemv.rules:
        if (
            rule.block_size == block_size
            and out_features >= rule.min_out_features
            and (rule.max_in_features is None or in_features <= rule.max_in_features)
        ):
            return rule.cfg.max_rows
    return tuning.int8_gemv.max_rows


def match_gluon_tile(
    tuning: AmdArchTuning,
    *,
    rows: int,
    block_size: int,
    out_features: int,
) -> AmdGluonTileConfig:
    """Match the first AMD Gluon LDS W8A8 tile config for ``(rows, block_size, out_features)``."""
    div128 = block_size % 128 == 0
    for rule in tuning.gluon.rules:
        if (
            (rule.max_rows is None or rows <= rule.max_rows)
            and (rule.div128 is None or rule.div128 == div128)
            and (rule.max_out_features_lt is None or out_features < rule.max_out_features_lt)
        ):
            return rule.cfg
    return tuning.gluon.rules[-1].cfg


__all__ = [
    "ARCH_TUNINGS",
    "TUNING_DATA_PATH",
    "AmdArchTuning",
    "AmdGemvBoundaryConfig",
    "AmdGemvMaxRowsRule",
    "AmdGluonTileConfig",
    "AmdGluonTileRule",
    "AmdGluonTuning",
    "AmdInt8GemvTuning",
    "AmdScratchTuning",
    "match_gemv_max_rows",
    "match_gluon_tile",
    "resolve_arch_tuning",
    "validate_tuning",
]
