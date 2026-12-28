"""Closed Layer 0 GPU kernel tuning configuration and selection container types.

Every V2 vendor ``tuning.py`` module composes its per-GPU ``ArchTuning`` exclusively from
these six closed L0 types (plus :class:`WaveTile` as the element type of
:class:`WaveSchedule`), keeping kernel launch hyperparameters separate from scheduling
cost-model metadata and preventing ad-hoc rule tables.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

# Fixed-point micro-unit scale for WaveSchedule costs so runtime tile selection uses pure
# integer arithmetic (zero math.sqrt / float reads, zero Dynamo SymFloat restarts).
WAVE_COST_SCALE = 1_000_000

MAX_WAVE_SCHEDULE_TILES = 8

# Closed allowlist of compile-time structural trait names permitted as TraitTable keys.
# Runtime tensor dimensions (m, n, k, rows, cols, tokens, seq_len, batch) are forbidden.
ALLOWED_TRAIT_NAMES: frozenset[str] = frozenset(
    {
        "bits_per_weight",
        "block_size",
        "dtype",
        "epilogue",
        "head_dim",
    }
)

type TraitValue = int | str | bool


@dataclass(frozen=True, slots=True)
class BlockConfig:
    """Closed L0 1-D threadblock/CTA kernel configuration."""

    block_size: int
    num_warps: int
    num_stages: int = 1
    maxnreg: int | None = None
    variant: str | None = None


@dataclass(frozen=True, slots=True)
class TileConfig:
    """Closed L0 2-D/3-D tiled Triton kernel configuration."""

    block_m: int
    block_n: int
    block_k: int = 0
    num_warps: int = 4
    num_stages: int = 2
    group_size_m: int = 0
    maxnreg: int | None = None
    variant: str | None = None


@dataclass(frozen=True, slots=True)
class WarpTileConfig:
    """Closed L0 2-D/3-D Gluon explicit warp-partitioned kernel configuration."""

    block_m: int
    block_n: int
    block_k: int
    warps_m: int
    warps_n: int
    num_stages: int = 1
    group_size_m: int = 0
    maxnreg: int | None = None
    variant: str | None = None

    @property
    def num_warps(self) -> int:
        """Total warps per CTA derived from the explicit warp grid."""
        return self.warps_m * self.warps_n


type LeafConfig = BlockConfig | TileConfig | WarpTileConfig
type TileLike = TileConfig | WarpTileConfig


def format_trait_key(traits: tuple[str, ...], values: tuple[TraitValue, ...]) -> str:
    """Serialize a canonical trait tuple to a JSON key (e.g. ``'head_dim=128'``)."""
    if len(traits) != len(values):
        raise ValueError(f"Trait key length mismatch: traits={traits!r}, values={values!r}")
    parts: list[str] = []
    for name, val in zip(traits, values, strict=True):
        encoded = ("true" if val else "false") if isinstance(val, bool) else str(val)
        parts.append(f"{name}={encoded}")
    return ",".join(parts)


def parse_trait_key(traits: tuple[str, ...], raw_key: str) -> tuple[TraitValue, ...]:
    """Parse a canonical JSON trait key back into a typed ``(val, ...)`` tuple."""
    parts = raw_key.split(",")
    if len(parts) != len(traits):
        raise ValueError(
            f"Trait key {raw_key!r} has {len(parts)} fields, expected {len(traits)} for {traits!r}"
        )
    values: list[TraitValue] = []
    for expected_name, part in zip(traits, parts, strict=True):
        name, sep, raw_val = part.partition("=")
        if not sep or name != expected_name or not raw_val:
            raise ValueError(
                f"Trait key {raw_key!r} segment {part!r} must have form '{expected_name}=<value>'"
            )
        if raw_val == "true":
            values.append(True)
        elif raw_val == "false":
            values.append(False)
        elif raw_val.isascii() and (
            raw_val.isdigit() or (raw_val.startswith("-") and raw_val[1:].isdigit())
        ):
            values.append(int(raw_val))
        else:
            values.append(raw_val)
    return tuple(values)


@dataclass(frozen=True, slots=True)
class TraitTable[ConfigT: (BlockConfig, TileConfig, WarpTileConfig)]:
    """Compile-time structural trait lookup table (never keyed on runtime shapes)."""

    traits: tuple[str, ...]
    entries: Mapping[tuple[TraitValue, ...], ConfigT]

    def __post_init__(self) -> None:
        if not self.traits or len(set(self.traits)) != len(self.traits):
            raise ValueError(
                f"TraitTable.traits must be non-empty unique names, got {self.traits!r}"
            )
        unknown = set(self.traits) - ALLOWED_TRAIT_NAMES
        if unknown:
            raise ValueError(
                f"TraitTable traits {sorted(unknown)} are not allowed compile-time traits "
                f"(allowed: {sorted(ALLOWED_TRAIT_NAMES)})"
            )
        if not self.entries:
            raise ValueError("TraitTable.entries must be non-empty")
        for key in self.entries:
            if len(key) != len(self.traits):
                raise ValueError(
                    f"TraitTable key {key!r} length does not match traits {self.traits!r}"
                )
        if not isinstance(self.entries, MappingProxyType):
            object.__setattr__(self, "entries", MappingProxyType(dict(self.entries)))

    def select(self, **trait_values: TraitValue) -> ConfigT:
        """Return the configuration matching ``trait_values`` exactly."""
        if set(trait_values) != set(self.traits):
            raise KeyError(
                f"TraitTable.select expects traits {self.traits!r}, got {tuple(trait_values)!r}"
            )
        key = tuple(trait_values[name] for name in self.traits)
        try:
            return self.entries[key]
        except KeyError as exc:
            formatted = format_trait_key(self.traits, key)
            raise KeyError(f"No TraitTable entry for {formatted!r}") from exc


def analytical_wave_cost(tile: TileLike, min_area: int) -> float:
    """Return the deterministic roofline wave-cost prior ``sqrt(area / min_area)``."""
    if min_area <= 0:
        raise ValueError(f"min_area must be positive, got {min_area!r}")
    return math.sqrt((tile.block_m * tile.block_n) / min_area)


def _scale_wave_cost(value: object, *, allow_zero: bool = False) -> int | None:
    """Scale a finite numeric cost to ``WAVE_COST_SCALE`` micro-units (or ``None`` if unset/bad)."""
    if value is None or isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    val = float(value)
    if not (val < float("inf")):
        return None
    if allow_zero:
        return round(val * WAVE_COST_SCALE) if val >= 0.0 else None
    return max(1, round(val * WAVE_COST_SCALE)) if val > 0.0 else None


@dataclass(frozen=True, slots=True)
class WaveTile[TileT: (TileConfig, WarpTileConfig)]:
    """One zero-spill tile paired with optional measured 2-term hardware cost parameters."""

    config: TileT
    wave_cost: float | None = None
    cta_cost: float | None = None
    split_slope: float | None = None
    _scaled_wave_cost: int | None = field(init=False, repr=False, compare=False)
    _scaled_cta_cost: int | None = field(init=False, repr=False, compare=False)
    _scaled_split_slope: int | None = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_scaled_wave_cost", _scale_wave_cost(self.wave_cost))
        object.__setattr__(self, "_scaled_cta_cost", _scale_wave_cost(self.cta_cost))
        object.__setattr__(
            self, "_scaled_split_slope", _scale_wave_cost(self.split_slope, allow_zero=True)
        )


@dataclass(frozen=True, slots=True)
class WaveSchedule[TileT: (TileConfig, WarpTileConfig)]:
    """Zero-spill 2-D tile schedule selected by hardware occupancy-wave cost."""

    tiles: tuple[WaveTile[TileT], ...]
    k_ref: int | None = None
    split_fixed: float | None = None
    _scaled_costs: tuple[int, ...] = field(init=False, repr=False, compare=False)
    _has_two_term: bool = field(init=False, repr=False, compare=False)
    _scaled_split_fixed: int | None = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        areas = [
            e.config.block_m * e.config.block_n
            for e in self.tiles
            if isinstance(e, WaveTile) and isinstance(e.config, (TileConfig, WarpTileConfig))
        ]
        min_area = min((a for a in areas if a > 0), default=1)
        costs: list[int] = []
        has_cta = False
        for entry in self.tiles:
            if not isinstance(entry, WaveTile) or not isinstance(
                entry.config, (TileConfig, WarpTileConfig)
            ):
                costs.append(0)
                continue
            if entry._scaled_cta_cost is not None:
                has_cta = True
            area = entry.config.block_m * entry.config.block_n
            if entry.wave_cost is None:
                wc_scaled = (
                    max(1, round(analytical_wave_cost(entry.config, min_area) * WAVE_COST_SCALE))
                    if area > 0
                    else 0
                )
            else:
                wc_scaled = entry._scaled_wave_cost or 0
            costs.append(wc_scaled)
        object.__setattr__(self, "_scaled_costs", tuple(costs))
        object.__setattr__(self, "_has_two_term", self.k_ref is not None or has_cta)
        object.__setattr__(
            self, "_scaled_split_fixed", _scale_wave_cost(self.split_fixed, allow_zero=True)
        )

    @property
    def has_two_term_costs(self) -> bool:
        """Return True when this schedule carries calibrated 2-term hardware costs (Dynamo-safe)."""
        return self._has_two_term


@dataclass(frozen=True, slots=True)
class DispatchThreshold:
    """Strictly allowlisted scalar crossover threshold (``None`` = unbounded / always enabled)."""

    limit: int | None

    @property
    def enabled(self) -> bool:
        """Return ``True`` when the gated fast path can activate (``limit is None`` or ``> 0``)."""
        return self.limit is None or self.limit > 0

    def allows(self, value: int, *, min_value: int = 1) -> bool:
        """Return ``True`` when enabled and ``value`` falls within ``[min_value, limit]``."""
        limit = self.limit
        if limit is None:
            return value >= min_value
        return limit > 0 and min_value <= value <= limit


CLOSED_TUNING_TYPES: tuple[type[Any], ...] = (
    BlockConfig,
    TileConfig,
    WarpTileConfig,
    TraitTable,
    WaveSchedule,
    DispatchThreshold,
)

__all__ = [
    "ALLOWED_TRAIT_NAMES",
    "CLOSED_TUNING_TYPES",
    "MAX_WAVE_SCHEDULE_TILES",
    "WAVE_COST_SCALE",
    "BlockConfig",
    "DispatchThreshold",
    "LeafConfig",
    "TileConfig",
    "TileLike",
    "TraitTable",
    "TraitValue",
    "WarpTileConfig",
    "WaveSchedule",
    "WaveTile",
    "analytical_wave_cost",
    "format_trait_key",
    "parse_trait_key",
]
