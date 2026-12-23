"""Layer 0 stdlib-only closed-vocabulary tuning schemas, schedules, and JSON loader."""

from __future__ import annotations

from .configs import (
    ALLOWED_TRAIT_NAMES,
    CLOSED_TUNING_TYPES,
    MAX_WAVE_SCHEDULE_TILES,
    BlockConfig,
    DispatchThreshold,
    LeafConfig,
    TileConfig,
    TileLike,
    TraitTable,
    TraitValue,
    WarpTileConfig,
    WaveSchedule,
    WaveTile,
    format_trait_key,
    parse_trait_key,
)
from .io import (
    deserialize_leaf,
    read_raw_tuning_tables,
    resolve_raw_tuning,
    serialize_tuning_value,
)
from .schedule import (
    analytical_wave_cost,
    clamp_pow2_block_size,
    select_tile,
)
from .schema import (
    BlockSpec,
    ExtraCheck,
    LeafSpec,
    StageSpec,
    ThresholdSpec,
    TileSpec,
    TraitTableSpec,
    TuningSchema,
    WarpTileSpec,
    WaveScheduleSpec,
)

__all__ = [
    "ALLOWED_TRAIT_NAMES",
    "CLOSED_TUNING_TYPES",
    "MAX_WAVE_SCHEDULE_TILES",
    "BlockConfig",
    "BlockSpec",
    "DispatchThreshold",
    "ExtraCheck",
    "LeafConfig",
    "LeafSpec",
    "StageSpec",
    "ThresholdSpec",
    "TileConfig",
    "TileLike",
    "TileSpec",
    "TraitTable",
    "TraitTableSpec",
    "TraitValue",
    "TuningSchema",
    "WarpTileConfig",
    "WarpTileSpec",
    "WaveSchedule",
    "WaveScheduleSpec",
    "WaveTile",
    "analytical_wave_cost",
    "clamp_pow2_block_size",
    "deserialize_leaf",
    "format_trait_key",
    "parse_trait_key",
    "read_raw_tuning_tables",
    "resolve_raw_tuning",
    "select_tile",
    "serialize_tuning_value",
]
