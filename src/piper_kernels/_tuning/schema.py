"""Single-source declarative tuning schemas driving deserialization, validation, and autotuning."""

from __future__ import annotations

import itertools
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, ClassVar, cast

from .configs import (
    ALLOWED_TRAIT_NAMES,
    MAX_WAVE_SCHEDULE_TILES,
    BlockConfig,
    DispatchThreshold,
    LeafConfig,
    TileConfig,
    TraitTable,
    TraitValue,
    WarpTileConfig,
    WaveSchedule,
    WaveTile,
    format_trait_key,
    parse_trait_key,
)
from .io import deserialize_leaf, read_raw_tuning_tables, resolve_raw_tuning

_WAVE_COST_BASELINE_TOL = 1e-2
_WAVE_TILE_MEASURED_FIELDS: tuple[str, ...] = (
    "wave_cost",
    "cta_cost",
    "split_slope",
)
_WAVE_TILE_JSON_FIELDS: frozenset[str] = frozenset({"config", *_WAVE_TILE_MEASURED_FIELDS})
_WAVE_SCHEDULE_MEASURED_FIELDS: tuple[str, ...] = ("k_ref", "split_fixed")
_WAVE_SCHEDULE_JSON_FIELDS: frozenset[str] = frozenset({"tiles", *_WAVE_SCHEDULE_MEASURED_FIELDS})


def _check_opt_float(value: object, *, label: str, positive: bool) -> float | None:
    if value is None:
        return None
    if type(value) is bool or not isinstance(value, (int, float)):
        raise ValueError(f"{label}: expected float, got {value!r}")
    val = float(value)
    if not (abs(val) < float("inf")) or (val <= 0.0 if positive else val < 0.0):
        kind = "positive" if positive else "non-negative"
        raise ValueError(f"{label}: must be finite and {kind}, got {value!r}")
    return val


type ExtraCheck[CfgT] = Callable[[CfgT, str | None], None]


def _check_choice(value: object, allowed: Sequence[object], *, name: str, label: str) -> None:
    if not any(type(v) is type(value) and v == value for v in allowed):
        raise ValueError(f"{label}: invalid {name}={value!r} (allowed: {tuple(allowed)!r})")


class _LeafSpecBase[CfgT: (BlockConfig, TileConfig, WarpTileConfig)]:
    """Shared validation, search-space axes, candidate iteration, and JSON parsing."""

    __slots__ = ()
    config_cls: ClassVar[type[Any]]
    extra_check: ExtraCheck[CfgT] | None

    def axes(self) -> dict[str, tuple[Any, ...]]:
        """Return ``{config_field: allowed_values}`` mapping for validation and autotuning."""
        return {f.name: getattr(self, f"{f.name}_values") for f in fields(self.config_cls)}

    def validate(self, cfg: object, *, arch: str | None = None, label: str = "tuning") -> None:
        if not isinstance(cfg, self.config_cls):
            raise ValueError(
                f"{label}: expected {self.config_cls.__name__}, got {type(cfg).__name__}"
            )
        for name, allowed in self.axes().items():
            _check_choice(getattr(cfg, name), allowed, name=name, label=label)
        if self.extra_check is not None:
            self.extra_check(cast(CfgT, cfg), arch)

    def iter_candidates(self, *, arch: str | None = None) -> Iterator[CfgT]:
        axes = self.axes()
        names = tuple(axes)
        for combo in itertools.product(*axes.values()):
            cfg: CfgT = self.config_cls(**dict(zip(names, combo, strict=True)))
            if self.extra_check is not None:
                try:
                    self.extra_check(cfg, arch)
                except ValueError:
                    continue
            yield cfg

    def deserialize(self, data: object, *, path: str) -> CfgT:
        return cast(CfgT, deserialize_leaf(self.config_cls, data, path=path))


@dataclass(frozen=True, slots=True)
class BlockSpec(_LeafSpecBase[BlockConfig]):
    """Declarative search space and physical bounds for :class:`BlockConfig`."""

    config_cls: ClassVar[type[Any]] = BlockConfig

    block_size_values: tuple[int, ...]
    num_warps_values: tuple[int, ...]
    num_stages_values: tuple[int, ...] = (1,)
    maxnreg_values: tuple[int | None, ...] = (None,)
    variant_values: tuple[str | None, ...] = (None,)
    extra_check: ExtraCheck[BlockConfig] | None = None


@dataclass(frozen=True, slots=True)
class TileSpec(_LeafSpecBase[TileConfig]):
    """Declarative search space and physical bounds for :class:`TileConfig`."""

    config_cls: ClassVar[type[Any]] = TileConfig

    block_m_values: tuple[int, ...]
    block_n_values: tuple[int, ...]
    block_k_values: tuple[int, ...] = (0,)
    num_warps_values: tuple[int, ...] = (4,)
    num_stages_values: tuple[int, ...] = (2,)
    group_size_m_values: tuple[int, ...] = (0,)
    maxnreg_values: tuple[int | None, ...] = (None,)
    variant_values: tuple[str | None, ...] = (None,)
    extra_check: ExtraCheck[TileConfig] | None = None


@dataclass(frozen=True, slots=True)
class WarpTileSpec(_LeafSpecBase[WarpTileConfig]):
    """Declarative search space and physical bounds for :class:`WarpTileConfig`."""

    config_cls: ClassVar[type[Any]] = WarpTileConfig

    block_m_values: tuple[int, ...]
    block_n_values: tuple[int, ...]
    block_k_values: tuple[int, ...]
    warps_m_values: tuple[int, ...]
    warps_n_values: tuple[int, ...]
    num_stages_values: tuple[int, ...] = (1,)
    group_size_m_values: tuple[int, ...] = (0,)
    maxnreg_values: tuple[int | None, ...] = (None,)
    variant_values: tuple[str | None, ...] = (None,)
    extra_check: ExtraCheck[WarpTileConfig] | None = None


type LeafSpec = BlockSpec | TileSpec | WarpTileSpec


@dataclass(frozen=True, slots=True)
class TraitTableSpec:
    """Declarative complete key set and leaf bounds for :class:`TraitTable`."""

    traits: tuple[str, ...]
    keys: tuple[tuple[TraitValue, ...], ...]
    leaf: LeafSpec
    key_check: Callable[[tuple[TraitValue, ...], Any, str | None], None] | None = None

    def __post_init__(self) -> None:
        if not self.traits or len(set(self.traits)) != len(self.traits):
            raise ValueError(f"TraitTableSpec.traits must be unique non-empty: {self.traits!r}")
        unknown = set(self.traits) - ALLOWED_TRAIT_NAMES
        if unknown:
            raise ValueError(f"TraitTableSpec unknown traits {sorted(unknown)}")
        if not self.keys or len(set(self.keys)) != len(self.keys):
            raise ValueError("TraitTableSpec.keys must be non-empty unique tuples")
        for key in self.keys:
            if len(key) != len(self.traits):
                raise ValueError(f"TraitTableSpec key {key!r} mismatches traits {self.traits!r}")

    def validate(self, table: object, *, arch: str | None = None, label: str = "tuning") -> None:
        if not isinstance(table, TraitTable):
            raise ValueError(f"{label}: expected TraitTable, got {type(table).__name__}")
        if table.traits != self.traits:
            raise ValueError(f"{label}: traits {table.traits!r} != expected {self.traits!r}")
        expected_keys = set(self.keys)
        actual_keys = set(table.entries)
        if actual_keys != expected_keys:
            missing = sorted(expected_keys - actual_keys, key=str)
            extra = sorted(actual_keys - expected_keys, key=str)
            raise ValueError(
                f"{label}: TraitTable keys mismatch (missing={missing}, extra={extra})"
            )
        for key in self.keys:
            cfg = table.entries[key]
            self.leaf.validate(
                cfg, arch=arch, label=f"{label}[{format_trait_key(self.traits, key)}]"
            )
            if self.key_check is not None:
                self.key_check(key, cfg, arch)

    def iter_candidates(
        self, key: tuple[TraitValue, ...], *, arch: str | None = None
    ) -> Iterator[LeafConfig]:
        if key not in self.keys:
            raise KeyError(f"Unknown trait key {key!r} for traits {self.traits!r}")
        for cfg in self.leaf.iter_candidates(arch=arch):
            if self.key_check is not None:
                try:
                    self.key_check(key, cfg, arch)
                except ValueError:
                    continue
            yield cfg

    def deserialize(self, data: object, *, path: str) -> TraitTable[Any]:
        if not isinstance(data, Mapping):
            raise ValueError(f"{path}: expected JSON object for TraitTable, got {data!r}")
        extra = set(data) - {"traits", "entries"}
        if extra:
            raise ValueError(f"{path}: unknown TraitTable field(s) {sorted(extra)}")
        raw_traits = data.get("traits")
        if (
            not isinstance(raw_traits, list)
            or not raw_traits
            or not all(isinstance(t, str) for t in raw_traits)
        ):
            raise ValueError(f"{path}.traits: expected non-empty list of trait names")
        traits = tuple(raw_traits)
        raw_entries = data.get("entries")
        if not isinstance(raw_entries, Mapping) or not raw_entries:
            raise ValueError(f"{path}.entries: expected non-empty JSON object")
        entries: dict[tuple[TraitValue, ...], Any] = {}
        for raw_key, raw_cfg in raw_entries.items():
            if not isinstance(raw_key, str):
                raise ValueError(f"{path}.entries: key must be string, got {raw_key!r}")
            key = parse_trait_key(traits, raw_key)
            if key in entries:
                raise ValueError(f"{path}.entries: duplicate trait key {raw_key!r}")
            entries[key] = self.leaf.deserialize(raw_cfg, path=f"{path}.entries[{raw_key!r}]")
        return TraitTable(traits=traits, entries=MappingProxyType(entries))


@dataclass(frozen=True, slots=True)
class WaveScheduleSpec:
    """Declarative tile bounds and schedule invariants for :class:`WaveSchedule`."""

    tile: TileSpec | WarpTileSpec
    max_tiles: int = MAX_WAVE_SCHEDULE_TILES

    def _validate_tile_entry(
        self,
        entry: object,
        *,
        arch: str | None,
        tile_label: str,
        has_k_ref: bool,
    ) -> tuple[tuple[str | None, int, int], float | None, bool]:
        if not isinstance(entry, WaveTile):
            raise ValueError(f"{tile_label}: expected WaveTile")
        cfg = entry.config
        self.tile.validate(cfg, arch=arch, label=tile_label)
        wave_cost = _check_opt_float(
            entry.wave_cost, label=f"{tile_label}: wave_cost", positive=True
        )
        cta_cost = _check_opt_float(entry.cta_cost, label=f"{tile_label}: cta_cost", positive=True)
        if cta_cost is not None:
            if wave_cost is None:
                raise ValueError(f"{tile_label}: cta_cost requires measured wave_cost")
            if cta_cost < wave_cost:
                raise ValueError(
                    f"{tile_label}: cta_cost ({cta_cost!r}) must be >= wave_cost ({wave_cost!r})"
                )
        ss = _check_opt_float(entry.split_slope, label=f"{tile_label}: split_slope", positive=False)
        has_split = ss is not None
        if has_split and (not has_k_ref or wave_cost is None):
            raise ValueError(f"{tile_label}: split_slope requires k_ref and wave_cost")
        return (cfg.variant, cfg.block_m, cfg.block_n), wave_cost, has_split

    def validate(self, schedule: object, *, arch: str | None = None, label: str = "tuning") -> None:
        if not isinstance(schedule, WaveSchedule):
            raise ValueError(f"{label}: expected WaveSchedule, got {type(schedule).__name__}")
        tiles = schedule.tiles
        if not tiles:
            raise ValueError(f"{label}: WaveSchedule must be non-empty")
        if len(tiles) > self.max_tiles:
            raise ValueError(f"{label}: WaveSchedule has {len(tiles)} tiles (max {self.max_tiles})")
        if (schedule.k_ref is None) != (schedule.split_fixed is None):
            raise ValueError(f"{label}: k_ref and split_fixed must both be set or None")
        if schedule.k_ref is not None and (type(schedule.k_ref) is not int or schedule.k_ref <= 0):
            raise ValueError(f"{label}: k_ref must be a positive int, got {schedule.k_ref!r}")
        _check_opt_float(schedule.split_fixed, label=f"{label}: split_fixed", positive=False)
        seen: set[tuple[str | None, int, int]] = set()
        measured_costs: list[float] = []
        any_split = False
        for idx, entry in enumerate(tiles):
            key, cost, has_split = self._validate_tile_entry(
                entry,
                arch=arch,
                tile_label=f"{label}.tiles[{idx}]",
                has_k_ref=schedule.k_ref is not None,
            )
            if key in seen:
                raise ValueError(f"{label}: duplicate WaveSchedule tile shape {key}")
            seen.add(key)
            if cost is not None:
                measured_costs.append(cost)
            any_split = any_split or has_split
        for field_name in ("wave_cost", "cta_cost"):
            present = sum(getattr(e, field_name) is not None for e in tiles)
            if 0 < present < len(tiles):
                raise ValueError(
                    f"{label}: WaveSchedule cannot mix measured {field_name} entries with None"
                )
        if schedule.k_ref is not None and (not measured_costs or not any_split):
            raise ValueError(f"{label}: k_ref requires measured wave_cost and split_slope")
        if measured_costs and abs(min(measured_costs) - 1.0) > _WAVE_COST_BASELINE_TOL:
            raise ValueError(
                f"{label}: minimum measured wave_cost must be normalized to 1.0, "
                f"got {min(measured_costs)!r}"
            )

    def deserialize(self, data: object, *, path: str) -> WaveSchedule[Any]:
        if not isinstance(data, Mapping):
            raise ValueError(f"{path}: expected JSON object for WaveSchedule, got {data!r}")
        extra = set(data) - _WAVE_SCHEDULE_JSON_FIELDS
        if extra:
            raise ValueError(f"{path}: unknown WaveSchedule field(s) {sorted(extra)}")
        raw_k = data.get("k_ref")
        if raw_k is not None and type(raw_k) is not int:
            raise ValueError(f"{path}.k_ref: expected int, got {raw_k!r}")
        raw_sf = data.get("split_fixed")
        if raw_sf is not None and (type(raw_sf) is bool or not isinstance(raw_sf, (int, float))):
            raise ValueError(f"{path}.split_fixed: expected float, got {raw_sf!r}")
        raw_tiles = data.get("tiles")
        if not isinstance(raw_tiles, list):
            raise ValueError(f"{path}.tiles: expected JSON list, got {type(raw_tiles).__name__}")
        parsed: list[WaveTile[Any]] = []
        for idx, elem in enumerate(raw_tiles):
            elem_path = f"{path}.tiles[{idx}]"
            if not isinstance(elem, Mapping):
                raise ValueError(f"{elem_path}: expected JSON object for WaveTile, got {elem!r}")
            elem_extra = set(elem) - _WAVE_TILE_JSON_FIELDS
            if elem_extra:
                raise ValueError(f"{elem_path}: unknown WaveTile field(s) {sorted(elem_extra)}")
            if "config" not in elem:
                raise ValueError(f"{elem_path}: missing required field 'config'")
            cfg = self.tile.deserialize(elem["config"], path=f"{elem_path}.config")
            floats: dict[str, float | None] = {}
            for name in _WAVE_TILE_MEASURED_FIELDS:
                raw_v = elem.get(name)
                if raw_v is not None and (
                    type(raw_v) is bool or not isinstance(raw_v, (int, float))
                ):
                    raise ValueError(f"{elem_path}.{name}: expected float, got {raw_v!r}")
                floats[name] = None if raw_v is None else float(raw_v)
            parsed.append(WaveTile(config=cast(Any, cfg), **floats))
        return WaveSchedule(
            tiles=tuple(parsed),
            k_ref=raw_k,
            split_fixed=None if raw_sf is None else float(raw_sf),
        )


@dataclass(frozen=True, slots=True)
class ThresholdSpec:
    """Declarative domain and physical bounds for :class:`DispatchThreshold`."""

    min_limit: int = 0
    max_limit: int | None = None
    extra_check: ExtraCheck[DispatchThreshold] | None = None

    def __post_init__(self) -> None:
        if type(self.min_limit) is not int or self.min_limit < 0:
            raise ValueError(f"ThresholdSpec.min_limit must be int >= 0, got {self.min_limit!r}")
        if self.max_limit is not None and (
            type(self.max_limit) is not int or self.max_limit <= self.min_limit
        ):
            raise ValueError(
                f"ThresholdSpec.max_limit must be int > min_limit ({self.min_limit}), "
                f"got {self.max_limit!r}"
            )

    def validate(self, cfg: object, *, arch: str | None = None, label: str = "tuning") -> None:
        if not isinstance(cfg, DispatchThreshold):
            raise ValueError(f"{label}: expected DispatchThreshold, got {type(cfg).__name__}")
        if cfg.limit is None:
            if self.max_limit is not None:
                raise ValueError(
                    f"{label}: unbounded limit=None is forbidden when max_limit={self.max_limit}"
                )
        else:
            if type(cfg.limit) is not int or cfg.limit < self.min_limit:
                raise ValueError(
                    f"{label}: limit must be int >= {self.min_limit}, got {cfg.limit!r}"
                )
            if self.max_limit is not None and cfg.limit > self.max_limit:
                raise ValueError(f"{label}: limit must be <= {self.max_limit}, got {cfg.limit!r}")
        if self.extra_check is not None:
            self.extra_check(cfg, arch)

    def deserialize(self, data: object, *, path: str) -> DispatchThreshold:
        return deserialize_leaf(DispatchThreshold, data, path=path)


type StageSpec = (
    BlockSpec | TileSpec | WarpTileSpec | TraitTableSpec | WaveScheduleSpec | ThresholdSpec
)


def _stage_is_autotuned(raw_entry: Mapping[str, Any], stage_name: str) -> bool:
    prov = raw_entry.get("provenance")
    if not isinstance(prov, Mapping):
        return False
    stage_prov = prov.get(stage_name)
    if isinstance(stage_prov, Mapping):
        return stage_prov.get("source") == "autotuned"
    return prov.get("source") == "autotuned"


def _validate_raw_wave_stage_provenance(
    raw_stage: object,
    *,
    label: str,
    measured: bool,
) -> None:
    if raw_stage is None:
        if measured:
            raise ValueError(
                f"{label}: provenance claims 'autotuned' on an inherited "
                "WaveSchedule stage that is not defined on this arch"
            )
        return
    if not isinstance(raw_stage, Mapping):
        return
    if not measured:
        guessed_sched = [f for f in _WAVE_SCHEDULE_MEASURED_FIELDS if raw_stage.get(f) is not None]
        if guessed_sched:
            raise ValueError(
                f"{label}: unmeasured/manual WaveSchedule must omit {guessed_sched} "
                "(hand-guessed costs are forbidden; use analytical prior)"
            )
    raw_tiles = raw_stage.get("tiles")
    if not isinstance(raw_tiles, list):
        return
    for idx, raw_tile in enumerate(raw_tiles):
        if not isinstance(raw_tile, Mapping):
            continue
        if measured and raw_tile.get("wave_cost") is None:
            raise ValueError(
                f"{label}.tiles[{idx}]: autotuned WaveSchedule tile must record measured wave_cost"
            )
        if not measured:
            guessed = [f for f in _WAVE_TILE_MEASURED_FIELDS if raw_tile.get(f) is not None]
            if guessed:
                raise ValueError(
                    f"{label}.tiles[{idx}]: unmeasured/manual WaveSchedule must omit {guessed} "
                    "(hand-guessed costs are forbidden; use analytical prior)"
                )


@dataclass(frozen=True, slots=True)
class TuningSchema[ArchT]:
    """Single-source schema binding an ``ArchTuning`` dataclass to per-stage ``StageSpec``s."""

    arch_type: type[ArchT]
    stages: Mapping[str, StageSpec]
    supported_archs: tuple[str, ...]
    table_check: ExtraCheck[ArchT] | None = None

    def __post_init__(self) -> None:
        if not is_dataclass(self.arch_type):
            raise TypeError(f"TuningSchema.arch_type must be a dataclass, got {self.arch_type!r}")
        dc_fields = {f.name for f in fields(self.arch_type)}
        spec_fields = set(self.stages)
        if dc_fields != spec_fields:
            raise ValueError(
                f"{self.arch_type.__name__} fields {sorted(dc_fields)} != "
                f"TuningSchema.stages {sorted(spec_fields)}"
            )
        if not isinstance(self.stages, MappingProxyType):
            object.__setattr__(self, "stages", MappingProxyType(dict(self.stages)))

    def validate(self, table: ArchT, *, arch: str | None = None) -> None:
        """Validate every stage of ``table`` against its declarative :class:`StageSpec`."""
        if arch is not None and arch not in self.supported_archs:
            raise ValueError(
                f"Unsupported architecture {arch!r} (expected one of {self.supported_archs!r})"
            )
        if not isinstance(table, self.arch_type):
            raise ValueError(f"Expected {self.arch_type.__name__}, got {type(table).__name__}")
        arch_label = arch or self.arch_type.__name__
        for stage_name, spec in self.stages.items():
            spec.validate(
                getattr(table, stage_name),
                arch=arch,
                label=f"{arch_label}.{stage_name}",
            )
        if self.table_check is not None:
            self.table_check(table, arch)

    def validate_raw_provenance(self, raw_entry: Mapping[str, Any], *, arch: str) -> None:
        """Enforce measured vs. analytical ``wave_cost`` discipline on raw JSON entries."""
        for stage_name, spec in self.stages.items():
            if isinstance(spec, WaveScheduleSpec):
                _validate_raw_wave_stage_provenance(
                    raw_entry.get(stage_name),
                    label=f"{arch}.{stage_name}",
                    measured=_stage_is_autotuned(raw_entry, stage_name),
                )

    def deserialize_arch(
        self,
        raw_tables: Mapping[str, Mapping[str, Any]],
        arch: str,
        *,
        source_name: str = "tuning.json",
    ) -> ArchT:
        """Resolve ``"inherits"`` and strictly deserialize one architecture entry via ``SCHEMA``."""
        merged = resolve_raw_tuning(raw_tables, arch)
        path = f"{source_name}:{arch}"
        extra = set(merged) - set(self.stages)
        if extra:
            raise ValueError(
                f"{path}: unknown stage(s) {sorted(extra)} for {self.arch_type.__name__} "
                f"(valid: {sorted(self.stages)})"
            )
        kwargs: dict[str, object] = {}
        for stage_name, spec in self.stages.items():
            if stage_name not in merged:
                raise ValueError(
                    f"{path}: missing required stage {stage_name!r} for {self.arch_type.__name__}"
                )
            kwargs[stage_name] = spec.deserialize(merged[stage_name], path=f"{path}.{stage_name}")
        return self.arch_type(**kwargs)

    def load(self, source: Path) -> Mapping[str, ArchT]:
        """Load, deserialize, and validate all per-arch tuning tables and provenance."""
        raw_tables = read_raw_tuning_tables(source)
        loaded: dict[str, ArchT] = {}
        for arch, raw_entry in raw_tables.items():
            table = self.deserialize_arch(raw_tables, arch, source_name=source.name)
            self.validate(table, arch=arch)
            self.validate_raw_provenance(raw_entry, arch=arch)
            loaded[arch] = table
        return MappingProxyType(loaded)


__all__ = [
    "BlockSpec",
    "ExtraCheck",
    "LeafSpec",
    "StageSpec",
    "ThresholdSpec",
    "TileSpec",
    "TraitTableSpec",
    "TuningSchema",
    "WarpTileSpec",
    "WaveScheduleSpec",
]
