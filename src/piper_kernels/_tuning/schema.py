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
    waves_per_eu_values: tuple[int | None, ...] = (None,)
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
    waves_per_eu_values: tuple[int | None, ...] = (None,)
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
    warps_k_values: tuple[int, ...] = (1,)
    num_stages_values: tuple[int, ...] = (1,)
    group_size_m_values: tuple[int, ...] = (0,)
    maxnreg_values: tuple[int | None, ...] = (None,)
    waves_per_eu_values: tuple[int | None, ...] = (None,)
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

    def validate(self, schedule: object, *, arch: str | None = None, label: str = "tuning") -> None:
        if not isinstance(schedule, WaveSchedule):
            raise ValueError(f"{label}: expected WaveSchedule, got {type(schedule).__name__}")
        tiles = schedule.tiles
        if not tiles:
            raise ValueError(f"{label}: WaveSchedule must be non-empty")
        if len(tiles) > self.max_tiles:
            raise ValueError(f"{label}: WaveSchedule has {len(tiles)} tiles (max {self.max_tiles})")
        seen: set[tuple[str | None, int, int]] = set()
        measured_costs: list[float] = []
        omitted_count = 0
        for idx, entry in enumerate(tiles):
            if not isinstance(entry, WaveTile):
                raise ValueError(f"{label}.tiles[{idx}]: expected WaveTile")
            cfg = entry.config
            self.tile.validate(cfg, arch=arch, label=f"{label}.tiles[{idx}]")
            key = (cfg.variant, cfg.block_m, cfg.block_n)
            if key in seen:
                raise ValueError(f"{label}: duplicate WaveSchedule tile shape {key}")
            seen.add(key)
            if entry.wave_cost is None:
                omitted_count += 1
            else:
                cost = entry.wave_cost
                if (
                    type(cost) is bool
                    or not isinstance(cost, (int, float))
                    or not (0.0 < cost < float("inf"))
                ):
                    raise ValueError(
                        f"{label}.tiles[{idx}]: wave_cost must be finite and positive, got {cost!r}"
                    )
                measured_costs.append(float(cost))
        if measured_costs and omitted_count:
            raise ValueError(
                f"{label}: WaveSchedule cannot mix measured wave_cost entries with None entries"
            )
        if measured_costs and abs(min(measured_costs) - 1.0) > _WAVE_COST_BASELINE_TOL:
            raise ValueError(
                f"{label}: minimum measured wave_cost must be normalized to 1.0, "
                f"got {min(measured_costs)!r}"
            )

    def deserialize(self, data: object, *, path: str) -> WaveSchedule[Any]:
        if not isinstance(data, Mapping):
            raise ValueError(f"{path}: expected JSON object for WaveSchedule, got {data!r}")
        extra = set(data) - {"tiles"}
        if extra:
            raise ValueError(f"{path}: unknown WaveSchedule field(s) {sorted(extra)}")
        raw_tiles = data.get("tiles")
        if not isinstance(raw_tiles, list):
            raise ValueError(f"{path}.tiles: expected JSON list, got {type(raw_tiles).__name__}")
        parsed: list[WaveTile[Any]] = []
        for idx, elem in enumerate(raw_tiles):
            elem_path = f"{path}.tiles[{idx}]"
            if not isinstance(elem, Mapping):
                raise ValueError(f"{elem_path}: expected JSON object for WaveTile, got {elem!r}")
            elem_extra = set(elem) - {"config", "wave_cost"}
            if elem_extra:
                raise ValueError(f"{elem_path}: unknown WaveTile field(s) {sorted(elem_extra)}")
            if "config" not in elem:
                raise ValueError(f"{elem_path}: missing required field 'config'")
            cfg = self.tile.deserialize(elem["config"], path=f"{elem_path}.config")
            raw_cost = elem.get("wave_cost")
            if raw_cost is not None and (
                type(raw_cost) is bool or not isinstance(raw_cost, (int, float))
            ):
                raise ValueError(f"{elem_path}.wave_cost: expected float, got {raw_cost!r}")
            parsed.append(
                WaveTile(
                    config=cast(Any, cfg), wave_cost=None if raw_cost is None else float(raw_cost)
                )
            )
        return WaveSchedule(tiles=tuple(parsed))


@dataclass(frozen=True, slots=True)
class ThresholdSpec:
    """Declarative bounds and sweep grid for :class:`DispatchThreshold`."""

    min_limit: int = 0
    max_limit: int | None = None
    candidate_limits: tuple[int, ...] = ()
    extra_check: ExtraCheck[DispatchThreshold] | None = None

    def validate(self, cfg: object, *, arch: str | None = None, label: str = "tuning") -> None:
        if not isinstance(cfg, DispatchThreshold):
            raise ValueError(f"{label}: expected DispatchThreshold, got {type(cfg).__name__}")
        if type(cfg.limit) is not int or cfg.limit < self.min_limit:
            raise ValueError(f"{label}: limit must be int >= {self.min_limit}, got {cfg.limit!r}")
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


@dataclass(frozen=True, slots=True)
class TuningSchema[ArchT]:
    """Single-source schema binding an ``ArchTuning`` dataclass to per-stage ``StageSpec``s."""

    arch_type: type[ArchT]
    stages: Mapping[str, StageSpec]
    supported_archs: tuple[str, ...]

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

    def validate_raw_provenance(self, raw_entry: Mapping[str, Any], *, arch: str) -> None:
        """Enforce measured vs. analytical ``wave_cost`` discipline on raw JSON entries."""
        for stage_name, spec in self.stages.items():
            if not isinstance(spec, WaveScheduleSpec):
                continue
            measured = _stage_is_autotuned(raw_entry, stage_name)
            raw_stage = raw_entry.get(stage_name)
            if raw_stage is None:
                if measured:
                    raise ValueError(
                        f"{arch}.{stage_name}: provenance claims 'autotuned' on an inherited "
                        "WaveSchedule stage that is not defined on this arch"
                    )
                continue
            if not isinstance(raw_stage, Mapping):
                continue
            raw_tiles = raw_stage.get("tiles")
            if not isinstance(raw_tiles, list):
                continue
            for idx, raw_tile in enumerate(raw_tiles):
                if not isinstance(raw_tile, Mapping):
                    continue
                has_cost = "wave_cost" in raw_tile and raw_tile["wave_cost"] is not None
                if measured and not has_cost:
                    raise ValueError(
                        f"{arch}.{stage_name}.tiles[{idx}]: autotuned WaveSchedule tile must "
                        "record measured wave_cost"
                    )
                if not measured and has_cost:
                    raise ValueError(
                        f"{arch}.{stage_name}.tiles[{idx}]: unmeasured/manual WaveSchedule must "
                        "omit wave_cost (hand-guessed costs are forbidden; use analytical prior)"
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
