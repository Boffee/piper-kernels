"""Stdlib-only JSON IO, inheritance merge, and serialization for V2 closed tuning tables."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import MISSING, fields, is_dataclass
from pathlib import Path
from typing import Any

from .configs import TraitTable, format_trait_key

_RESERVED_ARCH_KEYS = frozenset({"inherits", "provenance"})


def _validate_entry_metadata(arch: str, entry: Mapping[str, Any], location: Path) -> None:
    if "provenance" in entry and not isinstance(entry["provenance"], Mapping):
        raise ValueError(f"{location.name}:{arch}.provenance must be a JSON object")


def read_raw_tuning_tables(source: Path) -> dict[str, dict[str, Any]]:
    """Read raw per-arch JSON entries from ``tuning.json`` or a ``tuning/`` directory."""
    if source.is_dir():
        tables: dict[str, dict[str, Any]] = {}
        for path in sorted(source.glob("*.json")):
            raw = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                raise ValueError(f"Expected JSON object in {path}, got {type(raw).__name__}")
            _validate_entry_metadata(path.stem, raw, path)
            tables[path.stem] = raw
        if not tables:
            raise ValueError(f"No *.json tuning files found in {source}")
        return tables
    if not source.is_file():
        raise FileNotFoundError(f"Tuning data path not found: {source}")
    raw_root = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(raw_root, dict) or not raw_root:
        raise ValueError(f"Expected non-empty JSON object in {source}")
    out: dict[str, dict[str, Any]] = {}
    for arch, entry in raw_root.items():
        if not isinstance(arch, str) or not isinstance(entry, dict):
            raise ValueError(f"Invalid arch entry {arch!r} in {source}")
        _validate_entry_metadata(arch, entry, source)
        out[arch] = entry
    return out


def _merge_stage_value(base: object, override: object) -> object:
    """Merge one stage override without deep-merging inside leaf config dicts.

    Leaf configs and ``WaveSchedule`` replace wholesale so omitted default fields never
    inherit stale non-default values from a parent arch. ``TraitTable`` stages merge
    per-entry keys when traits match while replacing each leaf entry dict wholesale.
    """
    if (
        isinstance(base, Mapping)
        and isinstance(override, Mapping)
        and isinstance(base.get("entries"), Mapping)
        and isinstance(override.get("entries"), Mapping)
        and ("traits" not in override or override["traits"] == base.get("traits"))
    ):
        merged_table = dict(base)
        merged_entries = {**base["entries"], **override["entries"]}
        merged_table["entries"] = merged_entries
        for extra_key, extra_val in override.items():
            if extra_key != "entries":
                merged_table[extra_key] = extra_val
        return merged_table
    return override


def resolve_raw_tuning(
    raw_tables: Mapping[str, Mapping[str, Any]],
    arch: str,
    *,
    _stack: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Resolve ``"inherits"`` chains for ``arch`` with cycle checks (never copying provenance)."""
    if arch in _stack:
        raise ValueError(f"Cyclic tuning inheritance detected: {' -> '.join((*_stack, arch))}")
    if arch not in raw_tables:
        raise KeyError(f"Unknown tuning architecture {arch!r} (available: {sorted(raw_tables)})")
    entry = raw_tables[arch]
    parent = entry.get("inherits")
    if parent is None:
        return {k: v for k, v in entry.items() if k not in _RESERVED_ARCH_KEYS}
    if not isinstance(parent, str):
        raise ValueError(f"{arch!r}.inherits must be a string arch name, got {parent!r}")
    merged = resolve_raw_tuning(raw_tables, parent, _stack=(*_stack, arch))
    for key, val in entry.items():
        if key not in _RESERVED_ARCH_KEYS:
            merged[key] = _merge_stage_value(merged[key], val) if key in merged else val
    return merged


def _parse_leaf_field(type_expr: object, value: object, *, path: str) -> object:
    if type_expr == "int":
        if type(value) is not int:
            raise ValueError(f"{path}: expected int, got {value!r}")
        return value
    if type_expr == "int | None":
        if value is not None and type(value) is not int:
            raise ValueError(f"{path}: expected int | None, got {value!r}")
        return value
    if type_expr == "str | None":
        if value is not None and type(value) is not str:
            raise ValueError(f"{path}: expected str | None, got {value!r}")
        return value
    raise ValueError(f"{path}: unsupported closed leaf field type {type_expr!r}")


def deserialize_leaf[LeafT](dc_cls: type[LeafT], data: object, *, path: str) -> LeafT:
    """Strictly deserialize a flat JSON object into one closed L0 leaf config dataclass."""
    if not isinstance(data, Mapping):
        raise ValueError(f"{path}: expected JSON object for {dc_cls.__name__}, got {data!r}")
    dc_fields = fields(dc_cls)  # type: ignore[arg-type]
    valid_names = {f.name for f in dc_fields}
    extra = set(data) - valid_names
    if extra:
        raise ValueError(
            f"{path}: unknown field(s) {sorted(extra)} for {dc_cls.__name__} "
            f"(valid: {sorted(valid_names)})"
        )
    kwargs: dict[str, object] = {}
    for f in dc_fields:
        if f.name in data:
            kwargs[f.name] = _parse_leaf_field(f.type, data[f.name], path=f"{path}.{f.name}")
        elif f.default is MISSING and f.default_factory is MISSING:
            raise ValueError(f"{path}: missing required field {f.name!r} for {dc_cls.__name__}")
    return dc_cls(**kwargs)


def serialize_tuning_value(value: object) -> object:
    """Serialize closed L0 tuning values to minimal JSON-compatible data (omitting defaults)."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, TraitTable):
        return {
            "traits": list(value.traits),
            "entries": {
                format_trait_key(value.traits, k): serialize_tuning_value(v)
                for k, v in value.entries.items()
            },
        }
    if isinstance(value, (tuple, list)):
        return [serialize_tuning_value(elem) for elem in value]
    if isinstance(value, Mapping):
        return {str(k): serialize_tuning_value(v) for k, v in value.items()}
    if is_dataclass(value) and not isinstance(value, type):
        out: dict[str, object] = {}
        for f in fields(value):
            if not f.init:
                continue
            val = getattr(value, f.name)
            if f.default is not MISSING and val == f.default:
                continue
            out[f.name] = serialize_tuning_value(val)
        return out
    raise TypeError(f"Unsupported value for V2 tuning serialization: {value!r}")


__all__ = [
    "deserialize_leaf",
    "read_raw_tuning_tables",
    "resolve_raw_tuning",
    "serialize_tuning_value",
]
