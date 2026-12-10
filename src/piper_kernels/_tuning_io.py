"""Layer 0 stdlib-only read-only loader for declarative JSON GPU tuning tables.

Separates human-owned typed schemas and scheduling math (``tuning.py``) from declarative
per-GPU data (``tuning.json`` or ``tuning/<arch>.json``). Supports recursive ``"inherits"``
overrides (without leaking ``"provenance"``), strict unknown-field and scalar type checks,
PEP 695 generic dataclasses / type aliases, and tagged config unions.
"""

from __future__ import annotations

import json
import types
import typing
from collections.abc import Mapping
from dataclasses import MISSING, fields, is_dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, cast

_RESERVED_ARCH_KEYS = frozenset({"inherits", "provenance"})


def _validate_entry_metadata(arch: str, entry: Mapping[str, Any], location: Path) -> None:
    if "provenance" in entry and not isinstance(entry["provenance"], Mapping):
        raise ValueError(f"{location.name}:{arch}.provenance must be a JSON object")


def read_raw_tuning_tables(source: Path) -> dict[str, dict[str, Any]]:
    """Read raw per-arch JSON entries from either ``tuning.json`` or a ``tuning/`` directory."""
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


def _deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = dict(base)
    for key, val in override.items():
        if key in _RESERVED_ARCH_KEYS:
            continue
        prev = merged.get(key)
        merged[key] = (
            _deep_merge(prev, val)
            if isinstance(prev, Mapping) and isinstance(val, Mapping)
            else val
        )
    return merged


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
    base = resolve_raw_tuning(raw_tables, parent, _stack=(*_stack, arch))
    return _deep_merge(base, entry)


def _unwrap_alias(tp: object) -> object:
    while isinstance(tp, typing.TypeAliasType):
        tp = tp.__value__
    return tp


def _substitute_type_vars(tp: object, tv_map: Mapping[object, object]) -> object:
    tp = _unwrap_alias(tp)
    if tp in tv_map:
        return _unwrap_alias(tv_map[tp])
    origin = typing.get_origin(tp)
    if origin is None:
        return tp
    args = tuple(_substitute_type_vars(a, tv_map) for a in typing.get_args(tp))
    if origin is types.UnionType:
        res: Any = args[0]
        for a in args[1:]:
            res = res | a
        return res
    if origin is tuple and len(args) == 2 and args[1] is Ellipsis:
        return cast(Any, tuple)[args[0], ...]
    return cast(Any, origin)[args]


def _deserialize_dataclass(
    dc_cls: type[Any],
    data: object,
    *,
    tv_map: Mapping[object, object],
    tag_types: Mapping[str, type[Any]],
    path: str,
    allow_kind: bool = False,
) -> object:
    if not isinstance(data, Mapping):
        raise ValueError(f"{path}: expected JSON object for {dc_cls.__name__}, got {data!r}")
    hints = typing.get_type_hints(dc_cls)
    dc_fields = fields(dc_cls)
    valid_names = {f.name for f in dc_fields}
    extra = set(data) - valid_names - ({"kind"} if allow_kind else set())
    if extra:
        raise ValueError(
            f"{path}: unknown field(s) {sorted(extra)} for {dc_cls.__name__} "
            f"(valid: {sorted(valid_names)})"
        )
    kwargs: dict[str, object] = {}
    for f in dc_fields:
        if f.name in data:
            f_type = _substitute_type_vars(hints[f.name], tv_map)
            kwargs[f.name] = _deserialize_value(
                f_type, data[f.name], tag_types=tag_types, path=f"{path}.{f.name}"
            )
        elif f.default is MISSING and f.default_factory is MISSING:
            raise ValueError(f"{path}: missing required field {f.name!r} for {dc_cls.__name__}")
    return dc_cls(**kwargs)


def _deserialize_union(
    members: tuple[object, ...],
    data: object,
    *,
    tag_types: Mapping[str, type[Any]],
    path: str,
) -> object:
    non_none = tuple(m for m in members if m is not type(None))
    if data is None:
        if type(None) in members:
            return None
        raise ValueError(f"{path}: null not allowed for {members}")
    if len(non_none) == 1:
        return _deserialize_value(non_none[0], data, tag_types=tag_types, path=path)
    if all(isinstance(m, type) and is_dataclass(m) for m in non_none):
        if not isinstance(data, Mapping) or "kind" not in data:
            raise ValueError(f"{path}: tagged union requires object with 'kind', got {data!r}")
        kind = data["kind"]
        if not isinstance(kind, str) or kind not in tag_types:
            raise ValueError(f"{path}: unknown config kind {kind!r} (known: {sorted(tag_types)})")
        target_cls = tag_types[kind]
        if target_cls not in non_none:
            raise ValueError(f"{path}: kind {kind!r} ({target_cls.__name__}) not in {non_none}")
        return _deserialize_dataclass(
            target_cls, data, tv_map={}, tag_types=tag_types, path=path, allow_kind=True
        )
    raise ValueError(f"{path}: unsupported union type {members}")


def _deserialize_scalar(tp: object, data: object, *, path: str) -> object:
    if tp is bool:
        if not isinstance(data, bool):
            raise ValueError(f"{path}: expected bool, got {data!r}")
        return data
    if tp is int:
        if isinstance(data, bool) or not isinstance(data, int):
            raise ValueError(f"{path}: expected int, got {data!r}")
        return data
    if tp is float:
        if isinstance(data, bool) or not isinstance(data, (int, float)):
            raise ValueError(f"{path}: expected float, got {data!r}")
        return float(data)
    if tp is str:
        if not isinstance(data, str):
            raise ValueError(f"{path}: expected str, got {data!r}")
        return data
    raise ValueError(f"{path}: unsupported field type {tp!r}")


def _deserialize_value(
    tp: object,
    data: object,
    *,
    tag_types: Mapping[str, type[Any]],
    path: str,
) -> object:
    tp = _unwrap_alias(tp)
    origin = typing.get_origin(tp)
    args = typing.get_args(tp)

    if origin is types.UnionType:
        return _deserialize_union(
            tuple(_unwrap_alias(a) for a in args), data, tag_types=tag_types, path=path
        )
    if origin is tuple and len(args) == 2 and args[1] is Ellipsis:
        if not isinstance(data, list):
            raise ValueError(f"{path}: expected JSON list for tuple, got {type(data).__name__}")
        return tuple(
            _deserialize_value(args[0], elem, tag_types=tag_types, path=f"{path}[{i}]")
            for i, elem in enumerate(data)
        )
    if origin is not None and isinstance(origin, type) and is_dataclass(origin):
        type_params: tuple[object, ...] = getattr(origin, "__type_params__", ())
        tv_map: dict[object, object] = dict(zip(type_params, args, strict=True))
        return _deserialize_dataclass(origin, data, tv_map=tv_map, tag_types=tag_types, path=path)
    if isinstance(tp, type) and is_dataclass(tp):
        return _deserialize_dataclass(tp, data, tv_map={}, tag_types=tag_types, path=path)
    return _deserialize_scalar(tp, data, path=path)


def load_arch_tunings[ArchT](
    source: Path,
    arch_type: type[ArchT],
    *,
    tag_types: Mapping[str, type[Any]] = MappingProxyType({}),
) -> Mapping[str, ArchT]:
    """Load, resolve ``"inherits"``, and deserialize all per-GPU tuning tables from JSON."""
    raw_tables = read_raw_tuning_tables(source)
    loaded: dict[str, ArchT] = {}
    for arch in raw_tables:
        merged = resolve_raw_tuning(raw_tables, arch)
        loaded[arch] = cast(
            ArchT,
            _deserialize_value(
                arch_type, merged, tag_types=tag_types, path=f"{source.name}:{arch}"
            ),
        )
    return MappingProxyType(loaded)


__all__ = [
    "load_arch_tunings",
    "read_raw_tuning_tables",
    "resolve_raw_tuning",
]
