"""Offline JSON serialization, compact table formatting, and stage-update writer for autotuning."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import MISSING, fields, is_dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

_COMPACT_RULE_LIMIT = 160


def to_json_data(
    value: object,
    *,
    tag_types: Mapping[str, type[Any]] = MappingProxyType({}),
) -> object:
    """Serialize a typed tuning dataclass/tuple into compact JSON-compatible data."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (tuple, list)):
        return [to_json_data(elem, tag_types=tag_types) for elem in value]
    if is_dataclass(value) and not isinstance(value, type):
        cls_to_tag = {cls: tag for tag, cls in tag_types.items()}
        out: dict[str, object] = {}
        if type(value) in cls_to_tag:
            out["kind"] = cls_to_tag[type(value)]
        cfg_val: object = MISSING
        for f in fields(value):
            if not f.repr:
                continue
            val = getattr(value, f.name)
            if f.default is not MISSING and val == f.default:
                continue
            if f.name == "cfg":
                cfg_val = to_json_data(val, tag_types=tag_types)
            else:
                out[f.name] = to_json_data(val, tag_types=tag_types)
        if cfg_val is not MISSING:
            out["cfg"] = cfg_val
        return out
    raise TypeError(f"Unsupported value for tuning JSON serialization: {value!r}")


def _can_inline_dict(value: Mapping[str, Any], *, indent: int, compact: str) -> bool:
    if not value:
        return True
    if indent == 0:
        return False
    if indent == 2 and len(value) > 1:
        return False
    return len(compact) <= _COMPACT_RULE_LIMIT and not any(
        isinstance(v, list) for v in value.values()
    )


def _format_json_node(value: object, *, indent: int) -> str:
    compact = json.dumps(value, ensure_ascii=True)
    if isinstance(value, list):
        if not value or (
            len(compact) <= _COMPACT_RULE_LIMIT
            and not any(isinstance(v, (dict, list)) for v in value)
        ):
            return compact
        pad = " " * (indent + 2)
        items = ",\n".join(f"{pad}{_format_json_node(v, indent=indent + 2)}" for v in value)
        return f"[\n{items}\n{' ' * indent}]"
    if isinstance(value, dict):
        if _can_inline_dict(value, indent=indent, compact=compact):
            return compact
        pad = " " * (indent + 2)
        items = ",\n".join(
            f"{pad}{json.dumps(k, ensure_ascii=True)}: {_format_json_node(v, indent=indent + 2)}"
            for k, v in value.items()
        )
        return f"{{\n{items}\n{' ' * indent}}}"
    return compact


def format_tuning_json(data: Mapping[str, Any]) -> str:
    """Format a tuning JSON mapping cleanly (compact one-line rules, 2-space outer indent)."""
    return _format_json_node(dict(data), indent=0) + "\n"


def _patch_arch_entry(
    entry: dict[str, Any],
    *,
    arch: str,
    stage_key: str,
    rules_data: list[object],
    provenance: Mapping[str, Any] | None,
    location: Path,
) -> None:
    stage_obj = entry.setdefault(stage_key, {})
    if not isinstance(stage_obj, dict):
        raise ValueError(f"Expected object at {arch}.{stage_key} in {location}")
    stage_obj["rules"] = rules_data
    if provenance is not None:
        prov_obj = entry.setdefault("provenance", {})
        if not isinstance(prov_obj, dict):
            raise ValueError(f"Expected object at {arch}.provenance in {location}")
        prov_obj[stage_key] = dict(provenance)


def write_tuning_stage(
    source: Path,
    arch: str,
    stage_key: str,
    rules: Sequence[object],
    *,
    tag_types: Mapping[str, type[Any]] = MappingProxyType({}),
    provenance: Mapping[str, Any] | None = None,
) -> bool:
    """Update ``stage_key.rules`` and provenance in ``tuning.json`` or ``tuning/<arch>.json``."""
    rules_data = [to_json_data(r, tag_types=tag_types) for r in rules]
    if source.is_dir():
        target_file = source / f"{arch}.json"
        original = target_file.read_text(encoding="utf-8") if target_file.is_file() else ""
        entry: dict[str, Any] = json.loads(original) if original else {}
        _patch_arch_entry(
            entry,
            arch=arch,
            stage_key=stage_key,
            rules_data=rules_data,
            provenance=provenance,
            location=target_file,
        )
        updated = format_tuning_json(entry)
        if updated == original:
            return False
        target_file.write_text(updated, encoding="utf-8")
        return True

    original = source.read_text(encoding="utf-8")
    root: dict[str, Any] = json.loads(original)
    if arch not in root or not isinstance(root[arch], dict):
        raise KeyError(f"Architecture {arch!r} not found in {source}")
    _patch_arch_entry(
        root[arch],
        arch=arch,
        stage_key=stage_key,
        rules_data=rules_data,
        provenance=provenance,
        location=source,
    )
    updated = format_tuning_json(root)
    if updated == original:
        return False
    source.write_text(updated, encoding="utf-8")
    return True
