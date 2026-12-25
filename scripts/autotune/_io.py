"""Offline JSON serialization, compact table formatting, and run-artifact writers for autotuning."""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import MISSING, dataclass, field, fields, is_dataclass
from pathlib import Path
from types import MappingProxyType, ModuleType
from typing import Any

import torch
import triton

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._tuning import (
    CLOSED_TUNING_TYPES,
    read_raw_tuning_tables,
    serialize_tuning_value,
)

_EMPTY_COUNTS: Mapping[str, int] = MappingProxyType({})
_COMPACT_RULE_LIMIT = 160


@dataclass(frozen=True, slots=True)
class TournamentConfig:
    """Timing and pruning controls for the coarse-to-fine GPU tournament."""

    coarse_warmup_ms: int = 2
    coarse_rep_ms: int = 5
    fine_warmup_ms: int = 5
    fine_rep_ms: int = 20
    top_k: int = 3
    coarse_margin: float = 1.15
    stability_pct: float = 0.02
    require_zero_spill: bool = False
    coarse_anchor_only: bool = True
    compile_workers: int | None = None
    cuda_graph: bool | None = None


@dataclass(frozen=True, slots=True)
class WaveTileCalibration:
    """Measured 2-term hardware latency parameters for one winning WaveTile."""

    wave_ms: float
    cta_ms: float | None = None
    split_fixed_ms: float | None = None
    split_slope_ms: float | None = None
    k_ref: int | None = None


@dataclass(frozen=True, slots=True)
class ShapeResult[ShapeT, CfgT]:
    """Winning config, latency comparison, spill count, and rejection summary for one shape."""

    shape: ShapeT
    winner: CfgT
    winner_ms: float
    winner_spills: int | None
    prod_cfg: CfgT | None
    prod_ms: float | None
    evaluated: int
    rejected: Mapping[str, int] = field(default=_EMPTY_COUNTS)
    prod_rejected: str | None = None
    calibration: WaveTileCalibration | None = None


@dataclass(frozen=True, slots=True)
class StageReport[ShapeT, CfgT]:
    """Complete sweep results and wall-clock breakdown for one operator stage."""

    name: str
    results: tuple[ShapeResult[ShapeT, CfgT], ...]
    prep_s: float
    coarse_s: float
    fine_s: float
    precompile_s: float = 0.0

    @property
    def total_s(self) -> float:
        return self.precompile_s + self.prep_s + self.coarse_s + self.fine_s


def to_json_data(
    value: object,
    *,
    tag_types: Mapping[str, type[Any]] = MappingProxyType({}),
) -> object:
    """Serialize a typed tuning dataclass/tuple into compact JSON-compatible data."""
    if isinstance(value, CLOSED_TUNING_TYPES):
        return serialize_tuning_value(value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (tuple, list)):
        return [to_json_data(elem, tag_types=tag_types) for elem in value]
    if isinstance(value, Mapping):
        return {str(k): to_json_data(v, tag_types=tag_types) for k, v in value.items()}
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


def _validate_atomic_patch_value(value: object, *, label: str) -> None:
    """Require patch leaf values to be atomic JSON scalars or sequences (no dict-merged objects)."""
    if value is None or isinstance(value, (bool, int, float, str, tuple, list)):
        return
    raise TypeError(
        f"Patch value at {label} must be a JSON scalar or sequence, not {type(value).__name__}; "
        "use a field mapping for sub-dataclass updates so inherits overrides stay explicit"
    )


def _patch_arch_entry(
    entry: dict[str, Any],
    *,
    arch: str,
    stage_key: str,
    patch: object,
    tag_types: Mapping[str, type[Any]],
    provenance: Mapping[str, Any] | None,
    provenance_key: str | None,
    location: Path,
) -> None:
    if isinstance(patch, CLOSED_TUNING_TYPES):
        entry[stage_key] = serialize_tuning_value(patch)
    elif isinstance(patch, Mapping):
        stage_obj = entry.setdefault(stage_key, {})
        if not isinstance(stage_obj, dict):
            raise ValueError(f"Expected object at {arch}.{stage_key} in {location}")
        for key, val in patch.items():
            _validate_atomic_patch_value(val, label=f"{arch}.{stage_key}.{key}")
            stage_obj[str(key)] = to_json_data(val, tag_types=tag_types)
    else:
        _validate_atomic_patch_value(patch, label=f"{arch}.{stage_key}")
        if isinstance(entry.get(stage_key), dict):
            raise TypeError(
                f"{arch}.{stage_key} in {location} is an object; pass a field mapping patch"
            )
        entry[stage_key] = to_json_data(patch, tag_types=tag_types)
    if provenance is not None:
        prov_obj = entry.setdefault("provenance", {})
        if not isinstance(prov_obj, dict):
            raise ValueError(f"Expected object at {arch}.provenance in {location}")
        prov_obj[provenance_key or stage_key] = dict(provenance)


def prepare_tuning_patch(
    source: Path,
    arch: str,
    stage_key: str,
    patch: object,
    *,
    tag_types: Mapping[str, type[Any]] = MappingProxyType({}),
    provenance: Mapping[str, Any] | None = None,
    provenance_key: str | None = None,
) -> tuple[Path, bool, str, dict[str, dict[str, Any]]]:
    """Prepare patched JSON text and full in-memory raw tables without writing to disk."""
    if source.is_dir():
        raw_tables = read_raw_tuning_tables(source)
        target_file = source / f"{arch}.json"
        original = target_file.read_text(encoding="utf-8") if target_file.is_file() else ""
        entry: dict[str, Any] = json.loads(original) if original else {}
        _patch_arch_entry(
            entry,
            arch=arch,
            stage_key=stage_key,
            patch=patch,
            tag_types=tag_types,
            provenance=provenance,
            provenance_key=provenance_key,
            location=target_file,
        )
        updated = format_tuning_json(entry)
        raw_tables[arch] = json.loads(updated)
        return target_file, updated != original, updated, raw_tables

    original = source.read_text(encoding="utf-8")
    root: dict[str, Any] = json.loads(original)
    if arch not in root or not isinstance(root[arch], dict):
        raise KeyError(f"Architecture {arch!r} not found in {source}")
    _patch_arch_entry(
        root[arch],
        arch=arch,
        stage_key=stage_key,
        patch=patch,
        tag_types=tag_types,
        provenance=provenance,
        provenance_key=provenance_key,
        location=source,
    )
    updated = format_tuning_json(root)
    return source, updated != original, updated, json.loads(updated)


def write_tuning_patch(
    source: Path,
    arch: str,
    stage_key: str,
    patch: object,
    *,
    tag_types: Mapping[str, type[Any]] = MappingProxyType({}),
    provenance: Mapping[str, Any] | None = None,
    provenance_key: str | None = None,
) -> bool:
    """Patch ``stage_key`` (sub-field mapping, scalar, or dataclass) and provenance in JSON."""
    target_file, changed, updated, _ = prepare_tuning_patch(
        source,
        arch,
        stage_key,
        patch,
        tag_types=tag_types,
        provenance=provenance,
        provenance_key=provenance_key,
    )
    if not changed:
        return False
    target_file.write_text(updated, encoding="utf-8")
    return True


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
    return write_tuning_patch(
        source,
        arch,
        stage_key,
        {"rules": list(rules)},
        tag_types=tag_types,
        provenance=provenance,
    )


def format_dataclass_literal(value: object) -> str:
    """Format a dataclass literal omitting fields equal to their default value."""
    if not is_dataclass(value) or isinstance(value, type):
        return repr(value)
    parts = [
        f"{f.name}={format_dataclass_literal(getattr(value, f.name))}"
        for f in fields(value)
        if f.repr and not (f.default is not MISSING and getattr(value, f.name) == f.default)
    ]
    return f"{type(value).__name__}({', '.join(parts)})"


def _git_sha(cwd: Path) -> str | None:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip() or None
    except OSError, subprocess.SubprocessError:
        return None


_SOURCE_HASH_EXCLUDED_ROOT_FILES: frozenset[str] = frozenset(
    {"__init__.py", "ops.py", "reference.py", "validation.py"}
)


def compute_source_hash(tuning_mod: ModuleType | None) -> str | None:
    """Compute a short deterministic SHA-256 digest of kernel-relevant operator sources.

    Excludes opposite-vendor subtrees (``_amd/`` for NVIDIA stages and ``_nvidia/``
    for AMD stages) and pure-Python host front-door files at the feature root
    (``__init__.py``, ``ops.py``, ``reference.py``, ``validation.py``) so unrelated
    vendor or host edits do not falsely mark tuning provenance stale.
    """
    if tuning_mod is None:
        return None
    mod_file = getattr(tuning_mod, "__file__", None)
    if not mod_file:
        return None
    tuning_path = Path(mod_file).resolve()
    vendor: str | None = None
    if tuning_path.parent.name in ("_nvidia", "_amd"):
        vendor = tuning_path.parent.name
        feature_dir = tuning_path.parents[1]
    elif (
        tuning_path.parent.name == "tuning"
        and len(tuning_path.parents) > 2
        and tuning_path.parents[1].name in ("_nvidia", "_amd")
    ):
        vendor = tuning_path.parents[1].name
        feature_dir = tuning_path.parents[2]
    else:
        feature_dir = tuning_path.parent
    opposite_vendor = "_amd" if vendor == "_nvidia" else ("_nvidia" if vendor == "_amd" else None)

    hasher = hashlib.sha256()
    py_files: list[Path] = []
    for path in sorted(feature_dir.rglob("*.py")):
        if "__pycache__" in path.parts or not path.is_file():
            continue
        rel_parts = path.relative_to(feature_dir).parts
        if opposite_vendor is not None and rel_parts[0] == opposite_vendor:
            continue
        if len(rel_parts) == 1 and rel_parts[0] in _SOURCE_HASH_EXCLUDED_ROOT_FILES:
            continue
        py_files.append(path)
    if not py_files:
        return None
    for path in py_files:
        rel = path.relative_to(feature_dir).as_posix()
        hasher.update(rel.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(path.read_bytes())
        hasher.update(b"\0")
    return hasher.hexdigest()[:12]


def make_provenance(
    *,
    gpu_name: str,
    target: AcceleratorTarget,
    source_hash: str | None = None,
    require_zero_spill: bool | None = None,
    cuda_graph: bool | None = None,
) -> dict[str, Any]:
    """Build a compact provenance stamp recording hardware, runtime, git SHA, and source hash."""
    prov: dict[str, Any] = {
        "source": "autotuned",
        "gpu": gpu_name,
        "arch": target.architecture,
        "torch": torch.__version__,
        "triton": triton.__version__,
    }
    if sha := _git_sha(Path(__file__).resolve().parents[2]):
        prov["git"] = sha
    if source_hash is not None:
        prov["src_hash"] = source_hash
    if require_zero_spill is not None:
        prov["zero_spill"] = require_zero_spill
    if cuda_graph:
        prov["cuda_graph"] = True
    return prov


def report_to_dict(
    report: StageReport[Any, Any],
    *,
    stage_id: str,
    rules: Sequence[object] | None = None,
    patch: object = MISSING,
    tag_types: Mapping[str, type[Any]] = MappingProxyType({}),
) -> dict[str, Any]:
    """Serialize one stage report into a JSON-friendly provenance dictionary."""
    out: dict[str, Any] = {
        "stage_id": stage_id,
        "name": report.name,
        "timing_s": {
            "total": round(report.total_s, 3),
            "precompile": round(report.precompile_s, 3),
            "prep": round(report.prep_s, 3),
            "coarse": round(report.coarse_s, 3),
            "fine": round(report.fine_s, 3),
        },
        "results": [
            {
                "shape": list(r.shape) if isinstance(r.shape, tuple) else r.shape,
                "winner": format_dataclass_literal(r.winner),
                "winner_us": round(r.winner_ms * 1000, 3),
                "winner_spills": r.winner_spills,
                "prod": None if r.prod_cfg is None else format_dataclass_literal(r.prod_cfg),
                "prod_us": None if r.prod_ms is None else round(r.prod_ms * 1000, 3),
                **({} if r.prod_rejected is None else {"prod_rejected": r.prod_rejected}),
                **(
                    {}
                    if r.calibration is None
                    else {"calibration": to_json_data(r.calibration, tag_types=tag_types)}
                ),
                "evaluated": r.evaluated,
                "rejected": dict(r.rejected),
            }
            for r in report.results
        ],
        "rules": None if rules is None else [to_json_data(r, tag_types=tag_types) for r in rules],
    }
    if patch is not MISSING:
        out["patch"] = to_json_data(patch, tag_types=tag_types)
    return out


def write_json_run(
    path: Path,
    *,
    target: AcceleratorTarget,
    gpu_name: str,
    opts: TournamentConfig,
    stages: Sequence[Mapping[str, Any]],
) -> None:
    """Write a provenance-tagged JSON summary of an offline autotuning run."""
    payload = {
        "environment": {
            "gpu_name": gpu_name,
            "backend": target.backend,
            "architecture": target.architecture,
            "torch_version": torch.__version__,
            "triton_version": triton.__version__,
            "git_sha": _git_sha(Path(__file__).resolve().parents[2]),
        },
        "config": {f.name: getattr(opts, f.name) for f in fields(opts)},
        "stages": list(stages),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


__all__ = [
    "ShapeResult",
    "StageReport",
    "TournamentConfig",
    "WaveTileCalibration",
    "compute_source_hash",
    "format_dataclass_literal",
    "format_tuning_json",
    "make_provenance",
    "prepare_tuning_patch",
    "report_to_dict",
    "to_json_data",
    "write_json_run",
    "write_tuning_patch",
    "write_tuning_stage",
]
