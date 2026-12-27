"""Offline JSON serialization, compact table formatting, and run-artifact writers for autotuning."""

from __future__ import annotations

import ast
import hashlib
import json
import subprocess
from collections.abc import Collection, Mapping, Sequence
from dataclasses import MISSING, dataclass, field, fields, is_dataclass
from pathlib import Path
from types import MappingProxyType, ModuleType
from typing import Any

import torch
import triton

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._tuning import (
    CLOSED_TUNING_TYPES,
    serialize_tuning_value,
)

_EMPTY_COUNTS: Mapping[str, int] = MappingProxyType({})
_COMPACT_NODE_LIMIT = 160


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


def to_json_data(value: object) -> object:
    """Serialize a typed tuning dataclass/tuple into compact JSON-compatible data."""
    if isinstance(value, CLOSED_TUNING_TYPES):
        return serialize_tuning_value(value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (tuple, list)):
        return [to_json_data(elem) for elem in value]
    if isinstance(value, Mapping):
        return {str(k): to_json_data(v) for k, v in value.items()}
    if is_dataclass(value) and not isinstance(value, type):
        out: dict[str, object] = {}
        for f in fields(value):
            if not f.repr:
                continue
            val = getattr(value, f.name)
            if f.default is not MISSING and val == f.default:
                continue
            out[f.name] = to_json_data(val)
        return out
    raise TypeError(f"Unsupported value for tuning JSON serialization: {value!r}")


def _can_inline_dict(value: Mapping[str, Any], *, indent: int, compact: str) -> bool:
    if not value:
        return True
    if indent == 0:
        return False
    if indent == 2 and len(value) > 1:
        return False
    return len(compact) <= _COMPACT_NODE_LIMIT and not any(
        isinstance(v, list) for v in value.values()
    )


def _format_json_node(value: object, *, indent: int) -> str:
    compact = json.dumps(value, ensure_ascii=True)
    if isinstance(value, list):
        if not value or (
            len(compact) <= _COMPACT_NODE_LIMIT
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
    """Format a tuning JSON mapping cleanly (compact one-line entries, 2-space outer indent)."""
    return _format_json_node(dict(data), indent=0) + "\n"


def prepare_tuning_patch(
    source: Path,
    arch: str,
    stage_key: str,
    patch: object,
    *,
    provenance: Mapping[str, Any] | None = None,
    stage_names: Collection[str] | None = None,
    raw_tables: Mapping[str, Mapping[str, Any]] | None = None,
    original_text: str | None = None,
) -> tuple[Path, bool, str, dict[str, dict[str, Any]]]:
    """Prepare patched JSON text and full in-memory raw tables without writing to disk."""
    if not isinstance(patch, CLOSED_TUNING_TYPES):
        raise TypeError(
            f"Patch value at {arch}.{stage_key} must be a closed L0 tuning type, "
            f"got {type(patch).__name__}"
        )
    original = source.read_text(encoding="utf-8") if original_text is None else original_text
    root: dict[str, Any] = (
        json.loads(original) if raw_tables is None else {k: dict(v) for k, v in raw_tables.items()}
    )
    if arch not in root or not isinstance(root[arch], dict):
        raise KeyError(f"Architecture {arch!r} not found in {source}")
    entry = dict(root[arch])
    root[arch] = entry
    entry[stage_key] = serialize_tuning_value(patch)
    if stage_names and all(name in entry for name in stage_names):
        entry.pop("inherits", None)
    if provenance is not None:
        raw_prov = entry.get("provenance")
        if raw_prov is not None and not isinstance(raw_prov, dict):
            raise ValueError(f"Expected object at {arch}.provenance in {source}")
        prov_obj = dict(raw_prov) if isinstance(raw_prov, dict) else {}
        prov_obj[stage_key] = dict(provenance)
        if stage_names:
            all_autotuned = all(
                name in entry
                and isinstance(prov_obj.get(name), dict)
                and prov_obj[name].get("source") == "autotuned"
                for name in stage_names
            )
            prov_obj["source"] = "autotuned" if all_autotuned else "manual"
        entry["provenance"] = prov_obj
    updated = format_tuning_json(root)
    return source, updated != original, updated, root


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
    {"__init__.py", "dispatch.py", "ops.py", "reference.py", "validation.py"}
)
_SOURCE_HASH_SKIP_TOP_LEVEL: frozenset[str] = frozenset({"_tuning", "_validation.py"})


def _find_piper_src_root(path: Path) -> Path | None:
    for parent in path.parents:
        if parent.name == "piper_kernels":
            return parent.parent
    return None


def _decorator_attr_name(dec: ast.expr) -> str | None:
    target = dec.func if isinstance(dec, ast.Call) else dec
    if isinstance(target, ast.Attribute):
        return target.attr
    if isinstance(target, ast.Name):
        return target.id
    return None


def _is_kernel_module(tree: ast.AST) -> bool:
    imports_triton_or_gluon = False
    has_jit_decorator = False
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            if node.module.startswith(("triton.language", "triton.experimental.gluon.language")):
                return True
            if node.module in ("triton", "triton.experimental", "triton.experimental.gluon"):
                if any(alias.name in ("jit", "autotune", "language") for alias in node.names):
                    return True
                if any(alias.name == "gluon" for alias in node.names):
                    imports_triton_or_gluon = True
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith(("triton.language", "triton.experimental.gluon.language")):
                    return True
                if alias.name in ("triton", "triton.experimental.gluon"):
                    imports_triton_or_gluon = True
        elif isinstance(node, ast.FunctionDef) and any(
            _decorator_attr_name(dec) in ("jit", "autotune") for dec in node.decorator_list
        ):
            has_jit_decorator = True
    return imports_triton_or_gluon and has_jit_decorator


def _resolve_import_path(
    cur_file: Path,
    mod: str | None,
    level: int,
    *,
    src_root: Path | None,
) -> Path | None:
    if level > 0:
        base = cur_file.parent
        for _ in range(level - 1):
            base = base.parent
        parts = mod.split(".") if mod else []
    else:
        if src_root is None or not mod or not mod.startswith("piper_kernels"):
            return None
        base = src_root
        parts = mod.split(".")
    target = base.joinpath(*parts)
    if target.with_suffix(".py").is_file():
        return target.with_suffix(".py")
    if (target / "__init__.py").is_file():
        return target / "__init__.py"
    return None


def _step_init_reexport(
    init_file: Path,
    symbol: str,
    *,
    src_root: Path | None,
    tree_cache: dict[Path, ast.Module],
) -> tuple[Path, str] | None:
    tree = tree_cache.setdefault(init_file, ast.parse(init_file.read_text(encoding="utf-8")))
    for node in tree.body:
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if (alias.asname or alias.name) != symbol:
                    continue
                sub = f"{node.module}.{alias.name}" if node.module else alias.name
                resolved = _resolve_import_path(init_file, sub, node.level, src_root=src_root)
                if resolved is not None:
                    return resolved, alias.name
                if node.module or node.level > 0:
                    base = _resolve_import_path(
                        init_file, node.module, node.level, src_root=src_root
                    )
                    if base is not None:
                        return base, alias.name
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if (alias.asname or alias.name.split(".")[0]) == symbol:
                    resolved = _resolve_import_path(init_file, alias.name, 0, src_root=src_root)
                    if resolved is not None:
                        return resolved, symbol
    return None


def _resolve_init_reexport(
    init_file: Path,
    symbol: str,
    *,
    src_root: Path | None,
    tree_cache: dict[Path, ast.Module],
) -> Path | None:
    """Chase single- or multi-hop ``__init__.py`` re-exports without pulling barrel siblings."""
    cur_file, cur_sym = init_file, symbol
    visited: set[tuple[Path, str]] = set()
    while (cur_file, cur_sym) not in visited:
        visited.add((cur_file, cur_sym))
        step = _step_init_reexport(cur_file, cur_sym, src_root=src_root, tree_cache=tree_cache)
        if step is None:
            return None
        next_file, next_sym = step
        if next_file.name != "__init__.py":
            return next_file
        cur_file, cur_sym = next_file, next_sym
    return None


def _seed_source_hash_files(
    vendor_dir: Path, feature_dir: Path, *, is_vendor_dir: bool
) -> list[Path]:
    seeds = sorted(
        p for p in vendor_dir.rglob("*.py") if "__pycache__" not in p.parts and p.is_file()
    )
    if not is_vendor_dir:
        return seeds
    for extra in (
        feature_dir / "kernels.py",
        feature_dir / "_launch.py",
        feature_dir / "_planning.py",
    ):
        if extra.is_file():
            seeds.append(extra)
    kernels_dir = feature_dir / "kernels"
    if kernels_dir.is_dir():
        seeds.extend(
            sorted(
                p for p in kernels_dir.rglob("*.py") if "__pycache__" not in p.parts and p.is_file()
            )
        )
    return seeds


def _iter_imported_paths(
    path: Path,
    tree: ast.AST,
    *,
    src_root: Path | None,
    tree_cache: dict[Path, ast.Module],
) -> list[Path]:
    out: list[Path] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            base_mod = (
                _resolve_import_path(path, node.module, node.level, src_root=src_root)
                if node.module or node.level > 0
                else None
            )
            for alias in node.names:
                sub = f"{node.module}.{alias.name}" if node.module else alias.name
                resolved = _resolve_import_path(path, sub, node.level, src_root=src_root)
                if resolved is not None:
                    out.append(resolved)
                elif base_mod is not None:
                    target = (
                        _resolve_init_reexport(
                            base_mod, alias.name, src_root=src_root, tree_cache=tree_cache
                        )
                        if base_mod.name == "__init__.py"
                        else base_mod
                    )
                    if target is not None:
                        out.append(target)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                resolved = _resolve_import_path(path, alias.name, 0, src_root=src_root)
                if resolved is not None:
                    out.append(resolved)
    return out


def _should_hash_module(
    path: Path,
    tree: ast.AST,
    *,
    vendor_dir: Path,
    feature_dir: Path,
) -> bool:
    if path.is_relative_to(vendor_dir):
        return path.name != "__init__.py"
    if path.is_relative_to(feature_dir):
        return path.name != "__init__.py" and not (
            path.parent == feature_dir and path.name in _SOURCE_HASH_EXCLUDED_ROOT_FILES
        )
    return _is_kernel_module(tree)


def _collect_source_hash_files(tuning_path: Path) -> tuple[Path, list[Path]]:
    """Return ``(rel_root, sorted_files)`` for vendor-scoped kernel-closure source hashing."""
    vendor = tuning_path.parent.name if tuning_path.parent.name in ("_nvidia", "_amd") else None
    vendor_dir = tuning_path.parent
    feature_dir = tuning_path.parents[1] if vendor is not None else tuning_path.parent
    opposite_vendor = "_amd" if vendor == "_nvidia" else ("_nvidia" if vendor == "_amd" else None)
    src_root = _find_piper_src_root(tuning_path)
    pkg_root = None if src_root is None else src_root / "piper_kernels"

    stack = _seed_source_hash_files(vendor_dir, feature_dir, is_vendor_dir=vendor is not None)
    tree_cache: dict[Path, ast.Module] = {}
    seen: set[Path] = set()
    kept: set[Path] = set()
    while stack:
        path = stack.pop()
        if path in seen or not path.is_file():
            continue
        in_pkg = pkg_root is not None and path.is_relative_to(pkg_root)
        rel_parts = (
            path.relative_to(pkg_root).parts if in_pkg and pkg_root is not None else path.parts
        )
        if opposite_vendor is not None and opposite_vendor in rel_parts:
            continue
        seen.add(path)
        tree = tree_cache.setdefault(path, ast.parse(path.read_text(encoding="utf-8")))
        if _should_hash_module(path, tree, vendor_dir=vendor_dir, feature_dir=feature_dir):
            kept.add(path)
        if in_pkg and rel_parts[0] in _SOURCE_HASH_SKIP_TOP_LEVEL:
            continue
        stack.extend(_iter_imported_paths(path, tree, src_root=src_root, tree_cache=tree_cache))
    return (pkg_root if pkg_root is not None else feature_dir), sorted(kept)


def compute_source_hash(tuning_mod: ModuleType) -> str | None:
    """Compute a deterministic SHA-256 digest of vendor-scoped kernel-closure sources.

    Starts from the vendor subtree (``_nvidia/`` or ``_amd/``) plus shared feature kernels
    (``kernels.py``, ``kernels/**``, ``_launch.py``, ``_planning.py``) and follows static
    imports transitively to include out-of-tree Triton/Gluon kernel modules while excluding
    opposite-vendor subtrees and pure-Python host root files (``__init__.py``, ``dispatch.py``,
    ``ops.py``, ``reference.py``, ``validation.py``).
    """
    mod_file = getattr(tuning_mod, "__file__", None)
    if not mod_file:
        return None
    rel_root, py_files = _collect_source_hash_files(Path(mod_file).resolve())
    if not py_files:
        return None
    hasher = hashlib.sha256()
    for path in py_files:
        rel = (
            path.relative_to(rel_root).as_posix()
            if path.is_relative_to(rel_root)
            else path.as_posix()
        )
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
    patch: object = MISSING,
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
                **({} if r.calibration is None else {"calibration": to_json_data(r.calibration)}),
                "evaluated": r.evaluated,
                "rejected": dict(r.rejected),
            }
            for r in report.results
        ],
    }
    if patch is not MISSING:
        out["patch"] = to_json_data(patch)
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
]
