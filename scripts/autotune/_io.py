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
    split_max_s: int | None = None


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
_SOURCE_HASH_SKIP_EXTERNAL: frozenset[str] = frozenset({"_triton/targets.py", "_triton/runtime.py"})


def _find_piper_src_root(path: Path) -> Path | None:
    for parent in path.parents:
        if parent.name == "piper_kernels":
            return parent.parent
    return None


def _is_type_checking_guard(node: ast.If) -> bool:
    test = node.test
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
        isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
    )


def _iter_runtime_nodes(tree: ast.AST) -> list[ast.AST]:
    """Return AST nodes excluding ``if TYPE_CHECKING:`` bodies."""
    nodes: list[ast.AST] = []
    stack: list[ast.AST] = [tree]
    while stack:
        node = stack.pop()
        if isinstance(node, ast.If) and _is_type_checking_guard(node):
            stack.extend(node.orelse)
            continue
        nodes.append(node)
        stack.extend(ast.iter_child_nodes(node))
    return nodes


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
    for node in _iter_runtime_nodes(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            if node.module.startswith(("triton.language", "triton.experimental.gluon.language")):
                return True
            if node.module in ("triton", "triton.experimental", "triton.experimental.gluon"):
                if any(
                    alias.name in ("jit", "autotune", "constexpr_function", "language")
                    for alias in node.names
                ):
                    return True
                if any(alias.name == "gluon" for alias in node.names):
                    imports_triton_or_gluon = True
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith(("triton.language", "triton.experimental.gluon.language")):
                    return True
                if alias.name in ("triton", "triton.experimental.gluon"):
                    imports_triton_or_gluon = True
        elif (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and any(
                _decorator_attr_name(dec) in ("jit", "autotune", "constexpr_function")
                for dec in node.decorator_list
            )
        ) or (
            isinstance(node, ast.ClassDef)
            and any(_decorator_attr_name(dec) == "aggregate" for dec in node.decorator_list)
        ):
            has_jit_decorator = True
    return imports_triton_or_gluon and has_jit_decorator


def _top_level_def_stmts(tree: ast.AST) -> dict[str, list[ast.stmt]]:
    defs: dict[str, list[ast.stmt]] = {}
    if not isinstance(tree, ast.Module):
        return defs
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defs.setdefault(stmt.name, []).append(stmt)
        elif isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, ast.Name):
                    defs.setdefault(target.id, []).append(stmt)
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            defs.setdefault(stmt.target.id, []).append(stmt)
    return defs


def _local_def_referenced_names(tree: ast.AST, syms: frozenset[str]) -> frozenset[str]:
    """Return loaded identifier names referenced transitively by local definitions in ``syms``."""
    defs = _top_level_def_stmts(tree)
    seen_syms: set[str] = set(syms)
    pending = list(syms)
    names: set[str] = set()
    while pending:
        cur_sym = pending.pop()
        for stmt in defs.get(cur_sym, ()):
            for node in ast.walk(stmt):
                if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                    names.add(node.id)
                    if node.id in defs and node.id not in seen_syms:
                        seen_syms.add(node.id)
                        pending.append(node.id)
    return frozenset(names)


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


def _step_import_from_reexport(
    init_file: Path,
    node: ast.ImportFrom,
    symbol: str,
    *,
    src_root: Path | None,
) -> tuple[list[tuple[Path, str, bool]], list[tuple[Path, str, bool]]]:
    exact: list[tuple[Path, str, bool]] = []
    stars: list[tuple[Path, str, bool]] = []
    for alias in node.names:
        if alias.name == "*":
            if (
                base := _resolve_import_path(init_file, node.module, node.level, src_root=src_root)
            ) is not None:
                stars.append((base, symbol, True))
            continue
        if (alias.asname or alias.name) != symbol:
            continue
        sub = f"{node.module}.{alias.name}" if node.module else alias.name
        resolved = _resolve_import_path(init_file, sub, node.level, src_root=src_root)
        if resolved is not None:
            exact.append((resolved, alias.name, False))
        elif (node.module or node.level > 0) and (
            base := _resolve_import_path(init_file, node.module, node.level, src_root=src_root)
        ) is not None:
            exact.append((base, alias.name, False))
    return exact, stars


def _step_init_reexport(
    init_file: Path,
    symbol: str,
    *,
    src_root: Path | None,
    tree_cache: dict[Path, ast.Module],
) -> list[tuple[Path, str, bool]]:
    tree = tree_cache.setdefault(init_file, ast.parse(init_file.read_text(encoding="utf-8")))
    exact: list[tuple[Path, str, bool]] = []
    stars: list[tuple[Path, str, bool]] = []
    for node in tree.body:
        if isinstance(node, ast.ImportFrom):
            node_exact, node_stars = _step_import_from_reexport(
                init_file, node, symbol, src_root=src_root
            )
            exact.extend(node_exact)
            stars.extend(node_stars)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if (alias.asname or alias.name.split(".")[0]) == symbol and (
                    resolved := _resolve_import_path(init_file, alias.name, 0, src_root=src_root)
                ) is not None:
                    exact.append((resolved, symbol, False))
    return exact if exact else stars


def _resolve_init_reexport(
    init_file: Path,
    symbol: str,
    *,
    src_root: Path | None,
    tree_cache: dict[Path, ast.Module],
    from_star: bool = False,
) -> list[tuple[Path, frozenset[str] | None]]:
    """Chase single- or multi-hop re-exports without pulling barrel siblings.

    Returns ``(file, None)`` for resolved leaf modules, or ``(init_file, {sym})`` when
    ``sym`` is locally defined in ``init_file`` rather than re-exported.
    """
    out: list[tuple[Path, frozenset[str] | None]] = []
    visited: set[tuple[Path, str, bool]] = {(init_file, symbol, from_star)}
    stack: list[tuple[Path, str, bool]] = [(init_file, symbol, from_star)]
    while stack:
        cur_file, cur_sym, from_star = stack.pop()
        cur_tree = tree_cache.setdefault(cur_file, ast.parse(cur_file.read_text(encoding="utf-8")))
        if cur_sym in _top_level_def_stmts(cur_tree):
            out.append((cur_file, frozenset({cur_sym}) if cur_file.name == "__init__.py" else None))
            continue
        steps = _step_init_reexport(cur_file, cur_sym, src_root=src_root, tree_cache=tree_cache)
        if not steps:
            if not from_star:
                out.append(
                    (cur_file, frozenset({cur_sym}) if cur_file.name == "__init__.py" else None)
                )
            continue
        for next_file, next_sym, next_star in steps:
            state = (next_file, next_sym, next_star)
            if state not in visited:
                visited.add(state)
                stack.append(state)
    return out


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


def _iter_import_from_paths(
    path: Path,
    node: ast.ImportFrom,
    *,
    src_root: Path | None,
    tree_cache: dict[Path, ast.Module],
    sym_filter: frozenset[str] | None,
) -> list[tuple[Path, frozenset[str] | None]]:
    out: list[tuple[Path, frozenset[str] | None]] = []
    base_mod = (
        _resolve_import_path(path, node.module, node.level, src_root=src_root)
        if node.module or node.level > 0
        else None
    )
    for alias in node.names:
        if alias.name == "*":
            if base_mod is None:
                continue
            if sym_filter is None:
                out.append((base_mod, None))
            else:
                for sym in sorted(sym_filter):
                    out.extend(
                        _resolve_init_reexport(
                            base_mod,
                            sym,
                            src_root=src_root,
                            tree_cache=tree_cache,
                            from_star=True,
                        )
                    )
            continue
        if sym_filter is not None and (alias.asname or alias.name) not in sym_filter:
            continue
        sub = f"{node.module}.{alias.name}" if node.module else alias.name
        if (resolved := _resolve_import_path(path, sub, node.level, src_root=src_root)) is not None:
            out.append((resolved, None))
        elif base_mod is not None:
            if base_mod.name == "__init__.py":
                out.extend(
                    _resolve_init_reexport(
                        base_mod, alias.name, src_root=src_root, tree_cache=tree_cache
                    )
                )
            else:
                out.append((base_mod, None))
    return out


def _iter_imported_paths(
    path: Path,
    tree: ast.AST,
    *,
    src_root: Path | None,
    tree_cache: dict[Path, ast.Module],
    sym_filter: frozenset[str] | None = None,
) -> list[tuple[Path, frozenset[str] | None]]:
    out: list[tuple[Path, frozenset[str] | None]] = []
    for node in _iter_runtime_nodes(tree):
        if isinstance(node, ast.ImportFrom):
            out.extend(
                _iter_import_from_paths(
                    path, node, src_root=src_root, tree_cache=tree_cache, sym_filter=sym_filter
                )
            )
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if (
                    sym_filter is not None
                    and (alias.asname or alias.name.split(".")[0]) not in sym_filter
                ):
                    continue
                if (
                    resolved := _resolve_import_path(path, alias.name, 0, src_root=src_root)
                ) is not None:
                    out.append((resolved, None))
    return out


def _is_skipped_external_path(
    rel_parts: tuple[str, ...],
    *,
    in_pkg: bool,
    vendor: str | None,
    opposite_vendor: str | None,
) -> bool:
    if opposite_vendor is not None and opposite_vendor in rel_parts:
        return True
    if not in_pkg:
        return False
    rel_posix = "/".join(rel_parts)
    return (
        rel_parts[0] in _SOURCE_HASH_SKIP_TOP_LEVEL
        or rel_posix in _SOURCE_HASH_SKIP_EXTERNAL
        or (vendor == "_nvidia" and rel_posix == "_triton/amd_compiler_workarounds.py")
    )


def _should_hash_module(
    path: Path,
    *,
    is_kernel: bool,
    in_pkg: bool,
    rel_parts: tuple[str, ...],
    vendor: str | None,
    vendor_dir: Path,
    feature_dir: Path,
    from_device: bool,
    has_local_syms: bool,
) -> bool:
    if path.is_relative_to(vendor_dir):
        return path.name != "__init__.py" or has_local_syms
    if path.is_relative_to(feature_dir):
        if path.parent == feature_dir and path.name in _SOURCE_HASH_EXCLUDED_ROOT_FILES:
            return False
        return path.name != "__init__.py" or has_local_syms
    if is_kernel or from_device:
        return True
    return in_pkg and (rel_parts[0] == "_triton" or (vendor is not None and vendor in rel_parts))


def _collect_source_hash_files(tuning_path: Path) -> tuple[Path, list[Path]]:
    """Return ``(rel_root, sorted_files)`` for vendor-scoped kernel-closure source hashing."""
    vendor = tuning_path.parent.name if tuning_path.parent.name in ("_nvidia", "_amd") else None
    vendor_dir = tuning_path.parent
    feature_dir = tuning_path.parents[1] if vendor is not None else tuning_path.parent
    opposite_vendor = "_amd" if vendor == "_nvidia" else ("_nvidia" if vendor == "_amd" else None)
    src_root = _find_piper_src_root(tuning_path)
    pkg_root = None if src_root is None else src_root / "piper_kernels"

    stack: list[tuple[Path, frozenset[str] | None, bool]] = [
        (p, None, False)
        for p in _seed_source_hash_files(vendor_dir, feature_dir, is_vendor_dir=vendor is not None)
    ]
    tree_cache: dict[Path, ast.Module] = {}
    kernel_cache: dict[Path, bool] = {}
    seen: set[tuple[Path, frozenset[str] | None, bool]] = set()
    kept: set[Path] = set()
    while stack:
        path, local_syms, from_device = stack.pop()
        state = (path, local_syms, from_device)
        if state in seen or not path.is_file():
            continue
        in_pkg = pkg_root is not None and path.is_relative_to(pkg_root)
        rel_parts = (
            path.relative_to(pkg_root).parts if in_pkg and pkg_root is not None else path.parts
        )
        if _is_skipped_external_path(
            rel_parts, in_pkg=in_pkg, vendor=vendor, opposite_vendor=opposite_vendor
        ):
            continue
        seen.add(state)
        tree = tree_cache.setdefault(path, ast.parse(path.read_text(encoding="utf-8")))
        is_kernel = kernel_cache.setdefault(path, _is_kernel_module(tree))
        if _should_hash_module(
            path,
            is_kernel=is_kernel,
            in_pkg=in_pkg,
            rel_parts=rel_parts,
            vendor=vendor,
            vendor_dir=vendor_dir,
            feature_dir=feature_dir,
            from_device=from_device,
            has_local_syms=local_syms is not None,
        ):
            kept.add(path)
        sym_filter = (
            _local_def_referenced_names(tree, local_syms) if local_syms is not None else None
        )
        if local_syms is not None and not sym_filter:
            continue
        is_ext_vendor = (
            in_pkg
            and not path.is_relative_to(feature_dir)
            and vendor is not None
            and vendor in rel_parts
        )
        next_from_device = (
            is_kernel or is_ext_vendor or (from_device and not path.is_relative_to(feature_dir))
        )
        for dep, dep_syms in _iter_imported_paths(
            path, tree, src_root=src_root, tree_cache=tree_cache, sym_filter=sym_filter
        ):
            stack.append((dep, dep_syms, next_from_device))
    return (pkg_root if pkg_root is not None else feature_dir), sorted(kept)


def source_hash_files(tuning_mod: ModuleType) -> tuple[Path, ...]:
    """Return the ordered source files covered by :func:`compute_source_hash`."""
    mod_file = getattr(tuning_mod, "__file__", None)
    if not mod_file:
        return ()
    _, py_files = _collect_source_hash_files(Path(mod_file).resolve())
    return tuple(py_files)


def compute_source_hash(tuning_mod: ModuleType) -> str | None:
    """Compute a deterministic SHA-256 digest of vendor-scoped kernel-closure sources.

    Starts from the vendor subtree (``_nvidia/`` or ``_amd/``) plus shared feature kernels
    (``kernels.py``, ``kernels/**``, ``_launch.py``, ``_planning.py``) and follows static
    runtime imports transitively to include out-of-tree Triton/Gluon kernels, non-host
    ``_triton/`` launch/compiler helpers, same-vendor GPU toolboxes (including locally-defined
    ``__init__.py`` launch/compiler options), and device-imported constants, while excluding
    opposite-vendor subtrees, host-only modules, and pure-Python host root files
    (``__init__.py``, ``dispatch.py``, ``ops.py``, ``reference.py``, ``validation.py``).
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
    "source_hash_files",
    "to_json_data",
    "write_json_run",
]
