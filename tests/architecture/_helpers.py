"""Shared paths, constants, cached AST parsers, and module-graph helpers for architecture tests."""

from __future__ import annotations

import ast
import functools
import typing
from collections.abc import Set as AbstractSet
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src" / "piper_kernels"
TESTS_ROOT = REPO_ROOT / "tests"
ARCHITECTURE_TESTS_DIR = Path(__file__).resolve().parent
BENCHMARKS_ROOT = REPO_ROOT / "benchmarks"
SCRIPTS_ROOT = REPO_ROOT / "scripts"

# Exact public package surface: every other file/dir in src/piper_kernels/ must start with `_`.
PUBLIC_PACKAGE_INITS: frozenset[str] = frozenset(
    {
        "src/piper_kernels/__init__.py",
        "src/piper_kernels/attention/__init__.py",
        "src/piper_kernels/cache/__init__.py",
        "src/piper_kernels/collectives/__init__.py",
        "src/piper_kernels/ops/__init__.py",
        "src/piper_kernels/weights/__init__.py",
        "src/piper_kernels/weights/trellis/__init__.py",
    }
)

# Domain layers: L0 shared toolbox -> L1 weights/collectives/cache -> L2 ops -> L3 attention.
L0_SHARED_MODULES: frozenset[str] = frozenset(
    {
        "_input_activations",
        "_residual",
        "_rms_norm",
        "_source_hash",
        "_stochastic_quantization",
        "_triton",
        "_tuning",
        "_validation",
    }
)
ZERO_INTERNAL_DEP_MODULES: frozenset[str] = frozenset({"_triton", "_tuning", "_validation"})
DOMAIN_LAYERS: dict[str, int] = {
    **dict.fromkeys(L0_SHARED_MODULES, 0),
    "weights": 1,
    "collectives": 1,
    "cache": 1,
    "ops": 2,
    "attention": 3,
}

# Shared internal toolboxes that features may legally import from.
SHARED_INTERNAL_TOOLBOXES: frozenset[str] = frozenset(
    {
        "piper_kernels._input_activations",
        "piper_kernels._residual",
        "piper_kernels._rms_norm",
        "piper_kernels._source_hash",
        "piper_kernels._stochastic_quantization",
        "piper_kernels._triton",
        "piper_kernels._tuning",
        "piper_kernels._validation",
        "piper_kernels.attention._kernels",
        "piper_kernels.attention._validation",
        "piper_kernels.weights._convrot",
        "piper_kernels.weights._dispatch",
        "piper_kernels.weights._matmul",
        "piper_kernels.weights._update",
        "piper_kernels.weights._views",
        "piper_kernels.weights.trellis",
    }
)

# Explicit composite feature dependencies (exact set equality; keep narrow and acyclic).
ALLOWED_COMPOSITE_FEATURE_EDGES: frozenset[tuple[str, str]] = frozenset(
    {
        ("piper_kernels.attention._projected", "piper_kernels.attention._piper"),
        ("piper_kernels.attention._projected", "piper_kernels.ops._linear"),
        ("piper_kernels.ops._ffn", "piper_kernels.ops._linear"),
        ("piper_kernels.ops._moe", "piper_kernels.ops._linear"),
    }
)

SHARED_ARCH_PREDICATE_ATTRS: frozenset[str] = frozenset(
    {
        "is_known_architecture",
        "max_blocks_per_cu",
        "max_shared_mem_bytes",
        "max_warps_per_cu",
        "resolve_tuning",
        "supports_pdl",
        "supports_tma",
    }
)
AMD_ONLY_ARCH_HELPERS: frozenset[str] = frozenset(
    {
        "GFX1201_INT8_ACCUMULATOR_SEED",
        "GFX1201_INT8_ACCUMULATOR_SEED_MIN_REDUCTION",
        "GFX1201_MIN_FULL_GRID_TILES",
        "gfx1201_int8_accumulator_seed",
    }
)
VENDOR_PREDICATE_ATTRS: frozenset[str] = frozenset({"is_amd_hip", "is_nvidia_cuda"})
_VENDOR_BACKEND_LITERALS: frozenset[str] = frozenset({"cuda", "hip"})
ALLOWED_VENDOR_ENTRY_MODULES: frozenset[str] = frozenset({"backend", "tuning"})


@functools.cache
def iter_python_files(directory: Path) -> tuple[Path, ...]:
    return tuple(
        sorted(path for path in directory.rglob("*.py") if "__pycache__" not in path.parts)
    )


def has_non_pycache_files(directory: Path) -> bool:
    """Return whether ``directory`` contains any file outside ``__pycache__`` subtrees."""
    return any(p.is_file() and "__pycache__" not in p.parts for p in directory.rglob("*"))


@functools.cache
def read_text(path: Path) -> str:
    return Path.read_text(path, encoding="utf-8")


@functools.cache
def parse_source_ast(source: str, filename: str = "<unknown>") -> ast.Module:
    return ast.parse(source, filename=filename)


@functools.cache
def parse_file_ast(path: Path) -> ast.Module:
    return parse_source_ast(read_text(path), str(path))


def callable_name(func: ast.expr) -> str:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return ""


def is_type_checking_guard(node: ast.If) -> bool:
    test = node.test
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
        isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
    )


def is_jit_decorator(dec: ast.expr) -> bool:
    if isinstance(dec, ast.Attribute) and dec.attr == "jit":
        return True
    return (
        isinstance(dec, ast.Call)
        and isinstance(dec.func, ast.Attribute)
        and dec.func.attr in ("jit", "autotune")
    )


def is_device_dsl_decorator(dec: ast.expr) -> bool:
    """Return whether ``dec`` marks a Triton/Gluon JIT function or Gluon DSL builtin."""
    if is_jit_decorator(dec):
        return True
    if isinstance(dec, ast.Attribute) and dec.attr in ("builtin", "constexpr_function"):
        return True
    return (
        isinstance(dec, ast.Call)
        and isinstance(dec.func, ast.Attribute)
        and dec.func.attr in ("builtin", "constexpr_function")
    )


def has_jit_decorator(tree: ast.AST) -> bool:
    """Classify modules containing Triton/Gluon JIT kernels by decorator rather than filename."""
    return any(
        is_jit_decorator(dec)
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        for dec in node.decorator_list
    )


def device_context_lines(tree: ast.Module) -> list[int]:
    """Return sorted line numbers referencing ``device_context`` in ``tree``."""
    return sorted(
        node.lineno
        for node in ast.walk(tree)
        if (isinstance(node, ast.Name) and node.id == "device_context")
        or (isinstance(node, ast.Attribute) and node.attr == "device_context")
    )


def shared_arch_predicate_hits(
    source: str,
    filename: str = "<string>",
    *,
    names: frozenset[str] = SHARED_ARCH_PREDICATE_ATTRS,
    include_bare_names: bool = False,
) -> list[tuple[int, str]]:
    """Return sorted ``(lineno, name)`` hits for hardware-architecture predicates/helpers."""
    if not any(name in source for name in names):
        return []
    tree = parse_source_ast(source, filename)
    hits: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in names:
            hits.append((node.lineno, node.attr))
        elif include_bare_names:
            if isinstance(node, ast.Name) and node.id in names:
                hits.append((node.lineno, node.id))
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in names:
                hits.append((node.lineno, node.name))
            elif isinstance(node, ast.ImportFrom):
                hits.extend(
                    (node.lineno, alias.name) for alias in node.names if alias.name in names
                )
    return sorted(hits)


def _is_cuda_backend_compare(node: ast.Compare) -> bool:
    sides = (node.left, *node.comparators)
    has_cuda = any(isinstance(s, ast.Constant) and s.value == "cuda" for s in sides)
    return has_cuda and any(
        (isinstance(s, ast.Attribute) and s.attr.endswith("backend"))
        or (isinstance(s, ast.Name) and s.id.endswith("backend"))
        for s in sides
    )


def _runtime_children(node: ast.AST) -> list[ast.AST]:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return [d for d in (*node.args.defaults, *node.args.kw_defaults) if d is not None] + list(
            node.body
        )
    if isinstance(node, ast.AnnAssign):
        return [node.target] + ([node.value] if node.value is not None else [])
    return list(ast.iter_child_nodes(node))


def vendor_predicate_hits(
    source: str, filename: str = "<string>"
) -> list[tuple[int, str, str, bool]]:
    """Return sorted ``(lineno, top_fn, predicate, in_if_test)`` host vendor-predicate hits.

    Skips device-DSL functions (``@jit``/``@builtin``/``@constexpr_function``) and type
    annotations. ``top_fn`` is set only for top-level functions (nested ``def`` clears it),
    and ``in_if_test`` is ``True`` only directly inside ``ast.If.test``.
    """
    if not (
        any(attr in source for attr in VENDOR_PREDICATE_ATTRS)
        or any(lit in source for lit in _VENDOR_BACKEND_LITERALS)
    ):
        return []
    tree = parse_source_ast(source, filename)
    hits: list[tuple[int, str, str, bool]] = []

    def _visit(node: ast.AST, *, top_fn: str, depth: int, in_if_test: bool) -> None:
        if isinstance(node, ast.TypeAlias):
            return
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if any(is_device_dsl_decorator(dec) for dec in node.decorator_list):
                return
            top_fn, depth, in_if_test = (node.name if depth == 0 else ""), depth + 1, False
        elif isinstance(node, ast.ClassDef):
            top_fn, depth, in_if_test = "", depth + 1, False
        elif isinstance(node, ast.If):
            _visit(node.test, top_fn=top_fn, depth=depth, in_if_test=True)
            for stmt in (*node.body, *node.orelse):
                _visit(stmt, top_fn=top_fn, depth=depth, in_if_test=False)
            return
        elif isinstance(node, (ast.Call, ast.IfExp)):
            in_if_test = False
        if isinstance(node, ast.Attribute) and node.attr in VENDOR_PREDICATE_ATTRS:
            hits.append((node.lineno, top_fn, node.attr, in_if_test))
        elif (isinstance(node, ast.Constant) and node.value == "hip") or (
            isinstance(node, ast.Compare) and _is_cuda_backend_compare(node)
        ):
            hits.append((node.lineno, top_fn, "backend", in_if_test))
        for child in _runtime_children(node):
            _visit(child, top_fn=top_fn, depth=depth, in_if_test=in_if_test)

    for stmt in tree.body:
        _visit(stmt, top_fn="", depth=0, in_if_test=False)
    return sorted(hits)


def all_imports_matching(tree: ast.AST, root_pkg: str) -> list[tuple[int, str]]:
    """Return sorted ``(lineno, module)`` hits for every import of ``root_pkg`` (incl. TC)."""
    prefix = f"{root_pkg}."
    hits: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == root_pkg or alias.name.startswith(prefix):
                    hits.append((node.lineno, alias.name))
        elif (
            isinstance(node, ast.ImportFrom)
            and node.level == 0
            and node.module
            and (node.module == root_pkg or node.module.startswith(prefix))
        ):
            hits.append((node.lineno, node.module))
    return sorted(hits)


def runtime_imports_matching(tree: ast.Module, root_pkg: str) -> list[int]:
    """Return sorted line numbers of ``root_pkg`` imports outside ``if TYPE_CHECKING:`` guards."""
    prefix = f"{root_pkg}."
    lines: list[int] = []

    def _visit(stmts: list[ast.stmt]) -> None:
        for stmt in stmts:
            if isinstance(stmt, ast.If) and is_type_checking_guard(stmt):
                _visit(stmt.orelse)
                continue
            if isinstance(stmt, ast.Import):
                if any(a.name == root_pkg or a.name.startswith(prefix) for a in stmt.names):
                    lines.append(stmt.lineno)
            elif (
                isinstance(stmt, ast.ImportFrom)
                and stmt.level == 0
                and stmt.module
                and (stmt.module == root_pkg or stmt.module.startswith(prefix))
            ):
                lines.append(stmt.lineno)
            else:
                for field in ("body", "orelse", "finalbody"):
                    child = getattr(stmt, field, None)
                    if isinstance(child, list) and child and isinstance(child[0], ast.stmt):
                        _visit(child)
                for handler in getattr(stmt, "handlers", ()):
                    _visit(handler.body)
                for case in getattr(stmt, "cases", ()):
                    _visit(case.body)

    _visit(tree.body)
    return sorted(lines)


def parse_literal_all(tree: ast.Module) -> tuple[list[str] | None, list[str]]:
    """Extract top-level ``__all__`` string list/tuple, returning ``(names, structure_issues)``."""
    all_node: ast.expr | None = None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets
        ):
            all_node = node.value
            break
        if (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "__all__"
        ):
            all_node = node.value
            break
    if all_node is None:
        return None, ["missing explicit __all__"]
    if not isinstance(all_node, (ast.List, ast.Tuple)):
        return None, ["__all__ must be a literal list or tuple of strings"]
    names: list[str] = []
    issues: list[str] = []
    for elt in all_node.elts:
        if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
            names.append(elt.value)
        else:
            issues.append("__all__ elements must be string literals")
    return names, issues


def public_all_exports_violations(source: str, filename: str = "<string>") -> list[str]:
    """Require an explicit literal ``__all__`` with zero leading-underscore exported names."""
    names, issues = parse_literal_all(parse_source_ast(source, filename))
    if names is None:
        return issues
    issues.extend(
        f"exported name {name!r} in __all__ must not start with '_'"
        for name in names
        if name.startswith("_")
    )
    return issues


def vendor_init_docstring_only_violations(source: str, filename: str = "<string>") -> list[str]:
    """Ensure vendor ``__init__.py`` stays docstring-only (no imports or ``__getattr__``)."""
    tree = parse_source_ast(source, filename)
    issues: list[str] = []
    for idx, stmt in enumerate(tree.body):
        is_doc = (
            idx == 0
            and isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, str)
        )
        if not is_doc:
            issues.append(
                f"L{stmt.lineno}: vendor __init__.py must be docstring-only "
                f"(found {type(stmt).__name__}); import submodules directly"
            )
    return issues


def inline_import_hits(
    source: str,
    filename: str = "<string>",
    *,
    allow_dispatch_vendor_backend: bool = False,
    allow_lazy_compile_hooks: bool = False,
) -> list[tuple[int, str]]:
    """Return sorted ``(lineno, module)`` imports nested inside function/method bodies."""
    tree = parse_source_ast(source, filename)
    hits: list[tuple[int, str]] = []

    def _visit(node: ast.AST, depth: int) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            depth += 1
        elif depth > 0 and isinstance(node, ast.Import):
            hits.extend((node.lineno, alias.name) for alias in node.names)
            return
        elif depth > 0 and isinstance(node, ast.ImportFrom):
            if (
                allow_dispatch_vendor_backend
                and node.level == 1
                and node.module in ("_nvidia.backend", "_amd.backend")
            ):
                return
            if (
                allow_lazy_compile_hooks
                and node.level == 0
                and node.module is not None
                and node.module.startswith(("torch._dynamo.", "torch._functorch."))
            ):
                return
            hits.append((node.lineno, ("." * node.level) + (node.module or "")))
            return
        for child in ast.iter_child_nodes(node):
            _visit(child, depth)

    _visit(tree, 0)
    return sorted(hits)


@functools.cache
def resolve_src_import_targets(path: Path) -> frozenset[str]:
    """Return fully-qualified piper_kernels.* module/symbol targets imported by a src file."""
    rel = path.relative_to(SRC_ROOT)
    tree = parse_file_ast(path)
    targets: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "piper_kernels" or alias.name.startswith("piper_kernels."):
                    targets.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                if not node.module or not (
                    node.module == "piper_kernels" or node.module.startswith("piper_kernels.")
                ):
                    continue
                targets.add(node.module)
                targets.update(f"{node.module}.{alias.name}" for alias in node.names)
            else:
                base = list(rel.parts[:-1])
                up = node.level - 1
                if up > len(base):
                    continue
                prefix = ["piper_kernels", *base[: len(base) - up]]
                if node.module:
                    prefix.append(node.module)
                targets.add(".".join(prefix))
                targets.update(".".join([*prefix, alias.name]) for alias in node.names)
    return frozenset(targets)


def feature_owner(parts: tuple[str, ...]) -> str | None:
    """Return the owning feature package for a src/piper_kernels relative file path."""
    if len(parts) < 2:
        return None
    domain = parts[0]
    if domain in ("cache", "collectives"):
        return f"piper_kernels.{domain}"
    if domain in ("attention", "ops", "weights"):
        sub = parts[1].removesuffix(".py")
        return None if sub == "__init__" else f"piper_kernels.{domain}.{sub}"
    return None


def private_feature_target(parts: tuple[str, ...]) -> str | None:
    """Return the owning private feature for an import target, or None for public API imports."""
    if len(parts) < 2:
        return None
    domain, sub = parts[0], parts[1]
    if not sub.startswith("_") or (sub.startswith("__") and sub.endswith("__")):
        return None
    if domain in ("cache", "collectives"):
        return f"piper_kernels.{domain}"
    if domain in ("attention", "ops", "weights"):
        return f"piper_kernels.{domain}.{sub}"
    return None


def _resolve_import_from_edges(
    node: ast.ImportFrom,
    mod: str,
    rel: Path,
    known: set[str],
) -> set[str]:
    if node.level == 0:
        base = node.module or ""
    else:
        pkg_parts = list(rel.parts[:-1])
        up = node.level - 1
        if up > len(pkg_parts):
            return set()
        prefix = ["piper_kernels", *pkg_parts[: len(pkg_parts) - up]]
        if node.module:
            prefix.append(node.module)
        base = ".".join(prefix)

    edges: set[str] = set()
    matched_submodule = False
    for alias in node.names:
        candidate = f"{base}.{alias.name}" if base else alias.name
        if candidate in known and candidate != mod:
            edges.add(candidate)
            matched_submodule = True
    if (
        base in known
        and base != mod
        and (node.module is not None or not matched_submodule)
        and any(f"{base}.{alias.name}" not in known for alias in node.names)
    ):
        edges.add(base)
    return edges


@functools.lru_cache(maxsize=1)
def known_src_modules() -> frozenset[str]:
    mods: set[str] = set()
    for path in iter_python_files(SRC_ROOT):
        rel = path.relative_to(SRC_ROOT)
        parts = rel.parts[:-1] if rel.name == "__init__.py" else (*rel.parts[:-1], rel.stem)
        mods.add(".".join(("piper_kernels", *parts)))
    return frozenset(mods)


@functools.lru_cache(maxsize=1)
def build_src_module_graph() -> dict[str, set[str]]:
    """Build exact internal module dependency adjacency map across src/piper_kernels/."""
    mod_for_path: dict[Path, str] = {}
    for path in iter_python_files(SRC_ROOT):
        rel = path.relative_to(SRC_ROOT)
        parts = rel.parts[:-1] if rel.name == "__init__.py" else (*rel.parts[:-1], rel.stem)
        mod_for_path[path] = ".".join(("piper_kernels", *parts))

    known = set(mod_for_path.values())
    adjacency: dict[str, set[str]] = {mod: set() for mod in known}
    for path, mod in mod_for_path.items():
        rel = path.relative_to(SRC_ROOT)
        for node in ast.walk(parse_file_ast(path)):
            if isinstance(node, ast.Import):
                adjacency[mod].update(
                    alias.name for alias in node.names if alias.name in known and alias.name != mod
                )
            elif isinstance(node, ast.ImportFrom):
                adjacency[mod].update(_resolve_import_from_edges(node, mod, rel, known))
    return adjacency


@functools.lru_cache(maxsize=1)
def l0_pure_jit_modules() -> frozenset[str]:
    mods: set[str] = set()
    for path in iter_python_files(SRC_ROOT):
        rel = path.relative_to(SRC_ROOT)
        if rel.parts[0].removesuffix(".py") not in L0_SHARED_MODULES:
            continue
        if not has_jit_decorator(parse_file_ast(path)):
            continue
        parts = rel.parts[:-1] if rel.name == "__init__.py" else (*rel.parts[:-1], rel.stem)
        mods.add(".".join(("piper_kernels", *parts)))
    return frozenset(mods)


def exact_allowlist_violations(
    actual: set[typing.Any] | frozenset[typing.Any],
    allowlist: AbstractSet[typing.Any],
    *,
    label: str,
    guidance: str,
) -> list[str]:
    """Compare an actual item set against an exact allowlist (no unexpected or stale items)."""
    issues: list[str] = []
    unexpected = sorted(actual - set(allowlist))
    if unexpected:
        issues.append(f"Unexpected {label} entries ({guidance}): {unexpected}")
    stale = sorted(set(allowlist) - actual)
    if stale:
        issues.append(
            f"Tighten {label} in tests/architecture/ by removing resolved entries: {stale}"
        )
    return issues


def assert_exact_allowlist(
    actual: set[typing.Any] | frozenset[typing.Any],
    allowlist: AbstractSet[typing.Any],
    *,
    label: str,
    guidance: str,
) -> None:
    issues = exact_allowlist_violations(actual, allowlist, label=label, guidance=guidance)
    assert not issues, "\n".join(issues)


def per_file_ratchet_violations(
    actual: typing.Mapping[str, int],
    ceiling: typing.Mapping[str, int],
    *,
    label: str,
    guidance: str,
) -> list[str]:
    """Compare per-file counts against a sorted ceiling map (no new/exceeded/stale files)."""
    issues: list[str] = []
    unexpected = sorted(set(actual) - set(ceiling))
    if unexpected:
        issues.append(f"New {label} files not in allowlist ({guidance}): {unexpected}")
    exceeded = {
        rel: (count, ceiling[rel])
        for rel, count in sorted(actual.items())
        if rel in ceiling and count > ceiling[rel]
    }
    if exceeded:
        issues.append(f"{label} counts exceeded per-file ceilings ({guidance}): {exceeded}")
    stale = sorted(set(ceiling) - set(actual))
    if stale:
        issues.append(
            f"Tighten {label} allowlist in tests/architecture/ by removing resolved files: {stale}"
        )
    return issues


def assert_per_file_ratchet(
    actual: typing.Mapping[str, int],
    ceiling: typing.Mapping[str, int],
    *,
    label: str,
    guidance: str,
) -> None:
    issues = per_file_ratchet_violations(actual, ceiling, label=label, guidance=guidance)
    assert not issues, "\n".join(issues)
