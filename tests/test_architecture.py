"""Repository architecture, containment, and boundary guardrails.

Keep legacy allowlists and ceilings strictly non-increasing: remove entries and
lower ceilings whenever cleanup lands, and never expand a legacy allowlist
without explicit justification and review.
"""

import ast
import importlib
import types
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _REPO_ROOT / "src" / "piper_kernels"
_TESTS_ROOT = _REPO_ROOT / "tests"
_BENCHMARKS_ROOT = _REPO_ROOT / "benchmarks"
_SCRIPTS_ROOT = _REPO_ROOT / "scripts"

# Legacy FX/fusion surfaces remain strictly zero (direct format-polymorphic dispatch only).
_MAX_FUSION_PACKAGES = 0
_MAX_COMPILER_PASSES = 0
_MAX_PATTERN_MATCHER_PASSES = 0

# Explicit manifest of all torch.library.custom_op registrations in src/piper_kernels/.
# Adding or removing a custom_op shows up directly in PR diffs here.
_REGISTERED_CUSTOM_OPS = frozenset(
    {
        "piper_kernels::causal_conv1d",
        "piper_kernels::convrot_int8_add_",
        "piper_kernels::convrot_int8_addmm_",
        "piper_kernels::convrot_int8_conv3d",
        "piper_kernels::convrot_int8_ffn",
        "piper_kernels::convrot_int8_ffn_update_",
        "piper_kernels::convrot_int8_linear",
        "piper_kernels::convrot_int8_linear_prepared",
        "piper_kernels::convrot_int8_piper_project_key",
        "piper_kernels::convrot_int8_piper_project_value",
        "piper_kernels::convrot_int8_piper_projected_query_attention_output",
        "piper_kernels::convrot_int8_piper_projected_query_attention_residual_add_",
        "piper_kernels::convrot_int8_prepare_input",
        "piper_kernels::convrot_int8_sparse_piper_project_key",
        "piper_kernels::convrot_int8_sparse_piper_project_value",
        "piper_kernels::convrot_int8_sparse_piper_projected_query_attention_output",
        "piper_kernels::convrot_int8_sparse_piper_projected_query_attention_residual_add_",
        "piper_kernels::convrot_trellis_linear",
        "piper_kernels::gated_delta_net",
        "piper_kernels::moe_ffn",
        "piper_kernels::moe_ffn_",
        "piper_kernels::piper_attention",
        "piper_kernels::sparse_indexer_topk",
        "piper_kernels::sparse_piper_attention",
        "piper_kernels::trellis_attention_decode",
        "piper_kernels::trellis_kv_freeze_pages_",
    }
)

# Exact public package surface: every other file/dir in src/piper_kernels/ must start with `_`.
_PUBLIC_PACKAGE_INITS = frozenset(
    {
        "src/piper_kernels/__init__.py",
        "src/piper_kernels/attention/__init__.py",
        "src/piper_kernels/collectives/__init__.py",
        "src/piper_kernels/ops/__init__.py",
        "src/piper_kernels/weights/__init__.py",
        "src/piper_kernels/weights/gguf/__init__.py",
        "src/piper_kernels/weights/trellis/__init__.py",
    }
)

# Domain dependency layers: L0 shared toolbox -> L1 weights -> L2 ops/collectives -> L3 attention.
_L0_SHARED_MODULES = frozenset(
    {
        "_input_activations",
        "_residual",
        "_source_hash",
        "_stochastic_quantization",
        "_triton",
        "_validation",
    }
)
_ZERO_INTERNAL_DEP_MODULES = frozenset({"_triton", "_validation"})
_DOMAIN_LAYERS: dict[str, int] = {
    **dict.fromkeys(_L0_SHARED_MODULES, 0),
    "weights": 1,
    "ops": 2,
    "collectives": 2,
    "attention": 3,
}

# Grandfathered domain-layer violations (shrink to zero; never add new entries).
_LEGACY_DOMAIN_LAYER_IMPORTS: frozenset[tuple[str, str]] = frozenset(
    {
        ("src/piper_kernels/collectives/_ops.py", "piper_kernels.ops"),
        ("src/piper_kernels/collectives/_reference.py", "piper_kernels.ops"),
        ("src/piper_kernels/ops/_linear/_ops.py", "piper_kernels.collectives"),
        ("src/piper_kernels/weights/_convrot/int8/tensor.py", "piper_kernels.ops"),
        ("src/piper_kernels/weights/_convrot/int8/triton.py", "piper_kernels.collectives"),
        ("src/piper_kernels/weights/_convrot/trellis/tensor.py", "piper_kernels.ops"),
    }
)

# Shared internal toolboxes that features may legally import from.
_SHARED_INTERNAL_TOOLBOXES = frozenset(
    {
        "piper_kernels._input_activations",
        "piper_kernels._residual",
        "piper_kernels._source_hash",
        "piper_kernels._stochastic_quantization",
        "piper_kernels._triton",
        "piper_kernels._validation",
        "piper_kernels.attention._kernels",
        "piper_kernels.attention._scheduling",
        "piper_kernels.attention._validation",
        "piper_kernels.weights._convrot",
        "piper_kernels.weights._dispatch",
        "piper_kernels.weights._matmul",
        "piper_kernels.weights._sharding",
        "piper_kernels.weights._update",
        "piper_kernels.weights._views",
        "piper_kernels.weights.gguf",
        "piper_kernels.weights.trellis",
    }
)

# Grandfathered feature-to-feature private imports (keyed by feature so splitting files
# inside an existing feature never breaks this list; never add new cross-feature edges).
_LEGACY_CROSS_FEATURE_IMPORTS: frozenset[tuple[str, str]] = frozenset(
    {
        ("piper_kernels.attention._convrot_int8", "piper_kernels.attention._convrot_int8_piper"),
        (
            "piper_kernels.attention._convrot_int8",
            "piper_kernels.attention._convrot_int8_sparse_piper",
        ),
        ("piper_kernels.attention._convrot_int8", "piper_kernels.attention._ops"),
        ("piper_kernels.attention._convrot_int8", "piper_kernels.attention._piper"),
        ("piper_kernels.attention._convrot_int8", "piper_kernels.attention._sparse_piper"),
        ("piper_kernels.attention._convrot_int8", "piper_kernels.ops._linear"),
        (
            "piper_kernels.attention._convrot_int8_piper",
            "piper_kernels.attention._convrot_int8_projection",
        ),
        ("piper_kernels.attention._convrot_int8_piper", "piper_kernels.attention._fusion"),
        ("piper_kernels.attention._convrot_int8_piper", "piper_kernels.attention._piper"),
        ("piper_kernels.attention._convrot_int8_piper", "piper_kernels.ops._linear"),
        ("piper_kernels.attention._convrot_int8_projection", "piper_kernels.attention._fusion"),
        ("piper_kernels.attention._convrot_int8_projection", "piper_kernels.ops._linear"),
        (
            "piper_kernels.attention._convrot_int8_sparse_piper",
            "piper_kernels.attention._convrot_int8_projection",
        ),
        ("piper_kernels.attention._convrot_int8_sparse_piper", "piper_kernels.attention._fusion"),
        (
            "piper_kernels.attention._convrot_int8_sparse_piper",
            "piper_kernels.attention._sparse_piper",
        ),
        ("piper_kernels.attention._convrot_int8_sparse_piper", "piper_kernels.ops._linear"),
        ("piper_kernels.attention._fusion", "piper_kernels.attention._sparse_piper"),
        ("piper_kernels.attention._ops", "piper_kernels.attention._convrot_int8"),
        ("piper_kernels.attention._ops", "piper_kernels.attention._piper"),
        ("piper_kernels.attention._ops", "piper_kernels.attention._sparse_piper"),
        ("piper_kernels.attention._ops", "piper_kernels.ops._linear"),
        ("piper_kernels.collectives", "piper_kernels.ops._recurrent"),
        ("piper_kernels.ops._ffn", "piper_kernels.ops._linear"),
        ("piper_kernels.ops._linear", "piper_kernels.collectives"),
        ("piper_kernels.ops._linear", "piper_kernels.ops._moe"),
        ("piper_kernels.ops._linear", "piper_kernels.ops._recurrent"),
        ("piper_kernels.ops._moe", "piper_kernels.ops._linear"),
        ("piper_kernels.weights._convrot", "piper_kernels.collectives"),
        ("piper_kernels.weights._convrot", "piper_kernels.ops._conv3d"),
        ("piper_kernels.weights._convrot", "piper_kernels.ops._linear"),
    }
)

# Grandfathered imports reaching into another feature's _nvidia/ or _amd/ vendor folder.
_LEGACY_CROSS_FEATURE_VENDOR_IMPORTS: frozenset[tuple[str, str]] = frozenset(
    {
        (
            "piper_kernels.attention._convrot_int8_piper",
            "piper_kernels.attention._convrot_int8_projection._amd",
        ),
        (
            "piper_kernels.attention._convrot_int8_piper",
            "piper_kernels.attention._convrot_int8_projection._nvidia",
        ),
        (
            "piper_kernels.attention._convrot_int8_piper",
            "piper_kernels.attention._piper._nvidia",
        ),
        (
            "piper_kernels.attention._convrot_int8_projection",
            "piper_kernels.ops._linear.convrot.int8._nvidia",
        ),
        (
            "piper_kernels.attention._convrot_int8_sparse_piper",
            "piper_kernels.attention._convrot_int8_projection._amd",
        ),
        (
            "piper_kernels.attention._convrot_int8_sparse_piper",
            "piper_kernels.attention._convrot_int8_projection._nvidia",
        ),
        (
            "piper_kernels.attention._convrot_int8_sparse_piper",
            "piper_kernels.attention._sparse_piper._nvidia",
        ),
    }
)

# Legacy tests that inspect src/ ASTs (empty: zero AST tests outside this file).
_TEST_AST_ALLOWLIST: frozenset[str] = frozenset()

# Only the ptxas spill-sidecar helper may force a single recovery compile on sidecar miss.
_TRITON_ALWAYS_COMPILE_ALLOWLIST = frozenset({"tests/_nvidia_resources.py"})

# Legacy private piper_kernels imports in benchmarks/ (lower/delete on cleanup).
_BENCHMARK_PRIVATE_IMPORT_MAX: dict[str, int] = {
    "benchmarks/bench_recurrent.py": 1,
    "benchmarks/lib/attention_tuning.py": 4,
    "benchmarks/lib/sparse_piper.py": 1,
    "benchmarks/lib/suite_attention.py": 8,
    "benchmarks/lib/suite_pipeline.py": 5,
    "benchmarks/lib/suite_weights.py": 4,
    "benchmarks/tune_convrot_int8_linear.py": 3,
    "benchmarks/tune_piper_attention.py": 4,
}

# Legacy private-plumbing imports in tests/ (exempting *.reference and _triton.targets).
_MAX_TEST_PRIVATE_IMPORT_FILES = 104
_MAX_TEST_PRIVATE_IMPORTS = 346

# Legacy private-global monkeypatch totals in tests/ (lower as tests decouple).
_MAX_TEST_PRIVATE_MONKEYPATCH_FILES = 15
_MAX_TEST_PRIVATE_MONKEYPATCHES = 56

_PASS_BASE_NAMES = frozenset(
    {
        "CustomGraphPass",
        "CustomInferenceAwareGraphPass",
        "CustomPassBase",
    }
)


def _iter_python_files(directory: Path) -> list[Path]:
    return sorted(path for path in directory.rglob("*.py") if "__pycache__" not in path.parts)


def _callable_name(func: ast.expr) -> str:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return ""


def _custom_op_name(node: ast.Call) -> str | None:
    if _callable_name(node.func) != "custom_op":
        return None
    name_arg: ast.expr | None = node.args[0] if node.args else None
    if name_arg is None:
        name_arg = next(
            (kw.value for kw in node.keywords if kw.arg == "name"),
            None,
        )
    if (
        isinstance(name_arg, ast.Constant)
        and isinstance(name_arg.value, str)
        and "::" in name_arg.value
    ):
        return name_arg.value
    return None


def _resolve_src_import_targets(path: Path) -> set[str]:
    """Return fully-qualified piper_kernels.* module/symbol targets imported by a src file."""
    rel = path.relative_to(_SRC_ROOT)
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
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
                for alias in node.names:
                    targets.add(f"{node.module}.{alias.name}")
            else:
                base = list(rel.parts[:-1])
                up = node.level - 1
                if up > len(base):
                    continue
                prefix = ["piper_kernels", *base[: len(base) - up]]
                if node.module:
                    prefix.append(node.module)
                targets.add(".".join(prefix))
                for alias in node.names:
                    targets.add(".".join([*prefix, alias.name]))
    return targets


def _feature_owner(parts: tuple[str, ...]) -> str | None:
    """Return the owning feature package for a src/piper_kernels relative file path."""
    if len(parts) < 2:
        return None
    domain = parts[0]
    if domain == "collectives":
        return "piper_kernels.collectives"
    if domain in ("attention", "ops", "weights"):
        sub = parts[1].removesuffix(".py")
        if sub == "__init__":
            return None
        return f"piper_kernels.{domain}.{sub}"
    return None


def _private_feature_target(parts: tuple[str, ...]) -> str | None:
    """Return the owning private feature for an import target, or None for public API imports."""
    if len(parts) < 2:
        return None
    domain, sub = parts[0], parts[1]
    if not sub.startswith("_") or (sub.startswith("__") and sub.endswith("__")):
        return None
    if domain == "collectives":
        return "piper_kernels.collectives"
    if domain in ("attention", "ops", "weights"):
        return f"piper_kernels.{domain}.{sub}"
    return None


def _is_exempt_test_import(module: str, imported_name: str | None = None) -> bool:
    """Allow tests to import authoritative reference.py specs and AcceleratorTarget."""
    parts = module.split(".")
    if parts[0] != "piper_kernels":
        return True
    if module == "piper_kernels._triton.targets" or (
        module == "piper_kernels._triton" and imported_name == "targets"
    ):
        return True
    if parts[-1] in ("reference", "_reference"):
        return imported_name is None or not imported_name.startswith("_")
    return imported_name in ("reference", "_reference")


def _count_private_piper_imports(path: Path, *, exempt_test_contracts: bool = False) -> int:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    count = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                parts = alias.name.split(".")
                if parts[0] == "piper_kernels" and any(part.startswith("_") for part in parts[1:]):
                    if exempt_test_contracts and _is_exempt_test_import(alias.name):
                        continue
                    count += 1
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            parts = node.module.split(".")
            if parts[0] != "piper_kernels":
                continue
            module_is_private = any(part.startswith("_") for part in parts[1:])
            for alias in node.names:
                if not (module_is_private or alias.name.startswith("_")):
                    continue
                if exempt_test_contracts and _is_exempt_test_import(node.module, alias.name):
                    continue
                count += 1
    return count


def _private_piper_import_names(tree: ast.AST) -> set[str]:
    """Return local names bound to private piper_kernels modules or symbols."""
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                parts = alias.name.split(".")
                if (
                    parts[0] == "piper_kernels"
                    and any(part.startswith("_") for part in parts[1:])
                    and alias.asname
                ):
                    names.add(alias.asname)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            parts = node.module.split(".")
            if parts[0] != "piper_kernels":
                continue
            module_is_private = any(part.startswith("_") for part in parts[1:])
            for alias in node.names:
                if module_is_private or alias.name.startswith("_"):
                    names.add(alias.asname or alias.name)
    return names


def _is_private_string(expr: ast.expr | None) -> bool:
    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        return expr.value.startswith("_") or "._" in expr.value
    if isinstance(expr, ast.JoinedStr):
        first = expr.values[0] if expr.values else None
        if (
            isinstance(first, ast.Constant)
            and isinstance(first.value, str)
            and first.value.startswith("_")
        ):
            return True
        return any(
            isinstance(item, ast.Constant) and isinstance(item.value, str) and "._" in item.value
            for item in expr.values
        )
    return False


def _expr_is_private_target(expr: ast.expr | None, private_imports: set[str]) -> bool:
    current = expr
    while isinstance(current, ast.Attribute):
        if current.attr.startswith("_"):
            return True
        current = current.value
    if isinstance(current, ast.Name):
        return current.id.startswith("_") or current.id in private_imports
    if isinstance(current, ast.Call) and _callable_name(current.func) == "getattr" and current.args:
        return _expr_is_private_target(current.args[0], private_imports) or (
            len(current.args) >= 2 and _is_private_string(current.args[1])
        )
    return False


def _count_private_monkeypatches_in_source(source: str, filename: str = "<string>") -> int:
    """Count private-global monkeypatch/mock.patch calls in one Python source string."""
    tree = ast.parse(source, filename=filename)
    private_imports = _private_piper_import_names(tree)
    count = 0
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        kind: str | None = None
        if isinstance(node.func, ast.Attribute) and node.func.attr in ("setattr", "delattr"):
            kind = "monkeypatch"
        elif _callable_name(node.func) == "patch":
            kind = "patch"
        elif (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "object"
            and _callable_name(node.func.value) == "patch"
        ):
            kind = "patch_object"
        if kind is None:
            continue

        keywords = {kw.arg: kw.value for kw in node.keywords if kw.arg is not None}
        target_expr = node.args[0] if node.args else keywords.get("target")
        if kind == "patch":
            attr_expr = None
        elif kind == "patch_object":
            attr_expr = node.args[1] if len(node.args) >= 2 else keywords.get("attribute")
        else:
            is_string_target = (
                isinstance(target_expr, ast.Constant) and isinstance(target_expr.value, str)
            ) or isinstance(target_expr, ast.JoinedStr)
            attr_expr = (
                None
                if is_string_target
                else (
                    node.args[1]
                    if len(node.args) >= 2
                    else (keywords.get("name") or keywords.get("attribute"))
                )
            )

        if (
            _is_private_string(target_expr)
            or _is_private_string(attr_expr)
            or _expr_is_private_target(target_expr, private_imports)
        ):
            count += 1
    return count


def _count_private_monkeypatches(path: Path) -> int:
    return _count_private_monkeypatches_in_source(path.read_text(encoding="utf-8"), str(path))


def _imports_ast(path: Path) -> bool:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(alias.name == "ast" for alias in node.names):
            return True
        if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module == "ast":
            return True
    return False


def _uses_always_compile(path: Path) -> bool:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == "always_compile":
            return True
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and node.value in {"always_compile", "TRITON_ALWAYS_COMPILE"}
        ):
            return True
    return False


def _collect_src_ops_and_passes() -> tuple[set[str], int, int]:
    custom_ops: set[str] = set()
    compiler_passes = 0
    pattern_matcher_passes = 0
    for path in _iter_python_files(_SRC_ROOT):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                op_name = _custom_op_name(node)
                if op_name is not None:
                    custom_ops.add(op_name)
                elif _callable_name(node.func) == "PatternMatcherPass":
                    pattern_matcher_passes += 1
            elif isinstance(node, ast.ClassDef) and any(
                _callable_name(base) in _PASS_BASE_NAMES for base in node.bases
            ):
                compiler_passes += 1
    return custom_ops, compiler_passes, pattern_matcher_passes


def _fusion_subpackages() -> list[str]:
    fusions_dir = _SRC_ROOT / "fusions"
    if not fusions_dir.exists():
        return []
    return sorted(
        entry.name
        for entry in fusions_dir.iterdir()
        if entry.is_dir() and _iter_python_files(entry)
    )


def test_strict_public_package_surface() -> None:
    """Enforce that only the declared public packages are unprefixed in src/piper_kernels/."""
    actual_public_files: set[str] = set()
    for path in _iter_python_files(_SRC_ROOT):
        rel = path.relative_to(_SRC_ROOT)
        parts = rel.parts[:-1] if rel.name == "__init__.py" else rel.parts
        if not any(part.startswith("_") for part in parts):
            actual_public_files.add(path.relative_to(_REPO_ROOT).as_posix())

    assert actual_public_files == _PUBLIC_PACKAGE_INITS, (
        "All internal modules/directories under src/piper_kernels/ must start with '_'. "
        f"Unexpected: {sorted(actual_public_files - _PUBLIC_PACKAGE_INITS)}, "
        f"Missing: {sorted(_PUBLIC_PACKAGE_INITS - actual_public_files)}"
    )

    domain_owners: dict[int, tuple[str, str]] = {}
    root_mod = importlib.import_module("piper_kernels")
    domain_symbol_ids: set[int] = set()
    for init_rel in sorted(_PUBLIC_PACKAGE_INITS):
        pkg_parts = Path(init_rel).relative_to("src").parts[:-1]
        pkg_name = ".".join(pkg_parts)
        mod = importlib.import_module(pkg_name)
        exports = getattr(mod, "__all__", None)
        assert isinstance(exports, list), f"{pkg_name} must define __all__ as a list"
        assert exports, f"{pkg_name} must define a non-empty __all__"
        for sym in exports:
            assert hasattr(mod, sym), f"{pkg_name}.__all__ lists missing attribute {sym!r}"
            obj = getattr(mod, sym)
            if pkg_name == "piper_kernels" or isinstance(obj, types.ModuleType):
                continue
            obj_id = id(obj)
            assert obj_id not in domain_owners, (
                f"Public symbol {sym!r} exported in multiple domains: "
                f"{domain_owners[obj_id]} and {(pkg_name, sym)}"
            )
            domain_owners[obj_id] = (pkg_name, sym)
            domain_symbol_ids.add(obj_id)

    for sym in root_mod.__all__:
        obj = getattr(root_mod, sym)
        if not isinstance(obj, types.ModuleType):
            assert id(obj) in domain_symbol_ids, (
                f"Top-level piper_kernels.{sym} must also have a canonical domain export"
            )


def test_registered_custom_ops_and_no_fx_passes() -> None:
    """Keep custom_ops explicitly listed and block Inductor FX compiler passes."""
    fusion_packages = _fusion_subpackages()
    actual_ops, compiler_passes, pattern_matcher_passes = _collect_src_ops_and_passes()

    assert len(fusion_packages) <= _MAX_FUSION_PACKAGES, (
        f"Legacy fusions/ subpackages are disallowed: {fusion_packages}"
    )
    unexpected_ops = sorted(actual_ops - _REGISTERED_CUSTOM_OPS)
    assert not unexpected_ops, (
        "New torch.library.custom_op registrations must be justified (only split when "
        "PyTorch's schema forces it) and added to _REGISTERED_CUSTOM_OPS in "
        f"tests/test_architecture.py: {unexpected_ops}"
    )
    stale_ops = sorted(_REGISTERED_CUSTOM_OPS - actual_ops)
    assert not stale_ops, (
        "Remove deleted custom_ops from _REGISTERED_CUSTOM_OPS in "
        f"tests/test_architecture.py: {stale_ops}"
    )
    assert compiler_passes <= _MAX_COMPILER_PASSES, (
        f"Inductor FX compiler passes are not used in piper-kernels (found {compiler_passes}); "
        "fused operators dispatch directly through public APIs (see AGENTS.md)."
    )
    assert pattern_matcher_passes <= _MAX_PATTERN_MATCHER_PASSES, (
        f"PatternMatcherPass is not used in piper-kernels (found {pattern_matcher_passes}); "
        "fused operators dispatch directly through public APIs (see AGENTS.md)."
    )


def test_domain_dependency_layers() -> None:
    """Enforce one-way domain layers (L0 -> weights -> ops/collectives -> attention)."""
    violations: set[tuple[str, str]] = set()
    for path in _iter_python_files(_SRC_ROOT):
        rel = path.relative_to(_SRC_ROOT)
        if rel == Path("__init__.py"):
            continue
        rel_posix = path.relative_to(_REPO_ROOT).as_posix()
        src_domain = rel.parts[0].removesuffix(".py")
        src_layer = _DOMAIN_LAYERS.get(src_domain)
        assert src_layer is not None, (
            f"Unclassified top-level module/package under src/piper_kernels/: {src_domain!r}. "
            "Add it to _DOMAIN_LAYERS in tests/test_architecture.py."
        )
        for target in _resolve_src_import_targets(path):
            parts = target.split(".")[1:]
            if not parts:
                continue
            dst_domain = parts[0]
            if dst_domain == src_domain or dst_domain not in _DOMAIN_LAYERS:
                continue
            dst_layer = _DOMAIN_LAYERS[dst_domain]
            if (
                src_domain in _ZERO_INTERNAL_DEP_MODULES
                or src_layer < dst_layer
                or {src_domain, dst_domain} == {"ops", "collectives"}
            ):
                violations.add((rel_posix, f"piper_kernels.{dst_domain}"))

    unexpected = sorted(violations - _LEGACY_DOMAIN_LAYER_IMPORTS)
    assert not unexpected, (
        "Domain layering violation (L0 -> weights -> ops/collectives -> attention, "
        "no ops <-> collectives cycles; move shared GPU helpers to L0 instead): "
        f"{unexpected}"
    )
    stale = sorted(_LEGACY_DOMAIN_LAYER_IMPORTS - violations)
    assert not stale, (
        "Tighten _LEGACY_DOMAIN_LAYER_IMPORTS in tests/test_architecture.py by removing "
        f"resolved violations: {stale}"
    )


def test_feature_fire_doors_and_vendor_isolation() -> None:
    """Keep features self-contained and block sideways imports into other features' internals."""
    cross_feature: set[tuple[str, str]] = set()
    vendor_leaks: set[tuple[str, str]] = set()
    for path in _iter_python_files(_SRC_ROOT):
        rel = path.relative_to(_SRC_ROOT)
        if rel == Path("__init__.py") or (len(rel.parts) == 2 and rel.name == "__init__.py"):
            continue
        src_feature = _feature_owner(rel.parts)
        if src_feature is None:
            continue
        src_pkg = ".".join(["piper_kernels", *rel.parts[:-1]])
        for target in _resolve_src_import_targets(path):
            parts = tuple(target.split(".")[1:])
            dst_feature = _private_feature_target(parts)
            if (
                dst_feature is not None
                and dst_feature != src_feature
                and dst_feature not in _SHARED_INTERNAL_TOOLBOXES
            ):
                cross_feature.add((src_feature, dst_feature))
            for idx, part in enumerate(parts):
                if part in ("_nvidia", "_amd"):
                    owner = ".".join(["piper_kernels", *parts[:idx]])
                    is_own_vendor = src_pkg == owner or src_pkg.startswith(owner + ".")
                    is_shared_toolbox_vendor = (
                        owner.startswith("piper_kernels.attention._kernels")
                        or owner == "piper_kernels.weights.trellis"
                    )
                    if not is_own_vendor and not is_shared_toolbox_vendor:
                        vendor_leaks.add(
                            (src_feature, ".".join(["piper_kernels", *parts[: idx + 1]]))
                        )
                    break

    unexpected_feature = sorted(cross_feature - _LEGACY_CROSS_FEATURE_IMPORTS)
    assert not unexpected_feature, (
        "New cross-feature private import blocked (use public domain APIs or promote shared "
        "GPU/validation building blocks to a Layer 0 toolbox instead; see AGENTS.md): "
        f"{unexpected_feature}"
    )
    stale_feature = sorted(_LEGACY_CROSS_FEATURE_IMPORTS - cross_feature)
    assert not stale_feature, (
        "Tighten _LEGACY_CROSS_FEATURE_IMPORTS in tests/test_architecture.py by removing "
        f"resolved edges: {stale_feature}"
    )

    unexpected_vendor = sorted(vendor_leaks - _LEGACY_CROSS_FEATURE_VENDOR_IMPORTS)
    assert not unexpected_vendor, (
        "New cross-feature _nvidia/_amd vendor import blocked (promote shared GPU helpers to a "
        f"Layer 0 toolbox instead; see docs/dev/accelerators.md): {unexpected_vendor}"
    )
    stale_vendor = sorted(_LEGACY_CROSS_FEATURE_VENDOR_IMPORTS - vendor_leaks)
    assert not stale_vendor, (
        "Tighten _LEGACY_CROSS_FEATURE_VENDOR_IMPORTS in tests/test_architecture.py by removing "
        f"resolved edges: {stale_vendor}"
    )


def test_package_init_docstrings() -> None:
    """Require every package __init__.py under src/piper_kernels/ to carry an overview docstring."""
    missing: list[str] = []
    for path in _iter_python_files(_SRC_ROOT):
        if path.name != "__init__.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        doc = ast.get_docstring(tree)
        if not doc or not doc.strip():
            missing.append(path.relative_to(_REPO_ROOT).as_posix())
    assert not missing, (
        "Every package __init__.py must have a brief plain-English overview docstring "
        f"(see docs/dev/writing-ops.md): {missing}"
    )


def test_no_new_ast_source_inspection_tests() -> None:
    """Prevent new tests from AST-parsing internal source modules."""
    actual = {
        path.relative_to(_REPO_ROOT).as_posix()
        for path in _iter_python_files(_TESTS_ROOT)
        if path.relative_to(_REPO_ROOT).as_posix() != "tests/test_architecture.py"
        and _imports_ast(path)
    }

    unexpected = sorted(actual - _TEST_AST_ALLOWLIST)
    assert not unexpected, (
        "New AST-based source-inspection tests are disallowed "
        f"(see docs/dev/testing-and-bugs.md#writing-tests): {unexpected}"
    )
    stale = sorted(_TEST_AST_ALLOWLIST - actual)
    assert not stale, (
        f"Remove cleaned-up files from _TEST_AST_ALLOWLIST in tests/test_architecture.py: {stale}"
    )


def test_no_always_compile_in_tests() -> None:
    """Prevent tests from bypassing Triton's persistent compiler cache."""
    actual = {
        path.relative_to(_REPO_ROOT).as_posix()
        for path in _iter_python_files(_TESTS_ROOT)
        if path.relative_to(_REPO_ROOT).as_posix() != "tests/test_architecture.py"
        and _uses_always_compile(path)
    }

    unexpected = sorted(actual - _TRITON_ALWAYS_COMPILE_ALLOWLIST)
    assert not unexpected, (
        "Do not disable Triton's compiler cache with always_compile or TRITON_ALWAYS_COMPILE "
        f"in tests (see docs/dev/testing-and-bugs.md#writing-tests): {unexpected}"
    )


def test_benchmark_private_import_ratchet() -> None:
    """Keep benchmarks decoupled from private piper_kernels internals."""
    actual_by_file: dict[str, int] = {}
    for path in _iter_python_files(_BENCHMARKS_ROOT):
        count = _count_private_piper_imports(path)
        if count > 0:
            actual_by_file[path.relative_to(_REPO_ROOT).as_posix()] = count

    unexpected = sorted(set(actual_by_file) - set(_BENCHMARK_PRIVATE_IMPORT_MAX))
    assert not unexpected, (
        "Benchmarks must use public piper_kernels APIs rather than private '_' internals "
        f"(see AGENTS.md): {unexpected}"
    )

    exceeded = {
        rel: (count, _BENCHMARK_PRIVATE_IMPORT_MAX[rel])
        for rel, count in sorted(actual_by_file.items())
        if count > _BENCHMARK_PRIVATE_IMPORT_MAX[rel]
    }
    assert not exceeded, f"Benchmark private import counts exceeded ratchet ceilings: {exceeded}"

    stale = sorted(set(_BENCHMARK_PRIVATE_IMPORT_MAX) - set(actual_by_file))
    assert not stale, (
        "Tighten _BENCHMARK_PRIVATE_IMPORT_MAX in tests/test_architecture.py by removing "
        f"cleaned-up files: {stale}"
    )


def test_test_private_import_ratchet() -> None:
    """Bound whitebox coupling to private plumbing in tests/ (exempting reference & targets)."""
    actual_by_file: dict[str, int] = {}
    for path in _iter_python_files(_TESTS_ROOT):
        count = _count_private_piper_imports(path, exempt_test_contracts=True)
        if count > 0:
            actual_by_file[path.relative_to(_REPO_ROOT).as_posix()] = count

    total_files = len(actual_by_file)
    total_imports = sum(actual_by_file.values())

    assert total_files <= _MAX_TEST_PRIVATE_IMPORT_FILES, (
        f"Files importing private piper_kernels plumbing grew to {total_files} "
        f"(max {_MAX_TEST_PRIVATE_IMPORT_FILES}); tests may import public APIs, *.reference, "
        "and piper_kernels._triton.targets (see docs/dev/testing-and-bugs.md#writing-tests)."
    )
    assert total_imports <= _MAX_TEST_PRIVATE_IMPORTS, (
        f"Private piper_kernels plumbing imports in tests/ grew to {total_imports} "
        f"(max {_MAX_TEST_PRIVATE_IMPORTS}); tests may import public APIs, *.reference, "
        "and piper_kernels._triton.targets (see docs/dev/testing-and-bugs.md#writing-tests)."
    )


def test_private_monkeypatch_ratchet() -> None:
    """Block new private-global monkeypatches across tests/."""
    actual_by_file: dict[str, int] = {}
    for path in _iter_python_files(_TESTS_ROOT):
        if path.relative_to(_REPO_ROOT).as_posix() == "tests/test_architecture.py":
            continue
        count = _count_private_monkeypatches(path)
        if count > 0:
            actual_by_file[path.relative_to(_REPO_ROOT).as_posix()] = count

    total_files = len(actual_by_file)
    total_patches = sum(actual_by_file.values())

    assert total_files <= _MAX_TEST_PRIVATE_MONKEYPATCH_FILES, (
        f"Files with private-global monkeypatches grew to {total_files} "
        f"(max {_MAX_TEST_PRIVATE_MONKEYPATCH_FILES}); test observable contracts or use "
        "explicit dependency injection instead (see docs/dev/testing-and-bugs.md#writing-tests)."
    )
    assert total_patches <= _MAX_TEST_PRIVATE_MONKEYPATCHES, (
        f"Private-global monkeypatches in tests/ grew to {total_patches} "
        f"(max {_MAX_TEST_PRIVATE_MONKEYPATCHES}); test observable contracts or use "
        "explicit dependency injection instead (see docs/dev/testing-and-bugs.md#writing-tests)."
    )


def test_architecture_detectors_catch_violations() -> None:
    """Verify helper classifiers catch private plumbing, feature leaks, and monkeypatches."""
    assert _private_feature_target(("weights", "QuantizedWeight")) is None
    assert _private_feature_target(("ops", "prepare_input")) is None
    assert _private_feature_target(("collectives", "CollectiveMailbox")) is None
    assert _private_feature_target(("attention", "piper_attention")) is None
    assert _private_feature_target(("weights", "__all__")) is None
    assert (
        _private_feature_target(("weights", "_convrot", "int8")) == "piper_kernels.weights._convrot"
    )
    assert _private_feature_target(("ops", "_linear", "_ops")) == "piper_kernels.ops._linear"
    assert _private_feature_target(("collectives", "_triton")) == "piper_kernels.collectives"
    assert _private_feature_target(("attention", "_piper", "_backend")) == (
        "piper_kernels.attention._piper"
    )

    assert _is_exempt_test_import("piper_kernels._triton.targets", "AcceleratorTarget")
    assert _is_exempt_test_import("piper_kernels._triton", "targets")
    assert _is_exempt_test_import("piper_kernels.attention._sparse_indexer.reference", "fn")
    assert _is_exempt_test_import("piper_kernels.attention._sparse_indexer", "reference")
    assert not _is_exempt_test_import(
        "piper_kernels.attention._sparse_indexer.reference", "_private_helper"
    )
    assert not _is_exempt_test_import("piper_kernels.ops._moe._ops", "moe_ffn")
    assert not _is_exempt_test_import("piper_kernels.attention._piper._backend", "select_backend")

    assert (
        _count_private_monkeypatches_in_source(
            'monkeypatch.setattr("pkg._mod._fn", fake)\n'
            'monkeypatch.setattr(mod, "_helper", fake)\n'
            'monkeypatch.setattr(_backend, "select_linear_backend", fake)\n'
            'monkeypatch.delattr(mod._private, "flag")\n'
            'patch("piper_kernels._backend.select")\n'
            'patch.object(mod, "_internal")\n'
            "from piper_kernels.ops._linear.convrot.int8 import _backend as linear_backend\n"
            'monkeypatch.setattr(linear_backend, "select_linear_backend", fake)\n'
            "from piper_kernels._triton.targets import AcceleratorTarget\n"
            'monkeypatch.setattr(AcceleratorTarget, "from_device", fake)\n'
        )
        == 8
    )
    assert (
        _count_private_monkeypatches_in_source(
            'monkeypatch.setattr(torch.cuda, "get_device_capability", fake)\n'
            'monkeypatch.setattr(sys, "platform", "linux")\n'
            'monkeypatch.setattr("torch.cuda.is_available", lambda: False)\n'
            'monkeypatch.setattr("pkg.mod.public", "_replacement_value")\n'
        )
        == 0
    )


def test_every_native_launch_and_descriptor_has_an_explicit_device_context() -> None:
    """Audit native launch ownership across src/ without importing optional dependencies."""
    unguarded: list[str] = []
    native_calls: list[str] = []

    class Audit(ast.NodeVisitor):
        depth = 0

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            if any(isinstance(d, ast.Attribute) and d.attr == "jit" for d in node.decorator_list):
                return
            self.generic_visit(node)

        def visit_With(self, node: ast.With) -> None:
            guarded = any(
                isinstance(item.context_expr, ast.Call)
                and ast.unparse(item.context_expr.func) in ("device_context", "torch.cuda.device")
                for item in node.items
            )
            self.depth += guarded
            self.generic_visit(node)
            self.depth -= guarded

        def visit_Call(self, node: ast.Call) -> None:
            if isinstance(node.func, ast.Subscript) or (
                isinstance(node.func, ast.Name)
                and node.func.id in ("TensorDescriptor", "install_uint8_int8_dot_hook")
            ):
                location = f"{path.relative_to(_SRC_ROOT)}:{node.lineno}"
                native_calls.append(location)
                if not self.depth:
                    unguarded.append(location)
            self.generic_visit(node)

    for path in _iter_python_files(_SRC_ROOT):
        Audit().visit(ast.parse(path.read_text(encoding="utf-8"), filename=str(path)))
    assert native_calls
    assert not unguarded, unguarded


_MATH_FLOAT_PREDICATES = frozenset({"isfinite", "isnan", "isinf"})
_RAW_MATH_FLOAT_PREDICATE_ALLOWLIST = frozenset({"src/piper_kernels/_validation.py"})


def _raw_math_float_predicates(path: Path) -> list[tuple[int, str]]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    math_aliases: set[str] = set()
    hits: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "math":
                    math_aliases.add(alias.asname or "math")
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module == "math":
            for alias in node.names:
                if alias.name in _MATH_FLOAT_PREDICATES:
                    hits.append((node.lineno, f"math.{alias.name}"))
    if math_aliases:
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id in math_aliases
                and node.attr in _MATH_FLOAT_PREDICATES
            ):
                hits.append((node.lineno, f"math.{node.attr}"))
    return sorted(hits)


def test_no_raw_math_float_predicates_in_src() -> None:
    """Require scalar finiteness checks in src/ to route through _validation.py."""
    actual: dict[str, list[tuple[int, str]]] = {}
    for path in _iter_python_files(_SRC_ROOT):
        hits = _raw_math_float_predicates(path)
        if hits:
            actual[path.relative_to(_REPO_ROOT).as_posix()] = hits

    unexpected = {
        rel: hits
        for rel, hits in sorted(actual.items())
        if rel not in _RAW_MATH_FLOAT_PREDICATE_ALLOWLIST
    }
    assert not unexpected, (
        "Use piper_kernels._validation helpers instead of raw math.isfinite/isnan/isinf "
        f"in src/piper_kernels/ (SymFloat-safe under torch.compile): {unexpected}"
    )
    stale = sorted(_RAW_MATH_FLOAT_PREDICATE_ALLOWLIST - set(actual))
    assert not stale, (
        "Remove unused entries from _RAW_MATH_FLOAT_PREDICATE_ALLOWLIST in "
        f"tests/test_architecture.py: {stale}"
    )


def _find_broken_piper_imports(path: Path) -> list[str]:
    rel = path.relative_to(_REPO_ROOT).as_posix()
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    broken: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "piper_kernels" or alias.name.startswith("piper_kernels."):
                    try:
                        importlib.import_module(alias.name)
                    except Exception as exc:
                        broken.append(f"{rel}:{node.lineno}: {alias.name} ({exc})")
        elif (
            isinstance(node, ast.ImportFrom)
            and node.level == 0
            and node.module
            and (node.module == "piper_kernels" or node.module.startswith("piper_kernels."))
        ):
            try:
                mod = importlib.import_module(node.module)
            except Exception as exc:
                broken.append(f"{rel}:{node.lineno}: {node.module} ({exc})")
                continue
            for alias in node.names:
                if alias.name == "*" or hasattr(mod, alias.name):
                    continue
                try:
                    importlib.import_module(f"{node.module}.{alias.name}")
                except Exception as exc:
                    broken.append(f"{rel}:{node.lineno}: {node.module}.{alias.name} ({exc})")
    return broken


def test_scripts_imports_and_rocm_suite_resolve() -> None:
    """Ensure scripts/ imports and ROCm regression suite selectors stay in sync."""
    broken_imports = [
        item
        for path in _iter_python_files(_SCRIPTS_ROOT)
        for item in _find_broken_piper_imports(path)
    ]
    assert not broken_imports, f"Broken piper_kernels imports in scripts/: {broken_imports}"

    rocm_script = _SCRIPTS_ROOT / "run_rocm_regressions.py"
    rocm_tree = ast.parse(rocm_script.read_text(encoding="utf-8"), filename=str(rocm_script))
    suite_entries: tuple[str, ...] = ()
    for node in rocm_tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "_SUITE" for target in node.targets
        ):
            suite_entries = tuple(ast.literal_eval(node.value))
            break
    assert suite_entries, "scripts/run_rocm_regressions.py must define a non-empty _SUITE"

    missing_targets = [
        entry
        for entry in suite_entries
        for rel_path, _, selector in (entry.partition("::"),)
        for target_path in (_REPO_ROOT / rel_path,)
        if not target_path.exists()
        or (selector and f"def {selector}" not in target_path.read_text(encoding="utf-8"))
    ]
    assert not missing_targets, (
        f"Stale test targets in scripts/run_rocm_regressions.py _SUITE: {missing_targets}"
    )
