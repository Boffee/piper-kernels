"""Layer DAG, feature fire doors, vendor walls, runtime safety, and test/benchmark ratchets."""

from __future__ import annotations

import ast
import importlib
import re
import types
from collections.abc import Set as AbstractSet
from pathlib import Path

from ._fence_audit import audit_lds_only_fences
from ._helpers import (
    ALLOWED_COMPOSITE_FEATURE_EDGES,
    ALLOWED_VENDOR_ENTRY_MODULES,
    AMD_ONLY_ARCH_HELPERS,
    ARCHITECTURE_TESTS_DIR,
    BENCHMARKS_ROOT,
    DOMAIN_LAYERS,
    PUBLIC_PACKAGE_INITS,
    REPO_ROOT,
    SCRIPTS_ROOT,
    SHARED_INTERNAL_TOOLBOXES,
    SRC_ROOT,
    TESTS_ROOT,
    ZERO_INTERNAL_DEP_MODULES,
    all_imports_matching,
    assert_exact_allowlist,
    build_src_module_graph,
    callable_name,
    device_context_lines,
    exact_allowlist_violations,
    feature_owner,
    has_jit_decorator,
    inline_import_hits,
    is_type_checking_guard,
    iter_python_files,
    parse_file_ast,
    parse_source_ast,
    private_feature_target,
    read_text,
    resolve_src_import_targets,
    shared_arch_predicate_hits,
    vendor_predicate_hits,
)
from ._pdl_audit import (
    entries_from_sources,
    find_primary_only_pdl_launch_violations,
    src_module_entries,
)
from .test_archetypes import FOUR_ROLE_FEATURES, THREE_ROLE_FEATURES

# Explicit manifest of all torch.library.custom_op registrations in src/piper_kernels/.
REGISTERED_CUSTOM_OPS: frozenset[str] = frozenset(
    {
        "piper_kernels::cache_build_wave_map_",
        "piper_kernels::cache_exchange_slabs_",
        "piper_kernels::cache_plan_fetch_",
        "piper_kernels::cache_plan_s3_fifo_fetch_",
        "piper_kernels::cache_plan_s3_fifo_put_",
        "piper_kernels::cache_plan_waves_",
        "piper_kernels::candidate_selector",
        "piper_kernels::causal_conv1d",
        "piper_kernels::convrot_int8_add_",
        "piper_kernels::convrot_int8_addmm_",
        "piper_kernels::convrot_int8_conv3d",
        "piper_kernels::convrot_int8_ffn",
        "piper_kernels::convrot_int8_ffn_update_",
        "piper_kernels::convrot_int8_linear",
        "piper_kernels::convrot_int8_linear_prepared",
        "piper_kernels::convrot_int8_linear_projections",
        "piper_kernels::convrot_int8_prepare_input",
        "piper_kernels::convrot_int8_piper_project_key",
        "piper_kernels::convrot_int8_piper_project_value",
        "piper_kernels::convrot_int8_piper_projected_query_attention_output",
        "piper_kernels::convrot_int8_piper_projected_query_attention_residual_add_",
        "piper_kernels::convrot_trellis_linear",
        "piper_kernels::convrot_trellis_linear_projections",
        "piper_kernels::gated_delta_net",
        "piper_kernels::grouped_dynamic_conv1d",
        "piper_kernels::grouped_dynamic_conv1d_residual_",
        "piper_kernels::hc_prepare",
        "piper_kernels::linear_projections",
        "piper_kernels::moe_ffn",
        "piper_kernels::moe_ffn_",
        "piper_kernels::moe_router",
        "piper_kernels::piper_attention",
        "piper_kernels::prepare_attention_qkv",
        "piper_kernels::ring_kv_attention",
        "piper_kernels::sparse_indexer_topk",
        "piper_kernels::sparse_piper_attention",
        "piper_kernels::speculative_verify",
        "piper_kernels::top_k_top_p_sample",
        "piper_kernels::trellis_attention",
        "piper_kernels::trellis_kv_freeze_pages_",
        "piper_kernels::vocab_topk",
    }
)

# Positive list of public constructor tensor-to-metadata normalizers allowed to read host scalars.
CONSTRUCTOR_TENSOR_INIT_HELPERS: frozenset[tuple[str, str]] = frozenset(
    {
        ("src/piper_kernels/attention/_piper/_budget.py", "_normalize_head_keep_ratios"),
        ("src/piper_kernels/cache/_cache.py", "_validate_initial_ids"),
    }
)
# Exact allowlist of parent 3-role router modules imported upward by child 4-role features.
ALLOWED_CHILD_TO_PARENT_ROUTER_IMPORTS: frozenset[tuple[str, str]] = frozenset(
    {
        ("ops/_linear/convrot/int8", "piper_kernels.ops._linear._common"),
        ("ops/_linear/convrot/trellis", "piper_kernels.ops._linear._common"),
    }
)
TRITON_ALWAYS_COMPILE_ALLOWLIST: frozenset[str] = frozenset({"tests/_nvidia_resources.py"})
# Multi-warp barrier kernels that deliberately omit lds_only_fence_options because their
# workgroup barriers order global/system memory (ring-buffer commits or cross-CTA/host polls).
LDS_ONLY_FENCE_UNSAFE_ALLOWLIST: frozenset[tuple[str, str]] = frozenset(
    {
        ("cache/_slot_cache/dispatch.py", "slot_cache_build_wave_map_kernel"),
        ("cache/_slot_cache/dispatch.py", "slot_cache_directory_plan_fetch_kernel"),
        ("cache/_slot_cache/dispatch.py", "slot_cache_directory_plan_waves_kernel"),
        ("cache/_slot_cache/dispatch.py", "slot_cache_exchange_slabs_u32_kernel"),
        ("cache/_slot_cache/dispatch.py", "slot_cache_mailbox_doorbell_kernel"),
        ("cache/_slot_cache/dispatch.py", "slot_cache_s3_fifo_plan_fetch_kernel"),
        ("cache/_slot_cache/dispatch.py", "slot_cache_s3_fifo_plan_put_kernel"),
        ("ops/_recurrent/_conv1d_dispatch.py", "causal_conv1d_step_kernel"),
    }
)
# Kernels whose tl.debug_barrier() only serializes disjoint output column halves for VGPR
# pressure (zero cross-warp global memory dependency) and safely pass unconditional LDS fences.
LDS_ONLY_FENCE_SCHEDULING_BARRIER_ALLOWLIST: frozenset[tuple[str, str]] = frozenset(
    {
        ("ops/_conv3d/convrot/int8/dispatch.py", "conv3d_int8_kernel"),
        ("ops/_linear/convrot/int8/_amd/launch.py", "int8_residual_gemm_amd_kernel"),
    }
)
_HOST_READBACK_ATTRS: frozenset[str] = frozenset({"item", "cpu", "tolist", "numpy"})
_PASS_BASE_NAMES: frozenset[str] = frozenset(
    {"CustomGraphPass", "CustomInferenceAwareGraphPass", "CustomPassBase"}
)

_BLESSED_L0_AND_LAYOUT_SEAMS: frozenset[str] = frozenset(
    {
        "piper_kernels._input_activations",
        "piper_kernels._residual",
        "piper_kernels._norm",
        "piper_kernels._stochastic_quantization",
        "piper_kernels._triton._amd.accumulator_seed",
        "piper_kernels._triton._nvidia.tma",
        "piper_kernels._triton.amd_compiler_workarounds",
        "piper_kernels._triton.compiler",
        "piper_kernels._triton.grid",
        "piper_kernels._triton.primitives",
        "piper_kernels._triton.runtime",
        "piper_kernels._triton.targets",
        "piper_kernels._tuning",
        "piper_kernels._validation",
    }
)
_BLESSED_L0_AND_LAYOUT_SUBMODULES: frozenset[tuple[str, str]] = frozenset(
    (mod.rsplit(".", 1)[0], mod.rsplit(".", 1)[1]) for mod in _BLESSED_L0_AND_LAYOUT_SEAMS
)
_BLESSED_BENCHMARK_SEAMS: frozenset[str] = frozenset(
    {
        "piper_kernels._triton.targets",
    }
)
_BLESSED_BENCHMARK_SUBMODULES: frozenset[tuple[str, str]] = frozenset(
    (mod.rsplit(".", 1)[0], mod.rsplit(".", 1)[1]) for mod in _BLESSED_BENCHMARK_SEAMS
)
_BLESSED_TEST_ROLE_SEAMS: frozenset[str] = frozenset(
    {"contracts", "dispatch", "ops", "_reference", "reference", "validation"}
)

_MONKEYPATCH_TOKEN_RE = re.compile(r"\b(?:setattr|delattr|patch)\b")
_AST_IMPORT_RE = re.compile(r"\bast\b")


def _custom_op_name(node: ast.Call) -> str | None:
    if callable_name(node.func) != "custom_op":
        return None
    name_arg: ast.expr | None = node.args[0] if node.args else None
    if name_arg is None:
        name_arg = next((kw.value for kw in node.keywords if kw.arg == "name"), None)
    if (
        isinstance(name_arg, ast.Constant)
        and isinstance(name_arg.value, str)
        and "::" in name_arg.value
    ):
        return name_arg.value
    return None


def _is_exempt_benchmark_import(module: str, imported_name: str | None = None) -> bool:
    """Allow benchmarks to import targets, layout, reference oracles, and vendor tuning probes."""
    parts = module.split(".")
    if parts[0] != "piper_kernels":
        return True
    is_public = imported_name is None or not imported_name.startswith("_")
    return (
        (module in _BLESSED_BENCHMARK_SEAMS and is_public)
        or (module, imported_name) in _BLESSED_BENCHMARK_SUBMODULES
        or (parts[-1] == "reference" and is_public)
        or imported_name == "reference"
        or (
            len(parts) >= 2
            and parts[-2] in ("_nvidia", "_amd")
            and parts[-1] == "tuning"
            and is_public
        )
        or (parts[-1] in ("_nvidia", "_amd") and imported_name == "tuning")
    )


def _is_exempt_test_import(
    module: str,
    imported_name: str | None = None,
    *,
    allow_compile_seams: bool = False,
) -> bool:
    """Allow tests to import canonical role/L0 seams (plus compile seams in ``test_*compile*``)."""
    parts = module.split(".")
    if parts[0] != "piper_kernels":
        return True
    is_public = imported_name is None or not imported_name.startswith("_")
    is_base_seam = (
        (module in _BLESSED_L0_AND_LAYOUT_SEAMS and is_public)
        or (module, imported_name) in _BLESSED_L0_AND_LAYOUT_SUBMODULES
        or (parts[-1] in _BLESSED_TEST_ROLE_SEAMS and is_public)
        or imported_name in _BLESSED_TEST_ROLE_SEAMS
        or (
            len(parts) >= 2
            and parts[-2] in ("_nvidia", "_amd")
            and parts[-1] in ("tuning", "backend")
            and is_public
        )
        or (parts[-1] in ("_nvidia", "_amd") and imported_name in ("tuning", "backend"))
    )
    if is_base_seam or not allow_compile_seams:
        return is_base_seam
    return (parts[-1] in ("kernels", "_compile") and is_public) or imported_name in (
        "kernels",
        "_compile",
    )


def _is_exempt_import(
    module: str,
    imported_name: str | None,
    *,
    exempt_benchmark_seams: bool,
    exempt_test_contracts: bool,
    allow_compile_seams: bool,
) -> bool:
    if exempt_benchmark_seams and _is_exempt_benchmark_import(module, imported_name):
        return True
    return exempt_test_contracts and _is_exempt_test_import(
        module, imported_name, allow_compile_seams=allow_compile_seams
    )


def _count_private_piper_imports(
    path: Path,
    *,
    exempt_benchmark_seams: bool = False,
    exempt_test_contracts: bool = False,
) -> int:
    if "piper_kernels" not in read_text(path):
        return 0
    allow_compile = (
        exempt_test_contracts and path.name.startswith("test_") and "compile" in path.stem
    )
    count = 0
    for node in ast.walk(parse_file_ast(path)):
        if isinstance(node, ast.Import):
            for alias in node.names:
                parts = alias.name.split(".")
                if parts[0] == "piper_kernels" and any(p.startswith("_") for p in parts[1:]):
                    if _is_exempt_import(
                        alias.name,
                        None,
                        exempt_benchmark_seams=exempt_benchmark_seams,
                        exempt_test_contracts=exempt_test_contracts,
                        allow_compile_seams=allow_compile,
                    ):
                        continue
                    count += 1
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            parts = node.module.split(".")
            if parts[0] != "piper_kernels":
                continue
            mod_private = any(p.startswith("_") for p in parts[1:])
            for alias in node.names:
                if not (mod_private or alias.name.startswith("_")):
                    continue
                if _is_exempt_import(
                    node.module,
                    alias.name,
                    exempt_benchmark_seams=exempt_benchmark_seams,
                    exempt_test_contracts=exempt_test_contracts,
                    allow_compile_seams=allow_compile,
                ):
                    continue
                count += 1
    return count


def _private_piper_import_names(tree: ast.AST) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                parts = alias.name.split(".")
                if (
                    parts[0] == "piper_kernels"
                    and any(p.startswith("_") for p in parts[1:])
                    and alias.asname
                ):
                    names.add(alias.asname)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            parts = node.module.split(".")
            if parts[0] != "piper_kernels":
                continue
            mod_private = any(p.startswith("_") for p in parts[1:])
            for alias in node.names:
                if mod_private or alias.name.startswith("_"):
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
    if isinstance(current, ast.Call) and callable_name(current.func) == "getattr" and current.args:
        return _expr_is_private_target(current.args[0], private_imports) or (
            len(current.args) >= 2 and _is_private_string(current.args[1])
        )
    return False


def _count_private_monkeypatches_in_source(source: str, filename: str = "<string>") -> int:
    tree = parse_source_ast(source, filename)
    private_imports = _private_piper_import_names(tree)
    count = 0
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        kind: str | None = None
        if isinstance(node.func, ast.Attribute) and node.func.attr in ("setattr", "delattr"):
            kind = "monkeypatch"
        elif callable_name(node.func) == "patch":
            kind = "patch"
        elif (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "object"
            and callable_name(node.func.value) == "patch"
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
            is_str = (
                isinstance(target_expr, ast.Constant) and isinstance(target_expr.value, str)
            ) or isinstance(target_expr, ast.JoinedStr)
            attr_expr = (
                None
                if is_str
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


def find_import_cycles(adjacency: dict[str, set[str]]) -> list[list[str]]:
    """Return sorted strongly connected components representing import cycles."""
    next_index = 0
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    on_stack: set[str] = set()
    stack: list[str] = []
    cycles: list[list[str]] = []

    def strong_connect(node: str) -> None:
        nonlocal next_index
        indices[node] = lowlink[node] = next_index
        next_index += 1
        stack.append(node)
        on_stack.add(node)
        for dep in sorted(adjacency.get(node, ())):
            if dep not in indices:
                strong_connect(dep)
                lowlink[node] = min(lowlink[node], lowlink[dep])
            elif dep in on_stack:
                lowlink[node] = min(lowlink[node], indices[dep])
        if lowlink[node] == indices[node]:
            component: list[str] = []
            while True:
                member = stack.pop()
                on_stack.remove(member)
                component.append(member)
                if member == node:
                    break
            if len(component) > 1 or node in adjacency.get(node, ()):
                cycles.append(sorted(component))

    for node in sorted(adjacency):
        if node not in indices:
            strong_connect(node)
    return sorted(cycles)


def _host_readback_calls_with_scope(
    source: str, filename: str = "<string>"
) -> list[tuple[int, str, str]]:
    """Return ``(lineno, attr, enclosing_fn)`` hits for host-readback calls."""
    tree = parse_source_ast(source, filename)
    hits: list[tuple[int, str, str]] = []

    def _visit(node: ast.AST, scope: str) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            scope = node.name
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in _HOST_READBACK_ATTRS
        ):
            hits.append((node.lineno, node.func.attr, scope))
        for child in ast.iter_child_nodes(node):
            _visit(child, scope)

    _visit(tree, "<module>")
    return sorted(hits)


def _vendor_door_bypass_targets(
    src_rel: Path,
    import_targets: AbstractSet[str],
    src_root: Path = SRC_ROOT,
) -> set[str]:
    """Return vendor internal submodules imported directly from outside that vendor folder."""
    src_vendor = next((part for part in src_rel.parts if part in ("_nvidia", "_amd")), None)
    bypasses: set[str] = set()
    for target in import_targets:
        parts = target.split(".")[1:]
        for idx, part in enumerate(parts):
            if part not in ("_nvidia", "_amd"):
                continue
            if src_vendor == part:
                break
            sub = parts[idx + 1] if idx + 1 < len(parts) else None
            vendor_dir = src_root.joinpath(*parts[: idx + 1])
            if (
                sub is not None
                and sub not in ALLOWED_VENDOR_ENTRY_MODULES
                and ((vendor_dir / f"{sub}.py").is_file() or (vendor_dir / sub).is_dir())
            ):
                bypasses.add(".".join(parts[: idx + 2]))
            break
    return bypasses


def _internal_type_checking_imports(
    source: str, filename: str = "<string>"
) -> list[tuple[int, str]]:
    """Return sorted ``(lineno, module)`` internal imports inside ``if TYPE_CHECKING:`` blocks."""
    if "TYPE_CHECKING" not in source:
        return []
    hits: list[tuple[int, str]] = []
    for node in ast.walk(parse_source_ast(source, filename)):
        if not (isinstance(node, ast.If) and is_type_checking_guard(node)):
            continue
        for stmt in node.body:
            for child in ast.walk(stmt):
                if isinstance(child, ast.Import):
                    for alias in child.names:
                        if alias.name == "piper_kernels" or alias.name.startswith("piper_kernels."):
                            hits.append((child.lineno, alias.name))
                elif isinstance(child, ast.ImportFrom):
                    mod = child.module or ""
                    if (
                        child.level > 0
                        or mod == "piper_kernels"
                        or mod.startswith("piper_kernels.")
                    ):
                        hits.append((child.lineno, ("." * child.level) + mod))
    return sorted(hits)


def test_strict_public_package_surface() -> None:
    """Enforce that only the declared public packages are unprefixed in src/piper_kernels/."""
    actual_public_files: set[str] = set()
    for path in iter_python_files(SRC_ROOT):
        rel = path.relative_to(SRC_ROOT)
        parts = rel.parts[:-1] if rel.name == "__init__.py" else rel.parts
        if not any(part.startswith("_") for part in parts):
            actual_public_files.add(path.relative_to(REPO_ROOT).as_posix())
    assert actual_public_files == PUBLIC_PACKAGE_INITS, (
        "All internal modules/directories under src/piper_kernels/ must start with '_'. "
        f"Unexpected: {sorted(actual_public_files - PUBLIC_PACKAGE_INITS)}, "
        f"Missing: {sorted(PUBLIC_PACKAGE_INITS - actual_public_files)}"
    )

    domain_owners: dict[int, tuple[str, str]] = {}
    root_mod = importlib.import_module("piper_kernels")
    for init_rel in sorted(PUBLIC_PACKAGE_INITS):
        pkg_name = ".".join(Path(init_rel).relative_to("src").parts[:-1])
        mod = importlib.import_module(pkg_name)
        exports = getattr(mod, "__all__", None)
        assert isinstance(exports, list), f"{pkg_name} must define __all__ as a list"
        assert exports, f"{pkg_name} must define non-empty __all__"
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

    for sym in root_mod.__all__:
        assert isinstance(getattr(root_mod, sym), types.ModuleType), (
            f"Top-level piper_kernels.__all__ must export domain namespaces only (got {sym!r})"
        )


def test_registered_custom_ops_and_no_fx_passes() -> None:
    """Keep custom_ops explicitly listed and block Inductor FX compiler passes."""
    actual_ops: set[str] = set()
    compiler_passes = 0
    pattern_passes = 0
    tokens = ("custom_op", "PatternMatcherPass", *_PASS_BASE_NAMES)
    for path in iter_python_files(SRC_ROOT):
        if not any(tok in read_text(path) for tok in tokens):
            continue
        for node in ast.walk(parse_file_ast(path)):
            if isinstance(node, ast.Call):
                op_name = _custom_op_name(node)
                if op_name is not None:
                    actual_ops.add(op_name)
                elif callable_name(node.func) == "PatternMatcherPass":
                    pattern_passes += 1
            elif isinstance(node, ast.ClassDef) and any(
                callable_name(b) in _PASS_BASE_NAMES for b in node.bases
            ):
                compiler_passes += 1

    assert_exact_allowlist(
        actual_ops,
        REGISTERED_CUSTOM_OPS,
        label="REGISTERED_CUSTOM_OPS",
        guidance="justify new custom_op registrations and register them in test_containment.py",
    )
    assert compiler_passes == 0, f"Inductor FX compiler passes are disallowed ({compiler_passes})"
    assert pattern_passes == 0, f"PatternMatcherPass is disallowed ({pattern_passes})"


def test_domain_dependency_layers() -> None:
    """Enforce one-way domain layers (L0 -> weights/collectives/cache -> ops -> attention)."""
    violations: set[tuple[str, str]] = set()
    for path in iter_python_files(SRC_ROOT):
        rel = path.relative_to(SRC_ROOT)
        if rel == Path("__init__.py"):
            continue
        src_domain = rel.parts[0].removesuffix(".py")
        src_layer = DOMAIN_LAYERS.get(src_domain)
        assert src_layer is not None, f"Unclassified top-level module/package: {src_domain!r}"
        for target in resolve_src_import_targets(path):
            parts = target.split(".")[1:]
            if not parts or parts[0] == src_domain or parts[0] not in DOMAIN_LAYERS:
                continue
            dst_layer = DOMAIN_LAYERS[parts[0]]
            if (
                src_domain in ZERO_INTERNAL_DEP_MODULES
                or src_layer < dst_layer
                or (src_layer == 1 and dst_layer == 1)
            ):
                violations.add(
                    (path.relative_to(REPO_ROOT).as_posix(), f"piper_kernels.{parts[0]}")
                )
    assert not violations, (
        f"Domain layer violation (one-way L0 -> L1 -> L2 -> L3): {sorted(violations)}"
    )


def test_feature_fire_doors_and_vendor_isolation() -> None:
    """Keep features self-contained and block sideways imports into other features' internals."""
    cross_feature: set[tuple[str, str]] = set()
    vendor_leaks: set[tuple[str, str]] = set()
    for path in iter_python_files(SRC_ROOT):
        rel = path.relative_to(SRC_ROOT)
        if rel == Path("__init__.py") or (len(rel.parts) == 2 and rel.name == "__init__.py"):
            continue
        src_feature = feature_owner(rel.parts)
        if src_feature is None:
            continue
        src_pkg = ".".join(["piper_kernels", *rel.parts[:-1]])
        for target in resolve_src_import_targets(path):
            parts = tuple(target.split(".")[1:])
            dst_feature = private_feature_target(parts)
            if (
                dst_feature is not None
                and dst_feature != src_feature
                and dst_feature not in SHARED_INTERNAL_TOOLBOXES
            ):
                cross_feature.add((src_feature, dst_feature))
            for idx, part in enumerate(parts):
                if part in ("_nvidia", "_amd"):
                    owner = ".".join(["piper_kernels", *parts[:idx]])
                    is_own = src_pkg == owner or src_pkg.startswith(owner + ".")
                    is_shared_vendor = owner.startswith(
                        "piper_kernels.attention._kernels"
                    ) or owner in ("piper_kernels._triton", "piper_kernels.weights.trellis")
                    if not is_own and not is_shared_vendor:
                        vendor_leaks.add(
                            (src_feature, ".".join(["piper_kernels", *parts[: idx + 1]]))
                        )
                    break

    assert_exact_allowlist(
        cross_feature,
        ALLOWED_COMPOSITE_FEATURE_EDGES,
        label="ALLOWED_COMPOSITE_FEATURE_EDGES",
        guidance="use public domain APIs or promote shared helpers to Layer 0; see AGENTS.md",
    )
    assert not vendor_leaks, f"Cross-feature _nvidia/_amd import blocked: {sorted(vendor_leaks)}"


def _child_to_parent_router_targets(
    parent_mod: str,
    import_targets: AbstractSet[str],
) -> set[str]:
    """Return parent 3-role router module targets imported upward from a nested 4-role child."""
    convrot_mod = parent_mod + ".convrot"
    convrot_prefix = convrot_mod + "."
    parent_prefix = parent_mod + "."
    hits: set[str] = set()
    for target in import_targets:
        if target == parent_mod:
            hits.add(parent_mod)
        elif (
            target.startswith(parent_prefix)
            and target != convrot_mod
            and not target.startswith(convrot_prefix)
        ):
            child_mod = target[len(parent_prefix) :].split(".", 1)[0]
            hits.add(f"{parent_prefix}{child_mod}")
    return hits


def test_convrot_children_do_not_import_parent_routers() -> None:
    """Enforce one-way parent-router -> convrot child containment with an exact allowlist."""
    synthetic = _child_to_parent_router_targets(
        "piper_kernels.attention._projected",
        {
            "piper_kernels.attention._projected",
            "piper_kernels.attention._projected._pipeline",
            "piper_kernels.attention._projected._pipeline.run_chunked_attention_output",
            "piper_kernels.attention._projected.convrot.int8_piper.dispatch",
            "piper_kernels.attention._projected.convrot",
            "piper_kernels.attention._piper.dispatch",
        },
    )
    assert synthetic == {
        "piper_kernels.attention._projected",
        "piper_kernels.attention._projected._pipeline",
    }

    actual: set[tuple[str, str]] = set()
    for feat in sorted(FOUR_ROLE_FEATURES):
        parent = next((p for p in THREE_ROLE_FEATURES if feat.startswith(p + "/")), None)
        if parent is None:
            continue
        parent_mod = "piper_kernels." + parent.replace("/", ".")
        for path in iter_python_files(SRC_ROOT / feat):
            targets = resolve_src_import_targets(path)
            for mod in _child_to_parent_router_targets(parent_mod, targets):
                actual.add((feat, mod))

    assert_exact_allowlist(
        actual,
        ALLOWED_CHILD_TO_PARENT_ROUTER_IMPORTS,
        label="ALLOWED_CHILD_TO_PARENT_ROUTER_IMPORTS",
        guidance="keep child 4-role features under convrot/ independent of parent 3-role routers",
    )


_TRITON_FREE_SEAM_MODULES: frozenset[str] = frozenset(
    {
        "piper_kernels._input_activations",
        "piper_kernels._stochastic_quantization",
        "piper_kernels.weights._dispatch",
        "piper_kernels.weights._storage",
        "piper_kernels.weights._convrot",
        "piper_kernels.weights._convrot.validation",
        "piper_kernels.weights._convrot._prepare",
        "piper_kernels.weights._convrot.int8._backend",
        "piper_kernels.weights._convrot.int8._amd.backend",
        "piper_kernels.weights._convrot.int8._nvidia.backend",
        "piper_kernels.weights._convrot.int8.validation",
        "piper_kernels.weights._convrot.trellis._plans",
        "piper_kernels.weights._convrot.trellis.validation",
        "piper_kernels.weights._convrot.trellis._structural",
        "piper_kernels.weights._fp8._plans",
        "piper_kernels.weights._fp8.validation",
        "piper_kernels.weights._mxfp.validation",
    }
)
_CONCRETE_CONVROT_TENSOR_MODULES: frozenset[str] = frozenset(
    {
        "piper_kernels.weights._convrot.int8.tensor",
        "piper_kernels.weights._convrot.trellis.tensor",
    }
)


_PUBLIC_PACKAGE_MODULES: frozenset[str] = frozenset(
    ".".join(Path(init_rel).relative_to("src").parts[:-1]) for init_rel in PUBLIC_PACKAGE_INITS
)


def _triton_free_seam_violations(
    adjacency: dict[str, set[str]],
    seams: AbstractSet[str],
    forbidden: AbstractSet[str],
    *,
    public_packages: AbstractSet[str] = _PUBLIC_PACKAGE_MODULES,
) -> dict[str, list[str]]:
    """Return ``{seam: sorted_forbidden_deps}`` reachable via imports or private package inits."""
    offenders: dict[str, list[str]] = {}
    for seam in sorted(seams):
        if seam not in adjacency:
            offenders[seam] = ["<missing module>"]
            continue
        seen: set[str] = set()
        stack = [seam]
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            stack.extend(adjacency.get(cur, ()))
            # Python executes private parent package __init__.py files on submodule import.
            parts = cur.split(".")
            for depth in range(1, len(parts)):
                parent = ".".join(parts[:depth])
                if parent not in public_packages and parent in adjacency and parent not in seen:
                    stack.append(parent)
        if hits := sorted(seen & forbidden):
            offenders[seam] = hits
    return offenders


def test_triton_free_convrot_and_activation_seams() -> None:
    """Keep pure activation and ConvRot validation/prep seams free of Triton and weight tensors."""
    adjacency = build_src_module_graph()
    triton_mods = {
        ".".join(
            (
                "piper_kernels",
                *(rel.parts[:-1] if rel.name == "__init__.py" else (*rel.parts[:-1], rel.stem)),
            )
        )
        for path in iter_python_files(SRC_ROOT)
        for rel in (path.relative_to(SRC_ROOT),)
        if all_imports_matching(parse_file_ast(path), "triton")
    }
    offenders = _triton_free_seam_violations(
        adjacency,
        _TRITON_FREE_SEAM_MODULES,
        triton_mods | _CONCRETE_CONVROT_TENSOR_MODULES,
    )
    assert not offenders, (
        "Pure activation / ConvRot validation seams must not transitively import Triton or "
        f"concrete weight tensor modules: {offenders}"
    )


def test_no_internal_import_cycles() -> None:
    """Block all internal module import cycles across src/piper_kernels/."""
    cycles = sorted(tuple(sorted(c)) for c in find_import_cycles(build_src_module_graph()))
    assert not cycles, f"Internal import cycles are disallowed in src/piper_kernels/: {cycles}"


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
                loc = f"{path.relative_to(SRC_ROOT)}:{node.lineno}"
                native_calls.append(loc)
                if not self.depth:
                    unguarded.append(loc)
            self.generic_visit(node)

    for path in iter_python_files(SRC_ROOT):
        Audit().visit(parse_file_ast(path))
    assert native_calls
    assert not unguarded, unguarded


def test_primary_only_pdl_kernels_never_pass_launch_pdl() -> None:
    """Primary-only PDL producers (no transitive ``gdc_wait``) must never set ``launch_pdl=True``.

    Audits unconditionally primary-only kernels and intra-procedural launch kwargs across
    ``src/piper_kernels/``; conditionally-waiting entry kernels and cross-module plan-field
    kwargs are verified by op-level PTX and GPU race tests.
    """
    checked_launches, offenders = find_primary_only_pdl_launch_violations(src_module_entries())
    assert checked_launches > 0
    assert not offenders, (
        "Primary-only PDL kernels (gdc_launch_dependents without gdc_wait) must not pass "
        f"launch_pdl=True: {offenders}"
    )


def test_amd_lds_only_fence_coverage_and_barrier_safety() -> None:
    """Enforce RDNA4 LDS-only fence coverage and guard global-barrier opt-ins."""
    checked, missing_opt_in, unsafe_unconditional = audit_lds_only_fences(src_module_entries())
    assert checked > 100
    assert_exact_allowlist(
        missing_opt_in,
        LDS_ONLY_FENCE_UNSAFE_ALLOWLIST,
        label="LDS_ONLY_FENCE_UNSAFE_ALLOWLIST",
        guidance=(
            "pass **lds_only_fence_options(target) on safe multi-warp barrier kernels, or add a "
            "justified global/sys-barrier exclusion only when workgroup fences order global memory"
        ),
    )
    assert_exact_allowlist(
        unsafe_unconditional,
        LDS_ONLY_FENCE_SCHEDULING_BARRIER_ALLOWLIST,
        label="LDS_ONLY_FENCE_SCHEDULING_BARRIER_ALLOWLIST",
        guidance=(
            "kernels containing tl.debug_barrier() or scope='sys' must guard "
            "lds_only_fence_options(target, allow=...) or omit it entirely"
        ),
    )


def test_no_host_readbacks_in_inference_modules() -> None:
    """Block .item()/.cpu()/.tolist()/.numpy() host readbacks outside constructor init helpers."""
    offenders: list[str] = []
    seen_helpers: set[tuple[str, str]] = set()
    for path in iter_python_files(SRC_ROOT):
        rel = path.relative_to(SRC_ROOT)
        if rel.parts[0] == "weights" or rel.stem in ("reference", "_reference"):
            continue
        rel_posix = path.relative_to(REPO_ROOT).as_posix()
        for lineno, attr, scope in _host_readback_calls_with_scope(read_text(path), str(path)):
            key = (rel_posix, scope)
            if key in CONSTRUCTOR_TENSOR_INIT_HELPERS:
                seen_helpers.add(key)
            else:
                offenders.append(f"{rel_posix}:{lineno} in {scope} (.{attr})")
    assert not offenders, f"Host readbacks disallowed on inference paths: {offenders}"
    assert_exact_allowlist(
        seen_helpers,
        CONSTRUCTOR_TENSOR_INIT_HELPERS,
        label="CONSTRUCTOR_TENSOR_INIT_HELPERS",
        guidance="only constructor tensor-to-metadata normalizers may read host scalars",
    )


def test_no_file_level_ruff_noqa_in_src() -> None:
    """Ban file-level `# ruff: noqa` silences across all `src/piper_kernels/` modules."""
    offenders = [
        path.relative_to(REPO_ROOT).as_posix()
        for path in iter_python_files(SRC_ROOT)
        if "# ruff: noqa" in read_text(path)
    ]
    assert not offenders, f"File-level `# ruff: noqa` disallowed in src/: {offenders}"


# Positive list of non-dispatch device-support gates allowed to inspect vendor predicates.
_VENDOR_DEVICE_GATE_MODULES: frozenset[str] = frozenset(
    {
        "src/piper_kernels/collectives/_collectives/validation.py",
    }
)
# Positive list of tuning-free 3-role / L1 shared dispatchers (no _nvidia/_amd backend doors).
_SHARED_VENDOR_DISPATCH_MODULES: frozenset[str] = frozenset(
    {
        "src/piper_kernels/ops/_linear/dispatch.py",
    }
)
# Non-4-role vendor-door dispatchers that own _nvidia/ and _amd/ backends (strict router-only rule).
_VENDOR_DOOR_DISPATCH_MODULES: frozenset[str] = frozenset(
    {
        "src/piper_kernels/weights/_convrot/int8/_backend.py",
        "src/piper_kernels/weights/trellis/_decode/dispatch.py",
    }
)
_VENDOR_ROUTER_FN_PREFIXES: tuple[str, ...] = ("select_", "_select_", "resolve_", "_resolve_")
_VENDOR_ROUTER_FN_SUFFIXES: tuple[str, ...] = ("_backend", "_plan")


def test_no_arch_predicates_outside_vendor_folders() -> None:
    """Keep hardware-architecture predicates inside _nvidia/_amd/_triton (AMD helpers in _amd)."""
    offenders: dict[str, list[tuple[int, str]]] = {}
    for path in iter_python_files(SRC_ROOT):
        rel = path.relative_to(SRC_ROOT)
        source = read_text(path)
        filename = str(path)
        hits: list[tuple[int, str]] = []
        if rel.parts[0] != "_triton" and not any(part in ("_nvidia", "_amd") for part in rel.parts):
            hits.extend(shared_arch_predicate_hits(source, filename))
        if "_amd" not in rel.parts:
            hits.extend(
                shared_arch_predicate_hits(
                    source, filename, names=AMD_ONLY_ARCH_HELPERS, include_bare_names=True
                )
            )
        if hits:
            offenders[path.relative_to(REPO_ROOT).as_posix()] = sorted(hits)
    assert not offenders, f"Arch predicates disallowed outside _nvidia/_amd/_triton: {offenders}"


def test_vendor_predicates_contained_to_vendor_doors() -> None:
    """Contain host vendor predicates to L0 ``_triton/``, ``_nvidia/``, ``_amd/``, & doors.

    - Inside 4-role features (and ``_VENDOR_DOOR_DISPATCH_MODULES``): vendor predicates may appear
      only in top-level ``if`` branch tests of ``dispatch.py`` backend/plan selector functions
      (never in call args, ternaries, assignments, nested defs, or any other feature module).
    - Outside vendor-door features: allowed only in the exact shared-dispatcher & device-gate lists.
    """
    offenders: dict[str, list[tuple[int, str, str, bool]]] = {}
    observed_shared_dispatch: set[str] = set()
    observed_vendor_doors: set[str] = set()
    observed_device_gates: set[str] = set()
    four_role_prefixes = tuple(f"{feat}/" for feat in FOUR_ROLE_FEATURES)
    for path in iter_python_files(SRC_ROOT):
        rel = path.relative_to(SRC_ROOT)
        if rel.parts[0] == "_triton" or any(part in ("_nvidia", "_amd") for part in rel.parts):
            continue
        hits = vendor_predicate_hits(read_text(path), str(path))
        if not hits:
            continue
        rel_src = rel.as_posix()
        rel_repo = path.relative_to(REPO_ROOT).as_posix()
        is_vendor_door = rel_repo in _VENDOR_DOOR_DISPATCH_MODULES
        if rel_src.startswith(four_role_prefixes) or is_vendor_door:
            if is_vendor_door:
                observed_vendor_doors.add(rel_repo)
            is_root_dispatch = is_vendor_door or (
                rel.parent.as_posix() in FOUR_ROLE_FEATURES and rel.name == "dispatch.py"
            )
            bad = (
                [
                    h
                    for h in hits
                    if not (
                        h[1].startswith(_VENDOR_ROUTER_FN_PREFIXES)
                        and h[1].endswith(_VENDOR_ROUTER_FN_SUFFIXES)
                        and h[3]
                    )
                ]
                if is_root_dispatch
                else hits
            )
            if bad:
                offenders[rel_repo] = bad
            continue
        if rel_repo in _SHARED_VENDOR_DISPATCH_MODULES:
            observed_shared_dispatch.add(rel_repo)
        elif rel_repo in _VENDOR_DEVICE_GATE_MODULES:
            observed_device_gates.add(rel_repo)
        else:
            offenders[rel_repo] = hits
    assert not offenders, (
        "Leaky vendor predicates outside _triton/, _nvidia/, _amd/, and dispatch.py vendor doors "
        "(expose semantic capabilities on vendor backends or L0 _triton/ instead): "
        f"{offenders}"
    )
    assert_exact_allowlist(
        observed_vendor_doors,
        _VENDOR_DOOR_DISPATCH_MODULES,
        label="_VENDOR_DOOR_DISPATCH_MODULES",
        guidance="Keep vendor checks inside _nvidia/, _amd/, or strict dispatch.py doors",
    )
    assert_exact_allowlist(
        observed_shared_dispatch,
        _SHARED_VENDOR_DISPATCH_MODULES,
        label="_SHARED_VENDOR_DISPATCH_MODULES",
        guidance="Keep vendor checks inside L0 _triton/, _nvidia/, _amd/, or 4-role doors",
    )
    assert_exact_allowlist(
        observed_device_gates,
        _VENDOR_DEVICE_GATE_MODULES,
        label="_VENDOR_DEVICE_GATE_MODULES",
        guidance="Keep vendor checks inside L0 _triton/, _nvidia/, _amd/, or dispatch.py doors",
    )


def test_no_vendor_door_bypasses() -> None:
    """Require shared code to enter _nvidia/ and _amd/ through backend.py or tuning.py seams."""
    offenders: dict[str, list[str]] = {}
    for path in iter_python_files(SRC_ROOT):
        rel = path.relative_to(SRC_ROOT)
        if rel.parts[0] == "_triton":
            continue
        bypasses = _vendor_door_bypass_targets(rel, resolve_src_import_targets(path))
        if bypasses:
            offenders[path.relative_to(REPO_ROOT).as_posix()] = sorted(bypasses)
    assert not offenders, f"Vendor door bypasses (enter via backend.py/tuning.py): {offenders}"


def test_no_internal_type_checking_imports() -> None:
    """Ban internal TYPE_CHECKING in src/ and all TYPE_CHECKING in scripts/ and benchmarks/."""
    offenders = {
        path.relative_to(REPO_ROOT).as_posix(): hits
        for path in iter_python_files(SRC_ROOT)
        if (hits := _internal_type_checking_imports(read_text(path), str(path)))
    }
    assert not offenders, f"Internal TYPE_CHECKING imports disallowed in src/: {offenders}"

    tool_tc = [
        f"{path.relative_to(REPO_ROOT).as_posix()}:{node.lineno}"
        for root in (SCRIPTS_ROOT, BENCHMARKS_ROOT)
        for path in iter_python_files(root)
        if "TYPE_CHECKING" in read_text(path)
        for node in ast.walk(parse_file_ast(path))
        if isinstance(node, ast.If) and is_type_checking_guard(node)
    ]
    assert not tool_tc, f"TYPE_CHECKING guards disallowed in scripts/ & benchmarks/: {tool_tc}"


def test_no_inline_imports() -> None:
    """Ban inline imports in src/ (exempting dispatch vendor doors and lazy torch compile hooks)."""
    offenders = {
        path.relative_to(REPO_ROOT).as_posix(): hits
        for path in iter_python_files(SRC_ROOT)
        if (
            hits := inline_import_hits(
                read_text(path),
                str(path),
                allow_dispatch_vendor_backend=(path.name == "dispatch.py"),
                allow_lazy_compile_hooks=True,
            )
        )
    }
    assert not offenders, (
        "Inline imports disallowed in src/ (only dispatch.py ._nvidia.backend/._amd.backend "
        f"doors and lazy torch._dynamo.*/torch._functorch.* hooks allowed): {offenders}"
    )


def test_package_inits_are_documented_and_do_not_launch_kernels() -> None:
    """Require every src/__init__.py to have a docstring and never define/launch GPU kernels."""
    offenders: dict[str, list[str]] = {}
    for path in iter_python_files(SRC_ROOT):
        if path.name != "__init__.py":
            continue
        tree = parse_file_ast(path)
        issues: list[str] = []
        doc = ast.get_docstring(tree)
        if not doc or not doc.strip():
            issues.append("missing overview docstring")
        if has_jit_decorator(tree):
            issues.append("contains @jit/@autotune decorator")
        issues.extend(f"L{ln}: references device_context" for ln in device_context_lines(tree))
        issues.extend(
            f"L{n.lineno}: native subscript kernel launch"
            for n in ast.walk(tree)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Subscript)
        )
        if issues:
            offenders[path.relative_to(REPO_ROOT).as_posix()] = issues
    assert not offenders, f"Package __init__.py violations: {offenders}"


def test_no_torchao_imports_in_src_or_portable_tests() -> None:
    """Keep src/, tests/attention/, and tests/triton/ strictly free of torchao imports."""
    offenders = [
        f"{path.relative_to(REPO_ROOT)}:{lineno}"
        for root in (SRC_ROOT, TESTS_ROOT / "attention", TESTS_ROOT / "triton")
        for path in iter_python_files(root)
        if "torchao" in read_text(path)
        for lineno, _ in all_imports_matching(parse_file_ast(path), "torchao")
    ]
    assert not offenders, f"Unexpected torchao imports: {offenders}"


def test_no_new_ast_source_inspection_tests() -> None:
    """Prevent tests outside tests/architecture/ from AST-parsing internal source modules."""
    actual = [
        path.relative_to(REPO_ROOT).as_posix()
        for path in iter_python_files(TESTS_ROOT)
        if not path.is_relative_to(ARCHITECTURE_TESTS_DIR)
        and _AST_IMPORT_RE.search(read_text(path)) is not None
        and all_imports_matching(parse_file_ast(path), "ast")
    ]
    assert not actual, f"AST inspection disallowed outside tests/architecture/: {actual}"


def test_no_always_compile_in_tests() -> None:
    """Prevent tests from bypassing Triton's persistent compiler cache."""
    actual: set[str] = set()
    for path in iter_python_files(TESTS_ROOT):
        if path.is_relative_to(ARCHITECTURE_TESTS_DIR):
            continue
        source = read_text(path)
        if "always_compile" not in source and "TRITON_ALWAYS_COMPILE" not in source:
            continue
        if any(
            (isinstance(n, ast.Attribute) and n.attr == "always_compile")
            or (
                isinstance(n, ast.Constant)
                and isinstance(n.value, str)
                and n.value in {"always_compile", "TRITON_ALWAYS_COMPILE"}
            )
            for n in ast.walk(parse_file_ast(path))
        ):
            actual.add(path.relative_to(REPO_ROOT).as_posix())
    assert_exact_allowlist(
        actual,
        TRITON_ALWAYS_COMPILE_ALLOWLIST,
        label="TRITON_ALWAYS_COMPILE_ALLOWLIST",
        guidance="do not disable Triton's persistent compiler cache in tests",
    )


def test_no_unblessed_benchmark_private_imports() -> None:
    """Keep benchmarks strictly decoupled from private piper_kernels internals."""
    actual = {
        path.relative_to(REPO_ROOT).as_posix(): count
        for path in iter_python_files(BENCHMARKS_ROOT)
        if (count := _count_private_piper_imports(path, exempt_benchmark_seams=True)) > 0
    }
    assert not actual, (
        "Benchmarks must use public APIs, _triton.targets, "
        f"*.reference, or Triton-free vendor tuning resolvers: {actual}"
    )


def test_no_unblessed_test_private_imports() -> None:
    """Keep tests strictly decoupled from unblessed private plumbing."""
    actual = {
        path.relative_to(REPO_ROOT).as_posix(): count
        for path in iter_python_files(TESTS_ROOT)
        if (count := _count_private_piper_imports(path, exempt_test_contracts=True)) > 0
    }
    assert not actual, (
        "Tests must import public APIs, canonical role seams (contracts/validation/reference/"
        "dispatch/ops), Layer 0/layout facades, vendor tuning/backend, or compile seams in "
        f"test_*compile*.py: {actual}"
    )


def test_no_private_monkeypatches_in_tests() -> None:
    """Block all private-global monkeypatches across tests/."""
    actual: dict[str, int] = {}
    for path in iter_python_files(TESTS_ROOT):
        if path.is_relative_to(ARCHITECTURE_TESTS_DIR):
            continue
        source = read_text(path)
        if _MONKEYPATCH_TOKEN_RE.search(source) is None:
            continue
        count = _count_private_monkeypatches_in_source(source, str(path))
        if count > 0:
            actual[path.relative_to(REPO_ROOT).as_posix()] = count
    assert not actual, (
        "Private-global monkeypatches are disallowed in tests/ "
        f"(test observable contracts or use dependency injection): {actual}"
    )


def test_containment_detectors_catch_violations() -> None:
    """Verify containment, import-hygiene, monkeypatch, and ratchet detectors catch regressions."""
    assert private_feature_target(("weights", "QuantizedWeight")) is None
    assert private_feature_target(("ops", "_linear", "_ops")) == "piper_kernels.ops._linear"
    assert private_feature_target(("cache", "_ops")) == "piper_kernels.cache"

    assert _is_exempt_benchmark_import("piper_kernels._triton.targets", "AcceleratorTarget")
    assert _is_exempt_benchmark_import("piper_kernels.ops._recurrent", "reference")
    assert _is_exempt_benchmark_import(
        "piper_kernels.attention._piper._nvidia.tuning", "resolve_arch_tuning"
    )
    assert not _is_exempt_benchmark_import("piper_kernels.attention._piper", "dispatch")
    assert not _is_exempt_benchmark_import("piper_kernels.attention._piper._nvidia", "backend")
    assert not _is_exempt_benchmark_import("piper_kernels._triton.targets", "_private")

    assert _is_exempt_test_import("piper_kernels._triton.targets", "AcceleratorTarget")
    assert _is_exempt_test_import("piper_kernels._residual", "apply_residual_add")
    assert _is_exempt_test_import(
        "piper_kernels.attention._trellis_kv.contracts", "AttentionInputs"
    )
    assert _is_exempt_test_import("piper_kernels.attention._trellis_kv", "validation")
    assert _is_exempt_test_import("piper_kernels.attention._trellis_kv", "ops")
    assert _is_exempt_test_import("piper_kernels.attention._trellis_kv", "dispatch")
    assert _is_exempt_test_import("piper_kernels.attention._trellis_kv._amd", "backend")
    assert not _is_exempt_test_import("piper_kernels.attention._trellis_kv.contracts", "_internal")
    assert not _is_exempt_test_import("piper_kernels.attention._trellis_kv", "_launch")
    assert not _is_exempt_test_import("piper_kernels.attention._trellis_kv._amd", "launch")
    assert _is_exempt_test_import(
        "piper_kernels.ops._conv3d.convrot.int8.kernels",
        "conv3d_int8_kernel",
        allow_compile_seams=True,
    )
    assert _is_exempt_test_import(
        "piper_kernels.ops._moe._compile", "compile_moe_kernels", allow_compile_seams=True
    )
    assert not _is_exempt_test_import(
        "piper_kernels.ops._conv3d.convrot.int8.kernels", "_private", allow_compile_seams=True
    )

    assert (
        _count_private_monkeypatches_in_source(
            'monkeypatch.setattr("pkg._mod._fn", fake)\n'
            'monkeypatch.setattr(mod, "_helper", fake)\n'
            'monkeypatch.delattr(mod._private, "flag")\n'
            'patch("piper_kernels._backend.select")\n'
            'patch.object(mod, "_internal")\n'
            "from piper_kernels._triton.targets import AcceleratorTarget\n"
            'monkeypatch.setattr(AcceleratorTarget, "from_device", fake)\n'
        )
        == 6
    )
    assert (
        _count_private_monkeypatches_in_source(
            'monkeypatch.setattr(sys, "platform", "linux")\n'
            'monkeypatch.setattr("pkg.mod.public", "_replacement")\n'
        )
        == 0
    )

    assert find_import_cycles({"a": {"b"}, "b": {"a"}, "c": {"c"}}) == [["a", "b"], ["c"]]
    assert _triton_free_seam_violations(
        {
            "piper_kernels.weights._clean": set(),
            "piper_kernels.weights._pkg.sub": set(),
            "piper_kernels.weights._pkg": {"triton_mod"},
            "piper_kernels.weights": {"triton_mod"},
            "seam": {"mid"},
            "mid": {"triton_mod"},
            "triton_mod": set(),
        },
        {"seam", "missing", "piper_kernels.weights._clean", "piper_kernels.weights._pkg.sub"},
        {"triton_mod"},
    ) == {
        "missing": ["<missing module>"],
        "piper_kernels.weights._pkg.sub": ["triton_mod"],
        "seam": ["triton_mod"],
    }
    assert _host_readback_calls_with_scope("def fn(x):\n    return x.item()\n") == [
        (2, "item", "fn")
    ]
    assert shared_arch_predicate_hits("if t.supports_tma or t.supports_pdl: pass\n") == [
        (1, "supports_pdl"),
        (1, "supports_tma"),
    ]
    assert shared_arch_predicate_hits(
        "from piper_kernels._triton._amd.accumulator_seed import (\n"
        "    gfx1201_int8_accumulator_seed as seed_fn,\n"
        ")\n"
        "def gfx1201_int8_accumulator_seed(): pass\n"
        "x = GFX1201_INT8_ACCUMULATOR_SEED\n"
        "seed_fn(t, 1, 1)\n",
        names=AMD_ONLY_ARCH_HELPERS,
        include_bare_names=True,
    ) == [
        (1, "gfx1201_int8_accumulator_seed"),
        (4, "gfx1201_int8_accumulator_seed"),
        (5, "GFX1201_INT8_ACCUMULATOR_SEED"),
    ]
    assert vendor_predicate_hits(
        "def select_backend(t, b: Literal['cuda', 'hip'] = 'cuda'):\n"
        "    if t.is_amd_hip: return 1\n"
        "    flag = t.is_nvidia_cuda\n"
        "    x = 1 if t.is_amd_hip else 0\n"
        "def run(t, plan, device):\n"
        '    if device.type == "cuda": pass\n'
        '    p = plan.accel_backend == "hip"\n'
        "    def _select_backend():\n"
        "        if t.is_amd_hip: return 1\n"
        '    d = {"hip": 1, "cuda": 2}\n'
        "    match t.backend:\n"
        '        case "hip": pass\n'
        '    q = t.backend == "cuda"\n'
        "@triton.jit\n"
        "def kern(accelerator_backend):\n"
        '    if accelerator_backend == "hip": pass\n'
    ) == [
        (2, "select_backend", "is_amd_hip", True),
        (3, "select_backend", "is_nvidia_cuda", False),
        (4, "select_backend", "is_amd_hip", False),
        (7, "run", "backend", False),
        (9, "", "is_amd_hip", True),
        (10, "run", "backend", False),
        (12, "run", "backend", False),
        (13, "run", "backend", False),
    ]
    assert _vendor_door_bypass_targets(
        Path("ops/_moe/dispatch.py"),
        {"piper_kernels.ops._moe._nvidia.launch", "piper_kernels.ops._moe._nvidia.backend"},
    ) == {"ops._moe._nvidia.launch"}
    assert _internal_type_checking_imports(
        "if TYPE_CHECKING:\n    import torch\n    from .tensor import Foo\n"
    ) == [(3, ".tensor")]
    inline_src = (
        "def f():\n"
        "    from ._nvidia.backend import BACKEND\n"
        "    from torch._dynamo.comptime import comptime\n"
        "    from ._nvidia.kernels import k\n"
    )
    assert inline_import_hits(
        inline_src, allow_dispatch_vendor_backend=True, allow_lazy_compile_hooks=True
    ) == [(4, "._nvidia.kernels")]
    assert exact_allowlist_violations({"a", "b"}, frozenset({"a"}), label="S", guidance="G")

    pdl_checked, pdl_offenders = find_primary_only_pdl_launch_violations(
        entries_from_sources(
            {
                "pkg/__init__.py": "",
                "pkg/other.py": ("@triton.jit\ndef _helper():\n    gdc_wait(True)\n"),
                "pkg/kernels.py": (
                    "@triton.jit\n"
                    "def _helper():\n"
                    "    gdc_launch_dependents(True)\n"
                    "@triton.jit\n"
                    "def _waiter():\n"
                    "    gdc_wait(True)\n"
                    "@triton.jit\n"
                    "def primary_k():\n"
                    '    """Never calls griddepcontrol.wait."""\n'
                    "    _helper()\n"
                    "@triton.jit\n"
                    "def waiting_k():\n"
                    "    _waiter()\n"
                    "    gdc_launch_dependents(True)\n"
                ),
                "pkg/dispatch.py": (
                    "from .kernels import primary_k, waiting_k\n"
                    "def _opts(use_pdl=False):\n"
                    '    return {"launch_pdl": True} if use_pdl else {}\n'
                    "def _pair_opts(use_pdl=False):\n"
                    '    return {}, ({"launch_pdl": True} if use_pdl else {})\n'
                    "def _bad(g):\n"
                    "    primary_k[g](launch_pdl=True)\n"
                    "    d1 = dict(launch_pdl=True)\n"
                    "    primary_k[g](**d1)\n"
                    "    d2 = {}\n"
                    '    d2.update({"launch_pdl": True})\n'
                    "    primary_k[g](**d2)\n"
                    "    d3 = {}\n"
                    '    d3 |= {"launch_pdl": True}\n'
                    "    primary_k[g](**d3)\n"
                    "    _, d4 = _pair_opts(True)\n"
                    "    primary_k[g](**d4)\n"
                    "    primary_k[g](**_opts(use_pdl=True))\n"
                    "    _forward(primary_k, d1)\n"
                    "def _ok(g):\n"
                    '    outer = {"launch_pdl": True}\n'
                    "    def _inner():\n"
                    "        outer = {}\n"
                    "        primary_k[g](**outer)\n"
                    "    primary_k[g](launch_pdl=False)\n"
                    '    primary_k[g](**{"launch_pdl": False})\n'
                    '    stripped = {k: v for k, v in outer.items() if k != "launch_pdl"}\n'
                    "    primary_k[g](**stripped)\n"
                    "    primary_k[g](**_opts())\n"
                    "    waiting_k[g](launch_pdl=True)\n"
                ),
            }
        )
    )
    assert pdl_checked == 12
    assert pdl_offenders == [
        "pkg/dispatch.py:7 (primary_k)",
        "pkg/dispatch.py:9 (primary_k)",
        "pkg/dispatch.py:12 (primary_k)",
        "pkg/dispatch.py:15 (primary_k)",
        "pkg/dispatch.py:17 (primary_k)",
        "pkg/dispatch.py:18 (primary_k)",
        "pkg/dispatch.py:19 (primary_k)",
    ]

    fence_checked, fence_missing, fence_unsafe = audit_lds_only_fences(
        entries_from_sources(
            {
                "pkg/__init__.py": "",
                "pkg/kernels.py": (
                    "@triton.jit\n"
                    "def _red_helper(x):\n"
                    "    return tl.sum(x)\n"
                    "@triton.jit\n"
                    "def _dbg_helper():\n"
                    "    tl.debug_barrier()\n"
                    "@triton.jit\n"
                    "def safe_bar_k(x):\n"
                    "    return _red_helper(x)\n"
                    "@triton.jit\n"
                    "def dbg_k(x):\n"
                    "    _dbg_helper()\n"
                    "    return tl.sum(x)\n"
                    "@triton.jit\n"
                    "def sys_k(ptr):\n"
                    '    tl.atomic_store(ptr, 1, sem="release", scope="sys")\n'
                ),
                "pkg/dispatch.py": (
                    "from dataclasses import dataclass\n"
                    "from .kernels import dbg_k, safe_bar_k, sys_k\n"
                    "@dataclass\n"
                    "class Plan:\n"
                    "    opts: dict\n"
                    "@dataclass\n"
                    "class Other:\n"
                    "    opts: dict\n"
                    "def _make_plan(t) -> Plan:\n"
                    "    return Plan(opts=lds_only_fence_options(t))\n"
                    "def _pair_opts(t):\n"
                    '    return {"block": 64}, lds_only_fence_options(t)\n'
                    "def _run(g, t, safe_flag, other: Other):\n"
                    "    safe_bar_k[g](num_warps=4)\n"
                    "    safe_bar_k[g](num_warps=1)\n"
                    "    safe_bar_k[g](num_warps=4, **lds_only_fence_options(requested=False))\n"
                    "    safe_bar_k[g](num_warps=4, **lds_only_fence_options(t, allow=False))\n"
                    "    plan = _make_plan(t)\n"
                    "    safe_bar_k[g](num_warps=4, **plan.opts)\n"
                    "    safe_bar_k[g](num_warps=4, **other.opts)\n"
                    "    const, opts = _pair_opts(t)\n"
                    "    safe_bar_k[g](num_warps=4, **const)\n"
                    "    safe_bar_k[g](num_warps=4, **opts)\n"
                    "    dbg_k[g](num_warps=4, **lds_only_fence_options(t))\n"
                    "    dbg_k[g](num_warps=4, **lds_only_fence_options(t, allow=True))\n"
                    "    dbg_k[g](num_warps=4, **lds_only_fence_options(t, allow=safe_flag))\n"
                    "    sys_k[g](num_warps=4, llvm_fn_attrs=LDS_ONLY_FENCE_ATTRS)\n"
                ),
            }
        )
    )
    assert fence_checked == 12
    assert fence_missing == {("pkg/dispatch.py", "safe_bar_k")}
    assert fence_unsafe == {
        ("pkg/dispatch.py", "dbg_k"),
        ("pkg/dispatch.py", "sys_k"),
    }

    # Verify non-bleed individually: tuple const alone, unrelated Other.opts, requested=False,
    # allow=False must each flag missing; allow=True on dbg_k must flag unsafe.
    for snippet, exp_missing, exp_unsafe in (
        ("safe_bar_k[g](num_warps=4, **lds_only_fence_options(requested=False))", True, False),
        ("safe_bar_k[g](num_warps=4, **lds_only_fence_options(t, allow=False))", True, False),
        ("safe_bar_k[g](num_warps=4, **other.opts)", True, False),
        ("const, _opts = _pair_opts(t)\n    safe_bar_k[g](num_warps=4, **const)", True, False),
        ("dbg_k[g](num_warps=4, **lds_only_fence_options(t, allow=True))", False, True),
    ):
        _, m_set, u_set = audit_lds_only_fences(
            entries_from_sources(
                {
                    "pkg/__init__.py": "",
                    "pkg/kernels.py": (
                        "@triton.jit\n"
                        "def safe_bar_k(x):\n"
                        "    return tl.sum(x)\n"
                        "@triton.jit\n"
                        "def dbg_k(x):\n"
                        "    tl.debug_barrier()\n"
                        "    return tl.sum(x)\n"
                    ),
                    "pkg/dispatch.py": (
                        "from dataclasses import dataclass\n"
                        "from .kernels import dbg_k, safe_bar_k\n"
                        "@dataclass\n"
                        "class Plan:\n"
                        "    opts: dict\n"
                        "@dataclass\n"
                        "class Other:\n"
                        "    opts: dict\n"
                        "def _make_plan(t) -> Plan:\n"
                        "    return Plan(opts=lds_only_fence_options(t))\n"
                        "def _pair_opts(t):\n"
                        '    return {"block": 64}, lds_only_fence_options(t)\n'
                        "def _run(g, t, other: Other):\n"
                        f"    {snippet}\n"
                    ),
                }
            )
        )
        assert bool(m_set) is exp_missing, snippet
        assert bool(u_set) is exp_unsafe, snippet
