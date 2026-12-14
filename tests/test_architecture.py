"""Repository architecture, containment, and boundary guardrails.

Keep legacy allowlists and ceilings strictly non-increasing: remove entries and
lower ceilings whenever cleanup lands, and never expand a legacy allowlist
without explicit justification and review.
"""

import ast
import dataclasses
import difflib
import functools
import importlib
import inspect
import io
import os
import re
import sys
import tokenize
import types
import typing
from collections.abc import Set as AbstractSet
from pathlib import Path

import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _REPO_ROOT / "src" / "piper_kernels"
_TESTS_ROOT = _REPO_ROOT / "tests"
_BENCHMARKS_ROOT = _REPO_ROOT / "benchmarks"
_SCRIPTS_ROOT = _REPO_ROOT / "scripts"

# Explicit manifest of all torch.library.custom_op registrations in src/piper_kernels/.
# Adding or removing a custom_op shows up directly in PR diffs here.
_REGISTERED_CUSTOM_OPS = frozenset(
    {
        "piper_kernels::cache_ewma_fetch_",
        "piper_kernels::cache_ewma_rebalance_",
        "piper_kernels::cache_plan_waves_",
        "piper_kernels::cache_s3_fifo_fetch_",
        "piper_kernels::cache_s3_fifo_put_",
        "piper_kernels::cache_stage_wave_",
        "piper_kernels::causal_conv1d",
        "piper_kernels::convrot_int8_add_",
        "piper_kernels::convrot_int8_addmm_",
        "piper_kernels::convrot_int8_conv3d",
        "piper_kernels::convrot_int8_ffn",
        "piper_kernels::convrot_int8_ffn_update_",
        "piper_kernels::convrot_int8_linear",
        "piper_kernels::convrot_int8_linear_prepared",
        "piper_kernels::convrot_int8_linear_projections",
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
        "piper_kernels::convrot_trellis_linear_projections",
        "piper_kernels::gated_delta_net",
        "piper_kernels::linear_projections",
        "piper_kernels::moe_ffn",
        "piper_kernels::moe_ffn_",
        "piper_kernels::moe_router",
        "piper_kernels::piper_attention",
        "piper_kernels::prepare_attention_qkv",
        "piper_kernels::sparse_indexer_topk",
        "piper_kernels::sparse_piper_attention",
        "piper_kernels::speculative_verify",
        "piper_kernels::top_k_top_p_sample",
        "piper_kernels::trellis_attention_decode",
        "piper_kernels::trellis_kv_freeze_pages_",
    }
)

# Exact public package surface: every other file/dir in src/piper_kernels/ must start with `_`.
_PUBLIC_PACKAGE_INITS = frozenset(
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
_L0_SHARED_MODULES = frozenset(
    {
        "_input_activations",
        "_residual",
        "_rms_norm",
        "_source_hash",
        "_stochastic_quantization",
        "_triton",
        "_tuning_io",
        "_validation",
    }
)
_ZERO_INTERNAL_DEP_MODULES = frozenset({"_triton", "_tuning_io", "_validation"})
_DOMAIN_LAYERS: dict[str, int] = {
    **dict.fromkeys(_L0_SHARED_MODULES, 0),
    "weights": 1,
    "collectives": 1,
    "cache": 1,
    "ops": 2,
    "attention": 3,
}

# Shared internal toolboxes that features may legally import from.
_SHARED_INTERNAL_TOOLBOXES = frozenset(
    {
        "piper_kernels._input_activations",
        "piper_kernels._residual",
        "piper_kernels._rms_norm",
        "piper_kernels._source_hash",
        "piper_kernels._stochastic_quantization",
        "piper_kernels._triton",
        "piper_kernels._tuning_io",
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
_ALLOWED_COMPOSITE_FEATURE_EDGES: frozenset[tuple[str, str]] = frozenset(
    {
        ("piper_kernels.attention._projected", "piper_kernels.attention._piper"),
        ("piper_kernels.attention._projected", "piper_kernels.attention._sparse_piper"),
        ("piper_kernels.attention._projected", "piper_kernels.ops._linear"),
        ("piper_kernels.ops._ffn", "piper_kernels.ops._linear"),
        ("piper_kernels.ops._moe", "piper_kernels.ops._linear"),
    }
)

# Only the ptxas spill-sidecar helper may force a single recovery compile on sidecar miss.
_TRITON_ALWAYS_COMPILE_ALLOWLIST = frozenset({"tests/_nvidia_resources.py"})

# Legacy private piper_kernels imports in benchmarks/ (lower/delete on cleanup).
_BENCHMARK_PRIVATE_IMPORT_MAX: dict[str, int] = {
    "benchmarks/bench_recurrent.py": 1,
    "benchmarks/lib/sparse_piper.py": 1,
    "benchmarks/lib/suite_attention.py": 7,
    "benchmarks/lib/suite_pipeline.py": 5,
    "benchmarks/lib/suite_weights.py": 4,
}

# Legacy private-plumbing imports in tests/ (exempting reference, contracts, targets, vendor
# tuning/backend, and public kernels/amd_compiler_workarounds in test_*compile*.py).
# Per-file ceilings keep parallel PRs conflict-free and tighten monotonically.
_TEST_PRIVATE_IMPORT_MAX: dict[str, int] = {
    "tests/_accelerators.py": 1,
    "tests/attention/convrot_int8_piper/test_context.py": 5,
    "tests/attention/convrot_int8_piper/test_context_compile.py": 3,
    "tests/attention/convrot_int8_piper/test_context_validation.py": 3,
    "tests/attention/convrot_int8_piper/test_gluon.py": 5,
    "tests/attention/convrot_int8_piper/test_output.py": 4,
    "tests/attention/convrot_int8_piper/test_output_schedule.py": 1,
    "tests/attention/convrot_int8_piper/test_output_validation.py": 1,
    "tests/attention/convrot_int8_piper/test_query.py": 4,
    "tests/attention/convrot_int8_piper/test_residual_add.py": 1,
    "tests/attention/convrot_int8_sparse_piper/_reference.py": 2,
    "tests/attention/convrot_int8_sparse_piper/test_amd.py": 9,
    "tests/attention/convrot_int8_sparse_piper/test_attention.py": 4,
    "tests/attention/convrot_int8_sparse_piper/test_backend.py": 7,
    "tests/attention/convrot_int8_sparse_piper/test_gluon.py": 7,
    "tests/attention/convrot_int8_sparse_piper/test_key.py": 2,
    "tests/attention/convrot_int8_sparse_piper/test_output.py": 1,
    "tests/attention/convrot_int8_sparse_piper/test_query.py": 2,
    "tests/attention/convrot_int8_sparse_piper/test_residual_add.py": 1,
    "tests/attention/convrot_int8_sparse_piper/test_value.py": 3,
    "tests/attention/fusion/test_output.py": 1,
    "tests/attention/fusion/test_projected_qk_triton.py": 1,
    "tests/attention/piper_attention/test_amd.py": 1,
    "tests/attention/piper_attention/test_amd_compile.py": 1,
    "tests/attention/piper_attention/test_backend.py": 4,
    "tests/attention/piper_attention/test_dispatch.py": 2,
    "tests/attention/piper_attention/test_nvidia_compile.py": 3,
    "tests/attention/piper_attention/test_policy.py": 1,
    "tests/attention/piper_attention/test_quantized.py": 1,
    "tests/attention/piper_attention/test_triton.py": 7,
    "tests/attention/piper_attention/test_windows.py": 2,
    "tests/attention/sparse_piper_attention/test_amd_attention.py": 5,
    "tests/attention/sparse_piper_attention/test_amd_compile.py": 1,
    "tests/attention/sparse_piper_attention/test_amd_fragments.py": 3,
    "tests/attention/sparse_piper_attention/test_async_copy.py": 5,
    "tests/attention/sparse_piper_attention/test_backend.py": 5,
    "tests/attention/sparse_piper_attention/test_force_blocks.py": 5,
    "tests/attention/sparse_piper_attention/test_full_keep.py": 4,
    "tests/attention/sparse_piper_attention/test_gluon.py": 2,
    "tests/attention/sparse_piper_attention/test_large_operand_offsets.py": 1,
    "tests/attention/sparse_piper_attention/test_minmax_pool.py": 5,
    "tests/attention/sparse_piper_attention/test_nvidia_compile.py": 2,
    "tests/attention/sparse_piper_attention/test_preparation.py": 4,
    "tests/attention/sparse_piper_attention/test_quantized_dispatch.py": 8,
    "tests/attention/sparse_piper_attention/test_reference.py": 4,
    "tests/attention/sparse_piper_attention/test_routes.py": 3,
    "tests/attention/sparse_piper_attention/test_schedules.py": 5,
    "tests/attention/sparse_piper_attention/test_scores.py": 2,
    "tests/attention/sparse_piper_attention/test_skip_dense_routing.py": 3,
    "tests/attention/sparse_piper_attention/test_tile_offset.py": 1,
    "tests/attention/test_convrot_int8_backend.py": 3,
    "tests/attention/test_qk_quantization.py": 1,
    "tests/benchmark_support/test_sparse_piper.py": 1,
    "tests/benchmark_support/test_suite_pipeline.py": 2,
    "tests/collectives/_helpers.py": 1,
    "tests/collectives/test_all_reduce.py": 1,
    "tests/collectives/test_collective_ops.py": 1,
    "tests/conv3d/convrot/int8/test_amd.py": 1,
    "tests/conv3d/convrot/int8/test_ops.py": 1,
    "tests/linear/convrot/int8/_legacy_matmul.py": 1,
    "tests/linear/convrot/int8/test_amd.py": 3,
    "tests/linear/convrot/int8/test_amd_compile.py": 4,
    "tests/linear/convrot/int8/test_amd_residual.py": 2,
    "tests/linear/convrot/int8/test_backend.py": 5,
    "tests/linear/convrot/int8/test_generic.py": 3,
    "tests/linear/convrot/int8/test_generic_compile.py": 2,
    "tests/linear/convrot/int8/test_nvidia_compile.py": 3,
    "tests/linear/convrot/int8/test_ops.py": 2,
    "tests/linear/convrot/int8/test_paired_projection.py": 1,
    "tests/linear/convrot/int8/test_reference.py": 2,
    "tests/linear/convrot/int8/test_residual.py": 2,
    "tests/linear/convrot/int8/test_splitk.py": 1,
    "tests/linear/convrot/int8/test_triton.py": 3,
    "tests/linear/convrot/int8/test_tuning.py": 1,
    "tests/linear/convrot/trellis/test_trellis_linear.py": 1,
    "tests/linear/test_device_context_gpu.py": 2,
    "tests/linear/test_device_launches.py": 7,
    "tests/linear/test_linear_prepared.py": 2,
    "tests/moe/test_moe.py": 1,
    "tests/recurrent/test_rms_norm.py": 1,
    "tests/test_residual.py": 3,
    "tests/test_stochastic_quantization.py": 3,
    "tests/trellis_format/test_compile.py": 3,
    "tests/trellis_format/test_decode.py": 1,
    "tests/trellis_format/test_encode.py": 1,
    "tests/trellis_format/test_viterbi.py": 1,
    "tests/triton/test_mixed_int8.py": 5,
    "tests/triton/test_runtime.py": 1,
    "tests/triton/test_stochastic_seed_argument.py": 1,
    "tests/weights/convrot/int8/test_update.py": 5,
    "tests/weights/convrot/test_rotation.py": 1,
    "tests/weights/convrot/test_triton.py": 2,
}

# Legacy private-global monkeypatch ceilings in tests/ (lower/delete as tests decouple).
_TEST_PRIVATE_MONKEYPATCH_MAX: dict[str, int] = {
    "tests/attention/convrot_int8_piper/test_context_compile.py": 4,
    "tests/attention/convrot_int8_piper/test_gluon.py": 4,
    "tests/attention/convrot_int8_piper/test_query.py": 1,
    "tests/attention/convrot_int8_sparse_piper/test_amd.py": 1,
    "tests/attention/convrot_int8_sparse_piper/test_backend.py": 9,
    "tests/attention/convrot_int8_sparse_piper/test_gluon.py": 2,
    "tests/attention/piper_attention/test_dispatch.py": 2,
    "tests/attention/test_convrot_int8_backend.py": 1,
    "tests/linear/convrot/int8/test_backend.py": 11,
    "tests/linear/convrot/int8/test_ops.py": 1,
    "tests/triton/test_amd_compiler_workarounds.py": 2,
    "tests/weights/convrot/int8/test_update.py": 4,
}

# Positive list of public constructor tensor-to-metadata normalization helpers allowed to
# read host scalars (.item()/.tolist()) outside weights/ and reference.py; zero host readbacks
# are allowed anywhere else in src/piper_kernels/.
_CONSTRUCTOR_TENSOR_INIT_HELPERS: frozenset[tuple[str, str]] = frozenset(
    {
        ("src/piper_kernels/attention/_sparse_piper/_budget.py", "_normalize_head_keep_ratios"),
        ("src/piper_kernels/cache/_cache.py", "_validate_initial_ids"),
    }
)

_SHARED_ARCH_PREDICATE_ATTRS = frozenset(
    {
        "is_known_architecture",
        "max_shared_mem_bytes",
        "resolve_tuning",
        "supports_pdl",
        "supports_tma",
        "supports_uint8_int8_mma",
    }
)
# Allowed public entry points into _nvidia/ and _amd/ from outside the vendor folder.
_ALLOWED_VENDOR_ENTRY_MODULES = frozenset({"backend", "tuning"})

_PUBLIC_API_SNAPSHOT_PATH = _TESTS_ROOT / "public_api_snapshot.txt"
_PUBLIC_DUNDERS = frozenset(
    {
        "__init__",
        "__enter__",
        "__exit__",
        "__len__",
        "__contains__",
        "__getitem__",
        "__iter__",
        "__call__",
    }
)
_HOST_READBACK_ATTRS = frozenset({"item", "cpu", "tolist", "numpy"})

_PASS_BASE_NAMES = frozenset(
    {
        "CustomGraphPass",
        "CustomInferenceAwareGraphPass",
        "CustomPassBase",
    }
)


@functools.lru_cache(maxsize=None)
def _iter_python_files(directory: Path) -> tuple[Path, ...]:
    return tuple(
        sorted(path for path in directory.rglob("*.py") if "__pycache__" not in path.parts)
    )


@functools.lru_cache(maxsize=None)
def _read_text(path: Path) -> str:
    return Path.read_text(path, encoding="utf-8")


@functools.lru_cache(maxsize=None)
def _parse_source_ast(source: str, filename: str = "<unknown>") -> ast.Module:
    return ast.parse(source, filename=filename)


@functools.lru_cache(maxsize=None)
def _parse_file_ast(path: Path) -> ast.Module:
    return _parse_source_ast(_read_text(path), str(path))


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


@functools.lru_cache(maxsize=None)
def _resolve_src_import_targets(path: Path) -> frozenset[str]:
    """Return fully-qualified piper_kernels.* module/symbol targets imported by a src file."""
    rel = path.relative_to(_SRC_ROOT)
    tree = _parse_file_ast(path)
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
    return frozenset(targets)


def _feature_owner(parts: tuple[str, ...]) -> str | None:
    """Return the owning feature package for a src/piper_kernels relative file path."""
    if len(parts) < 2:
        return None
    domain = parts[0]
    if domain in ("cache", "collectives"):
        return f"piper_kernels.{domain}"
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
    if domain in ("cache", "collectives"):
        return f"piper_kernels.{domain}"
    if domain in ("attention", "ops", "weights"):
        return f"piper_kernels.{domain}.{sub}"
    return None


def _is_exempt_test_import(
    module: str,
    imported_name: str | None = None,
    *,
    allow_compile_seams: bool = False,
) -> bool:
    """Allow tests to import blessed test seams (plus public kernels in ``test_*compile*.py``)."""
    parts = module.split(".")
    if parts[0] != "piper_kernels":
        return True
    is_public_symbol = imported_name is None or not imported_name.startswith("_")
    is_base_seam = (
        module == "piper_kernels._triton.targets"
        or (module == "piper_kernels._triton" and imported_name == "targets")
        or (parts[-1] in ("reference", "_reference", "contracts") and is_public_symbol)
        or imported_name in ("reference", "_reference", "contracts")
        or (
            len(parts) >= 2
            and parts[-2] in ("_nvidia", "_amd")
            and parts[-1] in ("tuning", "backend")
            and is_public_symbol
        )
        or (parts[-1] in ("_nvidia", "_amd") and imported_name in ("tuning", "backend"))
    )
    if is_base_seam or not allow_compile_seams:
        return is_base_seam
    # Offline compile suites (test_*compile*.py) may import public *.kernels, L0 primitives,
    # and RDNA4 workarounds.
    return (
        (module == "piper_kernels._triton.amd_compiler_workarounds" and is_public_symbol)
        or (module == "piper_kernels._triton" and imported_name == "amd_compiler_workarounds")
        or (module == "piper_kernels._triton.primitives" and is_public_symbol)
        or (module == "piper_kernels._triton" and imported_name == "primitives")
        or (parts[-1] == "kernels" and is_public_symbol)
        or imported_name == "kernels"
    )


def _count_private_piper_imports(path: Path, *, exempt_test_contracts: bool = False) -> int:
    if "piper_kernels" not in _read_text(path):
        return 0
    allow_compile_seams = (
        exempt_test_contracts and path.name.startswith("test_") and "compile" in path.stem
    )
    tree = _parse_file_ast(path)
    count = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                parts = alias.name.split(".")
                if parts[0] == "piper_kernels" and any(part.startswith("_") for part in parts[1:]):
                    if exempt_test_contracts and _is_exempt_test_import(
                        alias.name, allow_compile_seams=allow_compile_seams
                    ):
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
                if exempt_test_contracts and _is_exempt_test_import(
                    node.module, alias.name, allow_compile_seams=allow_compile_seams
                ):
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
    tree = _parse_source_ast(source, filename)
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


_MONKEYPATCH_TOKEN_RE = re.compile(r"\b(?:setattr|delattr|patch)\b")


def _count_private_monkeypatches(path: Path) -> int:
    source = _read_text(path)
    if _MONKEYPATCH_TOKEN_RE.search(source) is None:
        return 0
    return _count_private_monkeypatches_in_source(source, str(path))


_AST_IMPORT_RE = re.compile(r"\bast\b")


def _imports_ast(path: Path) -> bool:
    if _AST_IMPORT_RE.search(_read_text(path)) is None:
        return False
    tree = _parse_file_ast(path)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(alias.name == "ast" for alias in node.names):
            return True
        if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module == "ast":
            return True
    return False


def _uses_always_compile(path: Path) -> bool:
    source = _read_text(path)
    if "always_compile" not in source and "TRITON_ALWAYS_COMPILE" not in source:
        return False
    tree = _parse_file_ast(path)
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
    tokens = ("custom_op", "PatternMatcherPass", *_PASS_BASE_NAMES)
    for path in _iter_python_files(_SRC_ROOT):
        source = _read_text(path)
        if not any(token in source for token in tokens):
            continue
        tree = _parse_file_ast(path)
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
        assert isinstance(obj, types.ModuleType), (
            f"Top-level piper_kernels.__all__ must export domain namespaces only "
            f"(found non-module {sym!r}); import symbols from their canonical domain."
        )


def test_registered_custom_ops_and_no_fx_passes() -> None:
    """Keep custom_ops explicitly listed and block Inductor FX compiler passes."""
    fusion_packages = _fusion_subpackages()
    actual_ops, compiler_passes, pattern_matcher_passes = _collect_src_ops_and_passes()

    assert not fusion_packages, f"Legacy fusions/ subpackages are disallowed: {fusion_packages}"
    _assert_exact_allowlist(
        actual_ops,
        _REGISTERED_CUSTOM_OPS,
        label="_REGISTERED_CUSTOM_OPS",
        guidance=(
            "justify new torch.library.custom_op registrations (only split when PyTorch's "
            "schema forces it) and register them in tests/test_architecture.py"
        ),
    )
    assert compiler_passes == 0, (
        f"Inductor FX compiler passes are not used in piper-kernels (found {compiler_passes}); "
        "fused operators dispatch directly through public APIs (see AGENTS.md)."
    )
    assert pattern_matcher_passes == 0, (
        f"PatternMatcherPass is not used in piper-kernels (found {pattern_matcher_passes}); "
        "fused operators dispatch directly through public APIs (see AGENTS.md)."
    )


def test_domain_dependency_layers() -> None:
    """Enforce one-way domain layers (L0 -> weights/collectives/cache -> ops -> attention)."""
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
                or (src_layer == 1 and dst_layer == 1)
            ):
                violations.add((rel_posix, f"piper_kernels.{dst_domain}"))

    assert not violations, (
        "Domain layer violation (one-way layers L0 -> weights/collectives/cache -> ops -> "
        f"attention, no Layer 1 peer edges; move shared GPU helpers to L0 instead): "
        f"{sorted(violations)}"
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
                    is_shared_toolbox_vendor = owner.startswith(
                        "piper_kernels.attention._kernels"
                    ) or owner in ("piper_kernels._triton", "piper_kernels.weights.trellis")
                    if not is_own_vendor and not is_shared_toolbox_vendor:
                        vendor_leaks.add(
                            (src_feature, ".".join(["piper_kernels", *parts[: idx + 1]]))
                        )
                    break

    _assert_exact_allowlist(
        cross_feature,
        _ALLOWED_COMPOSITE_FEATURE_EDGES,
        label="_ALLOWED_COMPOSITE_FEATURE_EDGES",
        guidance=(
            "use public domain APIs or promote shared GPU/validation building blocks to a "
            "Layer 0 toolbox instead; see AGENTS.md"
        ),
    )
    assert not vendor_leaks, (
        "Cross-feature _nvidia/_amd vendor import blocked (promote shared GPU helpers to a "
        f"Layer 0 toolbox instead; see docs/dev/accelerators.md): {sorted(vendor_leaks)}"
    )


def test_package_init_docstrings() -> None:
    """Require every package __init__.py under src/piper_kernels/ to carry an overview docstring."""
    missing: list[str] = []
    for path in _iter_python_files(_SRC_ROOT):
        if path.name != "__init__.py":
            continue
        tree = _parse_file_ast(path)
        doc = ast.get_docstring(tree)
        if not doc or not doc.strip():
            missing.append(path.relative_to(_REPO_ROOT).as_posix())
    assert not missing, (
        "Every package __init__.py must have a brief plain-English overview docstring "
        f"(see docs/dev/writing-ops.md): {missing}"
    )


def test_no_new_ast_source_inspection_tests() -> None:
    """Prevent tests outside test_architecture.py from AST-parsing internal source modules."""
    actual = sorted(
        path.relative_to(_REPO_ROOT).as_posix()
        for path in _iter_python_files(_TESTS_ROOT)
        if path.relative_to(_REPO_ROOT).as_posix() != "tests/test_architecture.py"
        and _imports_ast(path)
    )
    assert not actual, (
        "AST-based source-inspection tests are disallowed outside tests/test_architecture.py "
        f"(see docs/dev/testing-and-bugs.md#writing-tests): {actual}"
    )


def test_no_always_compile_in_tests() -> None:
    """Prevent tests from bypassing Triton's persistent compiler cache."""
    actual = {
        path.relative_to(_REPO_ROOT).as_posix()
        for path in _iter_python_files(_TESTS_ROOT)
        if path.relative_to(_REPO_ROOT).as_posix() != "tests/test_architecture.py"
        and _uses_always_compile(path)
    }
    _assert_exact_allowlist(
        actual,
        _TRITON_ALWAYS_COMPILE_ALLOWLIST,
        label="_TRITON_ALWAYS_COMPILE_ALLOWLIST",
        guidance=(
            "do not disable Triton's compiler cache with always_compile or TRITON_ALWAYS_COMPILE "
            "in tests; see docs/dev/testing-and-bugs.md#writing-tests"
        ),
    )


def _exact_allowlist_violations(
    actual: set[typing.Any] | frozenset[typing.Any],
    allowlist: frozenset[typing.Any],
    *,
    label: str,
    guidance: str,
) -> list[str]:
    """Compare an actual item set against an exact allowlist (no unexpected or stale items)."""
    issues: list[str] = []
    unexpected = sorted(actual - allowlist)
    if unexpected:
        issues.append(f"Unexpected {label} entries ({guidance}): {unexpected}")
    stale = sorted(allowlist - actual)
    if stale:
        issues.append(
            f"Tighten {label} in tests/test_architecture.py by removing resolved entries: {stale}"
        )
    return issues


def _assert_exact_allowlist(
    actual: set[typing.Any] | frozenset[typing.Any],
    allowlist: frozenset[typing.Any],
    *,
    label: str,
    guidance: str,
) -> None:
    """Assert an actual set matches its exact allowlist (zero new and zero stale items)."""
    issues = _exact_allowlist_violations(actual, allowlist, label=label, guidance=guidance)
    assert not issues, "\n".join(issues)


def _per_file_ratchet_violations(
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
            f"Tighten {label} allowlist in tests/test_architecture.py by removing "
            f"cleaned-up files: {stale}"
        )
    return issues


def _assert_per_file_ratchet(
    actual: typing.Mapping[str, int],
    ceiling: typing.Mapping[str, int],
    *,
    label: str,
    guidance: str,
) -> None:
    """Assert per-file counts satisfy a conflict-free ceiling map."""
    issues = _per_file_ratchet_violations(actual, ceiling, label=label, guidance=guidance)
    assert not issues, "\n".join(issues)


def test_benchmark_private_import_ratchet() -> None:
    """Keep benchmarks decoupled from private piper_kernels internals."""
    actual_by_file: dict[str, int] = {}
    for path in _iter_python_files(_BENCHMARKS_ROOT):
        count = _count_private_piper_imports(path)
        if count > 0:
            actual_by_file[path.relative_to(_REPO_ROOT).as_posix()] = count

    _assert_per_file_ratchet(
        actual_by_file,
        _BENCHMARK_PRIVATE_IMPORT_MAX,
        label="_BENCHMARK_PRIVATE_IMPORT_MAX",
        guidance="benchmarks must use public piper_kernels APIs; see AGENTS.md",
    )


def test_test_private_import_ratchet() -> None:
    """Bound whitebox coupling to private plumbing in tests/ (exempting blessed test seams)."""
    actual_by_file: dict[str, int] = {}
    for path in _iter_python_files(_TESTS_ROOT):
        count = _count_private_piper_imports(path, exempt_test_contracts=True)
        if count > 0:
            actual_by_file[path.relative_to(_REPO_ROOT).as_posix()] = count

    _assert_per_file_ratchet(
        actual_by_file,
        _TEST_PRIVATE_IMPORT_MAX,
        label="_TEST_PRIVATE_IMPORT_MAX",
        guidance=(
            "tests may import public APIs, *.reference, *.contracts, "
            "piper_kernels._triton.targets, public vendor tuning/backend seams, and "
            "(in test_*compile*.py only) public *.kernels + _triton.primitives + "
            "_triton.amd_compiler_workarounds (see docs/dev/testing-and-bugs.md#writing-tests)"
        ),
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

    _assert_per_file_ratchet(
        actual_by_file,
        _TEST_PRIVATE_MONKEYPATCH_MAX,
        label="_TEST_PRIVATE_MONKEYPATCH_MAX",
        guidance=(
            "test observable contracts or use explicit dependency injection instead "
            "(see docs/dev/testing-and-bugs.md#writing-tests)"
        ),
    )


def test_architecture_detectors_catch_violations() -> None:
    """Verify helper classifiers catch private plumbing, feature leaks, and monkeypatches."""
    assert _private_feature_target(("weights", "QuantizedWeight")) is None
    assert _private_feature_target(("ops", "prepare_input")) is None
    assert _private_feature_target(("collectives", "CollectiveMailbox")) is None
    assert _private_feature_target(("cache", "SlotCache")) is None
    assert _private_feature_target(("attention", "piper_attention")) is None
    assert _private_feature_target(("weights", "__all__")) is None
    assert (
        _private_feature_target(("weights", "_convrot", "int8")) == "piper_kernels.weights._convrot"
    )
    assert _private_feature_target(("ops", "_linear", "_ops")) == "piper_kernels.ops._linear"
    assert _private_feature_target(("collectives", "_triton")) == "piper_kernels.collectives"
    assert _private_feature_target(("cache", "_ops")) == "piper_kernels.cache"
    assert _private_feature_target(("attention", "_piper", "dispatch")) == (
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
    assert not _is_exempt_test_import("piper_kernels.attention._piper.dispatch", "select_backend")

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

    assert _find_import_cycles({"a": {"b"}, "b": {"a"}, "c": {"c"}, "d": {"e"}, "e": set()}) == [
        ["a", "b"],
        ["c"],
    ]
    assert _find_import_cycles({"a": {"b"}, "b": {"c"}, "c": set()}) == []

    assert _has_jit_decorator(ast.parse("@triton.jit\ndef k(): pass\n"))
    assert _has_jit_decorator(ast.parse("@gluon.jit()\ndef k(): pass\n"))
    assert not _has_jit_decorator(ast.parse("def host_fn(): pass\n"))

    assert _host_readback_calls("x.item(); y.cpu().tolist(); z.numpy()\n") == [
        (1, "cpu"),
        (1, "item"),
        (1, "numpy"),
        (1, "tolist"),
    ]
    assert _host_readback_calls_with_scope("def fn(x):\n    return x.item()\n") == [
        (2, "item", "fn")
    ]
    assert _host_readback_calls("x.to(device=dev)\n") == []

    assert _shared_arch_predicate_hits(
        "if target.supports_tma or target.supports_pdl or target.max_shared_mem_bytes: pass\n"
    ) == [(1, "max_shared_mem_bytes"), (1, "supports_pdl"), (1, "supports_tma")]
    assert (
        _shared_arch_predicate_hits("if target.is_amd_hip or target.is_nvidia_cuda: pass\n") == []
    )

    assert _vendor_door_bypass_targets(
        Path("ops/_moe/dispatch.py"),
        {
            "piper_kernels.ops._moe._nvidia.launch",
            "piper_kernels.ops._moe._nvidia.backend",
            "piper_kernels.ops._moe._nvidia.tuning",
            "piper_kernels.ops._moe._nvidia.non_module_symbol",
        },
    ) == {"ops._moe._nvidia.launch"}

    assert _triton_imports_in_source(
        "import triton\nimport triton.language as tl\nfrom triton.experimental import gluon\n"
    ) == [(1, "triton"), (2, "triton.language"), (3, "triton.experimental")]
    assert (
        _triton_imports_in_source("from piper_kernels._triton.targets import AcceleratorTarget\n")
        == []
    )

    # 4-role tuning purity detector self-tests (positive per-role import matrix).
    assert _tuning_purity_violations(
        "import torch\nfrom ..contracts import AttentionPlan\n",
        Path("attention/_trellis_kv/_nvidia/tuning.py"),
        {"piper_kernels.attention._trellis_kv.contracts.AttentionPlan"},
    )
    assert (
        _tuning_purity_violations(
            "from __future__ import annotations\n"
            "from piper_kernels._tuning_io import load_arch_tunings\n",
            Path("attention/_trellis_kv/_nvidia/tuning.py"),
            {"piper_kernels._tuning_io.load_arch_tunings"},
        )
        == []
    )
    assert (
        _tuning_purity_violations(
            "from __future__ import annotations\n",
            Path("ops/_linear/convrot/trellis/_amd/tuning.py"),
            {"piper_kernels.ops._linear.convrot.trellis.contracts.MAX_MULTI_GEMV_PROJS"},
        )
        == []
    )
    assert _tuning_purity_violations(
        "from __future__ import annotations\n",
        Path("ops/_linear/convrot/trellis/_amd/tuning.py"),
        {"piper_kernels.ops._linear.convrot.trellis._ops"},
    )
    assert _tuning_purity_violations(
        "from __future__ import annotations\n",
        Path("ops/_linear/convrot/trellis/_amd/tuning.py"),
        {"piper_kernels.ops._linear.convrot.trellis.unrecognized_new_module"},
    )


def test_role_purity_detectors_catch_violations() -> None:
    """Verify contracts, planning, and vendor backend purity + positive role-import checks."""
    # 3-pillar vendor backend purity detector self-tests.
    bad_backend = (
        "# pyright: reportArgumentType=false\n"
        "import torch\n"
        "import triton\n"
        "def run(t):\n"
        "    if t.supports_tma:\n"
        "        with device_context(dev): pass\n"
    )
    backend_issues = _vendor_backend_purity_violations(
        bad_backend,
        feature_rel="ops/_moe",
        vendor="_nvidia",
        import_targets={"piper_kernels.ops._moe.dispatch", "piper_kernels.ops._moe._amd.tuning"},
    )
    assert any("pyright" in msg for msg in backend_issues)
    assert any("torch" in msg for msg in backend_issues)
    assert any("triton" in msg for msg in backend_issues)
    assert any("device_context" in msg for msg in backend_issues)
    assert any("arch predicate" in msg for msg in backend_issues)
    assert any("BACKEND" in msg for msg in backend_issues)
    assert any("make_backend" in msg for msg in backend_issues)
    assert any("dispatch" in msg for msg in backend_issues)
    assert any("_amd.tuning" in msg for msg in backend_issues)
    good_backend = (
        "from typing import TYPE_CHECKING\n"
        "if TYPE_CHECKING:\n"
        "    import torch\n"
        "def make_backend(arch=None): return arch\n"
        "BACKEND = make_backend()\n"
    )
    assert (
        _vendor_backend_purity_violations(
            good_backend,
            feature_rel="ops/_moe",
            vendor="_nvidia",
            import_targets={
                "piper_kernels._triton.targets.AcceleratorTarget",
                "piper_kernels.ops._moe._nvidia.tuning",
                "piper_kernels.ops._moe.contracts",
            },
        )
        == []
    )

    bad_contracts = (
        "import torch\nimport triton\n@triton.jit\ndef k(): pass\n"
        "def f(t, d):\n    if t.supports_tma:\n        with device_context(d): pass\n"
    )
    contracts_issues = _contracts_or_planning_purity_violations(
        bad_contracts,
        role="contracts",
        feature_rel="ops/_moe",
        import_targets={"piper_kernels.ops._moe._tuning"},
    )
    assert any("runtime torch" in msg for msg in contracts_issues)
    assert any("runtime triton" in msg for msg in contracts_issues)
    assert any("@jit" in msg for msg in contracts_issues)
    assert any("device_context" in msg for msg in contracts_issues)
    assert any("arch predicate" in msg for msg in contracts_issues)
    assert any("_tuning" in msg for msg in contracts_issues)
    good_contracts = (
        "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    import torch\n    import triton\n"
    )
    assert (
        _contracts_or_planning_purity_violations(
            good_contracts,
            role="contracts",
            feature_rel="ops/_moe",
            import_targets={"piper_kernels._triton.targets.AcceleratorTarget"},
        )
        == []
    )
    assert (
        _contracts_or_planning_purity_violations(
            "from __future__ import annotations\n",
            role="planning",
            feature_rel="ops/_moe",
            import_targets={"piper_kernels.ops._moe._tuning", "piper_kernels.ops._moe.contracts"},
        )
        == []
    )


def test_per_file_ratchet_detector_catches_violations() -> None:
    """Verify per-file ratchet and exact allowlist helpers catch regressions and stale entries."""
    assert _per_file_ratchet_violations({"a.py": 2}, {"a.py": 2}, label="L", guidance="G") == []
    assert _per_file_ratchet_violations({"a.py": 1}, {"a.py": 2}, label="L", guidance="G") == []
    assert any(
        "New L" in msg
        for msg in _per_file_ratchet_violations(
            {"a.py": 1, "b.py": 1}, {"a.py": 1}, label="L", guidance="G"
        )
    )
    assert any(
        "exceeded" in msg
        for msg in _per_file_ratchet_violations({"a.py": 3}, {"a.py": 2}, label="L", guidance="G")
    )
    assert any(
        "Tighten L" in msg
        for msg in _per_file_ratchet_violations({}, {"a.py": 1}, label="L", guidance="G")
    )
    assert _exact_allowlist_violations({"a"}, frozenset({"a"}), label="S", guidance="G") == []
    assert any(
        "Unexpected S" in msg
        for msg in _exact_allowlist_violations(
            {"a", "b"}, frozenset({"a"}), label="S", guidance="G"
        )
    )
    assert any(
        "Tighten S" in msg
        for msg in _exact_allowlist_violations(set(), frozenset({"a"}), label="S", guidance="G")
    )


def test_import_hygiene_detectors_catch_violations() -> None:
    """Verify internal TYPE_CHECKING and inline-import detectors catch regressions cleanly."""
    tc_source = (
        "from typing import TYPE_CHECKING\n"
        "if TYPE_CHECKING:\n"
        "    import torch\n"
        "    from torch._ops import OpOverload\n"
        "    import piper_kernels.ops._linear\n"
        "    from .tensor import Foo\n"
        "    from piper_kernels.attention._ops import bar\n"
    )
    assert _internal_type_checking_imports(tc_source) == [
        (5, "piper_kernels.ops._linear"),
        (6, ".tensor"),
        (7, "piper_kernels.attention._ops"),
    ]
    assert _internal_type_checking_imports("if TYPE_CHECKING:\n    import torch\n") == []

    inline_src = (
        "import os\n"
        "def outer():\n"
        "    from ._nvidia.backend import BACKEND\n"
        "    from ._amd.backend import BACKEND\n"
        "    from ._nvidia.kernels import k\n"
        "    from torch._dynamo.comptime import comptime\n"
        "    from torch._functorch._aot_autograd.autograd_cache import BypassAOTAutogradCache\n"
        "    def inner():\n"
        "        import sys\n"
    )
    assert _inline_import_hits(inline_src) == [
        (3, "._nvidia.backend"),
        (4, "._amd.backend"),
        (5, "._nvidia.kernels"),
        (6, "torch._dynamo.comptime"),
        (7, "torch._functorch._aot_autograd.autograd_cache"),
        (9, "sys"),
    ]
    assert _inline_import_hits(
        inline_src, allow_dispatch_vendor_backend=True, allow_lazy_compile_hooks=True
    ) == [
        (5, "._nvidia.kernels"),
        (9, "sys"),
    ]


def test_four_role_detectors_catch_violations() -> None:
    """Verify 4-role launcher, pure GPU kernel, and docstring-only __init__ detectors."""
    bad_launcher = (
        "from . import tuning\n"
        "import triton\n"
        "@triton.jit\n"
        "def k(): pass\n"
        "def run(t):  # noqa: PLR0913\n"
        "    return t.supports_pdl\n"
    )
    launcher_issues = _launcher_purity_violations(
        bad_launcher,
        {"piper_kernels.attention._trellis_kv._nvidia.tuning"},
        feature_rel="attention/_trellis_kv",
        vendor="_nvidia",
    )
    assert any("@jit" in msg for msg in launcher_issues)
    assert any("tuning" in msg for msg in launcher_issues)
    assert any("arch predicate" in msg for msg in launcher_issues)
    assert any("PLR0913" in msg for msg in launcher_issues)
    assert (
        _launcher_purity_violations(
            "import torch\ndef launch(): pass\n",
            {"piper_kernels.attention._trellis_kv._nvidia.kernels"},
            feature_rel="attention/_trellis_kv",
            vendor="_nvidia",
        )
        == []
    )
    assert _launcher_purity_violations(
        "import torch\ndef launch(): pass\n",
        {"piper_kernels.ops._moe._tuning"},
        feature_rel="ops/_moe",
        vendor=None,
    )

    bad_kernel = (
        "import torch\n"
        "def launch(t, dev):\n"
        "    if t.supports_tma:\n"
        "        with device_context(dev): pass\n"
    )
    kernel_issues = _vendor_kernel_purity_violations(
        bad_kernel,
        {"piper_kernels.attention._trellis_kv._nvidia.launch"},
        feature_rel="attention/_trellis_kv",
        vendor="_nvidia",
    )
    assert any("torch" in msg for msg in kernel_issues)
    assert any("device_context" in msg for msg in kernel_issues)
    assert any("arch predicate" in msg for msg in kernel_issues)
    assert any("launch" in msg for msg in kernel_issues)
    assert (
        _vendor_kernel_purity_violations(
            "from triton.experimental import gluon\n",
            set(),
            feature_rel="attention/_trellis_kv",
            vendor="_nvidia",
        )
        == []
    )
    # Pure GPU kernels also ban TYPE_CHECKING torch imports and non-ALL_CAPS contract imports.
    assert _vendor_kernel_purity_violations(
        "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    import torch\n",
        set(),
        feature_rel="attention/_trellis_kv",
        vendor="_nvidia",
    )

    shared_kernel_issues = _shared_kernel_purity_violations(
        bad_kernel,
        {
            "piper_kernels.ops._conv3d.convrot.int8.dispatch",
            "piper_kernels.ops._conv3d.convrot.int8.contracts.ConvolutionPlan",
        },
        feature_rel="ops/_conv3d/convrot/int8",
    )
    assert any("torch" in msg for msg in shared_kernel_issues)
    assert any("device_context" in msg for msg in shared_kernel_issues)
    assert any("arch predicate" in msg for msg in shared_kernel_issues)
    assert any("dispatch" in msg for msg in shared_kernel_issues)
    assert any("ConvolutionPlan" in msg for msg in shared_kernel_issues)
    assert (
        _shared_kernel_purity_violations(
            "import triton\nimport triton.language as tl\n",
            {"piper_kernels.weights._convrot.triton"},
            feature_rel="ops/_conv3d/convrot/int8",
        )
        == []
    )

    assert _vendor_init_docstring_only_violations("from . import backend, kernels, tuning\n")
    assert _vendor_init_docstring_only_violations('"""Doc."""\ndef __getattr__(n): return n\n')
    assert _vendor_init_docstring_only_violations('"""Docstring-only vendor root."""\n') == []

    # Vendor tuning/backend and feature contracts public seams are exempt; internals stay counted.
    assert _is_exempt_test_import("piper_kernels.attention._trellis_kv", "contracts")
    assert _is_exempt_test_import(
        "piper_kernels.attention._trellis_kv.contracts", "AttentionInputs"
    )
    assert not _is_exempt_test_import("piper_kernels.attention._trellis_kv.contracts", "_internal")
    assert not _is_exempt_test_import("piper_kernels.attention._trellis_kv", "dispatch")
    assert _is_exempt_test_import("piper_kernels.attention._trellis_kv._amd", "tuning")
    assert _is_exempt_test_import("piper_kernels.attention._trellis_kv._amd", "backend")
    assert _is_exempt_test_import("piper_kernels.attention._trellis_kv._amd.tuning", "ARCH_TUNINGS")
    assert not _is_exempt_test_import("piper_kernels.attention._trellis_kv._amd", "kernels")
    assert not _is_exempt_test_import("piper_kernels.attention._trellis_kv._amd", "launch")
    assert not _is_exempt_test_import("piper_kernels.attention._trellis_kv._amd.tuning", "_common")
    assert not _is_exempt_test_import(
        "piper_kernels.attention._trellis_kv._amd.backend", "_frozen_pass"
    )
    # Offline compile suites (test_*compile*.py) also exempt public *.kernels and RDNA4 workarounds.
    assert _is_exempt_test_import(
        "piper_kernels.attention._trellis_kv._amd", "kernels", allow_compile_seams=True
    )
    assert _is_exempt_test_import(
        "piper_kernels.ops._conv3d.convrot.int8.kernels",
        "conv3d_kernel",
        allow_compile_seams=True,
    )
    assert _is_exempt_test_import(
        "piper_kernels._triton.amd_compiler_workarounds",
        "lds_only_fence_options",
        allow_compile_seams=True,
    )
    assert not _is_exempt_test_import(
        "piper_kernels._triton.amd_compiler_workarounds", "lds_only_fence_options"
    )
    assert not _is_exempt_test_import(
        "piper_kernels.ops._conv3d.convrot.int8.kernels", "_private", allow_compile_seams=True
    )
    assert not _is_exempt_test_import(
        "piper_kernels.attention._trellis_kv._amd.kernels._sub", "fn", allow_compile_seams=True
    )
    assert not _is_exempt_test_import(
        "piper_kernels.attention._trellis_kv._amd", "launch", allow_compile_seams=True
    )


def test_four_role_naming_detectors_catch_violations() -> None:
    """Verify 4-role class suffix/prefix, launcher naming, __all__, and stage vocabulary rules."""
    assert _four_role_class_suffix_violations("class BadSchedule: pass\n", "tuning")
    assert (
        _four_role_class_suffix_violations(
            "class FooConfig: pass\nclass FooRule: pass\n"
            "class FooTuning: pass\nclass _Priv: pass\n",
            "tuning",
        )
        == []
    )
    assert _four_role_class_suffix_violations("class FooConfig: pass\n", "tuning", vendor="_nvidia")
    assert _four_role_class_suffix_violations("class FooLaunch: pass\n", "launch", vendor="_amd")
    assert (
        _four_role_class_suffix_violations(
            "class NvidiaFooConfig: pass\nclass NvidiaFooRule: pass\n",
            "tuning",
            vendor="_nvidia",
        )
        == []
    )
    assert _four_role_class_suffix_violations("class BadSpec: pass\n", "launch")
    assert (
        _four_role_class_suffix_violations("class AmdFooLaunch: pass\n", "launch", vendor="_amd")
        == []
    )
    assert _four_role_class_suffix_violations("class BadPolicy: pass\n", "backend")
    assert (
        _four_role_class_suffix_violations("class AmdBackend: pass\n", "backend", vendor="_amd")
        == []
    )
    assert _four_role_class_suffix_violations("class BadConfig: pass\n", "contracts")
    assert _four_role_class_suffix_violations("class BadSchedule: pass\n", "contracts")
    assert _four_role_class_suffix_violations("class MultiGemvSlots: pass\n", "contracts")
    assert (
        _four_role_class_suffix_violations(
            "class FooInputs: pass\nclass FooOperands: pass\n"
            "class FooPlan: pass\nclass FooBackend: pass\nclass FooCandidate: pass\n",
            "contracts",
        )
        == []
    )
    assert _launcher_purity_violations(
        "def launch_foo_nvidia(): pass\n",
        set(),
        feature_rel="attention/_trellis_kv",
        vendor="_nvidia",
    )
    assert _launcher_purity_violations(
        "def amd_compiler_opts(): pass\n",
        set(),
        feature_rel="attention/_trellis_kv",
        vendor="_amd",
    )
    assert _public_all_exports_violations('__all__ = ["_private_kernel"]\n')
    assert _public_all_exports_violations("__all__ = [123]\n")
    assert _public_all_exports_violations('__all__ = ["public_kernel"]\n') == []
    assert _public_all_exports_violations("x = 1\n")

    # Untyped Callable[..., ...] detector for 4-role contracts.py.
    assert _untyped_callable_hits("from collections.abc import Callable\nx: Callable[..., None]\n")
    assert _untyped_callable_hits('x: "Callable[..., int]"\n')
    assert (
        _untyped_callable_hits("from collections.abc import Callable\nx: Callable[[int], None]\n")
        == []
    )

    # Contract-owned stage vocabulary detectors.
    assert (
        _stage_vocabulary_violations(
            frozenset({"gemv", "gemm"}),
            {"_amd": frozenset({"scratch"}), "_nvidia": frozenset({"use_pdl"})},
            {"_amd": {"gemv", "gemm", "scratch"}, "_nvidia": {"gemv", "gemm", "use_pdl"}},
        )
        == []
    )
    assert any(
        "undeclared" in msg
        for msg in _stage_vocabulary_violations(
            frozenset({"gemm"}),
            {"_amd": frozenset(), "_nvidia": frozenset()},
            {"_amd": {"int8_gemv", "gemm"}, "_nvidia": {"gemv", "gemm"}},
        )
    )
    assert any(
        "promote" in msg
        for msg in _stage_vocabulary_violations(
            frozenset({"gemm"}),
            {"_amd": frozenset({"gemv"}), "_nvidia": frozenset({"gemv"})},
            {"_amd": {"gemv", "gemm"}, "_nvidia": {"gemv", "gemm"}},
        )
    )
    assert any(
        "both SHARED_STAGES and VENDOR_STAGES" in msg
        for msg in _stage_vocabulary_violations(
            frozenset({"gemm"}),
            {"_amd": frozenset({"gemm"})},
            {"_amd": {"gemm"}},
        )
    )
    assert any(
        "stale" in msg
        for msg in _stage_vocabulary_violations(
            frozenset({"gemm"}),
            {"_amd": frozenset({"old_knob"})},
            {"_amd": {"gemm"}},
        )
    )


def test_four_role_boundary_detectors_catch_violations() -> None:
    """Verify vendor backend top-level/__all__ and kernels/__init__ export/collision detectors."""
    assert _vendor_backend_toplevel_fn_violations("def validate_plan(): pass\n")
    assert (
        _vendor_backend_toplevel_fn_violations("def make_backend(): pass\ndef _h(): pass\n") == []
    )
    assert (
        _vendor_backend_all_violations(
            '__all__ = ["BACKEND", "NvidiaBackend", "make_backend"]\n', "_nvidia"
        )
        == []
    )
    assert (
        _vendor_backend_all_violations(
            '__all__ = ["BACKEND", "AmdBackend", "make_backend"]\n', "_amd"
        )
        == []
    )
    assert _vendor_backend_all_violations(
        '__all__ = ["BACKEND", "NvidiaBackend", "NvidiaGemmLaunch", "make_backend"]\n',
        "_nvidia",
    )
    assert _vendor_backend_all_violations(
        '__all__ = ["BACKEND", "LinearPlanInputs", "AmdBackend", "make_backend"]\n',
        "_amd",
    )
    assert _vendor_backend_all_violations('__all__ = ["AmdBackend", "make_backend"]\n', "_amd")
    assert _vendor_backend_all_violations(
        '__all__ = ["BACKEND", "AmdBackend", "make_backend"]\n', "_nvidia"
    )

    assert _vendor_kernels_export_violations('__all__ = ["decode"]\n', set())
    assert _vendor_kernels_export_violations('__all__ = ["_priv_kernel"]\n', set())
    assert _vendor_kernels_export_violations(
        '__all__ = ["int8_gemm_kernel"]\n', {"int8_gemm_kernel"}
    )
    assert (
        _vendor_kernels_export_violations(
            '__all__ = ["TMA_BLOCK_M", "int8_tma_gemm_kernel"]\n', {"int8_gemm_kernel"}
        )
        == []
    )
    assert _launcher_all_violations('__all__ = ["int8_gemm_kernel", "launch_gemm"]\n')
    assert _launcher_all_violations('__all__ = ["NvidiaGemmLaunch", "launch_gemm"]\n') == []
    bad_ops_src = "import triton\n@triton.jit\ndef k(): pass\nwith device_context(dev): pass\n"
    ops_issues = _ops_validation_purity_violations(
        bad_ops_src,
        role="ops",
        feature_rel="ops/_linear/convrot/int8",
        import_targets={"piper_kernels.ops._linear.convrot.int8._nvidia.backend"},
    )
    assert any("triton" in msg for msg in ops_issues)
    assert any("@jit" in msg for msg in ops_issues)
    assert any("device_context" in msg for msg in ops_issues)
    assert any("backend" in msg for msg in ops_issues)
    assert (
        _ops_validation_purity_violations(
            "import torch\n",
            role="ops",
            feature_rel="attention/_qkv_prepare",
            import_targets={"piper_kernels.attention._qkv_prepare.dispatch"},
        )
        == []
    )
    assert _ops_validation_purity_violations(
        "import torch\n",
        role="validation",
        feature_rel="ops/_linear/convrot/int8",
        import_targets={"piper_kernels.ops._linear.convrot.int8.ops"},
    )
    assert _ops_validation_purity_violations(
        "import torch\n",
        role="validation",
        feature_rel="attention/_qkv_prepare",
        import_targets={"piper_kernels.attention._qkv_prepare.dispatch"},
    )
    assert _ops_validation_purity_violations(
        "import torch\n",
        role="validation",
        feature_rel="ops/_moe",
        import_targets={"piper_kernels.ops._moe.reference"},
    )
    assert (
        _ops_validation_purity_violations(
            "import torch\n",
            role="validation",
            feature_rel="ops/_linear/convrot/int8",
            import_targets={"piper_kernels.ops._linear.validation.validate_linear_operands"},
        )
        == []
    )
    assert any(
        "missing SHARED_STAGES" in msg
        for msg in _stage_vocabulary_violations(
            frozenset({"gemv", "gemm"}),
            {"_amd": frozenset(), "_nvidia": frozenset()},
            {"_amd": {"gemm"}, "_nvidia": {"gemv", "gemm"}},
        )
    )


def test_four_role_jit_containment_detector_catches_violations(tmp_path: Path) -> None:
    """Verify 4-role @jit containment and legacy *triton/*gluon host-file detectors."""
    assert _is_four_role_kernel_path(Path("kernels.py"))
    assert _is_four_role_kernel_path(Path("kernels/gemm.py"))
    assert _is_four_role_kernel_path(Path("_nvidia/kernels/gemm.py"))
    assert _is_four_role_kernel_path(Path("_amd/kernels/decode.py"))
    assert not _is_four_role_kernel_path(Path("dispatch.py"))
    assert not _is_four_role_kernel_path(Path("triton.py"))
    assert not _is_four_role_kernel_path(Path("_nvidia/launch.py"))

    good_dir = tmp_path / "good_feature"
    (good_dir / "kernels").mkdir(parents=True)
    (good_dir / "_nvidia" / "kernels").mkdir(parents=True)
    (good_dir / "dispatch.py").write_text("def run(): pass\n", encoding="utf-8")
    (good_dir / "kernels" / "gemm.py").write_text("@triton.jit\ndef k(): pass\n", encoding="utf-8")
    (good_dir / "_nvidia" / "kernels" / "fast.py").write_text(
        "@gluon.jit\ndef g(): pass\n", encoding="utf-8"
    )
    assert _four_role_jit_containment_violations(good_dir) == []

    bad_dir = tmp_path / "bad_feature"
    (bad_dir / "kernels").mkdir(parents=True)
    (bad_dir / "kernels.py").write_text("@triton.jit\ndef k(): pass\n", encoding="utf-8")
    (bad_dir / "dispatch.py").write_text("@triton.jit\ndef leaked(): pass\n", encoding="utf-8")
    (bad_dir / "triton.py").write_text("def helper(): pass\n", encoding="utf-8")
    (bad_dir / "_multi_triton.py").write_text("def helper(): pass\n", encoding="utf-8")
    (bad_dir / "_union_gluon.py").write_text("@gluon.jit\ndef u(): pass\n", encoding="utf-8")
    issues = _four_role_jit_containment_violations(bad_dir)
    assert any("not both" in msg for msg in issues)
    assert any("dispatch.py" in msg and "@jit" in msg for msg in issues)
    assert any("_union_gluon.py" in msg and "@jit" in msg for msg in issues)
    # Non-allowlisted host/triton/gluon files fail closed via positive feature-root allowlist.
    entry_issues = _four_role_root_entry_violations(bad_dir)
    assert any("triton.py" in msg for msg in entry_issues)
    assert any("_multi_triton.py" in msg for msg in entry_issues)
    assert any("_union_gluon.py" in msg for msg in entry_issues)


def test_four_role_entry_allowlists_catch_violations(tmp_path: Path) -> None:
    """Verify positive 4-role feature-root, vendor-folder, and archetype entry allowlists."""
    good_feat = tmp_path / "good_layout"
    (good_feat / "kernels").mkdir(parents=True)
    (good_feat / "_nvidia" / "kernels").mkdir(parents=True)
    (good_feat / "orphaned_cache" / "__pycache__").mkdir(parents=True)
    (good_feat / "orphaned_cache" / "__pycache__" / "stale.pyc").write_bytes(b"")
    for name in (
        "__init__.py",
        "ops.py",
        "validation.py",
        "contracts.py",
        "dispatch.py",
        "_launch.py",
    ):
        (good_feat / name).write_text("", encoding="utf-8")
    for name in ("__init__.py", "tuning.py", "tuning.json", "backend.py", "launch.py"):
        (good_feat / "_nvidia" / name).write_text("", encoding="utf-8")
    assert _four_role_root_entry_violations(good_feat) == []
    assert _vendor_entry_violations(good_feat / "_nvidia", "_nvidia") == []

    bad_feat = tmp_path / "bad_layout"
    (bad_feat / "_generic").mkdir(parents=True)
    (bad_feat / "_generic" / "__init__.py").write_text("", encoding="utf-8")
    (bad_feat / "_nvidia" / "tuning").mkdir(parents=True)
    (bad_feat / "_nvidia" / "tuning" / "__init__.py").write_text("", encoding="utf-8")
    (bad_feat / "utils.py").write_text("", encoding="utf-8")
    (bad_feat / "_ops.py").write_text("", encoding="utf-8")
    (bad_feat / "_extra_ops.py").write_text("", encoding="utf-8")
    (bad_feat / "_random_private.py").write_text("", encoding="utf-8")
    (bad_feat / "_nvidia" / "policy.py").write_text("", encoding="utf-8")
    (bad_feat / "_nvidia" / "helpers.py").write_text("", encoding="utf-8")
    (bad_feat / "_nvidia" / "tuning.py").write_text("", encoding="utf-8")
    root_issues = _four_role_root_entry_violations(bad_feat)
    assert any("_generic/" in msg for msg in root_issues)
    assert any("utils.py" in msg for msg in root_issues)
    assert any("_ops.py" in msg for msg in root_issues)
    assert any("_extra_ops.py" in msg for msg in root_issues)
    assert any("_random_private.py" in msg for msg in root_issues)
    vendor_issues = _vendor_entry_violations(bad_feat / "_nvidia", "_nvidia")
    assert any("policy.py" in msg for msg in vendor_issues)
    assert any("helpers.py" in msg for msg in vendor_issues)
    assert any("not both" in msg for msg in vendor_issues)

    # Closed-world archetype helper catches stray files/dirs and missing required files.
    archetype_issues = _archetype_entry_violations(
        bad_feat,
        allowed_subdirs=frozenset({"_nvidia"}),
        allowed_files=frozenset({"__init__.py"}),
        exact_subdirs=True,
        exact_files=True,
        label="l0_toolbox",
    )
    assert any("unexpected subdirectories" in msg for msg in archetype_issues)
    assert any("unexpected files" in msg for msg in archetype_issues)
    assert any("missing required files" in msg for msg in archetype_issues)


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
        Audit().visit(_parse_file_ast(path))
    assert native_calls
    assert not unguarded, unguarded


def _format_annotation(ann: object) -> str:
    if isinstance(ann, str):
        res = ann
    elif ann is type(None):
        res = "None"
    elif ann is Ellipsis:
        res = "..."
    elif ann is typing.ClassVar:
        res = "ClassVar"
    elif isinstance(ann, typing.ForwardRef):
        res = ann.__forward_arg__
    elif isinstance(ann, types.UnionType):
        res = " | ".join(_format_annotation(arg) for arg in typing.get_args(ann))
    elif (origin := typing.get_origin(ann)) is typing.Literal:
        args = ", ".join(repr(arg) for arg in typing.get_args(ann))
        res = f"Literal[{args}]"
    elif origin is not None:
        args = ", ".join(_format_annotation(arg) for arg in typing.get_args(ann))
        res = f"{_format_annotation(origin)}[{args}]"
    elif isinstance(ann, type):
        res = f"torch.{ann.__qualname__}" if ann.__module__ == "torch" else ann.__qualname__
    elif isinstance(ann, typing.TypeAliasType):
        res = ann.__name__
    else:
        res = repr(ann)
    return res


def _format_default(val: object) -> str:
    if isinstance(val, torch.dtype):
        return str(val)
    if isinstance(val, types.FunctionType):
        return f"<fn {val.__name__}>"
    return repr(val)


def _format_signature(obj: object) -> str:
    try:
        sig = inspect.signature(obj)  # type: ignore[arg-type]
    except TypeError, ValueError:
        return "(...)"
    parts: list[str] = []
    pos_only = False
    kw_only = False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.POSITIONAL_ONLY:
            pos_only = True
        elif pos_only:
            parts.append("/")
            pos_only = False
        if param.kind == inspect.Parameter.KEYWORD_ONLY and not kw_only:
            parts.append("*")
            kw_only = True
        elif param.kind == inspect.Parameter.VAR_POSITIONAL:
            kw_only = True
        prefix = (
            "*"
            if param.kind == inspect.Parameter.VAR_POSITIONAL
            else ("**" if param.kind == inspect.Parameter.VAR_KEYWORD else "")
        )
        chunk = f"{prefix}{param.name}"
        if param.annotation is not inspect.Parameter.empty:
            chunk += f": {_format_annotation(param.annotation)}"
        if param.default is not inspect.Parameter.empty:
            chunk += f" = {_format_default(param.default)}"
        parts.append(chunk)
    if pos_only:
        parts.append("/")
    ret = ""
    if sig.return_annotation is not inspect.Signature.empty:
        ret = f" -> {_format_annotation(sig.return_annotation)}"
    return f"({', '.join(parts)}){ret}"


def _render_class_api(name: str, cls: type) -> list[str]:
    bases = [base.__name__ for base in cls.__bases__ if base is not object]
    base_str = f"({', '.join(bases)})" if bases else ""
    out = [f"class {name}{base_str}:"]
    annotations = {k: v for k, v in inspect.get_annotations(cls).items() if not k.startswith("_")}
    members: list[str] = [f"  field {k}: {_format_annotation(v)}" for k, v in annotations.items()]

    for mname, raw in cls.__dict__.items():
        if mname.startswith("_") and mname not in _PUBLIC_DUNDERS:
            continue
        if mname == "__init__" and getattr(raw, "__module__", None) == "typing":
            continue
        if isinstance(raw, property):
            ret = ""
            if raw.fget is not None:
                sig = inspect.signature(raw.fget)
                if sig.return_annotation is not inspect.Signature.empty:
                    ret = f" -> {_format_annotation(sig.return_annotation)}"
            rw = "property(rw)" if raw.fset is not None else "property"
            members.append(f"  {rw} {mname}{ret}")
        elif isinstance(raw, (staticmethod, classmethod)):
            members.append(f"  {type(raw).__name__} {mname}{_format_signature(raw.__func__)}")
        elif inspect.isfunction(raw) or inspect.ismethoddescriptor(raw) or inspect.isbuiltin(raw):
            members.append(f"  def {mname}{_format_signature(raw)}")
        elif isinstance(raw, types.MemberDescriptorType) and mname in annotations:
            continue
        elif not callable(raw):
            members.append(f"  attr {mname}: {type(raw).__name__}")

    out.extend(sorted(set(members)))
    return out


def _render_public_api_snapshot() -> str:
    """Render canonical public package signatures and registered custom_op schemas."""
    lines: list[str] = []
    domain_owner: dict[int, str] = {}
    domain_pkgs = sorted(
        ".".join(Path(init_rel).relative_to("src").parts[:-1])
        for init_rel in _PUBLIC_PACKAGE_INITS
        if init_rel != "src/piper_kernels/__init__.py"
    )
    for pkg_name in domain_pkgs:
        mod = importlib.import_module(pkg_name)
        lines.append(f"[{pkg_name}]")
        for sym in sorted(mod.__all__):
            obj = getattr(mod, sym)
            if isinstance(obj, types.ModuleType):
                lines.append(f"module {sym} -> {obj.__name__}")
                continue
            domain_owner[id(obj)] = f"{pkg_name}.{sym}"
            if inspect.isclass(obj):
                lines.extend(_render_class_api(sym, obj))
            elif inspect.isfunction(obj):
                lines.append(f"def {sym}{_format_signature(obj)}")
            elif isinstance(obj, typing.TypeAliasType):
                lines.append(f"type {sym} = {_format_annotation(obj.__value__)}")
            elif isinstance(obj, types.UnionType) or typing.get_origin(obj) is not None:
                lines.append(f"type {sym} = {_format_annotation(obj)}")
            else:
                lines.append(f"const {sym} = {obj!r}")
        lines.append("")

    root_mod = importlib.import_module("piper_kernels")
    lines.append("[piper_kernels]")
    for sym in sorted(root_mod.__all__):
        obj = getattr(root_mod, sym)
        if isinstance(obj, types.ModuleType):
            lines.append(f"module {sym} -> {obj.__name__}")
        else:
            lines.append(f"reexport {sym} -> {domain_owner[id(obj)]}")
    lines.append("")

    lines.append("[custom_ops]")
    for op_name in sorted(_REGISTERED_CUSTOM_OPS):
        namespace, name = op_name.split("::", 1)
        packet = getattr(getattr(torch.ops, namespace), name)
        lines.append(str(packet.default._schema))

    return "\n".join(lines) + "\n"


def _find_import_cycles(adjacency: dict[str, set[str]]) -> list[list[str]]:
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


def _build_src_module_graph() -> dict[str, set[str]]:
    """Build exact internal module dependency adjacency map across src/piper_kernels/."""
    mod_for_path: dict[Path, str] = {}
    for path in _iter_python_files(_SRC_ROOT):
        rel = path.relative_to(_SRC_ROOT)
        parts = list(rel.parts)
        parts = (
            parts[:-1]
            if parts[-1] == "__init__.py"
            else [*parts[:-1], parts[-1].removesuffix(".py")]
        )
        mod_for_path[path] = ".".join(["piper_kernels", *parts])

    known = set(mod_for_path.values())
    adjacency: dict[str, set[str]] = {mod: set() for mod in known}

    for path, mod in mod_for_path.items():
        rel = path.relative_to(_SRC_ROOT)
        tree = _parse_file_ast(path)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                adjacency[mod].update(
                    alias.name for alias in node.names if alias.name in known and alias.name != mod
                )
            elif isinstance(node, ast.ImportFrom):
                adjacency[mod].update(_resolve_import_from_edges(node, mod, rel, known))

    return adjacency


def _is_jit_decorator(dec: ast.expr) -> bool:
    if isinstance(dec, ast.Attribute) and dec.attr == "jit":
        return True
    return (
        isinstance(dec, ast.Call)
        and isinstance(dec.func, ast.Attribute)
        and dec.func.attr in ("jit", "autotune")
    )


def _has_jit_decorator(tree: ast.AST) -> bool:
    """Classify modules containing Triton/Gluon JIT kernels by decorator rather than filename."""
    return any(
        _is_jit_decorator(dec)
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        for dec in node.decorator_list
    )


def _host_readback_calls_with_scope(
    source: str, filename: str = "<string>"
) -> list[tuple[int, str, str]]:
    """Return ``(lineno, attr, enclosing_fn)`` hits for host-readback calls."""
    tree = _parse_source_ast(source, filename)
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


def _host_readback_calls(source: str, filename: str = "<string>") -> list[tuple[int, str]]:
    """Return ``(lineno, attr)`` hits for host-readback calls (item/cpu/tolist/numpy)."""
    return [(lineno, attr) for lineno, attr, _ in _host_readback_calls_with_scope(source, filename)]


def test_public_api_and_custom_op_schemas_match_snapshot() -> None:
    """Catch accidental public signature or custom_op schema drift via a checked-in snapshot."""
    actual = _render_public_api_snapshot()
    if os.environ.get("UPDATE_API_SNAPSHOT") == "1":
        _PUBLIC_API_SNAPSHOT_PATH.write_text(actual, encoding="utf-8", newline="\n")

    assert _PUBLIC_API_SNAPSHOT_PATH.exists(), (
        f"Missing {_PUBLIC_API_SNAPSHOT_PATH}. Generate with: "
        "UPDATE_API_SNAPSHOT=1 uv run pytest tests/test_architecture.py"
    )
    expected = _PUBLIC_API_SNAPSHOT_PATH.read_text(encoding="utf-8")
    if actual != expected:
        diff = "".join(
            difflib.unified_diff(
                expected.splitlines(keepends=True),
                actual.splitlines(keepends=True),
                fromfile="tests/public_api_snapshot.txt",
                tofile="current public API + custom_ops",
            )
        )
        raise AssertionError(
            "Public API or custom_op schema drift detected! Review the diff carefully; "
            "if intentional, regenerate with:\n"
            "  UPDATE_API_SNAPSHOT=1 uv run pytest tests/test_architecture.py\n\n"
            f"{diff}"
        )


def _public_callables(pkg_name: str, sym: str, obj: object) -> list[tuple[str, object]]:
    if inspect.isfunction(obj):
        return [(f"{pkg_name}.{sym}", obj)]
    if not inspect.isclass(obj):
        return []
    result: list[tuple[str, object]] = []
    for attr_name, attr_val in obj.__dict__.items():
        if attr_name.startswith("_") and attr_name not in ("__init__", "__new__"):
            continue
        if attr_name == "__new__" and issubclass(obj, tuple):
            continue
        fn = (
            attr_val.__func__
            if isinstance(attr_val, (classmethod, staticmethod))
            else (attr_val.fget if isinstance(attr_val, property) else attr_val)
        )
        if callable(fn):
            result.append((f"{pkg_name}.{sym}.{attr_name}", fn))
    return result


def _collect_public_exports_and_private_params() -> tuple[set[str], list[str]]:
    exported: set[str] = set()
    private_param_leaks: list[str] = []
    for init_rel in sorted(_PUBLIC_PACKAGE_INITS):
        pkg_name = ".".join(Path(init_rel).relative_to("src").parts[:-1])
        mod = importlib.import_module(pkg_name)
        for sym in mod.__all__:
            exported.add(sym)
            obj = getattr(mod, sym)
            if isinstance(obj, types.ModuleType):
                continue
            for qname, fn in _public_callables(pkg_name, sym, obj):
                exported.update(tp.__name__ for tp in getattr(fn, "__type_params__", ()))
                try:
                    sig = inspect.signature(fn)
                except TypeError, ValueError:
                    continue
                private_param_leaks.extend(
                    f"{qname}({pname})" for pname in sig.parameters if pname.startswith("_")
                )
    return exported, private_param_leaks


def test_public_api_signatures_are_self_contained() -> None:
    """Block private parameter/type leaks and unexported type aliases in public APIs."""
    exported, private_param_leaks = _collect_public_exports_and_private_params()
    assert not private_param_leaks, (
        "Public API callables must not expose private '_'-prefixed parameters: "
        f"{sorted(private_param_leaks)}"
    )

    py_snapshot = _render_public_api_snapshot().split("[custom_ops]", 1)[0]
    std_types = {
        "Callable",
        "ClassVar",
        "False",
        "Iterator",
        "Literal",
        "Mapping",
        "Module",
        "None",
        "NoneType",
        "Self",
        "Sequence",
        "SymInt",
        "Tensor",
        "True",
    }
    private_type_leaks: list[str] = []
    unexported_type_refs: list[str] = []
    for line in py_snapshot.splitlines():
        stripped = line.strip()
        if not stripped.startswith(("def ", "classmethod ", "property ", "field ", "type ")):
            continue
        cleaned = re.sub(r"'[^']*'|\"[^\"]*\"", "", stripped)
        private_type_leaks.extend(
            f"{tok} in {stripped}"
            for tok in re.findall(r"\b_[A-Za-z][A-Za-z0-9_]*\b", cleaned)
            if not (tok.startswith("__") and tok.endswith("__"))
        )
        unexported_type_refs.extend(
            f"{tok} in {stripped}"
            for tok in re.findall(r"\b[A-Z][A-Za-z0-9_]+\b", cleaned)
            if tok not in exported and tok not in std_types and not tok.isupper()
        )

    assert not private_type_leaks, (
        f"Public API snapshot leaks private '_'-prefixed names: {private_type_leaks}"
    )
    assert not unexported_type_refs, (
        "Public API signatures reference unexported type names (export in __all__ or inline): "
        f"{unexported_type_refs}"
    )


def test_versioning_md_lists_all_public_packages() -> None:
    """Keep VERSIONING.md compatibility package list synchronized with _PUBLIC_PACKAGE_INITS."""
    versioning_text = (_REPO_ROOT / "VERSIONING.md").read_text(encoding="utf-8")
    documented = set(re.findall(r"`(piper_kernels(?:\.[a-z_][a-z0-9_]*)*)`", versioning_text))
    expected = {".".join(Path(p).relative_to("src").parts[:-1]) for p in _PUBLIC_PACKAGE_INITS}
    assert documented == expected, (
        "VERSIONING.md public package list drifted from _PUBLIC_PACKAGE_INITS: "
        f"missing={sorted(expected - documented)}, extra={sorted(documented - expected)}"
    )


def _callable_convention_violations(qname: str, sig: inspect.Signature) -> list[str]:
    issues: list[str] = []
    for pname, param in sig.parameters.items():
        if pname == "activation_fn":
            issues.append(f"{qname}: banned parameter 'activation_fn' (use 'activation')")
        if pname == "x":
            issues.append(f"{qname}: banned parameter 'x' (use 'input')")
        if param.default == "none":
            issues.append(f"{qname}({pname}): banned 'none' sentinel default (use None)")
        if pname in ("norm_weight_offset", "weight_offset") and param.default not in (
            inspect.Parameter.empty,
            0.0,
            None,
        ):
            issues.append(
                f"{qname}({pname}): norm weight offset default must be 0.0 or None, "
                f"got {param.default!r}"
            )
        if (
            qname.endswith(".empty")
            and pname == "device"
            and param.default not in (inspect.Parameter.empty, None)
        ):
            issues.append(
                f"{qname}(device): .empty() device default must be None, got {param.default!r}"
            )
    return issues


def _snapshot_convention_violations(snapshot: str) -> list[str]:
    issues: list[str] = []
    in_custom_ops = False
    for line in snapshot.splitlines():
        stripped = line.strip()
        if stripped == "[custom_ops]":
            in_custom_ops = True
            continue
        if re.search(r"['\"]none['\"]", stripped, flags=re.IGNORECASE):
            issues.append(f"banned 'none' sentinel in {stripped}")
        if re.search(r"\bactivation_fn\b", stripped):
            issues.append(f"banned 'activation_fn' in {stripped}")
        if in_custom_ops and re.search(
            r"\b(?:norm_)?weight_offset=(?!(?:0(?:\.0?)?|None)(?:[,)]|$))[^,)]+", stripped
        ):
            issues.append(f"non-zero weight_offset default in {stripped}")
    return issues


def test_public_api_conventions() -> None:
    """Enforce zero-allowlist naming and default conventions across public APIs and custom_ops."""

    def _bad_op(x, activation_fn="none", norm_weight_offset=1.0):
        return x, activation_fn, norm_weight_offset

    def _bad_empty(device="cuda"):
        return device

    bad_callable = _callable_convention_violations("pkg.bad", inspect.signature(_bad_op))
    assert len(bad_callable) == 4
    assert _callable_convention_violations("pkg.Cls.empty", inspect.signature(_bad_empty))
    bad_snap = _snapshot_convention_violations(
        "def f(activation: Literal['none', 'silu'] = 'none')\n"
        "[custom_ops]\n"
        "piper_kernels::ok(Tensor input, float norm_weight_offset=0., float? weight_offset=None)\n"
        'piper_kernels::bad(Tensor input, str activation_fn="none", float norm_weight_offset=1.)\n'
        "piper_kernels::bad2(Tensor input, float weight_offset=0.5)\n"
    )
    assert len(bad_snap) == 5

    issues: list[str] = []
    for init_rel in sorted(_PUBLIC_PACKAGE_INITS):
        pkg_name = ".".join(Path(init_rel).relative_to("src").parts[:-1])
        mod = importlib.import_module(pkg_name)
        for sym in mod.__all__:
            obj = getattr(mod, sym)
            if isinstance(obj, types.ModuleType):
                continue
            for qname, fn in _public_callables(pkg_name, sym, obj):
                try:
                    sig = inspect.signature(fn)
                except TypeError, ValueError:
                    continue
                issues.extend(_callable_convention_violations(qname, sig))
    issues.extend(_snapshot_convention_violations(_render_public_api_snapshot()))
    assert not issues, f"Public API convention violations: {issues}"


def _strip_markdown_code(text: str) -> str:
    """Remove fenced code blocks and inline code spans from Markdown text."""
    lines: list[str] = []
    fence: tuple[str, int] | None = None
    for line in text.splitlines():
        match = re.match(r"^\s*(`{3,}|~{3,})", line)
        if match:
            marker = match.group(1)
            if fence is None:
                fence = (marker[0], len(marker))
                continue
            if marker[0] == fence[0] and len(marker) >= fence[1]:
                fence = None
                continue
        if fence is None:
            lines.append(re.sub(r"`[^`]*`", "", line))
    return "\n".join(lines)


def _markdown_heading_slugs(text: str) -> set[str]:
    """Compute GitHub-compatible heading anchor slugs for a Markdown document."""
    counts: dict[str, int] = {}
    slugs: set[str] = set()
    fence: tuple[str, int] | None = None
    for line in text.splitlines():
        fence_match = re.match(r"^\s*(`{3,}|~{3,})", line)
        if fence_match:
            marker = fence_match.group(1)
            if fence is None:
                fence = (marker[0], len(marker))
            elif marker[0] == fence[0] and len(marker) >= fence[1]:
                fence = None
            continue
        if fence is not None:
            continue
        heading_match = re.match(r"^\s*#{1,6}\s+(.+?)\s*$", line)
        if not heading_match:
            continue
        raw = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", heading_match.group(1))
        raw = raw.replace("`", "").strip().lower()
        slug = re.sub(r"[^\w\- ]", "", raw).replace(" ", "-")
        seen = counts.get(slug, 0)
        counts[slug] = seen + 1
        slugs.add(slug if seen == 0 else f"{slug}-{seen}")
    return slugs


def _markdown_link_violations(
    md_path: Path,
    text: str,
    repo_root: Path,
    slug_cache: dict[Path, set[str]],
) -> list[str]:
    """Return broken relative file paths and missing Markdown heading anchors in ``md_path``."""
    issues: list[str] = []
    rel_src = md_path.resolve().relative_to(repo_root).as_posix()
    for match in re.finditer(r"!?\[[^\]]*\]\(([^)]+)\)", _strip_markdown_code(text)):
        target = match.group(1).strip().split()[0].strip("<>")
        if not target or re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", target):
            continue
        rel_path, _, anchor = target.partition("#")
        resolved = (md_path.parent / rel_path).resolve() if rel_path else md_path.resolve()
        if not resolved.is_relative_to(repo_root) or not resolved.exists():
            issues.append(f"{rel_src}: broken link {target!r}")
            continue
        if anchor and resolved.is_file() and resolved.suffix.lower() == ".md":
            if resolved not in slug_cache:
                slug_cache[resolved] = _markdown_heading_slugs(resolved.read_text(encoding="utf-8"))
            if anchor not in slug_cache[resolved]:
                issues.append(f"{rel_src}: missing anchor #{anchor} in {target!r}")
    return issues


def test_markdown_links_and_anchors(tmp_path: Path) -> None:
    """Verify every relative Markdown link and #anchor across repo docs resolves."""
    synth_root = tmp_path.resolve()
    target_doc = synth_root / "target.md"
    target_doc.write_text("# Foo\n\n## Foo\n", encoding="utf-8")
    sample_doc = synth_root / "sample.md"
    sample_text = (
        "[ok](target.md#foo-1) [ext](https://example.com/nope)\n"
        "```md\n[ignored](missing.md)\n```\n"
        "[bad file](missing.md) [bad anchor](target.md#nope)\n"
    )
    sample_doc.write_text(sample_text, encoding="utf-8")
    synth_issues = _markdown_link_violations(sample_doc, sample_text, synth_root, {})
    assert len(synth_issues) == 2

    repo_root = _REPO_ROOT.resolve()
    md_files = sorted(
        {
            *_REPO_ROOT.glob("*.md"),
            *(_REPO_ROOT / "docs").rglob("*.md"),
            *(_REPO_ROOT / ".github").rglob("*.md"),
        }
    )
    assert md_files, "Expected repo Markdown files to check"
    slug_cache: dict[Path, set[str]] = {}
    issues = [
        issue
        for md_path in md_files
        for issue in _markdown_link_violations(
            md_path, md_path.read_text(encoding="utf-8"), repo_root, slug_cache
        )
    ]
    assert not issues, f"Broken Markdown links or heading anchors: {issues}"


def test_no_internal_import_cycles() -> None:
    """Block all internal module import cycles across src/piper_kernels/."""
    cycles = sorted(tuple(sorted(c)) for c in _find_import_cycles(_build_src_module_graph()))
    assert not cycles, (
        "Internal import cycles are disallowed in src/piper_kernels/ "
        f"(break cycles via contracts.py or Layer 0 helpers): {cycles}"
    )


def test_no_host_readbacks_in_inference_modules() -> None:
    """Block .item()/.cpu()/.tolist()/.numpy() host readbacks outside constructor init helpers."""
    offenders: list[str] = []
    seen_constructor_helpers: set[tuple[str, str]] = set()
    for path in _iter_python_files(_SRC_ROOT):
        rel = path.relative_to(_SRC_ROOT)
        if rel.parts[0] == "weights" or rel.stem in ("reference", "_reference"):
            continue
        rel_posix = path.relative_to(_REPO_ROOT).as_posix()
        for lineno, attr, scope in _host_readback_calls_with_scope(_read_text(path), str(path)):
            key = (rel_posix, scope)
            if key in _CONSTRUCTOR_TENSOR_INIT_HELPERS:
                seen_constructor_helpers.add(key)
            else:
                offenders.append(f"{rel_posix}:{lineno} in {scope} (.{attr})")

    assert not offenders, (
        "Host readbacks (.item()/.cpu()/.tolist()/.numpy()) are disallowed on inference paths "
        f"(outside weights/, reference.py, and _CONSTRUCTOR_TENSOR_INIT_HELPERS): {offenders}"
    )
    _assert_exact_allowlist(
        seen_constructor_helpers,
        _CONSTRUCTOR_TENSOR_INIT_HELPERS,
        label="_CONSTRUCTOR_TENSOR_INIT_HELPERS",
        guidance="only constructor tensor-to-metadata normalizers may read host scalars",
    )


def test_no_host_file_level_ruff_noqa() -> None:
    """Ban file-level `# ruff: noqa` silences on non-JIT host Python modules."""
    host_noqa_files: list[str] = []
    for path in _iter_python_files(_SRC_ROOT):
        source = _read_text(path)
        if "# ruff: noqa" not in source:
            continue
        tree = _parse_source_ast(source, str(path))
        if not _has_jit_decorator(tree):
            host_noqa_files.append(path.relative_to(_REPO_ROOT).as_posix())

    assert not host_noqa_files, (
        "File-level `# ruff: noqa` is disallowed on non-JIT host modules "
        f"(use narrow per-line `# noqa` with a reason instead): {sorted(host_noqa_files)}"
    )


def _shared_arch_predicate_hits(source: str, filename: str = "<string>") -> list[tuple[int, str]]:
    """Return sorted ``(lineno, attr)`` hits for hardware-architecture predicates."""
    if not any(attr in source for attr in _SHARED_ARCH_PREDICATE_ATTRS):
        return []
    tree = _parse_source_ast(source, filename)
    hits: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in _SHARED_ARCH_PREDICATE_ATTRS:
            hits.append((node.lineno, node.attr))
    return sorted(hits)


def _vendor_door_bypass_targets(
    src_rel: Path,
    import_targets: AbstractSet[str],
    src_root: Path = _SRC_ROOT,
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
                and sub not in _ALLOWED_VENDOR_ENTRY_MODULES
                and ((vendor_dir / f"{sub}.py").is_file() or (vendor_dir / sub).is_dir())
            ):
                bypasses.add(".".join(parts[: idx + 2]))
            break
    return bypasses


def _triton_imports_in_source(source: str, filename: str = "<string>") -> list[tuple[int, str]]:
    """Return sorted ``(lineno, module)`` imports referencing the ``triton`` package."""
    if "triton" not in source:
        return []
    tree = _parse_source_ast(source, filename)
    hits: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "triton" or alias.name.startswith("triton."):
                    hits.append((node.lineno, alias.name))
        elif (
            isinstance(node, ast.ImportFrom)
            and node.level == 0
            and node.module
            and (node.module == "triton" or node.module.startswith("triton."))
        ):
            hits.append((node.lineno, node.module))
    return sorted(hits)


def test_no_arch_predicates_outside_vendor_folders() -> None:
    """Keep hardware-architecture predicates strictly inside _nvidia/, _amd/, and L0 _triton/."""
    offenders: dict[str, list[tuple[int, str]]] = {}
    for path in _iter_python_files(_SRC_ROOT):
        rel = path.relative_to(_SRC_ROOT)
        if rel.parts[0] == "_triton" or any(part in ("_nvidia", "_amd") for part in rel.parts):
            continue
        hits = _shared_arch_predicate_hits(_read_text(path), str(path))
        if hits:
            offenders[path.relative_to(_REPO_ROOT).as_posix()] = hits

    assert not offenders, (
        "Hardware-architecture predicates are disallowed outside _nvidia/, _amd/, and L0 "
        f"_triton/ (move arch/feature checks into vendor tuning — see docs/dev/accelerators.md): "
        f"{offenders}"
    )


def test_no_vendor_door_bypasses() -> None:
    """Require shared code to enter _nvidia/ and _amd/ through backend.py or tuning.py seams."""
    offenders: dict[str, list[str]] = {}
    for path in _iter_python_files(_SRC_ROOT):
        rel = path.relative_to(_SRC_ROOT)
        if rel.parts[0] == "_triton":
            continue
        bypasses = _vendor_door_bypass_targets(rel, _resolve_src_import_targets(path))
        if bypasses:
            offenders[path.relative_to(_REPO_ROOT).as_posix()] = sorted(bypasses)

    assert not offenders, (
        "Shared code must enter _nvidia/ and _amd/ through backend.py, __init__.py, or "
        f"tuning.py only (see docs/dev/accelerators.md): {offenders}"
    )


def test_tuning_modules_are_triton_free() -> None:
    """Keep all tuning.py and _tuning.py modules importable without Triton."""
    violations: list[tuple[str, int, str]] = []
    for path in _iter_python_files(_SRC_ROOT):
        rel = path.relative_to(_SRC_ROOT)
        is_tuning = rel.stem in ("tuning", "_tuning") or any(
            part in ("tuning", "_tuning") for part in rel.parts[:-1]
        )
        if not is_tuning:
            continue
        for lineno, mod in _triton_imports_in_source(_read_text(path), str(path)):
            violations.append((rel.as_posix(), lineno, mod))

    assert not violations, (
        "Tuning modules must stay Triton-free for fast CPU testing "
        f"(see docs/dev/accelerators.md): {violations}"
    )


_NON_DATA_CONTRACT_CLASS_SUFFIXES = ("Plan", "Inputs", "Operands", "Backend", "Candidate")
_TYPE_IGNORE_COMMENT_RE = re.compile(r"#\s*(?:pyright\s*:|type\s*:\s*ignore)")

# Closed-world registry of all 16 tuned 4-role features (relative to src/piper_kernels/).
_FOUR_ROLE_FEATURES: frozenset[str] = frozenset(
    {
        "attention/_piper",
        "attention/_projected/convrot/int8_piper",
        "attention/_projected/convrot/int8_sparse_piper",
        "attention/_qkv_prepare",
        "attention/_sparse_indexer",
        "attention/_sparse_piper",
        "attention/_trellis_kv",
        "cache/_slot_cache",
        "ops/_conv3d/convrot/int8",
        "ops/_hyper_connections",
        "ops/_linear/convrot/int8",
        "ops/_linear/convrot/trellis",
        "ops/_moe",
        "ops/_moe_router",
        "ops/_recurrent",
        "ops/_sampling",
    }
)
_FOUR_ROLE_COMMON_PRIVATE_FILES: frozenset[str] = frozenset(
    {"_compile.py", "_launch.py", "_planning.py", "_tuning.py"}
)
_FOUR_ROLE_EXTRA_PRIVATE_FILES: dict[str, frozenset[str]] = {
    "attention/_sparse_indexer": frozenset({"_cache.py"}),
    "attention/_sparse_piper": frozenset(
        {"_budget.py", "_coarse.py", "_prepared.py", "_routing.py"}
    ),
    "attention/_trellis_kv": frozenset({"_overlap.py", "_pool.py"}),
    "ops/_hyper_connections": frozenset({"_hc_int8_dispatch.py"}),
    "ops/_linear/convrot/trellis": frozenset({"_splitk_reduce.py"}),
}

# Closed-world registry of all 5 tuning-free 3-role features / format routers:
# feature_rel -> (allowed_subdirs, extra_private_files).
_THREE_ROLE_FEATURES: dict[str, tuple[frozenset[str], frozenset[str]]] = {
    "collectives/_collectives": (frozenset(), frozenset()),
    "ops/_ffn": (frozenset(), frozenset()),
    "ops/_conv3d": (frozenset({"convrot"}), frozenset()),
    "ops/_linear": (frozenset({"convrot"}), frozenset({"_splitk.py", "_storage.py"})),
    "attention/_projected": (frozenset({"convrot"}), frozenset({"_pipeline.py"})),
}
_THREE_ROLE_REQUIRED_FILES: frozenset[str] = frozenset(
    {"__init__.py", "ops.py", "validation.py", "dispatch.py"}
)
_THREE_ROLE_OPTIONAL_PUBLIC_FILES: frozenset[str] = frozenset({"kernels.py", "reference.py"})

# Closed-world registry of all remaining non-feature directories under src/piper_kernels/:
# rel_dir -> (archetype, allowed_subdirs, allowed_files).
_NON_FEATURE_PACKAGE_LAYOUTS: dict[str, tuple[str, frozenset[str], frozenset[str]]] = {
    ".": (
        "root",
        frozenset(
            {
                "_input_activations",
                "_residual",
                "_rms_norm",
                "_stochastic_quantization",
                "_triton",
                "attention",
                "cache",
                "collectives",
                "ops",
                "weights",
            }
        ),
        frozenset(
            {"__init__.py", "_source_hash.py", "_tuning_io.py", "_validation.py", "py.typed"}
        ),
    ),
    "attention": (
        "domain_root",
        frozenset(
            {
                "_kernels",
                "_piper",
                "_projected",
                "_qkv_prepare",
                "_sparse_indexer",
                "_sparse_piper",
                "_trellis_kv",
            }
        ),
        frozenset({"__init__.py", "_validation.py"}),
    ),
    "cache": ("domain_root", frozenset({"_slot_cache"}), frozenset({"__init__.py", "_cache.py"})),
    "collectives": ("domain_root", frozenset({"_collectives"}), frozenset({"__init__.py"})),
    "ops": (
        "domain_root",
        frozenset(
            {
                "_conv3d",
                "_ffn",
                "_hyper_connections",
                "_linear",
                "_moe",
                "_moe_router",
                "_recurrent",
                "_sampling",
            }
        ),
        frozenset({"__init__.py"}),
    ),
    "weights": (
        "domain_root",
        frozenset({"_convrot", "trellis"}),
        frozenset(
            {
                "__init__.py",
                "_dispatch.py",
                "_matmul.py",
                "_metadata.py",
                "_sharding.py",
                "_update.py",
                "_views.py",
            }
        ),
    ),
    "ops/_conv3d/convrot": ("format_namespace", frozenset({"int8"}), frozenset({"__init__.py"})),
    "ops/_linear/convrot": (
        "format_namespace",
        frozenset({"int8", "trellis"}),
        frozenset({"__init__.py"}),
    ),
    "_input_activations": (
        "l0_toolbox",
        frozenset(),
        frozenset({"__init__.py", "gluon.py", "triton.py"}),
    ),
    "_residual": (
        "l0_toolbox",
        frozenset(),
        frozenset({"__init__.py", "dispatch.py", "kernels.py", "validation.py"}),
    ),
    "_rms_norm": (
        "l0_toolbox",
        frozenset(),
        frozenset({"__init__.py", "dispatch.py", "kernels.py", "reference.py", "validation.py"}),
    ),
    "_stochastic_quantization": (
        "l0_toolbox",
        frozenset(),
        frozenset({"__init__.py", "triton.py"}),
    ),
    "_triton": (
        "l0_toolbox",
        frozenset({"_amd", "_nvidia"}),
        frozenset(
            {
                "__init__.py",
                "amd_compiler_workarounds.py",
                "collectives.py",
                "compiler.py",
                "grid.py",
                "mixed_int8.py",
                "primitives.py",
                "runtime.py",
                "targets.py",
                "warp32.py",
            }
        ),
    ),
    "_triton/_amd": (
        "l0_vendor_toolbox",
        frozenset(),
        frozenset({"__init__.py", "gluon_wave32.py", "grid.py", "warp32.py"}),
    ),
    "_triton/_nvidia": (
        "l0_vendor_toolbox",
        frozenset(),
        frozenset({"__init__.py", "gluon_int8.py", "mixed_int8.py", "tma.py", "warp32.py"}),
    ),
    "attention/_kernels": (
        "shared_toolbox",
        frozenset({"piper", "qk_quantization", "sparse_piper"}),
        frozenset({"__init__.py", "_grid.py"}),
    ),
    "attention/_kernels/piper": (
        "shared_toolbox",
        frozenset({"_amd", "_nvidia"}),
        frozenset({"__init__.py", "gluon.py", "triton.py"}),
    ),
    "attention/_kernels/piper/_amd": (
        "shared_vendor_toolbox",
        frozenset(),
        frozenset({"__init__.py", "_wmma.py", "fragments.py", "quantization.py"}),
    ),
    "attention/_kernels/piper/_nvidia": (
        "shared_vendor_toolbox",
        frozenset(),
        frozenset({"__init__.py", "fragments.py"}),
    ),
    "attention/_kernels/qk_quantization": (
        "format_namespace",
        frozenset({"int8"}),
        frozenset({"__init__.py"}),
    ),
    "attention/_kernels/qk_quantization/int8": (
        "format_namespace",
        frozenset({"sage"}),
        frozenset({"__init__.py"}),
    ),
    "attention/_kernels/qk_quantization/int8/sage": (
        "shared_toolbox",
        frozenset(),
        frozenset({"__init__.py", "_rotation.py", "reference.py", "triton.py"}),
    ),
    "attention/_kernels/sparse_piper": (
        "shared_toolbox",
        frozenset(),
        frozenset({"__init__.py", "gluon.py", "layout.py", "triton.py"}),
    ),
    "attention/_projected/convrot": (
        "shared_toolbox",
        frozenset({"_amd", "_nvidia", "int8_piper", "int8_sparse_piper"}),
        frozenset(
            {
                "README.md",
                "__init__.py",
                "_launch.py",
                "_output.py",
                "_reference.py",
                "_tiles.py",
                "_validation.py",
            }
        ),
    ),
    "attention/_projected/convrot/_amd": (
        "shared_vendor_toolbox",
        frozenset(),
        frozenset({"__init__.py", "_fragments.py", "_gluon_host.py", "_isa.py"}),
    ),
    "attention/_projected/convrot/_nvidia": (
        "shared_vendor_toolbox",
        frozenset(),
        frozenset({"__init__.py", "_fragments.py", "_gluon_host.py", "_isa.py"}),
    ),
    "weights/_convrot": (
        "weight_format",
        frozenset({"int8", "trellis"}),
        frozenset({"__init__.py", "_prepare.py", "_quantization.py", "_rotation.py", "triton.py"}),
    ),
    "weights/_convrot/int8": (
        "weight_format",
        frozenset({"_nvidia"}),
        frozenset(
            {
                "__init__.py",
                "_packing.py",
                "_quantization.py",
                "_update.py",
                "_update_reference.py",
                "tensor.py",
                "triton.py",
            }
        ),
    ),
    "weights/_convrot/int8/_nvidia": (
        "weight_vendor_toolbox",
        frozenset(),
        frozenset({"__init__.py"}),
    ),
    "weights/_convrot/trellis": (
        "weight_format",
        frozenset(),
        frozenset({"__init__.py", "_structural.py", "tensor.py", "validation.py"}),
    ),
    "weights/trellis": (
        "weight_format",
        frozenset({"_amd", "_nvidia"}),
        frozenset(
            {
                "README.md",
                "__init__.py",
                "_encode.py",
                "_encoder.py",
                "_hessian.py",
                "_layout.py",
                "_reference.py",
                "_triton.py",
            }
        ),
    ),
    "weights/trellis/_amd": (
        "weight_vendor_toolbox",
        frozenset(),
        frozenset({"__init__.py", "b64.py", "gemv_int8.py", "gluon_w8a8.py", "isa.py"}),
    ),
    "weights/trellis/_nvidia": (
        "weight_vendor_toolbox",
        frozenset(),
        frozenset({"__init__.py", "gemv_w8a8.py", "gluon_forward.py", "gluon_w8a8.py", "isa.py"}),
    ),
}


@functools.lru_cache(maxsize=1)
def _known_src_modules() -> frozenset[str]:
    return frozenset(_build_src_module_graph())


@functools.lru_cache(maxsize=1)
def _l0_pure_jit_modules() -> frozenset[str]:
    mods: set[str] = set()
    for path in _iter_python_files(_SRC_ROOT):
        rel = path.relative_to(_SRC_ROOT)
        if rel.parts[0].removesuffix(".py") not in _L0_SHARED_MODULES:
            continue
        if not _has_jit_decorator(_parse_file_ast(path)):
            continue
        parts = rel.parts[:-1] if rel.name == "__init__.py" else (*rel.parts[:-1], rel.stem)
        mods.add(".".join(("piper_kernels", *parts)))
    return frozenset(mods)


def _is_type_checking_guard(node: ast.If) -> bool:
    test = node.test
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
        isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
    )


def _has_top_level_assignment(tree: ast.Module, name: str) -> bool:
    return any(
        (
            isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == name for t in n.targets)
        )
        or (isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name) and n.target.id == name)
        for n in tree.body
    )


def _device_context_lines(tree: ast.Module) -> list[int]:
    """Return sorted line numbers referencing ``device_context`` in ``tree``."""
    return sorted(
        node.lineno
        for node in ast.walk(tree)
        if (isinstance(node, ast.Name) and node.id == "device_context")
        or (isinstance(node, ast.Attribute) and node.attr == "device_context")
    )


def _normalize_role_import_targets(
    import_targets: AbstractSet[str],
    known_mods: AbstractSet[str],
) -> list[tuple[str, str | None, str]]:
    """Resolve raw ``piper_kernels.*`` import targets into ``(module, symbol_or_none, raw)``."""
    module_targets = {t for t in import_targets if t in known_mods}
    resolved: list[tuple[str, str | None, str]] = []
    for target in sorted(import_targets):
        if not (target == "piper_kernels" or target.startswith("piper_kernels.")):
            continue
        if target in known_mods:
            prefix = target + "."
            has_child_module = any(
                child.startswith(prefix) and "." not in child[len(prefix) :]
                for child in module_targets
            )
            has_direct_symbol = any(
                other.startswith(prefix)
                and "." not in other[len(prefix) :]
                and other not in known_mods
                for other in import_targets
            )
            if has_child_module and not has_direct_symbol:
                continue
            resolved.append((target, None, target))
            continue
        parent, _, leaf = target.rpartition(".")
        if parent in known_mods or parent.endswith(".contracts"):
            resolved.append((parent, leaf, target))
        else:
            resolved.append((target, None, target))
    return resolved


def _matches_module_or_child(sub: str, roots: tuple[str, ...]) -> bool:
    return any(sub == root or sub.startswith(root + ".") for root in roots)


def _is_allowed_own_tuning_import(sub: str, sym: str | None, vendor: str | None) -> bool:
    if sub == "_tuning":
        return vendor is not None
    if vendor is not None and _matches_module_or_child(sub, (f"{vendor}.tuning",)):
        return True
    return sub == "contracts" and (
        sym is None or not sym.endswith(_NON_DATA_CONTRACT_CLASS_SUFFIXES)
    )


def _is_allowed_own_launch_import(sub: str, vendor: str | None, extra_priv: frozenset[str]) -> bool:
    if sub in ("contracts", "_launch", "validation") or _matches_module_or_child(sub, ("kernels",)):
        return True
    if sub in ("_prepared", "_splitk_reduce") and sub in extra_priv:
        return True
    return vendor is not None and _matches_module_or_child(
        sub, (f"{vendor}.launch", f"{vendor}.kernels")
    )


def _is_allowed_own_kernel_import(role: str, sub: str, sym: str | None, vendor: str | None) -> bool:
    if role == "vendor_kernels" and vendor is None:
        return False
    kernel_roots = ("kernels", f"{vendor}.kernels") if role == "vendor_kernels" else ("kernels",)
    if _matches_module_or_child(sub, kernel_roots):
        return True
    return sub == "contracts" and (sym is None or sym.isupper())


def _is_allowed_own_role_import(
    role: str,
    *,
    sub: str,
    sym: str | None,
    vendor: str | None,
    extra_priv: frozenset[str],
    is_three_role: bool,
    is_l0: bool,
) -> bool:
    if role == "tuning":
        allowed = _is_allowed_own_tuning_import(sub, sym, vendor)
    elif role == "planning":
        allowed = sub in ("_tuning", "contracts")
    elif role == "backend":
        allowed = vendor is not None and (
            sub in ("contracts", "_tuning", "_planning", "_launch")
            or _matches_module_or_child(
                sub, (f"{vendor}.tuning", f"{vendor}.launch", f"{vendor}.kernels")
            )
        )
    elif role == "launch":
        allowed = _is_allowed_own_launch_import(sub, vendor, extra_priv)
    elif role in ("shared_kernels", "vendor_kernels"):
        allowed = _is_allowed_own_kernel_import(role, sub, sym, vendor)
    elif role == "validation":
        allowed = not is_l0 and (
            sub == "contracts"
            or sub in extra_priv
            or (is_three_role and sub.endswith(".contracts"))
        )
    else:
        allowed = role == "ops" and (
            sub in ("validation", "contracts", "dispatch", "reference") or sub in extra_priv
        )
    return allowed


_PARENT_CONVROT_SHARED_ALLOWED: dict[str, frozenset[str]] = {
    "contracts": frozenset({"_launch"}),
    "launch": frozenset({"_launch", "_tiles"}),
    "shared_kernels": frozenset({"_tiles"}),
    "vendor_kernels": frozenset({"_tiles"}),
    "validation": frozenset({"_validation", "_output"}),
    "ops": frozenset({"_validation"}),
}
_PARENT_CONVROT_VENDOR_ALLOWED: dict[str, tuple[str, ...]] = {
    "tuning": ("_isa",),
    "backend": ("_isa", "_gluon_host"),
    "launch": ("_isa", "_gluon_host"),
    "vendor_kernels": ("_fragments",),
}


def _is_allowed_parent_convrot_import(role: str, *, psub: str, vendor: str | None) -> bool:
    if psub in _PARENT_CONVROT_SHARED_ALLOWED.get(role, frozenset()):
        return True
    if role == "backend" and vendor is not None and psub in ("_launch", "_tiles"):
        return True
    if vendor is None:
        return False
    return psub in {f"{vendor}.{m}" for m in _PARENT_CONVROT_VENDOR_ALLOWED.get(role, ())}


_CONTRACTS_EXTERNAL_ALLOWED = frozenset(
    {
        "piper_kernels._triton.targets",
        "piper_kernels._input_activations",
        "piper_kernels._residual",
        "piper_kernels._rms_norm",
        "piper_kernels._validation",
        "piper_kernels.weights.trellis._layout",
        "piper_kernels.attention._kernels.sparse_piper.layout",
    }
)
_BACKEND_EXTERNAL_ALLOWED = frozenset(
    {
        "piper_kernels._triton.targets",
        "piper_kernels._triton.runtime",
        "piper_kernels._triton.amd_compiler_workarounds",
        "piper_kernels.weights.trellis._layout",
        "piper_kernels.weights._convrot.int8._packing",
        "piper_kernels.attention._kernels.sparse_piper.layout",
        "piper_kernels.attention._kernels.qk_quantization.int8.sage.reference",
    }
)
_LAUNCH_EXTERNAL_PREFIXES = (
    "piper_kernels._triton",
    "piper_kernels._input_activations",
    "piper_kernels._residual",
    "piper_kernels._rms_norm",
    "piper_kernels._validation",
    "piper_kernels.attention._kernels",
    "piper_kernels.weights._convrot",
    "piper_kernels.weights.trellis",
)
_KERNEL_WEIGHT_EXTERNAL_ALLOWED = frozenset(
    {
        "piper_kernels.weights._convrot",
        "piper_kernels.weights._convrot.triton",
        "piper_kernels.weights._convrot.int8",
        "piper_kernels.weights._convrot.int8.triton",
        "piper_kernels.weights.trellis._triton",
    }
)
_OPS_VAL_L0_ALLOWED = frozenset(
    {
        "piper_kernels._validation",
        "piper_kernels._triton.targets",
        "piper_kernels._input_activations",
        "piper_kernels._residual",
        "piper_kernels._rms_norm",
        "piper_kernels._rms_norm.reference",
    }
)
_OPS_VAL_DOMAIN_ALLOWED = frozenset(
    {
        "piper_kernels.attention._validation",
        "piper_kernels.attention._kernels.sparse_piper.layout",
        "piper_kernels.attention._kernels.qk_quantization.int8.sage.reference",
        "piper_kernels.collectives",
        "piper_kernels.weights._dispatch",
        "piper_kernels.weights.trellis._layout",
    }
)


def _has_forbidden_vendor_segment(mod: str, vendor: str | None) -> bool:
    if vendor is None:
        return "._nvidia" in mod or "._amd" in mod
    other_vendor = "_amd" if vendor == "_nvidia" else "_nvidia"
    return f".{other_vendor}" in mod


def _is_allowed_external_kernel_import(
    role: str,
    *,
    mod: str,
    vendor: str | None,
    is_composite_dep: bool,
    l0_pure_jit_modules: AbstractSet[str],
) -> bool:
    if (role == "vendor_kernels" and vendor is None) or _has_forbidden_vendor_segment(
        mod, None if role == "shared_kernels" else vendor
    ):
        return False
    return (
        mod in l0_pure_jit_modules
        or (
            _matches_module_or_child(mod, ("piper_kernels.attention._kernels",))
            and not mod.endswith((".reference", "._grid"))
        )
        or mod in _KERNEL_WEIGHT_EXTERNAL_ALLOWED
        or (role == "vendor_kernels" and mod.startswith(f"piper_kernels.weights.trellis.{vendor}"))
        or (is_composite_dep and ".kernels" in mod)
    )


def _is_allowed_external_ops_val_import(
    role: str,
    *,
    mod: str,
    is_l0: bool,
    is_parent_feature: bool,
    is_composite_dep: bool,
    dst_top_feature: str | None,
) -> bool:
    if _has_forbidden_vendor_segment(mod, None):
        return False
    if is_l0:
        return mod in ("piper_kernels._validation", "piper_kernels._triton.targets")
    if (
        mod in _OPS_VAL_L0_ALLOWED
        or mod in _OPS_VAL_DOMAIN_ALLOWED
        or mod.startswith("piper_kernels.weights._convrot")
        or (role == "ops" and mod in ("piper_kernels._triton.grid", "piper_kernels.cache._cache"))
    ):
        return True
    if is_parent_feature:
        return mod.endswith((".validation", ".contracts", "._splitk"))
    if not is_composite_dep:
        return False
    projected_convrot = "piper_kernels.attention._projected.convrot"
    return (
        mod == dst_top_feature
        or mod.endswith((".validation", ".contracts", "._splitk"))
        or (role == "ops" and mod.endswith((".ops", "._budget")))
        or (role == "validation" and mod.startswith(projected_convrot))
    )


def _is_allowed_external_role_import(
    role: str,
    *,
    mod: str,
    vendor: str | None,
    is_l0: bool,
    is_parent_feature: bool,
    is_composite_dep: bool,
    dst_top_feature: str | None,
    l0_pure_jit_modules: AbstractSet[str],
) -> bool:
    if role == "tuning":
        allowed = mod in ("piper_kernels._tuning_io", "piper_kernels._triton.targets")
    elif role in ("contracts", "planning"):
        allowed = mod in _CONTRACTS_EXTERNAL_ALLOWED or (
            (is_parent_feature or is_composite_dep)
            and mod.endswith(("._splitk", "._budget", ".contracts"))
        )
    elif role == "backend":
        allowed = (
            vendor is not None
            and not _has_forbidden_vendor_segment(mod, vendor)
            and (
                mod in _BACKEND_EXTERNAL_ALLOWED
                or mod == f"piper_kernels._triton.{vendor}.grid"
                or ((is_parent_feature or is_composite_dep) and mod.endswith("._splitk"))
            )
        )
    elif role == "launch":
        allowed = not _has_forbidden_vendor_segment(mod, vendor) and (
            _matches_module_or_child(mod, _LAUNCH_EXTERNAL_PREFIXES)
            or (
                (is_parent_feature or is_composite_dep)
                and (
                    mod == dst_top_feature or mod.endswith((".contracts", ".dispatch", "._splitk"))
                )
            )
        )
    elif role in ("shared_kernels", "vendor_kernels"):
        allowed = _is_allowed_external_kernel_import(
            role,
            mod=mod,
            vendor=vendor,
            is_composite_dep=is_composite_dep,
            l0_pure_jit_modules=l0_pure_jit_modules,
        )
    elif role in ("validation", "ops"):
        allowed = _is_allowed_external_ops_val_import(
            role,
            mod=mod,
            is_l0=is_l0,
            is_parent_feature=is_parent_feature,
            is_composite_dep=is_composite_dep,
            dst_top_feature=dst_top_feature,
        )
    else:
        allowed = False
    return allowed


def _role_import_violations(
    role: str,
    import_targets: AbstractSet[str],
    *,
    feature_rel: str,
    vendor: str | None = None,
    known_mods: AbstractSet[str] | None = None,
) -> list[str]:
    """Enforce the positive per-role import matrix for ``piper_kernels.*`` imports."""
    known = _known_src_modules() if known_mods is None else known_mods
    l0_jit = _l0_pure_jit_modules()
    feature_mod = "piper_kernels." + feature_rel.replace("/", ".")
    is_l0 = feature_rel in _L0_SHARED_MODULES
    is_three_role = feature_rel in _THREE_ROLE_FEATURES
    src_top_feature = _feature_owner(tuple(feature_rel.split("/")))
    parent_toolbox = (
        "piper_kernels.attention._projected.convrot"
        if feature_rel.startswith("attention/_projected/convrot/int8_")
        else None
    )
    extra_priv_files = _FOUR_ROLE_EXTRA_PRIVATE_FILES.get(feature_rel, frozenset()) | (
        _THREE_ROLE_FEATURES[feature_rel][1] if is_three_role else frozenset()
    )
    extra_priv = frozenset(name.removesuffix(".py") for name in extra_priv_files)

    issues: list[str] = []
    for mod, sym, raw in _normalize_role_import_targets(import_targets, known):
        if mod == feature_mod:
            allowed = False
        elif mod.startswith(feature_mod + "."):
            allowed = _is_allowed_own_role_import(
                role,
                sub=mod[len(feature_mod) + 1 :],
                sym=sym,
                vendor=vendor,
                extra_priv=extra_priv,
                is_three_role=is_three_role,
                is_l0=is_l0,
            )
        elif parent_toolbox and (mod == parent_toolbox or mod.startswith(parent_toolbox + ".")):
            psub = "" if mod == parent_toolbox else mod[len(parent_toolbox) + 1 :]
            allowed = _is_allowed_parent_convrot_import(role, psub=psub, vendor=vendor)
        else:
            dst_top_feature = _private_feature_target(tuple(mod.split(".")[1:]))
            is_parent_feature = src_top_feature is not None and dst_top_feature == src_top_feature
            is_composite_dep = (
                src_top_feature is not None
                and dst_top_feature is not None
                and (src_top_feature, dst_top_feature) in _ALLOWED_COMPOSITE_FEATURE_EDGES
            )
            allowed = _is_allowed_external_role_import(
                role,
                mod=mod,
                vendor=vendor,
                is_l0=is_l0,
                is_parent_feature=is_parent_feature,
                is_composite_dep=is_composite_dep,
                dst_top_feature=dst_top_feature,
                l0_pure_jit_modules=l0_jit,
            )
        if not allowed:
            issues.append(f"disallowed {role} import ({raw})")
    return issues


def _tuning_purity_violations(
    source: str,
    rel: Path,
    import_targets: AbstractSet[str],
    *,
    feature_rel: str | None = None,
    vendor: str | None = None,
) -> list[str]:
    """Return purity violations for a tuning.py / _tuning.py module."""
    tree = _parse_source_ast(source, rel.as_posix())
    issues: list[str] = [
        f"L{lineno}: forbidden torch import" for lineno in _all_torch_imports(tree)
    ]
    issues.extend(
        f"L{lineno}: forbidden triton import ({mod})"
        for lineno, mod in _triton_imports_in_source(source, rel.as_posix())
    )
    if feature_rel is None:
        parts = rel.parts
        vendor_idx = next((i for i, p in enumerate(parts) if p in ("_nvidia", "_amd")), None)
        if vendor_idx is not None:
            feature_rel = "/".join(parts[:vendor_idx])
            vendor = parts[vendor_idx]
        else:
            feature_rel = "/".join(parts[:-1])
    issues.extend(
        _role_import_violations(
            "tuning",
            import_targets,
            feature_rel=feature_rel,
            vendor=vendor,
        )
    )
    return issues


def _runtime_imports_matching(tree: ast.Module, root_pkg: str) -> list[int]:
    """Return line numbers of ``root_pkg`` imports outside ``if TYPE_CHECKING:`` guards."""
    prefix = f"{root_pkg}."
    lines: list[int] = []

    def _visit(stmts: list[ast.stmt]) -> None:
        for stmt in stmts:
            if isinstance(stmt, ast.If) and _is_type_checking_guard(stmt):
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
                for child_field in ("body", "orelse", "finalbody"):
                    child = getattr(stmt, child_field, None)
                    if isinstance(child, list) and child and isinstance(child[0], ast.stmt):
                        _visit(child)
                for handler in getattr(stmt, "handlers", ()):
                    _visit(handler.body)
                for case in getattr(stmt, "cases", ()):
                    _visit(case.body)

    _visit(tree.body)
    return lines


def _runtime_torch_imports(tree: ast.Module) -> list[int]:
    """Return line numbers of ``torch`` imports outside ``if TYPE_CHECKING:`` guards."""
    return _runtime_imports_matching(tree, "torch")


def _runtime_triton_imports(tree: ast.Module) -> list[int]:
    """Return line numbers of ``triton`` imports outside ``if TYPE_CHECKING:`` guards."""
    return _runtime_imports_matching(tree, "triton")


def _contracts_or_planning_purity_violations(
    source: str,
    *,
    role: str,
    feature_rel: str,
    import_targets: AbstractSet[str],
    filename: str = "<string>",
) -> list[str]:
    """Keep 4-role ``contracts.py`` and ``_planning.py`` runtime torch/Triton-free and pure."""
    tree = _parse_source_ast(source, filename)
    issues = [
        f"L{lineno}: runtime torch import (guard under TYPE_CHECKING)"
        for lineno in _runtime_torch_imports(tree)
    ]
    issues.extend(
        f"L{lineno}: runtime triton import (guard under TYPE_CHECKING)"
        for lineno in _runtime_triton_imports(tree)
    )
    if _has_jit_decorator(tree):
        issues.append("contains @jit/@autotune kernel decorator (move GPU code into kernels/)")
    issues.extend(
        f"L{lineno}: references device_context (move launches into dispatch.py or launch.py)"
        for lineno in _device_context_lines(tree)
    )
    issues.extend(
        f"L{lineno}: hardware arch predicate {attr!r} belongs in tuning/"
        for lineno, attr in _shared_arch_predicate_hits(source, filename)
    )
    issues.extend(_role_import_violations(role, import_targets, feature_rel=feature_rel))
    return issues


def _has_type_ignore_comment(source: str) -> bool:
    return any(
        tok.type == tokenize.COMMENT and _TYPE_IGNORE_COMMENT_RE.search(tok.string)
        for tok in tokenize.generate_tokens(io.StringIO(source).readline)
    )


def _vendor_backend_purity_violations(
    source: str,
    filename: str = "<string>",
    *,
    feature_rel: str | None = None,
    vendor: str | None = None,
    import_targets: AbstractSet[str] = frozenset(),
) -> list[str]:
    """Return 3-pillar purity violations for a vendor ``backend.py`` module."""
    tree = _parse_source_ast(source, filename)
    issues: list[str] = []
    if _has_jit_decorator(tree):
        issues.append("contains @jit/@autotune kernel decorator (move kernels into kernels/)")
    if _has_type_ignore_comment(source):
        issues.append(
            "contains # pyright:/# type: ignore directive (move dynamic launches into launch.py)"
        )
    for lineno in _runtime_torch_imports(tree):
        issues.append(f"L{lineno}: runtime torch import (guard under TYPE_CHECKING)")
    for lineno in _runtime_triton_imports(tree):
        issues.append(f"L{lineno}: runtime triton import (guard under TYPE_CHECKING)")
    for lineno in _device_context_lines(tree):
        issues.append(f"L{lineno}: references device_context (move launches into launch.py)")
    for lineno, attr in _shared_arch_predicate_hits(source, filename):
        issues.append(f"L{lineno}: hardware arch predicate {attr!r} belongs in tuning/")
    if not _has_top_level_assignment(tree, "BACKEND"):
        issues.append("missing top-level BACKEND singleton")
    has_factory = any(
        isinstance(n, ast.FunctionDef) and n.name == "make_backend" for n in tree.body
    )
    if not has_factory:
        issues.append("missing top-level make_backend(arch=None) factory")
    if feature_rel is not None and vendor is not None:
        issues.extend(
            _role_import_violations(
                "backend", import_targets, feature_rel=feature_rel, vendor=vendor
            )
        )
    return issues


def test_tuning_modules_are_pure_data() -> None:
    """Enforce zero-crossing tuning.py purity (no torch, triton, or disallowed imports)."""
    violations: dict[str, list[str]] = {}
    for path in _iter_python_files(_SRC_ROOT):
        rel = path.relative_to(_SRC_ROOT)
        is_modern_tuning = rel.stem in ("tuning", "_tuning") or any(
            part in ("tuning", "_tuning") for part in rel.parts[:-1]
        )
        if not is_modern_tuning:
            continue
        issues = _tuning_purity_violations(
            _read_text(path),
            rel,
            _resolve_src_import_targets(path),
        )
        if issues:
            violations[rel.as_posix()] = issues

    assert not violations, (
        "Tuning modules must stay Triton/torch-free and obey the positive tuning import allowlist "
        f"(see docs/dev/accelerators.md): {violations}"
    )


def test_vendor_backends_are_pure_planners() -> None:
    """Keep vendor backend.py modules pure 1-shot planners bridging tuning/ to kernels/."""
    violations: dict[str, list[str]] = {}
    for feature_rel in sorted(_FOUR_ROLE_FEATURES):
        for vendor in ("_amd", "_nvidia"):
            path = _SRC_ROOT / feature_rel / vendor / "backend.py"
            if not path.is_file():
                continue
            rel = path.relative_to(_SRC_ROOT)
            issues = _vendor_backend_purity_violations(
                _read_text(path),
                rel.as_posix(),
                feature_rel=feature_rel,
                vendor=vendor,
                import_targets=_resolve_src_import_targets(path),
            )
            if issues:
                violations[rel.as_posix()] = issues

    assert not violations, (
        "Vendor backend.py modules must remain pure planners (zero JIT kernels, zero "
        "device_context/runtime torch/triton, zero # pyright ignores, zero arch predicates, "
        "positive backend imports, exporting BACKEND + make_backend — see "
        f"docs/dev/accelerators.md): {violations}"
    )


def test_kernel_packages_do_not_import_tuning() -> None:
    """Keep pure GPU kernel packages free of tuning imports (only backend bridges them)."""
    violations: list[tuple[str, str]] = []
    for path in _iter_python_files(_SRC_ROOT):
        rel = path.relative_to(_SRC_ROOT)
        if "kernels" not in rel.parts[:-1]:
            continue
        for target in _resolve_src_import_targets(path):
            parts = target.split(".")
            if any(part in ("tuning", "_tuning") for part in parts):
                violations.append((rel.as_posix(), target))

    assert not violations, (
        "Pure GPU kernel packages under kernels/ must not import tuning modules; "
        f"bridge tuning -> kernels in backend.py instead: {violations}"
    )


_NOQA_ARG_LIMIT_RE = re.compile(r"\bnoqa\b.*\bPLR091[37]\b")


def _launcher_purity_violations(
    source: str,
    import_targets: AbstractSet[str],
    *,
    feature_rel: str,
    vendor: str | None = None,
    filename: str = "<string>",
) -> list[str]:
    """Return purity violations for a vendor ``launch.py`` or shared ``_launch.py`` module."""
    tree = _parse_source_ast(source, filename)
    issues: list[str] = []
    if _has_jit_decorator(tree):
        issues.append("contains @jit/@autotune kernel decorator (move GPU code into kernels/)")
    issues.extend(
        _role_import_violations("launch", import_targets, feature_rel=feature_rel, vendor=vendor)
    )
    for lineno, attr in _shared_arch_predicate_hits(source, filename):
        issues.append(f"L{lineno}: hardware arch predicate {attr!r} belongs in tuning/")
    if vendor is not None:
        for node in tree.body:
            if (
                isinstance(node, ast.FunctionDef)
                and not node.name.startswith("_")
                and (
                    node.name.startswith(("nvidia_", "amd_"))
                    or node.name.endswith(("_nvidia", "_amd"))
                )
            ):
                issues.append(
                    f"L{node.lineno}: redundant vendor prefix/suffix on launcher function "
                    f"{node.name!r} (vendor is already encoded by the folder)"
                )
        for tok in tokenize.generate_tokens(io.StringIO(source).readline):
            if tok.type == tokenize.COMMENT and _NOQA_ARG_LIMIT_RE.search(tok.string):
                issues.append(
                    f"L{tok.start[0]}: PLR0913/PLR0917 suppression in launch.py "
                    "(bundle planner knobs in *Launch and tensors in contracts *Operands)"
                )
    return issues


def _pure_gpu_kernel_violations(
    source: str,
    import_targets: AbstractSet[str],
    *,
    role: str,
    feature_rel: str,
    vendor: str | None = None,
    host_target: str,
    filename: str = "<string>",
) -> list[str]:
    """Return 4-role purity violations for a pure GPU compute kernel module."""
    tree = _parse_source_ast(source, filename)
    issues = [
        f"L{lineno}: forbidden torch import (move host code into {host_target})"
        for lineno in _all_torch_imports(tree)
    ]
    issues.extend(
        f"L{lineno}: references device_context (move host launches into {host_target})"
        for lineno in _device_context_lines(tree)
    )
    issues.extend(
        _role_import_violations(role, import_targets, feature_rel=feature_rel, vendor=vendor)
    )
    issues.extend(
        f"L{lineno}: hardware arch predicate {attr!r} belongs in tuning/"
        for lineno, attr in _shared_arch_predicate_hits(source, filename)
    )
    return issues


def _vendor_kernel_purity_violations(
    source: str,
    import_targets: AbstractSet[str],
    *,
    feature_rel: str,
    vendor: str,
    filename: str = "<string>",
) -> list[str]:
    """Return 4-role purity violations for a pure GPU compute module under vendor ``kernels/``."""
    return _pure_gpu_kernel_violations(
        source,
        import_targets,
        role="vendor_kernels",
        feature_rel=feature_rel,
        vendor=vendor,
        host_target="launch.py",
        filename=filename,
    )


def _vendor_init_docstring_only_violations(source: str, filename: str = "<string>") -> list[str]:
    """Ensure migrated vendor ``__init__.py`` stays docstring-only (no imports or __getattr__)."""
    tree = _parse_source_ast(source, filename)
    issues: list[str] = []
    for idx, stmt in enumerate(tree.body):
        is_docstring = (
            idx == 0
            and isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, str)
        )
        if not is_docstring:
            issues.append(
                f"L{stmt.lineno}: vendor __init__.py must be docstring-only "
                f"(found {type(stmt).__name__}); import submodules directly"
            )
    return issues


def test_vendor_launchers_are_thin_runners() -> None:
    """Keep vendor launch.py and shared _launch.py thin mechanical runners."""
    violations: dict[str, list[str]] = {}
    for feature_rel in sorted(_FOUR_ROLE_FEATURES):
        feature_dir = _SRC_ROOT / feature_rel
        shared_launch = feature_dir / "_launch.py"
        if shared_launch.is_file():
            rel = shared_launch.relative_to(_SRC_ROOT).as_posix()
            issues = _launcher_purity_violations(
                _read_text(shared_launch),
                _resolve_src_import_targets(shared_launch),
                feature_rel=feature_rel,
                vendor=None,
                filename=rel,
            )
            if issues:
                violations[rel] = issues
        for vendor in ("_amd", "_nvidia"):
            vdir = feature_dir / vendor
            launch_paths: list[Path] = []
            if (vdir / "launch.py").is_file():
                launch_paths.append(vdir / "launch.py")
            if (vdir / "launch").is_dir():
                launch_paths.extend(sorted(_iter_python_files(vdir / "launch")))
            for path in launch_paths:
                rel = path.relative_to(_SRC_ROOT).as_posix()
                issues = _launcher_purity_violations(
                    _read_text(path),
                    _resolve_src_import_targets(path),
                    feature_rel=feature_rel,
                    vendor=vendor,
                    filename=rel,
                )
                if issues:
                    violations[rel] = issues

    assert not violations, (
        "Vendor launch.py and shared _launch.py modules must stay thin mechanical runners "
        "(no @jit kernels, positive launch imports only, no arch predicates — see "
        f"docs/dev/accelerators.md): {violations}"
    )


def _shared_kernel_purity_violations(
    source: str,
    import_targets: AbstractSet[str],
    *,
    feature_rel: str,
    filename: str = "<string>",
) -> list[str]:
    """Return purity violations for a shared ``kernels.py`` or ``kernels/`` module."""
    return _pure_gpu_kernel_violations(
        source,
        import_targets,
        role="shared_kernels",
        feature_rel=feature_rel,
        vendor=None,
        host_target="dispatch.py",
        filename=filename,
    )


def test_shared_kernels_are_pure_gpu_compute() -> None:
    """Keep all 4-role and 3-role shared kernels.py / kernels/ modules 100% pure GPU compute."""
    offenders: dict[str, list[str]] = {}
    for feature_rel in sorted(_FOUR_ROLE_FEATURES | set(_THREE_ROLE_FEATURES)):
        feature_dir = _SRC_ROOT / feature_rel
        kernel_paths: list[Path] = []
        if (feature_dir / "kernels.py").is_file():
            kernel_paths.append(feature_dir / "kernels.py")
        if feature_rel in _FOUR_ROLE_FEATURES and (feature_dir / "kernels").is_dir():
            kernel_paths.extend(sorted(_iter_python_files(feature_dir / "kernels")))
        for path in kernel_paths:
            rel = path.relative_to(_SRC_ROOT)
            issues = _shared_kernel_purity_violations(
                _read_text(path),
                _resolve_src_import_targets(path),
                feature_rel=feature_rel,
                filename=rel.as_posix(),
            )
            if issues:
                offenders[rel.as_posix()] = issues

    assert not offenders, (
        "Shared kernels.py / kernels/ modules must stay pure GPU compute (zero torch, zero "
        "device_context, positive shared_kernels imports only, zero arch predicates — see "
        f"docs/dev/accelerators.md): {offenders}"
    )


def test_vendor_kernels_are_pure_gpu_compute() -> None:
    """Keep vendor kernels/ 100% pure GPU compute (no torch, device_context, tuning, or arch)."""
    offenders: dict[str, list[str]] = {}
    for feature_rel in sorted(_FOUR_ROLE_FEATURES):
        for vendor in ("_amd", "_nvidia"):
            kdir = _SRC_ROOT / feature_rel / vendor / "kernels"
            if not kdir.is_dir():
                continue
            for path in sorted(_iter_python_files(kdir)):
                rel = path.relative_to(_SRC_ROOT)
                issues = _vendor_kernel_purity_violations(
                    _read_text(path),
                    _resolve_src_import_targets(path),
                    feature_rel=feature_rel,
                    vendor=vendor,
                    filename=rel.as_posix(),
                )
                if issues:
                    offenders[rel.as_posix()] = issues

    assert not offenders, (
        "Vendor kernels/ packages must stay pure GPU compute (zero torch, zero device_context, "
        "positive vendor_kernels imports only, zero arch predicates — see "
        f"docs/dev/accelerators.md): {offenders}"
    )


def _is_device_dsl_decorator(dec: ast.expr) -> bool:
    """Return whether ``dec`` marks a Triton/Gluon JIT function or Gluon DSL builtin."""
    return _is_jit_decorator(dec) or (isinstance(dec, ast.Attribute) and dec.attr == "builtin")


def _all_torch_imports(tree: ast.AST) -> list[int]:
    """Return sorted line numbers of any ``torch`` import (runtime or TYPE_CHECKING)."""
    lines: list[int] = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Import)
            and any(
                alias.name == "torch" or alias.name.startswith("torch.") for alias in node.names
            )
        ) or (
            isinstance(node, ast.ImportFrom)
            and node.module
            and (node.module == "torch" or node.module.startswith("torch."))
        ):
            lines.append(node.lineno)
    return sorted(lines)


def _l0_jit_purity_violations(
    source: str,
    imported_modules: AbstractSet[str],
    pure_l0_jit_modules: AbstractSet[str],
    filename: str = "<string>",
) -> list[str]:
    """Return pure-GPU compute violations for a Layer 0 module containing ``@jit`` code."""
    tree = _parse_source_ast(source, filename)
    issues = [
        f"L{lineno}: forbidden torch import (move host code into a non-@jit L0 host module)"
        for lineno in _all_torch_imports(tree)
    ]
    issues.extend(
        f"L{lineno}: references device_context (move host launches into a non-@jit L0 host module)"
        for lineno in _device_context_lines(tree)
    )
    issues.extend(
        f"L{lineno}: hardware arch predicate {attr!r} belongs in tuning/"
        for lineno, attr in _shared_arch_predicate_hits(source, filename)
    )
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if not any(_is_device_dsl_decorator(dec) for dec in node.decorator_list):
                issues.append(
                    f"L{node.lineno}: non-@jit host function {node.name!r} in L0 @jit module "
                    "(move host code into a sibling non-@jit L0 host module)"
                )
        elif isinstance(node, ast.ClassDef):
            issues.append(
                f"L{node.lineno}: class {node.name!r} in L0 @jit module "
                "(move host types into a sibling non-@jit L0 host module)"
            )
    for mod in sorted(imported_modules):
        if mod not in pure_l0_jit_modules:
            issues.append(
                f"imports non-@jit internal module {mod!r} "
                "(L0 @jit modules may only import other pure-@jit L0 modules)"
            )
    return issues


def test_l0_jit_modules_are_pure_gpu_compute() -> None:
    """Keep Layer 0 @triton.jit / @gluon.jit modules 100% pure GPU compute (zero allowlist)."""
    adjacency = _build_src_module_graph()
    l0_jit_paths: dict[str, Path] = {}
    for path in _iter_python_files(_SRC_ROOT):
        rel = path.relative_to(_SRC_ROOT)
        top = rel.parts[0].removesuffix(".py")
        if top not in _L0_SHARED_MODULES:
            continue
        tree = _parse_file_ast(path)
        if not _has_jit_decorator(tree):
            continue
        parts = list(rel.parts)
        parts = (
            parts[:-1]
            if parts[-1] == "__init__.py"
            else [*parts[:-1], parts[-1].removesuffix(".py")]
        )
        mod_name = ".".join(["piper_kernels", *parts])
        l0_jit_paths[mod_name] = path

    pure_l0_jit_modules = frozenset(l0_jit_paths)
    assert len(pure_l0_jit_modules) >= 13, (
        f"Expected at least 13 Layer 0 @jit modules, found {sorted(pure_l0_jit_modules)}"
    )

    offenders: dict[str, list[str]] = {}
    for mod_name, path in sorted(l0_jit_paths.items()):
        rel = path.relative_to(_SRC_ROOT).as_posix()
        issues = _l0_jit_purity_violations(
            _read_text(path),
            adjacency.get(mod_name, frozenset()),
            pure_l0_jit_modules,
            rel,
        )
        if issues:
            offenders[rel] = issues

    assert not offenders, (
        "Layer 0 @triton.jit / @gluon.jit modules must stay 100% pure GPU compute "
        "(zero torch imports, zero device_context, zero host functions/classes, and "
        "zero imports of non-@jit internal modules — see docs/dev/accelerators.md): "
        f"{offenders}"
    )


def test_l0_jit_purity_checker_catches_host_code_and_transitive_imports() -> None:
    """Verify _l0_jit_purity_violations rejects torch, host defs, and non-@jit L0 imports."""
    pure_mods = frozenset({"piper_kernels._triton.primitives"})
    good = (
        "import triton\n"
        "import triton.language as tl\n"
        "from triton.experimental.gluon.language import _core as gl_core\n"
        "@gl_core.builtin\n"
        "def _b(_semantic=None): pass\n"
        "@triton.jit\n"
        "def f(x): return x\n"
    )
    assert (
        _l0_jit_purity_violations(
            good,
            frozenset({"piper_kernels._triton.primitives"}),
            pure_mods,
        )
        == []
    )

    bad_host = (
        "from typing import TYPE_CHECKING\n"
        "if TYPE_CHECKING:\n"
        "    import torch\n"
        "import triton\n"
        "@triton.jit\n"
        "def k(x): return x\n"
        "def launch(x): return device_context(x)\n"
        "class Helper: pass\n"
    )
    issues = _l0_jit_purity_violations(
        bad_host,
        frozenset({"piper_kernels._triton.runtime"}),
        pure_mods,
    )
    joined = "\n".join(issues)
    assert "forbidden torch import" in joined
    assert "device_context" in joined
    assert "non-@jit host function 'launch'" in joined
    assert "class 'Helper'" in joined
    assert "imports non-@jit internal module 'piper_kernels._triton.runtime'" in joined


def test_package_inits_do_not_launch_kernels() -> None:
    """Forbid @jit decorators, device_context, and subscript kernel launches in __init__.py."""
    offenders: dict[str, list[str]] = {}
    for path in _iter_python_files(_SRC_ROOT):
        if path.name != "__init__.py":
            continue
        rel = path.relative_to(_SRC_ROOT).as_posix()
        tree = _parse_file_ast(path)
        issues: list[str] = []
        if _has_jit_decorator(tree):
            issues.append("contains @jit/@autotune decorator")
        for lineno in _device_context_lines(tree):
            issues.append(f"L{lineno}: references device_context (move launches into dispatch.py)")
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Subscript):
                issues.append(f"L{node.lineno}: native subscript kernel launch in __init__.py")
        if issues:
            offenders[rel] = issues

    assert not offenders, (
        "Package __init__.py modules must stay thin facades/docstrings and never launch GPU "
        f"kernels or touch device_context (move launchers to dispatch.py): {offenders}"
    )


def test_l0_layout_conventions() -> None:
    """Enforce Layer 0 vendor docstring-only roots and positive validation.py purity."""
    offenders: dict[str, list[str]] = {}
    triton_root = _SRC_ROOT / "_triton"
    for path in _iter_python_files(_SRC_ROOT):
        rel = path.relative_to(_SRC_ROOT)
        top = rel.parts[0].removesuffix(".py")
        if top not in _L0_SHARED_MODULES or rel.name != "validation.py":
            continue
        issues = _ops_validation_purity_violations(
            _read_text(path),
            role="validation",
            feature_rel=top,
            import_targets=_resolve_src_import_targets(path),
            filename=rel.as_posix(),
        )
        if issues:
            offenders[rel.as_posix()] = issues

    for vendor in ("_nvidia", "_amd"):
        init_path = triton_root / vendor / "__init__.py"
        rel = init_path.relative_to(_SRC_ROOT).as_posix()
        issues = _vendor_init_docstring_only_violations(_read_text(init_path), rel)
        if issues:
            offenders[rel] = issues

    assert not offenders, (
        "Layer 0 packages must keep _triton/_{nvidia,amd}/__init__.py docstring-only and keep "
        f"L0 validation.py Triton/device_context/dispatch-free (see docs/dev/accelerators.md): "
        f"{offenders}"
    )


def test_migrated_vendor_inits_are_docstring_only() -> None:
    """Ensure migrated vendor __init__.py roots stay docstring-only (no imports or __getattr__)."""
    offenders: dict[str, list[str]] = {}
    for path in _iter_python_files(_SRC_ROOT):
        rel = path.relative_to(_SRC_ROOT)
        if (
            rel.name != "__init__.py"
            or len(rel.parts) < 2
            or rel.parts[-2] not in ("_nvidia", "_amd")
            or not (path.parent / "backend.py").is_file()
        ):
            continue
        issues = _vendor_init_docstring_only_violations(_read_text(path), rel.as_posix())
        if issues:
            offenders[rel.as_posix()] = issues

    assert not offenders, (
        "Migrated vendor __init__.py roots must be docstring-only so callers use plain direct "
        f"submodule imports and tuning stays Triton-free: {offenders}"
    )


_TUNING_CLASS_SUFFIXES = ("Config", "Rule", "Tuning")
_LAUNCH_CLASS_SUFFIXES = ("Launch",)
_BACKEND_CLASS_SUFFIXES = ("Backend",)
_CONTRACTS_CLASS_SUFFIXES = ("Inputs", "Operands", "Plan", "Backend", "Candidate")
_VENDOR_CLASS_PREFIXES: dict[str, str] = {"_nvidia": "Nvidia", "_amd": "Amd"}


def _parse_literal_all(tree: ast.Module) -> tuple[list[str] | None, list[str]]:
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


def _public_all_exports_violations(source: str, filename: str = "<string>") -> list[str]:
    """Require an explicit literal ``__all__`` with zero leading-underscore exported names."""
    names, issues = _parse_literal_all(_parse_source_ast(source, filename))
    if names is None:
        return issues
    issues.extend(
        f"exported name {name!r} in __all__ must not start with '_'"
        for name in names
        if name.startswith("_")
    )
    return issues


def _vendor_backend_toplevel_fn_violations(source: str, filename: str = "<string>") -> list[str]:
    """Require vendor ``backend.py`` public top-level functions to be strictly ``make_backend``."""
    tree = _parse_source_ast(source, filename)
    return [
        f"L{node.lineno}: unexpected public top-level function {node.name!r} "
        "(keep helpers private or methods on the *Backend class; only make_backend is top-level)"
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and not node.name.startswith("_")
        and node.name != "make_backend"
    ]


def _vendor_backend_all_violations(
    source: str,
    vendor: str,
    filename: str = "<string>",
) -> list[str]:
    """Require vendor ``backend.__all__`` to export only BACKEND, <Vendor>*Backend, make_backend."""
    names, _ = _parse_literal_all(_parse_source_ast(source, filename))
    if names is None:
        return []
    prefix = _VENDOR_CLASS_PREFIXES[vendor]
    issues = [
        f"backend.__all__ must export {required!r}"
        for required in ("BACKEND", "make_backend")
        if required not in names
    ]
    has_backend_cls = False
    for name in names:
        if name in ("BACKEND", "make_backend"):
            continue
        if name.startswith(prefix) and name.endswith("Backend"):
            has_backend_cls = True
            continue
        issues.append(
            f"unexpected export {name!r} in backend.__all__ (only BACKEND, {prefix}*Backend, "
            "and make_backend; import *Inputs from contracts.py and keep *Launch in launch.py)"
        )
    if not has_backend_cls:
        issues.append(f"backend.__all__ must export a {prefix}*Backend class")
    return issues


def _launcher_all_violations(source: str, filename: str = "<string>") -> list[str]:
    """Forbid ``*_kernel`` re-exports in ``launch.__all__`` / ``_launch.__all__``."""
    names, _ = _parse_literal_all(_parse_source_ast(source, filename))
    if names is None:
        return []
    return [
        f"unexpected kernel re-export {name!r} in __all__ "
        "(export *Launch specs and host launcher/compiler helpers; keep @jit kernels in kernels/)"
        for name in names
        if name.endswith("_kernel")
    ]


def _vendor_kernels_export_violations(
    source: str,
    shared_jit_kernels: set[str],
    filename: str = "<string>",
) -> list[str]:
    """Require vendor ``kernels/__init__.__all__`` to export only kernels or ALL_CAPS constants."""
    names, _ = _parse_literal_all(_parse_source_ast(source, filename))
    if names is None:
        return []
    issues: list[str] = []
    for name in names:
        if name.startswith("_"):
            issues.append(f"exported name {name!r} in __all__ must not start with '_'")
            continue
        is_abi_const = name.isupper()
        is_kernel = name.endswith("_kernel")
        if not (is_abi_const or is_kernel):
            issues.append(
                f"exported name {name!r} in kernels/__init__.__all__ must end with '_kernel' "
                "or be an ALL_CAPS ABI constant (do not re-export submodules or helpers)"
            )
        elif is_kernel and name in shared_jit_kernels:
            issues.append(
                f"exported vendor kernel {name!r} collides with a shared @jit kernel in the same "
                "feature (disambiguate for profiler and launch-hook readability)"
            )
    return issues


def _shared_feature_jit_kernel_names(feature_dir: Path) -> set[str]:
    """Return ``@jit`` kernel names defined in shared (non-vendor) files of ``feature_dir``."""
    names: set[str] = set()
    for path in _iter_python_files(feature_dir):
        if any(part in ("_nvidia", "_amd") for part in path.relative_to(feature_dir).parts):
            continue
        tree = _parse_file_ast(path)
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and any(
                _is_jit_decorator(dec) for dec in node.decorator_list
            ):
                names.add(node.name)
    return names


@functools.lru_cache(maxsize=1)
def _discover_four_role_features() -> typing.Mapping[Path, typing.Mapping[str, str]]:
    """Map migrated 4-role feature roots (relative to ``_SRC_ROOT``) to ``{vendor: tuning_mod}``."""
    features: dict[Path, dict[str, str]] = {}
    for path in sorted(_iter_python_files(_SRC_ROOT)):
        rel = path.relative_to(_SRC_ROOT)
        if rel.name == "tuning.py" and len(rel.parts) >= 2 and rel.parts[-2] in ("_nvidia", "_amd"):
            vendor = rel.parts[-2]
            feature = Path(*rel.parts[:-2])
            mod_name = "piper_kernels." + ".".join((*rel.parts[:-1], "tuning"))
            features.setdefault(feature, {})[vendor] = mod_name
        elif (
            rel.name == "__init__.py"
            and rel.parent.name == "tuning"
            and len(rel.parts) >= 3
            and rel.parts[-3] in ("_nvidia", "_amd")
        ):
            vendor = rel.parts[-3]
            feature = Path(*rel.parts[:-3])
            mod_name = "piper_kernels." + ".".join(rel.parent.parts)
            features.setdefault(feature, {})[vendor] = mod_name
    return types.MappingProxyType(
        {feat: types.MappingProxyType(vendors) for feat, vendors in features.items()}
    )


def _four_role_class_suffix_violations(
    source: str,
    role: str,
    *,
    vendor: str | None = None,
    filename: str = "<string>",
) -> list[str]:
    """Return class-naming violations against the 4-role framework suffix & vendor-prefix rules."""
    tree = _parse_source_ast(source, filename)
    issues: list[str] = []
    vendor_prefix = _VENDOR_CLASS_PREFIXES.get(vendor) if vendor is not None else None
    for node in tree.body:
        if not isinstance(node, ast.ClassDef) or node.name.startswith("_"):
            continue
        if vendor_prefix is not None and not node.name.startswith(vendor_prefix):
            issues.append(
                f"L{node.lineno}: public {vendor} {role} class {node.name!r} must start with "
                f"{vendor_prefix!r}"
            )
        if role == "tuning" and not node.name.endswith(_TUNING_CLASS_SUFFIXES):
            issues.append(
                f"L{node.lineno}: public tuning class {node.name!r} must end in "
                f"{_TUNING_CLASS_SUFFIXES}"
            )
        elif role == "launch" and not node.name.endswith(_LAUNCH_CLASS_SUFFIXES):
            issues.append(
                f"L{node.lineno}: public launch class {node.name!r} must end in "
                f"{_LAUNCH_CLASS_SUFFIXES}"
            )
        elif role == "backend" and not node.name.endswith(_BACKEND_CLASS_SUFFIXES):
            issues.append(
                f"L{node.lineno}: public backend class {node.name!r} must end in "
                f"{_BACKEND_CLASS_SUFFIXES}"
            )
        elif role == "contracts" and not node.name.endswith(_CONTRACTS_CLASS_SUFFIXES):
            issues.append(
                f"L{node.lineno}: public contract class {node.name!r} must end in "
                f"{_CONTRACTS_CLASS_SUFFIXES}"
            )
    return issues


def _is_valid_stage_name(name: object) -> bool:
    return (
        isinstance(name, str)
        and name.isidentifier()
        and name == name.lower()
        and not name.startswith("_")
    )


def _stage_vocabulary_violations(
    shared_stages: object,
    vendor_declared: typing.Mapping[str, object],
    vendor_fields: typing.Mapping[str, set[str]],
) -> list[str]:
    """Validate contract-owned ``SHARED_STAGES`` and disjoint ``VENDOR_STAGES`` across vendors."""
    issues: list[str] = []
    if (
        not isinstance(shared_stages, frozenset)
        or not shared_stages
        or not all(_is_valid_stage_name(s) for s in shared_stages)
    ):
        return [
            f"contracts.SHARED_STAGES must be a non-empty frozenset of lowercase identifiers, "
            f"got {shared_stages!r}"
        ]

    parsed_vendor: dict[str, frozenset[str]] = {}
    for vendor in sorted(vendor_declared):
        declared = vendor_declared[vendor]
        if not isinstance(declared, frozenset) or not all(
            _is_valid_stage_name(s) for s in declared
        ):
            issues.append(
                f"{vendor}/tuning.py VENDOR_STAGES must be a frozenset of lowercase identifiers, "
                f"got {declared!r}"
            )
            continue
        parsed_vendor[vendor] = declared
        fields = vendor_fields[vendor]
        both = shared_stages & declared
        if both:
            issues.append(
                f"{vendor}: stages in both SHARED_STAGES and VENDOR_STAGES: {sorted(both)}"
            )
        undeclared = fields - (shared_stages | declared)
        if undeclared:
            issues.append(
                f"{vendor}: undeclared ArchTuning / tuning.json fields {sorted(undeclared)} "
                "(add to contracts.SHARED_STAGES if cross-vendor or tuning.VENDOR_STAGES if "
                "vendor-only)"
            )
        stale = declared - fields
        if stale:
            issues.append(
                f"{vendor}: stale VENDOR_STAGES not present on ArchTuning: {sorted(stale)}"
            )
        missing_shared = shared_stages - fields
        if missing_shared:
            issues.append(
                f"{vendor}: missing SHARED_STAGES on ArchTuning: {sorted(missing_shared)}"
            )

    vendors = sorted(parsed_vendor)
    for idx, v1 in enumerate(vendors):
        for v2 in vendors[idx + 1 :]:
            overlap = parsed_vendor[v1] & parsed_vendor[v2]
            if overlap:
                issues.append(
                    f"{v1} and {v2} both declare VENDOR_STAGES {sorted(overlap)}; "
                    "promote shared stages into contracts.SHARED_STAGES"
                )
    return issues


def test_all_tuning_tables_satisfy_invariants() -> None:
    """Auto-discover every vendor tuning module and validate every JSON-backed GPU table."""
    tuning_io = importlib.import_module("piper_kernels._tuning_io")
    targets_mod = importlib.import_module("piper_kernels._triton.targets")
    target_cls = targets_mod.AcceleratorTarget
    supported_nv = set(targets_mod.SUPPORTED_NVIDIA_ARCHITECTURES)
    supported_amd = set(targets_mod.SUPPORTED_AMD_ARCHITECTURES)
    supported_amd_platforms = targets_mod.SUPPORTED_AMD_PLATFORMS
    features = _discover_four_role_features()
    tuning_modules = [
        mod_name for vendors in features.values() for mod_name in sorted(vendors.values())
    ]
    assert tuning_modules, "Expected at least one modern vendor tuning.py under src/piper_kernels/"

    cpu_target = target_cls("cpu", "cpu")
    unlisted_targets = (
        cpu_target,
        *(target_cls("cuda", arch) for arch in ("sm75", "sm87", "sm90", "sm100", "sm122")),
        *(target_cls("hip", arch) for arch in ("gfx942", "gfx1100", "gfx1250")),
    )
    for mod_name in tuning_modules:
        mod = importlib.import_module(mod_name)
        data_path = getattr(mod, "TUNING_DATA_PATH", None)
        arch_tunings = getattr(mod, "ARCH_TUNINGS", None)
        validator = getattr(mod, "validate_tuning", None)
        resolve_arch = getattr(mod, "resolve_arch_tuning", None)
        assert isinstance(data_path, Path), f"{mod_name} must export a Path TUNING_DATA_PATH"
        assert data_path.exists(), f"{mod_name}.TUNING_DATA_PATH does not exist: {data_path}"
        assert isinstance(arch_tunings, typing.Mapping), (
            f"{mod_name} must export an ARCH_TUNINGS mapping"
        )
        assert arch_tunings, f"{mod_name}.ARCH_TUNINGS must not be empty"
        assert callable(validator), f"{mod_name} must export a callable validate_tuning(arch)"
        assert callable(resolve_arch), (
            f"{mod_name} must export a callable resolve_arch_tuning(target)"
        )
        assert not hasattr(mod, "supports_target"), (
            f"{mod_name} must not export redundant supports_target; use resolve_arch_tuning"
        )

        is_nvidia = "._nvidia." in mod_name
        allowed_archs = supported_nv if is_nvidia else supported_amd
        assert set(arch_tunings) <= allowed_archs, (
            f"{mod_name}.ARCH_TUNINGS contains non-canonical arch keys "
            f"{sorted(set(arch_tunings) - allowed_archs)} (allowed: {sorted(allowed_archs)})"
        )

        other_vendor = target_cls("hip", "gfx1201") if is_nvidia else target_cls("cuda", "sm120")
        for unsupported in (*unlisted_targets, other_vendor):
            assert resolve_arch(unsupported) is None, (
                f"{mod_name}.resolve_arch_tuning({unsupported}) must return None when unsupported"
            )

        backend = "cuda" if is_nvidia else "hip"
        if is_nvidia or sys.platform in supported_amd_platforms:
            for arch_name, expected_table in arch_tunings.items():
                listed = target_cls(backend, arch_name)
                assert resolve_arch(listed) is expected_table, (
                    f"{mod_name}.resolve_arch_tuning({listed}) must resolve exact "
                    f"ARCH_TUNINGS[{arch_name!r}]"
                )

        raw_tables = tuning_io.read_raw_tuning_tables(data_path)
        assert set(arch_tunings) == set(raw_tables), (
            f"{mod_name}.ARCH_TUNINGS keys {sorted(arch_tunings)} must match JSON entries "
            f"{sorted(raw_tables)} in {data_path}"
        )
        for arch_name, raw_entry in raw_tables.items():
            prov = raw_entry.get("provenance")
            assert isinstance(prov, dict), (
                f"{data_path}:{arch_name} must declare a 'provenance' object"
            )
            assert prov, f"{data_path}:{arch_name} must declare a non-empty 'provenance' object"
        for arch_name, table in arch_tunings.items():
            validator(table, arch=arch_name)


def test_four_role_role_suffixes() -> None:
    """Enforce framework role suffixes across all migrated 4-role features (zero allowlist)."""
    features = _discover_four_role_features()
    assert features, "Expected at least one migrated 4-role feature under src/piper_kernels/"

    offenders: dict[str, list[str]] = {}
    for feature_rel in sorted(features):
        feature_dir = _SRC_ROOT / feature_rel
        role_files: list[tuple[Path, str, str | None]] = []
        for candidate, role in (
            (feature_dir / "contracts.py", "contracts"),
            (feature_dir / "_tuning.py", "tuning"),
        ):
            if candidate.exists():
                role_files.append((candidate, role, None))
        for vendor in ("_amd", "_nvidia"):
            vdir = feature_dir / vendor
            if not vdir.exists():
                continue
            for candidate, role in (
                (vdir / "tuning.py", "tuning"),
                (vdir / "launch.py", "launch"),
                (vdir / "backend.py", "backend"),
            ):
                if candidate.exists():
                    role_files.append((candidate, role, vendor))
            for sub_name, role in (("tuning", "tuning"), ("launch", "launch")):
                sub_dir = vdir / sub_name
                if sub_dir.is_dir():
                    role_files.extend(
                        (p, role, vendor) for p in sorted(_iter_python_files(sub_dir))
                    )

        for path, role, vendor in role_files:
            rel = path.relative_to(_SRC_ROOT).as_posix()
            issues = _four_role_class_suffix_violations(
                _read_text(path), role, vendor=vendor, filename=rel
            )
            if issues:
                offenders[rel] = issues

    assert not offenders, (
        "Migrated 4-role features must follow framework class suffixes & vendor prefixes "
        "(tuning: [Nvidia|Amd]*Config/*Rule/*Tuning, launch: [Nvidia|Amd]*Launch, "
        "backend: [Nvidia|Amd]*Backend, "
        f"contracts: *Inputs/*Operands/*Plan/*Backend/*Candidate): {offenders}"
    )


def _is_untyped_callable_subscript(node: ast.Subscript) -> bool:
    base = node.value
    is_callable = (isinstance(base, ast.Name) and base.id == "Callable") or (
        isinstance(base, ast.Attribute) and base.attr == "Callable"
    )
    if not is_callable:
        return False
    slc = node.slice
    return (
        isinstance(slc, ast.Tuple)
        and bool(slc.elts)
        and isinstance(slc.elts[0], ast.Constant)
        and slc.elts[0].value is Ellipsis
    )


def _untyped_callable_hits(source: str, filename: str = "<string>") -> list[int]:
    """Return sorted line numbers of untyped ``Callable[..., ...]`` annotations in ``source``."""
    if "Callable" not in source or "..." not in source:
        return []
    tree = _parse_source_ast(source, filename)
    lines: list[int] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Subscript) and _is_untyped_callable_subscript(node):
            lines.append(node.lineno)
        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and "Callable" in node.value
            and "..." in node.value
        ):
            try:
                inner = ast.parse(node.value, mode="eval")
            except SyntaxError:
                continue
            if any(
                isinstance(child, ast.Subscript) and _is_untyped_callable_subscript(child)
                for child in ast.walk(inner)
            ):
                lines.append(node.lineno)
    return sorted(lines)


def test_four_role_contracts_are_statically_typed() -> None:
    """Ban untyped ``Callable[..., ...]`` callbacks in migrated 4-role ``contracts.py`` files."""
    features = _discover_four_role_features()
    assert features, "Expected at least one migrated 4-role feature under src/piper_kernels/"

    offenders: dict[str, list[int]] = {}
    for feature_rel in sorted(features):
        contracts_path = _SRC_ROOT / feature_rel / "contracts.py"
        if not contracts_path.exists():
            continue
        hits = _untyped_callable_hits(_read_text(contracts_path), str(contracts_path))
        if hits:
            offenders[contracts_path.relative_to(_SRC_ROOT).as_posix()] = hits

    assert not offenders, (
        "Migrated 4-role contracts.py modules must statically type plan callbacks "
        "(use typed *Operands dataclasses instead of Callable[..., ...]): "
        f"{offenders}"
    )


def test_four_role_stage_vocabulary() -> None:
    """Verify every 4-role feature owns SHARED_STAGES in contracts.py + disjoint VENDOR_STAGES."""
    features = _discover_four_role_features()
    assert features, "Expected at least one migrated 4-role feature under src/piper_kernels/"

    offenders: dict[str, list[str]] = {}
    for feature_rel, vendor_mods in sorted(features.items()):
        contracts_mod_name = "piper_kernels." + ".".join((*feature_rel.parts, "contracts"))
        contracts_mod = importlib.import_module(contracts_mod_name)
        shared_stages = getattr(contracts_mod, "SHARED_STAGES", None)

        vendor_declared: dict[str, object] = {}
        vendor_fields: dict[str, set[str]] = {}
        for vendor, mod_name in sorted(vendor_mods.items()):
            mod = importlib.import_module(mod_name)
            vendor_declared[vendor] = getattr(mod, "VENDOR_STAGES", None)
            sample = next(iter(mod.ARCH_TUNINGS.values()))
            vendor_fields[vendor] = {f.name for f in dataclasses.fields(type(sample))}

        issues = _stage_vocabulary_violations(shared_stages, vendor_declared, vendor_fields)
        if issues:
            offenders[feature_rel.as_posix()] = issues

    assert not offenders, (
        "Migrated 4-role features must declare cross-vendor stage names once in "
        "contracts.SHARED_STAGES and keep vendor-only knobs in disjoint tuning.VENDOR_STAGES "
        f"(see docs/dev/accelerators.md): {offenders}"
    )


_FOUR_ROLE_ALLOWED_FEATURE_DIRS = frozenset({"_amd", "_nvidia", "kernels"})
_FOUR_ROLE_ALLOWED_PUBLIC_FEATURE_FILES = frozenset(
    {
        "__init__.py",
        "contracts.py",
        "dispatch.py",
        "kernels.py",
        "ops.py",
        "reference.py",
        "validation.py",
    }
)
_FOUR_ROLE_ALLOWED_VENDOR_DIRS = frozenset({"kernels", "launch", "tuning"})
_FOUR_ROLE_ALLOWED_VENDOR_FILES = frozenset(
    {"__init__.py", "backend.py", "launch.py", "tuning.json", "tuning.py"}
)


def _has_non_pycache_files(directory: Path) -> bool:
    """Return whether ``directory`` contains any file outside ``__pycache__`` subtrees."""
    return any(p.is_file() and "__pycache__" not in p.parts for p in directory.rglob("*"))


def _archetype_entry_violations(
    directory: Path,
    *,
    allowed_subdirs: AbstractSet[str],
    allowed_files: AbstractSet[str],
    required_files: AbstractSet[str] = frozenset(),
    exact_subdirs: bool = False,
    exact_files: bool = False,
    label: str = "",
) -> list[str]:
    """Check one directory's direct subdirectories and files against positive allowlists."""
    actual_subdirs = {
        child.name
        for child in directory.iterdir()
        if child.is_dir() and child.name != "__pycache__" and _has_non_pycache_files(child)
    }
    actual_files = {child.name for child in directory.iterdir() if child.is_file()}
    prefix = f"{label}: " if label else ""
    issues: list[str] = []
    unexpected_dirs = sorted(actual_subdirs - set(allowed_subdirs))
    if unexpected_dirs:
        issues.append(
            f"{prefix}unexpected subdirectories {unexpected_dirs} "
            f"(allowed: {sorted(allowed_subdirs)})"
        )
    if exact_subdirs:
        missing_dirs = sorted(set(allowed_subdirs) - actual_subdirs)
        if missing_dirs:
            issues.append(f"{prefix}missing expected subdirectories {missing_dirs}")
    unexpected_files = sorted(actual_files - set(allowed_files))
    if unexpected_files:
        issues.append(
            f"{prefix}unexpected files {unexpected_files} (allowed: {sorted(allowed_files)})"
        )
    req = set(allowed_files) if exact_files else set(required_files)
    missing_files = sorted(req - actual_files)
    if missing_files:
        issues.append(f"{prefix}missing required files {missing_files}")
    return issues


def _vendor_entry_violations(vdir: Path, vendor: str) -> list[str]:
    """Require vendor folder entries to belong to the canonical 4-role allowlist."""
    issues: list[str] = []
    for child in sorted(vdir.iterdir()):
        if child.name == "__pycache__":
            continue
        if child.is_dir():
            if not _has_non_pycache_files(child):
                continue
            if child.name not in _FOUR_ROLE_ALLOWED_VENDOR_DIRS:
                issues.append(
                    f"unexpected {vendor}/{child.name}/ directory "
                    f"(allowed: {sorted(_FOUR_ROLE_ALLOWED_VENDOR_DIRS)})"
                )
        elif child.name not in _FOUR_ROLE_ALLOWED_VENDOR_FILES:
            issues.append(
                f"unexpected {vendor}/{child.name} file "
                f"(allowed: {sorted(_FOUR_ROLE_ALLOWED_VENDOR_FILES)})"
            )
    for role in ("tuning", "launch"):
        if (vdir / f"{role}.py").exists() and (vdir / role).exists():
            issues.append(f"{vendor}: define either {role}.py or {role}/, not both")
    return issues


def _vendor_seam_violations(vdir: Path, vendor: str, shared_jit_kernels: set[str]) -> list[str]:
    """Check one vendor directory's entry allowlist, core ``__all__``, backend fns, and kernels."""
    issues = _vendor_entry_violations(vdir, vendor)
    for required in ("__init__.py", "backend.py", "tuning.json"):
        if not (vdir / required).is_file():
            issues.append(f"{vendor}: missing required {required}")
    if not ((vdir / "tuning.py").is_file() or (vdir / "tuning" / "__init__.py").is_file()):
        issues.append(f"{vendor}: missing tuning.py or tuning/__init__.py")
    for core_rel in ("tuning.py", "backend.py", "launch.py", "kernels/__init__.py"):
        core_path = vdir / core_rel
        if not core_path.is_file():
            continue
        source = _read_text(core_path)
        issues.extend(
            f"{vendor}/{core_rel}: {msg}"
            for msg in _public_all_exports_violations(source, filename=str(core_path))
        )
        if core_rel == "backend.py":
            issues.extend(
                f"{vendor}/backend.py: {msg}"
                for msg in _vendor_backend_toplevel_fn_violations(source, filename=str(core_path))
            )
            issues.extend(
                f"{vendor}/backend.py: {msg}"
                for msg in _vendor_backend_all_violations(source, vendor, filename=str(core_path))
            )
        elif core_rel == "launch.py":
            issues.extend(
                f"{vendor}/launch.py: {msg}"
                for msg in _launcher_all_violations(source, filename=str(core_path))
            )
        elif core_rel == "kernels/__init__.py":
            issues.extend(
                f"{vendor}/kernels/__init__.py: {msg}"
                for msg in _vendor_kernels_export_violations(
                    source, shared_jit_kernels, filename=str(core_path)
                )
            )
    return issues


def _ops_validation_purity_violations(
    source: str,
    *,
    role: str,
    feature_rel: str,
    import_targets: AbstractSet[str],
    filename: str = "<string>",
) -> list[str]:
    """Keep ``ops.py`` / ``validation.py`` Triton-free, ``@jit``-free, and positively scoped."""
    tree = _parse_source_ast(source, filename)
    issues = [
        f"L{lineno}: forbidden triton import ({mod})"
        for lineno, mod in _triton_imports_in_source(source, filename)
    ]
    if _has_jit_decorator(tree):
        issues.append("contains @jit/@autotune kernel decorator (move GPU code into kernels/)")
    issues.extend(
        f"L{lineno}: references device_context (move launches into dispatch.py or launch.py)"
        for lineno in _device_context_lines(tree)
    )
    issues.extend(
        f"L{lineno}: hardware arch predicate {attr!r} belongs in tuning/"
        for lineno, attr in _shared_arch_predicate_hits(source, filename)
    )
    issues.extend(_role_import_violations(role, import_targets, feature_rel=feature_rel))
    return issues


def _is_four_role_kernel_path(rel_to_feature: Path) -> bool:
    """Return whether ``rel_to_feature`` is an authorized 4-role pure GPU kernel module."""
    parts = rel_to_feature.parts
    return (
        rel_to_feature == Path("kernels.py")
        or parts[0] == "kernels"
        or (len(parts) >= 3 and parts[0] in ("_nvidia", "_amd") and parts[1] == "kernels")
    )


def _four_role_jit_containment_violations(feature_dir: Path) -> list[str]:
    """Keep every ``@jit``/``@autotune`` inside ``kernels.py``, ``kernels/``, or vendor kernels."""
    issues: list[str] = []
    if (feature_dir / "kernels.py").exists() and (feature_dir / "kernels").exists():
        issues.append("define either shared kernels.py or kernels/, not both")
    for path in _iter_python_files(feature_dir):
        rel = path.relative_to(feature_dir)
        if _is_four_role_kernel_path(rel):
            continue
        if _has_jit_decorator(_parse_source_ast(_read_text(path), str(path))):
            issues.append(
                f"{rel.as_posix()}: contains @jit/@autotune outside kernels.py, kernels/, or "
                "_{nvidia,amd}/kernels/"
            )
    return issues


def _four_role_root_entry_violations(
    feature_dir: Path,
    *,
    extra_private_files: AbstractSet[str] = frozenset(),
) -> list[str]:
    """Enforce positive 4-role feature-root allowlist (no unapproved files or extra dirs)."""
    allowed_files = (
        _FOUR_ROLE_ALLOWED_PUBLIC_FEATURE_FILES
        | _FOUR_ROLE_COMMON_PRIVATE_FILES
        | set(extra_private_files)
    )
    issues: list[str] = []
    for child in sorted(feature_dir.iterdir()):
        if child.name == "__pycache__":
            continue
        if child.is_dir():
            if not _has_non_pycache_files(child):
                continue
            if child.name not in _FOUR_ROLE_ALLOWED_FEATURE_DIRS:
                issues.append(
                    f"unexpected {child.name}/ directory in 4-role feature "
                    f"(allowed: {sorted(_FOUR_ROLE_ALLOWED_FEATURE_DIRS)})"
                )
            continue
        if child.name not in allowed_files:
            issues.append(
                f"unexpected file {child.name} in 4-role feature (allowed: {sorted(allowed_files)})"
            )
    return issues


def _four_role_feature_layout_violations(
    feature_dir: Path,
    *,
    feature_rel: str | None = None,
) -> list[str]:
    """Check 4-role layout, role purity, positive allowlists, and explicit ``__all__``."""
    feat_rel = (
        feature_rel
        if feature_rel is not None
        else (
            feature_dir.relative_to(_SRC_ROOT).as_posix()
            if feature_dir.is_relative_to(_SRC_ROOT)
            else feature_dir.name
        )
    )
    issues: list[str] = []
    for required in ("ops.py", "validation.py", "contracts.py", "dispatch.py"):
        req_path = feature_dir / required
        if not req_path.is_file():
            issues.append(f"missing {required}")
            continue
        source = _read_text(req_path)
        issues.extend(
            f"{required}: {msg}"
            for msg in _public_all_exports_violations(source, filename=str(req_path))
        )
        targets = (
            _resolve_src_import_targets(req_path)
            if req_path.is_relative_to(_SRC_ROOT)
            else frozenset()
        )
        if required == "contracts.py":
            if "def supports_target(" in source:
                issues.append(
                    "contracts.py: do not define redundant supports_target on 4-role protocols"
                )
            issues.extend(
                f"contracts.py: {msg}"
                for msg in _contracts_or_planning_purity_violations(
                    source,
                    role="contracts",
                    feature_rel=feat_rel,
                    import_targets=targets,
                    filename=str(req_path),
                )
            )
        elif required in ("ops.py", "validation.py"):
            issues.extend(
                f"{required}: {msg}"
                for msg in _ops_validation_purity_violations(
                    source,
                    role=required.removesuffix(".py"),
                    feature_rel=feat_rel,
                    import_targets=targets,
                    filename=str(req_path),
                )
            )
    shared_tuning_path = feature_dir / "_tuning.py"
    if shared_tuning_path.is_file():
        issues.extend(
            f"_tuning.py: {msg}"
            for msg in _public_all_exports_violations(
                _read_text(shared_tuning_path),
                filename=str(shared_tuning_path),
            )
        )
    shared_planning_path = feature_dir / "_planning.py"
    if shared_planning_path.is_file():
        planning_source = _read_text(shared_planning_path)
        issues.extend(
            f"_planning.py: {msg}"
            for msg in _public_all_exports_violations(
                planning_source,
                filename=str(shared_planning_path),
            )
        )
        planning_targets = (
            _resolve_src_import_targets(shared_planning_path)
            if shared_planning_path.is_relative_to(_SRC_ROOT)
            else frozenset()
        )
        issues.extend(
            f"_planning.py: {msg}"
            for msg in _contracts_or_planning_purity_violations(
                planning_source,
                role="planning",
                feature_rel=feat_rel,
                import_targets=planning_targets,
                filename=str(shared_planning_path),
            )
        )
    shared_launch_path = feature_dir / "_launch.py"
    if shared_launch_path.is_file():
        shared_launch_source = _read_text(shared_launch_path)
        issues.extend(
            f"_launch.py: {msg}"
            for msg in _public_all_exports_violations(
                shared_launch_source,
                filename=str(shared_launch_path),
            )
        )
        issues.extend(
            f"_launch.py: {msg}"
            for msg in _launcher_all_violations(
                shared_launch_source,
                filename=str(shared_launch_path),
            )
        )
    extra_priv = _FOUR_ROLE_EXTRA_PRIVATE_FILES.get(feat_rel, frozenset())
    issues.extend(_four_role_root_entry_violations(feature_dir, extra_private_files=extra_priv))
    issues.extend(_four_role_jit_containment_violations(feature_dir))
    shared_kernels_entry = (
        feature_dir / "kernels.py"
        if (feature_dir / "kernels.py").is_file()
        else (
            feature_dir / "kernels" / "__init__.py"
            if (feature_dir / "kernels" / "__init__.py").is_file()
            else None
        )
    )
    if shared_kernels_entry is not None:
        shared_source = _read_text(shared_kernels_entry)
        entry_rel = shared_kernels_entry.relative_to(feature_dir).as_posix()
        issues.extend(
            f"{entry_rel}: {msg}"
            for msg in _public_all_exports_violations(
                shared_source, filename=str(shared_kernels_entry)
            )
        )
        issues.extend(
            f"{entry_rel}: {msg}"
            for msg in _vendor_kernels_export_violations(
                shared_source, set(), filename=str(shared_kernels_entry)
            )
        )
    shared_jit_kernels = _shared_feature_jit_kernel_names(feature_dir)
    for vendor in ("_amd", "_nvidia"):
        vdir = feature_dir / vendor
        if not vdir.is_dir():
            issues.append(f"missing required {vendor}/ directory")
            continue
        issues.extend(_vendor_seam_violations(vdir, vendor, shared_jit_kernels))
        backend_path = vdir / "backend.py"
        if backend_path.is_file() and "def supports_target(" in _read_text(backend_path):
            issues.append(
                f"{vendor}/backend.py: do not define redundant supports_target; "
                "use tuning.resolve_arch_tuning"
            )
    return issues


def _four_role_dir_layout_issues(directory: Path, feat_rel: str, feat_path: Path) -> list[str]:
    """Validate one directory owned by a closed-world 4-role feature."""
    parts = directory.relative_to(feat_path).parts
    if not parts:
        extra_priv = _FOUR_ROLE_EXTRA_PRIVATE_FILES.get(feat_rel, frozenset())
        return _four_role_root_entry_violations(directory, extra_private_files=extra_priv)
    if len(parts) == 1 and parts[0] in ("_amd", "_nvidia"):
        return _vendor_entry_violations(directory, parts[0])
    is_leaf_pkg = (len(parts) == 1 and parts[0] == "kernels") or (
        len(parts) == 2
        and parts[0] in ("_amd", "_nvidia")
        and parts[1] in ("kernels", "launch", "tuning")
    )
    if not is_leaf_pkg:
        return ["unexpected nested directory inside 4-role feature"]
    issues: list[str] = []
    child_dirs = [
        c.name
        for c in sorted(directory.iterdir())
        if c.is_dir() and c.name != "__pycache__" and _has_non_pycache_files(c)
    ]
    if child_dirs:
        issues.append(f"unexpected nested subdirectories {child_dirs}")
    if not (directory / "__init__.py").is_file():
        issues.append("missing __init__.py")
    bad_files = [
        c.name for c in sorted(directory.iterdir()) if c.is_file() and not c.name.endswith(".py")
    ]
    if bad_files:
        issues.append(f"unexpected non-Python files {bad_files}")
    return issues


def test_closed_world_src_package_archetypes() -> None:
    """Enforce closed-world archetype coverage for 100% of directories and files in src/."""
    discovered = {p.as_posix() for p in _discover_four_role_features()}
    _assert_exact_allowlist(
        discovered,
        _FOUR_ROLE_FEATURES,
        label="_FOUR_ROLE_FEATURES",
        guidance="register every tuned 4-role feature in _FOUR_ROLE_FEATURES",
    )

    four_role_paths = {rel: _SRC_ROOT / rel for rel in _FOUR_ROLE_FEATURES}
    all_dirs = [
        _SRC_ROOT,
        *(p for p in sorted(_SRC_ROOT.rglob("*")) if p.is_dir() and "__pycache__" not in p.parts),
    ]
    offenders: dict[str, list[str]] = {}
    seen_non_feature: set[str] = set()
    for directory in all_dirs:
        if not _has_non_pycache_files(directory):
            continue
        rel = "." if directory == _SRC_ROOT else directory.relative_to(_SRC_ROOT).as_posix()
        owner_four_role = next(
            (
                (feat_rel, feat_path)
                for feat_rel, feat_path in four_role_paths.items()
                if directory == feat_path or directory.is_relative_to(feat_path)
            ),
            None,
        )
        if owner_four_role is not None:
            issues = _four_role_dir_layout_issues(directory, *owner_four_role)
        elif rel in _THREE_ROLE_FEATURES:
            allowed_subdirs, extra_priv = _THREE_ROLE_FEATURES[rel]
            issues = _archetype_entry_violations(
                directory,
                allowed_subdirs=allowed_subdirs,
                allowed_files=(
                    _THREE_ROLE_REQUIRED_FILES | _THREE_ROLE_OPTIONAL_PUBLIC_FILES | extra_priv
                ),
                required_files=_THREE_ROLE_REQUIRED_FILES,
                exact_subdirs=True,
                label="3-role feature",
            )
        elif rel in _NON_FEATURE_PACKAGE_LAYOUTS:
            seen_non_feature.add(rel)
            archetype, exp_subdirs, exp_files = _NON_FEATURE_PACKAGE_LAYOUTS[rel]
            issues = _archetype_entry_violations(
                directory,
                allowed_subdirs=exp_subdirs,
                allowed_files=exp_files,
                exact_subdirs=True,
                exact_files=True,
                label=archetype,
            )
        else:
            issues = [
                "unclassified directory under src/piper_kernels/ "
                "(assign a closed-world package archetype in tests/test_architecture.py)"
            ]
        if issues:
            offenders[rel] = issues

    stale_layouts = sorted(set(_NON_FEATURE_PACKAGE_LAYOUTS) - seen_non_feature)
    if stale_layouts:
        offenders["<registry>"] = [
            f"stale entries in _NON_FEATURE_PACKAGE_LAYOUTS: {stale_layouts}"
        ]

    assert not offenders, (
        "Every directory and file under src/piper_kernels/ must belong to an explicit "
        f"closed-world package archetype: {offenders}"
    )


def test_four_role_feature_layout() -> None:
    """Enforce canonical 4-role layout, purity, and explicit public __all__ seams."""
    offenders: dict[str, list[str]] = {}
    for feature_rel in sorted(_FOUR_ROLE_FEATURES):
        issues = _four_role_feature_layout_violations(
            _SRC_ROOT / feature_rel, feature_rel=feature_rel
        )
        if issues:
            offenders[feature_rel] = issues

    assert not offenders, (
        "All 4-role features must standardize on ops.py + validation.py + contracts.py + "
        "dispatch.py with explicit public __all__, pure contracts/_planning/ops/validation, "
        "exact vendor backend.__all__ (BACKEND/<Vendor>*Backend/make_backend), "
        "make_backend-only top-level backend functions, kernel-only/collision-free "
        f"kernels/__init__.__all__, and positive file allowlists: {offenders}"
    )


def test_three_role_feature_layout_and_purity() -> None:
    """Enforce canonical 3-role layout, __all__, @jit containment, and role purity."""
    four_role_dirs = tuple(_SRC_ROOT / rel for rel in _FOUR_ROLE_FEATURES)
    offenders: dict[str, list[str]] = {}
    for feature_rel in sorted(_THREE_ROLE_FEATURES):
        feature_dir = _SRC_ROOT / feature_rel
        issues: list[str] = []
        for required in ("ops.py", "validation.py", "dispatch.py"):
            req_path = feature_dir / required
            if not req_path.is_file():
                issues.append(f"missing {required}")
                continue
            source = _read_text(req_path)
            issues.extend(
                f"{required}: {msg}"
                for msg in _public_all_exports_violations(source, filename=str(req_path))
            )
            if required in ("ops.py", "validation.py"):
                issues.extend(
                    f"{required}: {msg}"
                    for msg in _ops_validation_purity_violations(
                        source,
                        role=required.removesuffix(".py"),
                        feature_rel=feature_rel,
                        import_targets=_resolve_src_import_targets(req_path),
                        filename=str(req_path),
                    )
                )
        kernels_path = feature_dir / "kernels.py"
        if kernels_path.is_file():
            ksource = _read_text(kernels_path)
            issues.extend(
                f"kernels.py: {msg}"
                for msg in _public_all_exports_violations(ksource, filename=str(kernels_path))
            )
            issues.extend(
                f"kernels.py: {msg}"
                for msg in _vendor_kernels_export_violations(
                    ksource, set(), filename=str(kernels_path)
                )
            )
        for path in _iter_python_files(feature_dir):
            if any(path.is_relative_to(fr) for fr in four_role_dirs):
                continue
            rel_f = path.relative_to(feature_dir)
            if len(rel_f.parts) >= 2 and rel_f.parts[0] == "convrot":
                continue
            if rel_f == Path("kernels.py"):
                continue
            if _has_jit_decorator(_parse_file_ast(path)):
                issues.append(f"{rel_f.as_posix()}: contains @jit/@autotune outside kernels.py")
        if issues:
            offenders[feature_rel] = issues

    assert not offenders, (
        "All 3-role features must standardize on ops.py + validation.py + dispatch.py with "
        "explicit public __all__, positive ops/validation purity, and @jit containment in "
        f"kernels.py: {offenders}"
    )


def _internal_type_checking_imports(
    source: str, filename: str = "<string>"
) -> list[tuple[int, str]]:
    """Return sorted ``(lineno, module)`` internal imports inside ``if TYPE_CHECKING:`` blocks."""
    if "TYPE_CHECKING" not in source:
        return []
    tree = _parse_source_ast(source, filename)
    hits: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.If) and _is_type_checking_guard(node)):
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


def _inline_import_hits(
    source: str,
    filename: str = "<string>",
    *,
    allow_dispatch_vendor_backend: bool = False,
    allow_lazy_compile_hooks: bool = False,
) -> list[tuple[int, str]]:
    """Return sorted ``(lineno, module)`` imports nested inside function/method bodies."""
    tree = _parse_source_ast(source, filename)
    hits: list[tuple[int, str]] = []

    def _visit(node: ast.AST, depth: int) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            depth += 1
        elif depth > 0 and isinstance(node, ast.Import):
            for alias in node.names:
                hits.append((node.lineno, alias.name))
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


def test_no_internal_type_checking_imports() -> None:
    """Ban internal TYPE_CHECKING in src/ and all TYPE_CHECKING in scripts/ and benchmarks/."""
    offenders: dict[str, list[tuple[int, str]]] = {}
    for path in _iter_python_files(_SRC_ROOT):
        hits = _internal_type_checking_imports(_read_text(path), str(path))
        if hits:
            offenders[path.relative_to(_REPO_ROOT).as_posix()] = hits

    assert not offenders, (
        "Internal TYPE_CHECKING imports are disallowed in src/piper_kernels/ "
        f"(fix module layering instead of hiding cycles behind TYPE_CHECKING): {offenders}"
    )

    tool_tc: list[str] = []
    for root in (_SCRIPTS_ROOT, _BENCHMARKS_ROOT):
        for path in _iter_python_files(root):
            if "TYPE_CHECKING" not in _read_text(path):
                continue
            tree = _parse_file_ast(path)
            for node in ast.walk(tree):
                if isinstance(node, ast.If) and _is_type_checking_guard(node):
                    tool_tc.append(f"{path.relative_to(_REPO_ROOT).as_posix()}:{node.lineno}")
    assert not tool_tc, (
        "scripts/ and benchmarks/ must not use TYPE_CHECKING guards "
        f"(keep imports acyclic and top-level): {tool_tc}"
    )


def test_no_inline_imports() -> None:
    """Ban inline imports in src/ (exempting dispatch vendor doors and lazy torch compile hooks)."""
    offenders: dict[str, list[tuple[int, str]]] = {}
    for path in _iter_python_files(_SRC_ROOT):
        hits = _inline_import_hits(
            _read_text(path),
            str(path),
            allow_dispatch_vendor_backend=(path.name == "dispatch.py"),
            allow_lazy_compile_hooks=True,
        )
        if hits:
            offenders[path.relative_to(_REPO_ROOT).as_posix()] = hits

    assert not offenders, (
        "Inline imports are disallowed in src/piper_kernels/ (only dispatch.py lazy "
        "._nvidia.backend / ._amd.backend doors and lazy torch._dynamo.*/torch._functorch.* "
        f"compile hooks are allowed): {offenders}"
    )


def _autotune_import_hygiene_violations(source: str, filename: str = "<string>") -> list[str]:
    """Ensure scripts/autotune/ modules use clean acyclic top-level imports only."""
    tree = _parse_source_ast(source, filename)
    issues: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and _is_type_checking_guard(node):
            issues.append(f"L{node.lineno}: TYPE_CHECKING guard (fix layering instead)")
        elif isinstance(node, ast.ImportFrom) and any(
            a.name == "TYPE_CHECKING" for a in node.names
        ):
            issues.append(f"L{node.lineno}: TYPE_CHECKING import (fix layering instead)")
    for lineno, mod in _inline_import_hits(source, filename):
        issues.append(f"L{lineno}: inline import of {mod!r} (keep imports top-level)")
    return issues


def _autotune_vendor_isolation_violations(
    tree: ast.Module,
    vendor_file: str,
) -> list[str]:
    """Ensure ``amd.py`` and ``nvidia.py`` autotune modules never import the opposite vendor."""
    banned_vendor_mod = "_nvidia" if vendor_file == "amd.py" else "_amd"
    banned_sibling = "nvidia" if vendor_file == "amd.py" else "amd"
    issues: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                parts = alias.name.split(".")
                if banned_vendor_mod in parts or (
                    parts[:2] == ["scripts", "autotune"] and banned_sibling in parts[2:]
                ):
                    issues.append(
                        f"L{node.lineno}: {vendor_file} must not import {alias.name!r} "
                        "(cross-vendor isolation)"
                    )
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            parts = mod.split(".") if mod else []
            imported_names = {alias.name for alias in node.names}
            cross_src = banned_vendor_mod in parts or banned_vendor_mod in imported_names
            cross_sibling = (
                node.level == 1
                and (mod == banned_sibling or (not mod and banned_sibling in imported_names))
            ) or (parts[:2] == ["scripts", "autotune"] and banned_sibling in parts[2:])
            if cross_src or cross_sibling:
                issues.append(
                    f"L{node.lineno}: {vendor_file} must not import from {mod or '.'!r} "
                    "(cross-vendor isolation)"
                )
    return issues


def _autotune_plugin_hygiene_violations(
    source: str,
    filename: str = "<string>",
    *,
    vendor_file: str | None = None,
) -> list[str]:
    """Ensure autotune plugins delegate timing/writes, isolate vendors, and export no kernels."""
    tree = _parse_source_ast(source, filename)
    names, _ = _parse_literal_all(tree)
    issues = [
        f"__all__ must not re-export src kernel {name!r}"
        for name in (names or ())
        if name.endswith("_kernel")
    ]
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            name = (
                fn.attr
                if isinstance(fn, ast.Attribute)
                else (fn.id if isinstance(fn, ast.Name) else "")
            )
            if name == "do_bench":
                issues.append(f"L{node.lineno}: direct do_bench() call (use engine tournament)")
            elif name in ("write_text", "write_bytes", "dump"):
                issues.append(f"L{node.lineno}: direct file write {name}() (use engine/_io)")
    if vendor_file in ("amd.py", "nvidia.py"):
        issues.extend(_autotune_vendor_isolation_violations(tree, vendor_file))
    return issues


def _autotune_subpackage_layout_violations(autotune_root: Path) -> dict[str, list[str]]:
    """Enforce canonical ``__init__.py``/``amd.py``/``nvidia.py``/``_*.py`` subpackage layout."""
    allowed_subpkg_files = {"__init__.py", "amd.py", "nvidia.py"}
    offenders: dict[str, list[str]] = {}
    for entry in sorted(autotune_root.iterdir()):
        if not entry.is_dir() or entry.name == "__pycache__":
            continue
        rel_dir = entry.relative_to(_REPO_ROOT).as_posix()
        dir_issues: list[str] = []
        if entry.name.startswith("_"):
            dir_issues.append("autotune subpackage directory must not start with '_'")
        for child in sorted(entry.iterdir()):
            if child.name == "__pycache__":
                continue
            if child.is_dir():
                dir_issues.append(f"unexpected nested directory {child.name!r}")
            elif (
                child.suffix == ".py"
                and child.name not in allowed_subpkg_files
                and not child.name.startswith("_")
            ):
                dir_issues.append(
                    f"unexpected subpackage module {child.name!r} "
                    "(only __init__.py, amd.py, nvidia.py, and _*.py helpers are allowed)"
                )
        if dir_issues:
            offenders[rel_dir] = dir_issues
    return offenders


def test_autotune_plugins_follow_model_c_hygiene() -> None:
    """Enforce autotune hygiene: layout, vendor isolation, top-level imports, no kernel exports."""
    assert _autotune_import_hygiene_violations(
        "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    import os\n"
    )
    assert _autotune_import_hygiene_violations("def f():\n    import os\n")
    assert _autotune_import_hygiene_violations("import os\ndef f():\n    return os\n") == []
    assert _autotune_plugin_hygiene_violations('__all__ = ["foo_kernel"]\n')
    assert _autotune_plugin_hygiene_violations(
        "from piper_kernels.ops._linear.convrot.int8._nvidia import tuning\n",
        vendor_file="amd.py",
    )
    assert _autotune_plugin_hygiene_violations(
        "from . import amd\n",
        vendor_file="nvidia.py",
    )
    assert (
        _autotune_plugin_hygiene_violations(
            "from piper_kernels.ops._linear.convrot.int8._amd import tuning\n",
            vendor_file="amd.py",
        )
        == []
    )

    autotune_root = _SCRIPTS_ROOT / "autotune"
    core_files = {
        "engine.py",
        "_io.py",
        "_precompile.py",
        "_registry.py",
        "_space.py",
        "__main__.py",
    }
    offenders = _autotune_subpackage_layout_violations(autotune_root)
    for path in sorted(_iter_python_files(autotune_root)):
        rel = path.relative_to(_REPO_ROOT).as_posix()
        source = _read_text(path)
        if path.name == "__init__.py":
            issues = _vendor_init_docstring_only_violations(source, rel)
        else:
            issues = _autotune_import_hygiene_violations(source, rel)
            if path.name != "__main__.py":
                issues.extend(_public_all_exports_violations(source, filename=rel))
            if not (path.parent == autotune_root and path.name in core_files):
                vendor_file = path.name if path.parent != autotune_root else None
                issues.extend(
                    _autotune_plugin_hygiene_violations(source, rel, vendor_file=vendor_file)
                )
        if issues:
            offenders[rel] = issues

    assert not offenders, (
        "scripts/autotune/ must keep __init__.py docstring-only, keep imports top-level "
        "(no inline imports or TYPE_CHECKING), define explicit public __all__ on every module, "
        "enforce canonical subpackage layout & vendor isolation, never re-export *_kernel "
        f"symbols, and delegate timing/JSON writes to engine.py / _io.py: {offenders}"
    )


_TESTS_ALLOWED_TO_IMPORT_SCRIPTS = frozenset(
    {"tests/test_autotune_engine.py", "tests/test_architecture.py"}
)


def _scripts_import_hits(source: str, filename: str = "<string>") -> list[tuple[int, str]]:
    """Return sorted ``(lineno, module)`` imports referencing ``scripts`` or ``scripts.*``."""
    if "scripts" not in source:
        return []
    tree = _parse_source_ast(source, filename)
    hits: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "scripts" or alias.name.startswith("scripts."):
                    hits.append((node.lineno, alias.name))
        elif (
            isinstance(node, ast.ImportFrom)
            and node.level == 0
            and node.module
            and (node.module == "scripts" or node.module.startswith("scripts."))
        ):
            hits.append((node.lineno, node.module))
    return sorted(hits)


def test_operator_tests_do_not_import_scripts() -> None:
    """Keep operator tests on public APIs & exempt seams (no scripts.* backdoor imports)."""
    assert _scripts_import_hits("from scripts.autotune import qkv_prepare\n") == [
        (1, "scripts.autotune")
    ]
    assert _scripts_import_hits("import scripts\n") == [(1, "scripts")]
    assert _scripts_import_hits("import torch\n") == []

    offenders: dict[str, list[tuple[int, str]]] = {}
    for path in _iter_python_files(_TESTS_ROOT):
        rel = path.relative_to(_REPO_ROOT).as_posix()
        if rel in _TESTS_ALLOWED_TO_IMPORT_SCRIPTS or rel.startswith("tests/autotune/"):
            continue
        hits = _scripts_import_hits(_read_text(path), rel)
        if hits:
            offenders[rel] = hits

    assert not offenders, (
        "Operator tests under tests/ must not import scripts.* (only test_autotune_engine.py, "
        f"test_architecture.py, and tests/autotune/* may import scripts/): {offenders}"
    )


def _find_broken_piper_imports(path: Path) -> list[str]:
    if "piper_kernels" not in _read_text(path):
        return []
    rel = path.relative_to(_REPO_ROOT).as_posix()
    tree = _parse_file_ast(path)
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
    rocm_tree = _parse_file_ast(rocm_script)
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
        or (selector and f"def {selector}" not in _read_text(target_path))
    ]
    assert not missing_targets, (
        f"Stale test targets in scripts/run_rocm_regressions.py _SUITE: {missing_targets}"
    )


def test_no_torchao_imports_in_src_or_portable_tests() -> None:
    """Keep src/, tests/attention/, and tests/triton/ strictly free of torchao imports."""
    roots = (_SRC_ROOT, _TESTS_ROOT / "attention", _TESTS_ROOT / "triton")
    offenders: list[str] = []
    for root in roots:
        for path in _iter_python_files(root):
            if "torchao" not in _read_text(path):
                continue
            tree = _parse_file_ast(path)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name == "torchao" or alias.name.startswith("torchao."):
                            offenders.append(f"{path.relative_to(_REPO_ROOT)}:{node.lineno}")
                elif (
                    isinstance(node, ast.ImportFrom)
                    and node.module
                    and (node.module == "torchao" or node.module.startswith("torchao."))
                ):
                    offenders.append(f"{path.relative_to(_REPO_ROOT)}:{node.lineno}")
    assert not offenders, f"Unexpected torchao imports: {offenders}"
