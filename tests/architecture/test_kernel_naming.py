"""Positive closed-world kernel file, profiler *_kernel symbol, and @jit helper naming rules."""

from __future__ import annotations

import ast
import functools
import types
import typing
from pathlib import Path

from ._helpers import (
    L0_SHARED_MODULES,
    SRC_ROOT,
    has_jit_decorator,
    is_device_dsl_decorator,
    iter_python_files,
    parse_file_ast,
    parse_literal_all,
    read_text,
)
from .test_archetypes import FOUR_ROLE_FEATURES

KERNEL_PREFIXES_BY_OWNER: dict[str, tuple[str, ...]] = {
    "_residual": ("residual_",),
    "_rms_norm": ("rms_norm_",),
    "cache/_slot_cache": ("slot_cache_",),
    "collectives/_collectives": ("collective_",),
    "weights/_convrot/int8": ("convrot_int8_",),
    "weights/_convrot": ("convrot_",),
    "weights/trellis": ("trellis_",),
    "ops/_candidate_selector": ("candidate_selector_",),
    "ops/_conv3d/convrot/int8": ("conv3d_int8_",),
    "ops/_dynamic_conv": ("dynamic_conv1d_",),
    "ops/_hyper_connections": ("hc_", "mhc_", "stream_"),
    "ops/_linear/convrot/int8": ("int8_",),
    "ops/_linear/convrot/trellis": ("trellis_",),
    "ops/_linear": ("linear_",),
    "ops/_moe": ("moe_",),
    "ops/_moe_router": ("moe_router_",),
    "ops/_recurrent": ("causal_conv1d_", "gdn_", "softplus_decay_gates_"),
    "ops/_sampling": ("sampling_",),
    "attention/_kernels/qk_quantization/int8/sage": ("sage_",),
    "attention/_lse_merge": ("lse_merge_",),
    "attention/_piper": ("piper_", "sparse_piper_"),
    "attention/_projected/convrot/int8_piper": ("int8_piper_",),
    "attention/_qkv_prepare": ("qkv_prepare_",),
    "attention/_ring_kv": ("ring_kv_",),
    "attention/_sparse_indexer": ("sparse_indexer_",),
    "attention/_trellis_kv": ("trellis_kv_",),
}
_KERNEL_PREFIX_OWNERS_SORTED: tuple[str, ...] = tuple(
    sorted(KERNEL_PREFIXES_BY_OWNER, key=len, reverse=True)
)
_DISALLOWED_KERNEL_FILE_STEMS: frozenset[str] = frozenset(
    {
        "stages",
        "_stages",
        "common",
        "_common",
        "helpers",
        "_helpers",
        "utils",
        "_utils",
        "misc",
        "pipeline",
        "_pipeline",
    }
)
_FLAT_KERNELS_MAX_COUNT = 6
_FLAT_KERNELS_MAX_LINES = 1300


def _kernel_owner_for_rel(rel_posix: str) -> str | None:
    for owner in _KERNEL_PREFIX_OWNERS_SORTED:
        if rel_posix == owner or rel_posix.startswith(owner + "/"):
            return owner
    return None


def _extract_kernel_and_helper_defs(
    tree: ast.Module, *, in_kernel_module: bool
) -> tuple[list[str], list[str]]:
    kernels: list[str] = []
    helpers: list[str] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and any(
            is_device_dsl_decorator(d) for d in node.decorator_list
        ):
            if node.name.endswith("_kernel"):
                kernels.append(node.name)
            else:
                helpers.append(node.name)
        elif in_kernel_module and isinstance(node, ast.Assign):
            kernels.extend(
                t.id for t in node.targets if isinstance(t, ast.Name) and t.id.endswith("_kernel")
            )
        elif (
            in_kernel_module
            and isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id.endswith("_kernel")
        ):
            kernels.append(node.target.id)
    return kernels, helpers


def _check_jit_parameter_casing(tree: ast.Module) -> list[str]:
    issues: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and any(
            is_device_dsl_decorator(d) for d in node.decorator_list
        ):
            params = [
                *node.args.posonlyargs,
                *node.args.args,
                *node.args.kwonlyargs,
                *([] if node.args.vararg is None else [node.args.vararg]),
                *([] if node.args.kwarg is None else [node.args.kwarg]),
            ]
            bad_args = [a.arg for a in params if any(ch.isupper() for ch in a.arg)]
            if bad_args:
                issues.append(
                    f"@jit function {node.name!r} has non-snake_case parameter(s): {bad_args}"
                )
    return issues


def _check_kernel_file_rules(
    rel_posix: str,
    *,
    line_count: int,
    kernel_names: list[str],
    jit_helpers: list[str],
) -> list[str]:
    issues: list[str] = []
    parts = rel_posix.split("/")
    in_four_role = any(rel_posix.startswith(feat + "/") for feat in FOUR_ROLE_FEATURES)
    if in_four_role and len(parts) >= 2 and parts[-2] == "kernels":
        filename = parts[-1]
        if filename == "__init__.py":
            if kernel_names or jit_helpers:
                issues.append("kernels/__init__.py must re-export only (no @jit definitions)")
            return issues
        stem = filename.removesuffix(".py")
        if stem in _DISALLOWED_KERNEL_FILE_STEMS:
            issues.append(f"catch-all kernel filename {filename!r} (use stage/mechanism name)")
        if "triton" in stem or "gluon" in stem:
            issues.append(f"compiler-dialect kernel filename {filename!r} (use mechanism name)")
        if stem == "isa" or stem.startswith("_"):
            if kernel_names:
                issues.append(f"helper/ISA module {filename!r} must not define {kernel_names}")
        elif not kernel_names:
            issues.append(
                f"public stage kernel module {filename!r} defines zero *_kernel functions"
            )
    if parts[-1] in ("triton.py", "_triton.py", "gluon.py"):
        issues.append(
            f"compiler-dialect filename {parts[-1]!r} is disallowed "
            "(use kernels.py / kernels/ and dispatch.py)"
        )
    if parts[-1] == "kernels.py":
        if len(kernel_names) > _FLAT_KERNELS_MAX_COUNT:
            issues.append(
                f"flat kernels.py defines {len(kernel_names)} kernels "
                f"(> {_FLAT_KERNELS_MAX_COUNT}); split into kernels/<stage>.py"
            )
        if line_count > _FLAT_KERNELS_MAX_LINES:
            issues.append(
                f"flat kernels.py has {line_count} lines "
                f"(> {_FLAT_KERNELS_MAX_LINES}); split into kernels/<stage>.py"
            )
    return issues


def _check_kernel_symbol_name(rel_posix: str, name: str) -> tuple[list[str], str | None]:
    issues: list[str] = []
    if name.startswith("_"):
        issues.append(f"profiler-visible kernel {name!r} must not start with '_'")
    if "triton" in name or "gluon" in name:
        issues.append(f"kernel {name!r} must not contain compiler-dialect token ('triton'/'gluon')")
    owner = _kernel_owner_for_rel(rel_posix)
    if owner is None:
        issues.append(f"unmapped kernel owner for {name!r} (register in KERNEL_PREFIXES_BY_OWNER)")
    else:
        prefixes = KERNEL_PREFIXES_BY_OWNER[owner]
        if not name.startswith(prefixes):
            issues.append(f"kernel {name!r} must start with one of {prefixes}")
    parts = rel_posix.split("/")
    vendor = "_nvidia" if "_nvidia" in parts else ("_amd" if "_amd" in parts else None)
    if vendor == "_nvidia":
        if not name.endswith("_nvidia_kernel") or name.startswith("nvidia_") or "_amd" in name:
            issues.append(f"NVIDIA kernel {name!r} must end with '_nvidia_kernel' (no prefix)")
    elif vendor == "_amd":
        if not name.endswith("_amd_kernel") or name.startswith("amd_") or "_nvidia" in name:
            issues.append(f"AMD kernel {name!r} must end with '_amd_kernel' (no prefix)")
    elif name.startswith(("nvidia_", "amd_")) or name.endswith(("_nvidia_kernel", "_amd_kernel")):
        issues.append(f"shared kernel {name!r} must not carry a vendor prefix/suffix")
    return issues, owner


@functools.lru_cache(maxsize=1)
def _src_identifier_index() -> typing.Mapping[Path, frozenset[str]]:
    index: dict[Path, frozenset[str]] = {}
    for path in iter_python_files(SRC_ROOT):
        ids: set[str] = set()
        for node in ast.walk(parse_file_ast(path)):
            if isinstance(node, ast.Name):
                ids.add(node.id)
            elif isinstance(node, ast.Attribute):
                ids.add(node.attr)
            elif isinstance(node, ast.ImportFrom):
                ids.update(alias.name for alias in node.names)
        index[path] = frozenset(ids)
    return types.MappingProxyType(index)


def test_kernel_files_and_jit_symbol_naming() -> None:
    """Enforce positive kernel file naming, profiler *_kernel prefixes, and @jit helper privacy."""
    ident_index = _src_identifier_index()
    offenders: dict[str, list[str]] = {}
    seen_kernels: dict[str, str] = {}
    seen_owners: set[str] = set()

    for path in iter_python_files(SRC_ROOT):
        rel = path.relative_to(SRC_ROOT)
        rel_posix = rel.as_posix()
        tree = parse_file_ast(path)
        source = read_text(path)
        in_kernel_mod = "kernels" in rel.parts or rel.stem == "kernels" or has_jit_decorator(tree)
        kernel_names, jit_helpers = _extract_kernel_and_helper_defs(
            tree, in_kernel_module=in_kernel_mod
        )
        file_issues = _check_kernel_file_rules(
            rel_posix,
            line_count=len(source.splitlines()),
            kernel_names=kernel_names,
            jit_helpers=jit_helpers,
        )
        file_issues.extend(_check_jit_parameter_casing(tree))
        for kname in kernel_names:
            sym_issues, owner = _check_kernel_symbol_name(rel_posix, kname)
            file_issues.extend(sym_issues)
            if owner is not None:
                seen_owners.add(owner)
            if prev := seen_kernels.get(kname):
                file_issues.append(f"duplicate profiler kernel {kname!r} (also in {prev})")
            else:
                seen_kernels[kname] = rel_posix

        if rel.parts[0].removesuffix(".py") not in L0_SHARED_MODULES and jit_helpers:
            exported_all, _ = parse_literal_all(tree)
            exported_set = set(exported_all or ())
            for helper in jit_helpers:
                if helper.startswith("_") or helper in exported_set:
                    continue
                if not any(helper in ids for other, ids in ident_index.items() if other != path):
                    file_issues.append(
                        f"module-local @jit helper {helper!r} must start with '_' "
                        "(or be exported / shared cross-module in src/)"
                    )

        if file_issues:
            offenders[rel_posix] = file_issues

    if stale_owners := sorted(set(KERNEL_PREFIXES_BY_OWNER) - seen_owners):
        offenders["<registry>"] = [f"stale KERNEL_PREFIXES_BY_OWNER entries: {stale_owners}"]
    assert not offenders, f"Kernel file / symbol naming violations: {offenders}"


def test_kernel_naming_detectors_catch_regressions() -> None:
    """Verify kernel file and *_kernel symbol naming detectors reject invalid patterns."""
    assert _check_kernel_file_rules(
        "attention/_trellis_kv/kernels/stages.py",
        line_count=100,
        kernel_names=["trellis_kv_x_kernel"],
        jit_helpers=[],
    )
    assert _check_kernel_file_rules(
        "ops/_moe/_nvidia/kernels/gluon_gemm.py",
        line_count=100,
        kernel_names=["moe_x_nvidia_kernel"],
        jit_helpers=[],
    )
    assert _check_kernel_file_rules(
        "attention/_trellis_kv/_nvidia/kernels/_helpers_extra.py",
        line_count=50,
        kernel_names=["trellis_kv_bad_nvidia_kernel"],
        jit_helpers=[],
    )
    assert _check_kernel_file_rules(
        "attention/_trellis_kv/_nvidia/kernels/decode.py",
        line_count=50,
        kernel_names=[],
        jit_helpers=["_helper"],
    )
    assert _check_kernel_file_rules(
        "weights/_convrot/triton.py",
        line_count=50,
        kernel_names=[],
        jit_helpers=["_helper"],
    )
    for rel, bad_name, expected in (
        ("attention/_lse_merge/kernels.py", "_lse_merge_bad_kernel", "start with '_'"),
        ("attention/_lse_merge/kernels.py", "lse_merge_foo_triton_kernel", "compiler-dialect"),
        ("attention/_lse_merge/kernels.py", "merge_waves_kernel", "must start with"),
        ("attention/_piper/_amd/kernels/attention.py", "amd_piper_kernel", "_amd_kernel"),
        ("attention/_lse_merge/kernels.py", "lse_merge_x_nvidia_kernel", "vendor prefix/suffix"),
    ):
        issues, _ = _check_kernel_symbol_name(rel, bad_name)
        assert any(expected in msg for msg in issues), f"Expected {expected!r} in {issues}"
    bad_param_tree = ast.parse("@triton.jit\ndef k(x_ptr, BLOCK_M: tl.constexpr): pass\n")
    assert _check_jit_parameter_casing(bad_param_tree)
    good_param_tree = ast.parse("@triton.jit\ndef k(x_ptr, block_m: tl.constexpr): pass\n")
    assert not _check_jit_parameter_casing(good_param_tree)
