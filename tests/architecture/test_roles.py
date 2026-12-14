"""Closed-world src/ package archetypes, declarative role specs, and tuning-table invariants."""

from __future__ import annotations

import ast
import dataclasses
import functools
import importlib
import io
import re
import sys
import tokenize
import types
import typing
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pytest

from ._helpers import (
    ALLOWED_COMPOSITE_FEATURE_EDGES,
    L0_SHARED_MODULES,
    SRC_ROOT,
    TESTS_ROOT,
    all_imports_matching,
    assert_exact_allowlist,
    build_src_module_graph,
    device_context_lines,
    feature_owner,
    has_jit_decorator,
    has_non_pycache_files,
    is_device_dsl_decorator,
    iter_python_files,
    known_src_modules,
    l0_pure_jit_modules,
    parse_file_ast,
    parse_literal_all,
    parse_source_ast,
    private_feature_target,
    public_all_exports_violations,
    read_text,
    resolve_src_import_targets,
    runtime_imports_matching,
    shared_arch_predicate_hits,
    vendor_init_docstring_only_violations,
)

# ---------------------------------------------------------------------------
# Closed-world src/piper_kernels/ package archetype registries
# ---------------------------------------------------------------------------

FOUR_ROLE_FEATURES: frozenset[str] = frozenset(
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
_FOUR_ROLE_ALLOWED_DIRS: frozenset[str] = frozenset({"_amd", "_nvidia", "kernels"})
_FOUR_ROLE_PUBLIC_FILES: frozenset[str] = frozenset(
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
_FOUR_ROLE_VENDOR_DIRS: frozenset[str] = frozenset({"kernels", "launch", "tuning"})
_FOUR_ROLE_VENDOR_FILES: frozenset[str] = frozenset(
    {"__init__.py", "backend.py", "launch.py", "tuning.json", "tuning.py"}
)

# Tuning-free 3-role features / format routers: rel -> (allowed_subdirs, extra_private_files).
THREE_ROLE_FEATURES: dict[str, tuple[frozenset[str], frozenset[str]]] = {
    "collectives/_collectives": (frozenset(), frozenset()),
    "ops/_ffn": (frozenset(), frozenset()),
    "ops/_conv3d": (frozenset({"convrot"}), frozenset()),
    "ops/_linear": (frozenset({"convrot"}), frozenset({"_splitk.py", "_storage.py"})),
    "attention/_projected": (frozenset({"convrot"}), frozenset({"_pipeline.py"})),
}
_THREE_ROLE_REQUIRED_FILES: frozenset[str] = frozenset(
    {"__init__.py", "ops.py", "validation.py", "dispatch.py"}
)
_THREE_ROLE_OPTIONAL_FILES: frozenset[str] = frozenset({"kernels.py", "reference.py"})

# Remaining non-feature directories under src/piper_kernels/: rel -> (archetype, expected_subdirs).
# File legality is enforced by archetype rules rather than hardcoded toolbox filename snapshots.
PACKAGE_ARCHETYPES: dict[str, tuple[str, frozenset[str]]] = {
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
    ),
    "cache": ("domain_root", frozenset({"_slot_cache"})),
    "collectives": ("domain_root", frozenset({"_collectives"})),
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
    ),
    "weights": ("domain_root", frozenset({"_convrot", "trellis"})),
    "ops/_conv3d/convrot": ("format_namespace", frozenset({"int8"})),
    "ops/_linear/convrot": ("format_namespace", frozenset({"int8", "trellis"})),
    "attention/_kernels/qk_quantization": ("format_namespace", frozenset({"int8"})),
    "attention/_kernels/qk_quantization/int8": ("format_namespace", frozenset({"sage"})),
    "_residual": ("l0_role_toolbox", frozenset()),
    "_rms_norm": ("l0_role_toolbox", frozenset()),
    "_input_activations": ("l0_toolbox", frozenset()),
    "_stochastic_quantization": ("l0_toolbox", frozenset()),
    "_triton": ("l0_toolbox", frozenset({"_amd", "_nvidia"})),
    "_triton/_amd": ("l0_vendor_toolbox", frozenset()),
    "_triton/_nvidia": ("l0_vendor_toolbox", frozenset()),
    "attention/_kernels": (
        "shared_toolbox",
        frozenset({"piper", "qk_quantization", "sparse_piper"}),
    ),
    "attention/_kernels/piper": ("shared_toolbox", frozenset({"_amd", "_nvidia"})),
    "attention/_kernels/piper/_amd": ("shared_vendor_toolbox", frozenset()),
    "attention/_kernels/piper/_nvidia": ("shared_vendor_toolbox", frozenset()),
    "attention/_kernels/qk_quantization/int8/sage": ("shared_toolbox", frozenset()),
    "attention/_kernels/sparse_piper": ("shared_toolbox", frozenset()),
    "attention/_projected/convrot": (
        "shared_toolbox",
        frozenset({"_amd", "_nvidia", "int8_piper", "int8_sparse_piper"}),
    ),
    "attention/_projected/convrot/_amd": ("shared_vendor_toolbox", frozenset()),
    "attention/_projected/convrot/_nvidia": ("shared_vendor_toolbox", frozenset()),
    "weights/_convrot": ("weight_format", frozenset({"int8", "trellis"})),
    "weights/_convrot/int8": ("weight_format", frozenset({"_nvidia"})),
    "weights/_convrot/int8/_nvidia": ("weight_vendor_toolbox", frozenset()),
    "weights/_convrot/trellis": ("weight_format", frozenset()),
    "weights/trellis": ("weight_format", frozenset({"_amd", "_nvidia"})),
    "weights/trellis/_amd": ("weight_vendor_toolbox", frozenset()),
    "weights/trellis/_nvidia": ("weight_vendor_toolbox", frozenset()),
}
_ROOT_EXACT_FILES: frozenset[str] = frozenset(
    {"__init__.py", "_source_hash.py", "_tuning_io.py", "_validation.py", "py.typed"}
)
_L0_ROLE_REQUIRED_FILES: frozenset[str] = frozenset(
    {"__init__.py", "validation.py", "dispatch.py", "kernels.py"}
)
_L0_ROLE_ALLOWED_FILES: frozenset[str] = _L0_ROLE_REQUIRED_FILES | {"reference.py"}

# ---------------------------------------------------------------------------
# Declarative role purity specs & positive per-role import matrix
# ---------------------------------------------------------------------------

_NON_DATA_CONTRACT_SUFFIXES = ("Plan", "Inputs", "Operands", "Backend", "Candidate")
_VENDOR_CLASS_PREFIXES: dict[str, str] = {"_nvidia": "Nvidia", "_amd": "Amd"}
_TYPE_IGNORE_RE = re.compile(r"#\s*(?:pyright\s*:|type\s*:\s*ignore)")
_NOQA_ARG_LIMIT_RE = re.compile(r"\bnoqa\b.*\bPLR091[37]\b")


@dataclass(frozen=True, slots=True)
class RoleSpec:
    forbid_torch: Literal["all", "runtime"] | None = None
    forbid_triton: Literal["all", "runtime"] | None = None
    forbid_jit: bool = True
    forbid_device_context: bool = True
    forbid_arch_predicates: bool = True
    forbid_type_ignore: bool = False
    forbid_untyped_callable: bool = False
    require_public_all: bool = False
    forbid_kernel_reexports: bool = False
    class_suffixes: tuple[str, ...] | None = None


ROLE_SPECS: dict[str, RoleSpec] = {
    "tuning": RoleSpec(
        forbid_torch="all",
        forbid_triton="all",
        forbid_arch_predicates=False,
        require_public_all=True,
        class_suffixes=("Config", "Rule", "Tuning"),
    ),
    "contracts": RoleSpec(
        forbid_torch="runtime",
        forbid_triton="runtime",
        forbid_untyped_callable=True,
        require_public_all=True,
        class_suffixes=("Inputs", "Operands", "Plan", "Backend", "Candidate"),
    ),
    "planning": RoleSpec(
        forbid_torch="runtime",
        forbid_triton="runtime",
        require_public_all=True,
    ),
    "backend": RoleSpec(
        forbid_torch="runtime",
        forbid_triton="runtime",
        forbid_type_ignore=True,
        require_public_all=True,
        class_suffixes=("Backend",),
    ),
    "launch": RoleSpec(
        forbid_device_context=False,
        require_public_all=True,
        forbid_kernel_reexports=True,
        class_suffixes=("Launch",),
    ),
    "shared_kernels": RoleSpec(
        forbid_torch="all",
        forbid_jit=False,
        require_public_all=True,
    ),
    "vendor_kernels": RoleSpec(
        forbid_torch="all",
        forbid_jit=False,
        require_public_all=True,
    ),
    "validation": RoleSpec(
        forbid_triton="all",
        require_public_all=True,
    ),
    "ops": RoleSpec(
        forbid_triton="all",
        require_public_all=True,
    ),
    "dispatch": RoleSpec(
        forbid_device_context=False,
        require_public_all=True,
    ),
}


@dataclass(frozen=True, slots=True)
class RoleImportRule:
    own_exact: frozenset[str] = frozenset()
    own_subtrees: tuple[str, ...] = ()
    own_vendor_subtrees: tuple[str, ...] = ()
    own_vendor_only_exact: frozenset[str] = frozenset()
    allow_own_extra_private: bool = False
    allow_own_extra_subset: frozenset[str] = frozenset()
    allow_three_role_child_contracts: bool = False
    contracts_mode: Literal["any", "data_only", "all_caps"] | None = None
    parent_shared: frozenset[str] = frozenset()
    parent_vendor: tuple[str, ...] = ()
    vendor_scope: Literal["none", "same", "same_if_vendor"] = "none"
    external_exact: frozenset[str] = frozenset()
    external_prefixes: tuple[str, ...] = ()
    external_excluded_suffixes: tuple[str, ...] = ()
    external_vendor_exact_tpls: tuple[str, ...] = ()
    external_vendor_prefix_tpls: tuple[str, ...] = ()
    allow_l0_pure_jit: bool = False
    parent_feature_suffixes: tuple[str, ...] = ()
    composite_suffixes: tuple[str, ...] = ()
    allow_composite_root: bool = False
    composite_prefixes: tuple[str, ...] = ()


_CONTRACTS_EXT = frozenset(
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
_OPS_VAL_EXT = frozenset(
    {
        "piper_kernels._validation",
        "piper_kernels._triton.targets",
        "piper_kernels._input_activations",
        "piper_kernels._residual",
        "piper_kernels._rms_norm",
        "piper_kernels._rms_norm.reference",
        "piper_kernels.attention._validation",
        "piper_kernels.attention._kernels.sparse_piper.layout",
        "piper_kernels.attention._kernels.qk_quantization.int8.sage.reference",
        "piper_kernels.collectives",
        "piper_kernels.weights._dispatch",
        "piper_kernels.weights.trellis._layout",
    }
)
_KERNEL_WEIGHT_EXT = frozenset(
    {
        "piper_kernels.weights._convrot",
        "piper_kernels.weights._convrot.triton",
        "piper_kernels.weights._convrot.int8",
        "piper_kernels.weights._convrot.int8.triton",
        "piper_kernels.weights.trellis._triton",
    }
)

ROLE_IMPORT_RULES: dict[str, RoleImportRule] = {
    "tuning": RoleImportRule(
        own_vendor_subtrees=("tuning",),
        own_vendor_only_exact=frozenset({"_tuning"}),
        contracts_mode="data_only",
        parent_vendor=("_isa",),
        vendor_scope="same_if_vendor",
        external_exact=frozenset({"piper_kernels._tuning_io", "piper_kernels._triton.targets"}),
    ),
    "contracts": RoleImportRule(
        parent_shared=frozenset({"_launch"}),
        external_exact=_CONTRACTS_EXT,
        parent_feature_suffixes=("._splitk", "._budget", ".contracts"),
        composite_suffixes=("._splitk", "._budget", ".contracts"),
    ),
    "planning": RoleImportRule(
        own_exact=frozenset({"_tuning"}),
        contracts_mode="any",
        external_exact=_CONTRACTS_EXT,
        parent_feature_suffixes=("._splitk", "._budget", ".contracts"),
        composite_suffixes=("._splitk", "._budget", ".contracts"),
    ),
    "backend": RoleImportRule(
        own_exact=frozenset({"_tuning", "_planning", "_launch"}),
        own_vendor_subtrees=("tuning", "launch", "kernels"),
        contracts_mode="any",
        parent_shared=frozenset({"_launch", "_tiles"}),
        parent_vendor=("_isa", "_gluon_host"),
        vendor_scope="same",
        external_exact=frozenset(
            {
                "piper_kernels._triton.targets",
                "piper_kernels._triton.runtime",
                "piper_kernels._triton.amd_compiler_workarounds",
                "piper_kernels.weights.trellis._layout",
                "piper_kernels.weights._convrot.int8._packing",
                "piper_kernels.attention._kernels.sparse_piper.layout",
                "piper_kernels.attention._kernels.qk_quantization.int8.sage.reference",
            }
        ),
        external_vendor_exact_tpls=("piper_kernels._triton.{vendor}.grid",),
        parent_feature_suffixes=("._splitk",),
        composite_suffixes=("._splitk",),
    ),
    "launch": RoleImportRule(
        own_exact=frozenset({"_launch", "validation"}),
        own_subtrees=("kernels",),
        own_vendor_subtrees=("launch", "kernels"),
        allow_own_extra_subset=frozenset({"_prepared", "_splitk_reduce"}),
        contracts_mode="any",
        parent_shared=frozenset({"_launch", "_tiles"}),
        parent_vendor=("_isa", "_gluon_host"),
        vendor_scope="same_if_vendor",
        external_prefixes=(
            "piper_kernels._triton",
            "piper_kernels._input_activations",
            "piper_kernels._residual",
            "piper_kernels._rms_norm",
            "piper_kernels._validation",
            "piper_kernels.attention._kernels",
            "piper_kernels.weights._convrot",
            "piper_kernels.weights.trellis",
        ),
        parent_feature_suffixes=(".contracts", ".dispatch", "._splitk"),
        composite_suffixes=(".contracts", ".dispatch", "._splitk"),
        allow_composite_root=True,
    ),
    "shared_kernels": RoleImportRule(
        own_subtrees=("kernels",),
        contracts_mode="all_caps",
        parent_shared=frozenset({"_tiles"}),
        external_exact=_KERNEL_WEIGHT_EXT,
        external_prefixes=("piper_kernels.attention._kernels",),
        external_excluded_suffixes=(".reference", "._grid"),
        allow_l0_pure_jit=True,
        composite_suffixes=(".kernels",),
    ),
    "vendor_kernels": RoleImportRule(
        own_subtrees=("kernels",),
        own_vendor_subtrees=("kernels",),
        contracts_mode="all_caps",
        parent_shared=frozenset({"_tiles"}),
        parent_vendor=("_fragments",),
        vendor_scope="same",
        external_exact=_KERNEL_WEIGHT_EXT,
        external_prefixes=("piper_kernels.attention._kernels",),
        external_excluded_suffixes=(".reference", "._grid"),
        external_vendor_prefix_tpls=("piper_kernels.weights.trellis.{vendor}",),
        allow_l0_pure_jit=True,
        composite_suffixes=(".kernels",),
    ),
    "validation": RoleImportRule(
        allow_own_extra_private=True,
        allow_three_role_child_contracts=True,
        contracts_mode="any",
        parent_shared=frozenset({"_validation", "_output"}),
        external_exact=_OPS_VAL_EXT,
        external_prefixes=("piper_kernels.weights._convrot",),
        parent_feature_suffixes=(".validation", ".contracts", "._splitk"),
        composite_suffixes=(".validation", ".contracts", "._splitk"),
        allow_composite_root=True,
        composite_prefixes=("piper_kernels.attention._projected.convrot",),
    ),
    "ops": RoleImportRule(
        own_exact=frozenset({"validation", "dispatch", "reference"}),
        allow_own_extra_private=True,
        contracts_mode="any",
        parent_shared=frozenset({"_validation"}),
        external_exact=_OPS_VAL_EXT | {"piper_kernels._triton.grid", "piper_kernels.cache._cache"},
        external_prefixes=("piper_kernels.weights._convrot",),
        parent_feature_suffixes=(".validation", ".contracts", "._splitk"),
        composite_suffixes=(".validation", ".contracts", "._splitk", ".ops", "._budget"),
        allow_composite_root=True,
    ),
}


def _matches_prefix(target: str, prefixes: tuple[str, ...]) -> bool:
    return any(target == p or target.startswith(p + ".") for p in prefixes)


def _normalize_import_targets(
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
            has_child = any(
                c.startswith(prefix) and "." not in c[len(prefix) :] for c in module_targets
            )
            has_sym = any(
                o.startswith(prefix) and "." not in o[len(prefix) :] and o not in known_mods
                for o in import_targets
            )
            if has_child and not has_sym:
                continue
            resolved.append((target, None, target))
            continue
        parent, _, leaf = target.rpartition(".")
        if parent in known_mods or parent.endswith(".contracts"):
            resolved.append((parent, leaf, target))
        else:
            resolved.append((target, None, target))
    return resolved


def _is_own_import_allowed(
    rule: RoleImportRule,
    *,
    sub: str,
    sym: str | None,
    vendor: str | None,
    extra_priv: frozenset[str],
    is_three_role: bool,
    is_l0: bool,
) -> bool:
    if is_l0:
        return False
    if sub == "contracts":
        if rule.contracts_mode == "data_only":
            return sym is None or not sym.endswith(_NON_DATA_CONTRACT_SUFFIXES)
        if rule.contracts_mode == "all_caps":
            return sym is None or sym.isupper()
        return rule.contracts_mode == "any"
    return (
        sub in rule.own_exact
        or _matches_prefix(sub, rule.own_subtrees)
        or (
            vendor is not None
            and (
                sub in rule.own_vendor_only_exact
                or _matches_prefix(sub, tuple(f"{vendor}.{s}" for s in rule.own_vendor_subtrees))
            )
        )
        or (
            sub in extra_priv
            and (rule.allow_own_extra_private or sub in rule.allow_own_extra_subset)
        )
        or (rule.allow_three_role_child_contracts and is_three_role and sub.endswith(".contracts"))
    )


def _is_external_import_allowed(
    rule: RoleImportRule,
    *,
    mod: str,
    vendor: str | None,
    is_l0: bool,
    is_parent_feature: bool,
    is_composite: bool,
    dst_top_feature: str | None,
    l0_jit: AbstractSet[str],
) -> bool:
    if rule.vendor_scope == "same" and vendor is None:
        return False
    eff_vendor = None if rule.vendor_scope == "none" else vendor
    vendor_blocked = (
        ("._nvidia" in mod or "._amd" in mod)
        if eff_vendor is None
        else f".{'_amd' if eff_vendor == '_nvidia' else '_nvidia'}" in mod
    )
    if vendor_blocked:
        return False
    if is_l0:
        return mod in ("piper_kernels._validation", "piper_kernels._triton.targets")
    return (
        mod in rule.external_exact
        or (rule.allow_l0_pure_jit and mod in l0_jit)
        or (
            _matches_prefix(mod, rule.external_prefixes)
            and not mod.endswith(rule.external_excluded_suffixes)
        )
        or (
            vendor is not None
            and (
                mod in {t.format(vendor=vendor) for t in rule.external_vendor_exact_tpls}
                or _matches_prefix(
                    mod, tuple(t.format(vendor=vendor) for t in rule.external_vendor_prefix_tpls)
                )
            )
        )
        or (is_parent_feature and mod.endswith(rule.parent_feature_suffixes))
        or (
            is_composite
            and (
                (rule.allow_composite_root and mod == dst_top_feature)
                or (".kernels" in rule.composite_suffixes and ".kernels" in mod)
                or mod.endswith(rule.composite_suffixes)
                or _matches_prefix(mod, rule.composite_prefixes)
            )
        )
    )


def _role_import_violations(
    role: str,
    import_targets: AbstractSet[str],
    *,
    feature_rel: str,
    vendor: str | None = None,
) -> list[str]:
    rule = ROLE_IMPORT_RULES.get(role)
    if rule is None:
        return []
    known = known_src_modules()
    l0_jit = l0_pure_jit_modules()
    feature_mod = "piper_kernels." + feature_rel.replace("/", ".")
    is_l0 = feature_rel in L0_SHARED_MODULES
    is_three_role = feature_rel in THREE_ROLE_FEATURES
    src_top = feature_owner(tuple(feature_rel.split("/")))
    parent_toolbox = (
        "piper_kernels.attention._projected.convrot"
        if feature_rel.startswith("attention/_projected/convrot/int8_")
        else None
    )
    extra_files = _FOUR_ROLE_EXTRA_PRIVATE_FILES.get(feature_rel, frozenset()) | (
        THREE_ROLE_FEATURES[feature_rel][1] if is_three_role else frozenset()
    )
    extra_priv = frozenset(f.removesuffix(".py") for f in extra_files)

    issues: list[str] = []
    for mod, sym, raw in _normalize_import_targets(import_targets, known):
        if mod == feature_mod:
            allowed = False
        elif mod.startswith(feature_mod + "."):
            allowed = _is_own_import_allowed(
                rule,
                sub=mod[len(feature_mod) + 1 :],
                sym=sym,
                vendor=vendor,
                extra_priv=extra_priv,
                is_three_role=is_three_role,
                is_l0=is_l0,
            )
        elif parent_toolbox and (mod == parent_toolbox or mod.startswith(parent_toolbox + ".")):
            psub = "" if mod == parent_toolbox else mod[len(parent_toolbox) + 1 :]
            allowed = psub in rule.parent_shared or (
                vendor is not None and psub in {f"{vendor}.{m}" for m in rule.parent_vendor}
            )
        else:
            dst_top = private_feature_target(tuple(mod.split(".")[1:]))
            allowed = _is_external_import_allowed(
                rule,
                mod=mod,
                vendor=vendor,
                is_l0=is_l0,
                is_parent_feature=(src_top is not None and dst_top == src_top),
                is_composite=(
                    src_top is not None
                    and dst_top is not None
                    and (src_top, dst_top) in ALLOWED_COMPOSITE_FEATURE_EDGES
                ),
                dst_top_feature=dst_top,
                l0_jit=l0_jit,
            )
        if not allowed:
            issues.append(f"disallowed {role} import ({raw})")
    return issues


# ---------------------------------------------------------------------------
# Unified role validator driven by ROLE_SPECS + ROLE_IMPORT_RULES
# ---------------------------------------------------------------------------


def _untyped_callable_lines(tree: ast.Module, source: str) -> list[int]:
    if "Callable" not in source or "..." not in source:
        return []

    def _is_untyped(node: ast.Subscript) -> bool:
        base = node.value
        is_c = (isinstance(base, ast.Name) and base.id == "Callable") or (
            isinstance(base, ast.Attribute) and base.attr == "Callable"
        )
        return (
            is_c
            and isinstance(node.slice, ast.Tuple)
            and bool(node.slice.elts)
            and isinstance(node.slice.elts[0], ast.Constant)
            and node.slice.elts[0].value is Ellipsis
        )

    lines: list[int] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Subscript) and _is_untyped(node):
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
            if any(isinstance(c, ast.Subscript) and _is_untyped(c) for c in ast.walk(inner)):
                lines.append(node.lineno)
    return sorted(lines)


def _backend_contract_issues(tree: ast.Module, vendor: str) -> list[str]:
    issues: list[str] = []
    has_backend = any(
        (
            isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "BACKEND" for t in n.targets)
        )
        or (
            isinstance(n, ast.AnnAssign)
            and isinstance(n.target, ast.Name)
            and n.target.id == "BACKEND"
        )
        for n in tree.body
    )
    if not has_backend:
        issues.append("missing top-level BACKEND singleton")
    if not any(isinstance(n, ast.FunctionDef) and n.name == "make_backend" for n in tree.body):
        issues.append("missing top-level make_backend(arch=None) factory")
    issues.extend(
        f"L{n.lineno}: unexpected public top-level function {n.name!r} (only make_backend allowed)"
        for n in tree.body
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
        and not n.name.startswith("_")
        and n.name != "make_backend"
    )
    names, _ = parse_literal_all(tree)
    if names is not None:
        prefix = _VENDOR_CLASS_PREFIXES[vendor]
        issues.extend(
            f"backend.__all__ must export {req!r}"
            for req in ("BACKEND", "make_backend")
            if req not in names
        )
        cls_names = [n for n in names if n.startswith(prefix) and n.endswith("Backend")]
        if not cls_names:
            issues.append(f"backend.__all__ must export a {prefix}*Backend class")
        issues.extend(
            f"unexpected export {n!r} in backend.__all__"
            for n in names
            if n not in ("BACKEND", "make_backend") and n not in cls_names
        )
    return issues


def _kernel_exports_issues(tree: ast.Module, shared_jit_kernels: AbstractSet[str]) -> list[str]:
    names, _ = parse_literal_all(tree)
    if names is None:
        return []
    issues: list[str] = []
    for name in names:
        if name.startswith("_"):
            continue
        if not (name.isupper() or name.endswith("_kernel")):
            issues.append(
                f"exported {name!r} in kernels __all__ must end with '_kernel' or be ALL_CAPS"
            )
        elif name.endswith("_kernel") and name in shared_jit_kernels:
            issues.append(f"exported vendor kernel {name!r} collides with a shared @jit kernel")
    return issues


def _check_role_specific_rules(
    source: str,
    tree: ast.Module,
    role: str,
    *,
    vendor: str | None,
    is_entry_module: bool,
    shared_jit_kernels: AbstractSet[str],
) -> list[str]:
    issues: list[str] = []
    if role in ("contracts", "backend") and "def supports_target(" in source:
        issues.append("do not define redundant supports_target; use tuning.resolve_arch_tuning")
    if role == "backend" and vendor is not None:
        issues.extend(_backend_contract_issues(tree, vendor))
    if role == "launch" and vendor is not None:
        issues.extend(
            f"L{n.lineno}: redundant vendor prefix/suffix on launcher {n.name!r}"
            for n in tree.body
            if isinstance(n, ast.FunctionDef)
            and not n.name.startswith("_")
            and (n.name.startswith(("nvidia_", "amd_")) or n.name.endswith(("_nvidia", "_amd")))
        )
        issues.extend(
            f"L{tok.start[0]}: PLR0913/PLR0917 suppression in launch.py"
            for tok in tokenize.generate_tokens(io.StringIO(source).readline)
            if tok.type == tokenize.COMMENT and _NOQA_ARG_LIMIT_RE.search(tok.string)
        )
    if role in ("shared_kernels", "vendor_kernels") and is_entry_module:
        issues.extend(_kernel_exports_issues(tree, shared_jit_kernels))
    return issues


def _check_spec_import_and_ast_flags(
    spec: RoleSpec, source: str, tree: ast.Module, filename: str
) -> list[str]:
    issues: list[str] = []
    for pkg, mode in (("torch", spec.forbid_torch), ("triton", spec.forbid_triton)):
        if mode == "all":
            issues.extend(
                f"L{ln}: forbidden {pkg} import ({m})" for ln, m in all_imports_matching(tree, pkg)
            )
        elif mode == "runtime":
            issues.extend(
                f"L{ln}: runtime {pkg} import" for ln in runtime_imports_matching(tree, pkg)
            )
    if spec.forbid_jit and has_jit_decorator(tree):
        issues.append("contains @jit/@autotune decorator outside kernels")
    if spec.forbid_device_context:
        issues.extend(f"L{ln}: references device_context" for ln in device_context_lines(tree))
    if spec.forbid_arch_predicates:
        issues.extend(
            f"L{ln}: hardware arch predicate {attr!r} belongs in tuning/"
            for ln, attr in shared_arch_predicate_hits(source, filename)
        )
    if spec.forbid_type_ignore and any(
        tok.type == tokenize.COMMENT and _TYPE_IGNORE_RE.search(tok.string)
        for tok in tokenize.generate_tokens(io.StringIO(source).readline)
    ):
        issues.append("contains # pyright:/# type: ignore directive")
    if spec.forbid_untyped_callable:
        issues.extend(
            f"L{ln}: untyped Callable[..., ...]" for ln in _untyped_callable_lines(tree, source)
        )
    return issues


def _check_role_source(
    source: str,
    role: str,
    *,
    feature_rel: str,
    vendor: str | None = None,
    is_entry_module: bool = True,
    shared_jit_kernels: AbstractSet[str] = frozenset(),
    import_targets: AbstractSet[str] = frozenset(),
    filename: str = "<string>",
) -> list[str]:
    """Validate one role module against its declarative ``RoleSpec`` and positive import rules."""
    spec = ROLE_SPECS[role]
    tree = parse_source_ast(source, filename)
    issues = _check_spec_import_and_ast_flags(spec, source, tree, filename)
    if spec.require_public_all and is_entry_module:
        issues.extend(public_all_exports_violations(source, filename=filename))
    if spec.forbid_kernel_reexports and is_entry_module:
        names, _ = parse_literal_all(tree)
        issues.extend(
            f"unexpected kernel re-export {n!r} in __all__"
            for n in (names or ())
            if n.endswith("_kernel")
        )
    if spec.class_suffixes is not None:
        vprefix = _VENDOR_CLASS_PREFIXES.get(vendor) if vendor is not None else None
        for node in tree.body:
            if not isinstance(node, ast.ClassDef) or node.name.startswith("_"):
                continue
            if vprefix is not None and not node.name.startswith(vprefix):
                issues.append(
                    f"L{node.lineno}: public {vendor} class {node.name!r} "
                    f"must start with {vprefix!r}"
                )
            if not node.name.endswith(spec.class_suffixes):
                issues.append(
                    f"L{node.lineno}: public {role} class {node.name!r} "
                    f"must end in {spec.class_suffixes}"
                )
    issues.extend(
        _check_role_specific_rules(
            source,
            tree,
            role,
            vendor=vendor,
            is_entry_module=is_entry_module,
            shared_jit_kernels=shared_jit_kernels,
        )
    )
    issues.extend(
        _role_import_violations(role, import_targets, feature_rel=feature_rel, vendor=vendor)
    )
    return issues


# ---------------------------------------------------------------------------
# Closed-world directory & layout validators
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=1)
def _discover_four_role_features() -> typing.Mapping[Path, typing.Mapping[str, str]]:
    features: dict[Path, dict[str, str]] = {}
    for path in sorted(iter_python_files(SRC_ROOT)):
        rel = path.relative_to(SRC_ROOT)
        if rel.name == "tuning.py" and len(rel.parts) >= 2 and rel.parts[-2] in ("_nvidia", "_amd"):
            features.setdefault(Path(*rel.parts[:-2]), {})[rel.parts[-2]] = (
                "piper_kernels." + ".".join((*rel.parts[:-1], "tuning"))
            )
        elif (
            rel.name == "__init__.py"
            and rel.parent.name == "tuning"
            and len(rel.parts) >= 3
            and rel.parts[-3] in ("_nvidia", "_amd")
        ):
            features.setdefault(Path(*rel.parts[:-3]), {})[rel.parts[-3]] = (
                "piper_kernels." + ".".join(rel.parent.parts)
            )
    return types.MappingProxyType({f: types.MappingProxyType(v) for f, v in features.items()})


def _dir_entries(directory: Path) -> tuple[set[str], set[str]]:
    subdirs = {
        c.name
        for c in directory.iterdir()
        if c.is_dir() and c.name != "__pycache__" and has_non_pycache_files(c)
    }
    files = {c.name for c in directory.iterdir() if c.is_file()}
    return subdirs, files


def _check_four_role_leaf_dir(subdirs: set[str], files: set[str]) -> list[str]:
    issues: list[str] = []
    if subdirs:
        issues.append(f"unexpected nested subdirectories {sorted(subdirs)}")
    if "__init__.py" not in files:
        issues.append("missing __init__.py")
    if bad_files := sorted(f for f in files if not f.endswith(".py")):
        issues.append(f"unexpected non-Python files {bad_files}")
    return issues


def _check_four_role_dir(directory: Path, feat_rel: str, feat_path: Path) -> list[str]:
    subdirs, files = _dir_entries(directory)
    parts = directory.relative_to(feat_path).parts
    if not parts:
        allowed_files = (
            _FOUR_ROLE_PUBLIC_FILES
            | _FOUR_ROLE_COMMON_PRIVATE_FILES
            | _FOUR_ROLE_EXTRA_PRIVATE_FILES.get(feat_rel, frozenset())
        )
        issues: list[str] = []
        if bad_dirs := sorted(subdirs - _FOUR_ROLE_ALLOWED_DIRS):
            issues.append(f"unexpected subdirectories {bad_dirs}")
        if bad_files := sorted(files - allowed_files):
            issues.append(f"unexpected files {bad_files}")
        if (directory / "kernels.py").exists() and (directory / "kernels").exists():
            issues.append("define either kernels.py or kernels/, not both")
        return issues
    if len(parts) == 1 and parts[0] in ("_amd", "_nvidia"):
        issues = []
        if bad_dirs := sorted(subdirs - _FOUR_ROLE_VENDOR_DIRS):
            issues.append(f"unexpected {parts[0]} subdirectories {bad_dirs}")
        if bad_files := sorted(files - _FOUR_ROLE_VENDOR_FILES):
            issues.append(f"unexpected {parts[0]} files {bad_files}")
        issues.extend(
            f"{parts[0]}: define either {role}.py or {role}/, not both"
            for role in ("tuning", "launch")
            if (directory / f"{role}.py").exists() and (directory / role).exists()
        )
        return issues
    is_leaf = (len(parts) == 1 and parts[0] == "kernels") or (
        len(parts) == 2
        and parts[0] in ("_amd", "_nvidia")
        and parts[1] in ("kernels", "launch", "tuning")
    )
    return (
        _check_four_role_leaf_dir(subdirs, files)
        if is_leaf
        else ["unexpected nested directory inside 4-role feature"]
    )


def _check_l0_toolbox_files(
    directory: Path, rel: str, archetype: str, files: set[str]
) -> list[str]:
    issues: list[str] = []
    if bad := sorted(f for f in files if not f.endswith(".py")):
        issues.append(f"{archetype}: unexpected non-Python files {bad}")
    for name in sorted(files):
        stem = name.removesuffix(".py")
        if stem.endswith(("_host", "_kernels")):
            issues.append(f"{archetype}: disallowed ad-hoc filename {name!r}")
        if (
            rel == "_triton"
            and name not in ("__init__.py", "amd_compiler_workarounds.py")
            and ("nvidia" in stem.lower() or "amd" in stem.lower())
        ):
            issues.append(f"{archetype}: flat vendor filename {name!r} at _triton/ root")
    if archetype == "l0_vendor_toolbox" and (directory / "__init__.py").is_file():
        issues.extend(
            vendor_init_docstring_only_violations(
                read_text(directory / "__init__.py"), f"{rel}/__init__.py"
            )
        )
    return issues


_EXACT_ARCHETYPE_FILES: dict[str, frozenset[str]] = {
    "root": _ROOT_EXACT_FILES,
    "format_namespace": frozenset({"__init__.py"}),
}


def _check_non_feature_archetype_dir(
    directory: Path, rel: str, archetype: str, expected_subdirs: frozenset[str]
) -> list[str]:
    subdirs, files = _dir_entries(directory)
    issues: list[str] = []
    if subdirs != expected_subdirs:
        issues.append(
            f"{archetype}: subdirectories {sorted(subdirs)} != expected {sorted(expected_subdirs)}"
        )
    if "__init__.py" not in files:
        issues.append(f"{archetype}: missing __init__.py")
    if archetype in _EXACT_ARCHETYPE_FILES:
        expected = _EXACT_ARCHETYPE_FILES[archetype]
        if files != expected:
            issues.append(f"{archetype}: files {sorted(files)} != {sorted(expected)}")
    elif archetype == "domain_root":
        if bad := sorted(
            f for f in files if f != "__init__.py" and not (f.startswith("_") and f.endswith(".py"))
        ):
            issues.append(f"domain_root: unexpected files {bad}")
    elif archetype == "l0_role_toolbox":
        if missing := sorted(_L0_ROLE_REQUIRED_FILES - files):
            issues.append(f"l0_role_toolbox: missing {missing}")
        if bad := sorted(files - _L0_ROLE_ALLOWED_FILES):
            issues.append(f"l0_role_toolbox: unexpected files {bad}")
    elif archetype in ("l0_toolbox", "l0_vendor_toolbox"):
        issues.extend(_check_l0_toolbox_files(directory, rel, archetype, files))
    elif bad := sorted(f for f in files if f != "README.md" and not f.endswith(".py")):
        issues.append(f"{archetype}: unexpected files {bad}")
    return issues


def test_closed_world_src_package_archetypes() -> None:
    """Enforce closed-world archetype coverage for 100% of directories and files in src/."""
    assert_exact_allowlist(
        {p.as_posix() for p in _discover_four_role_features()},
        FOUR_ROLE_FEATURES,
        label="FOUR_ROLE_FEATURES",
        guidance="register every tuned 4-role feature in FOUR_ROLE_FEATURES",
    )
    four_role_paths = {rel: SRC_ROOT / rel for rel in FOUR_ROLE_FEATURES}
    all_dirs = [
        SRC_ROOT,
        *(p for p in sorted(SRC_ROOT.rglob("*")) if p.is_dir() and "__pycache__" not in p.parts),
    ]
    offenders: dict[str, list[str]] = {}
    seen_archetypes: set[str] = set()
    for directory in all_dirs:
        if not has_non_pycache_files(directory):
            continue
        rel = "." if directory == SRC_ROOT else directory.relative_to(SRC_ROOT).as_posix()
        owner_4 = next(
            (
                (r, p)
                for r, p in four_role_paths.items()
                if directory == p or directory.is_relative_to(p)
            ),
            None,
        )
        if owner_4 is not None:
            issues = _check_four_role_dir(directory, *owner_4)
        elif rel in THREE_ROLE_FEATURES:
            exp_subdirs, extra_priv = THREE_ROLE_FEATURES[rel]
            subdirs, files = _dir_entries(directory)
            allowed = _THREE_ROLE_REQUIRED_FILES | _THREE_ROLE_OPTIONAL_FILES | extra_priv
            issues = []
            if subdirs != exp_subdirs:
                issues.append(f"3-role: subdirs {sorted(subdirs)} != {sorted(exp_subdirs)}")
            if missing := sorted(_THREE_ROLE_REQUIRED_FILES - files):
                issues.append(f"3-role: missing {missing}")
            if bad := sorted(files - allowed):
                issues.append(f"3-role: unexpected files {bad}")
        elif rel in PACKAGE_ARCHETYPES:
            seen_archetypes.add(rel)
            issues = _check_non_feature_archetype_dir(directory, rel, *PACKAGE_ARCHETYPES[rel])
        else:
            issues = ["unclassified directory (assign an archetype in test_roles.py)"]
        if issues:
            offenders[rel] = issues

    if stale := sorted(set(PACKAGE_ARCHETYPES) - seen_archetypes):
        offenders["<registry>"] = [f"stale PACKAGE_ARCHETYPES entries: {stale}"]
    assert not offenders, f"Closed-world src/ package archetype violations: {offenders}"


def _shared_feature_jit_kernel_names(feature_dir: Path) -> set[str]:
    names: set[str] = set()
    for path in iter_python_files(feature_dir):
        if any(p in ("_nvidia", "_amd") for p in path.relative_to(feature_dir).parts):
            continue
        for node in parse_file_ast(path).body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and any(
                is_device_dsl_decorator(d) for d in node.decorator_list
            ):
                names.add(node.name)
    return names


_FOUR_ROLE_ROOT_MAP: dict[str, str] = {
    "ops": "ops",
    "validation": "validation",
    "contracts": "contracts",
    "dispatch": "dispatch",
    "kernels": "shared_kernels",
    "_tuning": "tuning",
    "_planning": "planning",
    "_launch": "launch",
}


def _classify_four_role_file(rel: Path) -> tuple[str | None, str | None, bool]:
    """Return ``(role, vendor, is_entry_module)`` for a file inside a 4-role feature."""
    parts = rel.parts
    if parts[0] in ("_amd", "_nvidia"):
        v = parts[0]
        if len(parts) == 2 and rel.stem in ("tuning", "backend", "launch"):
            res: tuple[str | None, str | None, bool] = (rel.stem, v, True)
        elif len(parts) >= 3 and parts[1] in ("tuning", "launch"):
            res = (parts[1], v, rel.name == "__init__.py")
        elif len(parts) >= 3 and parts[1] == "kernels":
            res = ("vendor_kernels", v, rel.name == "__init__.py")
        else:
            res = (None, v, False)
        return res
    if len(parts) == 1:
        return _FOUR_ROLE_ROOT_MAP.get(rel.stem), None, True
    return (
        ("shared_kernels", None, rel.name == "__init__.py")
        if parts[0] == "kernels"
        else (None, None, False)
    )


def _audit_four_role_feature(feature_rel: str) -> list[str]:
    feature_dir = SRC_ROOT / feature_rel
    issues: list[str] = []
    for req in ("ops.py", "validation.py", "contracts.py", "dispatch.py"):
        if not (feature_dir / req).is_file():
            issues.append(f"missing {req}")
    for vendor in ("_amd", "_nvidia"):
        vdir = feature_dir / vendor
        if not vdir.is_dir():
            issues.append(f"missing {vendor}/")
            continue
        for req in ("__init__.py", "backend.py", "tuning.json"):
            if not (vdir / req).is_file():
                issues.append(f"{vendor}: missing {req}")
        if not ((vdir / "tuning.py").is_file() or (vdir / "tuning" / "__init__.py").is_file()):
            issues.append(f"{vendor}: missing tuning.py or tuning/__init__.py")
        if (vdir / "__init__.py").is_file():
            issues.extend(
                f"{vendor}/__init__.py: {m}"
                for m in vendor_init_docstring_only_violations(
                    read_text(vdir / "__init__.py"), str(vdir / "__init__.py")
                )
            )
    shared_jit = _shared_feature_jit_kernel_names(feature_dir)
    for path in iter_python_files(feature_dir):
        rel = path.relative_to(feature_dir)
        role, vendor, is_entry = _classify_four_role_file(rel)
        if role is None:
            if has_jit_decorator(parse_file_ast(path)):
                issues.append(f"{rel.as_posix()}: contains @jit/@autotune outside kernels")
            continue
        file_issues = _check_role_source(
            read_text(path),
            role,
            feature_rel=feature_rel,
            vendor=vendor,
            is_entry_module=is_entry,
            shared_jit_kernels=shared_jit if role == "vendor_kernels" else frozenset(),
            import_targets=resolve_src_import_targets(path),
            filename=path.relative_to(SRC_ROOT).as_posix(),
        )
        issues.extend(f"{rel.as_posix()}: {m}" for m in file_issues)
    return issues


def _audit_three_role_feature(feat_rel: str, four_role_dirs: tuple[Path, ...]) -> list[str]:
    fdir = SRC_ROOT / feat_rel
    issues: list[str] = []
    for path in iter_python_files(fdir):
        if any(path.is_relative_to(fr) for fr in four_role_dirs):
            continue
        rel = path.relative_to(fdir)
        if len(rel.parts) >= 2 and rel.parts[0] == "convrot":
            continue
        role = (
            "shared_kernels"
            if rel == Path("kernels.py")
            else (
                rel.stem
                if len(rel.parts) == 1 and rel.stem in ("ops", "validation", "dispatch")
                else None
            )
        )
        if role is None:
            if has_jit_decorator(parse_file_ast(path)):
                issues.append(f"{rel.as_posix()}: contains @jit/@autotune outside kernels.py")
            continue
        issues.extend(
            f"{rel.as_posix()}: {m}"
            for m in _check_role_source(
                read_text(path),
                role,
                feature_rel=feat_rel,
                is_entry_module=True,
                import_targets=resolve_src_import_targets(path),
                filename=path.relative_to(SRC_ROOT).as_posix(),
            )
        )
    return issues


def test_all_role_modules_satisfy_specs() -> None:
    """Enforce ROLE_SPECS, positive role imports, __all__, and @jit containment repo-wide."""
    offenders: dict[str, list[str]] = {}
    for feat_rel in sorted(FOUR_ROLE_FEATURES):
        if issues := _audit_four_role_feature(feat_rel):
            offenders[feat_rel] = issues

    four_role_dirs = tuple(SRC_ROOT / r for r in FOUR_ROLE_FEATURES)
    for feat_rel in sorted(THREE_ROLE_FEATURES):
        if issues := _audit_three_role_feature(feat_rel, four_role_dirs):
            offenders[feat_rel] = issues

    for top in sorted(L0_SHARED_MODULES):
        val_path = SRC_ROOT / top / "validation.py"
        if val_path.is_file() and (
            issues := _check_role_source(
                read_text(val_path),
                "validation",
                feature_rel=top,
                is_entry_module=False,
                import_targets=resolve_src_import_targets(val_path),
                filename=f"{top}/validation.py",
            )
        ):
            offenders[f"{top}/validation.py"] = issues

    for path in iter_python_files(SRC_ROOT / "attention" / "_kernels"):
        bad_tuning = [
            t
            for t in sorted(resolve_src_import_targets(path))
            if any(p in ("tuning", "_tuning") for p in t.split("."))
        ]
        if bad_tuning:
            offenders[path.relative_to(SRC_ROOT).as_posix()] = [f"imports tuning: {bad_tuning}"]

    assert not offenders, f"Role purity / layout / positive-import violations: {offenders}"


def _l0_jit_purity_violations(
    source: str,
    imported_modules: AbstractSet[str],
    pure_l0_jit: AbstractSet[str],
    filename: str = "<string>",
) -> list[str]:
    tree = parse_source_ast(source, filename)
    issues = [f"L{ln}: forbidden torch import" for ln, _ in all_imports_matching(tree, "torch")]
    issues.extend(f"L{ln}: references device_context" for ln in device_context_lines(tree))
    issues.extend(
        f"L{ln}: hardware arch predicate {attr!r}"
        for ln, attr in shared_arch_predicate_hits(source, filename)
    )
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if not any(is_device_dsl_decorator(d) for d in node.decorator_list):
                issues.append(f"L{node.lineno}: non-@jit host function {node.name!r}")
        elif isinstance(node, ast.ClassDef):
            issues.append(f"L{node.lineno}: class {node.name!r} in L0 @jit module")
    issues.extend(
        f"imports non-@jit internal module {m!r}"
        for m in sorted(imported_modules)
        if m not in pure_l0_jit
    )
    return issues


def test_l0_jit_modules_are_pure_gpu_compute() -> None:
    """Keep Layer 0 @triton.jit / @gluon.jit modules 100% pure GPU compute."""
    adjacency = build_src_module_graph()
    pure_mods = l0_pure_jit_modules()
    assert len(pure_mods) >= 13, f"Expected >= 13 L0 @jit modules, found {sorted(pure_mods)}"

    offenders: dict[str, list[str]] = {}
    for path in iter_python_files(SRC_ROOT):
        rel = path.relative_to(SRC_ROOT)
        if rel.parts[0].removesuffix(".py") not in L0_SHARED_MODULES:
            continue
        if not has_jit_decorator(parse_file_ast(path)):
            continue
        parts = rel.parts[:-1] if rel.name == "__init__.py" else (*rel.parts[:-1], rel.stem)
        mod_name = ".".join(("piper_kernels", *parts))
        if issues := _l0_jit_purity_violations(
            read_text(path), adjacency.get(mod_name, frozenset()), pure_mods, rel.as_posix()
        ):
            offenders[rel.as_posix()] = issues
    assert not offenders, f"Layer 0 @jit purity violations: {offenders}"


# ---------------------------------------------------------------------------
# Live tuning.json table & contract-owned stage vocabulary validation
# ---------------------------------------------------------------------------


def _stage_vocabulary_violations(
    shared_stages: object,
    vendor_declared: typing.Mapping[str, object],
    vendor_fields: typing.Mapping[str, set[str]],
) -> list[str]:
    def _valid(name: object) -> bool:
        return (
            isinstance(name, str)
            and name.isidentifier()
            and name == name.lower()
            and not name.startswith("_")
        )

    if (
        not isinstance(shared_stages, frozenset)
        or not shared_stages
        or not all(_valid(s) for s in shared_stages)
    ):
        return [
            "contracts.SHARED_STAGES must be non-empty frozenset of lowercase identifiers, "
            f"got {shared_stages!r}"
        ]

    issues: list[str] = []
    parsed: dict[str, frozenset[str]] = {}
    for vendor in sorted(vendor_declared):
        declared = vendor_declared[vendor]
        if not isinstance(declared, frozenset) or not all(_valid(s) for s in declared):
            issues.append(
                f"{vendor}: VENDOR_STAGES must be frozenset of lowercase identifiers, "
                f"got {declared!r}"
            )
            continue
        parsed[vendor] = declared
        fields = vendor_fields[vendor]
        if both := shared_stages & declared:
            issues.append(
                f"{vendor}: stages in both SHARED_STAGES and VENDOR_STAGES: {sorted(both)}"
            )
        if undeclared := fields - (shared_stages | declared):
            issues.append(f"{vendor}: undeclared ArchTuning fields {sorted(undeclared)}")
        if stale := declared - fields:
            issues.append(f"{vendor}: stale VENDOR_STAGES not on ArchTuning: {sorted(stale)}")
        if missing := shared_stages - fields:
            issues.append(f"{vendor}: missing SHARED_STAGES on ArchTuning: {sorted(missing)}")

    vendors = sorted(parsed)
    for idx, v1 in enumerate(vendors):
        for v2 in vendors[idx + 1 :]:
            if overlap := parsed[v1] & parsed[v2]:
                issues.append(
                    f"{v1} and {v2} share VENDOR_STAGES {sorted(overlap)}; promote to SHARED_STAGES"
                )
    return issues


def test_all_tuning_tables_satisfy_invariants() -> None:
    """Validate every JSON-backed GPU tuning table, provenance, and resolve_arch_tuning."""
    tuning_io = importlib.import_module("piper_kernels._tuning_io")
    targets_mod = importlib.import_module("piper_kernels._triton.targets")
    target_cls = targets_mod.AcceleratorTarget
    supported_nv = set(targets_mod.SUPPORTED_NVIDIA_ARCHITECTURES)
    supported_amd = set(targets_mod.SUPPORTED_AMD_ARCHITECTURES)
    unlisted = (
        target_cls("cpu", "cpu"),
        *(target_cls("cuda", a) for a in ("sm75", "sm87", "sm90", "sm100", "sm122")),
        *(target_cls("hip", a) for a in ("gfx942", "gfx1100", "gfx1250")),
    )
    for vendors in _discover_four_role_features().values():
        for mod_name in sorted(vendors.values()):
            mod = importlib.import_module(mod_name)
            data_path = getattr(mod, "TUNING_DATA_PATH", None)
            arch_tunings = getattr(mod, "ARCH_TUNINGS", None)
            validator = getattr(mod, "validate_tuning", None)
            resolve_arch = getattr(mod, "resolve_arch_tuning", None)
            assert isinstance(data_path, Path), f"{mod_name}: bad TUNING_DATA_PATH"
            assert data_path.exists(), f"{mod_name}: missing {data_path}"
            assert isinstance(arch_tunings, typing.Mapping), f"{mod_name}: bad ARCH_TUNINGS"
            assert arch_tunings, f"{mod_name}: empty ARCH_TUNINGS"
            assert callable(validator), f"{mod_name}: missing validate_tuning"
            assert callable(resolve_arch), f"{mod_name}: missing resolve_arch_tuning"
            assert not hasattr(mod, "supports_target"), f"{mod_name}: redundant supports_target"

            is_nv = "._nvidia." in mod_name
            allowed_archs = supported_nv if is_nv else supported_amd
            assert set(arch_tunings) <= allowed_archs, f"{mod_name}: non-canonical arch keys"
            other_vendor = target_cls("hip", "gfx1201") if is_nv else target_cls("cuda", "sm120")
            for unsupported in (*unlisted, other_vendor):
                assert resolve_arch(unsupported) is None, (
                    f"{mod_name}: expected None for {unsupported}"
                )
            if is_nv or sys.platform in targets_mod.SUPPORTED_AMD_PLATFORMS:
                backend = "cuda" if is_nv else "hip"
                for arch_name, table in arch_tunings.items():
                    assert resolve_arch(target_cls(backend, arch_name)) is table
            raw_tables = tuning_io.read_raw_tuning_tables(data_path)
            assert set(arch_tunings) == set(raw_tables)
            for arch_name, raw_entry in raw_tables.items():
                prov = raw_entry.get("provenance")
                assert isinstance(prov, dict), f"{data_path}:{arch_name} missing provenance dict"
                assert prov, f"{data_path}:{arch_name} empty provenance"
            for arch_name, table in arch_tunings.items():
                validator(table, arch=arch_name)


def test_four_role_stage_vocabulary() -> None:
    """Verify every 4-role feature owns SHARED_STAGES in contracts.py + disjoint VENDOR_STAGES."""
    offenders: dict[str, list[str]] = {}
    for feature_rel, vendor_mods in sorted(_discover_four_role_features().items()):
        contracts_mod = importlib.import_module(
            "piper_kernels." + ".".join((*feature_rel.parts, "contracts"))
        )
        vendor_declared: dict[str, object] = {}
        vendor_fields: dict[str, set[str]] = {}
        for vendor, mod_name in sorted(vendor_mods.items()):
            mod = importlib.import_module(mod_name)
            vendor_declared[vendor] = getattr(mod, "VENDOR_STAGES", None)
            sample = next(iter(mod.ARCH_TUNINGS.values()))
            vendor_fields[vendor] = {f.name for f in dataclasses.fields(type(sample))}
        if issues := _stage_vocabulary_violations(
            getattr(contracts_mod, "SHARED_STAGES", None), vendor_declared, vendor_fields
        ):
            offenders[feature_rel.as_posix()] = issues
    assert not offenders, f"Stage vocabulary violations: {offenders}"


# ---------------------------------------------------------------------------
# Compact parametrized detector self-tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("role", "feature_rel", "vendor", "source", "targets", "expected_substr"),
    [
        (
            "tuning",
            "attention/_trellis_kv",
            "_nvidia",
            'import torch\n__all__ = ["A"]\n',
            set(),
            "torch",
        ),
        (
            "tuning",
            "attention/_trellis_kv",
            "_nvidia",
            '__all__ = ["A"]\n',
            {"piper_kernels.attention._trellis_kv.contracts.AttentionPlan"},
            "AttentionPlan",
        ),
        (
            "tuning",
            "ops/_linear/convrot/trellis",
            "_amd",
            '__all__ = ["A"]\n',
            {"piper_kernels.ops._linear.convrot.trellis.unrecognized_mod"},
            "unrecognized_mod",
        ),
        (
            "tuning",
            "ops/_linear/convrot/trellis",
            "_amd",
            'class BadSchedule: pass\n__all__ = ["BadSchedule"]\n',
            set(),
            "must end in",
        ),
        (
            "contracts",
            "ops/_moe",
            None,
            'import torch\nimport triton\n__all__ = ["A"]\n',
            {"piper_kernels.ops._moe._tuning"},
            "_tuning",
        ),
        (
            "contracts",
            "ops/_moe",
            None,
            'from collections.abc import Callable\nx: Callable[..., None]\n__all__ = ["x"]\n',
            set(),
            "Callable",
        ),
        (
            "backend",
            "ops/_moe",
            "_nvidia",
            "# pyright: ignore\nimport torch\nimport triton\ndef run(t): return t.supports_tma\n",
            {"piper_kernels.ops._moe.dispatch", "piper_kernels.ops._moe._amd.tuning"},
            "_amd.tuning",
        ),
        (
            "backend",
            "ops/_moe",
            "_nvidia",
            "def make_backend(): pass\nBACKEND = make_backend()\n"
            '__all__ = ["BACKEND", "AmdBackend", "make_backend"]\n',
            set(),
            "Nvidia*Backend",
        ),
        (
            "launch",
            "attention/_trellis_kv",
            "_nvidia",
            "@triton.jit\ndef k(): pass\n"
            "def launch_nvidia(x):  # noqa: PLR0913\n"
            '    return x.supports_pdl\n__all__ = ["k_kernel"]\n',
            {"piper_kernels.attention._trellis_kv._nvidia.tuning"},
            "PLR0913",
        ),
        (
            "launch",
            "ops/_moe",
            None,
            'import torch\n__all__ = ["run"]\n',
            {"piper_kernels.ops._moe._tuning"},
            "_tuning",
        ),
        (
            "vendor_kernels",
            "attention/_trellis_kv",
            "_nvidia",
            "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n"
            '    import torch\n__all__ = ["k_kernel"]\n',
            {"piper_kernels.attention._trellis_kv._nvidia.launch"},
            "torch",
        ),
        (
            "shared_kernels",
            "ops/_conv3d/convrot/int8",
            None,
            '__all__ = ["k_kernel"]\n',
            {"piper_kernels.ops._conv3d.convrot.int8.contracts.ConvolutionPlan"},
            "ConvolutionPlan",
        ),
        (
            "ops",
            "ops/_linear/convrot/int8",
            None,
            'import triton\n__all__ = ["f"]\n',
            {"piper_kernels.ops._linear.convrot.int8._nvidia.backend"},
            "backend",
        ),
        (
            "validation",
            "ops/_moe",
            None,
            '__all__ = ["v"]\n',
            {"piper_kernels.ops._moe.reference"},
            "reference",
        ),
        (
            "validation",
            "ops/_linear/convrot/int8",
            None,
            '__all__ = ["v"]\n',
            {"piper_kernels.ops._linear.convrot.int8.ops"},
            "ops",
        ),
    ],
)
def test_role_spec_engine_rejects_violations(
    role: str,
    feature_rel: str,
    vendor: str | None,
    source: str,
    targets: set[str],
    expected_substr: str,
) -> None:
    issues = _check_role_source(
        source, role, feature_rel=feature_rel, vendor=vendor, import_targets=targets
    )
    assert any(expected_substr in msg for msg in issues), (
        f"Expected {expected_substr!r} in {issues}"
    )


def test_role_spec_engine_accepts_valid_modules_and_catches_layout_bugs(tmp_path: Path) -> None:
    """Verify valid role modules pass cleanly and layout/L0/stage detectors catch regressions."""
    assert (
        _check_role_source(
            'class NvidiaFooConfig: pass\n__all__ = ["NvidiaFooConfig"]\n',
            "tuning",
            feature_rel="ops/_linear/convrot/trellis",
            vendor="_nvidia",
            import_targets={
                "piper_kernels.ops._linear.convrot.trellis.contracts.MAX_MULTI_GEMV_PROJS"
            },
        )
        == []
    )
    assert (
        _check_role_source(
            "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    import torch\n"
            "class NvidiaBackend: pass\ndef make_backend(arch=None): return NvidiaBackend()\n"
            'BACKEND = make_backend()\n__all__ = ["BACKEND", "NvidiaBackend", "make_backend"]\n',
            "backend",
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
    assert _check_role_source(
        '__all__ = ["int8_gemm_kernel"]\n',
        "vendor_kernels",
        feature_rel="ops/_linear/convrot/int8",
        vendor="_nvidia",
        shared_jit_kernels={"int8_gemm_kernel"},
    )
    assert _l0_jit_purity_violations(
        "if TYPE_CHECKING:\n    import torch\ndef host(): device_context(0)\nclass C: pass\n",
        frozenset({"piper_kernels._triton.runtime"}),
        frozenset({"piper_kernels._triton.primitives"}),
    )

    bad_feat = tmp_path / "bad_feat"
    (bad_feat / "_generic").mkdir(parents=True)
    (bad_feat / "_generic" / "__init__.py").write_text("", encoding="utf-8")
    (bad_feat / "_nvidia" / "tuning").mkdir(parents=True)
    (bad_feat / "_nvidia" / "tuning" / "__init__.py").write_text("", encoding="utf-8")
    (bad_feat / "_nvidia" / "tuning.py").write_text("", encoding="utf-8")
    (bad_feat / "triton.py").write_text("", encoding="utf-8")
    (bad_feat / "_random.py").write_text("", encoding="utf-8")
    assert len(_check_four_role_dir(bad_feat, "ops/_bad", bad_feat)) >= 2
    assert any(
        "not both" in m for m in _check_four_role_dir(bad_feat / "_nvidia", "ops/_bad", bad_feat)
    )
    assert vendor_init_docstring_only_violations("from . import backend\n")
    assert _stage_vocabulary_violations(
        frozenset({"gemm"}),
        {"_amd": frozenset({"gemv"}), "_nvidia": frozenset({"gemv"})},
        {"_amd": {"gemv", "gemm"}, "_nvidia": {"gemv", "gemm"}},
    )


# ---------------------------------------------------------------------------
# Positive closed-world kernel file, *_kernel, and @jit helper naming rules
# ---------------------------------------------------------------------------

KERNEL_PREFIXES_BY_OWNER: dict[str, tuple[str, ...]] = {
    "_residual": ("residual_",),
    "_rms_norm": ("rms_norm_",),
    "cache/_slot_cache": ("slot_cache_",),
    "collectives/_collectives": ("collective_",),
    "weights/_convrot/int8": ("convrot_int8_",),
    "weights/_convrot": ("convrot_",),
    "weights/trellis": ("trellis_",),
    "ops/_conv3d/convrot/int8": ("conv3d_int8_",),
    "ops/_hyper_connections": ("hc_", "mhc_"),
    "ops/_linear/convrot/int8": ("int8_",),
    "ops/_linear/convrot/trellis": ("trellis_",),
    "ops/_linear": ("linear_",),
    "ops/_moe": ("moe_",),
    "ops/_moe_router": ("moe_router_",),
    "ops/_recurrent": ("causal_conv1d_", "gdn_", "softplus_decay_gates_"),
    "ops/_sampling": ("sampling_",),
    "attention/_kernels/piper": ("piper_",),
    "attention/_kernels/qk_quantization/int8/sage": ("sage_",),
    "attention/_piper": ("piper_",),
    "attention/_projected/convrot/int8_piper": ("int8_piper_",),
    "attention/_projected/convrot/int8_sparse_piper": ("int8_sparse_piper_",),
    "attention/_qkv_prepare": ("qkv_prepare_",),
    "attention/_sparse_indexer": ("sparse_indexer_",),
    "attention/_sparse_piper": ("sparse_piper_",),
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
def _repo_identifier_index() -> typing.Mapping[Path, frozenset[str]]:
    index: dict[Path, frozenset[str]] = {}
    for root in (SRC_ROOT, TESTS_ROOT):
        for path in iter_python_files(root):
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
    ident_index = _repo_identifier_index()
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
                        "(or be exported / shared cross-module)"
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
    for rel, bad_name, expected in (
        ("attention/_piper/kernels/lse_merge.py", "_piper_bad_kernel", "start with '_'"),
        ("attention/_piper/kernels/lse_merge.py", "piper_foo_triton_kernel", "compiler-dialect"),
        ("attention/_piper/kernels/lse_merge.py", "merge_waves_kernel", "must start with"),
        ("attention/_piper/_amd/kernels/attention.py", "amd_piper_kernel", "_amd_kernel"),
        ("attention/_piper/kernels/lse_merge.py", "piper_x_nvidia_kernel", "vendor prefix/suffix"),
    ):
        issues, _ = _check_kernel_symbol_name(rel, bad_name)
        assert any(expected in msg for msg in issues), f"Expected {expected!r} in {issues}"
