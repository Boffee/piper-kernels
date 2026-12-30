"""Declarative role purity specs, positive role import matrix, and L0 @jit purity checks."""

from __future__ import annotations

import ast
import io
import re
import tokenize
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pytest

from ._helpers import (
    ALLOWED_COMPOSITE_FEATURE_EDGES,
    L0_SHARED_MODULES,
    SRC_ROOT,
    all_imports_matching,
    build_src_module_graph,
    device_context_lines,
    feature_owner,
    has_jit_decorator,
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
from .test_archetypes import (
    FOUR_ROLE_EXTRA_PRIVATE_FILES,
    FOUR_ROLE_FEATURES,
    THREE_ROLE_FEATURES,
)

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
        class_suffixes=("ArchTuning",),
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
        forbid_arch_predicates=False,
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
    "common_validation": RoleSpec(
        forbid_triton="all",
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
        "piper_kernels._norm.validation",
        "piper_kernels._validation",
        "piper_kernels.weights.trellis._layout",
    }
)
_OPS_VAL_EXT = frozenset(
    {
        "piper_kernels._validation",
        "piper_kernels._triton.targets",
        "piper_kernels._input_activations",
        "piper_kernels._residual",
        "piper_kernels._norm.validation",
        "piper_kernels.attention._validation",
        "piper_kernels.weights._dispatch",
        "piper_kernels.weights._storage",
        "piper_kernels.weights.trellis._layout",
    }
)
_KERNEL_WEIGHT_EXT = frozenset(
    {
        "piper_kernels.weights._convrot",
        "piper_kernels.weights._convrot.kernels",
        "piper_kernels.weights._convrot.int8",
        "piper_kernels.weights._convrot.int8.kernels",
        "piper_kernels.weights.trellis._decode.kernels",
    }
)

ROLE_IMPORT_RULES: dict[str, RoleImportRule] = {
    "tuning": RoleImportRule(
        contracts_mode="data_only",
        parent_vendor=("_isa",),
        vendor_scope="same_if_vendor",
        external_exact=frozenset({"piper_kernels._tuning", "piper_kernels._triton.targets"}),
    ),
    "contracts": RoleImportRule(
        parent_shared=frozenset({"_launch"}),
        external_exact=_CONTRACTS_EXT,
        parent_feature_suffixes=("._budget", ".contracts"),
        composite_suffixes=("._budget", ".contracts"),
    ),
    "planning": RoleImportRule(
        contracts_mode="any",
        external_exact=_CONTRACTS_EXT | {"piper_kernels._tuning"},
        parent_feature_suffixes=("._budget", ".contracts"),
        composite_suffixes=("._budget", ".contracts"),
    ),
    "backend": RoleImportRule(
        own_exact=frozenset({"_planning", "_launch"}),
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
                "piper_kernels._tuning",
                "piper_kernels.weights.trellis._layout",
                "piper_kernels.weights._convrot.int8._packing",
                "piper_kernels.attention._kernels.qk_quantization.int8.sage.reference",
            }
        ),
        external_vendor_exact_tpls=(
            "piper_kernels._triton.{vendor}.accumulator_seed",
            "piper_kernels._triton.{vendor}.grid",
        ),
    ),
    "launch": RoleImportRule(
        own_exact=frozenset({"_launch", "validation"}),
        own_subtrees=("kernels",),
        own_vendor_subtrees=("launch", "kernels"),
        allow_own_extra_subset=frozenset({"_prepared"}),
        contracts_mode="any",
        parent_shared=frozenset({"_launch", "_tiles"}),
        parent_vendor=("_isa", "_gluon_host"),
        vendor_scope="same_if_vendor",
        external_prefixes=(
            "piper_kernels._triton",
            "piper_kernels._input_activations",
            "piper_kernels._residual",
            "piper_kernels._validation",
            "piper_kernels.attention._kernels",
            "piper_kernels.weights._convrot",
            "piper_kernels.weights.trellis",
        ),
        parent_feature_suffixes=(".contracts", ".dispatch"),
        composite_suffixes=(".contracts", ".dispatch"),
        allow_composite_root=True,
    ),
    "shared_kernels": RoleImportRule(
        own_subtrees=("kernels",),
        contracts_mode="all_caps",
        parent_shared=frozenset({"_tiles"}),
        external_exact=_KERNEL_WEIGHT_EXT,
        external_prefixes=("piper_kernels.attention._kernels",),
        external_excluded_suffixes=(".reference",),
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
        external_excluded_suffixes=(".reference",),
        external_vendor_prefix_tpls=("piper_kernels.weights.trellis.{vendor}",),
        allow_l0_pure_jit=True,
        composite_suffixes=(".kernels",),
    ),
    "common_validation": RoleImportRule(
        external_exact=frozenset(
            {
                "piper_kernels._validation",
                "piper_kernels.weights._dispatch",
            }
        ),
    ),
    "validation": RoleImportRule(
        allow_own_extra_private=True,
        allow_three_role_child_contracts=True,
        contracts_mode="any",
        parent_shared=frozenset({"_validation"}),
        external_exact=_OPS_VAL_EXT
        | {
            "piper_kernels.weights._convrot._prepare",
            "piper_kernels.weights._convrot.int8.tensor",
            "piper_kernels.weights._convrot.int8.validation",
            "piper_kernels.weights._convrot.trellis.tensor",
            "piper_kernels.weights._convrot.trellis.validation",
            "piper_kernels.weights._convrot.validation",
        },
        parent_feature_suffixes=(".validation", ".contracts", "._common"),
        composite_suffixes=(".validation", ".contracts", "._common"),
        allow_composite_root=True,
        composite_prefixes=("piper_kernels.attention._projected.convrot",),
    ),
    "ops": RoleImportRule(
        own_exact=frozenset({"validation", "dispatch", "reference"}),
        allow_own_extra_private=True,
        contracts_mode="any",
        parent_shared=frozenset({"_validation"}),
        external_exact=_OPS_VAL_EXT
        | {
            "piper_kernels._triton.grid",
            "piper_kernels.cache._cache",
            "piper_kernels.collectives",
            "piper_kernels.weights._convrot._prepare",
            "piper_kernels.weights._convrot.int8.tensor",
            "piper_kernels.weights._convrot.trellis.tensor",
        },
        parent_feature_suffixes=(".validation", ".contracts"),
        composite_suffixes=(".validation", ".contracts", ".ops", "._budget"),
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
            and _matches_prefix(sub, tuple(f"{vendor}.{s}" for s in rule.own_vendor_subtrees))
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
    extra_files = FOUR_ROLE_EXTRA_PRIVATE_FILES.get(feature_rel, frozenset()) | (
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


def _kernel_exports_issues(tree: ast.Module) -> list[str]:
    names, _ = parse_literal_all(tree)
    if names is None:
        return []
    return [
        f"exported {name!r} in kernels __all__ must end with '_kernel' or be ALL_CAPS"
        for name in names
        if not name.startswith("_") and not (name.isupper() or name.endswith("_kernel"))
    ]


def _check_role_specific_rules(
    source: str,
    tree: ast.Module,
    role: str,
    *,
    vendor: str | None,
    is_entry_module: bool,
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
        issues.extend(_kernel_exports_issues(tree))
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
            f"L{ln}: hardware arch predicate {attr!r} belongs in vendor tuning.py or backend.py"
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
        )
    )
    issues.extend(
        _role_import_violations(role, import_targets, feature_rel=feature_rel, vendor=vendor)
    )
    return issues


# ---------------------------------------------------------------------------
# Feature role audits & L0 @jit purity checks
# ---------------------------------------------------------------------------


_FOUR_ROLE_ROOT_MAP: dict[str, str] = {
    "ops": "ops",
    "validation": "validation",
    "contracts": "contracts",
    "dispatch": "dispatch",
    "kernels": "shared_kernels",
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
        elif len(parts) >= 3 and parts[1] == "launch":
            res = ("launch", v, rel.name == "__init__.py")
        elif len(parts) >= 3 and parts[1] == "kernels":
            res = ("vendor_kernels", v, rel.name == "__init__.py")
        else:
            res = (None, v, False)
        return res
    if len(parts) == 1:
        if rel.stem.endswith("_dispatch"):
            return "dispatch", None, True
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
        for req in ("__init__.py", "backend.py", "tuning.json", "tuning.py"):
            if not (vdir / req).is_file():
                issues.append(f"{vendor}: missing {req}")
        if (vdir / "__init__.py").is_file():
            issues.extend(
                f"{vendor}/__init__.py: {m}"
                for m in vendor_init_docstring_only_violations(
                    read_text(vdir / "__init__.py"), str(vdir / "__init__.py")
                )
            )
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
        is_kernels_pkg = len(rel.parts) == 2 and rel.parts[0] == "kernels"
        role = (
            "shared_kernels"
            if (rel == Path("kernels.py") or is_kernels_pkg)
            else (
                "common_validation"
                if rel == Path("_common.py")
                else (
                    "dispatch"
                    if len(rel.parts) == 1 and rel.stem.endswith("_dispatch")
                    else (
                        rel.stem
                        if len(rel.parts) == 1 and rel.stem in ("ops", "validation", "dispatch")
                        else None
                    )
                )
            )
        )
        if role is None:
            if has_jit_decorator(parse_file_ast(path)):
                issues.append(f"{rel.as_posix()}: contains @jit/@autotune outside kernels")
            continue
        is_entry = (not is_kernels_pkg) or rel.name == "__init__.py"
        issues.extend(
            f"{rel.as_posix()}: {m}"
            for m in _check_role_source(
                read_text(path),
                role,
                feature_rel=feat_rel,
                is_entry_module=is_entry,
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
    assert len(pure_mods) >= 11, f"Expected >= 11 L0 @jit modules, found {sorted(pure_mods)}"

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
            "planning",
            "ops/_moe_router",
            None,
            'def plan(t): return t.supports_pdl\n__all__ = ["plan"]\n',
            set(),
            "hardware arch predicate",
        ),
        (
            "backend",
            "ops/_moe",
            "_nvidia",
            "# pyright: ignore\nimport torch\nimport triton\n",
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
        (
            "validation",
            "ops/_linear",
            None,
            '__all__ = ["v"]\n',
            {"piper_kernels.collectives"},
            "collectives",
        ),
        (
            "validation",
            "ops/_linear",
            None,
            '__all__ = ["v"]\n',
            {"piper_kernels._norm"},
            "_norm",
        ),
        (
            "contracts",
            "attention/_qkv_prepare",
            None,
            '__all__ = ["A"]\n',
            {"piper_kernels._norm"},
            "_norm",
        ),
        (
            "ops",
            "ops/_linear",
            None,
            '__all__ = ["f"]\n',
            {"piper_kernels._norm"},
            "_norm",
        ),
        (
            "common_validation",
            "ops/_linear",
            None,
            '__all__ = ["v"]\n',
            {"piper_kernels.weights._convrot.int8.tensor"},
            "weights._convrot.int8.tensor",
        ),
        (
            "validation",
            "ops/_moe",
            None,
            '__all__ = ["v"]\n',
            {"piper_kernels.weights._convrot._rotation"},
            "weights._convrot._rotation",
        ),
        (
            "validation",
            "attention/_projected/convrot/int8_piper",
            None,
            '__all__ = ["v"]\n',
            {"piper_kernels.attention._projected.convrot._launch"},
            "_launch",
        ),
        (
            "ops",
            "ops/_moe_router",
            None,
            '__all__ = ["f"]\n',
            {"piper_kernels.weights._convrot.reference"},
            "weights._convrot.reference",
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


def test_role_spec_engine_accepts_valid_modules() -> None:
    """Verify valid role modules pass cleanly and L0 purity detector catches regressions."""
    assert (
        _check_role_source(
            'class NvidiaArchTuning: pass\n__all__ = ["NvidiaArchTuning"]\n',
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
            "class NvidiaBackend:\n"
            "    def use_pdl(self, t): return t.supports_pdl or t.supports_tma\n"
            "def make_backend(arch=None): return NvidiaBackend()\n"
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
        '__all__ = ["not_a_kernel_or_const"]\n',
        "vendor_kernels",
        feature_rel="ops/_linear/convrot/int8",
        vendor="_nvidia",
    )
    assert _l0_jit_purity_violations(
        "if TYPE_CHECKING:\n    import torch\ndef host(): device_context(0)\nclass C: pass\n",
        frozenset({"piper_kernels._triton.runtime"}),
        frozenset({"piper_kernels._triton.primitives"}),
    )
