"""Closed-world src/piper_kernels/ package archetypes and directory layout invariants."""

from __future__ import annotations

import ast
import functools
import types
import typing
from pathlib import Path

from ._helpers import (
    SRC_ROOT,
    has_non_pycache_files,
    iter_python_files,
    parse_source_ast,
    read_text,
    vendor_init_docstring_only_violations,
)

# ---------------------------------------------------------------------------
# Closed-world src/piper_kernels/ package archetype registries
# ---------------------------------------------------------------------------

FOUR_ROLE_FEATURES: frozenset[str] = frozenset(
    {
        "attention/_piper",
        "attention/_projected/convrot/int8_piper",
        "attention/_qkv_prepare",
        "attention/_ring_kv",
        "attention/_sparse_indexer",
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
    {"_compile.py", "_launch.py", "_planning.py"}
)
FOUR_ROLE_EXTRA_PRIVATE_FILES: dict[str, frozenset[str]] = {
    "attention/_piper": frozenset({"_budget.py", "_coarse.py", "_prepared.py", "_routing.py"}),
    "attention/_projected/convrot/int8_piper": frozenset({"_config.py"}),
    "attention/_sparse_indexer": frozenset({"_cache.py"}),
    "attention/_trellis_kv": frozenset({"_overlap.py", "_pool.py"}),
    "ops/_hyper_connections": frozenset({"_hc_int8_dispatch.py", "_stream_dispatch.py"}),
    "ops/_moe": frozenset({"_decode_dispatch.py", "_prefill_dispatch.py"}),
    "ops/_recurrent": frozenset({"_conv1d_dispatch.py", "_gdn_chunk_dispatch.py"}),
}
_FOUR_ROLE_VENDOR_DIRS: frozenset[str] = frozenset({"kernels", "launch"})
_FOUR_ROLE_VENDOR_FILES: frozenset[str] = frozenset(
    {"__init__.py", "backend.py", "launch.py", "tuning.json", "tuning.py"}
)

# Tuning-free 3-role features / format routers: rel -> (allowed_subdirs, extra_private_files).
THREE_ROLE_FEATURES: dict[str, tuple[frozenset[str], frozenset[str]]] = {
    "attention/_lse_merge": (frozenset(), frozenset()),
    "collectives/_collectives": (frozenset({"kernels"}), frozenset()),
    "ops/_ffn": (frozenset(), frozenset()),
    "ops/_candidate_selector": (frozenset(), frozenset()),
    "ops/_conv3d": (frozenset({"convrot"}), frozenset()),
    "ops/_dynamic_conv": (frozenset(), frozenset()),
    "ops/_linear": (
        frozenset({"convrot"}),
        frozenset({"_common.py", "_norm_dispatch.py", "_prepare_dispatch.py", "_storage.py"}),
    ),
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
                "_norm",
                "_stochastic_quantization",
                "_triton",
                "_tuning",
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
                "_lse_merge",
                "_piper",
                "_projected",
                "_qkv_prepare",
                "_ring_kv",
                "_sparse_indexer",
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
                "_candidate_selector",
                "_conv3d",
                "_dynamic_conv",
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
    "weights": ("domain_root", frozenset({"_convrot", "_fp8", "_mxfp", "trellis"})),
    "ops/_conv3d/convrot": ("format_namespace", frozenset({"int8"})),
    "ops/_linear/convrot": ("format_namespace", frozenset({"int8", "trellis"})),
    "attention/_kernels/qk_quantization": ("format_namespace", frozenset({"int8"})),
    "attention/_kernels/qk_quantization/int8": ("format_namespace", frozenset({"sage"})),
    "_residual": ("l0_role_toolbox", frozenset()),
    "_norm": ("l0_role_toolbox", frozenset()),
    "_input_activations": ("l0_toolbox", frozenset()),
    "_stochastic_quantization": ("l0_toolbox", frozenset()),
    "_triton": ("l0_toolbox", frozenset({"_amd", "_nvidia"})),
    "_triton/_amd": ("l0_vendor_toolbox", frozenset()),
    "_triton/_nvidia": ("l0_vendor_toolbox", frozenset()),
    "_tuning": ("l0_toolbox", frozenset()),
    "attention/_kernels": (
        "shared_toolbox",
        frozenset({"piper", "qk_quantization"}),
    ),
    "attention/_kernels/piper": ("shared_toolbox", frozenset({"_amd", "_nvidia"})),
    "attention/_kernels/piper/_amd": ("shared_vendor_toolbox", frozenset()),
    "attention/_kernels/piper/_nvidia": ("shared_vendor_toolbox", frozenset()),
    "attention/_kernels/qk_quantization/int8/sage": ("shared_toolbox", frozenset()),
    "attention/_projected/convrot": (
        "shared_toolbox",
        frozenset({"_amd", "_nvidia", "int8_piper"}),
    ),
    "attention/_projected/convrot/_amd": ("shared_vendor_toolbox", frozenset()),
    "attention/_projected/convrot/_nvidia": ("shared_vendor_toolbox", frozenset()),
    "weights/_convrot": ("weight_format", frozenset({"int8", "trellis"})),
    "weights/_convrot/int8": ("weight_format", frozenset({"_amd", "_nvidia", "kernels"})),
    "weights/_convrot/int8/_amd": ("weight_vendor_toolbox", frozenset()),
    "weights/_convrot/int8/_nvidia": ("weight_vendor_toolbox", frozenset()),
    "weights/_convrot/int8/kernels": ("weight_format", frozenset()),
    "weights/_convrot/trellis": ("weight_format", frozenset()),
    "weights/_fp8": ("weight_format", frozenset()),
    "weights/_mxfp": ("weight_format", frozenset()),
    "weights/trellis": ("weight_format", frozenset({"_amd", "_decode", "_encoder", "_nvidia"})),
    "weights/trellis/_amd": ("weight_vendor_toolbox", frozenset()),
    "weights/trellis/_decode": ("weight_format", frozenset()),
    "weights/trellis/_encoder": ("weight_format", frozenset({"_nvidia"})),
    "weights/trellis/_encoder/_nvidia": ("weight_vendor_toolbox", frozenset({"kernels"})),
    "weights/trellis/_encoder/_nvidia/kernels": ("weight_format", frozenset()),
    "weights/trellis/_nvidia": ("weight_vendor_toolbox", frozenset()),
}
_ROOT_EXACT_FILES: frozenset[str] = frozenset(
    {"__init__.py", "_source_hash.py", "_validation.py", "py.typed"}
)
_L0_ROLE_REQUIRED_FILES: frozenset[str] = frozenset(
    {"__init__.py", "validation.py", "dispatch.py", "kernels.py"}
)
_L0_ROLE_ALLOWED_FILES: frozenset[str] = _L0_ROLE_REQUIRED_FILES | {"reference.py"}
_EXACT_ARCHETYPE_FILES: dict[str, frozenset[str]] = {
    "root": _ROOT_EXACT_FILES,
    "format_namespace": frozenset({"__init__.py"}),
}


@functools.lru_cache(maxsize=1)
def four_role_vendor_tuning_modules() -> typing.Mapping[Path, typing.Mapping[str, str]]:
    """Derive ``{feature_rel: {vendor: tuning_mod}}`` directly from closed-world registry."""
    features: dict[Path, typing.Mapping[str, str]] = {}
    for feat_rel in sorted(FOUR_ROLE_FEATURES):
        rel_path = Path(feat_rel)
        features[rel_path] = types.MappingProxyType(
            {
                vendor: "piper_kernels." + ".".join((*rel_path.parts, vendor, "tuning"))
                for vendor in ("_amd", "_nvidia")
            }
        )
    return types.MappingProxyType(features)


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
            | FOUR_ROLE_EXTRA_PRIVATE_FILES.get(feat_rel, frozenset())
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
        if (directory / "launch.py").exists() and (directory / "launch").exists():
            issues.append(f"{parts[0]}: define either launch.py or launch/, not both")
        return issues
    is_leaf = (len(parts) == 1 and parts[0] == "kernels") or (
        len(parts) == 2 and parts[0] in ("_amd", "_nvidia") and parts[1] in ("kernels", "launch")
    )
    return (
        _check_four_role_leaf_dir(subdirs, files)
        if is_leaf
        else ["unexpected nested directory inside 4-role feature"]
    )


def _check_l0_toolbox_files(rel: str, archetype: str, files: set[str]) -> list[str]:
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
    return issues


def _check_non_feature_files(rel: str, archetype: str, files: set[str]) -> list[str]:
    issues: list[str] = []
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
        issues.extend(_check_l0_toolbox_files(rel, archetype, files))
    elif bad := sorted(f for f in files if f != "README.md" and not f.endswith(".py")):
        issues.append(f"{archetype}: unexpected files {bad}")
    return issues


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
    elif archetype.endswith("_vendor_toolbox"):
        issues.extend(
            vendor_init_docstring_only_violations(
                read_text(directory / "__init__.py"), f"{rel}/__init__.py"
            )
        )
    if "tuning.py" in files or "tuning.json" in files:
        issues.append(f"{archetype}: tuned package must be registered in FOUR_ROLE_FEATURES")
    issues.extend(_check_non_feature_files(rel, archetype, files))
    return issues


def _check_three_role_dir(directory: Path, rel: str) -> list[str]:
    exp_subdirs, extra_priv = THREE_ROLE_FEATURES[rel]
    subdirs, files = _dir_entries(directory)
    allowed = _THREE_ROLE_REQUIRED_FILES | _THREE_ROLE_OPTIONAL_FILES | extra_priv
    issues: list[str] = []
    if subdirs != exp_subdirs:
        issues.append(f"3-role: subdirs {sorted(subdirs)} != {sorted(exp_subdirs)}")
    if missing := sorted(_THREE_ROLE_REQUIRED_FILES - files):
        issues.append(f"3-role: missing {missing}")
    if bad := sorted(files - allowed):
        issues.append(f"3-role: unexpected files {bad}")
    if (directory / "kernels.py").exists() and (directory / "kernels").exists():
        issues.append("3-role: define either kernels.py or kernels/, not both")
    return issues


def test_closed_world_src_package_archetypes() -> None:
    """Enforce closed-world archetype coverage for 100% of directories and files in src/."""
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
            issues = _check_three_role_dir(directory, rel)
        elif (
            directory.name == "kernels"
            and (parent_rel := directory.parent.relative_to(SRC_ROOT).as_posix())
            in THREE_ROLE_FEATURES
            and "kernels" in THREE_ROLE_FEATURES[parent_rel][0]
        ):
            issues = _check_four_role_leaf_dir(*_dir_entries(directory))
        elif rel in PACKAGE_ARCHETYPES:
            seen_archetypes.add(rel)
            issues = _check_non_feature_archetype_dir(directory, rel, *PACKAGE_ARCHETYPES[rel])
        else:
            issues = ["unclassified directory (assign an archetype in test_archetypes.py)"]
        if issues:
            offenders[rel] = issues

    if stale := sorted(set(PACKAGE_ARCHETYPES) - seen_archetypes):
        offenders["<registry>"] = [f"stale PACKAGE_ARCHETYPES entries: {stale}"]
    assert not offenders, f"Closed-world src/ package archetype violations: {offenders}"


def test_archetype_layout_detectors_catch_regressions(tmp_path: Path) -> None:
    """Verify archetype layout detectors reject rogue files, dual roles, and unregistered tuning."""
    bad_feat = tmp_path / "bad_feat"
    (bad_feat / "_generic").mkdir(parents=True)
    (bad_feat / "_generic" / "__init__.py").write_text("", encoding="utf-8")
    (bad_feat / "_nvidia" / "tuning").mkdir(parents=True)
    (bad_feat / "_nvidia" / "tuning" / "__init__.py").write_text("", encoding="utf-8")
    (bad_feat / "_nvidia" / "launch").mkdir(parents=True)
    (bad_feat / "_nvidia" / "launch" / "__init__.py").write_text("", encoding="utf-8")
    (bad_feat / "_nvidia" / "launch.py").write_text("", encoding="utf-8")
    (bad_feat / "triton.py").write_text("", encoding="utf-8")
    (bad_feat / "_random.py").write_text("", encoding="utf-8")
    assert len(_check_four_role_dir(bad_feat, "ops/_bad", bad_feat)) >= 2
    nv_issues = _check_four_role_dir(bad_feat / "_nvidia", "ops/_bad", bad_feat)
    assert any("unexpected _nvidia subdirectories" in m for m in nv_issues)
    assert any("not both" in m for m in nv_issues)
    unregistered_tuned = tmp_path / "rogue_vendor"
    unregistered_tuned.mkdir()
    (unregistered_tuned / "__init__.py").write_text("from . import backend\n", encoding="utf-8")
    (unregistered_tuned / "tuning.py").write_text("", encoding="utf-8")
    rogue_issues = _check_non_feature_archetype_dir(
        unregistered_tuned, "weights/trellis/_amd", "weight_vendor_toolbox", frozenset()
    )
    assert any("FOUR_ROLE_FEATURES" in m for m in rogue_issues)
    assert any("docstring-only" in m for m in rogue_issues)
    assert vendor_init_docstring_only_violations("from . import backend\n")
    bad_three = tmp_path / "bad_three"
    (bad_three / "kernels").mkdir(parents=True)
    for fname in ("__init__.py", "ops.py", "validation.py", "dispatch.py", "kernels.py"):
        (bad_three / fname).write_text("", encoding="utf-8")
    (bad_three / "kernels" / "__init__.py").write_text("", encoding="utf-8")
    three_issues = _check_three_role_dir(bad_three, "collectives/_collectives")
    assert any("not both" in m for m in three_issues)


def _init_definition_violations(source: str, filename: str = "<string>") -> list[str]:
    """Return violations for function or class definitions inside ``__init__.py``."""
    tree = parse_source_ast(source, filename)
    return sorted(
        f"{filename}:L{node.lineno}: __init__.py must not define "
        f"{type(node).__name__} {node.name!r}; move implementation into a submodule and re-export"
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    )


def test_init_files_contain_no_definitions() -> None:
    """Keep all src/piper_kernels/ __init__.py files free of function and class definitions."""
    synthetic = _init_definition_violations(
        "def f(): pass\nasync def g(): pass\nclass C: pass\nif True:\n    def h(): pass\n"
    )
    assert len(synthetic) == 4

    violations = [
        issue
        for path in iter_python_files(SRC_ROOT)
        if path.name == "__init__.py"
        for issue in _init_definition_violations(
            read_text(path), path.relative_to(SRC_ROOT).as_posix()
        )
    ]
    assert not violations, "Package __init__.py files must re-export only:\n" + "\n".join(
        violations
    )
