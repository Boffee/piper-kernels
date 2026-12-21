"""Public API snapshot, VERSIONING.md, Markdown links, and scripts/autotune hygiene checks."""

from __future__ import annotations

import ast
import dataclasses
import difflib
import importlib
import importlib.util
import inspect
import os
import re
import sys
import textwrap
import types
import typing
from pathlib import Path

import pytest
import torch

from . import __main__ as arch_cli
from ._helpers import (
    ARCHITECTURE_TESTS_DIR,
    PUBLIC_PACKAGE_INITS,
    REPO_ROOT,
    SCRIPTS_ROOT,
    TESTS_ROOT,
    inline_import_hits,
    is_type_checking_guard,
    iter_python_files,
    parse_file_ast,
    parse_literal_all,
    parse_source_ast,
    public_all_exports_violations,
    read_text,
    vendor_init_docstring_only_violations,
)
from ._report import (
    ARCHITECTURE_DOC_PATH,
    _transitive_reduction,
    format_xray_report,
    render_architecture_doc,
)
from .test_containment import REGISTERED_CUSTOM_OPS

_PUBLIC_API_SNAPSHOT_PATH = TESTS_ROOT / "public_api_snapshot.txt"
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


# ---------------------------------------------------------------------------
# Public API snapshot & naming conventions
# ---------------------------------------------------------------------------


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
        res = f"Literal[{', '.join(repr(arg) for arg in typing.get_args(ann))}]"
    elif origin is not None:
        res = (
            f"{_format_annotation(origin)}"
            f"[{', '.join(_format_annotation(arg) for arg in typing.get_args(ann))}]"
        )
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
    ret = (
        f" -> {_format_annotation(sig.return_annotation)}"
        if sig.return_annotation is not inspect.Signature.empty
        else ""
    )
    return f"({', '.join(parts)}){ret}"


def _render_class_api(name: str, cls: type) -> list[str]:
    bases = [base.__name__ for base in cls.__bases__ if base is not object]
    base_str = f"({', '.join(bases)})" if bases else ""
    out = [f"class {name}{base_str}:"]
    annotations = {k: v for k, v in inspect.get_annotations(cls).items() if not k.startswith("_")}
    members: list[str] = [f"  field {k}: {_format_annotation(v)}" for k, v in annotations.items()]
    dc_fields = (
        {f.name for f in dataclasses.fields(cls)} if dataclasses.is_dataclass(cls) else frozenset()
    )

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
        elif mname in dc_fields:
            continue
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
        for init_rel in PUBLIC_PACKAGE_INITS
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
        lines.append(
            f"module {sym} -> {obj.__name__}"
            if isinstance(obj, types.ModuleType)
            else f"reexport {sym} -> {domain_owner[id(obj)]}"
        )
    lines.append("")
    lines.append("[custom_ops]")
    for op_name in sorted(REGISTERED_CUSTOM_OPS):
        namespace, name = op_name.split("::", 1)
        packet = getattr(getattr(torch.ops, namespace), name)
        lines.append(str(packet.default._schema))
    return "\n".join(lines) + "\n"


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


def test_public_api_and_custom_op_schemas_match_snapshot() -> None:
    """Catch accidental public signature or custom_op schema drift via a checked-in snapshot."""
    actual = _render_public_api_snapshot()
    if os.environ.get("UPDATE_API_SNAPSHOT") == "1":
        _PUBLIC_API_SNAPSHOT_PATH.write_text(actual, encoding="utf-8", newline="\n")
    assert _PUBLIC_API_SNAPSHOT_PATH.exists(), (
        f"Missing {_PUBLIC_API_SNAPSHOT_PATH}. Generate with: "
        "UPDATE_API_SNAPSHOT=1 uv run pytest tests/architecture"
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
            "Public API or custom_op schema drift detected! If intentional, regenerate with:\n"
            f"  UPDATE_API_SNAPSHOT=1 uv run pytest tests/architecture\n\n{diff}"
        )


def test_public_api_signatures_are_self_contained() -> None:
    """Block private parameter/type leaks and unexported type aliases in public APIs."""
    exported: set[str] = set()
    private_param_leaks: list[str] = []
    for init_rel in sorted(PUBLIC_PACKAGE_INITS):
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
    assert not private_param_leaks, f"Private parameter leaks: {sorted(private_param_leaks)}"

    py_snapshot = _render_public_api_snapshot().split("[custom_ops]", 1)[0]
    std_types = {
        "Callable",
        "ClassVar",
        "False",
        "Generator",
        "Iterator",
        "Literal",
        "Mapping",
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
    assert not private_type_leaks, f"Private type leaks: {private_type_leaks}"
    assert not unexported_type_refs, f"Unexported type refs: {unexported_type_refs}"


def test_public_frozen_dataclasses_reject_property_mutation_with_attribute_error() -> None:
    """Ensure frozen public dataclasses raise AttributeError (not TypeError) on property writes.

    Guards against Python 3.14 ``dataclasses(frozen=True, slots=True)`` leaving a stale
    pre-slot class cell in generated ``__setattr__``/``__delattr__``.
    """
    checked = 0
    violations: list[str] = []
    for init_rel in sorted(PUBLIC_PACKAGE_INITS):
        if init_rel == "src/piper_kernels/__init__.py":
            continue
        pkg_name = ".".join(Path(init_rel).relative_to("src").parts[:-1])
        mod = importlib.import_module(pkg_name)
        for sym in sorted(mod.__all__):
            cls = getattr(mod, sym)
            params = getattr(cls, "__dataclass_params__", None)
            if not (
                inspect.isclass(cls) and dataclasses.is_dataclass(cls) and params and params.frozen
            ):
                continue
            props = sorted(
                {
                    k
                    for base in cls.__mro__
                    for k, v in base.__dict__.items()
                    if not k.startswith("_") and isinstance(v, property) and v.fset is None
                }
            )
            if not props:
                continue
            checked += 1
            dummy = object.__new__(cls)
            for prop in props:
                for op_name, fn, args in (
                    (f"{pkg_name}.{sym}.{prop} = ...", setattr, (dummy, prop, None)),
                    (f"del {pkg_name}.{sym}.{prop}", delattr, (dummy, prop)),
                ):
                    try:
                        fn(*args)
                    except AttributeError:
                        pass
                    except Exception as exc:
                        violations.append(f"{op_name} raised {type(exc).__name__}: {exc}")
                    else:
                        violations.append(f"{op_name} did not raise AttributeError")
    assert checked > 0, "Expected at least one public frozen dataclass with read-only @property"
    assert not violations, "Broken public frozen dataclass @property immutability:\n" + "\n".join(
        violations
    )


def test_versioning_md_lists_all_public_packages() -> None:
    """Keep VERSIONING.md compatibility package list synchronized with PUBLIC_PACKAGE_INITS."""
    text = (REPO_ROOT / "VERSIONING.md").read_text(encoding="utf-8")
    documented = set(re.findall(r"`(piper_kernels(?:\.[a-z_][a-z0-9_]*)*)`", text))
    expected = {".".join(Path(p).relative_to("src").parts[:-1]) for p in PUBLIC_PACKAGE_INITS}
    assert documented == expected, (
        f"VERSIONING.md drift: missing={sorted(expected - documented)}, "
        f"extra={sorted(documented - expected)}"
    )


def test_architecture_md_matches_registries_and_xray_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep ARCHITECTURE.md zero-drift with tests/architecture/ and verify CLI & X-Ray."""
    assert _transitive_reduction({"a": {"b", "c"}, "b": {"c"}, "c": set()}) == {
        "a": {"b"},
        "b": {"c"},
        "c": set(),
    }

    expected = render_architecture_doc()
    assert ARCHITECTURE_DOC_PATH.is_file(), (
        "Missing ARCHITECTURE.md. Generate with: uv run python -m tests.architecture --write-doc"
    )
    actual = ARCHITECTURE_DOC_PATH.read_text(encoding="utf-8")
    if actual != expected:
        diff = "".join(
            difflib.unified_diff(
                actual.splitlines(keepends=True),
                expected.splitlines(keepends=True),
                fromfile="ARCHITECTURE.md",
                tofile="rendered from tests/architecture/",
            )
        )
        raise AssertionError(
            "ARCHITECTURE.md is out of date! Regenerate with:\n"
            f"  uv run python -m tests.architecture --write-doc\n\n{diff}"
        )

    assert arch_cli.main(["--check-doc"]) == 0
    stale_doc = tmp_path / "ARCHITECTURE.md"
    stale_doc.write_text("# stale\n", encoding="utf-8")
    monkeypatch.setattr(arch_cli, "ARCHITECTURE_DOC_PATH", stale_doc)
    assert arch_cli.main(["--check-doc"]) == 1

    xray = format_xray_report()
    assert "=== At-a-Glance Structural Scorecard ===" in xray
    assert "=== Restructuring Hotspots ===" in xray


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
                f"{qname}({pname}): offset default must be 0.0/None, got {param.default!r}"
            )
        if (
            qname.endswith(".empty")
            and pname == "device"
            and param.default not in (inspect.Parameter.empty, None)
        ):
            issues.append(f"{qname}(device): .empty() device default must be None")
    return issues


def _snapshot_convention_violations(snapshot: str) -> list[str]:
    issues: list[str] = []
    in_ops = False
    for line in snapshot.splitlines():
        stripped = line.strip()
        if stripped == "[custom_ops]":
            in_ops = True
            continue
        if re.search(r"['\"]none['\"]", stripped, flags=re.IGNORECASE):
            issues.append(f"banned 'none' sentinel in {stripped}")
        if re.search(r"\bactivation_fn\b", stripped):
            issues.append(f"banned 'activation_fn' in {stripped}")
        if in_ops and re.search(
            r"\b(?:norm_)?weight_offset=(?!(?:0(?:\.0?)?|None)(?:[,)]|$))[^,)]+", stripped
        ):
            issues.append(f"non-zero weight_offset default in {stripped}")
    return issues


def test_public_api_conventions() -> None:
    """Enforce zero-allowlist naming and default conventions across public APIs and custom_ops."""

    def _bad_op(x, activation_fn="none", norm_weight_offset=1.0):
        return x, activation_fn, norm_weight_offset

    assert len(_callable_convention_violations("pkg.bad", inspect.signature(_bad_op))) == 4
    assert (
        len(
            _snapshot_convention_violations(
                "def f(a='none')\n[custom_ops]\n"
                'piper_kernels::bad(Tensor x, str activation_fn="none", float weight_offset=0.5)\n'
            )
        )
        == 4
    )

    issues: list[str] = []
    for init_rel in sorted(PUBLIC_PACKAGE_INITS):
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


# ---------------------------------------------------------------------------
# Markdown links, heading anchors & code-in-docs hygiene
# ---------------------------------------------------------------------------

_FENCE_RE = re.compile(r"^[ \t]*(`{3,}|~{3,})(.*)$")
_INLINE_CODE_RE = re.compile(r"(?<!`)(`+)(?!`)(.+?)(?<!`)\1(?!`)")


def _scan_markdown_fences(text: str) -> tuple[list[str], list[tuple[int, str, str]], int | None]:
    """Return ``(prose_lines, [(start_line, lang, dedented_body)], unclosed_line)``."""
    prose: list[str] = []
    blocks: list[tuple[int, str, str]] = []
    fence: tuple[str, int] | None = None
    start_line = 0
    lang = ""
    buf: list[str] = []

    for lineno, line in enumerate(text.splitlines(), start=1):
        if fence is None:
            match = _FENCE_RE.match(line)
            if match and not (match.group(1)[0] == "`" and "`" in match.group(2)):
                marker = match.group(1)
                fence = (marker[0], len(marker))
                start_line = lineno
                info = match.group(2).strip()
                lang = info.split()[0].lower() if info else ""
                buf = []
                prose.append("")
                continue
            prose.append(line)
            continue

        stripped = line.strip()
        if len(stripped) >= fence[1] and set(stripped) == {fence[0]}:
            blocks.append((start_line, lang, textwrap.dedent("\n".join(buf))))
            fence = None
            buf = []
        else:
            buf.append(line)
        prose.append("")

    return prose, blocks, (start_line if fence is not None else None)


def _inline_code_span_text(raw: str) -> str:
    """Normalize a CommonMark inline code span, unwrapping nested backticks if present."""
    span = raw.strip()
    if len(span) >= 2 and span[0] == "`" and span[-1] == "`":
        span = span.strip("`").strip()
    return span


def _markdown_heading_slugs(text: str) -> set[str]:
    prose, _, _ = _scan_markdown_fences(text)
    counts: dict[str, int] = {}
    slugs: set[str] = set()
    for line in prose:
        if hm := re.match(r"^\s*#{1,6}\s+(.+?)\s*$", line):
            raw = (
                re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", hm.group(1))
                .replace("`", "")
                .strip()
                .lower()
            )
            slug = re.sub(r"[^\w\- ]", "", raw).replace(" ", "-")
            seen = counts.get(slug, 0)
            counts[slug] = seen + 1
            slugs.add(slug if seen == 0 else f"{slug}-{seen}")
    return slugs


def _markdown_link_violations(
    md_path: Path, text: str, repo_root: Path, slug_cache: dict[Path, set[str]]
) -> list[str]:
    issues: list[str] = []
    rel_src = md_path.resolve().relative_to(repo_root).as_posix()
    prose, _, _ = _scan_markdown_fences(text)
    cleaned = "\n".join(_INLINE_CODE_RE.sub("", line) for line in prose)
    for match in re.finditer(r"!?\[[^\]]*\]\(([^)]+)\)", cleaned):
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
                slug_cache[resolved] = _markdown_heading_slugs(read_text(resolved))
            if anchor not in slug_cache[resolved]:
                issues.append(f"{rel_src}: missing anchor #{anchor} in {target!r}")
    return issues


def _live_doc_files(repo_root: Path = REPO_ROOT) -> list[Path]:
    """Return non-changelog Markdown files checked for live Python blocks and symbol refs."""
    return sorted(
        {
            *(p for p in repo_root.glob("*.md") if p.name != "CHANGELOG.md"),
            *(repo_root / "docs").rglob("*.md"),
            *(repo_root / "benchmarks").rglob("*.md"),
            *(repo_root / "src").rglob("*.md"),
        }
    )


def _broken_pkg_imports_in_tree(
    tree: ast.AST,
    *,
    rel: str,
    line_offset: int = 0,
    pkg: str = "piper_kernels",
) -> list[str]:
    """Verify every ``import <pkg>...`` / ``from <pkg>... import ...`` resolves via importlib."""
    prefix = f"{pkg}."
    broken: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == pkg or alias.name.startswith(prefix):
                    try:
                        importlib.import_module(alias.name)
                    except Exception as exc:
                        broken.append(f"{rel}:{line_offset + node.lineno}: {alias.name} ({exc})")
        elif (
            isinstance(node, ast.ImportFrom)
            and node.level == 0
            and node.module
            and (node.module == pkg or node.module.startswith(prefix))
        ):
            lineno = line_offset + node.lineno
            try:
                mod = importlib.import_module(node.module)
            except Exception as exc:
                broken.append(f"{rel}:{lineno}: {node.module} ({exc})")
                continue
            for alias in node.names:
                if alias.name == "*" or hasattr(mod, alias.name):
                    continue
                try:
                    importlib.import_module(f"{node.module}.{alias.name}")
                except Exception as exc:
                    broken.append(f"{rel}:{lineno}: {node.module}.{alias.name} ({exc})")
    return broken


def _expand_backtick_ref_targets(span: str, *, pkg: str) -> list[str]:
    brace_re = re.compile(rf"^({re.escape(pkg)}(?:\.[A-Za-z_][A-Za-z0-9_]*)*)\.\{{([^}}]+)\}}$")
    if brace := brace_re.match(span):
        prefix = brace.group(1)
        items = [part.strip() for part in brace.group(2).split(",")]
        if items and all(item.isidentifier() for item in items):
            return [f"{prefix}.{item}" for item in items]
        return []
    head = span.split("(", 1)[0].strip().removesuffix(".*")
    if head == pkg:
        return []
    parts = head.split(".")
    return [head] if all(part.isidentifier() for part in parts) else []


def _resolve_pkg_target(target: str) -> str | None:
    """Resolve a dotted ``pkg.submod[.Symbol[.attr]]`` path via importlib, returning error text."""
    parts = target.split(".")
    mod_len = 0
    for length in range(1, len(parts) + 1):
        spec = importlib.util.find_spec(".".join(parts[:length]))
        if spec is None:
            break
        mod_len = length
        if spec.submodule_search_locations is None:
            break
    if mod_len == 0:
        return f"unknown module {target!r}"
    try:
        obj: object = importlib.import_module(".".join(parts[:mod_len]))
    except Exception as exc:
        return f"failed to import {'.'.join(parts[:mod_len])!r} ({exc})"
    for attr in parts[mod_len:]:
        if not hasattr(obj, attr):
            return f"missing attribute {attr!r}"
        obj = getattr(obj, attr)
    return None


def _doc_code_and_ref_violations(
    doc_path: Path,
    *,
    repo_root: Path,
    pkg: str = "piper_kernels",
) -> list[str]:
    """Verify fenced Python blocks and inline ``<pkg>.*`` code spans in one pass."""
    rel = doc_path.resolve().relative_to(repo_root.resolve()).as_posix()
    prose, blocks, unclosed = _scan_markdown_fences(read_text(doc_path))
    errors = [f"{rel}:{unclosed}: unclosed fenced code block"] if unclosed is not None else []

    for start_line, lang, content in blocks:
        if lang not in ("python", "py"):
            continue
        try:
            tree = ast.parse(content, filename=f"{rel}:{start_line}")
        except SyntaxError as exc:
            errors.append(f"{rel}:{start_line + (exc.lineno or 1)}: Python syntax error: {exc.msg}")
            continue
        errors.extend(_broken_pkg_imports_in_tree(tree, rel=rel, line_offset=start_line, pkg=pkg))

    prefix = f"{pkg}."
    for lineno, line in enumerate(prose, start=1):
        for match in _INLINE_CODE_RE.finditer(line):
            span = _inline_code_span_text(match.group(2))
            if not span.startswith(prefix):
                continue
            for target in _expand_backtick_ref_targets(span, pkg=pkg):
                if err := _resolve_pkg_target(target):
                    errors.append(f"{rel}:{lineno}: stale {pkg} reference `{span}` ({err})")
    return errors


def test_markdown_links_and_anchors(tmp_path: Path) -> None:
    """Verify every relative Markdown link and #anchor across repo docs resolves."""
    synth_root = tmp_path.resolve()
    (synth_root / "target.md").write_text("# Foo\n\n## Foo\n", encoding="utf-8")
    sample_doc = synth_root / "sample.md"
    sample_text = (
        "[ok](target.md#foo-1)\n"
        "`` `foo [not-a-link](missing.md) ``\n"
        "```md\n[ignored](missing.md)\n```\n"
        "[bad](missing.md) [bad2](target.md#nope)\n"
        "[multi\nline](missing2.md)\n"
    )
    sample_doc.write_text(sample_text, encoding="utf-8")
    link_issues = _markdown_link_violations(sample_doc, sample_text, synth_root, {})
    assert len(link_issues) == 3
    assert any("missing.md" in err for err in link_issues)
    assert any("#nope" in err for err in link_issues)
    assert any("missing2.md" in err for err in link_issues)

    repo_root = REPO_ROOT.resolve()
    md_files = sorted(
        {
            *_live_doc_files(REPO_ROOT),
            *REPO_ROOT.glob("*.md"),
            *(REPO_ROOT / ".github").rglob("*.md"),
        }
    )
    slug_cache: dict[Path, set[str]] = {}
    issues = [
        issue
        for md_path in md_files
        for issue in _markdown_link_violations(md_path, read_text(md_path), repo_root, slug_cache)
    ]
    assert not issues, f"Broken Markdown links or heading anchors: {issues}"


def test_docs_python_blocks_and_backtick_refs_resolve(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify fenced Python blocks and inline ``piper_kernels.*`` refs stay in sync with src/."""
    pkg = "_doc_hygiene_test_pkg"
    (tmp_path / pkg / "ops").mkdir(parents=True)
    (tmp_path / pkg / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / pkg / "ops" / "__init__.py").write_text(
        "from ._impl import Child, ok\n", encoding="utf-8"
    )
    (tmp_path / pkg / "ops" / "_impl.py").write_text(
        "class Base:\n    def inherited(self) -> None: ...\n"
        "class Child(Base):\n    def run(self) -> None: ...\n"
        "def ok() -> int:\n    return 1\n",
        encoding="utf-8",
    )
    sample = tmp_path / "doc.md"
    sample.write_text(
        f"Valid: `{pkg}.*`, `{pkg}.ops.{{ok, Child}}`, "
        f"`{pkg}.ops.Child.run()`, `{pkg}.ops.Child.inherited()`.\n"
        f"Stale: `{pkg}.ops.ghost`, `{pkg}.ops.Child.missing`, "
        f"`{pkg}.ops.{{ok, nope}}`, `` `{pkg}.ops.nested_ghost` ``.\n"
        f"```python\nfrom {pkg}.ops import ok, ghost\n```\n"
        "```python\ndef broken(:\n```\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()
    try:
        synth_errs = _doc_code_and_ref_violations(sample, repo_root=tmp_path, pkg=pkg)
    finally:
        for mod_name in [m for m in sys.modules if m == pkg or m.startswith(f"{pkg}.")]:
            sys.modules.pop(mod_name, None)

    assert len(synth_errs) == 6
    assert any("ghost" in e and "stale" not in e for e in synth_errs)
    assert any("syntax error" in e for e in synth_errs)
    assert any(f"{pkg}.ops.ghost" in e for e in synth_errs)
    assert any("Child.missing" in e for e in synth_errs)
    assert any("nope" in e for e in synth_errs)
    assert any("nested_ghost" in e for e in synth_errs)

    errors = [
        err
        for doc in _live_doc_files()
        for err in _doc_code_and_ref_violations(doc, repo_root=REPO_ROOT)
    ]
    assert not errors, "\n".join(errors)


# ---------------------------------------------------------------------------
# scripts/ & scripts/autotune/ hygiene
# ---------------------------------------------------------------------------


def _autotune_vendor_isolation_violations(tree: ast.Module, vendor_file: str) -> list[str]:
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
                    issues.append(f"L{node.lineno}: {vendor_file} must not import {alias.name!r}")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            parts = mod.split(".") if mod else []
            names = {a.name for a in node.names}
            cross_src = banned_vendor_mod in parts or banned_vendor_mod in names
            cross_sib = (
                node.level == 1 and (mod == banned_sibling or (not mod and banned_sibling in names))
            ) or (parts[:2] == ["scripts", "autotune"] and banned_sibling in parts[2:])
            if cross_src or cross_sib:
                issues.append(
                    f"L{node.lineno}: {vendor_file} cross-vendor import from {mod or '.'!r}"
                )
    return issues


def _autotune_plugin_hygiene_violations(
    source: str, filename: str = "<string>", *, vendor_file: str | None = None
) -> list[str]:
    tree = parse_source_ast(source, filename)
    names, _ = parse_literal_all(tree)
    issues = [
        f"__all__ must not re-export src kernel {n!r}"
        for n in (names or ())
        if n.endswith("_kernel")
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


def _autotune_subpkg_layout_offenders(autotune_root: Path) -> dict[str, list[str]]:
    allowed_subpkg = {"__init__.py", "amd.py", "nvidia.py"}
    offenders: dict[str, list[str]] = {}
    for entry in sorted(autotune_root.iterdir()):
        if not entry.is_dir() or entry.name == "__pycache__":
            continue
        dir_issues = (
            ["autotune subpackage must not start with '_'"] if entry.name.startswith("_") else []
        )
        for child in sorted(entry.iterdir()):
            if child.name == "__pycache__":
                continue
            if child.is_dir():
                dir_issues.append(f"unexpected nested directory {child.name!r}")
            elif (
                child.suffix == ".py"
                and child.name not in allowed_subpkg
                and not child.name.startswith("_")
            ):
                dir_issues.append(f"unexpected subpackage module {child.name!r}")
        if dir_issues:
            offenders[entry.relative_to(REPO_ROOT).as_posix()] = dir_issues
    return offenders


def test_autotune_plugins_follow_model_c_hygiene() -> None:
    """Enforce autotune hygiene: layout, vendor isolation, top-level imports, no kernel exports."""
    assert _autotune_plugin_hygiene_violations('__all__ = ["foo_kernel"]\n')
    assert _autotune_plugin_hygiene_violations("from . import amd\n", vendor_file="nvidia.py")
    assert (
        _autotune_plugin_hygiene_violations(
            "from piper_kernels.ops._linear.convrot.int8._amd import tuning\n", vendor_file="amd.py"
        )
        == []
    )

    autotune_root = SCRIPTS_ROOT / "autotune"
    core_files = {
        "engine.py",
        "_io.py",
        "_precompile.py",
        "_registry.py",
        "_space.py",
        "__main__.py",
    }
    offenders = _autotune_subpkg_layout_offenders(autotune_root)

    for path in sorted(iter_python_files(autotune_root)):
        rel = path.relative_to(REPO_ROOT).as_posix()
        source = read_text(path)
        if path.name == "__init__.py":
            issues = vendor_init_docstring_only_violations(source, rel)
        else:
            tree = parse_source_ast(source, rel)
            issues = [
                f"L{n.lineno}: TYPE_CHECKING disallowed"
                for n in ast.walk(tree)
                if (isinstance(n, ast.If) and is_type_checking_guard(n))
                or (
                    isinstance(n, ast.ImportFrom)
                    and any(a.name == "TYPE_CHECKING" for a in n.names)
                )
            ]
            issues.extend(
                f"L{ln}: inline import {m!r}" for ln, m in inline_import_hits(source, rel)
            )
            if path.name != "__main__.py":
                issues.extend(public_all_exports_violations(source, filename=rel))
            if not (path.parent == autotune_root and path.name in core_files):
                vendor_file = path.name if path.parent != autotune_root else None
                issues.extend(
                    _autotune_plugin_hygiene_violations(source, rel, vendor_file=vendor_file)
                )
        if issues:
            offenders[rel] = issues
    assert not offenders, f"scripts/autotune/ hygiene violations: {offenders}"


def test_operator_tests_do_not_import_scripts() -> None:
    """Keep operator tests on public APIs & exempt seams (no scripts.* backdoor imports)."""
    offenders: dict[str, list[tuple[int, str]]] = {}
    for path in iter_python_files(TESTS_ROOT):
        rel = path.relative_to(REPO_ROOT).as_posix()
        if (
            path.is_relative_to(ARCHITECTURE_TESTS_DIR)
            or rel == "tests/test_autotune_engine.py"
            or rel.startswith("tests/autotune/")
        ):
            continue
        if "scripts" not in read_text(path):
            continue
        hits = [
            (n.lineno, a.name)
            for n in ast.walk(parse_file_ast(path))
            if isinstance(n, ast.Import)
            for a in n.names
            if a.name == "scripts" or a.name.startswith("scripts.")
        ] + [
            (n.lineno, n.module)
            for n in ast.walk(parse_file_ast(path))
            if isinstance(n, ast.ImportFrom)
            and n.level == 0
            and n.module
            and (n.module == "scripts" or n.module.startswith("scripts."))
        ]
        if hits:
            offenders[rel] = sorted(hits)
    assert not offenders, f"Operator tests must not import scripts.*: {offenders}"


def _broken_piper_imports_in_file(path: Path) -> list[str]:
    if "piper_kernels" not in read_text(path):
        return []
    return _broken_pkg_imports_in_tree(
        parse_file_ast(path), rel=path.relative_to(REPO_ROOT).as_posix()
    )


def test_scripts_imports_and_rocm_suite_resolve() -> None:
    """Ensure scripts/ imports and ROCm regression suite selectors stay in sync."""
    broken = [
        item
        for path in iter_python_files(SCRIPTS_ROOT)
        for item in _broken_piper_imports_in_file(path)
    ]
    assert not broken, f"Broken piper_kernels imports in scripts/: {broken}"

    rocm_tree = parse_file_ast(SCRIPTS_ROOT / "run_rocm_regressions.py")
    suite: tuple[str, ...] = ()
    for node in rocm_tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "_SUITE" for t in node.targets
        ):
            suite = tuple(ast.literal_eval(node.value))
            break
    assert suite, "scripts/run_rocm_regressions.py must define a non-empty _SUITE"
    missing = [
        entry
        for entry in suite
        for rel_p, _, sel in (entry.partition("::"),)
        for target in (REPO_ROOT / rel_p,)
        if not target.exists() or (sel and f"def {sel}" not in read_text(target))
    ]
    assert not missing, f"Stale targets in scripts/run_rocm_regressions.py _SUITE: {missing}"
