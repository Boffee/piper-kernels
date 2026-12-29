"""Static AST audit ensuring primary-only PDL kernels never pass ``launch_pdl=True``.

Primary-only PDL producers emit ``griddepcontrol.launch_dependents`` without ever executing
``griddepcontrol.wait`` (directly or via any transitive JIT callee). Launching such a kernel
with ``launch_pdl=True`` lets it start while an unrelated preceding PDL kernel on the stream is
still writing its inputs, causing silent data corruption on Blackwell (SM120/SM121).

Scope: covers unconditionally primary-only kernels and intra-procedural launch kwargs (including
direct ``kernel[grid](...)`` launches and single-hop indirect kernel-forwarding calls).
Conditionally-waiting entry kernels (e.g. ``wait_q_pdl=False``) and cross-module plan-field
kwargs (e.g. ``**plan.prep_kwargs``) are enforced by op-level PTX and GPU race tests.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator
from dataclasses import dataclass

from ._helpers import (
    SRC_ROOT,
    callable_name,
    is_jit_decorator,
    iter_python_files,
    parse_file_ast,
    parse_source_ast,
)

type SymbolRef = tuple[str, str]  # (module_name, symbol_name)
type ImportBinding = tuple[str, str | None]  # (target_module, symbol_name or None for module alias)


@dataclass(frozen=True, slots=True)
class ModuleEntry:
    """Parsed module AST with its display path and package flag."""

    display_path: str
    is_pkg: bool
    tree: ast.Module


@dataclass(frozen=True, slots=True)
class HelperGate:
    """Optional default-``False`` PDL gate parameter on a host launch-options helper."""

    name: str
    pos_index: int | None


def src_module_entries() -> dict[str, ModuleEntry]:
    """Load and parse every Python module under ``src/piper_kernels/``."""
    entries: dict[str, ModuleEntry] = {}
    for path in iter_python_files(SRC_ROOT):
        rel = path.relative_to(SRC_ROOT)
        is_pkg = rel.name == "__init__.py"
        parts = rel.parts[:-1] if is_pkg else (*rel.parts[:-1], rel.stem)
        mod_name = ".".join(("piper_kernels", *parts))
        entries[mod_name] = ModuleEntry(
            display_path=rel.as_posix(),
            is_pkg=is_pkg,
            tree=parse_file_ast(path),
        )
    return entries


def entries_from_sources(sources: dict[str, str]) -> dict[str, ModuleEntry]:
    """Build synthetic ``ModuleEntry`` records from ``{rel_path: source}`` for unit tests."""
    entries: dict[str, ModuleEntry] = {}
    for rel_path, source in sources.items():
        parts = tuple(rel_path.removesuffix(".py").split("/"))
        is_pkg = parts[-1] == "__init__"
        mod_parts = parts[:-1] if is_pkg else parts
        mod_name = ".".join(mod_parts)
        entries[mod_name] = ModuleEntry(
            display_path=rel_path,
            is_pkg=is_pkg,
            tree=parse_source_ast(source, rel_path),
        )
    return entries


def _is_jit_fn(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    return any(is_jit_decorator(dec) for dec in node.decorator_list)


def _is_false_const(expr: ast.expr) -> bool:
    return isinstance(expr, ast.Constant) and expr.value is False


def _is_docstring_stmt(stmt: ast.stmt) -> bool:
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Constant)
        and isinstance(stmt.value.value, str)
    )


def _iter_own_nodes(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> Iterator[ast.AST]:
    """Yield AST nodes belonging to ``fn`` without descending into nested defs or docstrings."""
    body = fn.body[1:] if fn.body and _is_docstring_stmt(fn.body[0]) else fn.body
    stack: list[ast.AST] = list(reversed(body))
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        yield node
        stack.extend(reversed(list(ast.iter_child_nodes(node))))


def _iter_functions(tree: ast.Module) -> Iterator[ast.FunctionDef | ast.AsyncFunctionDef]:
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield node


def _resolve_relative_base(mod_name: str, is_pkg: bool, level: int, module: str | None) -> str:
    if level == 0:
        return module or ""
    pkg_parts = mod_name.split(".") if is_pkg else mod_name.split(".")[:-1]
    up = level - 1
    if up > len(pkg_parts):
        return ""
    prefix = pkg_parts[: len(pkg_parts) - up]
    if module:
        prefix.append(module)
    return ".".join(prefix)


def _build_import_maps(
    entries: dict[str, ModuleEntry],
) -> dict[str, dict[str, ImportBinding]]:
    known = set(entries)
    raw_maps: dict[str, dict[str, ImportBinding]] = {}
    for mod_name, entry in entries.items():
        bindings: dict[str, ImportBinding] = {}
        for stmt in entry.tree.body:
            if isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    local = alias.asname or alias.name.split(".")[0]
                    if alias.name in known:
                        bindings[local] = (alias.name, None)
            elif isinstance(stmt, ast.ImportFrom):
                base = _resolve_relative_base(mod_name, entry.is_pkg, stmt.level, stmt.module)
                for alias in stmt.names:
                    if alias.name == "*":
                        continue
                    local = alias.asname or alias.name
                    submod = f"{base}.{alias.name}" if base else alias.name
                    if submod in known:
                        bindings[local] = (submod, None)
                    elif base in known:
                        bindings[local] = (base, alias.name)
        raw_maps[mod_name] = bindings
    return raw_maps


def _follow_reexport(
    mod_name: str,
    symbol: str,
    local_defs: dict[str, set[str]],
    import_maps: dict[str, dict[str, ImportBinding]],
) -> SymbolRef:
    cur_mod, cur_sym = mod_name, symbol
    seen: set[SymbolRef] = set()
    while (cur_mod, cur_sym) not in seen:
        seen.add((cur_mod, cur_sym))
        if cur_sym in local_defs.get(cur_mod, ()):
            return (cur_mod, cur_sym)
        binding = import_maps.get(cur_mod, {}).get(cur_sym)
        if binding is None or binding[1] is None:
            return (cur_mod, cur_sym)
        cur_mod, cur_sym = binding
    return (cur_mod, cur_sym)


def _resolve_expr_symbol(
    expr: ast.expr,
    mod_name: str,
    local_defs: dict[str, set[str]],
    import_maps: dict[str, dict[str, ImportBinding]],
) -> SymbolRef | None:
    if isinstance(expr, ast.Name):
        return _follow_reexport(mod_name, expr.id, local_defs, import_maps)
    if isinstance(expr, ast.Attribute) and isinstance(expr.value, ast.Name):
        binding = import_maps.get(mod_name, {}).get(expr.value.id)
        if binding is not None and binding[1] is None:
            return _follow_reexport(binding[0], expr.attr, local_defs, import_maps)
    return None


def _collect_primary_only_pdl_kernels(
    entries: dict[str, ModuleEntry],
    local_defs: dict[str, set[str]],
    import_maps: dict[str, dict[str, ImportBinding]],
) -> set[SymbolRef]:
    """Return qualified JIT kernels signaling PDL with no transitive ``gdc_wait``."""
    jit_info: dict[SymbolRef, tuple[bool, bool, set[SymbolRef]]] = {}
    for mod_name, entry in entries.items():
        for fn in _iter_functions(entry.tree):
            if not _is_jit_fn(fn):
                continue
            has_wait = False
            has_launch = False
            callees: set[SymbolRef] = set()
            for node in _iter_own_nodes(fn):
                if isinstance(node, ast.Call):
                    bare = callable_name(node.func)
                    if bare == "gdc_wait":
                        has_wait = True
                    elif bare == "gdc_launch_dependents":
                        has_launch = True
                    ref = _resolve_expr_symbol(node.func, mod_name, local_defs, import_maps)
                    if ref is not None:
                        callees.add(ref)
                elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                    if "griddepcontrol.wait" in node.value:
                        has_wait = True
                    if "griddepcontrol.launch_dependents" in node.value:
                        has_launch = True
            jit_info[(mod_name, fn.name)] = (has_wait, has_launch, callees)

    def _transitive_flags(ref: SymbolRef, seen: set[SymbolRef] | None = None) -> tuple[bool, bool]:
        visited = set() if seen is None else seen
        if ref in visited or ref not in jit_info:
            return False, False
        visited.add(ref)
        wait, launch, callees = jit_info[ref]
        for callee in callees:
            c_wait, c_launch = _transitive_flags(callee, visited)
            wait = wait or c_wait
            launch = launch or c_launch
        return wait, launch

    return {
        ref
        for ref in jit_info
        if ref[1] != "gdc_launch_dependents" and _transitive_flags(ref) == (False, True)
    }


def _helper_gate(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> HelperGate | None:
    pos_args = fn.args.args
    pos_defaults = fn.args.defaults
    offset = len(pos_args) - len(pos_defaults)
    for idx, default in enumerate(pos_defaults):
        arg_name = pos_args[offset + idx].arg
        if arg_name in ("launch_pdl", "use_pdl") and _is_false_const(default):
            return HelperGate(name=arg_name, pos_index=offset + idx)
    for arg, default in zip(fn.args.kwonlyargs, fn.args.kw_defaults, strict=True):
        if (
            arg.arg in ("launch_pdl", "use_pdl")
            and default is not None
            and _is_false_const(default)
        ):
            return HelperGate(name=arg.arg, pos_index=None)
    return None


def _dict_comp_strips_launch_pdl(node: ast.DictComp) -> bool:
    for gen in node.generators:
        for cond in gen.ifs:
            if (
                isinstance(cond, ast.Compare)
                and any(isinstance(op, ast.NotEq) for op in cond.ops)
                and any(
                    isinstance(sub, ast.Constant) and sub.value == "launch_pdl"
                    for sub in ast.walk(cond)
                )
            ):
                return True
    return False


def _helper_call_carries_launch_pdl(
    call: ast.Call,
    gate: HelperGate | None,
    tainted: set[str],
    mod_name: str,
    local_defs: dict[str, set[str]],
    import_maps: dict[str, dict[str, ImportBinding]],
    helpers: dict[SymbolRef, HelperGate | None],
) -> bool:
    if any(
        kw.arg is None
        and _expr_may_carry_launch_pdl(
            kw.value, tainted, mod_name, local_defs, import_maps, helpers
        )
        for kw in call.keywords
    ):
        return True
    if gate is None:
        return True
    if gate.pos_index is not None and len(call.args) > gate.pos_index:
        return not _is_false_const(call.args[gate.pos_index])
    return any(kw.arg == gate.name and not _is_false_const(kw.value) for kw in call.keywords)


def _call_may_carry_launch_pdl(
    expr: ast.Call,
    tainted: set[str],
    mod_name: str,
    local_defs: dict[str, set[str]],
    import_maps: dict[str, dict[str, ImportBinding]],
    helpers: dict[SymbolRef, HelperGate | None],
) -> bool:
    bare = callable_name(expr.func)
    if bare == "dict":
        return any(
            _expr_may_carry_launch_pdl(arg, tainted, mod_name, local_defs, import_maps, helpers)
            for arg in expr.args
        ) or any(
            (kw.arg == "launch_pdl" and not _is_false_const(kw.value))
            or (
                kw.arg is None
                and _expr_may_carry_launch_pdl(
                    kw.value, tainted, mod_name, local_defs, import_maps, helpers
                )
            )
            for kw in expr.keywords
        )
    ref = _resolve_expr_symbol(expr.func, mod_name, local_defs, import_maps)
    if ref is not None and ref in helpers:
        return _helper_call_carries_launch_pdl(
            expr, helpers[ref], tainted, mod_name, local_defs, import_maps, helpers
        )
    return False


def _expr_may_carry_launch_pdl(  # noqa: PLR0911 - concise AST expression dispatch
    expr: ast.expr,
    tainted: set[str],
    mod_name: str,
    local_defs: dict[str, set[str]],
    import_maps: dict[str, dict[str, ImportBinding]],
    helpers: dict[SymbolRef, HelperGate | None],
) -> bool:
    if isinstance(expr, ast.Name):
        return expr.id in tainted
    if isinstance(expr, ast.Dict):
        for key, val in zip(expr.keys, expr.values, strict=True):
            if key is None:
                if _expr_may_carry_launch_pdl(
                    val, tainted, mod_name, local_defs, import_maps, helpers
                ):
                    return True
            elif (
                isinstance(key, ast.Constant)
                and key.value == "launch_pdl"
                and not _is_false_const(val)
            ):
                return True
        return False
    if isinstance(expr, ast.DictComp):
        if _dict_comp_strips_launch_pdl(expr):
            return False
        return any(
            _expr_may_carry_launch_pdl(
                gen.iter, tainted, mod_name, local_defs, import_maps, helpers
            )
            for gen in expr.generators
        )
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.BitOr):
        return _expr_may_carry_launch_pdl(
            expr.left, tainted, mod_name, local_defs, import_maps, helpers
        ) or _expr_may_carry_launch_pdl(
            expr.right, tainted, mod_name, local_defs, import_maps, helpers
        )
    if isinstance(expr, ast.IfExp):
        return _expr_may_carry_launch_pdl(
            expr.body, tainted, mod_name, local_defs, import_maps, helpers
        ) or _expr_may_carry_launch_pdl(
            expr.orelse, tainted, mod_name, local_defs, import_maps, helpers
        )
    if isinstance(expr, ast.Call):
        return _call_may_carry_launch_pdl(expr, tainted, mod_name, local_defs, import_maps, helpers)
    if isinstance(expr, ast.Attribute) and isinstance(expr.value, ast.Name):
        return expr.value.id in tainted
    return False


def _collect_target_names(target: ast.expr) -> list[str]:
    if isinstance(target, ast.Name):
        return [target.id]
    if isinstance(target, (ast.Tuple, ast.List)):
        names: list[str] = []
        for elt in target.elts:
            names.extend(_collect_target_names(elt))
        return names
    if isinstance(target, ast.Starred):
        return _collect_target_names(target.value)
    return []


def _mutating_call_taints_receiver(
    call: ast.Call,
    tainted: set[str],
    mod_name: str,
    local_defs: dict[str, set[str]],
    import_maps: dict[str, dict[str, ImportBinding]],
    helpers: dict[SymbolRef, HelperGate | None],
) -> str | None:
    if not (isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name)):
        return None
    method = call.func.attr
    if method == "update":
        mutates = any(
            _expr_may_carry_launch_pdl(arg, tainted, mod_name, local_defs, import_maps, helpers)
            for arg in call.args
        ) or any(
            (kw.arg == "launch_pdl" and not _is_false_const(kw.value))
            or (
                kw.arg is None
                and _expr_may_carry_launch_pdl(
                    kw.value, tainted, mod_name, local_defs, import_maps, helpers
                )
            )
            for kw in call.keywords
        )
        return call.func.value.id if mutates else None
    if (
        method == "setdefault"
        and len(call.args) >= 2
        and isinstance(call.args[0], ast.Constant)
        and call.args[0].value == "launch_pdl"
        and not _is_false_const(call.args[1])
    ):
        return call.func.value.id
    return None


def _taint_from_stmt(
    stmt: ast.AST,
    tainted: set[str],
    mod_name: str,
    local_defs: dict[str, set[str]],
    import_maps: dict[str, dict[str, ImportBinding]],
    helpers: dict[SymbolRef, HelperGate | None],
) -> bool:
    new_names: set[str] = set()
    if isinstance(stmt, ast.Assign):
        if _expr_may_carry_launch_pdl(
            stmt.value, tainted, mod_name, local_defs, import_maps, helpers
        ):
            for target in stmt.targets:
                new_names.update(_collect_target_names(target))
        if not _is_false_const(stmt.value):
            new_names.update(
                target.value.id
                for target in stmt.targets
                if isinstance(target, ast.Subscript)
                and isinstance(target.value, ast.Name)
                and isinstance(target.slice, ast.Constant)
                and target.slice.value == "launch_pdl"
            )
    elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
        if _expr_may_carry_launch_pdl(
            stmt.value, tainted, mod_name, local_defs, import_maps, helpers
        ):
            new_names.update(_collect_target_names(stmt.target))
    elif (
        isinstance(stmt, ast.AugAssign)
        and isinstance(stmt.op, ast.BitOr)
        and isinstance(stmt.target, ast.Name)
        and _expr_may_carry_launch_pdl(
            stmt.value, tainted, mod_name, local_defs, import_maps, helpers
        )
    ):
        new_names.add(stmt.target.id)
    elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
        recv = _mutating_call_taints_receiver(
            stmt.value, tainted, mod_name, local_defs, import_maps, helpers
        )
        if recv is not None:
            new_names.add(recv)
    fresh = new_names - tainted
    tainted.update(fresh)
    return bool(fresh)


def _tainted_launch_pdl_vars(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    mod_name: str,
    local_defs: dict[str, set[str]],
    import_maps: dict[str, dict[str, ImportBinding]],
    helpers: dict[SymbolRef, HelperGate | None],
) -> set[str]:
    nodes = list(_iter_own_nodes(fn))
    tainted: set[str] = set()
    changed = True
    while changed:
        changed = False
        for node in nodes:
            if _taint_from_stmt(node, tainted, mod_name, local_defs, import_maps, helpers):
                changed = True
    return tainted


def _collect_launch_pdl_helpers(
    entries: dict[str, ModuleEntry],
    local_defs: dict[str, set[str]],
    import_maps: dict[str, dict[str, ImportBinding]],
) -> dict[SymbolRef, HelperGate | None]:
    """Identify host functions that return an options mapping/tuple carrying ``launch_pdl``."""
    helpers: dict[SymbolRef, HelperGate | None] = {}
    for mod_name, entry in entries.items():
        for fn in _iter_functions(entry.tree):
            if _is_jit_fn(fn):
                continue
            nodes = list(_iter_own_nodes(fn))
            returns_launch_pdl = False
            tainted = _tainted_launch_pdl_vars(fn, mod_name, local_defs, import_maps, {})
            for node in nodes:
                if isinstance(node, ast.Return) and node.value is not None:
                    ret_exprs = (
                        list(node.value.elts)
                        if isinstance(node.value, (ast.Tuple, ast.List))
                        else [node.value]
                    )
                    if any(
                        _expr_may_carry_launch_pdl(
                            e, tainted, mod_name, local_defs, import_maps, {}
                        )
                        for e in ret_exprs
                    ):
                        returns_launch_pdl = True
                        break
            if returns_launch_pdl:
                helpers[(mod_name, fn.name)] = _helper_gate(fn)
    return helpers


def find_primary_only_pdl_launch_violations(
    entries: dict[str, ModuleEntry],
) -> tuple[int, list[str]]:
    """Return ``(checked_launches, offenders)`` for primary-only PDL kernels across ``entries``."""
    local_defs: dict[str, set[str]] = {
        mod_name: {
            stmt.name
            for stmt in entry.tree.body
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        }
        for mod_name, entry in entries.items()
    }
    import_maps = _build_import_maps(entries)
    primary_only = _collect_primary_only_pdl_kernels(entries, local_defs, import_maps)
    helpers = _collect_launch_pdl_helpers(entries, local_defs, import_maps)

    checked_launches = 0
    offenders: list[tuple[str, int, str]] = []
    for mod_name, entry in entries.items():
        for fn in _iter_functions(entry.tree):
            if _is_jit_fn(fn):
                continue
            tainted = _tainted_launch_pdl_vars(fn, mod_name, local_defs, import_maps, helpers)
            for node in _iter_own_nodes(fn):
                if not isinstance(node, ast.Call):
                    continue
                if isinstance(node.func, ast.Subscript):
                    kref = _resolve_expr_symbol(node.func.value, mod_name, local_defs, import_maps)
                    if kref not in primary_only:
                        continue
                    checked_launches += 1
                    passes_launch_pdl = any(
                        (kw.arg == "launch_pdl" and not _is_false_const(kw.value))
                        or (
                            kw.arg is None
                            and _expr_may_carry_launch_pdl(
                                kw.value, tainted, mod_name, local_defs, import_maps, helpers
                            )
                        )
                        for kw in node.keywords
                    )
                    if passes_launch_pdl:
                        offenders.append((entry.display_path, node.lineno, kref[1]))
                else:
                    # Single-hop indirect kernel-forwarding calls (e.g. _launch_kernel(k, ...)).
                    forwarded_primary = [
                        ref
                        for arg in (*node.args, *(kw.value for kw in node.keywords))
                        if (ref := _resolve_expr_symbol(arg, mod_name, local_defs, import_maps))
                        in primary_only
                    ]
                    if not forwarded_primary:
                        continue
                    checked_launches += 1
                    carries_pdl = any(
                        _expr_may_carry_launch_pdl(
                            arg, tainted, mod_name, local_defs, import_maps, helpers
                        )
                        for arg in node.args
                    ) or any(
                        (kw.arg == "launch_pdl" and not _is_false_const(kw.value))
                        or _expr_may_carry_launch_pdl(
                            kw.value, tainted, mod_name, local_defs, import_maps, helpers
                        )
                        for kw in node.keywords
                    )
                    if carries_pdl:
                        offenders.append((entry.display_path, node.lineno, forwarded_primary[0][1]))

    return checked_launches, [f"{path}:{line} ({name})" for path, line, name in sorted(offenders)]
