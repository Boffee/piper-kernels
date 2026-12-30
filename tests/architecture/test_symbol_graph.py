"""Symbol-graph reachability, pass-through callables, inheritance depth, and protocol checks."""

from __future__ import annotations

import ast
import functools
from collections import defaultdict, deque
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from textwrap import dedent

from ._helpers import (
    BENCHMARKS_ROOT,
    PUBLIC_PACKAGE_INITS,
    REPO_ROOT,
    SCRIPTS_ROOT,
    SRC_ROOT,
    TESTS_ROOT,
    iter_python_files,
    parse_file_ast,
)

_BUILTIN_EXCEPTION_BASES = frozenset(
    {"BaseException", "Exception", "KeyError", "LookupError", "RuntimeError", "ValueError"}
)
_BUILTIN_SYMBOLS = _BUILTIN_EXCEPTION_BASES | frozenset({"property"})
_DATA_BASE_IDS = frozenset(
    {
        *(f"builtins:{b}" for b in _BUILTIN_EXCEPTION_BASES),
        "enum:Enum",
        "enum:IntEnum",
        "enum:StrEnum",
        "typing:NamedTuple",
        "typing:TypedDict",
        "typing_extensions:TypedDict",
    }
)
_DATACLASS_DECORATOR_IDS = frozenset({"dataclasses:dataclass"})
_PROTOCOL_IDS = frozenset({"typing:Protocol", "typing_extensions:Protocol"})
_RUNTIME_CHECKABLE_IDS = frozenset(
    {"typing:runtime_checkable", "typing_extensions:runtime_checkable"}
)
_SEAM_BASE_IDS = _PROTOCOL_IDS | frozenset({"abc:ABC"})
_SEAM_METACLASS_IDS = frozenset({"abc:ABCMeta"})
_METHOD_HOOK_DECORATOR_IDS = frozenset(
    {
        "abc:abstractmethod",
        "builtins:property",
        "functools:cached_property",
        "typing:override",
        "typing_extensions:override",
    }
)
_REGISTRAR_DECORATOR_ATTRS = frozenset(
    {
        "custom_op",
        "impl",
        "implements",
        "implements_torch_function",
        "register_autograd",
        "register_fake",
        "register_kernel",
    }
)
_DYNAMIC_METHOD_HOOKS = frozenset({"_stable_hash_for_caching"})
_MAX_BEHAVIORAL_INHERITANCE_DEPTH = 1


@dataclass(frozen=True, slots=True)
class _ClassInfo:
    module: str
    qualname: str
    lineno: int
    base_ids: tuple[str, ...]
    metaclass_id: str | None
    decorator_ids: tuple[str, ...]

    @property
    def seam_id(self) -> str:
        return f"{self.module}:{self.qualname}"

    @property
    def is_protocol(self) -> bool:
        return any(b in _PROTOCOL_IDS for b in self.base_ids)

    @property
    def is_seam(self) -> bool:
        return (
            any(b in _SEAM_BASE_IDS for b in self.base_ids)
            or self.metaclass_id in _SEAM_METACLASS_IDS
        )


@dataclass(frozen=True, slots=True)
class SymbolGraphReport:
    """Summary of symbol reachability, pass-throughs, inheritance, and runtime protocols."""

    total_symbols: int
    unreachable_symbols: tuple[str, ...]
    test_only_symbols: tuple[str, ...]
    passthrough_callables: tuple[tuple[str, str], ...]
    deep_behavioral_classes: tuple[tuple[str, int], ...]
    private_runtime_protocols: tuple[tuple[str, int, str], ...]


def _resolve_symbol(expr: str, bindings: dict[str, str], module: str) -> str:
    if expr in bindings:
        return bindings[expr]
    if "." in expr:
        head, tail = expr.split(".", 1)
        if head not in bindings:
            return f"{module}:{expr}"
        base = bindings[head].replace(":", ".")
        sub, sep, attr = tail.rpartition(".")
        return f"{base}.{sub}:{attr}" if sep else f"{base}:{tail}"
    return f"builtins:{expr}" if expr in _BUILTIN_SYMBOLS else f"{module}:{expr}"


def _bind_import(
    node: ast.Import | ast.ImportFrom, bindings: dict[str, str], pkg_parts: list[str]
) -> None:
    if isinstance(node, ast.Import):
        for alias in node.names:
            top = alias.name.split(".", 1)[0]
            bindings[alias.asname or top] = alias.name if alias.asname else top
        return
    target: str | None = None
    if node.level > 0:
        if (up := node.level - 1) < len(pkg_parts):
            base = pkg_parts[: len(pkg_parts) - up]
            target = ".".join([*base, *([node.module] if node.module else [])])
    elif node.module:
        target = node.module
    if target is not None:
        for alias in node.names:
            if alias.name != "*":
                bindings[alias.asname or alias.name] = f"{target}:{alias.name}"


def _bind_scope(
    stmts: list[ast.stmt], outer: dict[str, str], pkg_parts: list[str]
) -> dict[str, str]:
    local = outer
    stack: list[ast.AST] = list(reversed(stmts))
    while stack:
        cur = stack.pop()
        if isinstance(cur, (ast.Import, ast.ImportFrom)):
            if local is outer:
                local = dict(outer)
            _bind_import(cur, local, pkg_parts)
        elif not isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            stack.extend(reversed(list(ast.iter_child_nodes(cur))))
    return local


def _attr_chain(node: ast.Attribute) -> tuple[str, ...] | None:
    parts = [node.attr]
    cur: ast.expr = node.value
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        parts.reverse()
        return tuple(parts)
    return None


def _scope_header_exprs(
    sub: ast.Module | ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef,
) -> list[ast.AST]:
    if isinstance(sub, ast.Module):
        return []
    if isinstance(sub, ast.ClassDef):
        return [
            *sub.decorator_list,
            *sub.bases,
            *(kw.value for kw in sub.keywords),
            *sub.type_params,
        ]
    all_args = (
        *sub.args.posonlyargs,
        *sub.args.args,
        *sub.args.kwonlyargs,
        *(a for a in (sub.args.vararg, sub.args.kwarg) if a is not None),
    )
    return [
        *sub.decorator_list,
        *sub.args.defaults,
        *(d for d in sub.args.kw_defaults if d is not None),
        *(a.annotation for a in all_args if a.annotation is not None),
        *([sub.returns] if sub.returns is not None else []),
        *sub.type_params,
    ]


def _extract_refs(
    node: ast.AST, module: str, base_bindings: dict[str, str], pkg_parts: list[str]
) -> tuple[set[str], set[str], set[str]]:
    """Return ``(qualified_symbol_refs, attr_names, value_refs)`` referenced inside ``node``."""
    top_refs: set[str] = set()
    attr_names: set[str] = set()
    value_refs: set[str] = set()

    def visit(sub: ast.AST, bindings: dict[str, str], *, in_attr_value: bool = False) -> None:
        if isinstance(sub, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            for expr in _scope_header_exprs(sub):
                visit(expr, bindings)
            inner = _bind_scope(sub.body, bindings, pkg_parts)
            for stmt in sub.body:
                visit(stmt, inner)
            return
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
            ref = bindings.get(sub.id, f"{module}:{sub.id}")
            top_refs.add(ref)
            if not in_attr_value:
                value_refs.add(ref)
            return
        if isinstance(sub, ast.Attribute):
            if isinstance(sub.ctx, ast.Load):
                attr_names.add(sub.attr)
                if (chain := _attr_chain(sub)) is not None:
                    _record_attr_chain(
                        chain,
                        bindings,
                        module,
                        top_refs,
                        value_refs=None if in_attr_value else value_refs,
                    )
            visit(sub.value, bindings, in_attr_value=True)
            return
        for child in ast.iter_child_nodes(sub):
            visit(child, bindings)

    visit(node, base_bindings)
    return top_refs, attr_names, value_refs


def _record_attr_chain(
    chain: tuple[str, ...],
    bindings: dict[str, str],
    module: str,
    top_refs: set[str],
    *,
    value_refs: set[str] | None = None,
) -> None:
    head, *tail = chain
    added: list[str]
    if (bound := bindings.get(head)) is None:
        added = [f"{module}:{'.'.join(chain)}"]
    elif ":" in bound:
        added = [
            f"{bound}.{'.'.join(tail)}",
            f"{bound.replace(':', '.')}:{'.'.join(tail)}",
        ]
    elif len(tail) == 1:
        added = [f"{bound}:{tail[0]}"]
    else:
        added = [f"{bound}.{'.'.join(tail[:-1])}:{tail[-1]}"]
    top_refs.update(added)
    if value_refs is not None:
        value_refs.update(added)


def _is_all_assignment(stmt: ast.stmt) -> bool:
    if isinstance(stmt, ast.Assign):
        return any(isinstance(t, ast.Name) and t.id == "__all__" for t in stmt.targets)
    return (
        isinstance(stmt, ast.AnnAssign)
        and isinstance(stmt.target, ast.Name)
        and stmt.target.id == "__all__"
    )


def _extract_classes(
    tree: ast.Module, module: str, bindings: dict[str, str], pkg_parts: list[str]
) -> list[_ClassInfo]:
    classes: list[_ClassInfo] = []

    def visit(
        stmts: list[ast.stmt], prefix: tuple[str, ...], scope_bindings: dict[str, str]
    ) -> None:
        cur = _bind_scope(stmts, scope_bindings, pkg_parts)
        for stmt in stmts:
            if not isinstance(stmt, ast.ClassDef):
                continue
            qualname = ".".join((*prefix, stmt.name))
            meta_expr = next(
                (ast.unparse(kw.value).strip() for kw in stmt.keywords if kw.arg == "metaclass"),
                None,
            )
            classes.append(
                _ClassInfo(
                    module=module,
                    qualname=qualname,
                    lineno=stmt.lineno,
                    base_ids=tuple(
                        _resolve_symbol(ast.unparse(b).split("[", 1)[0].strip(), cur, module)
                        for b in stmt.bases
                    ),
                    metaclass_id=(
                        _resolve_symbol(meta_expr, cur, module) if meta_expr is not None else None
                    ),
                    decorator_ids=tuple(
                        _resolve_symbol(ast.unparse(d).split("(", 1)[0].strip(), cur, module)
                        for d in stmt.decorator_list
                    ),
                )
            )
            visit(stmt.body, (*prefix, stmt.name), cur)

    visit(tree.body, (), bindings)
    return classes


def _compute_behavioral_inheritance(
    classes_by_id: dict[str, _ClassInfo], alias_edges: dict[str, str]
) -> dict[str, int]:
    """Return ``{module:qualname: depth}`` for concrete non-data, non-exception classes."""

    def resolve_base(bid: str) -> str:
        cur = bid
        seen: set[str] = set()
        while cur not in classes_by_id and cur not in seen:
            seen.add(cur)
            nxt = alias_edges.get(cur)
            if nxt is None:
                break
            cur = nxt
        return cur

    bases = {
        cid: tuple(rb for b in cls.base_ids if (rb := resolve_base(b)) in classes_by_id)
        for cid, cls in classes_by_id.items()
    }
    is_data = {
        cid: any(d in _DATACLASS_DECORATOR_IDS for d in cls.decorator_ids)
        or any(b in _DATA_BASE_IDS for b in cls.base_ids)
        for cid, cls in classes_by_id.items()
    }
    changed = True
    while changed:
        changed = False
        for cid, bids in bases.items():
            if not is_data[cid] and any(is_data[b] for b in bids):
                is_data[cid] = True
                changed = True

    def depth(cid: str, seen: frozenset[str] = frozenset()) -> int:
        if cid in seen:
            return 0
        parents = [b for b in bases[cid] if not classes_by_id[b].is_protocol]
        return 0 if not parents else 1 + max(depth(b, seen | {cid}) for b in parents)

    return {
        cid: depth(cid)
        for cid, cls in classes_by_id.items()
        if not is_data[cid] and not cls.is_protocol
    }


def _extract_runtime_checkable_calls(
    tree: ast.Module, module: str, bindings: dict[str, str]
) -> list[tuple[int, str]]:
    """Return ``(lineno, resolved_class_id)`` for call-form ``runtime_checkable(Cls)``."""
    hits: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and len(node.args) == 1):
            continue
        func_id = _resolve_symbol(ast.unparse(node.func).strip(), bindings, module)
        if func_id in _RUNTIME_CHECKABLE_IDS:
            target_id = _resolve_symbol(ast.unparse(node.args[0]).strip(), bindings, module)
            hits.append((node.lineno, target_id))
    return hits


def _collect_imported_modules(stmts: list[ast.stmt], pkg_parts: list[str], pkg: str) -> set[str]:
    """Return ``pkg.*`` module names imported at module top level."""
    mods: set[str] = set()
    prefix = f"{pkg}."
    stack: list[ast.AST] = list(reversed(stmts))
    while stack:
        cur = stack.pop()
        if isinstance(cur, ast.Import):
            for alias in cur.names:
                if alias.name == pkg or alias.name.startswith(prefix):
                    mods.add(alias.name)
        elif isinstance(cur, ast.ImportFrom):
            target: str | None = None
            if cur.level > 0:
                if (up := cur.level - 1) < len(pkg_parts):
                    base = pkg_parts[: len(pkg_parts) - up]
                    target = ".".join([*base, *([cur.module] if cur.module else [])])
            elif cur.module:
                target = cur.module
            if target and (target == pkg or target.startswith(prefix)):
                mods.add(target)
                for alias in cur.names:
                    if alias.name != "*":
                        mods.add(f"{target}.{alias.name}")
        elif not isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            stack.extend(reversed(list(ast.iter_child_nodes(cur))))
    return mods


def _strip_docstring(body: list[ast.stmt]) -> list[ast.stmt]:
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        return body[1:]
    return body


def _fn_param_count(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> int:
    return (
        len(fn.args.posonlyargs)
        + len(fn.args.args)
        + len(fn.args.kwonlyargs)
        + int(fn.args.vararg is not None)
        + int(fn.args.kwarg is not None)
    )


def _forwarded_args_match(
    fn: ast.FunctionDef | ast.AsyncFunctionDef, expr: ast.Call, *, is_method: bool
) -> bool:
    pos_params = [a.arg for a in (*fn.args.posonlyargs, *fn.args.args)]
    if is_method:
        if not pos_params or pos_params[0] != "self":
            return False
        pos_params = pos_params[1:]
    vararg = fn.args.vararg.arg if fn.args.vararg else None
    kwonly = {a.arg for a in fn.args.kwonlyargs}
    kwarg = fn.args.kwarg.arg if fn.args.kwarg else None

    call_pos = expr.args
    if vararg:
        if not (
            call_pos
            and isinstance(call_pos[-1], ast.Starred)
            and isinstance(call_pos[-1].value, ast.Name)
            and call_pos[-1].value.id == vararg
        ):
            return False
        call_pos = call_pos[:-1]

    if len(call_pos) != len(pos_params) or any(
        not (isinstance(arg, ast.Name) and arg.id == param)
        for arg, param in zip(call_pos, pos_params, strict=True)
    ):
        return False

    seen_kw: set[str] = set()
    saw_kwarg = False
    for kw in expr.keywords:
        if kw.arg is None:
            if (
                kwarg is None
                or saw_kwarg
                or not (isinstance(kw.value, ast.Name) and kw.value.id == kwarg)
            ):
                return False
            saw_kwarg = True
        elif (
            kw.arg in kwonly
            and kw.arg not in seen_kw
            and isinstance(kw.value, ast.Name)
            and kw.value.id == kw.arg
        ):
            seen_kw.add(kw.arg)
        else:
            return False
    return seen_kw == kwonly and saw_kwarg == (kwarg is not None)


def _extract_passthrough_call(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> ast.Call | None:
    if (
        fn.decorator_list
        or (fn.name.startswith("__") and fn.name.endswith("__"))
        or fn.args.defaults
        or any(d is not None for d in fn.args.kw_defaults)
    ):
        return None
    body = _strip_docstring(fn.body)
    if len(body) != 1 or not isinstance(body[0], ast.Return) or body[0].value is None:
        return None
    expr = body[0].value
    if isinstance(fn, ast.AsyncFunctionDef):
        if not isinstance(expr, ast.Await):
            return None
        expr = expr.value
    return expr if isinstance(expr, ast.Call) else None


def _is_pure_passthrough(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    *,
    is_method: bool,
    local_fn_arities: dict[str, int],
) -> str | None:
    """Return target call expression if ``fn`` is a zero-logic eta-reducible pass-through."""
    expr = _extract_passthrough_call(fn)
    if expr is None:
        return None
    chain = _attr_chain(expr.func) if isinstance(expr.func, ast.Attribute) else None
    is_self_proxy = is_method and bool(chain) and len(chain) >= 3 and chain[0] == "self"
    target_root = expr.func.id if isinstance(expr.func, ast.Name) else (chain[0] if chain else None)
    if not (is_self_proxy or (not is_method and target_root is not None)):
        return None

    if not is_method and target_root is not None:
        param_names = {
            *(a.arg for a in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs)),
            *([] if fn.args.vararg is None else [fn.args.vararg.arg]),
            *([] if fn.args.kwarg is None else [fn.args.kwarg.arg]),
        }
        # Allow calling a parameter directly or intentionally narrowing a wider local helper.
        narrows_local = (
            isinstance(expr.func, ast.Name)
            and expr.func.id in local_fn_arities
            and local_fn_arities[expr.func.id] > _fn_param_count(fn)
        )
        if target_root in param_names or narrows_local:
            return None

    return ast.unparse(expr.func) if _forwarded_args_match(fn, expr, is_method=is_method) else None


def _is_registrar_decorator(dec: ast.expr) -> bool:
    target = dec.func if isinstance(dec, ast.Call) else dec
    return isinstance(target, ast.Attribute) and target.attr in _REGISTRAR_DECORATOR_ATTRS


def _is_method_hook_decorator(dec: ast.expr, bindings: dict[str, str], module: str) -> bool:
    if isinstance(dec, ast.Attribute) and dec.attr in ("setter", "deleter"):
        return True
    if _is_registrar_decorator(dec):
        return True
    target = dec.func if isinstance(dec, ast.Call) else dec
    return _resolve_symbol(ast.unparse(target).strip(), bindings, module) in (
        _METHOD_HOOK_DECORATOR_IDS
    )


def _collect_external_dir_refs(
    repo_root: Path, dirs: Iterable[Path], pkg: str
) -> tuple[set[str], set[str], set[str]]:
    top_refs: set[str] = set()
    attr_refs: set[str] = set()
    val_refs: set[str] = set()
    pkg_prefixes = (f"{pkg}.", f"{pkg}:")
    for directory in dirs:
        if not directory.is_dir():
            continue
        for path in iter_python_files(directory):
            rel = path.relative_to(repo_root)
            is_init = rel.name == "__init__.py"
            parts = rel.parts[:-1] if is_init else rel.with_suffix("").parts
            pkg_parts = list(parts if is_init else parts[:-1])
            tree = parse_file_ast(path)
            rt, ra, rv = _extract_refs(tree, ".".join(parts), {}, pkg_parts)
            imp_mods = _collect_imported_modules(tree.body, pkg_parts, pkg)
            if imp_mods or any(r == pkg or r.startswith(pkg_prefixes) for r in rt):
                top_refs |= rt | imp_mods
                attr_refs |= ra
                val_refs |= rv
    return top_refs, attr_refs, val_refs


def _collect_public_exports(mod_name: str, tree: ast.Module, root_top_refs: set[str]) -> set[str]:
    exported: set[str] = set()
    for stmt in tree.body:
        if not _is_all_assignment(stmt):
            continue
        val = stmt.value
        if isinstance(val, (ast.List, ast.Tuple)):
            for elt in val.elts:
                if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                    sid = f"{mod_name}:{elt.value}"
                    root_top_refs.add(sid)
                    exported.add(sid)
    return exported


@dataclass(slots=True)
class _ModuleData:
    tree: ast.Module
    bindings: dict[str, str]
    pkg_parts: list[str]
    rel_repo: str
    imported_mods: set[str]


@dataclass(slots=True)
class _GraphIndex:
    modules: set[str]
    alias_edges: dict[str, str]
    seams_by_id: set[str]
    symbol_refs: dict[str, tuple[set[str], set[str], set[str]]]
    mod_symbols: dict[str, dict[str, str]]
    mod_imports: dict[str, set[str]]
    mod_top_refs: dict[str, tuple[set[str], set[str], set[str]]]
    method_owner: dict[str, str]
    cls_methods: dict[str, dict[str, tuple[str, bool]]]
    initial_roots: set[str]
    passthroughs: dict[str, str]

    def add_refs(self, sid: str, rt: set[str], ra: set[str], rv: set[str]) -> None:
        if sid in self.symbol_refs:
            self.symbol_refs[sid][0].update(rt)
            self.symbol_refs[sid][1].update(ra)
            self.symbol_refs[sid][2].update(rv)
        else:
            self.symbol_refs[sid] = (set(rt), set(ra), set(rv))

    def add_mod_top(self, mod_name: str, rt: set[str], ra: set[str], rv: set[str]) -> None:
        entry = self.mod_top_refs.get(mod_name)
        if entry is None:
            self.mod_top_refs[mod_name] = (set(rt), set(ra), set(rv))
        else:
            entry[0].update(rt)
            entry[1].update(ra)
            entry[2].update(rv)


@dataclass(slots=True)
class _ReachState:
    graph: _GraphIndex
    visited: set[str]
    reachable: set[str]
    reachable_mods: set[str]
    expanded_mods: set[str]
    value_mods: set[str]
    seen_attrs: set[str]
    queue: deque[str]


def _mark_module_reachable(mod_name: str, state: _ReachState) -> None:
    cur = mod_name
    while cur in state.graph.modules and cur not in state.reachable_mods:
        state.reachable_mods.add(cur)
        if "." not in cur:
            break
        cur = cur.rsplit(".", 1)[0]


def _record_value_mod(ref: str, state: _ReachState) -> None:
    graph = state.graph
    for target in _resolve_aliases(ref, graph.alias_edges):
        if target in graph.modules:
            state.value_mods.add(target)
        elif ":" in target:
            mod_part, sym_part = target.split(":", 1)
            if (submod := f"{mod_part}.{sym_part}") in graph.modules:
                state.value_mods.add(submod)


def _activate_dotted_ref(mod_part: str, sym_part: str, state: _ReachState) -> None:
    graph = state.graph
    head_part, rest_part = sym_part.split(".", 1)
    if (submod_head := f"{mod_part}.{head_part}") in graph.modules:
        _activate_ref(f"{submod_head}:{rest_part}", state)
    if (alias_target := graph.alias_edges.get(f"{mod_part}:{head_part}")) is not None:
        if ":" in alias_target:
            _activate_ref(f"{alias_target}.{rest_part}", state)
        if (target_mod := alias_target.replace(":", ".")) in graph.modules:
            _activate_ref(f"{target_mod}:{rest_part}", state)


def _activate_ref(ref: str, state: _ReachState) -> None:
    if ref in state.visited:
        return
    state.visited.add(ref)
    graph = state.graph
    if ref in graph.modules:
        _mark_module_reachable(ref, state)
    if (target := graph.alias_edges.get(ref)) is not None:
        _activate_ref(target, state)
    if ":" in ref:
        mod_part, sym_part = ref.split(":", 1)
        if mod_part in graph.modules:
            _mark_module_reachable(mod_part, state)
        if (submod := f"{mod_part}.{sym_part}") in graph.modules:
            _mark_module_reachable(submod, state)
        if "." in sym_part:
            _activate_dotted_ref(mod_part, sym_part, state)
    if (owner := graph.method_owner.get(ref)) is not None:
        _activate_ref(owner, state)
    if ref in graph.symbol_refs and ref not in state.reachable:
        state.reachable.add(ref)
        _mark_module_reachable(ref.split(":", 1)[0], state)
        state.queue.append(ref)


def _expand_reachable_modules(state: _ReachState) -> bool:
    pending = sorted(state.reachable_mods - state.expanded_mods)
    if not pending:
        return False
    for mod_name in pending:
        state.expanded_mods.add(mod_name)
        for imp_mod in state.graph.mod_imports.get(mod_name, ()):
            _mark_module_reachable(imp_mod, state)
        if (top := state.graph.mod_top_refs.get(mod_name)) is not None:
            rt, ra, rv = top
            state.seen_attrs |= ra
            for ref in rt:
                _activate_ref(ref, state)
            for vref in rv:
                _record_value_mod(vref, state)
    return True


def _activate_discovered_symbols(state: _ReachState) -> None:
    for cid, meths in state.graph.cls_methods.items():
        if cid not in state.reachable:
            continue
        for mid, (mname, is_hook) in meths.items():
            if mid not in state.reachable and (is_hook or mname in state.seen_attrs):
                _activate_ref(mid, state)
    for vmod in list(state.value_mods):
        for sid, sname in state.graph.mod_symbols.get(vmod, {}).items():
            if sid not in state.reachable and sname in state.seen_attrs:
                _activate_ref(sid, state)


def _propagate_reachability(
    graph: _GraphIndex,
    *,
    seed_refs: set[str],
    seed_attrs: set[str],
    seed_value_refs: set[str],
    public_class_ids: set[str],
) -> set[str]:
    state = _ReachState(
        graph=graph,
        visited=set(),
        reachable=set(),
        reachable_mods=set(),
        expanded_mods=set(),
        value_mods=set(),
        seen_attrs=set(seed_attrs),
        queue=deque(),
    )
    for ref in seed_refs:
        _activate_ref(ref, state)
    for vref in seed_value_refs:
        _record_value_mod(vref, state)
    for cid in public_class_ids:
        for mid, (mname, _) in graph.cls_methods.get(cid, {}).items():
            if not mname.startswith("_"):
                _activate_ref(mid, state)

    while state.queue or (state.reachable_mods - state.expanded_mods):
        while state.queue:
            rt, ra, rv = graph.symbol_refs[state.queue.popleft()]
            for ref in rt:
                _activate_ref(ref, state)
            for vref in rv:
                _record_value_mod(vref, state)
            state.seen_attrs |= ra
        _expand_reachable_modules(state)
        _activate_discovered_symbols(state)
    return state.reachable


def _resolve_aliases(ref: str, alias_edges: dict[str, str]) -> set[str]:
    out: set[str] = set()
    cur: str | None = ref
    while cur is not None and cur not in out:
        out.add(cur)
        cur = alias_edges.get(cur)
    return out


def _expand_public_classes(
    public_exports: set[str],
    alias_edges: dict[str, str],
    classes_by_id: dict[str, _ClassInfo],
) -> set[str]:
    resolved: set[str] = set()
    for sym in public_exports:
        resolved |= _resolve_aliases(sym, alias_edges)
    out = set(resolved)
    queue: deque[str] = deque(resolved)
    while queue:
        cid = queue.popleft()
        if (info := classes_by_id.get(cid)) is None:
            continue
        for base in info.base_ids:
            for rbase in _resolve_aliases(base, alias_edges):
                if rbase not in out:
                    out.add(rbase)
                    queue.append(rbase)
    return out


def _record_class_stmt(
    stmt: ast.ClassDef,
    *,
    mod_name: str,
    mod: _ModuleData,
    graph: _GraphIndex,
) -> None:
    cid = f"{mod_name}:{stmt.name}"
    is_seam = cid in graph.seams_by_id
    cls_rt: set[str] = set()
    cls_ra: set[str] = set()
    cls_rv: set[str] = set()
    body_rt: set[str] = set()
    for expr in _scope_header_exprs(stmt):
        rt, ra, rv = _extract_refs(expr, mod_name, mod.bindings, mod.pkg_parts)
        cls_rt |= rt
        cls_ra |= ra
        cls_rv |= rv
    for item in stmt.body:
        if not isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
            rt, ra, rv = _extract_refs(item, mod_name, mod.bindings, mod.pkg_parts)
            body_rt |= rt
            cls_ra |= ra
            cls_rv |= rv
            continue
        m_rt, m_ra, m_rv = _extract_refs(item, mod_name, mod.bindings, mod.pkg_parts)
        if item.name.startswith("__") and item.name.endswith("__"):
            cls_rt |= m_rt
            cls_ra |= m_ra
            cls_rv |= m_rv
            continue
        mid = f"{mod_name}:{stmt.name}.{item.name}"
        is_hook = (
            is_seam
            or item.name in _DYNAMIC_METHOD_HOOKS
            or item.name.startswith("visit_")
            or any(
                _is_method_hook_decorator(dec, mod.bindings, mod_name)
                for dec in item.decorator_list
            )
        )
        graph.add_refs(mid, m_rt, m_ra, m_rv)
        graph.method_owner[mid] = cid
        prev = graph.cls_methods[cid].get(mid)
        graph.cls_methods[cid][mid] = (item.name, is_hook or (prev is not None and prev[1]))
        if not is_seam and (pt := _is_pure_passthrough(item, is_method=True, local_fn_arities={})):
            graph.passthroughs[mid] = pt
    cls_rt |= body_rt
    if cid_methods := graph.cls_methods.get(cid):
        mod_prefix = f"{mod_name}:"
        cls_rt |= {
            f"{cid}.{name}"
            for r in body_rt
            if r.startswith(mod_prefix)
            and f"{cid}.{(name := r.removeprefix(mod_prefix))}" in cid_methods
        }
    graph.add_refs(cid, cls_rt, cls_ra, cls_rv)
    graph.mod_symbols[mod_name][cid] = stmt.name


def _scan_src_modules(
    repo_root: Path, src_root: Path, pkg: str
) -> tuple[
    dict[str, _ModuleData],
    dict[str, str],
    dict[str, _ClassInfo],
    list[tuple[str, int, str]],
]:
    modules: dict[str, _ModuleData] = {}
    alias_edges: dict[str, str] = {}
    classes_by_id: dict[str, _ClassInfo] = {}
    rc_calls: list[tuple[str, int, str]] = []
    for path in iter_python_files(src_root):
        rel = path.relative_to(src_root)
        is_init = rel.name == "__init__.py"
        parts = (
            ()
            if rel == Path("__init__.py")
            else (rel.parts[:-1] if is_init else rel.with_suffix("").parts)
        )
        mod_name = pkg if not parts else f"{pkg}.{'.'.join(parts)}"
        pkg_parts = mod_name.split(".") if is_init else mod_name.rsplit(".", 1)[0].split(".")
        tree = parse_file_ast(path)
        bindings = _bind_scope(tree.body, {}, pkg_parts)
        rel_repo = path.relative_to(repo_root).as_posix()
        imp_mods = _collect_imported_modules(tree.body, pkg_parts, pkg)
        modules[mod_name] = _ModuleData(tree, bindings, pkg_parts, rel_repo, imp_mods)
        for local, target in bindings.items():
            alias_edges[f"{mod_name}:{local}"] = target
        for cls in _extract_classes(tree, mod_name, bindings, pkg_parts):
            classes_by_id[cls.seam_id] = cls
        rc_calls.extend(
            (rel_repo, lineno, target_id)
            for lineno, target_id in _extract_runtime_checkable_calls(tree, mod_name, bindings)
        )
    return modules, alias_edges, classes_by_id, rc_calls


def _index_module_symbols(
    mod_name: str,
    mod: _ModuleData,
    *,
    public_inits: frozenset[str],
    graph: _GraphIndex,
    prod_top_refs: set[str],
) -> set[str]:
    exports: set[str] = set()
    if mod.rel_repo in public_inits:
        prod_top_refs.add(mod_name)
        exports = _collect_public_exports(mod_name, mod.tree, prod_top_refs)
    if mod_name.endswith(("._nvidia.tuning", "._amd.tuning")):
        graph.initial_roots.add(f"{mod_name}:validate_tuning")
    local_fn_arities = {
        s.name: _fn_param_count(s)
        for s in mod.tree.body
        if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    for stmt in mod.tree.body:
        if isinstance(stmt, (ast.Import, ast.ImportFrom)) or _is_all_assignment(stmt):
            continue
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            sid = f"{mod_name}:{stmt.name}"
            if any(_is_registrar_decorator(dec) for dec in stmt.decorator_list):
                graph.add_mod_top(mod_name, {sid}, set(), set())
            rt, ra, rv = _extract_refs(stmt, mod_name, mod.bindings, mod.pkg_parts)
            graph.add_refs(sid, rt, ra, rv)
            graph.mod_symbols[mod_name][sid] = stmt.name
            if pt := _is_pure_passthrough(stmt, is_method=False, local_fn_arities=local_fn_arities):
                graph.passthroughs[sid] = pt
        elif isinstance(stmt, ast.ClassDef):
            _record_class_stmt(stmt, mod_name=mod_name, mod=mod, graph=graph)
        else:
            rt, ra, rv = _extract_refs(stmt, mod_name, mod.bindings, mod.pkg_parts)
            graph.add_mod_top(mod_name, rt, ra, rv)
    return exports


def _collect_private_runtime_protocols(
    modules: dict[str, _ModuleData],
    classes_by_id: dict[str, _ClassInfo],
    rc_calls: list[tuple[str, int, str]],
    alias_edges: dict[str, str],
    public_class_ids: set[str],
) -> tuple[tuple[str, int, str], ...]:
    hits: set[tuple[str, int, str]] = set()
    for cid, cls in classes_by_id.items():
        if cid not in public_class_ids and any(
            d in _RUNTIME_CHECKABLE_IDS for d in cls.decorator_ids
        ):
            hits.add((modules[cls.module].rel_repo, cls.lineno, cls.qualname))
    for rel_repo, lineno, target_id in rc_calls:
        resolved = _resolve_aliases(target_id, alias_edges)
        if not (resolved & public_class_ids):
            hits.add((rel_repo, lineno, target_id.rsplit(":", 1)[-1]))
    return tuple(sorted(hits))


def analyze_symbol_graph(
    *,
    repo_root: Path = REPO_ROOT,
    src_root: Path = SRC_ROOT,
    pkg: str = "piper_kernels",
    public_inits: frozenset[str] = PUBLIC_PACKAGE_INITS,
    prod_external_dirs: tuple[Path, ...] = (SCRIPTS_ROOT, BENCHMARKS_ROOT),
    test_dirs: tuple[Path, ...] = (TESTS_ROOT,),
) -> SymbolGraphReport:
    """Analyze symbol reachability, pass-through callables, inheritance, and private protocols."""
    modules, alias_edges, classes_by_id, rc_calls = _scan_src_modules(repo_root, src_root, pkg)
    graph = _GraphIndex(
        modules=set(modules),
        alias_edges=alias_edges,
        seams_by_id={cid for cid, cls in classes_by_id.items() if cls.is_seam},
        symbol_refs={},
        mod_symbols=defaultdict(dict),
        mod_imports={m: data.imported_mods for m, data in modules.items()},
        mod_top_refs={},
        method_owner={},
        cls_methods=defaultdict(dict),
        initial_roots=set(),
        passthroughs={},
    )
    prod_top_refs, prod_attr_refs, prod_val_refs = _collect_external_dir_refs(
        repo_root, prod_external_dirs, pkg
    )
    test_top_refs, test_attr_refs, test_val_refs = _collect_external_dir_refs(
        repo_root, test_dirs, pkg
    )
    public_exports: set[str] = set()
    for mod_name, mod in sorted(modules.items()):
        public_exports |= _index_module_symbols(
            mod_name,
            mod,
            public_inits=public_inits,
            graph=graph,
            prod_top_refs=prod_top_refs,
        )

    public_class_ids = _expand_public_classes(public_exports, alias_edges, classes_by_id)
    prod_reachable = _propagate_reachability(
        graph,
        seed_refs=graph.initial_roots | prod_top_refs,
        seed_attrs=prod_attr_refs,
        seed_value_refs=prod_val_refs,
        public_class_ids=public_class_ids,
    )
    all_reachable = _propagate_reachability(
        graph,
        seed_refs=graph.initial_roots | prod_top_refs | test_top_refs,
        seed_attrs=prod_attr_refs | test_attr_refs,
        seed_value_refs=prod_val_refs | test_val_refs,
        public_class_ids=public_class_ids,
    )
    unreachable = tuple(
        sorted(
            sid
            for sid in graph.symbol_refs
            if sid not in all_reachable
            and ((owner := graph.method_owner.get(sid)) is None or owner in all_reachable)
        )
    )
    test_only = tuple(
        sorted(
            sid
            for sid in all_reachable - prod_reachable
            if (owner := graph.method_owner.get(sid)) is None or owner in prod_reachable
        )
    )
    beh_depths = _compute_behavioral_inheritance(classes_by_id, alias_edges)
    deep_classes = tuple(
        sorted((cid, d) for cid, d in beh_depths.items() if d > _MAX_BEHAVIORAL_INHERITANCE_DEPTH)
    )
    private_runtime_protocols = _collect_private_runtime_protocols(
        modules, classes_by_id, rc_calls, alias_edges, public_class_ids
    )
    return SymbolGraphReport(
        total_symbols=len(graph.symbol_refs),
        unreachable_symbols=unreachable,
        test_only_symbols=test_only,
        passthrough_callables=tuple(sorted(graph.passthroughs.items())),
        deep_behavioral_classes=deep_classes,
        private_runtime_protocols=private_runtime_protocols,
    )


@functools.lru_cache(maxsize=1)
def repo_symbol_graph_report() -> SymbolGraphReport:
    """Return cached symbol-graph analysis for the live repository."""
    return analyze_symbol_graph()


def partition_test_only_symbols(
    symbols: tuple[str, ...],
) -> tuple[list[str], list[str], list[str]]:
    """Bucket test-only symbols into ``(offline_compile, reference, other)``."""
    compile_only: list[str] = []
    ref_only: list[str] = []
    other: list[str] = []
    for sid in symbols:
        mod, _, sym = sid.partition(":")
        lowered = sym.lower()
        if (
            mod.endswith("._compile")
            or "compile" in lowered
            or lowered.startswith(("_build_triton", "_default_arg_type", "build_kernel_source"))
        ):
            compile_only.append(sid)
        elif mod.endswith((".reference", "_reference")):
            ref_only.append(sid)
        else:
            other.append(sid)
    return compile_only, ref_only, other


def test_no_unreachable_symbols_in_src() -> None:
    """Block 0-caller dead functions, classes, and methods across src/piper_kernels/."""
    report = repo_symbol_graph_report()
    assert not report.unreachable_symbols, (
        "Unreachable symbols with 0 callers in src/, scripts/, benchmarks/, or tests/:\n"
        + "\n".join(f"  - {sid}" for sid in report.unreachable_symbols)
    )


def test_no_uncategorized_test_only_symbols_in_src() -> None:
    """Keep non-compile, non-reference test-only src/ symbols at zero."""
    report = repo_symbol_graph_report()
    _, _, other = partition_test_only_symbols(report.test_only_symbols)
    assert not other, (
        "Uncategorized test-only symbols in src/ (wire into production, move to tests/, "
        "or place in a *_reference/_compile module):\n" + "\n".join(f"  - {sid}" for sid in other)
    )


def test_no_pure_passthrough_callables_in_src() -> None:
    """Block zero-logic eta-reducible pass-through wrappers across src/piper_kernels/."""
    report = repo_symbol_graph_report()
    assert not report.passthrough_callables, (
        "Pure pass-through callables are disallowed (use a direct import/alias or call target):\n"
        + "\n".join(f"  - {sid} -> {target}(...)" for sid, target in report.passthrough_callables)
    )


def test_behavioral_inheritance_and_private_runtime_protocols() -> None:
    """Cap concrete behavioral inheritance depth at 1 and ban private @runtime_checkable."""
    report = repo_symbol_graph_report()
    assert not report.deep_behavioral_classes, (
        f"Concrete behavioral inheritance depth must be <= {_MAX_BEHAVIORAL_INHERITANCE_DEPTH} "
        f"(prefer composition): {report.deep_behavioral_classes}"
    )
    assert not report.private_runtime_protocols, (
        "Private @runtime_checkable protocols are disallowed (use concrete types internally): "
        f"{report.private_runtime_protocols}"
    )


def test_symbol_graph_detectors_catch_violations(tmp_path: Path) -> None:
    """Verify dead-symbol, pass-through, inheritance-depth, and protocol detectors fail red."""
    src = tmp_path / "src" / "mini"
    sub = src / "sub"
    tests = tmp_path / "tests"
    sub.mkdir(parents=True)
    tests.mkdir(parents=True)

    (src / "__init__.py").write_text(
        "from ._api import PublicObj, PublicProto, narrow_wrap, public_fn\n"
        '__all__ = ["PublicObj", "PublicProto", "narrow_wrap", "public_fn"]\n',
        encoding="utf-8",
    )
    (sub / "__init__.py").write_text("", encoding="utf-8")
    (sub / "mod.py").write_text(
        "class SubBase:\n    pass\nclass SubMid(SubBase):\n    pass\n",
        encoding="utf-8",
    )
    (src / "_dead_unimported.py").write_text(
        "def _never_called() -> int:\n    return 1\n_TABLE = (_never_called,)\n",
        encoding="utf-8",
    )
    (src / "reference.py").write_text(
        "def dead_reference() -> int:\n    return 0\n",
        encoding="utf-8",
    )
    (src / "_mod_a.py").write_text(
        "FLAG = 0\n\ndef live_a() -> int:\n    return 1\n\n"
        "def shared_name() -> int:\n    return 2\n",
        encoding="utf-8",
    )
    (src / "_mod_b.py").write_text(
        "def shared_name() -> int:\n    return 3\n",
        encoding="utf-8",
    )
    (src / "_mod_c.py").write_text(
        "def fn_from() -> int:\n    return 5\n\ndef fn_imp() -> int:\n    return 6\n",
        encoding="utf-8",
    )
    (src / "_pkg_reexport.py").write_text(
        "import mini._mod_c as m_imp\nfrom . import _mod_c as m_from\n",
        encoding="utf-8",
    )
    (src / "_mod_val.py").write_text(
        "def via_value() -> int:\n    return 4\n",
        encoding="utf-8",
    )
    (src / "_api.py").write_text(
        dedent(
            """
            from dataclasses import dataclass
            from typing import Protocol, runtime_checkable
            from typing import runtime_checkable as rc

            from . import _mod_a, _mod_b, _mod_val, _pkg_reexport, sub

            @runtime_checkable
            class PublicProto(Protocol):
                def ok(self) -> None: ...

            @runtime_checkable
            class InternalProto(Protocol):
                def ping(self) -> None: ...

            @rc
            class _AliasedPrivate(Protocol):
                def pong(self) -> None: ...

            class CallFormProto(Protocol):
                def zap(self) -> None: ...

            rc(CallFormProto)

            @dataclass
            class DataBase:
                x: int
            @dataclass
            class DataMid(DataBase):
                y: int
            @dataclass
            class DataLeaf(DataMid):
                z: int

            class BehBase:
                pass
            class BehMid(BehBase):
                pass
            class BehDeep(BehMid):
                pass
            class DeepViaSubpkg(sub.mod.SubMid):
                pass

            class _Inner:
                def work(self, x: int) -> int:
                    return x + 1

            class PublicObj:
                def __init__(self) -> None:
                    self._inner = _Inner()
                def live_method(self, x: int) -> int:
                    return self._inner.work(x) + 1
                def proxy_method(self, x: int) -> int:
                    return self._inner.work(x)
                def _dead_method(self) -> int:
                    return 0

            def _wide_helper(x: int, *, extra: int = 0) -> int:
                return x + extra

            def narrow_wrap(x: int) -> int:
                return _wide_helper(x)

            def _impl(x: int) -> int:
                return x * 2

            def passthrough_fn(x: int) -> int:
                return _impl(x)

            def _dead_leaf(x: int) -> int:
                return x + 3

            def dead_fn(x: int) -> int:
                return _dead_leaf(x)

            def test_only_helper(x: int) -> int:
                return x + 10

            def _fake_helper(x: int) -> int:
                return x + 1

            @op.register_fake
            def _op_fake(x: int) -> int:
                return _fake_helper(x)

            def _get_val_mod():
                return _mod_val

            def public_fn(x: int) -> int:
                _mod_a.FLAG = 1
                _ = (
                    DataLeaf(1, 2, 3),
                    BehDeep(),
                    DeepViaSubpkg(),
                    passthrough_fn(x),
                    _mod_a.live_a(),
                    _mod_b.shared_name(),
                    _pkg_reexport.m_from.fn_from(),
                    _pkg_reexport.m_imp.fn_imp(),
                    _get_val_mod().via_value(),
                )
                return PublicObj().live_method(x)
            """
        ).lstrip(),
        encoding="utf-8",
    )
    (tests / "test_mini.py").write_text(
        "from mini._api import test_only_helper\nassert test_only_helper(1) == 11\n",
        encoding="utf-8",
    )

    report = analyze_symbol_graph(
        repo_root=tmp_path,
        src_root=src,
        pkg="mini",
        public_inits=frozenset({"src/mini/__init__.py"}),
        prod_external_dirs=(),
        test_dirs=(tests,),
    )
    assert "mini._api:dead_fn" in report.unreachable_symbols
    assert "mini._api:_dead_leaf" in report.unreachable_symbols
    assert "mini._api:PublicObj._dead_method" in report.unreachable_symbols
    assert "mini._dead_unimported:_never_called" in report.unreachable_symbols
    assert "mini.reference:dead_reference" in report.unreachable_symbols
    assert "mini._mod_a:shared_name" in report.unreachable_symbols
    assert "mini._mod_a:live_a" not in report.unreachable_symbols
    assert "mini._mod_b:shared_name" not in report.unreachable_symbols
    assert "mini._mod_c:fn_from" not in report.unreachable_symbols
    assert "mini._mod_c:fn_imp" not in report.unreachable_symbols
    assert "mini.sub.mod:SubBase" not in report.unreachable_symbols
    assert "mini.sub.mod:SubMid" not in report.unreachable_symbols
    assert "mini._mod_val:via_value" not in report.unreachable_symbols
    assert "mini._api:test_only_helper" not in report.unreachable_symbols
    assert "mini._api:test_only_helper" in report.test_only_symbols
    assert partition_test_only_symbols(report.test_only_symbols)[2] == [
        "mini._api:test_only_helper"
    ]
    assert "mini._api:_op_fake" not in report.unreachable_symbols
    assert "mini._api:_fake_helper" not in report.unreachable_symbols

    pt_sids = {sid for sid, _ in report.passthrough_callables}
    assert "mini._api:passthrough_fn" in pt_sids
    assert "mini._api:PublicObj.proxy_method" in pt_sids
    assert "mini._api:narrow_wrap" not in pt_sids

    assert ("mini._api:BehDeep", 2) in report.deep_behavioral_classes
    assert ("mini._api:DeepViaSubpkg", 2) in report.deep_behavioral_classes

    proto_names = {name for _, _, name in report.private_runtime_protocols}
    assert proto_names == {"InternalProto", "_AliasedPrivate", "CallFormProto"}
    assert "PublicProto" not in proto_names
