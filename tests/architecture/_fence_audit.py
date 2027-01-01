"""Static AST audit for AMD RDNA4 ``lds_only_fence_options`` coverage and barrier safety.

1. **Coverage audit**: Every multi-warp Triton/Gluon kernel launch outside ``_nvidia/``
   whose kernel (or any transitive JIT callee) executes a cross-warp barrier op must opt
   in via ``lds_only_fence_options(...)`` / ``LDS_ONLY_FENCE_ATTRS`` (directly or via an
   options helper/attribute), unless explicitly listed in the exact unsafe allowlist.
2. **Global-barrier safety audit**: Any kernel (or transitive JIT callee) containing
   ``tl.debug_barrier()`` or ``scope="sys"`` must NEVER receive unconditional
   ``lds_only_fence_options(...)`` / ``LDS_ONLY_FENCE_ATTRS`` — any opt-in must pass a
   non-trivial ``allow=...`` guard (unless explicitly listed in the exact allowlist of
   disjoint-column register-pressure scheduling barriers).
"""

from __future__ import annotations

import ast
from collections.abc import Iterable
from dataclasses import dataclass

from ._helpers import callable_name
from ._pdl_audit import (
    ImportBinding,
    ModuleEntry,
    SymbolRef,
    _build_import_maps,
    _collect_target_names,
    _is_jit_fn,
    _iter_functions,
    _iter_own_nodes,
    _resolve_expr_symbol,
    entries_from_sources,
    src_module_entries,
)

# Triton / Gluon primitives that lower to cross-warp LDS synchronization barriers on RDNA4.
_CROSS_WARP_BARRIER_OPS: frozenset[str] = frozenset(
    {
        "sum",
        "max",
        "min",
        "argmax",
        "argmin",
        "cumsum",
        "cumprod",
        "associative_scan",
        "histogram",
        "sort",
        "topk",
        "gather",
        "dot",
        "dot_scaled",
        "permute",
        "trans",
        "reduce",
        "debug_barrier",
        "barrier",
        "convert_layout",
    }
)

# (opted_in, unconditional): unconditional implies opted_in.
type FenceState = tuple[bool, bool]
_NONE: FenceState = (False, False)
_CONDITIONAL: FenceState = (True, False)
_UNCONDITIONAL: FenceState = (True, True)


@dataclass(slots=True)
class _AuditState:
    local_defs: dict[str, set[str]]
    import_maps: dict[str, dict[str, ImportBinding]]
    class_fields: dict[SymbolRef, list[str]]
    class_field_types: dict[tuple[SymbolRef, str], set[SymbolRef]]
    fn_params: dict[SymbolRef, list[str]]
    fn_return_classes: dict[SymbolRef, set[SymbolRef]]
    method_return_classes: dict[tuple[SymbolRef, str], set[SymbolRef]]
    symbols: dict[SymbolRef, FenceState]
    tuple_returns: dict[SymbolRef, tuple[FenceState, ...]]
    attr_states: dict[tuple[SymbolRef, str], FenceState]
    helper_param_taints: dict[SymbolRef, dict[str, FenceState]]

    def resolve(self, expr: ast.expr, mod_name: str) -> SymbolRef | None:
        return _resolve_expr_symbol(expr, mod_name, self.local_defs, self.import_maps)


def _join(a: FenceState, b: FenceState) -> FenceState:
    return (a[0] or b[0], a[1] or b[1])


def _merge_entry[K](mapping: dict[K, FenceState], key: K, state: FenceState) -> bool:
    if state == _NONE:
        return False
    prev = mapping.get(key, _NONE)
    nxt = _join(prev, state)
    if nxt != prev:
        mapping[key] = nxt
        return True
    return False


def _merge_tuple_entry(
    mapping: dict[SymbolRef, tuple[FenceState, ...]],
    key: SymbolRef,
    slots: tuple[FenceState, ...],
) -> bool:
    if not any(s != _NONE for s in slots):
        return False
    prev = mapping.get(key)
    if prev is None or len(prev) != len(slots):
        mapping[key] = slots
        return True
    nxt = tuple(_join(a, b) for a, b in zip(prev, slots, strict=True))
    if nxt != prev:
        mapping[key] = nxt
        return True
    return False


def _is_true_const(expr: ast.expr) -> bool:
    return isinstance(expr, ast.Constant) and expr.value is True


def _is_false_const(expr: ast.expr) -> bool:
    return isinstance(expr, ast.Constant) and expr.value is False


def _is_one_const(expr: ast.expr) -> bool:
    return isinstance(expr, ast.Constant) and type(expr.value) is int and expr.value == 1


def _resolve_annotation_classes(
    ann: ast.expr | None,
    mod_name: str,
    local_defs: dict[str, set[str]],
    import_maps: dict[str, dict[str, ImportBinding]],
    known_classes: set[SymbolRef],
) -> set[SymbolRef]:
    """Extract known class ``SymbolRef``s from a type annotation (handling ``X | None``)."""
    if ann is None:
        return set()
    if isinstance(ann, ast.BinOp) and isinstance(ann.op, ast.BitOr):
        return _resolve_annotation_classes(
            ann.left, mod_name, local_defs, import_maps, known_classes
        ) | _resolve_annotation_classes(ann.right, mod_name, local_defs, import_maps, known_classes)
    if isinstance(ann, ast.Subscript):
        return _resolve_annotation_classes(
            ann.value, mod_name, local_defs, import_maps, known_classes
        )
    if isinstance(ann, ast.Constant) and isinstance(ann.value, str):
        try:
            parsed = ast.parse(ann.value, mode="eval").body
        except SyntaxError:
            return set()
        return _resolve_annotation_classes(parsed, mod_name, local_defs, import_maps, known_classes)
    ref = _resolve_expr_symbol(ann, mod_name, local_defs, import_maps)
    return {ref} if ref is not None and ref in known_classes else set()


def _scan_jit_fn_flags(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    mod_name: str,
    state: _AuditState,
) -> tuple[bool, bool, set[SymbolRef]]:
    has_bar = False
    has_global_bar = False
    callees: set[SymbolRef] = set()
    for node in _iter_own_nodes(fn):
        if not isinstance(node, ast.Call):
            continue
        if (
            isinstance(node.func, ast.Attribute)
            and node.func.attr in _CROSS_WARP_BARRIER_OPS
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in ("tl", "gl")
        ):
            has_bar = True
            if node.func.attr == "debug_barrier":
                has_global_bar = True
        if any(
            kw.arg == "scope" and isinstance(kw.value, ast.Constant) and kw.value.value == "sys"
            for kw in node.keywords
        ):
            has_global_bar = True
        ref = state.resolve(node.func, mod_name)
        if ref is not None:
            callees.add(ref)
    return has_bar, has_global_bar, callees


def _collect_kernel_flags(
    entries: dict[str, ModuleEntry],
    state: _AuditState,
) -> tuple[set[SymbolRef], set[SymbolRef]]:
    """Return ``(barrier_kernels, global_barrier_kernels)`` closed over JIT callees."""
    jit_info: dict[SymbolRef, tuple[bool, bool, set[SymbolRef]]] = {
        (mod_name, fn.name): _scan_jit_fn_flags(fn, mod_name, state)
        for mod_name, entry in entries.items()
        for fn in _iter_functions(entry.tree)
        if _is_jit_fn(fn)
    }

    def _transitive(ref: SymbolRef, seen: set[SymbolRef] | None = None) -> tuple[bool, bool]:
        visited = set() if seen is None else seen
        if ref in visited or ref not in jit_info:
            return False, False
        visited.add(ref)
        bar, gbar, callees = jit_info[ref]
        for callee in callees:
            c_bar, c_gbar = _transitive(callee, visited)
            bar = bar or c_bar
            gbar = gbar or c_gbar
        return bar, gbar

    barrier_kernels: set[SymbolRef] = set()
    global_barrier_kernels: set[SymbolRef] = set()
    for ref in jit_info:
        bar, gbar = _transitive(ref)
        if bar:
            barrier_kernels.add(ref)
        if gbar:
            global_barrier_kernels.add(ref)
    return barrier_kernels, global_barrier_kernels


def _lds_options_call_state(call: ast.Call) -> FenceState:
    req_expr = (
        call.args[0]
        if call.args
        else next((kw.value for kw in call.keywords if kw.arg == "requested"), None)
    )
    if req_expr is not None and _is_false_const(req_expr):
        return _NONE
    allow_kw = next((kw.value for kw in call.keywords if kw.arg == "allow"), None)
    if allow_kw is not None:
        if _is_false_const(allow_kw):
            return _NONE
        return _UNCONDITIONAL if _is_true_const(allow_kw) else _CONDITIONAL
    return _UNCONDITIONAL


def _infer_expr_classes(  # noqa: PLR0911 - concise receiver type inference
    expr: ast.expr,
    var_classes: dict[str, set[SymbolRef]],
    mod_name: str,
    audit: _AuditState,
) -> set[SymbolRef]:
    if isinstance(expr, ast.Name):
        return set(var_classes.get(expr.id, ()))
    if isinstance(expr, ast.IfExp):
        return _infer_expr_classes(expr.body, var_classes, mod_name, audit) | _infer_expr_classes(
            expr.orelse, var_classes, mod_name, audit
        )
    if isinstance(expr, ast.Attribute):
        owner_classes = _infer_expr_classes(expr.value, var_classes, mod_name, audit)
        out: set[SymbolRef] = set()
        for cls_ref in owner_classes:
            out.update(audit.class_field_types.get((cls_ref, expr.attr), ()))
        return out
    if isinstance(expr, ast.Call):
        if callable_name(expr.func) == "replace" and expr.args:
            return _infer_expr_classes(expr.args[0], var_classes, mod_name, audit)
        ref = audit.resolve(expr.func, mod_name)
        if ref is not None:
            if ref in audit.class_fields:
                return {ref}
            if ref in audit.fn_return_classes:
                return set(audit.fn_return_classes[ref])
        if isinstance(expr.func, ast.Attribute):
            # Classmethod/factory call like ``ConvRotHeadEpilogue.prepare(...)`` or method call.
            cls_ref = audit.resolve(expr.func.value, mod_name)
            owners = (
                {cls_ref}
                if cls_ref is not None and cls_ref in audit.class_fields
                else _infer_expr_classes(expr.func.value, var_classes, mod_name, audit)
            )
            out = set()
            for owner in owners:
                out.update(audit.method_return_classes.get((owner, expr.func.attr), ()))
            return out
    return set()


def _update_var_classes_from_stmt(
    stmt: ast.AST,
    var_classes: dict[str, set[SymbolRef]],
    known_classes: set[SymbolRef],
    mod_name: str,
    audit: _AuditState,
) -> bool:
    changed = False
    if isinstance(stmt, ast.Assign):
        inferred = _infer_expr_classes(stmt.value, var_classes, mod_name, audit)
        if inferred:
            for target in stmt.targets:
                if isinstance(target, ast.Name):
                    dst = var_classes.setdefault(target.id, set())
                    if not inferred.issubset(dst):
                        dst.update(inferred)
                        changed = True
    elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
        inferred = _resolve_annotation_classes(
            stmt.annotation, mod_name, audit.local_defs, audit.import_maps, known_classes
        )
        if stmt.value is not None:
            inferred |= _infer_expr_classes(stmt.value, var_classes, mod_name, audit)
        if inferred:
            dst = var_classes.setdefault(stmt.target.id, set())
            if not inferred.issubset(dst):
                dst.update(inferred)
                changed = True
    return changed


def _infer_fn_var_classes(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    mod_name: str,
    audit: _AuditState,
    *,
    owner_class: SymbolRef | None = None,
    inherited: dict[str, set[SymbolRef]] | None = None,
) -> dict[str, set[SymbolRef]]:
    known_classes = set(audit.class_fields)
    var_classes: dict[str, set[SymbolRef]] = (
        {} if inherited is None else {k: set(v) for k, v in inherited.items()}
    )
    all_args = [*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs]
    for arg in all_args:
        cls_set = _resolve_annotation_classes(
            arg.annotation, mod_name, audit.local_defs, audit.import_maps, known_classes
        )
        if cls_set:
            var_classes.setdefault(arg.arg, set()).update(cls_set)
    if owner_class is not None and all_args and all_args[0].arg in ("self", "cls"):
        var_classes.setdefault(all_args[0].arg, set()).add(owner_class)

    nodes = list(_iter_own_nodes(fn))
    for _ in range(3):
        if not any(
            _update_var_classes_from_stmt(stmt, var_classes, known_classes, mod_name, audit)
            for stmt in nodes
        ):
            break
    return var_classes


def _attr_fence_state(
    owner: ast.expr,
    attr: str,
    var_classes: dict[str, set[SymbolRef]],
    mod_name: str,
    audit: _AuditState,
) -> FenceState:
    owners = _infer_expr_classes(owner, var_classes, mod_name, audit)
    cls_ref = audit.resolve(owner, mod_name)
    if cls_ref is not None and cls_ref in audit.class_fields:
        owners.add(cls_ref)
    acc = _NONE
    for owner_cls in owners:
        acc = _join(acc, audit.attr_states.get((owner_cls, attr), _NONE))
    return acc


def _expr_state(  # noqa: PLR0911, PLR0912 - concise AST expression classifier
    expr: ast.expr,
    tainted: dict[str, FenceState],
    var_classes: dict[str, set[SymbolRef]],
    mod_name: str,
    audit: _AuditState,
) -> FenceState:
    if isinstance(expr, ast.Name):
        if expr.id == "LDS_ONLY_FENCE_ATTRS":
            return _UNCONDITIONAL
        if expr.id in tainted:
            return tainted[expr.id]
        ref = audit.resolve(expr, mod_name)
        return audit.symbols.get(ref, _NONE) if ref is not None else _NONE

    if isinstance(expr, ast.Attribute):
        if expr.attr == "LDS_ONLY_FENCE_ATTRS":
            return _UNCONDITIONAL
        ref = audit.resolve(expr, mod_name)
        if ref is not None and ref in audit.symbols:
            return audit.symbols[ref]
        return _attr_fence_state(expr.value, expr.attr, var_classes, mod_name, audit)

    if isinstance(expr, ast.Subscript):
        if (
            isinstance(expr.value, ast.Call)
            and isinstance(expr.slice, ast.Constant)
            and isinstance(expr.slice.value, int)
        ):
            ref = audit.resolve(expr.value.func, mod_name)
            if ref is not None and ref in audit.tuple_returns:
                slots = audit.tuple_returns[ref]
                idx = expr.slice.value
                if -len(slots) <= idx < len(slots):
                    return slots[idx]
        return _NONE

    if isinstance(expr, ast.Starred):
        return _expr_state(expr.value, tainted, var_classes, mod_name, audit)

    if isinstance(expr, (ast.Tuple, ast.List)):
        acc = _NONE
        for elt in expr.elts:
            acc = _join(acc, _expr_state(elt, tainted, var_classes, mod_name, audit))
        return acc

    if isinstance(expr, ast.Dict):
        acc = _NONE
        for key, val in zip(expr.keys, expr.values, strict=True):
            if key is None or (isinstance(key, ast.Constant) and key.value == "llvm_fn_attrs"):
                acc = _join(acc, _expr_state(val, tainted, var_classes, mod_name, audit))
        return acc

    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.BitOr):
        return _join(
            _expr_state(expr.left, tainted, var_classes, mod_name, audit),
            _expr_state(expr.right, tainted, var_classes, mod_name, audit),
        )

    if isinstance(expr, ast.IfExp):
        return _join(
            _expr_state(expr.body, tainted, var_classes, mod_name, audit),
            _expr_state(expr.orelse, tainted, var_classes, mod_name, audit),
        )

    if isinstance(expr, ast.Call):
        return _call_state(expr, tainted, var_classes, mod_name, audit)

    return _NONE


def _call_state(
    call: ast.Call,
    tainted: dict[str, FenceState],
    var_classes: dict[str, set[SymbolRef]],
    mod_name: str,
    audit: _AuditState,
) -> FenceState:
    bare = callable_name(call.func)
    if bare == "lds_only_fence_options":
        return _lds_options_call_state(call)
    if bare in ("dict", "MappingProxyType"):
        acc = _NONE
        for arg in call.args:
            acc = _join(acc, _expr_state(arg, tainted, var_classes, mod_name, audit))
        for kw in call.keywords:
            if kw.arg is None or kw.arg == "llvm_fn_attrs":
                acc = _join(acc, _expr_state(kw.value, tainted, var_classes, mod_name, audit))
        return acc
    ref = audit.resolve(call.func, mod_name)
    if ref is not None and ref in audit.symbols:
        return audit.symbols[ref]
    if isinstance(call.func, ast.Attribute):
        attr_st = _attr_fence_state(call.func.value, call.func.attr, var_classes, mod_name, audit)
        if attr_st != _NONE:
            return attr_st
    acc = _NONE
    for kw in call.keywords:
        if kw.arg is None or kw.arg == "llvm_fn_attrs":
            acc = _join(acc, _expr_state(kw.value, tainted, var_classes, mod_name, audit))
    return acc


def _call_tuple_slots(
    expr: ast.expr,
    tainted: dict[str, FenceState],
    var_classes: dict[str, set[SymbolRef]],
    mod_name: str,
    audit: _AuditState,
) -> tuple[FenceState, ...] | None:
    if isinstance(expr, (ast.Tuple, ast.List)):
        return tuple(_expr_state(e, tainted, var_classes, mod_name, audit) for e in expr.elts)
    if isinstance(expr, ast.Call):
        ref = audit.resolve(expr.func, mod_name)
        if ref is not None and ref in audit.tuple_returns:
            return audit.tuple_returns[ref]
    return None


def _apply_assign_target(
    target: ast.expr,
    value: ast.expr,
    tainted: dict[str, FenceState],
    var_classes: dict[str, set[SymbolRef]],
    mod_name: str,
    audit: _AuditState,
) -> bool:
    if isinstance(target, (ast.Tuple, ast.List)):
        slots = _call_tuple_slots(value, tainted, var_classes, mod_name, audit)
        if slots is not None and len(slots) == len(target.elts):
            changed = False
            for elt, slot_st in zip(target.elts, slots, strict=True):
                if slot_st != _NONE:
                    for name in _collect_target_names(elt):
                        changed |= _merge_entry(tainted, name, slot_st)
            return changed
        return False

    st = _expr_state(value, tainted, var_classes, mod_name, audit)
    if st == _NONE:
        return False
    changed = False
    for name in _collect_target_names(target):
        changed |= _merge_entry(tainted, name, st)
    if (
        isinstance(target, ast.Subscript)
        and isinstance(target.value, ast.Name)
        and isinstance(target.slice, ast.Constant)
        and target.slice.value == "llvm_fn_attrs"
    ):
        changed |= _merge_entry(tainted, target.value.id, st)
    return changed


def _apply_dict_update(
    call: ast.Call,
    tainted: dict[str, FenceState],
    var_classes: dict[str, set[SymbolRef]],
    mod_name: str,
    audit: _AuditState,
) -> bool:
    if not (
        isinstance(call.func, ast.Attribute)
        and isinstance(call.func.value, ast.Name)
        and call.func.attr == "update"
    ):
        return False
    st = _NONE
    for arg in call.args:
        st = _join(st, _expr_state(arg, tainted, var_classes, mod_name, audit))
    for kw in call.keywords:
        if kw.arg is None or kw.arg == "llvm_fn_attrs":
            st = _join(st, _expr_state(kw.value, tainted, var_classes, mod_name, audit))
    return _merge_entry(tainted, call.func.value.id, st)


def _propagate_stmts(
    stmts: Iterable[ast.AST],
    tainted: dict[str, FenceState],
    var_classes: dict[str, set[SymbolRef]],
    mod_name: str,
    audit: _AuditState,
) -> bool:
    changed = False
    for stmt in stmts:
        if isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                changed |= _apply_assign_target(
                    target, stmt.value, tainted, var_classes, mod_name, audit
                )
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            changed |= _apply_assign_target(
                stmt.target, stmt.value, tainted, var_classes, mod_name, audit
            )
        elif (
            isinstance(stmt, ast.AugAssign)
            and isinstance(stmt.op, ast.BitOr)
            and isinstance(stmt.target, ast.Name)
        ):
            st = _expr_state(stmt.value, tainted, var_classes, mod_name, audit)
            changed |= _merge_entry(tainted, stmt.target.id, st)
        elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            changed |= _apply_dict_update(stmt.value, tainted, var_classes, mod_name, audit)
    return changed


def _tainted_vars_for_fn(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    mod_name: str,
    audit: _AuditState,
    var_classes: dict[str, set[SymbolRef]],
    *,
    inherited: dict[str, FenceState] | None = None,
) -> dict[str, FenceState]:
    nodes = list(_iter_own_nodes(fn))
    tainted: dict[str, FenceState] = {} if inherited is None else dict(inherited)
    while _propagate_stmts(nodes, tainted, var_classes, mod_name, audit):
        pass
    return tainted


def _seed_module_constants(mod_name: str, entry: ModuleEntry, audit: _AuditState) -> bool:
    changed = False
    local_consts: dict[str, FenceState] = {}
    empty_classes: dict[str, set[SymbolRef]] = {}
    for stmt in entry.tree.body:
        targets: list[ast.expr]
        if isinstance(stmt, ast.Assign):
            value, targets = stmt.value, stmt.targets
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            value, targets = stmt.value, [stmt.target]
        else:
            continue
        st = _expr_state(value, local_consts, empty_classes, mod_name, audit)
        if st == _NONE:
            continue
        for target in targets:
            for name in _collect_target_names(target):
                _merge_entry(local_consts, name, st)
                changed |= _merge_entry(audit.symbols, (mod_name, name), st)
    return changed


def _propagate_call_sites(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    tainted: dict[str, FenceState],
    var_classes: dict[str, set[SymbolRef]],
    mod_name: str,
    audit: _AuditState,
) -> bool:
    changed = False
    for node in _iter_own_nodes(fn):
        if not isinstance(node, ast.Call):
            continue
        ref = audit.resolve(node.func, mod_name)
        if ref is None:
            continue
        if ref in audit.class_fields:
            fields = audit.class_fields[ref]
            for idx, arg in enumerate(node.args):
                if idx < len(fields):
                    st = _expr_state(arg, tainted, var_classes, mod_name, audit)
                    changed |= _merge_entry(audit.attr_states, (ref, fields[idx]), st)
            for kw in node.keywords:
                if kw.arg is not None and kw.arg in fields:
                    st = _expr_state(kw.value, tainted, var_classes, mod_name, audit)
                    changed |= _merge_entry(audit.attr_states, (ref, kw.arg), st)
        params = audit.fn_params.get(ref, ())
        bucket = audit.helper_param_taints.setdefault(ref, {})
        for idx, arg in enumerate(node.args):
            if idx < len(params):
                st = _expr_state(arg, tainted, var_classes, mod_name, audit)
                changed |= _merge_entry(bucket, params[idx], st)
        for kw in node.keywords:
            if kw.arg is not None:
                st = _expr_state(kw.value, tainted, var_classes, mod_name, audit)
                changed |= _merge_entry(bucket, kw.arg, st)
    return changed


def _record_fn_returns(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    mod_name: str,
    audit: _AuditState,
    *,
    owner_class: SymbolRef | None = None,
    inherited: dict[str, FenceState] | None = None,
) -> bool:
    var_classes = _infer_fn_var_classes(fn, mod_name, audit, owner_class=owner_class)
    tainted = _tainted_vars_for_fn(fn, mod_name, audit, var_classes, inherited=inherited)
    changed = False
    scalar = _NONE
    tuple_slots: tuple[FenceState, ...] | None = None
    for node in _iter_own_nodes(fn):
        if not (isinstance(node, ast.Return) and node.value is not None):
            continue
        if isinstance(node.value, ast.Tuple):
            slots = tuple(
                _expr_state(e, tainted, var_classes, mod_name, audit) for e in node.value.elts
            )
            if tuple_slots is None or len(tuple_slots) != len(slots):
                tuple_slots = slots
            else:
                tuple_slots = tuple(_join(a, b) for a, b in zip(tuple_slots, slots, strict=True))
        else:
            scalar = _join(scalar, _expr_state(node.value, tainted, var_classes, mod_name, audit))
    if owner_class is not None:
        return _merge_entry(audit.attr_states, (owner_class, fn.name), scalar)
    ref = (mod_name, fn.name)
    if tuple_slots is not None:
        changed |= _merge_tuple_entry(audit.tuple_returns, ref, tuple_slots)
    if scalar != _NONE:
        changed |= _merge_entry(audit.symbols, ref, scalar)
    return changed


def _run_taint_fixed_point(entries: dict[str, ModuleEntry], audit: _AuditState) -> None:
    """Propagate fence-option taints across constants, class fields, helpers, and returns."""
    active = [(m, e) for m, e in entries.items() if "._nvidia" not in m]
    for _ in range(6):
        changed = False
        for mod_name, entry in active:
            changed |= _seed_module_constants(mod_name, entry, audit)
        for mod_name, entry in active:
            for stmt in entry.tree.body:
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and not _is_jit_fn(
                    stmt
                ):
                    inherited = audit.helper_param_taints.get((mod_name, stmt.name))
                    vc = _infer_fn_var_classes(stmt, mod_name, audit)
                    tainted = _tainted_vars_for_fn(stmt, mod_name, audit, vc, inherited=inherited)
                    changed |= _propagate_call_sites(stmt, tainted, vc, mod_name, audit)
                    changed |= _record_fn_returns(stmt, mod_name, audit, inherited=inherited)
                elif isinstance(stmt, ast.ClassDef):
                    cls_ref = (mod_name, stmt.name)
                    for item in stmt.body:
                        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            vc = _infer_fn_var_classes(item, mod_name, audit, owner_class=cls_ref)
                            tainted = _tainted_vars_for_fn(item, mod_name, audit, vc)
                            changed |= _propagate_call_sites(item, tainted, vc, mod_name, audit)
                            changed |= _record_fn_returns(
                                item, mod_name, audit, owner_class=cls_ref
                            )
        if not changed:
            break


def _launch_fence_state(
    call: ast.Call,
    tainted: dict[str, FenceState],
    var_classes: dict[str, set[SymbolRef]],
    mod_name: str,
    audit: _AuditState,
) -> FenceState:
    acc = _NONE
    for kw in call.keywords:
        if kw.arg is None or kw.arg == "llvm_fn_attrs":
            acc = _join(acc, _expr_state(kw.value, tainted, var_classes, mod_name, audit))
    return acc


def _collect_local_kernel_aliases(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    mod_name: str,
    audit: _AuditState,
    known_kernels: set[SymbolRef],
) -> dict[str, set[SymbolRef]]:
    """Resolve local kernel aliases like ``kernel = k1 if cond else k2``."""
    aliases: dict[str, set[SymbolRef]] = {}

    def _resolve_kexpr(expr: ast.expr) -> set[SymbolRef]:
        if isinstance(expr, ast.IfExp):
            return _resolve_kexpr(expr.body) | _resolve_kexpr(expr.orelse)
        if isinstance(expr, ast.Name) and expr.id in aliases:
            return set(aliases[expr.id])
        ref = audit.resolve(expr, mod_name)
        return {ref} if ref is not None and ref in known_kernels else set()

    for node in _iter_own_nodes(fn):
        if isinstance(node, ast.Assign):
            refs = _resolve_kexpr(node.value)
            if refs:
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        aliases.setdefault(target.id, set()).update(refs)
    return aliases


def _iter_direct_nested_defs(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
) -> list[ast.FunctionDef | ast.AsyncFunctionDef]:
    found: list[ast.FunctionDef | ast.AsyncFunctionDef] = []
    stack: list[ast.AST] = list(reversed(fn.body))
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            found.append(node)
            continue
        if isinstance(node, ast.ClassDef):
            continue
        stack.extend(reversed(list(ast.iter_child_nodes(node))))
    return found


def _collect_symbol_tables(
    entries: dict[str, ModuleEntry],
) -> tuple[dict[str, set[str]], dict[SymbolRef, list[str]], dict[SymbolRef, list[str]]]:
    local_defs: dict[str, set[str]] = {}
    class_fields: dict[SymbolRef, list[str]] = {}
    fn_params: dict[SymbolRef, list[str]] = {}
    for mod_name, entry in entries.items():
        defs: set[str] = set()
        for stmt in entry.tree.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                defs.add(stmt.name)
                if not _is_jit_fn(stmt):
                    fn_params[(mod_name, stmt.name)] = [
                        *(a.arg for a in stmt.args.posonlyargs),
                        *(a.arg for a in stmt.args.args),
                    ]
            elif isinstance(stmt, ast.ClassDef):
                defs.add(stmt.name)
                class_fields[(mod_name, stmt.name)] = [
                    item.target.id
                    for item in stmt.body
                    if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name)
                ]
            elif isinstance(stmt, ast.Assign):
                for target in stmt.targets:
                    defs.update(_collect_target_names(target))
            elif isinstance(stmt, ast.AnnAssign):
                defs.update(_collect_target_names(stmt.target))
        local_defs[mod_name] = defs
    return local_defs, class_fields, fn_params


def _collect_type_annotations(
    entries: dict[str, ModuleEntry],
    local_defs: dict[str, set[str]],
    import_maps: dict[str, dict[str, ImportBinding]],
    known_classes: set[SymbolRef],
) -> tuple[
    dict[tuple[SymbolRef, str], set[SymbolRef]],
    dict[SymbolRef, set[SymbolRef]],
    dict[tuple[SymbolRef, str], set[SymbolRef]],
]:
    class_field_types: dict[tuple[SymbolRef, str], set[SymbolRef]] = {}
    fn_return_classes: dict[SymbolRef, set[SymbolRef]] = {}
    method_return_classes: dict[tuple[SymbolRef, str], set[SymbolRef]] = {}
    for mod_name, entry in entries.items():
        for stmt in entry.tree.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and not _is_jit_fn(stmt):
                ret_cls = _resolve_annotation_classes(
                    stmt.returns, mod_name, local_defs, import_maps, known_classes
                )
                if ret_cls:
                    fn_return_classes[(mod_name, stmt.name)] = ret_cls
            elif isinstance(stmt, ast.ClassDef):
                cls_ref = (mod_name, stmt.name)
                for item in stmt.body:
                    if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                        ftypes = _resolve_annotation_classes(
                            item.annotation, mod_name, local_defs, import_maps, known_classes
                        )
                        if ftypes:
                            class_field_types[(cls_ref, item.target.id)] = ftypes
                    elif isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        ret_cls = _resolve_annotation_classes(
                            item.returns, mod_name, local_defs, import_maps, known_classes
                        )
                        if ret_cls:
                            method_return_classes[(cls_ref, item.name)] = ret_cls
    return class_field_types, fn_return_classes, method_return_classes


def _build_audit_state(entries: dict[str, ModuleEntry]) -> _AuditState:
    local_defs, class_fields, fn_params = _collect_symbol_tables(entries)
    import_maps = _build_import_maps(entries)
    class_field_types, fn_return_classes, method_return_classes = _collect_type_annotations(
        entries, local_defs, import_maps, set(class_fields)
    )
    return _AuditState(
        local_defs=local_defs,
        import_maps=import_maps,
        class_fields=class_fields,
        class_field_types=class_field_types,
        fn_params=fn_params,
        fn_return_classes=fn_return_classes,
        method_return_classes=method_return_classes,
        symbols={},
        tuple_returns={},
        attr_states={},
        helper_param_taints={},
    )


def audit_lds_only_fences(
    entries: dict[str, ModuleEntry],
) -> tuple[int, set[tuple[str, str]], set[tuple[str, str]]]:
    """Audit all non-NVIDIA kernel launches for LDS-only fence coverage and barrier safety.

    Returns ``(checked_launches, missing_opt_in, unsafe_unconditional)`` where each hit is
    ``(display_path, kernel_name)``.
    """
    audit = _build_audit_state(entries)
    barrier_kernels, global_barrier_kernels = _collect_kernel_flags(entries, audit)
    all_tracked = barrier_kernels | global_barrier_kernels
    _run_taint_fixed_point(entries, audit)

    checked = 0
    missing_opt_in: set[tuple[str, str]] = set()
    unsafe_unconditional: set[tuple[str, str]] = set()

    def _visit_host_fn(
        fn: ast.FunctionDef | ast.AsyncFunctionDef,
        mod_name: str,
        display_path: str,
        inherited: dict[str, FenceState],
        inherited_classes: dict[str, set[SymbolRef]],
        *,
        owner_class: SymbolRef | None = None,
    ) -> None:
        nonlocal checked
        if _is_jit_fn(fn):
            return
        fn_inherited = dict(inherited)
        for arg_name, st in audit.helper_param_taints.get((mod_name, fn.name), {}).items():
            _merge_entry(fn_inherited, arg_name, st)
        var_classes = _infer_fn_var_classes(
            fn, mod_name, audit, owner_class=owner_class, inherited=inherited_classes
        )
        tainted = _tainted_vars_for_fn(fn, mod_name, audit, var_classes, inherited=fn_inherited)
        local_kernels = _collect_local_kernel_aliases(fn, mod_name, audit, all_tracked)
        for node in _iter_own_nodes(fn):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Subscript)):
                continue
            target_expr = node.func.value
            direct = audit.resolve(target_expr, mod_name)
            krefs: set[SymbolRef] = (
                {direct}
                if direct is not None and direct in all_tracked
                else (
                    local_kernels.get(target_expr.id, set())
                    if isinstance(target_expr, ast.Name)
                    else set()
                )
            )
            if not krefs:
                continue
            is_single_warp = any(
                kw.arg == "num_warps" and _is_one_const(kw.value) for kw in node.keywords
            )
            fence_state = _launch_fence_state(node, tainted, var_classes, mod_name, audit)
            for kref in krefs:
                checked += 1
                if kref in barrier_kernels and not is_single_warp and not fence_state[0]:
                    missing_opt_in.add((display_path, kref[1]))
                if kref in global_barrier_kernels and fence_state[1]:
                    unsafe_unconditional.add((display_path, kref[1]))
        for child in _iter_direct_nested_defs(fn):
            _visit_host_fn(child, mod_name, display_path, tainted, var_classes)

    for mod_name, entry in entries.items():
        if "._nvidia" in mod_name or mod_name.startswith("piper_kernels._triton"):
            continue
        for stmt in entry.tree.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                _visit_host_fn(stmt, mod_name, entry.display_path, {}, {})
            elif isinstance(stmt, ast.ClassDef):
                cls_ref = (mod_name, stmt.name)
                for item in stmt.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        _visit_host_fn(
                            item, mod_name, entry.display_path, {}, {}, owner_class=cls_ref
                        )

    return checked, missing_opt_in, unsafe_unconditional


__all__ = [
    "audit_lds_only_fences",
    "entries_from_sources",
    "src_module_entries",
]
