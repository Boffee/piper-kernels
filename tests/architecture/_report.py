"""Zero-drift ARCHITECTURE.md renderer and on-demand Restructuring X-Ray report."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from ._helpers import (
    ALLOWED_COMPOSITE_FEATURE_EDGES,
    DOMAIN_LAYERS,
    L0_SHARED_MODULES,
    PUBLIC_PACKAGE_INITS,
    REPO_ROOT,
    SHARED_INTERNAL_TOOLBOXES,
    SRC_ROOT,
    ZERO_INTERNAL_DEP_MODULES,
    build_src_module_graph,
    feature_owner,
    iter_python_files,
    read_text,
)
from .test_archetypes import FOUR_ROLE_EXTRA_PRIVATE_FILES, FOUR_ROLE_FEATURES, THREE_ROLE_FEATURES
from .test_containment import (
    CONSTRUCTOR_TENSOR_INIT_HELPERS,
    REGISTERED_CUSTOM_OPS,
    TEST_PRIVATE_IMPORT_MAX,
    TEST_PRIVATE_MONKEYPATCH_MAX,
    TRITON_ALWAYS_COMPILE_ALLOWLIST,
    find_import_cycles,
)
from .test_symbol_graph import SymbolGraphReport, repo_symbol_graph_report

ARCHITECTURE_DOC_PATH = REPO_ROOT / "ARCHITECTURE.md"

_MACRO_LAYERS: dict[str, int] = {
    "attention": 3,
    "ops": 2,
    "weights": 1,
    "collectives": 1,
    "cache": 1,
    "l0_shared": 0,
    "l0_zero": 0,
}
_LAYER_TITLES: dict[int, str] = {
    3: "Layer 3 — Attention",
    2: "Layer 2 — Operators",
    1: "Layer 1 — Storage, Collectives & Cache",
    0: "Layer 0 — Shared Toolboxes",
}
_HEALTHY_PROPAGATION_COST = 0.05


def _module_macro_node(mod: str) -> str | None:
    parts = mod.split(".")
    if len(parts) < 2:
        return None
    top = parts[1]
    if top in ZERO_INTERNAL_DEP_MODULES:
        return "l0_zero"
    if top in L0_SHARED_MODULES:
        return "l0_shared"
    return top if top in DOMAIN_LAYERS else None


def _module_owner(mod: str) -> str:
    parts = mod.split(".")[1:]
    if not parts:
        return "root"
    if parts[0] in L0_SHARED_MODULES:
        return parts[0]
    if (fo := feature_owner(tuple(parts))) is not None:
        return fo.removeprefix("piper_kernels.")
    return parts[0]


def _transitive_reduction(edges: dict[str, set[str]]) -> dict[str, set[str]]:
    reduced: dict[str, set[str]] = {}
    for src, dsts in edges.items():
        keep: set[str] = set()
        for dst in dsts:
            stack = [nxt for nxt in dsts if nxt != dst]
            seen = set(stack)
            indirect = False
            while stack and not indirect:
                cur = stack.pop()
                if cur == dst:
                    indirect = True
                    break
                for nxt in edges.get(cur, ()):
                    if nxt not in seen:
                        seen.add(nxt)
                        stack.append(nxt)
            if not indirect:
                keep.add(dst)
        reduced[src] = keep
    return reduced


def _reachable_sets(adjacency: dict[str, set[str]]) -> dict[str, set[str]]:
    reach: dict[str, set[str]] = {}
    for mod in adjacency:
        seen: set[str] = set()
        stack = [mod]
        while stack:
            cur = stack.pop()
            if cur not in seen:
                seen.add(cur)
                stack.extend(adjacency.get(cur, ()))
        reach[mod] = seen
    return reach


def _longest_paths(adjacency: dict[str, set[str]], subset: set[str]) -> dict[str, tuple[str, ...]]:
    memo: dict[str, tuple[str, ...]] = {}
    visiting: set[str] = set()

    def dfs(node: str) -> tuple[str, ...]:
        if node in memo:
            return memo[node]
        if node in visiting:
            return (node,)
        visiting.add(node)
        best: tuple[str, ...] = ()
        for nxt in sorted(adjacency.get(node, ())):
            if nxt not in subset or nxt in visiting:
                continue
            cand = dfs(nxt)
            if len(cand) > len(best):
                best = cand
        visiting.remove(node)
        memo[node] = (node, *best)
        return memo[node]

    return {node: dfs(node) for node in sorted(subset)}


def _macro_edges(adjacency: dict[str, set[str]]) -> dict[str, set[str]]:
    edges: dict[str, set[str]] = {node: set() for node in _MACRO_LAYERS}
    for src, dsts in adjacency.items():
        sm = _module_macro_node(src)
        if sm is None:
            continue
        for dst in dsts:
            dm = _module_macro_node(dst)
            if dm is not None and dm != sm:
                edges[sm].add(dm)
    return edges


def _module_loc_map() -> dict[str, int]:
    loc: dict[str, int] = {}
    for path in iter_python_files(SRC_ROOT):
        rel = path.relative_to(SRC_ROOT)
        parts = rel.parts[:-1] if rel.name == "__init__.py" else (*rel.parts[:-1], rel.stem)
        mod = ".".join(("piper_kernels", *parts))
        loc[mod] = len(read_text(path).splitlines())
    return loc


def _is_compile_helper_symbol(sid: str) -> bool:
    mod, _, sym = sid.partition(":")
    lowered = sym.lower()
    return (
        mod.endswith("._compile")
        or "compile" in lowered
        or lowered.startswith(("_build_triton", "_default_arg_type", "build_kernel_source"))
    )


def _is_reference_symbol(sid: str) -> bool:
    mod = sid.partition(":")[0]
    return mod.endswith((".reference", "_reference"))


def _partition_test_only(
    symbols: tuple[str, ...],
) -> tuple[list[str], list[str], list[str]]:
    compile_only: list[str] = []
    ref_only: list[str] = []
    other: list[str] = []
    for sid in symbols:
        if _is_compile_helper_symbol(sid):
            compile_only.append(sid)
        elif _is_reference_symbol(sid):
            ref_only.append(sid)
        else:
            other.append(sid)
    return compile_only, ref_only, other


def _render_mermaid_dag(reduced: dict[str, set[str]]) -> list[str]:
    l0_shared = ", ".join(sorted(L0_SHARED_MODULES - ZERO_INTERNAL_DEP_MODULES))
    l0_zero = ", ".join(sorted(ZERO_INTERNAL_DEP_MODULES))
    node_text = {
        "attention": "attention/",
        "ops": "ops/",
        "weights": "weights/",
        "collectives": "collectives/",
        "cache": "cache/",
        "l0_shared": f"L0 shared ({l0_shared})",
        "l0_zero": f"L0 zero-dep ({l0_zero})",
    }
    lines = ["```mermaid", "flowchart TD"]
    for layer in (3, 2, 1, 0):
        nodes = [n for n, ly in _MACRO_LAYERS.items() if ly == layer]
        lines.append(f'    subgraph layer_{layer}["{_LAYER_TITLES[layer]}"]')
        lines.extend(f'        {node}["{node_text[node]}"]' for node in nodes)
        lines.append("    end")
    lines.extend(
        f"    {src} --> {dst}"
        for src in sorted(reduced, key=lambda n: (-_MACRO_LAYERS[n], n))
        for dst in sorted(reduced[src], key=lambda n: (-_MACRO_LAYERS[n], n))
    )
    lines.append("```")
    return lines


def _public_packages_by_area() -> dict[str, list[str]]:
    by_area: dict[str, list[str]] = defaultdict(list)
    for init_rel in sorted(PUBLIC_PACKAGE_INITS):
        parts = Path(init_rel).relative_to("src").parts[:-1]
        if len(parts) >= 2:
            by_area[parts[1]].append(".".join(parts))
    return by_area


def _render_domain_table(direct_edges: dict[str, set[str]]) -> list[str]:
    l0_shared = ", ".join(f"`{m}`" for m in sorted(L0_SHARED_MODULES - ZERO_INTERNAL_DEP_MODULES))
    l0_zero = ", ".join(f"`{m}`" for m in sorted(ZERO_INTERNAL_DEP_MODULES))
    area_details = {
        "attention": "`attention/`",
        "ops": "`ops/`",
        "weights": "`weights/`",
        "collectives": "`collectives/`",
        "cache": "`cache/`",
        "l0_shared": l0_shared,
        "l0_zero": l0_zero,
    }
    pub_by_area = _public_packages_by_area()
    lines = [
        "| Layer | Area | Public packages | Direct layer deps |",
        "|---:|---|---|---|",
    ]
    for node, layer in _MACRO_LAYERS.items():
        pub = ", ".join(f"`{p}`" for p in pub_by_area.get(node, ())) or "internal only"
        deps = ", ".join(
            f"`{d}`" for d in sorted(direct_edges[node], key=lambda n: (-_MACRO_LAYERS[n], n))
        )
        lines.append(f"| L{layer} | {area_details[node]} | {pub} | {deps or '—'} |")
    return lines


def _render_features_and_ratchets() -> list[str]:
    four_role_items: list[str] = []
    for feat in sorted(FOUR_ROLE_FEATURES):
        extras = sorted(FOUR_ROLE_EXTRA_PRIVATE_FILES.get(feat, ()))
        suffix = f" (+ {', '.join(f'`{f}`' for f in extras)})" if extras else ""
        four_role_items.append(f"`{feat}`{suffix}")

    three_role_items = [f"`{feat}`" for feat in sorted(THREE_ROLE_FEATURES)]
    composite_items = [f"`{src}` → `{dst}`" for src, dst in sorted(ALLOWED_COMPOSITE_FEATURE_EDGES)]
    shared_toolboxes = [f"`{mod}`" for mod in sorted(SHARED_INTERNAL_TOOLBOXES)]
    public_pkgs = [
        f"`{'.'.join(Path(init_rel).relative_to('src').parts[:-1])}`"
        for init_rel in sorted(PUBLIC_PACKAGE_INITS)
    ]
    custom_ops = [f"`{op}`" for op in sorted(REGISTERED_CUSTOM_OPS)]
    ctor_helpers = [f"`{path}:{fn}`" for path, fn in sorted(CONSTRUCTOR_TENSOR_INIT_HELPERS)]
    always_compile = [f"`{path}`" for path in sorted(TRITON_ALWAYS_COMPILE_ALLOWLIST)]

    return [
        f"- **Public entry packages ({len(public_pkgs)}):** {', '.join(public_pkgs)}",
        "",
        "## Closed-World Features & Containment",
        "",
        "Every directory under [`src/piper_kernels/`](src/piper_kernels/) belongs to an explicit "
        "archetype in [`test_archetypes.py`](tests/architecture/test_archetypes.py) and obeys "
        "feature fire doors and vendor walls in "
        "[`test_containment.py`](tests/architecture/test_containment.py):",
        "",
        f"- **4-role tuned features ({len(four_role_items)}):** {', '.join(four_role_items)}",
        f"- **3-role features & format routers ({len(three_role_items)}):** "
        f"{', '.join(three_role_items)}",
        f"- **Allowed composite feature edges ({len(composite_items)}):** "
        f"{', '.join(composite_items)}",
        f"- **Shared internal toolboxes ({len(shared_toolboxes)}):** {', '.join(shared_toolboxes)}",
        "",
        f"## Registered Custom Ops ({len(custom_ops)})",
        "",
        "Exact manifest enforced by `REGISTERED_CUSTOM_OPS` in "
        "[`test_containment.py`](tests/architecture/test_containment.py) "
        "(Inductor FX passes are banned):",
        "",
        ", ".join(custom_ops),
        "",
        "## Enforced Guardrails & Legacy Ratchets",
        "",
        "Zero-allowlist CI checks (see "
        "[`docs/dev/testing-and-bugs.md`](docs/dev/testing-and-bugs.md) for the full table): "
        "0 internal import cycles, 0 unreachable symbols, 0 pure pass-through callables, "
        "concrete behavioral inheritance depth ≤ 1, and 0 private `@runtime_checkable` protocols.",
        "",
        "Active legacy ratchets in [`test_containment.py`](tests/architecture/test_containment.py) "
        "(stale or resolved entries fail CI):",
        "",
        f"- **Constructor host-readback helpers ({len(ctor_helpers)}):** "
        f"{', '.join(ctor_helpers) or 'none'}",
        f"- **Triton `always_compile` allowlist ({len(always_compile)}):** "
        f"{', '.join(always_compile) or 'none'}",
        f"- **Test private-import ceilings ({len(TEST_PRIVATE_IMPORT_MAX)} files, "
        f"{sum(TEST_PRIVATE_IMPORT_MAX.values())} total):** exact per-file ratchets in "
        "`TEST_PRIVATE_IMPORT_MAX`",
        f"- **Test private-monkeypatch ceilings ({len(TEST_PRIVATE_MONKEYPATCH_MAX)} files, "
        f"{sum(TEST_PRIVATE_MONKEYPATCH_MAX.values())} total):** exact per-file ratchets in "
        "`TEST_PRIVATE_MONKEYPATCH_MAX`",
    ]


def render_architecture_doc() -> str:
    """Render deterministic ``ARCHITECTURE.md`` directly from ``tests/architecture/`` registries."""
    direct_edges = _macro_edges(build_src_module_graph())
    reduced_edges = _transitive_reduction(direct_edges)
    lines = [
        "<!-- AUTO-GENERATED from tests/architecture/ by "
        "uv run python -m tests.architecture --write-doc -->",
        "<!-- Do not edit by hand; run: uv run python -m tests.architecture --write-doc -->",
        "",
        "# Architecture",
        "",
        "Piper Kernels enforces a closed-world, strictly acyclic module DAG defined in "
        "[`tests/architecture/`](tests/architecture/). See "
        "[`docs/development.md`](docs/development.md) for the prose mental model and guides, "
        "or run `uv run python -m tests.architecture --report` for the live Restructuring X-Ray.",
        "",
        "## Layered Dependency DAG",
        "",
        "Dependencies flow strictly top-to-bottom across layers with zero Layer 1 peer edges "
        "(transitive shortcuts omitted in the diagram; exact direct dependencies are listed in "
        "the table below).",
        "",
        *_render_mermaid_dag(reduced_edges),
        "",
        "## Domains & Public Packages",
        "",
        *_render_domain_table(direct_edges),
        "",
        *_render_features_and_ratchets(),
        "",
    ]
    return "\n".join(lines)


def _format_scorecard(
    *,
    sym: SymbolGraphReport,
    test_only_buckets: tuple[list[str], list[str], list[str]],
    module_count: int,
    edge_count: int,
    cycle_count: int,
    prop_cost: float,
    max_global_hops: int,
    max_internal_hops: int,
) -> list[str]:
    compile_only, ref_only, other_test_only = test_only_buckets
    ratchet_files = (
        len(CONSTRUCTOR_TENSOR_INIT_HELPERS)
        + len(TRITON_ALWAYS_COMPILE_ALLOWLIST)
        + len(TEST_PRIVATE_IMPORT_MAX)
        + len(TEST_PRIVATE_MONKEYPATCH_MAX)
    )
    rows = [
        ("Internal import cycles", str(cycle_count), "0", "OK" if cycle_count == 0 else "FAIL"),
        (
            "Propagation cost",
            f"{prop_cost:.2%}",
            f"<= {_HEALTHY_PROPAGATION_COST:.0%}",
            "OK" if prop_cost <= _HEALTHY_PROPAGATION_COST else "HIGH",
        ),
        ("Longest global import chain", f"{max_global_hops} hops", "info", "INFO"),
        ("Max intra-feature chain", f"{max_internal_hops} hops", "info", "INFO"),
        (
            "Unreachable src/ symbols",
            str(len(sym.unreachable_symbols)),
            "0",
            "OK" if not sym.unreachable_symbols else "FAIL",
        ),
        (
            "Pure pass-through callables",
            str(len(sym.passthrough_callables)),
            "0",
            "OK" if not sym.passthrough_callables else "FAIL",
        ),
        (
            "Behavioral inheritance > 1",
            str(len(sym.deep_behavioral_classes)),
            "0",
            "OK" if not sym.deep_behavioral_classes else "FAIL",
        ),
        (
            "Private @runtime_checkable",
            str(len(sym.private_runtime_protocols)),
            "0",
            "OK" if not sym.private_runtime_protocols else "FAIL",
        ),
        (
            "Test-only src/ symbols",
            f"{len(sym.test_only_symbols)} "
            f"({len(compile_only)}c/{len(ref_only)}r/{len(other_test_only)}o)",
            "info",
            "INFO",
        ),
        (
            "Active legacy ratchet entries",
            str(ratchet_files),
            "0",
            "OK" if ratchet_files == 0 else "DEBT",
        ),
    ]
    return [
        "=== At-a-Glance Structural Scorecard ===",
        f"Modules: {module_count}  Edges: {edge_count}  Symbols: {sym.total_symbols}",
        "",
        f"  {'Dimension':34s} {'Now':>18s}  {'Cap/Goal':>8s}  Status",
        "  " + "-" * 70,
        *(f"  {dim:34s} {now:>18s}  {goal:>8s}  [{status}]" for dim, now, goal, status in rows),
    ]


def _format_hotspots(
    adjacency: dict[str, set[str]],
    reach: dict[str, set[str]],
    longest_global: tuple[str, ...],
    owner_chains: dict[str, tuple[str, ...]],
    test_only_buckets: tuple[list[str], list[str], list[str]],
) -> list[str]:
    loc_by_mod = _module_loc_map()
    ext_in: dict[str, set[str]] = defaultdict(set)
    owner_mods: dict[str, list[str]] = defaultdict(list)
    for mod, dsts in adjacency.items():
        so = _module_owner(mod)
        owner_mods[so].append(mod)
        for dst in dsts:
            if _module_owner(dst) != so:
                ext_in[dst].add(mod)

    hubs = sorted(
        (
            (len(ext_in[mod]) * len(reach[mod]), len(ext_in[mod]), len(reach[mod]), mod)
            for mod in adjacency
            if len(ext_in[mod]) >= 3 and len(reach[mod]) >= 3
        ),
        reverse=True,
    )[:10]
    surfaces = sorted(
        (
            (
                sum(1 for m in mods if ext_in[m]) / len(mods),
                sum(1 for m in mods if ext_in[m]),
                len(mods),
                sum(loc_by_mod.get(m, 0) for m in mods),
                owner,
            )
            for owner, mods in owner_mods.items()
            if len(mods) >= 4
        ),
        reverse=True,
    )[:10]

    compile_only, ref_only, other_test_only = test_only_buckets
    total_test_only = len(compile_only) + len(ref_only) + len(other_test_only)

    lines = [
        "",
        "=== Restructuring Hotspots ===",
        "1. Inverted dependency hubs (external fan-in x transitive reach):",
        *(
            f"   score={score:4d}  {mod.removeprefix('piper_kernels.'):46s} "
            f"(ext_callers={fin:2d}, pulls={rch:2d})"
            for score, fin, rch, mod in hubs
        ),
        "",
        "2. Feature/toolbox surface exposure (externally imported files / total files):",
        *(
            f"   {ratio:5.0%}  {owner:32s} ({exp:2d}/{total:2d} exposed, {loc:5d} LOC)"
            for ratio, exp, total, loc, owner in surfaces
        ),
        "",
        "3. Longest import chains:",
        f"   [global:{max(0, len(longest_global) - 1)}] "
        + " -> ".join(m.removeprefix("piper_kernels.") for m in longest_global),
        *(
            f"   [{owner}:{max(0, len(chain) - 1)}] "
            + " -> ".join(m.removeprefix("piper_kernels.") for m in chain)
            for owner, chain in sorted(owner_chains.items(), key=lambda kv: (-len(kv[1]), kv[0]))[
                :5
            ]
        ),
        "",
        f"4. Test-only src/ symbols ({total_test_only} total: "
        f"{len(compile_only)} offline-compile, {len(ref_only)} reference, "
        f"{len(other_test_only)} other):",
        *(f"   - {sid.removeprefix('piper_kernels.')}" for sid in other_test_only),
    ]
    return lines


def format_xray_report() -> str:
    """Format an actionable Restructuring X-Ray ranking coupling and cleanup hotspots."""
    adjacency = build_src_module_graph()
    cycles = find_import_cycles(adjacency)
    reach = _reachable_sets(adjacency)
    prop_cost = sum(len(v) for v in reach.values()) / (len(adjacency) ** 2) if adjacency else 0.0

    all_paths = _longest_paths(adjacency, set(adjacency))
    longest_global = max(all_paths.values(), key=len) if all_paths else ()

    owner_mods: dict[str, set[str]] = defaultdict(set)
    for mod in adjacency:
        owner_mods[_module_owner(mod)].add(mod)
    owner_chains = {
        owner: max(_longest_paths(adjacency, mods).values(), key=len)
        for owner, mods in owner_mods.items()
        if mods
    }
    max_internal_hops = max((max(0, len(p) - 1) for p in owner_chains.values()), default=0)

    sym = repo_symbol_graph_report()
    test_only_buckets = _partition_test_only(sym.test_only_symbols)

    lines = [
        *_format_scorecard(
            sym=sym,
            test_only_buckets=test_only_buckets,
            module_count=len(adjacency),
            edge_count=sum(len(v) for v in adjacency.values()),
            cycle_count=len(cycles),
            prop_cost=prop_cost,
            max_global_hops=max(0, len(longest_global) - 1),
            max_internal_hops=max_internal_hops,
        ),
        *_format_hotspots(adjacency, reach, longest_global, owner_chains, test_only_buckets),
    ]
    return "\n".join(lines)
