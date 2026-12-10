"""Op-agnostic offline GPU autotuner: tournament timing, spill probe, AST writer, and registry."""

from __future__ import annotations

import ast
import builtins
import importlib
import math
import pkgutil
import re
import shutil
import subprocess
import time
from collections import defaultdict
from collections.abc import Callable, Hashable, Sequence
from dataclasses import MISSING, dataclass, fields, is_dataclass
from pathlib import Path
from typing import Any

import torch
import triton.testing
from triton.runtime.errors import OutOfResources

from piper_kernels._triton.targets import AcceleratorTarget

type CandidateRunner[CfgT] = Callable[[CfgT], Any]
type StageBuilder = Callable[[torch.device, AcceleratorTarget], StageSpec[Any, Any]]
type RuleFormatter = Callable[[GridTuneReport[Any, Any]], list[str]]
type TargetFileResolver = Callable[[AcceleratorTarget], Path]

_AMD_SPILL_PATTERNS = (
    r"vgpr_spill[^:]*:\s*(\d+)",
    r"sgpr_spill[^:]*:\s*(\d+)",
    r"amdhsa_private_segment_fixed_size\s+(\d+)",
)


@dataclass(frozen=True, slots=True)
class TournamentConfig:
    """Timing and pruning controls for the coarse-to-fine GPU tournament."""

    coarse_warmup_ms: int = 5
    coarse_rep_ms: int = 15
    fine_warmup_ms: int = 20
    fine_rep_ms: int = 80
    top_k: int = 3
    coarse_margin: float = 1.15
    stability_pct: float = 0.02
    require_zero_spill: bool = False


@dataclass(frozen=True, slots=True)
class StageSpec[ShapeT, CfgT]:
    """Minimal plugin contract: ``bind(shape)`` returns ``run(cfg)`` (or runners for geomean)."""

    name: str
    shapes: Sequence[ShapeT]
    candidates: Callable[[ShapeT], Sequence[CfgT]]
    bind: Callable[[ShapeT], CandidateRunner[CfgT] | Sequence[CandidateRunner[CfgT]]]
    production_cfg: Callable[[ShapeT], CfgT] | None = None
    refine: Callable[[ShapeT, Sequence[CfgT]], Sequence[CfgT]] | None = None
    check: Callable[[torch.Tensor, torch.Tensor], bool] | None = None
    spills: Callable[[ShapeT, CfgT], int | None] | None = None


@dataclass(frozen=True, slots=True)
class ShapeResult[ShapeT, CfgT]:
    """Winning config, latency comparison, and optional spill count for one shape bucket."""

    shape: ShapeT
    winner: CfgT
    winner_ms: float
    winner_spills: int | None
    prod_cfg: CfgT | None
    prod_ms: float | None
    evaluated: int


@dataclass(frozen=True, slots=True)
class GridTuneReport[ShapeT, CfgT]:
    """Complete sweep results and wall-clock breakdown for one operator stage."""

    name: str
    results: tuple[ShapeResult[ShapeT, CfgT], ...]
    prep_s: float
    coarse_s: float
    fine_s: float

    @property
    def total_s(self) -> float:
        return self.prep_s + self.coarse_s + self.fine_s


def default_allclose(ref: torch.Tensor, out: torch.Tensor) -> bool:
    """Default bf16/fp16 kernel parity check against the production baseline."""
    return bool(
        torch.isfinite(out).all() and torch.allclose(out.float(), ref.float(), atol=2e-2, rtol=2e-2)
    )


def _compiled_spills(compiled: object) -> int:
    spills = int(getattr(getattr(compiled, "metadata", None), "global_scratch_size", 0) or 0)
    spills += int(getattr(compiled, "n_spills", 0) or 0)
    amdgcn = getattr(compiled, "asm", {}).get("amdgcn", "")
    for pat in _AMD_SPILL_PATTERNS:
        m = re.search(pat, amdgcn)
        if m:
            spills += int(m.group(1))
    return spills


def triton_spills(
    kernel: object,
    run_once: Callable[[], object] | Sequence[Callable[[], object]],
) -> int:
    """Run probe(s) and return max register/scratch spills observed on ``kernel`` launches.

    Intercepts ``kernel.run`` so cached kernel hits report their true spill count, and
    raises ``RuntimeError`` if a probe finishes without launching ``kernel``.
    """
    probes = (run_once,) if callable(run_once) else tuple(run_once)
    if not probes:
        raise ValueError("triton_spills requires at least one probe callable")
    worst = 0
    jit: Any = kernel
    orig_run = jit.run
    for probe in probes:
        launched: list[object] = []

        def _recording_run(
            *args: object,
            _launched: list[object] = launched,
            **kwargs: object,
        ) -> object:
            compiled = orig_run(*args, **kwargs)
            if compiled is not None:
                _launched.append(compiled)
            return compiled

        jit.run = _recording_run
        try:
            probe()
            torch.cuda.synchronize()
        finally:
            jit.run = orig_run
        if not launched:
            raise RuntimeError(
                f"Spill probe did not launch {getattr(kernel, '__name__', kernel)!r}"
            )
        worst = max(worst, *(_compiled_spills(compiled) for compiled in launched))
    return worst


def _bench_ms(fn: Callable[[], object], *, warmup_ms: int, rep_ms: int) -> float:
    measured = triton.testing.do_bench(fn, warmup=warmup_ms, rep=rep_ms, return_mode="median")
    if isinstance(measured, list):
        return float(measured[0])
    if measured is None:
        raise RuntimeError("triton.testing.do_bench returned None")
    return float(measured)


def _score[CfgT](
    runners: Sequence[CandidateRunner[CfgT]],
    cfg: CfgT,
    *,
    warmup_ms: int,
    rep_ms: int,
) -> float:
    times = [_bench_ms(lambda r=r: r(cfg), warmup_ms=warmup_ms, rep_ms=rep_ms) for r in runners]
    if len(times) == 1:
        return times[0]
    return math.exp(sum(math.log(max(t, 1e-9)) for t in times) / len(times))


def _screen[ShapeT, CfgT](
    spec: StageSpec[ShapeT, CfgT],
    shape: ShapeT,
    runners: Sequence[CandidateRunner[CfgT]],
    ref: torch.Tensor | None,
    candidates: Sequence[CfgT],
    coarse: dict[CfgT, float | None],
    spills: dict[CfgT, int | None],
    opts: TournamentConfig,
) -> None:
    verify_runner = runners[len(runners) // 2]
    check_fn = spec.check or default_allclose
    for cand in candidates:
        if cand in coarse:
            continue
        try:
            sp = spec.spills(shape, cand) if spec.spills else None
            spills[cand] = sp
            if opts.require_zero_spill and sp is not None and sp > 0:
                coarse[cand] = None
                continue
            out = verify_runner(cand)
            torch.cuda.synchronize()
            if ref is not None and isinstance(out, torch.Tensor) and not check_fn(ref, out):
                coarse[cand] = None
                continue
            coarse[cand] = _score(
                runners, cand, warmup_ms=opts.coarse_warmup_ms, rep_ms=opts.coarse_rep_ms
            )
        except OutOfResources, RuntimeError, ValueError:
            coarse[cand] = None


def tune_stage_grid[ShapeT, CfgT](
    spec: StageSpec[ShapeT, CfgT],
    config: TournamentConfig | None = None,
) -> GridTuneReport[ShapeT, CfgT]:
    """Run 2-step coarse-then-fine tournament autotuning across every shape in ``spec``."""
    opts = TournamentConfig() if config is None else config
    prep_s = coarse_s = fine_s = 0.0
    results: list[ShapeResult[ShapeT, CfgT]] = []

    for shape in spec.shapes:
        t0 = time.perf_counter()
        bound = spec.bind(shape)
        runners: tuple[CandidateRunner[CfgT], ...] = (bound,) if callable(bound) else tuple(bound)
        prod = spec.production_cfg(shape) if spec.production_cfg is not None else None
        ref: torch.Tensor | None = None
        if prod is not None:
            ref_val = runners[len(runners) // 2](prod)
            torch.cuda.synchronize()
            if isinstance(ref_val, torch.Tensor):
                ref = ref_val
        prep_s += time.perf_counter() - t0

        t1 = time.perf_counter()
        coarse: dict[CfgT, float | None] = {}
        spills: dict[CfgT, int | None] = {}
        core = list(spec.candidates(shape))
        if prod is not None and prod not in core:
            core.append(prod)
        _screen(spec, shape, runners, ref, core, coarse, spills, opts)

        if spec.refine is not None:
            valid = sorted(
                ((ms, c) for c, ms in coarse.items() if ms is not None), key=lambda x: x[0]
            )
            refined = spec.refine(shape, [c for _, c in valid[: opts.top_k]])
            _screen(spec, shape, runners, ref, refined, coarse, spills, opts)
        coarse_s += time.perf_counter() - t1

        t2 = time.perf_counter()
        ranked = sorted(((ms, c) for c, ms in coarse.items() if ms is not None), key=lambda x: x[0])
        if not ranked:
            raise RuntimeError(f"No valid candidate passed for {spec.name} shape={shape}")
        best_coarse = ranked[0][0]
        finalists = [c for ms, c in ranked if ms <= best_coarse * opts.coarse_margin][: opts.top_k]
        if prod is not None and coarse.get(prod) is not None and prod not in finalists:
            finalists.append(prod)
        fine = {
            c: _score(runners, c, warmup_ms=opts.fine_warmup_ms, rep_ms=opts.fine_rep_ms)
            for c in finalists
        }
        fine_s += time.perf_counter() - t2

        best_cfg = min(fine, key=lambda c: fine[c])
        best_ms = fine[best_cfg]
        prod_ms = fine.get(prod) if prod is not None else None
        if (
            prod is not None
            and prod_ms is not None
            and prod_ms <= best_ms * (1.0 + opts.stability_pct)
        ):
            best_cfg, best_ms = prod, prod_ms

        results.append(
            ShapeResult(
                shape=shape,
                winner=best_cfg,
                winner_ms=best_ms,
                winner_spills=spills.get(best_cfg),
                prod_cfg=prod,
                prod_ms=prod_ms,
                evaluated=len(coarse),
            )
        )

    return GridTuneReport(spec.name, tuple(results), prep_s, coarse_s, fine_s)


def compress_rules[ShapeT, KeyT: Hashable, CfgT](
    results: Sequence[ShapeResult[ShapeT, CfgT]],
    *,
    exact_key: Callable[[ShapeT], KeyT],
    range_key: Callable[[ShapeT], int],
) -> list[tuple[KeyT, int | None, CfgT]]:
    """Collapse consecutive identical winners along ``range_key`` into minimal Rule rows."""
    by_exact: dict[KeyT, list[tuple[int, CfgT]]] = defaultdict(list)
    for res in results:
        by_exact[exact_key(res.shape)].append((range_key(res.shape), res.winner))
    compressed: list[tuple[KeyT, int | None, CfgT]] = []
    for key, entries in by_exact.items():
        entries.sort(key=lambda item: item[0])
        runs: list[tuple[int, CfgT]] = []
        for bound, cfg in entries:
            if runs and runs[-1][1] == cfg:
                runs[-1] = (bound, cfg)
            else:
                runs.append((bound, cfg))
        for idx, (bound, cfg) in enumerate(runs):
            compressed.append((key, None if idx == len(runs) - 1 else bound, cfg))
    return compressed


def format_dataclass_literal(value: object) -> str:
    """Format a dataclass literal omitting fields equal to their default value."""
    if not is_dataclass(value) or isinstance(value, type):
        return repr(value)
    parts = [
        f"{f.name}={format_dataclass_literal(getattr(value, f.name))}"
        for f in fields(value)
        if f.repr and not (f.default is not MISSING and getattr(value, f.name) == f.default)
    ]
    return f"{type(value).__name__}({', '.join(parts)})"


def format_dm_rules(report: GridTuneReport[Any, Any]) -> list[str]:
    """Compress ``(d, m)`` sweep results into compact ``Rule(d=..., max_m=..., cfg=...)`` lines."""
    rows = compress_rules(report.results, exact_key=lambda s: s[0], range_key=lambda s: s[1])
    return [
        f"Rule(d={d}, {'' if m is None else f'max_m={m}, '}cfg={format_dataclass_literal(c)})"
        for d, m, c in rows
    ]


def _find_ruff(start: Path) -> str | None:
    if found := shutil.which("ruff"):
        return found
    for parent in (start, *start.parents):
        cand = parent / ".venv" / "bin" / "ruff"
        if cand.is_file():
            return str(cand)
    return None


def _top_level_defined_names(body: Sequence[ast.stmt], *, skip: ast.stmt | None = None) -> set[str]:
    names: set[str] = set()
    for node in body:
        if node is skip:
            continue
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update(alias.asname or alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            names.add(node.name)
        elif isinstance(node, ast.TypeAlias):
            names.add(node.name.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
        elif isinstance(node, ast.Assign):
            names.update(t.id for t in node.targets if isinstance(t, ast.Name))
    return names


def _is_assignment_to(node: ast.stmt, symbol_name: str) -> bool:
    if isinstance(node, ast.AnnAssign):
        return isinstance(node.target, ast.Name) and node.target.id == symbol_name
    if isinstance(node, ast.Assign):
        return any(isinstance(t, ast.Name) and t.id == symbol_name for t in node.targets)
    return False


def _common_module_exports(common_path: Path) -> set[str]:
    if not common_path.is_file():
        return set()
    tree = ast.parse(common_path.read_text(encoding="utf-8"), filename=str(common_path))
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets)
            and isinstance(node.value, (ast.List, ast.Tuple))
        ):
            return {
                elt.value
                for elt in node.value.elts
                if isinstance(elt, ast.Constant) and isinstance(elt.value, str)
            }
    return _top_level_defined_names(tree.body)


def _sync_common_imports(source: str, file_path: Path, symbol_name: str) -> str:
    """Add newly-referenced ``._common`` symbols and prune unused ones after a tuple rewrite."""
    tree = ast.parse(source, filename=str(file_path))
    common_imp = next(
        (
            n
            for n in tree.body
            if isinstance(n, ast.ImportFrom) and n.level == 1 and n.module == "_common"
        ),
        None,
    )
    if common_imp is None or common_imp.end_lineno is None:
        return source

    defined = set(dir(builtins)) | _top_level_defined_names(tree.body, skip=common_imp)
    referenced: set[str] = set()
    tuple_refs: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        is_target = _is_assignment_to(node, symbol_name)
        for sub in ast.walk(node):
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                referenced.add(sub.id)
                if is_target:
                    tuple_refs.add(sub.id)

    common_exports = _common_module_exports(file_path.parent / "_common.py")
    existing = {alias.asname or alias.name: alias.name for alias in common_imp.names}
    kept = {orig for local, orig in existing.items() if local in referenced}
    missing = {
        name
        for name in referenced
        if name not in defined and name not in existing and name in common_exports
    }
    final_names = kept | missing
    unresolved = {name for name in tuple_refs if name not in defined and name not in final_names}
    if unresolved:
        raise NameError(
            f"Written tuple {symbol_name!r} in {file_path} references unimported symbol(s): "
            f"{sorted(unresolved)}"
        )
    if final_names == set(existing.values()):
        return source

    ordered = sorted(
        final_names,
        key=lambda n: (0 if n.isupper() else (1 if n[0].isupper() else 2), n),
    )
    imp_body = "".join(f"    {name},\n" for name in ordered)
    lines = source.splitlines(keepends=True)
    return (
        "".join(lines[: common_imp.lineno - 1])
        + f"from ._common import (\n{imp_body})\n"
        + "".join(lines[common_imp.end_lineno :])
    )


def update_python_tuple(
    file_path: Path,
    symbol_name: str,
    item_lines: Sequence[str],
    *,
    format_with_ruff: bool = True,
) -> bool:
    """Replace the top-level tuple assigned to ``symbol_name`` and sync ``._common`` imports."""
    original = file_path.read_text(encoding="utf-8")
    tree = ast.parse(original, filename=str(file_path))
    stmt = next(
        (
            n
            for n in tree.body
            if (
                isinstance(n, ast.AnnAssign)
                and isinstance(n.target, ast.Name)
                and n.target.id == symbol_name
                and n.value is not None
            )
            or (
                isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == symbol_name for t in n.targets)
            )
        ),
        None,
    )
    if stmt is None or stmt.value is None or stmt.value.end_lineno is None:
        raise KeyError(f"Top-level symbol {symbol_name!r} not found in {file_path}")

    lines = original.splitlines(keepends=True)
    v_start, v_end = stmt.value.lineno - 1, stmt.value.end_lineno
    header = "".join(lines[stmt.lineno - 1 : v_start]) + lines[v_start][: stmt.value.col_offset]
    body = "".join(f"    {item},\n" for item in item_lines)
    updated = "".join(lines[: stmt.lineno - 1]) + f"{header}(\n{body})\n" + "".join(lines[v_end:])
    updated = _sync_common_imports(updated, file_path, symbol_name)
    if updated == original:
        return False
    file_path.write_text(updated, encoding="utf-8")
    if format_with_ruff and (ruff_bin := _find_ruff(file_path.parent)):
        subprocess.run([ruff_bin, "format", "--quiet", str(file_path)], check=True)
    return file_path.read_text(encoding="utf-8") != original


def format_report[ShapeT, CfgT](report: GridTuneReport[ShapeT, CfgT]) -> str:
    """Format one stage sweep summary table with speedups and optional spill counts."""
    lines = [
        f"=== {report.name} "
        f"(total={report.total_s:.1f}s | prep={report.prep_s:.1f}s, "
        f"coarse={report.coarse_s:.1f}s, fine={report.fine_s:.1f}s) ==="
    ]
    for r in report.results:
        speedup = (r.prod_ms / r.winner_ms) if r.prod_ms else 1.0
        tag = "SAME" if r.winner == r.prod_cfg else f"NEW ({speedup:.2f}x)"
        prod_us = f"{r.prod_ms * 1000:6.1f}" if r.prod_ms is not None else "   n/a"
        sp = "" if r.winner_spills is None else f" spills={r.winner_spills}"
        lines.append(
            f"  {r.shape}: {r.winner_ms * 1000:6.1f} us (prod={prod_us} us) "
            f"[{tag:12s}] eval={r.evaluated:2d}{sp} -> {format_dataclass_literal(r.winner)}"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Stage decorator registry & plugin auto-discovery
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RegisteredStage:
    """Metadata and hooks for one registered autotunable stage."""

    stage_id: str
    op: str
    backends: tuple[str, ...]
    build: StageBuilder
    table: str | None = None
    target_file: TargetFileResolver | None = None
    format_rules: RuleFormatter | None = None
    description: str = ""


_REGISTRY: list[RegisteredStage] = []
_DISCOVERED = False


def register_stage(
    stage_id: str,
    *,
    backends: Sequence[str],
    table: str | None = None,
    target_file: TargetFileResolver | None = None,
    format_rules: RuleFormatter | None = None,
) -> Callable[[StageBuilder], StageBuilder]:
    """Register a stage builder under ``"<op>.<stage>"`` for ``backends``."""
    op, sep, stage = stage_id.partition(".")
    if not sep or not op or not stage:
        raise ValueError(f"stage_id must have form '<op>.<stage>', got {stage_id!r}")
    norm = tuple(b.strip().lower() for b in backends)
    rules_fn = format_rules if format_rules is not None else (format_dm_rules if table else None)

    def decorator(fn: StageBuilder) -> StageBuilder:
        doc = fn.__doc__.strip().splitlines()[0] if fn.__doc__ else ""
        _REGISTRY.append(RegisteredStage(stage_id, op, norm, fn, table, target_file, rules_fn, doc))
        return fn

    return decorator


def discover_plugins() -> tuple[RegisteredStage, ...]:
    """Auto-import every op plugin under ``scripts/autotune/`` once."""
    global _DISCOVERED  # noqa: PLW0603
    if not _DISCOVERED:
        pkg_dir = Path(__file__).resolve().parent
        for mod in sorted(pkgutil.iter_modules([str(pkg_dir)]), key=lambda m: m.name):
            if not mod.name.startswith("_") and mod.name != "engine":
                importlib.import_module(f"{__package__}.{mod.name}")
        _DISCOVERED = True
    return tuple(_REGISTRY)


def select_stages(
    selectors: Sequence[str], *, target: AcceleratorTarget, run_all: bool = False
) -> list[RegisteredStage]:
    """Resolve op/stage selectors against stages compatible with ``target.backend``."""
    all_stages = discover_plugins()
    compat = [s for s in all_stages if target.backend in s.backends]
    if run_all:
        return compat
    if not selectors:
        raise ValueError("Pass '<op>' / '<op>.<stage>' selectors, or --all / --list.")
    known = {s.stage_id for s in all_stages} | {s.op for s in all_stages}
    out: list[RegisteredStage] = []
    for raw in selectors:
        tok = raw.strip()
        if tok and tok not in known:
            raise ValueError(f"Unknown selector {tok!r}. Known: {sorted(known)}")
        for s in compat:
            if tok in {s.stage_id, s.op} and s not in out:
                out.append(s)
    return out
