"""Op-agnostic offline GPU autotuner: tournament timing, spill probe, JSON writer, and registry."""

from __future__ import annotations

import importlib
import json
import math
import pkgutil
import re
import subprocess
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import MISSING, dataclass, field, fields, is_dataclass, replace
from pathlib import Path
from types import MappingProxyType, ModuleType
from typing import Any

import torch
import triton
import triton.testing
from triton.runtime.errors import OutOfResources

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._tuning_io import load_arch_tunings

from ._io import to_json_data, write_tuning_stage

type CandidateRunner[CfgT] = Callable[[CfgT], Any]
type StageBuilder = Callable[[torch.device, AcceleratorTarget], StageSpec[Any, Any]]
type RulesBuilder = Callable[[GridTuneReport[Any, Any]], tuple[Any, ...]]

_EMPTY_COUNTS: Mapping[str, int] = MappingProxyType({})
_AMD_SPILL_PATTERNS = (
    r"vgpr_spill[^:]*:\s*(\d+)",
    r"sgpr_spill[^:]*:\s*(\d+)",
    r"amdhsa_private_segment_fixed_size\s+(\d+)",
)


class UnsupportedCandidateError(ValueError):
    """Signal that a candidate is intentionally unsupported for a shape (skip cleanly)."""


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
    spill_key: Callable[[ShapeT, CfgT], Hashable] | None = None


@dataclass(frozen=True, slots=True)
class ShapeResult[ShapeT, CfgT]:
    """Winning config, latency comparison, spill count, and rejection summary for one shape."""

    shape: ShapeT
    winner: CfgT
    winner_ms: float
    winner_spills: int | None
    prod_cfg: CfgT | None
    prod_ms: float | None
    evaluated: int
    rejected: Mapping[str, int] = field(default=_EMPTY_COUNTS)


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
    bench_fn: Callable[[Callable[[], object], int, int], float] | None = None,
) -> float:
    measure = (
        (lambda fn: _bench_ms(fn, warmup_ms=warmup_ms, rep_ms=rep_ms))
        if bench_fn is None
        else (lambda fn: bench_fn(fn, warmup_ms, rep_ms))
    )
    times = [measure(lambda r=r: r(cfg)) for r in runners]
    if len(times) == 1:
        return times[0]
    return math.exp(sum(math.log(max(t, 1e-9)) for t in times) / len(times))


def _verify_candidate[CfgT](
    runners: Sequence[CandidateRunner[CfgT]],
    refs: Sequence[torch.Tensor | None],
    cand: CfgT,
    check_fn: Callable[[torch.Tensor, torch.Tensor], bool],
) -> bool:
    for runner, ref in zip(runners, refs, strict=True):
        out = runner(cand)
        torch.cuda.synchronize()
        if ref is not None and isinstance(out, torch.Tensor) and not check_fn(ref, out):
            return False
    return True


@dataclass(slots=True)
class _ScreenState[CfgT]:
    coarse: dict[CfgT, float | None] = field(default_factory=dict)
    spills: dict[CfgT, int | None] = field(default_factory=dict)
    rejected: Counter[str] = field(default_factory=Counter)


def _screen[ShapeT, CfgT](
    spec: StageSpec[ShapeT, CfgT],
    shape: ShapeT,
    runners: Sequence[CandidateRunner[CfgT]],
    refs: Sequence[torch.Tensor | None],
    candidates: Sequence[CfgT],
    state: _ScreenState[CfgT],
    *,
    spill_memo: dict[Hashable, int | None],
    opts: TournamentConfig,
    bench_fn: Callable[[Callable[[], object], int, int], float] | None = None,
) -> None:
    check_fn = spec.check or default_allclose
    for cand in candidates:
        if cand in state.coarse:
            continue
        try:
            if spec.spills is None:
                sp = None
            elif spec.spill_key is not None:
                memo_key = spec.spill_key(shape, cand)
                if memo_key not in spill_memo:
                    spill_memo[memo_key] = spec.spills(shape, cand)
                sp = spill_memo[memo_key]
            else:
                sp = spec.spills(shape, cand)
            state.spills[cand] = sp
            if opts.require_zero_spill and sp is not None and sp > 0:
                state.coarse[cand] = None
                state.rejected["spill"] += 1
                continue
            if not _verify_candidate(runners, refs, cand, check_fn):
                state.coarse[cand] = None
                state.rejected["parity"] += 1
                continue
            state.coarse[cand] = _score(
                runners,
                cand,
                warmup_ms=opts.coarse_warmup_ms,
                rep_ms=opts.coarse_rep_ms,
                bench_fn=bench_fn,
            )
        except OutOfResources:
            state.coarse[cand] = None
            state.rejected["oom"] += 1
        except UnsupportedCandidateError:
            state.coarse[cand] = None
            state.rejected["unsupported"] += 1


def tune_stage_grid[ShapeT, CfgT](
    spec: StageSpec[ShapeT, CfgT],
    config: TournamentConfig | None = None,
    *,
    bench_fn: Callable[[Callable[[], object], int, int], float] | None = None,
) -> GridTuneReport[ShapeT, CfgT]:
    """Run 2-step coarse-then-fine tournament autotuning across every shape in ``spec``."""
    opts = TournamentConfig() if config is None else config
    prep_s = coarse_s = fine_s = 0.0
    results: list[ShapeResult[ShapeT, CfgT]] = []
    spill_memo: dict[Hashable, int | None] = {}

    for shape in spec.shapes:
        t0 = time.perf_counter()
        bound = spec.bind(shape)
        runners: tuple[CandidateRunner[CfgT], ...] = (bound,) if callable(bound) else tuple(bound)
        prod = spec.production_cfg(shape) if spec.production_cfg is not None else None
        refs: list[torch.Tensor | None] = [None] * len(runners)
        if prod is not None:
            for idx, runner in enumerate(runners):
                ref_val = runner(prod)
                torch.cuda.synchronize()
                if isinstance(ref_val, torch.Tensor):
                    refs[idx] = ref_val.clone()
        prep_s += time.perf_counter() - t0

        t1 = time.perf_counter()
        state: _ScreenState[CfgT] = _ScreenState()
        core = list(spec.candidates(shape))
        if prod is not None and prod not in core:
            core.append(prod)
        _screen(
            spec,
            shape,
            runners,
            refs,
            core,
            state,
            spill_memo=spill_memo,
            opts=opts,
            bench_fn=bench_fn,
        )

        if spec.refine is not None:
            valid = sorted(
                ((ms, c) for c, ms in state.coarse.items() if ms is not None), key=lambda x: x[0]
            )
            refined = spec.refine(shape, [c for _, c in valid[: opts.top_k]])
            _screen(
                spec,
                shape,
                runners,
                refs,
                refined,
                state,
                spill_memo=spill_memo,
                opts=opts,
                bench_fn=bench_fn,
            )
        coarse_s += time.perf_counter() - t1

        t2 = time.perf_counter()
        ranked = sorted(
            ((ms, c) for c, ms in state.coarse.items() if ms is not None), key=lambda x: x[0]
        )
        if not ranked:
            raise RuntimeError(
                f"No valid candidate passed for {spec.name} shape={shape} "
                f"(rejected={dict(state.rejected)})"
            )
        best_coarse = ranked[0][0]
        finalists = [c for ms, c in ranked if ms <= best_coarse * opts.coarse_margin][: opts.top_k]
        if prod is not None and state.coarse.get(prod) is not None and prod not in finalists:
            finalists.append(prod)
        fine = {
            c: _score(
                runners,
                c,
                warmup_ms=opts.fine_warmup_ms,
                rep_ms=opts.fine_rep_ms,
                bench_fn=bench_fn,
            )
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
                winner_spills=state.spills.get(best_cfg),
                prod_cfg=prod,
                prod_ms=prod_ms,
                evaluated=len(state.coarse),
                rejected=MappingProxyType(dict(state.rejected))
                if state.rejected
                else _EMPTY_COUNTS,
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


def format_report[ShapeT, CfgT](report: GridTuneReport[ShapeT, CfgT]) -> str:
    """Format one stage sweep summary table with speedups, spill counts, and rejections."""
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
        rej = (
            ""
            if not r.rejected
            else " rej=" + ",".join(f"{k}:{v}" for k, v in sorted(r.rejected.items()))
        )
        lines.append(
            f"  {r.shape}: {r.winner_ms * 1000:6.1f} us (prod={prod_us} us) "
            f"[{tag:12s}] eval={r.evaluated:2d}{sp}{rej} -> {format_dataclass_literal(r.winner)}"
        )
    return "\n".join(lines)


def _git_sha(cwd: Path) -> str | None:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip() or None
    except OSError, subprocess.SubprocessError:
        return None


def make_provenance(
    *,
    gpu_name: str,
    target: AcceleratorTarget,
) -> dict[str, Any]:
    """Build a compact provenance stamp recording hardware, runtime versions, and git SHA."""
    prov: dict[str, Any] = {
        "source": "autotuned",
        "gpu": gpu_name,
        "arch": target.architecture,
        "torch": torch.__version__,
        "triton": triton.__version__,
    }
    if sha := _git_sha(Path(__file__).resolve().parents[2]):
        prov["git"] = sha
    return prov


def report_to_dict(
    report: GridTuneReport[Any, Any],
    *,
    stage_id: str,
    rules: Sequence[object] | None = None,
    tag_types: Mapping[str, type[Any]] = MappingProxyType({}),
) -> dict[str, Any]:
    """Serialize one stage report into a JSON-friendly provenance dictionary."""
    return {
        "stage_id": stage_id,
        "name": report.name,
        "timing_s": {
            "total": round(report.total_s, 3),
            "prep": round(report.prep_s, 3),
            "coarse": round(report.coarse_s, 3),
            "fine": round(report.fine_s, 3),
        },
        "results": [
            {
                "shape": list(r.shape) if isinstance(r.shape, tuple) else r.shape,
                "winner": format_dataclass_literal(r.winner),
                "winner_us": round(r.winner_ms * 1000, 3),
                "winner_spills": r.winner_spills,
                "prod": None if r.prod_cfg is None else format_dataclass_literal(r.prod_cfg),
                "prod_us": None if r.prod_ms is None else round(r.prod_ms * 1000, 3),
                "evaluated": r.evaluated,
                "rejected": dict(r.rejected),
            }
            for r in report.results
        ],
        "rules": None if rules is None else [to_json_data(r, tag_types=tag_types) for r in rules],
    }


def write_json_run(
    path: Path,
    *,
    target: AcceleratorTarget,
    gpu_name: str,
    opts: TournamentConfig,
    stages: Sequence[Mapping[str, Any]],
) -> None:
    """Write a provenance-tagged JSON summary of an offline autotuning run."""
    payload = {
        "environment": {
            "gpu_name": gpu_name,
            "backend": target.backend,
            "architecture": target.architecture,
            "torch_version": torch.__version__,
            "triton_version": triton.__version__,
            "git_sha": _git_sha(Path(__file__).resolve().parents[2]),
        },
        "config": {
            "coarse_warmup_ms": opts.coarse_warmup_ms,
            "coarse_rep_ms": opts.coarse_rep_ms,
            "fine_warmup_ms": opts.fine_warmup_ms,
            "fine_rep_ms": opts.fine_rep_ms,
            "top_k": opts.top_k,
            "coarse_margin": opts.coarse_margin,
            "stability_pct": opts.stability_pct,
            "require_zero_spill": opts.require_zero_spill,
        },
        "stages": list(stages),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Tuning-module integration (arch lookup, invariant validation, JSON writes)
# ---------------------------------------------------------------------------


def resolve_tuning_arch(tuning_mod: ModuleType, target: AcceleratorTarget) -> str:
    """Resolve ``target`` to its canonical architecture key in ``tuning_mod.ARCH_TUNINGS``."""
    mod: Any = tuning_mod
    resolved = mod.resolve_arch_tuning(target)
    for arch_name, table in mod.ARCH_TUNINGS.items():
        if table is resolved:
            return str(arch_name)
    for arch_name, table in mod.ARCH_TUNINGS.items():
        if table == resolved:
            return str(arch_name)
    raise KeyError(f"Could not match resolved tuning for {target} in {tuning_mod.__name__}")


def _build_dm_rules(tuning_mod: ModuleType, report: GridTuneReport[Any, Any]) -> tuple[Any, ...]:
    mod: Any = tuning_mod
    rows = compress_rules(report.results, exact_key=lambda s: s[0], range_key=lambda s: s[1])
    return tuple(mod.Rule(d=d, max_m=max_m, cfg=cfg) for d, max_m, cfg in rows)


def validate_stage_rules(
    reg: RegisteredStage,
    target: AcceleratorTarget,
    rules: Sequence[object],
) -> str:
    """Validate ``rules`` against ``reg.tuning.validate_tuning`` and return the resolved arch."""
    if reg.tuning is None or reg.stage is None:
        raise ValueError(f"Stage {reg.stage_id!r} is report-only (no tuning module bound)")
    mod: Any = reg.tuning
    arch_name = resolve_tuning_arch(reg.tuning, target)
    base = mod.ARCH_TUNINGS[arch_name]
    stage_obj = getattr(base, reg.stage)
    candidate = replace(base, **{reg.stage: replace(stage_obj, rules=tuple(rules))})
    mod.validate_tuning(candidate, arch=arch_name)
    return arch_name


def write_stage_rules(
    reg: RegisteredStage,
    target: AcceleratorTarget,
    rules: Sequence[object],
    *,
    provenance: Mapping[str, Any] | None = None,
    dest_override: Path | None = None,
) -> tuple[Path, bool]:
    """Validate ``rules`` and update ``tuning.json`` (or ``tuning/<arch>.json``) in place."""
    if reg.tuning is None or reg.stage is None:
        raise ValueError(f"Stage {reg.stage_id!r} is report-only (no tuning module bound)")
    arch_name = validate_stage_rules(reg, target, rules)
    mod: Any = reg.tuning
    dest: Path = mod.TUNING_DATA_PATH if dest_override is None else dest_override
    tag_types: Mapping[str, type[Any]] = getattr(mod, "TAG_TYPES", MappingProxyType({}))
    changed = write_tuning_stage(
        dest,
        arch_name,
        reg.stage,
        rules,
        tag_types=tag_types,
        provenance=provenance,
    )
    if changed:
        reloaded = load_arch_tunings(dest, type(mod.ARCH_TUNINGS[arch_name]), tag_types=tag_types)
        mod.validate_tuning(reloaded[arch_name], arch=arch_name)
    return dest, changed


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
    tuning: ModuleType | None = None
    stage: str | None = None
    build_rules: RulesBuilder | None = None
    description: str = ""

    @property
    def is_writable(self) -> bool:
        return self.tuning is not None and self.stage is not None


_REGISTRY: list[RegisteredStage] = []
_DISCOVERED = False


def register_stage(
    stage_id: str,
    *,
    backends: Sequence[str],
    tuning: ModuleType | None = None,
    stage: str | None = None,
    build_rules: RulesBuilder | None = None,
) -> Callable[[StageBuilder], StageBuilder]:
    """Register a stage builder under ``"<op>.<stage>"`` for ``backends``."""
    op, sep, stage_name = stage_id.partition(".")
    if not sep or not op or not stage_name:
        raise ValueError(f"stage_id must have form '<op>.<stage>', got {stage_id!r}")
    if (tuning is None) != (stage is None):
        raise ValueError("register_stage requires both 'tuning' and 'stage' together, or neither")
    norm = tuple(b.strip().lower() for b in backends)
    rules_fn: RulesBuilder | None
    if build_rules is not None:
        rules_fn = build_rules
    elif tuning is not None:
        rules_fn = lambda report, m=tuning: _build_dm_rules(m, report)  # noqa: E731
    else:
        rules_fn = None

    def decorator(fn: StageBuilder) -> StageBuilder:
        doc = fn.__doc__.strip().splitlines()[0] if fn.__doc__ else ""
        _REGISTRY.append(
            RegisteredStage(
                stage_id=stage_id,
                op=op,
                backends=norm,
                build=fn,
                tuning=tuning,
                stage=stage,
                build_rules=rules_fn,
                description=doc,
            )
        )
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
