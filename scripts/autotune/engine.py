"""Op-agnostic offline GPU autotuner: Model C two-phase stages, declarative spaces, JSON I/O.

Model C separates every autotunable stage into two clean phases:
1. ``StageDefinition`` (pure CPU — shapes, declarative ``space``, ``prod_cfg`` lookup, rules).
   Because it never allocates GPU tensors, CPU CI exhaustively validates every search space
   against ``validate_tuning`` across every supported GPU architecture.
2. ``StageHarness`` (lazy GPU harness returned by ``prepare(dev, target)`` only during GPU runs).
"""

from __future__ import annotations

import importlib
import math
import pkgutil
import re
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Hashable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field, fields, is_dataclass, replace
from pathlib import Path
from types import MappingProxyType, ModuleType
from typing import Any

import torch
import triton
import triton.testing
from triton.runtime.errors import OutOfResources

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._tuning_io import load_arch_tunings

from ._io import (
    ShapeResult,
    StageReport,
    TournamentConfig,
    format_dataclass_literal,
    make_provenance,
    report_to_dict,
    write_json_run,
    write_tuning_stage,
)
from ._precompile import PrecompilePool, default_compile_workers, is_capturing
from ._space import (
    CandidateFamily,
    CandidateValidator,
    FixedCandidate,
    Guard,
    Refine,
    SpaceEntry,
    expand_coarse_space,
    expand_refine_space,
    format_space_description,
)

type CandidateRunner[CfgT] = Callable[[CfgT], Any]
type RulesBuilder = Callable[[StageReport[Any, Any]], tuple[Any, ...]]

_EMPTY_COUNTS: Mapping[str, int] = MappingProxyType({})
_AMD_SPILL_PATTERNS = (
    r"vgpr_spill[^:]*:\s*(\d+)",
    r"sgpr_spill[^:]*:\s*(\d+)",
    r"amdhsa_private_segment_fixed_size\s+(\d+)",
)


class UnsupportedCandidateError(ValueError):
    """Signal that a candidate is intentionally unsupported for a shape (skip cleanly)."""


@dataclass(frozen=True, slots=True)
class StageHarness[ShapeT, CfgT]:
    """GPU benchmark harness created lazily by ``StageDefinition.prepare(dev, target)``."""

    runners: Callable[[ShapeT], CandidateRunner[CfgT] | Sequence[CandidateRunner[CfgT]]]
    spills: Callable[[ShapeT, CfgT], int | None] | None = None
    check: Callable[[torch.Tensor, torch.Tensor], bool] | None = None


@dataclass(frozen=True, slots=True)
class StageDefinition[ShapeT, CfgT]:
    """Pure-CPU autotune stage contract paired with a lazy GPU ``prepare`` harness."""

    stage_id: str
    backends: tuple[str, ...]
    description: str
    shapes: Sequence[ShapeT] | Callable[[AcceleratorTarget], Sequence[ShapeT]]
    space: tuple[SpaceEntry[Any], ...]
    prepare: Callable[[torch.device, AcceleratorTarget], StageHarness[ShapeT, CfgT]]
    prod_cfg: Callable[[Any, ShapeT], CfgT] | None = None
    spill_key: Callable[[ShapeT, CfgT], Hashable] | None = None
    tuning: ModuleType | None = None
    rules_field: str | None = None
    build_rules: RulesBuilder | None = None
    validate_candidate: Callable[[AcceleratorTarget, ShapeT, CfgT], None] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.space, tuple) or not self.space:
            raise ValueError(f"stage {self.stage_id!r}: space must be a non-empty tuple")
        for entry in self.space:
            if not isinstance(entry, (CandidateFamily, FixedCandidate)):
                raise ValueError(
                    f"stage {self.stage_id!r}: space entries must be CandidateFamily or "
                    f"FixedCandidate, got {entry!r}"
                )

    def resolve_shapes(self, target: AcceleratorTarget) -> list[ShapeT]:
        return list(self.shapes(target) if callable(self.shapes) else self.shapes)

    @property
    def op(self) -> str:
        return self.stage_id.partition(".")[0]

    @property
    def is_writable(self) -> bool:
        return self.tuning is not None and self.rules_field is not None

    @property
    def has_refine(self) -> bool:
        return any(isinstance(entry, CandidateFamily) and entry.has_refine for entry in self.space)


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
    if is_capturing():
        for probe in probes:
            probe()
        return 0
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
    defn: StageDefinition[ShapeT, CfgT],
    harness: StageHarness[ShapeT, CfgT],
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
    check_fn = harness.check or default_allclose
    for cand in candidates:
        if cand in state.coarse:
            continue
        try:
            if harness.spills is None:
                sp = None
            elif defn.spill_key is not None:
                memo_key = defn.spill_key(shape, cand)
                if memo_key not in spill_memo:
                    spill_memo[memo_key] = harness.spills(shape, cand)
                sp = spill_memo[memo_key]
            else:
                sp = harness.spills(shape, cand)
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


def _normalize_runners[CfgT](
    raw: CandidateRunner[CfgT] | Sequence[CandidateRunner[CfgT]],
) -> tuple[CandidateRunner[CfgT], ...]:
    return (raw,) if callable(raw) else tuple(raw)


def _precompile_candidates[ShapeT, CfgT](
    pool: PrecompilePool,
    defn: StageDefinition[ShapeT, CfgT],
    harness: StageHarness[ShapeT, CfgT],
    shape: ShapeT,
    runners: Sequence[CandidateRunner[CfgT]],
    candidates: Sequence[CfgT],
    seen_spill_keys: set[Hashable],
) -> float:
    """Capture and parallel-compile unique uncached Triton/Gluon kernels for one shape."""
    t0 = time.perf_counter()
    probes: list[Callable[[], object]] = []
    for cand in candidates:
        for runner in runners:
            probes.append(lambda r=runner, c=cand: r(c))
        if harness.spills is not None:
            if defn.spill_key is not None:
                key = defn.spill_key(shape, cand)
                if key in seen_spill_keys:
                    continue
                seen_spill_keys.add(key)
            spills_fn = harness.spills
            probes.append(lambda sp=spills_fn, s=shape, c=cand: sp(s, c))
    jobs = pool.capture(probes, skip_errors=(OutOfResources, UnsupportedCandidateError))
    pool.compile_jobs(jobs)
    return time.perf_counter() - t0


def _precompile_stage[ShapeT, CfgT](
    pool: PrecompilePool,
    defn: StageDefinition[ShapeT, CfgT],
    harness: StageHarness[ShapeT, CfgT],
    target: AcceleratorTarget,
    shapes: Sequence[ShapeT],
    arch_tuning: object,
    validator: CandidateValidator[ShapeT, CfgT] | None,
) -> float:
    """Capture and parallel-compile all uncached coarse + spill kernels across every shape."""
    t0 = time.perf_counter()
    seen_spill_keys: set[Hashable] = set()
    jobs = []
    seen_hashes: set[str] = set()
    for shape in shapes:
        runners = _normalize_runners(harness.runners(shape))
        core, _ = expand_coarse_space(defn.space, target, shape, validator=validator)
        prod = defn.prod_cfg(arch_tuning, shape) if defn.prod_cfg is not None else None
        if prod is not None and prod not in core:
            core.append(prod)
        probes: list[Callable[[], object]] = []
        for cand in core:
            for runner in runners:
                probes.append(lambda r=runner, c=cand: r(c))
            if harness.spills is not None:
                if defn.spill_key is not None:
                    key = defn.spill_key(shape, cand)
                    if key in seen_spill_keys:
                        continue
                    seen_spill_keys.add(key)
                spills_fn = harness.spills
                probes.append(lambda sp=spills_fn, s=shape, c=cand: sp(s, c))
        for job in pool.capture(probes, skip_errors=(OutOfResources, UnsupportedCandidateError)):
            if job.cache_hash not in seen_hashes:
                seen_hashes.add(job.cache_hash)
                jobs.append(job)
    pool.compile_jobs(jobs)
    return time.perf_counter() - t0


def _select_finalists[CfgT](
    ranked: Sequence[tuple[float, CfgT]],
    runners: Sequence[CandidateRunner[CfgT]],
    refs: Sequence[torch.Tensor | None],
    *,
    prod: CfgT | None,
    anchor_idx: int | None,
    check_fn: Callable[[torch.Tensor, torch.Tensor], bool],
    state: _ScreenState[CfgT],
    opts: TournamentConfig,
) -> list[CfgT]:
    """Select top-k finalists within ``coarse_margin``, verifying full multi-runner parity."""
    non_anchor = (
        [(runners[i], refs[i]) for i in range(len(runners)) if i != anchor_idx]
        if anchor_idx is not None
        else []
    )
    non_anchor_runners = [r for r, _ in non_anchor]
    non_anchor_refs = [ref for _, ref in non_anchor]

    finalists: list[CfgT] = []
    best_valid: float | None = None
    for ms, cand in ranked:
        if best_valid is not None and ms > best_valid * opts.coarse_margin:
            break
        if non_anchor and cand != prod:
            try:
                ok = _verify_candidate(non_anchor_runners, non_anchor_refs, cand, check_fn)
            except OutOfResources:
                state.coarse[cand] = None
                state.rejected["oom"] += 1
                continue
            except UnsupportedCandidateError:
                state.coarse[cand] = None
                state.rejected["unsupported"] += 1
                continue
            if not ok:
                state.coarse[cand] = None
                state.rejected["parity"] += 1
                continue
        if best_valid is None:
            best_valid = ms
        finalists.append(cand)
        if len(finalists) >= opts.top_k:
            break
    if prod is not None and state.coarse.get(prod) is not None and prod not in finalists:
        finalists.append(prod)
    return finalists


@dataclass(slots=True)
class _TuneContext[ShapeT, CfgT]:
    defn: StageDefinition[ShapeT, CfgT]
    harness: StageHarness[ShapeT, CfgT]
    target: AcceleratorTarget
    report_name: str
    arch_tuning: object
    validator: CandidateValidator[ShapeT, CfgT] | None
    spill_memo: dict[Hashable, int | None]
    refine_spill_seen: set[Hashable]
    active_pool: PrecompilePool | None
    use_precompile: bool
    opts: TournamentConfig
    bench_fn: Callable[[Callable[[], object], int, int], float] | None


def _tune_one_shape[ShapeT, CfgT](
    ctx: _TuneContext[ShapeT, CfgT],
    shape: ShapeT,
) -> tuple[ShapeResult[ShapeT, CfgT], float, float, float, float]:
    """Run prep, coarse/refine screening, and fine scoring for a single shape."""
    defn, harness, target, opts = ctx.defn, ctx.harness, ctx.target, ctx.opts
    pre_s = 0.0
    check_fn = harness.check or default_allclose

    t0 = time.perf_counter()
    runners = _normalize_runners(harness.runners(shape))
    prod = defn.prod_cfg(ctx.arch_tuning, shape) if defn.prod_cfg is not None else None
    refs: list[torch.Tensor | None] = [None] * len(runners)
    if prod is not None:
        for idx, runner in enumerate(runners):
            ref_val = runner(prod)
            torch.cuda.synchronize()
            if isinstance(ref_val, torch.Tensor):
                refs[idx] = ref_val.clone()
    prep_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    state: _ScreenState[CfgT] = _ScreenState()
    core, _ = expand_coarse_space(defn.space, target, shape, validator=ctx.validator)
    if not core:
        raise RuntimeError(
            f"Search space produced 0 legal candidates for {ctx.report_name} shape={shape}"
        )
    if prod is not None and prod not in core:
        core.append(prod)

    anchor_idx = len(runners) // 2 if (opts.coarse_anchor_only and len(runners) > 1) else None
    coarse_runners = (runners[anchor_idx],) if anchor_idx is not None else runners
    coarse_refs = (refs[anchor_idx],) if anchor_idx is not None else refs
    _screen(
        defn,
        harness,
        shape,
        coarse_runners,
        coarse_refs,
        core,
        state,
        spill_memo=ctx.spill_memo,
        opts=opts,
        bench_fn=ctx.bench_fn,
    )

    if defn.has_refine:
        valid = sorted(
            ((ms, c) for c, ms in state.coarse.items() if ms is not None),
            key=lambda x: x[0],
        )
        refined = expand_refine_space(
            defn.space,
            target,
            shape,
            [c for _, c in valid[: opts.top_k]],
            validator=ctx.validator,
        )
        unseen = [c for c in refined if c not in state.coarse]
        if ctx.use_precompile and ctx.active_pool is not None and unseen:
            pre_dt = _precompile_candidates(
                ctx.active_pool, defn, harness, shape, runners, unseen, ctx.refine_spill_seen
            )
            pre_s += pre_dt
            t1 += pre_dt
        _screen(
            defn,
            harness,
            shape,
            coarse_runners,
            coarse_refs,
            refined,
            state,
            spill_memo=ctx.spill_memo,
            opts=opts,
            bench_fn=ctx.bench_fn,
        )
    coarse_s = time.perf_counter() - t1

    t2 = time.perf_counter()
    ranked = sorted(
        ((ms, c) for c, ms in state.coarse.items() if ms is not None),
        key=lambda x: x[0],
    )
    finalists = _select_finalists(
        ranked,
        runners,
        refs,
        prod=prod,
        anchor_idx=anchor_idx,
        check_fn=check_fn,
        state=state,
        opts=opts,
    )
    if not finalists:
        raise RuntimeError(
            f"No valid candidate passed for {ctx.report_name} shape={shape} "
            f"(rejected={dict(state.rejected)})"
        )
    fine = {
        c: _score(
            runners,
            c,
            warmup_ms=opts.fine_warmup_ms,
            rep_ms=opts.fine_rep_ms,
            bench_fn=ctx.bench_fn,
        )
        for c in finalists
    }
    fine_s = time.perf_counter() - t2

    best_cfg = min(fine, key=lambda c: fine[c])
    best_ms = fine[best_cfg]
    prod_ms = fine.get(prod) if prod is not None else None
    if prod is not None and prod_ms is not None and prod_ms <= best_ms * (1.0 + opts.stability_pct):
        best_cfg, best_ms = prod, prod_ms

    result = ShapeResult(
        shape=shape,
        winner=best_cfg,
        winner_ms=best_ms,
        winner_spills=state.spills.get(best_cfg),
        prod_cfg=prod,
        prod_ms=prod_ms,
        evaluated=len(state.coarse),
        rejected=MappingProxyType(dict(state.rejected)) if state.rejected else _EMPTY_COUNTS,
    )
    return result, pre_s, prep_s, coarse_s, fine_s


def tune_stage[ShapeT, CfgT](
    defn: StageDefinition[ShapeT, CfgT],
    harness: StageHarness[ShapeT, CfgT],
    target: AcceleratorTarget,
    config: TournamentConfig | None = None,
    *,
    bench_fn: Callable[[Callable[[], object], int, int], float] | None = None,
    compile_pool: PrecompilePool | None = None,
) -> StageReport[ShapeT, CfgT]:
    """Run 2-step coarse-then-fine tournament autotuning across every shape in ``defn``."""
    opts = TournamentConfig() if config is None else config
    precompile_s = prep_s = coarse_s = fine_s = 0.0
    results: list[ShapeResult[ShapeT, CfgT]] = []
    tuning_mod: Any = defn.tuning
    arch_tuning: Any = tuning_mod.resolve_arch_tuning(target) if tuning_mod is not None else None
    report_name = f"{defn.stage_id} ({target.backend}:{target.architecture})"
    shapes = defn.resolve_shapes(target)
    validator = _make_candidate_validator(defn, target)
    workers = default_compile_workers() if opts.compile_workers is None else opts.compile_workers
    use_precompile = bench_fn is None and workers > 1

    pool_ctx = (
        nullcontext(compile_pool)
        if compile_pool is not None
        else (PrecompilePool(max_workers=workers) if use_precompile else nullcontext(None))
    )
    with pool_ctx as active_pool:
        if use_precompile and active_pool is not None:
            precompile_s += _precompile_stage(
                active_pool, defn, harness, target, shapes, arch_tuning, validator
            )
        ctx = _TuneContext(
            defn=defn,
            harness=harness,
            target=target,
            report_name=report_name,
            arch_tuning=arch_tuning,
            validator=validator,
            spill_memo={},
            refine_spill_seen=set(),
            active_pool=active_pool,
            use_precompile=use_precompile,
            opts=opts,
            bench_fn=bench_fn,
        )
        for shape in shapes:
            res, pre_dt, prep_dt, coarse_dt, fine_dt = _tune_one_shape(ctx, shape)
            results.append(res)
            precompile_s += pre_dt
            prep_s += prep_dt
            coarse_s += coarse_dt
            fine_s += fine_dt

    return StageReport(report_name, tuple(results), prep_s, coarse_s, fine_s, precompile_s)


def run_stage[ShapeT, CfgT](
    defn: StageDefinition[ShapeT, CfgT],
    dev: torch.device,
    target: AcceleratorTarget,
    config: TournamentConfig | None = None,
    *,
    compile_pool: PrecompilePool | None = None,
) -> StageReport[ShapeT, CfgT]:
    """Prepare ``defn`` on ``dev`` and run the full coarse-to-fine tournament."""
    harness = defn.prepare(dev, target)
    return tune_stage(defn, harness, target, config, compile_pool=compile_pool)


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


def format_report[ShapeT, CfgT](report: StageReport[ShapeT, CfgT]) -> str:
    """Format one stage sweep summary table with speedups, spill counts, and rejections."""
    lines = [
        f"=== {report.name} "
        f"(total={report.total_s:.1f}s | precompile={report.precompile_s:.1f}s, "
        f"prep={report.prep_s:.1f}s, coarse={report.coarse_s:.1f}s, fine={report.fine_s:.1f}s) ==="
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


# ---------------------------------------------------------------------------
# Tuning-module integration, JSON writes, and CPU search-space validation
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


def _build_dm_rules(tuning_mod: ModuleType, report: StageReport[Any, Any]) -> tuple[Any, ...]:
    mod: Any = tuning_mod
    rows = compress_rules(report.results, exact_key=lambda s: s[0], range_key=lambda s: s[1])
    return tuple(mod.Rule(d=d, max_m=max_m, cfg=cfg) for d, max_m, cfg in rows)


def validate_stage_rules(
    defn: StageDefinition[Any, Any],
    target: AcceleratorTarget,
    rules: Sequence[object],
) -> str:
    """Validate ``rules`` against ``defn.tuning.validate_tuning`` and return the resolved arch."""
    if defn.tuning is None or defn.rules_field is None:
        raise ValueError(f"Stage {defn.stage_id!r} is report-only (no tuning module bound)")
    mod: Any = defn.tuning
    arch_name = resolve_tuning_arch(defn.tuning, target)
    base = mod.ARCH_TUNINGS[arch_name]
    stage_obj = getattr(base, defn.rules_field)
    candidate = replace(base, **{defn.rules_field: replace(stage_obj, rules=tuple(rules))})
    mod.validate_tuning(candidate, arch=arch_name)
    return arch_name


def write_stage_rules(
    defn: StageDefinition[Any, Any],
    target: AcceleratorTarget,
    rules: Sequence[object],
    *,
    provenance: Mapping[str, Any] | None = None,
    dest_override: Path | None = None,
) -> tuple[Path, bool]:
    """Validate ``rules`` and update ``tuning.json`` (or ``tuning/<arch>.json``) in place."""
    if defn.tuning is None or defn.rules_field is None:
        raise ValueError(f"Stage {defn.stage_id!r} is report-only (no tuning module bound)")
    arch_name = validate_stage_rules(defn, target, rules)
    mod: Any = defn.tuning
    dest: Path = mod.TUNING_DATA_PATH if dest_override is None else dest_override
    tag_types: Mapping[str, type[Any]] = getattr(mod, "TAG_TYPES", MappingProxyType({}))
    changed = write_tuning_stage(
        dest,
        arch_name,
        defn.rules_field,
        rules,
        tag_types=tag_types,
        provenance=provenance,
    )
    if changed:
        reloaded = load_arch_tunings(dest, type(mod.ARCH_TUNINGS[arch_name]), tag_types=tag_types)
        mod.validate_tuning(reloaded[arch_name], arch=arch_name)
    return dest, changed


def _effective_build_rules(defn: StageDefinition[Any, Any]) -> RulesBuilder | None:
    if defn.build_rules is not None:
        return defn.build_rules
    if defn.is_writable and defn.tuning is not None:
        tuning_mod = defn.tuning
        return lambda report, m=tuning_mod: _build_dm_rules(m, report)
    return None


def _make_candidate_validator[ShapeT, CfgT](
    defn: StageDefinition[ShapeT, CfgT],
    target: AcceleratorTarget,
) -> CandidateValidator[ShapeT, CfgT] | None:
    """Return a single-candidate legality validator backed by ``validate_tuning``."""
    if defn.validate_candidate is not None:
        return defn.validate_candidate
    rules_fn = _effective_build_rules(defn)
    if not defn.is_writable or rules_fn is None or defn.tuning is None or defn.rules_field is None:
        return None
    mod: Any = defn.tuning
    arch_name = resolve_tuning_arch(defn.tuning, target)
    base_stage = getattr(mod.ARCH_TUNINGS[arch_name], defn.rules_field)
    base_rules: tuple[object, ...] = tuple(base_stage.rules)

    def _validate(tgt: AcceleratorTarget, shape: ShapeT, cfg: CfgT) -> None:
        single_report = StageReport(
            defn.stage_id,
            (ShapeResult(shape, cfg, 1.0, 0, None, None, 1),),
            0.0,
            0.0,
            0.0,
        )
        single_rules = rules_fn(single_report)
        validate_stage_rules(defn, tgt, (*single_rules, *base_rules))

    return _validate


def _validate_shape_space(
    defn: StageDefinition[Any, Any],
    target: AcceleratorTarget,
    base_table: object,
    shape: object,
    arch_name: str,
    validator: CandidateValidator[Any, Any] | None,
) -> tuple[list[Any], int]:
    core, exps = expand_coarse_space(defn.space, target, shape, validator=validator)
    if not core:
        raise ValueError(f"{defn.stage_id} ({arch_name}) shape={shape}: search space empty")
    full_set = set(core)
    for entry, exp in zip(defn.space, exps, strict=True):
        if exp.active and not exp.candidates:
            raise ValueError(
                f"{defn.stage_id} ({arch_name}) shape={shape}: active family {entry.label!r} "
                f"produced 0 legal kept candidates (raw={exp.raw_count}, legal={exp.legal_count})"
            )
        if isinstance(entry, CandidateFamily) and entry.has_refine and exp.active:
            fam_refined = expand_refine_space(
                (entry,), target, shape, exp.candidates, validator=validator
            )
            if not fam_refined:
                raise ValueError(
                    f"{defn.stage_id} ({arch_name}) shape={shape}: active refine family "
                    f"{entry.label!r} produced 0 legal refined candidates"
                )
            full_set.update(fam_refined)
    if defn.prod_cfg is not None:
        prod = defn.prod_cfg(base_table, shape)
        if validator is not None:
            validator(target, shape, prod)
        if defn.is_writable and prod not in full_set:
            raise ValueError(
                f"{defn.stage_id} ({arch_name}) shape={shape}: production config {prod!r} "
                "is outside the declared search space"
            )
    return core, len(full_set)


def validate_stage_space(defn: StageDefinition[Any, Any]) -> None:
    """Exhaustively validate ``defn``'s pure-CPU search space across every supported GPU arch."""
    if defn.tuning is None:
        return
    mod: Any = defn.tuning
    backend = defn.backends[0]
    rules_fn = _effective_build_rules(defn)
    for arch_name, base_table in mod.ARCH_TUNINGS.items():
        target = AcceleratorTarget(backend=backend, architecture=arch_name)
        shapes = defn.resolve_shapes(target)
        if not shapes:
            raise ValueError(f"{defn.stage_id} ({arch_name}): shapes resolved empty")
        validator = _make_candidate_validator(defn, target)
        sample_results: list[ShapeResult[Any, Any]] = []
        for shape in shapes:
            core, total_count = _validate_shape_space(
                defn, target, base_table, shape, arch_name, validator
            )
            sample_results.append(ShapeResult(shape, core[0], 1.0, 0, None, None, total_count))
        if defn.is_writable and rules_fn is not None:
            fake_report = StageReport(defn.stage_id, tuple(sample_results), 0.0, 0.0, 0.0)
            validate_stage_rules(defn, target, rules_fn(fake_report))


def describe_stage_space(defn: StageDefinition[Any, Any], target: AcceleratorTarget) -> str:
    """Evaluate ``defn.space`` on CPU for ``target`` and format a readable spec sheet."""
    shapes = defn.resolve_shapes(target)
    validator = _make_candidate_validator(defn, target)
    prod_by_shape: dict[Any, Any] | None = None
    if defn.prod_cfg is not None and defn.tuning is not None:
        mod: Any = defn.tuning
        arch_tuning = mod.resolve_arch_tuning(target)
        prod_by_shape = {s: defn.prod_cfg(arch_tuning, s) for s in shapes}
    dest_label = f" -> {defn.rules_field}.rules" if defn.is_writable else " (report-only)"
    return format_space_description(
        stage_id=defn.stage_id,
        target=target,
        dest_label=dest_label,
        shapes=shapes,
        space=defn.space,
        validator=validator,
        prod_by_shape=prod_by_shape,
    )


def stage_coverage_summary() -> list[tuple[str, str, str]]:
    """Return ``(module_label, stage_name, status)`` across all modern ``tuning.py`` modules."""
    stages = discover_plugins()
    registered: dict[tuple[str, str], str] = {}
    for s in stages:
        if s.tuning is not None:
            key = (s.tuning.__name__, s.rules_field or s.stage_id.partition(".")[2])
            registered[key] = "writable" if s.is_writable else "report-only"

    src_root = Path(__file__).resolve().parents[2] / "src" / "piper_kernels"
    rows: list[tuple[str, str, str]] = []
    for path in sorted(src_root.rglob("tuning.py")):
        rel = path.relative_to(src_root)
        if len(rel.parts) < 2 or rel.parts[-2] not in ("_nvidia", "_amd"):
            continue
        mod_name = "piper_kernels." + ".".join((*rel.parts[:-1], "tuning"))
        mod: Any = importlib.import_module(mod_name)
        arch_tunings = getattr(mod, "ARCH_TUNINGS", None)
        if not isinstance(arch_tunings, Mapping) or not arch_tunings:
            continue
        sample = next(iter(arch_tunings.values()))
        label = "/".join(rel.parts[:-1])
        for f in fields(sample):
            sub = getattr(sample, f.name)
            if is_dataclass(sub) and hasattr(sub, "rules"):
                status = registered.get((mod_name, f.name), "manual-only")
                rows.append((label, f.name, status))
    return rows


# ---------------------------------------------------------------------------
# Stage registry & recursive plugin auto-discovery
# ---------------------------------------------------------------------------

_REGISTRY: list[StageDefinition[Any, Any]] = []
_REGISTERED_KEYS: set[tuple[str, str]] = set()
_DISCOVERED = False


def register_stage[ShapeT, CfgT](
    defn: StageDefinition[ShapeT, CfgT],
) -> StageDefinition[ShapeT, CfgT]:
    """Validate and register a Model C ``StageDefinition`` (rejecting duplicate entries)."""
    op, sep, stage_name = defn.stage_id.partition(".")
    if not sep or not op or not stage_name:
        raise ValueError(f"stage_id must have form '<op>.<stage>', got {defn.stage_id!r}")
    if not defn.backends:
        raise ValueError(f"stage {defn.stage_id!r} must declare at least one backend")
    norm_backends = tuple(b.strip().lower() for b in defn.backends)
    for b in norm_backends:
        key = (defn.stage_id, b)
        if key in _REGISTERED_KEYS:
            raise ValueError(f"Duplicate autotune stage registration for {key!r}")

    if defn.rules_field is not None and defn.tuning is None:
        raise ValueError(f"stage {defn.stage_id!r}: 'rules_field' requires 'tuning' to be set")
    if defn.tuning is not None and defn.rules_field is not None:
        arch_tunings: Any = getattr(defn.tuning, "ARCH_TUNINGS", None)
        if not isinstance(arch_tunings, Mapping) or not arch_tunings:
            raise ValueError(f"{defn.tuning.__name__} must export non-empty ARCH_TUNINGS")
        for arch_name, table in arch_tunings.items():
            if not hasattr(table, defn.rules_field):
                raise ValueError(
                    f"stage {defn.stage_id!r}: {defn.tuning.__name__}.ARCH_TUNINGS[{arch_name!r}] "
                    f"has no attribute {defn.rules_field!r}"
                )

    normalized = replace(defn, backends=norm_backends, build_rules=_effective_build_rules(defn))
    for b in norm_backends:
        _REGISTERED_KEYS.add((normalized.stage_id, b))
    _REGISTRY.append(normalized)
    return normalized


def discover_plugins() -> tuple[StageDefinition[Any, Any], ...]:
    """Auto-import every flat plugin or plugin subpackage under ``scripts/autotune/`` once."""
    global _DISCOVERED  # noqa: PLW0603
    if not _DISCOVERED:
        pkg_dir = Path(__file__).resolve().parent
        for mod in sorted(pkgutil.iter_modules([str(pkg_dir)]), key=lambda m: m.name):
            if mod.name.startswith("_") or mod.name == "engine":
                continue
            if mod.ispkg:
                sub_dir = pkg_dir / mod.name
                for sub in sorted(pkgutil.iter_modules([str(sub_dir)]), key=lambda m: m.name):
                    if not sub.name.startswith("_"):
                        importlib.import_module(f"{__package__}.{mod.name}.{sub.name}")
            else:
                importlib.import_module(f"{__package__}.{mod.name}")
        _DISCOVERED = True
    return tuple(_REGISTRY)


def match_stage_selectors(
    stages: Sequence[StageDefinition[Any, Any]],
    selectors: Sequence[str],
    *,
    known_stages: Sequence[StageDefinition[Any, Any]] | None = None,
) -> list[StageDefinition[Any, Any]]:
    """Validate ``selectors`` against ``known_stages`` and return matching stages in order."""
    pool = stages if known_stages is None else known_stages
    known = {s.stage_id for s in pool} | {s.op for s in pool}
    tokens = [tok for raw in selectors if (tok := raw.strip())]
    for tok in tokens:
        if tok not in known:
            raise ValueError(f"Unknown selector {tok!r}. Known: {sorted(known)}")
    out: list[StageDefinition[Any, Any]] = []
    seen: set[tuple[str, tuple[str, ...]]] = set()
    for tok in tokens:
        for s in stages:
            key = (s.stage_id, s.backends)
            if tok in {s.stage_id, s.op} and key not in seen:
                seen.add(key)
                out.append(s)
    return out


def select_stages(
    selectors: Sequence[str], *, target: AcceleratorTarget, run_all: bool = False
) -> list[StageDefinition[Any, Any]]:
    """Resolve op/stage selectors against stages compatible with ``target.backend``."""
    all_stages = discover_plugins()
    compat = [s for s in all_stages if target.backend in s.backends]
    if run_all:
        return compat
    if not selectors:
        raise ValueError("Pass '<op>' / '<op>.<stage>' selectors, or --all / --list.")
    return match_stage_selectors(compat, selectors, known_stages=all_stages)


__all__ = [
    "CandidateFamily",
    "CandidateRunner",
    "FixedCandidate",
    "Guard",
    "PrecompilePool",
    "Refine",
    "RulesBuilder",
    "ShapeResult",
    "SpaceEntry",
    "StageDefinition",
    "StageHarness",
    "StageReport",
    "TournamentConfig",
    "UnsupportedCandidateError",
    "compress_rules",
    "default_allclose",
    "default_compile_workers",
    "describe_stage_space",
    "discover_plugins",
    "expand_coarse_space",
    "expand_refine_space",
    "format_dataclass_literal",
    "format_report",
    "load_arch_tunings",
    "make_provenance",
    "match_stage_selectors",
    "register_stage",
    "report_to_dict",
    "resolve_tuning_arch",
    "run_stage",
    "select_stages",
    "stage_coverage_summary",
    "triton_spills",
    "tune_stage",
    "validate_stage_rules",
    "validate_stage_space",
    "write_json_run",
    "write_stage_rules",
    "write_tuning_stage",
]
