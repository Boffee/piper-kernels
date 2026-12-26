"""Op-agnostic GPU tournament runner and public facade for offline autotuning.

Splits the autotuner into small focused core modules while exposing one import surface
for plugins and tests:
- ``_io.py``: tournament config/report dataclasses and JSON persistence
- ``_space.py``: declarative ``CandidateFamily`` / ``Refine`` / ``Guard`` DSL
- ``_precompile.py``: pure-CPU multi-process Triton/Gluon pre-compilation
- ``_registry.py``: Model C ``StageDefinition``, CPU validation, and plugin discovery
- ``engine.py`` (this file): GPU spill probing, coarse-to-fine tournament, and reporting
"""

from __future__ import annotations

import math
import re
import sys
import time
from collections import Counter
from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping, Sequence
from contextlib import nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from functools import cache, partial
from types import MappingProxyType
from typing import Any

import torch
import triton
import triton.testing
from triton.runtime.errors import OutOfResources
from triton.runtime.jit import JITFunction

from piper_kernels._triton.runtime import GraphWorkspace
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._tuning_io import load_arch_tunings

from ._io import (
    ShapeResult,
    StageReport,
    TournamentConfig,
    WaveTileCalibration,
    compute_source_hash,
    format_dataclass_literal,
    make_provenance,
    report_to_dict,
    write_json_run,
    write_tuning_patch,
    write_tuning_stage,
)
from ._precompile import (
    CompileJob,
    PrecompilePool,
    capture_kernel_asts,
    cuda_spill_stores,
    default_compile_workers,
    ephemeral_triton_cache,
    is_capturing,
)
from ._registry import (
    PDL_SUPPORT_GUARD,
    CandidateRunner,
    ParityBaseline,
    PatchBuilder,
    RulesBuilder,
    StageDefinition,
    StageHarness,
    VendorPlugin,
    apply_stage_patch,
    bound_sort_key,
    build_stage_patch,
    cap_tier_keys,
    collapse_interior_ties,
    collapse_runs,
    compress_crossover_threshold,
    compress_interval_rules,
    compress_rules,
    describe_stage_space,
    discover_plugins,
    enforce_monotonic_key,
    leaf_coverage_summary,
    make_candidate_validator,
    match_stage_selectors,
    normalize_tile_cta_costs,
    pdl_toggle_space,
    prune_identical_tiers,
    prune_subsumed_rules,
    register_stage,
    resolve_prod_tuning,
    resolve_tuning_arch,
    select_stages,
    smooth_monotonic_tier,
    stage_coverage_summary,
    stage_provenance_status,
    validate_stage_patch,
    validate_stage_rules,
    validate_stage_space,
    write_stage_patch,
    write_stage_rules,
)
from ._space import (
    CandidateFamily,
    CandidateValidator,
    FixedCandidate,
    Guard,
    Refine,
    SpaceEntry,
    expand_coarse_space,
    expand_refine_space,
)

_EMPTY_COUNTS: Mapping[str, int] = MappingProxyType({})
_BENCHMARKING: ContextVar[bool] = ContextVar("autotune_benchmarking", default=False)
# Track real AMDGPU VGPR/scratch spills: LLVM spills excess SGPRs into free VGPR lanes with
# zero scratch memory (``amdhsa_private_segment_fixed_size == 0``), whereas any SGPR spill to
# scratch raises ``amdhsa_private_segment_fixed_size > 0``.
_AMD_SPILL_PATTERNS = (
    r"vgpr_spill[^:]*:\s*(\d+)",
    r"amdhsa_private_segment_fixed_size\s+(\d+)",
)
_AMD_SGPR_SPILL_PATTERN = r"sgpr_spill[^:]*:\s*(\d+)"


def is_benchmarking() -> bool:
    """Return True inside timed benchmark loops (False during parity checks and unit tests)."""
    return _BENCHMARKING.get()


class ColdWeightRing:
    """Shared L2-overflowing slab producing cold weight views for CUDA-Graph GEMV loops."""

    def __init__(
        self,
        dev: torch.device,
        *,
        dtype: torch.dtype,
        seed: int = 399,
        max_bytes: int = 256 * 1024 * 1024,
        min_bytes: int = 64 * 1024 * 1024,
    ) -> None:
        l2_bytes = torch.cuda.get_device_properties(dev).L2_cache_size if dev.type == "cuda" else 0
        # AMD HIP reports only L2 (e.g. 8 MiB on RDNA4) and omits Infinity Cache (64 MiB MALL),
        # so enforce the same 256 MiB eviction floor used by _readonly_l2_flush_buffer().
        floor_bytes = (
            min(max_bytes, max(min_bytes, 256 * 1024 * 1024))
            if (dev.type == "cuda" and torch.version.hip is not None)
            else min_bytes
        )
        self.ring_bytes = max(floor_bytes, min(max_bytes, int(l2_bytes * 2.7)))
        elem_bytes = torch.empty((), dtype=dtype).element_size()
        n_elems = self.ring_bytes // elem_bytes
        low, high = (-127, 128) if dtype.is_signed else (0, 256)
        self._slab = torch.randint(
            low,
            high,
            (n_elems,),
            generator=torch.Generator(device=dev).manual_seed(seed),
            device=dev,
            dtype=dtype,
        )

    def views(
        self,
        primary: torch.Tensor,
        *,
        max_slots: int = 64,
        align_bytes: int = 16,
    ) -> tuple[torch.Tensor, ...]:
        """Return ``(primary, cold_view_1, ...)`` matching ``primary.shape`` across the slab."""
        elem_bytes = primary.element_size()
        n_elems = primary.numel()
        align_elems = max(1, align_bytes // elem_bytes)
        stride = ((n_elems + align_elems - 1) // align_elems) * align_elems
        ring_len = max(1, min(max_slots, self._slab.numel() // max(align_elems, stride)))
        return (
            primary,
            *(
                self._slab[i * stride : i * stride + n_elems].view(primary.shape)
                for i in range(ring_len - 1)
            ),
        )


def run_cold_weight_ring[OutT](
    weights: Sequence[torch.Tensor],
    step: Callable[[torch.Tensor], OutT],
) -> OutT:
    """Execute slot 0 outside timed loops; rotate across all cold views inside benchmarking."""
    if not is_benchmarking():
        return step(weights[0])
    out = step(weights[0])
    for w in weights[1:]:
        out = step(w)
    return out


class UnsupportedCandidateError(ValueError):
    """Signal that a candidate is intentionally unsupported for a shape (skip cleanly)."""


def default_allclose(ref: torch.Tensor, out: torch.Tensor) -> bool:
    """Default bf16/fp16 kernel parity check against the production baseline."""
    return bool(
        torch.isfinite(out).all() and torch.allclose(out.float(), ref.float(), atol=2e-2, rtol=2e-2)
    )


def default_int8_parity(ref: torch.Tensor, out: torch.Tensor) -> bool:
    """Default INT8 quantization parity check allowing rare <=1-LSB FP32 tie-crossings."""
    if out.dtype != ref.dtype or out.shape != ref.shape:
        return False
    if torch.equal(ref, out):
        return True
    max_diff = int((ref.to(torch.int16) - out.to(torch.int16)).abs().max().item())
    return max_diff <= 1 and float((ref != out).float().mean().item()) < 1e-3


def compiled_spills(compiled: object, *, include_amd_sgpr: bool = False) -> int:
    """Return observed register/scratch spills for a compiled Triton/Gluon kernel."""
    cuda_spills = cuda_spill_stores(compiled)
    if cuda_spills is not None:
        return cuda_spills
    spills = int(getattr(getattr(compiled, "metadata", None), "global_scratch_size", 0) or 0)
    spills += int(getattr(compiled, "n_spills", 0) or 0)
    amdgcn = getattr(compiled, "asm", {}).get("amdgcn", "")
    patterns = (
        (*_AMD_SPILL_PATTERNS, _AMD_SGPR_SPILL_PATTERN) if include_amd_sgpr else _AMD_SPILL_PATTERNS
    )
    for pat in patterns:
        m = re.search(pat, amdgcn)
        if m:
            spills += int(m.group(1))
    return spills


def _collect_jit_compiles(
    probes: Sequence[Callable[[], object]],
    *,
    filter_kernels: Sequence[object] | None = None,
    require_launch: bool = True,
) -> list[tuple[object, object]]:
    """Invoke ``probes`` with ``JITFunction.run(..., warmup=True)`` and record compiles."""
    filter_ids = None if filter_kernels is None else {id(k) for k in filter_kernels}
    jit_cls: Any = JITFunction
    orig_cls_run = jit_cls.run
    all_launched: list[tuple[object, object]] = []
    for probe in probes:
        launched: list[tuple[object, object]] = []

        def _recording_jit_run(
            jit_self: object,
            *args: object,
            _launched: list[tuple[object, object]] = launched,
            **kwargs: object,
        ) -> object:
            if filter_ids is not None and id(jit_self) not in filter_ids:
                return None
            kwargs["warmup"] = True
            compiled = orig_cls_run(jit_self, *args, **kwargs)
            if compiled is not None:
                _launched.append((jit_self, compiled))
            return compiled

        jit_cls.run = _recording_jit_run
        try:
            probe()
        finally:
            jit_cls.run = orig_cls_run
        if require_launch and not launched:
            if filter_kernels is not None:
                names = [getattr(k, "__name__", None) or repr(k) for k in filter_kernels]
                label = repr(names[0]) if len(names) == 1 else repr(names)
                raise RuntimeError(f"Spill probe did not launch {label}")
            raise RuntimeError("Spill probe did not launch any Triton/Gluon kernel")
        all_launched.extend(launched)
    return all_launched


def triton_spills(
    kernel: object | Sequence[object] | None,
    run_once: Callable[[], object] | Sequence[Callable[[], object]],
    *,
    include_amd_sgpr: bool = False,
    require_kernels: Sequence[object] = (),
    allow_empty: bool = False,
) -> int:
    """Inspect max register/scratch spills observed on ``kernel`` (or all launched kernels).

    Pass ``kernel=None`` to inspect EVERY Triton/Gluon ``JITFunction`` launched by ``run_once``
    in a single pass, or pass one/several ``JITFunction``s to compile and inspect only those
    kernels (skipping bystander kernels). Forces ``warmup=True`` on ``JITFunction.run`` so spill
    probes inspect compiled metadata/ISA with zero GPU launches while still reporting cached
    hits accurately. Raises ``RuntimeError`` if a probe finishes without launching the expected
    kernel(s) (unless ``allow_empty=True``).
    """
    probes = (run_once,) if callable(run_once) else tuple(run_once)
    if not probes:
        raise ValueError("triton_spills requires at least one probe callable")
    if kernel is None:
        filter_kernels: tuple[object, ...] | None = None
    elif isinstance(kernel, JITFunction):
        filter_kernels = (kernel,)
    elif isinstance(kernel, Sequence) and not isinstance(kernel, (str, bytes)):
        filter_kernels = tuple(kernel)
        if not filter_kernels:
            raise ValueError("triton_spills kernels filter must be non-empty")
        if not all(isinstance(k, JITFunction) for k in filter_kernels):
            raise TypeError(
                "triton_spills kernel sequence must contain only Triton/Gluon JITFunctions"
            )
    else:
        raise TypeError(
            "triton_spills kernel must be None, a Triton/Gluon JITFunction, or a sequence of them"
        )
    if is_capturing():
        _collect_jit_compiles(probes, filter_kernels=filter_kernels, require_launch=False)
        return 0
    launched = _collect_jit_compiles(
        probes,
        filter_kernels=filter_kernels,
        require_launch=not allow_empty,
    )
    if require_kernels:
        seen_ids = {id(k) for k, _ in launched}
        missing = [
            getattr(k, "__name__", None) or repr(k)
            for k in require_kernels
            if id(k) not in seen_ids
        ]
        if missing:
            raise RuntimeError(f"Spill probe did not launch required kernels: {missing}")
    return max(
        (compiled_spills(c, include_amd_sgpr=include_amd_sgpr) for _, c in launched),
        default=0,
    )


def all_launched_spills(
    target: AcceleratorTarget,
    run_once: Callable[[], object] | Sequence[Callable[[], object]],
    *,
    kernels: Sequence[object] | None = None,
    require_kernels: Sequence[object] = (),
    allow_empty: bool = False,
    include_amd_sgpr: bool | None = None,
) -> int:
    """Return max register/scratch spills across Triton/Gluon kernels launched by ``run_once``.

    Forces ``warmup=True`` on ``JITFunction.run`` (zero GPU launches), defaults AMDGPU SGPR spill
    inspection to ``target.is_amd_hip`` (override with ``include_amd_sgpr=False`` for kernels
    whose CI contract allows zero-scratch SGPR-to-VGPR lane spills), and optionally filters
    compilation and spill inspection to ``kernels`` so multi-stage pipelines ignore bystander
    kernels owned by other stages.
    """
    extra: dict[str, Any] = {}
    if require_kernels:
        extra["require_kernels"] = require_kernels
    if allow_empty:
        extra["allow_empty"] = allow_empty
    check_sgpr = target.is_amd_hip if include_amd_sgpr is None else include_amd_sgpr
    return triton_spills(kernels, run_once, include_amd_sgpr=check_sgpr, **extra)


def _is_stride_param(name: str) -> bool:
    return name.startswith("stride_") or name.endswith(
        ("_stride", "_s0", "_sb", "_sh", "_ss", "_st", "_sq")
    )


def _never_widen(_name: str) -> bool:
    return False


def unaligned_spills(
    target: AcceleratorTarget,
    run_fn: Callable[[], object],
    *,
    kernels: Sequence[object] | None = None,
    keep_ptr_div16: bool = False,
    widen_i64: Callable[[str], bool] | Iterable[str] | None = _is_stride_param,
    variants: Sequence[tuple[Mapping[str, str], Mapping[str, object]]] = (({}, {}),),
    include_amd_sgpr: bool | None = None,
) -> int:
    """Compile captured kernel ASTs with stripped alignment / i64 strides and report max spills.

    Captures live Triton/Gluon ``ASTSource``s directly from ``run_fn`` (zero GPU launches, immune
    to manual signature drift), strips divisibility attributes (optionally retaining 16-byte
    pointer alignment via ``keep_ptr_div16``), widens matching ``i32`` parameters to ``i64``, and
    compiles each ``(sig_overrides, constexpr_overrides)`` variant through ``triton.compile``.
    """
    check_sgpr = target.is_amd_hip if include_amd_sgpr is None else include_amd_sgpr
    should_widen: Callable[[str], bool]
    if widen_i64 is None:
        should_widen = _never_widen
    elif callable(widen_i64):
        should_widen = widen_i64
    else:
        should_widen = frozenset(widen_i64).__contains__

    captured = capture_kernel_asts(run_fn, kernels=kernels)
    if not captured:
        raise RuntimeError(
            f"unaligned_spills probe completed without invoking target kernels {kernels!r}"
        )
    worst = 0
    for cap in captured:
        param_idx = {p.name: idx for idx, p in enumerate(cap.kernel.params)}
        non_const = {p.name for p in cap.kernel.params if not p.is_constexpr}
        base_sig = {
            k: ("i64" if k in non_const and v in ("i32", "constexpr") and should_widen(k) else v)
            for k, v in cap.signature.items()
        }
        base_constexprs = {
            path: val
            for path, val in cap.constexprs.items()
            if not (len(path) == 1 and base_sig.get(cap.kernel.params[path[0]].name) != "constexpr")
        }
        base_attrs = (
            {
                (param_idx[k],): [["tt.divisibility", 16]]
                for k, v in base_sig.items()
                if isinstance(v, str) and v.startswith("*")
            }
            if keep_ptr_div16
            else {}
        )
        for sig_ovr, const_ovr in variants:
            sig = {**base_sig, **sig_ovr} if sig_ovr else base_sig
            constexprs = dict(base_constexprs)
            for sname, sval in sig_ovr.items():
                if sname in param_idx and sval != "constexpr":
                    constexprs.pop((param_idx[sname],), None)
            for cname, cval in const_ovr.items():
                if cname in param_idx:
                    constexprs[(param_idx[cname],)] = cval
            src = cap.kernel.ASTSource(cap.kernel, sig, constexprs, base_attrs)
            compiled = triton.compile(src, target=cap.target, options=cap.options)
            if compiled is not None:
                worst = max(worst, compiled_spills(compiled, include_amd_sgpr=check_sgpr))
    return worst


def build_shaped_workload_harness[ShapeT, SpecT: Hashable, FixtureT, CfgT, BackendT](  # noqa: PLR0913
    target: AcceleratorTarget,
    *,
    workloads: Callable[[ShapeT], Sequence[SpecT]],
    spill_workloads: Callable[[ShapeT, CfgT], Sequence[SpecT]] | Sequence[SpecT] | None,
    make_be: Callable[[ShapeT, CfgT], BackendT],
    make_fixture: Callable[[SpecT, int], FixtureT],
    run_fixture: Callable[[FixtureT, BackendT], torch.Tensor],
    seed_base: int = 100,
    runner_seed: Callable[[ShapeT, SpecT, int], int] | None = None,
    spill_seed: Callable[[SpecT], int] | None = None,
    check: Callable[[torch.Tensor, torch.Tensor], bool] | None = None,
    spill_kernels: Sequence[object] | None = None,
    include_amd_sgpr: bool | None = None,
    make_spill_be: Callable[[ShapeT, CfgT], BackendT] | None = None,
) -> StageHarness[ShapeT, CfgT]:
    """Build a multi-shape harness over ``workloads(shape)`` with ``all_launched_spills`` probes."""
    next_spill_seed = seed_base + 500

    @cache
    def spill_fixture(spec: SpecT) -> FixtureT:
        nonlocal next_spill_seed
        if spill_seed is not None:
            seed = spill_seed(spec)
        else:
            seed = next_spill_seed
            next_spill_seed += 1
        return make_fixture(spec, seed)

    def spills(shape: ShapeT, cfg: CfgT) -> int:
        if spill_workloads is None:
            return 0
        specs = spill_workloads(shape, cfg) if callable(spill_workloads) else spill_workloads
        if not specs:
            return 0
        be = (make_be if make_spill_be is None else make_spill_be)(shape, cfg)
        return all_launched_spills(
            target,
            [partial(run_fixture, spill_fixture(spec), be) for spec in specs],
            kernels=spill_kernels,
            require_kernels=spill_kernels or (),
            include_amd_sgpr=include_amd_sgpr,
        )

    def _run_one(fix: FixtureT, shape: ShapeT, cfg: CfgT) -> torch.Tensor:
        return run_fixture(fix, make_be(shape, cfg))

    def runners(shape: ShapeT) -> list[Callable[[CfgT], torch.Tensor]]:
        return [
            partial(
                _run_one,
                make_fixture(
                    spec,
                    runner_seed(shape, spec, idx) if runner_seed is not None else seed_base + idx,
                ),
                shape,
            )
            for idx, spec in enumerate(workloads(shape))
        ]

    return StageHarness(
        runners=runners,
        spills=spills if spill_workloads is not None else None,
        check=check,
    )


def build_workload_stage_harness[SpecT: Hashable, FixtureT, CfgT, BackendT](  # noqa: PLR0913
    target: AcceleratorTarget,
    *,
    workloads: Sequence[SpecT],
    make_be: Callable[[CfgT], BackendT],
    make_fixture: Callable[[SpecT, int], FixtureT],
    run_fixture: Callable[[FixtureT, BackendT], torch.Tensor],
    spill_workloads: Sequence[SpecT] | Callable[[CfgT], Sequence[SpecT]] | None = None,
    seed_base: int = 100,
    spill_seed: Callable[[SpecT], int] | None = None,
    check: Callable[[torch.Tensor, torch.Tensor], bool] | None = None,
    spill_kernels: Sequence[object] | None = None,
    include_amd_sgpr: bool | None = None,
) -> StageHarness[str, CfgT]:
    """Build a single-shape harness over ``workloads`` with ``all_launched_spills`` probes."""
    shaped_spills: Callable[[str, CfgT], Sequence[SpecT]] | Sequence[SpecT] | None = (
        (lambda _shape, cfg: spill_workloads(cfg)) if callable(spill_workloads) else spill_workloads
    )
    return build_shaped_workload_harness(
        target,
        workloads=lambda _shape: workloads,
        spill_workloads=shaped_spills,
        make_be=lambda _shape, cfg: make_be(cfg),
        make_fixture=make_fixture,
        run_fixture=run_fixture,
        seed_base=seed_base,
        spill_seed=spill_seed,
        check=check,
        spill_kernels=spill_kernels,
        include_amd_sgpr=include_amd_sgpr,
    )


_RO_FLUSH_CACHE: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}


def _readonly_l2_flush_buffer(dev: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Return a cached ``(slab, out_scalar)`` pair for read-only L2 eviction (>2.6x L2)."""
    idx = 0 if dev.index is None else int(dev.index)
    cached = _RO_FLUSH_CACHE.get(idx)
    if cached is not None:
        return cached
    l2_bytes = torch.cuda.get_device_properties(dev).L2_cache_size
    min_bytes = max(256 * 1024 * 1024, int(l2_bytes * 2.65))
    driver_active: Any = triton.runtime.driver.active
    buf: torch.Tensor = driver_active.get_empty_cache_for_benchmark()
    if buf.device != dev or buf.numel() * buf.element_size() < min_bytes:
        buf = torch.zeros(min_bytes // 4, device=dev, dtype=torch.int32)
    out = torch.empty((), device=dev, dtype=torch.int64)
    _RO_FLUSH_CACHE[idx] = (buf, out)
    return buf, out


def bench_cudagraph_cold_ms(
    fn: Callable[[], object],
    *,
    warmup_ms: int,
    rep_ms: int,
) -> float:
    """Time a single captured CUDA Graph replay preceded by a read-only L2 cache flush.

    Unlike ``triton.testing.do_bench_cudagraph`` (which unrolls replays L2-hot) and
    ``do_bench`` (which clears L2 via a 256 MiB memset whose writebacks stall short kernels),
    this preserves zero-CPU-gap multi-kernel/PDL chains while reading cold weights from DRAM.
    """
    dev = torch.device("cuda", torch.cuda.current_device())
    buf, out_scalar = _readonly_l2_flush_buffer(dev)
    with GraphWorkspace(dev):
        stream = torch.cuda.Stream(device=dev)
        stream.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(stream):
            fn()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                fn()
        torch.cuda.synchronize()
        est_start = torch.cuda.Event(enable_timing=True)
        est_end = torch.cuda.Event(enable_timing=True)
        est_start.record()
        for _ in range(5):
            torch.sum(buf, dim=0, out=out_scalar)
            graph.replay()
        est_end.record()
        torch.cuda.synchronize()
        est_ms = max(0.01, est_start.elapsed_time(est_end) / 5.0)
        n_warmup = max(2, min(20, int(warmup_ms / est_ms)))
        n_repeat = max(10, min(200, int(rep_ms / est_ms)))
        for _ in range(n_warmup):
            graph.replay()
        starts = [torch.cuda.Event(enable_timing=True) for _ in range(n_repeat)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(n_repeat)]
        for i in range(n_repeat):
            torch.sum(buf, dim=0, out=out_scalar)
            starts[i].record()
            graph.replay()
            ends[i].record()
        torch.cuda.synchronize()
        times = sorted(s.elapsed_time(e) for s, e in zip(starts, ends, strict=True))
        return float(times[len(times) // 2])


def _bench_ms(
    fn: Callable[[], object],
    *,
    warmup_ms: int,
    rep_ms: int,
    use_cuda_graph: bool = False,
    cold_l2: bool = True,
) -> float:
    if use_cuda_graph and torch.cuda.is_available():
        try:
            if cold_l2:
                return bench_cudagraph_cold_ms(fn, warmup_ms=warmup_ms, rep_ms=rep_ms)
            # Ensure fixture-prep kernels queued on the caller's stream complete before
            # triton.testing.do_bench_cudagraph launches fn() on a fresh unawaited side stream.
            torch.cuda.synchronize()
            with GraphWorkspace(torch.device("cuda")):
                measured = triton.testing.do_bench_cudagraph(fn, rep=rep_ms, return_mode="median")
        except RuntimeError as exc:
            sys.stderr.write(
                f"[autotune] CUDA graph capture failed ({exc}); falling back to eager do_bench\n"
            )
            measured = triton.testing.do_bench(
                fn, warmup=warmup_ms, rep=rep_ms, return_mode="median"
            )
    else:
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
    use_cuda_graph: bool = False,
    cold_l2: bool = True,
    bench_fn: Callable[[Callable[[], object], int, int], float] | None = None,
) -> float:
    measure = (
        (
            lambda fn: _bench_ms(
                fn,
                warmup_ms=warmup_ms,
                rep_ms=rep_ms,
                use_cuda_graph=use_cuda_graph,
                cold_l2=cold_l2,
            )
        )
        if bench_fn is None
        else (lambda fn: bench_fn(fn, warmup_ms, rep_ms))
    )
    tok = _BENCHMARKING.set(True)
    try:
        times = [measure(lambda r=r: r(cfg)) for r in runners]
    finally:
        _BENCHMARKING.reset(tok)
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
    reasons: dict[CfgT, str] = field(default_factory=dict)


def _reject[CfgT](state: _ScreenState[CfgT], cand: CfgT, reason: str) -> None:
    state.coarse[cand] = None
    state.rejected[reason] += 1
    state.reasons[cand] = reason


def _run_guarded[CfgT, T](
    state: _ScreenState[CfgT], cand: CfgT, action: Callable[[], T]
) -> tuple[bool, T | None]:
    """Run ``action`` and record expected ``OutOfResources`` / ``UnsupportedCandidateError``."""
    try:
        return True, action()
    except OutOfResources:
        _reject(state, cand, "oom")
        return False, None
    except UnsupportedCandidateError:
        _reject(state, cand, "unsupported")
        return False, None


def _normalize_runners[CfgT](
    raw: CandidateRunner[CfgT] | Sequence[CandidateRunner[CfgT]],
) -> tuple[CandidateRunner[CfgT], ...]:
    return (raw,) if callable(raw) else tuple(raw)


def _iter_candidate_probes[ShapeT, CfgT](
    defn: StageDefinition[ShapeT, CfgT],
    harness: StageHarness[ShapeT, CfgT],
    shape: ShapeT,
    runners: Sequence[CandidateRunner[CfgT]],
    candidates: Sequence[CfgT],
    seen_spill_keys: set[Hashable],
) -> Iterator[Callable[[], object]]:
    """Yield lazy zero-launch precompile probes for ``candidates`` across runners and spills."""
    for cand in candidates:
        for runner in runners:
            yield lambda r=runner, c=cand: r(c)
        if harness.spills is not None:
            if defn.spill_key is not None:
                key = defn.spill_key(shape, cand)
                if key in seen_spill_keys:
                    continue
                seen_spill_keys.add(key)
            spills_fn = harness.spills
            yield lambda sp=spills_fn, s=shape, c=cand: sp(s, c)


def _screen[ShapeT, CfgT](
    ctx: _TuneContext[ShapeT, CfgT],
    shape: ShapeT,
    runners: Sequence[CandidateRunner[CfgT]],
    refs: Sequence[torch.Tensor | None],
    candidates: Sequence[CfgT],
    state: _ScreenState[CfgT],
) -> None:
    defn, harness, opts = ctx.defn, ctx.harness, ctx.opts
    check_fn = harness.check or default_allclose
    for cand in candidates:
        if cand in state.coarse:
            continue

        def _eval(c: CfgT = cand) -> None:
            if harness.spills is None:
                sp = None
            elif defn.spill_key is not None:
                memo_key = defn.spill_key(shape, c)
                if memo_key not in ctx.spill_memo:
                    ctx.spill_memo[memo_key] = harness.spills(shape, c)
                sp = ctx.spill_memo[memo_key]
            else:
                sp = harness.spills(shape, c)
            state.spills[c] = sp
            if opts.require_zero_spill and sp is not None and sp > defn.max_spill_bytes:
                _reject(state, c, "spill")
                return
            if not _verify_candidate(runners, refs, c, check_fn):
                _reject(state, c, "parity")
                return
            state.coarse[c] = _score(
                runners,
                c,
                warmup_ms=opts.coarse_warmup_ms,
                rep_ms=opts.coarse_rep_ms,
                use_cuda_graph=ctx.use_cuda_graph,
                cold_l2=ctx.cold_l2,
                bench_fn=ctx.bench_fn,
            )

        _run_guarded(state, cand, _eval)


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
    other_runners = [r for r, _ in non_anchor]
    other_refs = [ref for _, ref in non_anchor]

    finalists: list[CfgT] = []
    best_valid: float | None = None
    for ms, cand in ranked:
        if best_valid is not None and ms > best_valid * opts.coarse_margin:
            break
        if non_anchor and cand != prod:
            ran, ok = _run_guarded(
                state,
                cand,
                lambda c=cand: _verify_candidate(other_runners, other_refs, c, check_fn),
            )
            if not ran:
                continue
            if not ok:
                _reject(state, cand, "parity")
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
    validator: CandidateValidator[ShapeT, CfgT] | None
    spill_memo: dict[Hashable, int | None]
    pool: PrecompilePool | None
    opts: TournamentConfig
    bench_fn: Callable[[Callable[[], object], int, int], float] | None
    use_cuda_graph: bool = False
    cold_l2: bool = True


def _run_refine_pass[ShapeT, CfgT](
    ctx: _TuneContext[ShapeT, CfgT],
    shape: ShapeT,
    runners: Sequence[CandidateRunner[CfgT]],
    refs: Sequence[torch.Tensor | None],
    *,
    prod: CfgT | None,
    anchor_idx: int | None,
    state: _ScreenState[CfgT],
) -> tuple[_ScreenState[CfgT], int | None, float]:
    """Expand and screen ``Refine`` neighbors around coarse seeds across all runners."""
    defn, harness, opts = ctx.defn, ctx.harness, ctx.opts
    valid = sorted(
        ((ms, c) for c, ms in state.coarse.items() if ms is not None),
        key=lambda x: x[0],
    )
    seeds = [c for _, c in valid[: opts.top_k]]
    if prod is not None and state.coarse.get(prod) is not None and prod not in seeds:
        seeds.append(prod)
    refined = expand_refine_space(
        defn.space,
        ctx.target,
        shape,
        seeds,
        validator=ctx.validator,
    )
    unseen = [c for c in refined if c not in state.coarse]
    pre_dt = 0.0
    if ctx.pool is not None and unseen:
        tp = time.perf_counter()
        ctx.pool.precompile(
            _iter_candidate_probes(
                defn, harness, shape, runners, unseen, set(ctx.spill_memo.keys())
            ),
            skip_errors=(OutOfResources, UnsupportedCandidateError),
        )
        pre_dt = time.perf_counter() - tp
    if anchor_idx is None:
        _screen(ctx, shape, runners, refs, refined, state)
        return state, None, pre_dt
    # Score coarse seeds + refined neighbors apples-to-apples across ALL runners so
    # single-anchor bias cannot eliminate multi-workload winners during Refine.
    refine_state: _ScreenState[CfgT] = _ScreenState(
        spills=state.spills, rejected=state.rejected, reasons=state.reasons
    )
    refine_pool = list(dict.fromkeys([*seeds, *refined]))
    _screen(ctx, shape, runners, refs, refine_pool, refine_state)
    if any(ms is not None for ms in refine_state.coarse.values()):
        return refine_state, None, pre_dt
    return state, anchor_idx, pre_dt


def _calibrate_winner[ShapeT, CfgT](
    ctx: _TuneContext[ShapeT, CfgT],
    shape: ShapeT,
    winner: CfgT,
) -> tuple[WaveTileCalibration | None, float]:
    if ctx.harness.calibrate is None:
        return None, 0.0

    def _measure(fn: Callable[[], object]) -> float:
        tok = _BENCHMARKING.set(True)
        try:
            if ctx.bench_fn is not None:
                return ctx.bench_fn(fn, ctx.opts.fine_warmup_ms, ctx.opts.fine_rep_ms)
            return _bench_ms(
                fn,
                warmup_ms=ctx.opts.fine_warmup_ms,
                rep_ms=ctx.opts.fine_rep_ms,
                use_cuda_graph=ctx.use_cuda_graph,
                cold_l2=ctx.cold_l2,
            )
        finally:
            _BENCHMARKING.reset(tok)

    t_cal = time.perf_counter()
    return ctx.harness.calibrate(shape, winner, _measure), time.perf_counter() - t_cal


def _tune_one_shape[ShapeT, CfgT](
    ctx: _TuneContext[ShapeT, CfgT],
    shape: ShapeT,
    prod: CfgT | None,
    ref_cfg: CfgT | None,
    core: Sequence[CfgT],
) -> tuple[ShapeResult[ShapeT, CfgT], float, float, float, float]:
    """Run prep, coarse/refine screening, and fine scoring for a single shape."""
    defn, harness, opts = ctx.defn, ctx.harness, ctx.opts
    pre_s = 0.0

    t0 = time.perf_counter()
    runners = _normalize_runners(harness.runners(shape))
    refs: list[torch.Tensor | None] = [None] * len(runners)
    if ref_cfg is not None:
        for idx, runner in enumerate(runners):
            ref_val = runner(ref_cfg)
            torch.cuda.synchronize()
            if isinstance(ref_val, torch.Tensor):
                refs[idx] = ref_val.clone()
    prep_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    state: _ScreenState[CfgT] = _ScreenState()
    anchor_idx = (
        len(runners) // 2
        if (defn.coarse_anchor_only and opts.coarse_anchor_only and len(runners) > 1)
        else None
    )
    coarse_runners = (runners[anchor_idx],) if anchor_idx is not None else runners
    coarse_refs = (refs[anchor_idx],) if anchor_idx is not None else refs
    _screen(ctx, shape, coarse_runners, coarse_refs, core, state)

    rank_state = state
    finalist_anchor_idx = anchor_idx
    if defn.has_refine:
        rank_state, finalist_anchor_idx, pre_dt = _run_refine_pass(
            ctx, shape, runners, refs, prod=prod, anchor_idx=anchor_idx, state=state
        )
        pre_s += pre_dt
        t1 += pre_dt
    coarse_s = time.perf_counter() - t1

    t2 = time.perf_counter()
    ranked = sorted(
        ((ms, c) for c, ms in rank_state.coarse.items() if ms is not None),
        key=lambda x: x[0],
    )
    finalists = _select_finalists(
        ranked,
        runners,
        refs,
        prod=prod,
        anchor_idx=finalist_anchor_idx,
        check_fn=harness.check or default_allclose,
        state=rank_state,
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
            use_cuda_graph=ctx.use_cuda_graph,
            cold_l2=ctx.cold_l2,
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

    calibration, cal_s = _calibrate_winner(ctx, shape, best_cfg)
    fine_s += cal_s

    prod_rejected: str | None = None
    if prod is not None and prod_ms is None:
        prod_reason = rank_state.reasons.get(prod) or state.reasons.get(prod)
        if prod_reason == "spill":
            prod_spills = state.spills.get(prod)
            prod_rejected = (
                f"spill({prod_spills}B>{defn.max_spill_bytes}B)"
                if prod_spills is not None
                else "spill"
            )
        elif prod_reason is not None:
            prod_rejected = prod_reason

    evaluated = len(set(state.coarse) | set(rank_state.coarse))
    result = ShapeResult(
        shape=shape,
        winner=best_cfg,
        winner_ms=best_ms,
        winner_spills=state.spills.get(best_cfg),
        prod_cfg=prod,
        prod_ms=prod_ms,
        evaluated=evaluated,
        rejected=MappingProxyType(dict(state.rejected)) if state.rejected else _EMPTY_COUNTS,
        prod_rejected=prod_rejected,
        calibration=calibration,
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
    tuning_mod: Any = defn.tuning
    arch_tuning: Any = tuning_mod.resolve_arch_tuning(target) if tuning_mod is not None else None
    report_name = f"{defn.stage_id} ({target.backend}:{target.architecture})"
    validator = make_candidate_validator(defn, target)

    shape_plans: list[tuple[ShapeT, CfgT | None, CfgT | None, list[CfgT]]] = []
    for shape in defn.resolve_shapes(target):
        core, _ = expand_coarse_space(defn.space, target, shape, validator=validator)
        if not core:
            raise RuntimeError(
                f"Search space produced 0 legal candidates for {report_name} shape={shape}"
            )
        raw_prod = (
            harness.prod_cfg(shape)
            if harness.prod_cfg is not None
            else (defn.prod_cfg(arch_tuning, shape) if defn.prod_cfg is not None else None)
        )
        if isinstance(raw_prod, ParityBaseline):
            prod: CfgT | None = None
            ref_cfg: CfgT | None = raw_prod.cfg
        else:
            prod = raw_prod
            ref_cfg = raw_prod
        if prod is not None and prod not in core:
            core.append(prod)
        shape_plans.append((shape, prod, ref_cfg, core))

    workers = default_compile_workers() if opts.compile_workers is None else opts.compile_workers
    use_precompile = bench_fn is None and workers > 1
    pool_ctx = (
        nullcontext(compile_pool if use_precompile else None)
        if compile_pool is not None
        else (PrecompilePool(max_workers=workers) if use_precompile else nullcontext(None))
    )

    results: list[ShapeResult[ShapeT, CfgT]] = []
    with pool_ctx as active_pool:
        if active_pool is not None:
            # Capture one shape at a time so fixture prep kernels run live outside capture
            # and uncached per-shape GPU fixtures are released before the next shape.
            t_pre = time.perf_counter()
            seen_spills: set[Hashable] = set()
            seen_hashes: set[str] = set()
            jobs: list[CompileJob] = []
            for shape, _prod, _ref_cfg, core in shape_plans:
                runners = _normalize_runners(harness.runners(shape))
                jobs.extend(
                    active_pool.capture(
                        _iter_candidate_probes(defn, harness, shape, runners, core, seen_spills),
                        skip_errors=(OutOfResources, UnsupportedCandidateError),
                        seen_hashes=seen_hashes,
                    )
                )
                del runners
            active_pool.compile(jobs)
            precompile_s += time.perf_counter() - t_pre

        effective_cuda_graph = (
            (target.is_nvidia_cuda or target.is_amd_hip)
            and bench_fn is None
            and (defn.use_cuda_graph if opts.cuda_graph is None else opts.cuda_graph)
        )
        ctx = _TuneContext(
            defn=defn,
            harness=harness,
            target=target,
            report_name=report_name,
            validator=validator,
            spill_memo={},
            pool=active_pool,
            opts=opts,
            bench_fn=bench_fn,
            use_cuda_graph=effective_cuda_graph,
            cold_l2=defn.cold_l2,
        )
        for shape, prod, ref_cfg, core in shape_plans:
            res, pre_dt, prep_dt, coarse_dt, fine_dt = _tune_one_shape(
                ctx, shape, prod, ref_cfg, core
            )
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
        prod_str = (
            f"{r.prod_ms * 1000:6.1f} us"
            if r.prod_ms is not None
            else (f"REJECTED:{r.prod_rejected}" if r.prod_rejected is not None else "   n/a us")
        )
        sp = "" if r.winner_spills is None else f" spills={r.winner_spills}"
        cal_parts: list[str] = []
        if r.calibration is not None:
            cal = r.calibration
            cal_parts.append(f"w={cal.wave_ms * 1000:.1f}us")
            if cal.cta_ms is not None:
                cal_parts.append(f"cta={cal.cta_ms * 1000:.1f}us")
            if cal.split_fixed_ms is not None and cal.split_slope_ms is not None:
                cal_parts.append(
                    f"sk={cal.split_fixed_ms * 1000:.1f}+{cal.split_slope_ms * 1000:.2f}s"
                )
        cal_str = (" [" + " ".join(cal_parts) + "]") if cal_parts else ""
        rej = (
            ""
            if not r.rejected
            else " rej=" + ",".join(f"{k}:{v}" for k, v in sorted(r.rejected.items()))
        )
        lines.append(
            f"  {r.shape}: {r.winner_ms * 1000:6.1f} us (prod={prod_str}) "
            f"[{tag:12s}] eval={r.evaluated:2d}{sp}{cal_str}{rej} "
            f"-> {format_dataclass_literal(r.winner)}"
        )
        if r.prod_rejected is not None and r.prod_cfg is not None:
            lines.append(
                f"  [WARN] prod rejected on {r.shape} ({r.prod_rejected}): "
                f"{format_dataclass_literal(r.prod_cfg)}"
            )
    return "\n".join(lines)


__all__ = [
    "PDL_SUPPORT_GUARD",
    "CandidateFamily",
    "CandidateRunner",
    "ColdWeightRing",
    "FixedCandidate",
    "Guard",
    "ParityBaseline",
    "PatchBuilder",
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
    "VendorPlugin",
    "WaveTileCalibration",
    "all_launched_spills",
    "apply_stage_patch",
    "bench_cudagraph_cold_ms",
    "bound_sort_key",
    "build_shaped_workload_harness",
    "build_stage_patch",
    "build_workload_stage_harness",
    "cap_tier_keys",
    "collapse_interior_ties",
    "collapse_runs",
    "compiled_spills",
    "compress_crossover_threshold",
    "compress_interval_rules",
    "compress_rules",
    "compute_source_hash",
    "default_allclose",
    "default_compile_workers",
    "default_int8_parity",
    "describe_stage_space",
    "discover_plugins",
    "enforce_monotonic_key",
    "ephemeral_triton_cache",
    "expand_coarse_space",
    "expand_refine_space",
    "format_dataclass_literal",
    "format_report",
    "is_benchmarking",
    "leaf_coverage_summary",
    "load_arch_tunings",
    "make_provenance",
    "match_stage_selectors",
    "normalize_tile_cta_costs",
    "pdl_toggle_space",
    "prune_identical_tiers",
    "prune_subsumed_rules",
    "register_stage",
    "replace",
    "report_to_dict",
    "resolve_prod_tuning",
    "resolve_tuning_arch",
    "run_cold_weight_ring",
    "run_stage",
    "select_stages",
    "smooth_monotonic_tier",
    "stage_coverage_summary",
    "stage_provenance_status",
    "triton_spills",
    "tune_stage",
    "unaligned_spills",
    "validate_stage_patch",
    "validate_stage_rules",
    "validate_stage_space",
    "write_json_run",
    "write_stage_patch",
    "write_stage_rules",
    "write_tuning_patch",
    "write_tuning_stage",
]
