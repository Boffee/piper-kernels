"""Op-agnostic GPU tournament runner and public facade for offline autotuning.

Splits the autotuner into small focused core modules while exposing one import surface
for plugins and tests:
- ``_io.py``: tournament config/report dataclasses, kernel-closure hashing, and JSON persistence
- ``_precompile.py``: pure-CPU multi-process Triton/Gluon pre-compilation
- ``_registry.py``: V2 ``StageDefinition``, CPU validation, provenance status, and plugin discovery
- ``_v2.py``: schema-driven V2 stage builders and 2-term wave-schedule calibration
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
from dataclasses import dataclass, field
from functools import cache, partial
from types import MappingProxyType
from typing import Any

import torch
import triton
import triton.testing
from triton.runtime.errors import OutOfResources
from triton.runtime.jit import JITFunction

from piper_kernels._triton.runtime import GraphWorkspace
from piper_kernels._triton.targets import (
    AcceleratorTarget,
    device_last_level_cache_bytes,
    resolve_last_level_cache_bytes,
)

from ._io import (
    ShapeResult,
    StageReport,
    TournamentConfig,
    WaveTileCalibration,
    compute_source_hash,
    format_dataclass_literal,
    make_provenance,
    report_to_dict,
    source_hash_files,
    write_json_run,
)
from ._precompile import (
    CompileJob,
    PrecompileBatch,
    PrecompilePool,
    capture_kernel_asts,
    cuda_spill_stores,
    default_compile_workers,
    ephemeral_triton_cache,
    is_capturing,
)
from ._registry import (
    CandidateRunner,
    CandidateValidator,
    ParityBaseline,
    StageDefinition,
    StageHarness,
    apply_stage_patch,
    compress_crossover_threshold,
    describe_stage_space,
    discover_plugins,
    expand_candidates,
    make_candidate_validator,
    match_stage_selectors,
    register_stage,
    resolve_prod_tuning,
    resolve_tuning_arch,
    select_stages,
    stage_coverage_summary,
    stage_provenance_status,
    validate_stage_patch,
    validate_stage_space,
    write_stage_patch,
)

_EMPTY_COUNTS: Mapping[str, int] = MappingProxyType({})
_BENCHMARKING: ContextVar[bool] = ContextVar("autotune_benchmarking", default=False)
_LLC_EVICTION_MULTIPLIER = 2.7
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


def llc_eviction_bytes(
    dev: torch.device,
    *,
    min_bytes: int,
    max_bytes: int | None = None,
    target: AcceleratorTarget | None = None,
) -> int:
    """Return a 16B-aligned cold-cache eviction size (>2.6x LLC) for ``dev``/``target``."""
    if target is not None:
        live_bytes = (
            device_last_level_cache_bytes(dev)
            if (
                dev.type == "cuda"
                and torch.cuda.is_available()
                and AcceleratorTarget.from_device(dev) == target
            )
            else 0
        )
        llc_bytes = resolve_last_level_cache_bytes(target, live_bytes)
    elif dev.type == "cuda":
        llc_bytes = resolve_last_level_cache_bytes(
            AcceleratorTarget.from_device(dev), device_last_level_cache_bytes(dev)
        )
    else:
        llc_bytes = 0
    size = max(min_bytes, int(llc_bytes * _LLC_EVICTION_MULTIPLIER))
    if max_bytes is not None:
        size = min(max_bytes, size)
    return ((size + 15) // 16) * 16


class ColdWeightRing:
    """Shared LLC-overflowing slab producing cold weight views for CUDA/HIP-Graph GEMV loops."""

    def __init__(
        self,
        dev: torch.device,
        *,
        dtype: torch.dtype,
        seed: int = 399,
        max_bytes: int = 256 * 1024 * 1024,
        min_bytes: int = 64 * 1024 * 1024,
        target: AcceleratorTarget | None = None,
    ) -> None:
        self.ring_bytes = llc_eviction_bytes(
            dev, min_bytes=min_bytes, max_bytes=max_bytes, target=target
        )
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
    """Return a cached ``(slab, out_scalar)`` pair for read-only LLC eviction (>2.6x LLC)."""
    idx = 0 if dev.index is None else int(dev.index)
    cached = _RO_FLUSH_CACHE.get(idx)
    if cached is not None:
        return cached
    min_bytes = llc_eviction_bytes(dev, min_bytes=256 * 1024 * 1024)
    buf: torch.Tensor | None = None
    if min_bytes <= 256 * 1024 * 1024:
        driver_active: Any = triton.runtime.driver.active
        cand: torch.Tensor = driver_active.get_empty_cache_for_benchmark()
        if cand.device == dev and cand.numel() * cand.element_size() >= min_bytes:
            buf = cand
    if buf is None:
        buf = torch.zeros(min_bytes // 4, device=dev, dtype=torch.int32)
    out = torch.empty((), device=dev, dtype=torch.int64)
    _RO_FLUSH_CACHE[idx] = (buf, out)
    return buf, out


_WARM_GRAPH_TARGET_REPLAY_MS = 2.0
_WARM_GRAPH_CAL_LAUNCHES = 5
_WARM_GRAPH_MAX_INNER = 500
_WARM_GRAPH_MIN_WARMUP_MS = 40


def _capture_warm_cudagraph(
    stream: torch.cuda.Stream,
    fn: Callable[[], object],
) -> tuple[torch.cuda.CUDAGraph, int, float]:
    """Capture ``fn`` on ``stream`` unrolled to ~2 ms/replay via a small calibration graph."""
    with torch.cuda.stream(stream):
        fn()
        s0 = torch.cuda.Event(enable_timing=True)
        e0 = torch.cuda.Event(enable_timing=True)
        s0.record()
        fn()
        e0.record()
        torch.cuda.synchronize()
        eager_ms = max(0.001, s0.elapsed_time(e0))
        n_cal = 1 if eager_ms >= _WARM_GRAPH_TARGET_REPLAY_MS else _WARM_GRAPH_CAL_LAUNCHES
        g_cal = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_cal, stream=stream):
            for _ in range(n_cal):
                fn()
        torch.cuda.synchronize()
        s0.record()
        g_cal.replay()
        e0.record()
        torch.cuda.synchronize()
        est_inner_ms = max(0.001, s0.elapsed_time(e0) / n_cal)
        n_inner = max(
            1, min(_WARM_GRAPH_MAX_INNER, int(_WARM_GRAPH_TARGET_REPLAY_MS / est_inner_ms))
        )
        if n_inner == n_cal:
            return g_cal, n_inner, est_inner_ms
        del g_cal
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            for _ in range(n_inner):
                fn()
        return graph, n_inner, est_inner_ms


def bench_cudagraph_ms(
    fn: Callable[[], object],
    *,
    warmup_ms: int,
    rep_ms: int,
    cold_l2: bool = True,
) -> float:
    """Time captured CUDA/HIP Graph replays with optional read-only L2 eviction.

    When ``cold_l2=True``, captures a single launch and precedes each replay with a read-only
    >2.6x-LLC reduction (avoiding ``do_bench``'s 256 MiB memset writebacks). When
    ``cold_l2=False``, calibrates true in-graph GPU latency inside a 1- or 5-launch graph and
    unrolls enough inner launches to reach ~2 ms per replay (amortizing per-replay HIP/CUDA
    graph dispatch overhead to <1% without ``triton.testing.do_bench_cudagraph``'s 10x ``rep_ms``
    continuous burn that triggers sustained-TDP clock throttling on high-power kernels).
    """
    dev = torch.device("cuda", torch.cuda.current_device())
    with GraphWorkspace(dev):
        stream = torch.cuda.Stream(device=dev)
        stream.wait_stream(torch.cuda.current_stream(dev))
        if cold_l2:
            flush_pair: tuple[torch.Tensor, torch.Tensor] | None = _readonly_l2_flush_buffer(dev)
            with torch.cuda.stream(stream):
                fn()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    fn()
            torch.cuda.synchronize()
            est_start = torch.cuda.Event(enable_timing=True)
            est_end = torch.cuda.Event(enable_timing=True)
            est_start.record()
            for _ in range(5):
                torch.sum(flush_pair[0], dim=0, out=flush_pair[1])
                graph.replay()
            est_end.record()
            torch.cuda.synchronize()
            est_ms = max(0.01, est_start.elapsed_time(est_end) / 5.0)
            n_inner = 1
            n_warmup = max(2, min(20, int(warmup_ms / est_ms)))
            n_repeat = max(10, min(200, int(rep_ms / est_ms)))
        else:
            flush_pair = None
            graph, n_inner, est_inner_ms = _capture_warm_cudagraph(stream, fn)
            torch.cuda.synchronize()
            est_ms = max(0.01, est_inner_ms * n_inner)
            # Apply the boost-clock warmup floor uniformly across warm graphs (including
            # multi-launch cold-weight/page-table rings whose composite est_inner_ms > 0.3 ms);
            # ultra-heavy kernels (>=20 ms) naturally clamp to n_warmup=2 via int(40 / est_ms).
            eff_warmup_ms = max(warmup_ms, _WARM_GRAPH_MIN_WARMUP_MS)
            n_warmup = max(2, min(30, int(eff_warmup_ms / est_ms)))
            # Cap warm replays at 50 (~100 ms at ~2 ms/replay) to stay below sustained-TDP cliffs.
            n_repeat = max(10, min(50, int(rep_ms / est_ms)))
        for _ in range(n_warmup):
            graph.replay()
        starts = [torch.cuda.Event(enable_timing=True) for _ in range(n_repeat)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(n_repeat)]
        for i in range(n_repeat):
            if flush_pair is not None:
                torch.sum(flush_pair[0], dim=0, out=flush_pair[1])
            starts[i].record()
            graph.replay()
            ends[i].record()
        torch.cuda.synchronize()
        times = sorted(s.elapsed_time(e) / n_inner for s, e in zip(starts, ends, strict=True))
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
            return bench_cudagraph_ms(fn, warmup_ms=warmup_ms, rep_ms=rep_ms, cold_l2=cold_l2)
        except RuntimeError as exc:
            sys.stderr.write(
                f"[autotune] CUDA graph capture failed ({exc}); falling back to eager do_bench\n"
            )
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


def _normalize_runners[CfgT](
    raw: CandidateRunner[CfgT] | Sequence[CandidateRunner[CfgT]],
) -> tuple[CandidateRunner[CfgT], ...]:
    return (raw,) if callable(raw) else tuple(raw)


def _iter_candidate_probes[CfgT](
    runners: Sequence[CandidateRunner[CfgT]],
    candidates: Sequence[CfgT],
) -> Iterator[Callable[[], object]]:
    """Yield lazy zero-launch precompile probes for ``candidates`` across runners."""
    for cand in candidates:
        for runner in runners:
            yield lambda r=runner, c=cand: r(c)


def _eval_spills[ShapeT, CfgT](
    ctx: _TuneContext[ShapeT, CfgT],
    shape: ShapeT,
    cand: CfgT,
    *,
    pool: PrecompilePool | None = None,
    seen_hashes: set[str] | None = None,
) -> tuple[int | None, float]:
    """Evaluate spill probes for ``cand`` (memoized via ``spill_key``), precompiling in parallel."""
    harness, defn = ctx.harness, ctx.defn
    if harness.spills is None:
        return None, 0.0
    memo_key = defn.spill_key(shape, cand) if defn.spill_key is not None else None
    if memo_key is not None and memo_key in ctx.spill_memo:
        return ctx.spill_memo[memo_key], 0.0
    pre_dt = 0.0
    if pool is not None:
        t_pre = time.perf_counter()
        spills_fn = harness.spills
        jobs = pool.capture(
            [lambda sp=spills_fn, s=shape, c=cand: sp(s, c)],
            skip_errors=(OutOfResources,),
            seen_hashes=seen_hashes,
        )
        if jobs:
            batch = pool.submit_batches([jobs])[0]
            try:
                batch.wait()
            finally:
                batch.cancel()
        pre_dt = time.perf_counter() - t_pre
    sp = harness.spills(shape, cand)
    if memo_key is not None:
        ctx.spill_memo[memo_key] = sp
    return sp, pre_dt


def _screen[ShapeT, CfgT](
    ctx: _TuneContext[ShapeT, CfgT],
    runners: Sequence[CandidateRunner[CfgT]],
    refs: Sequence[torch.Tensor | None],
    candidates: Sequence[CfgT],
    state: _ScreenState[CfgT],
) -> None:
    harness, opts = ctx.harness, ctx.opts
    check_fn = harness.check or default_allclose
    for cand in candidates:
        if cand in state.coarse:
            continue
        try:
            if not _verify_candidate(runners, refs, cand, check_fn):
                _reject(state, cand, "parity")
                continue
            state.coarse[cand] = _score(
                runners,
                cand,
                warmup_ms=opts.coarse_warmup_ms,
                rep_ms=opts.coarse_rep_ms,
                use_cuda_graph=ctx.use_cuda_graph,
                cold_l2=ctx.cold_l2,
                bench_fn=ctx.bench_fn,
            )
        except OutOfResources:
            _reject(state, cand, "oom")


def _select_finalists[ShapeT, CfgT](
    ctx: _TuneContext[ShapeT, CfgT],
    shape: ShapeT,
    ranked: Sequence[tuple[float, CfgT]],
    *,
    prod: CfgT | None,
    state: _ScreenState[CfgT],
    pool: PrecompilePool | None = None,
    seen_hashes: set[str] | None = None,
) -> tuple[list[CfgT], float]:
    """Select top-k finalists within ``coarse_margin``, checking spills lazily in rank order."""
    opts = ctx.opts
    check_spills = opts.require_zero_spill and ctx.harness.spills is not None
    spill_pre_s = 0.0

    def _accept(cand: CfgT) -> bool:
        nonlocal spill_pre_s
        if not check_spills:
            return True
        try:
            sp, dt = _eval_spills(ctx, shape, cand, pool=pool, seen_hashes=seen_hashes)
        except OutOfResources:
            _reject(state, cand, "oom")
            return False
        spill_pre_s += dt
        state.spills[cand] = sp
        if sp is not None and sp > 0:
            _reject(state, cand, "spill")
            return False
        return True

    selected: list[tuple[float, CfgT]] = []
    for ms, cand in ranked:
        if selected and (len(selected) >= opts.top_k or ms > selected[0][0] * opts.coarse_margin):
            break
        if _accept(cand):
            selected.append((ms, cand))
    finalists = [cand for _, cand in selected]
    if (
        prod is not None
        and state.coarse.get(prod) is not None
        and prod not in finalists
        and _accept(prod)
    ):
        finalists.append(prod)
    return finalists, spill_pre_s


@dataclass(slots=True)
class _TuneContext[ShapeT, CfgT]:
    defn: StageDefinition[ShapeT, CfgT]
    harness: StageHarness[ShapeT, CfgT]
    report_name: str
    spill_memo: dict[Hashable, int | None]
    opts: TournamentConfig
    bench_fn: Callable[[Callable[[], object], int, int], float] | None
    use_cuda_graph: bool = False
    cold_l2: bool = True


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


def _pick_winner[ShapeT, CfgT](
    ctx: _TuneContext[ShapeT, CfgT],
    shape: ShapeT,
    fine: Mapping[CfgT, float],
    *,
    prod: CfgT | None,
    state: _ScreenState[CfgT],
    pool: PrecompilePool | None,
    seen_hashes: set[str] | None,
) -> tuple[CfgT, float, float | None, float]:
    """Select the fastest valid finalist (preferring ``prod`` within ``stability_pct``)."""
    ordered = sorted(fine.items(), key=lambda item: item[1])
    prod_ms = fine.get(prod) if prod is not None else None
    if (
        prod is not None
        and prod_ms is not None
        and prod_ms <= ordered[0][1] * (1.0 + ctx.opts.stability_pct)
    ):
        ordered = [(prod, prod_ms), *(item for item in ordered if item[0] != prod)]

    spill_pre_s = 0.0
    for cand, ms in ordered:
        if ctx.harness.spills is not None and cand not in state.spills:
            try:
                sp, dt = _eval_spills(ctx, shape, cand, pool=pool, seen_hashes=seen_hashes)
            except OutOfResources:
                _reject(state, cand, "oom")
                if cand == prod:
                    prod_ms = None
                continue
            spill_pre_s += dt
            state.spills[cand] = sp
        return cand, ms, prod_ms, spill_pre_s
    raise RuntimeError(
        f"No valid candidate passed for {ctx.report_name} shape={shape} "
        f"(rejected={dict(state.rejected)})"
    )


def _tune_one_shape[ShapeT, CfgT](
    ctx: _TuneContext[ShapeT, CfgT],
    shape: ShapeT,
    prod: CfgT | None,
    ref_cfg: CfgT | None,
    cands: Sequence[CfgT],
    *,
    pool: PrecompilePool | None = None,
    seen_hashes: set[str] | None = None,
) -> tuple[ShapeResult[ShapeT, CfgT], float, float, float, float]:
    """Run prep, coarse screening, lazy rank-ordered spill checks, and fine scoring."""
    harness, opts = ctx.harness, ctx.opts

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
    _screen(ctx, runners, refs, cands, state)
    ranked = sorted(
        ((ms, c) for c, ms in state.coarse.items() if ms is not None),
        key=lambda x: x[0],
    )
    finalists, spill_pre_s = _select_finalists(
        ctx, shape, ranked, prod=prod, state=state, pool=pool, seen_hashes=seen_hashes
    )
    coarse_s = max(0.0, time.perf_counter() - t1 - spill_pre_s)

    t2 = time.perf_counter()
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
    best_cfg, best_ms, prod_ms, win_pre_s = _pick_winner(
        ctx, shape, fine, prod=prod, state=state, pool=pool, seen_hashes=seen_hashes
    )
    spill_pre_s += win_pre_s
    fine_s = max(0.0, time.perf_counter() - t2 - win_pre_s)

    calibration, cal_s = _calibrate_winner(ctx, shape, best_cfg)
    fine_s += cal_s

    prod_rejected: str | None = None
    if prod is not None and prod_ms is None:
        prod_reason = state.reasons.get(prod)
        if prod_reason == "spill":
            prod_spills = state.spills.get(prod)
            prod_rejected = f"spill({prod_spills}B>0B)" if prod_spills is not None else "spill"
        elif prod_reason is not None:
            prod_rejected = prod_reason

    result = ShapeResult(
        shape=shape,
        winner=best_cfg,
        winner_ms=best_ms,
        winner_spills=state.spills.get(best_cfg),
        prod_cfg=prod,
        prod_ms=prod_ms,
        evaluated=len(state.coarse),
        rejected=MappingProxyType(dict(state.rejected)) if state.rejected else _EMPTY_COUNTS,
        prod_rejected=prod_rejected,
        calibration=calibration,
    )
    return result, prep_s, coarse_s, fine_s, spill_pre_s


def _resolve_shape_plan[ShapeT, CfgT](
    defn: StageDefinition[ShapeT, CfgT],
    target: AcceleratorTarget,
    arch_tuning: object,
    shape: ShapeT,
    validator: CandidateValidator[ShapeT, CfgT],
    report_name: str,
) -> tuple[CfgT | None, CfgT | None, list[CfgT]]:
    cands, _ = expand_candidates(defn, target, shape, validator=validator)
    if not cands:
        raise RuntimeError(
            f"Search space produced 0 legal candidates for {report_name} shape={shape}"
        )
    raw_prod = defn.prod_cfg(arch_tuning, shape) if defn.prod_cfg is not None else None
    if isinstance(raw_prod, ParityBaseline):
        prod: CfgT | None = None
        ref_cfg: CfgT | None = raw_prod.cfg
    else:
        prod = raw_prod
        ref_cfg = raw_prod
    if prod is not None and prod not in cands:
        cands.append(prod)
    return prod, ref_cfg, cands


def _tune_adaptive_threshold(
    defn: StageDefinition[Any, Any],
    target: AcceleratorTarget,
    arch_tuning: object,
    validator: CandidateValidator[Any, Any],
    ctx: _TuneContext[Any, Any],
) -> StageReport[Any, Any]:
    """Run exponential bracketing + bounded bisection for an adaptive threshold stage."""
    ts = defn.threshold_search
    assert ts is not None
    prep_s = coarse_s = fine_s = 0.0
    probed: dict[int, ShapeResult[Any, Any]] = {}

    def _probe(pt: int) -> ShapeResult[Any, Any]:
        nonlocal prep_s, coarse_s, fine_s
        if pt in probed:
            return probed[pt]
        prod, ref_cfg, cands = _resolve_shape_plan(
            defn, target, arch_tuning, pt, validator, ctx.report_name
        )
        res, p_dt, c_dt, f_dt, _ = _tune_one_shape(ctx, pt, prod, ref_cfg, cands)
        prep_s += p_dt
        coarse_s += c_dt
        fine_s += f_dt
        probed[pt] = res
        return res

    upper = ts.upper_probe
    pt = ts.min_probe
    last_win: int | None = None
    first_loss: int | None = None
    consecutive_losses = 0
    while True:
        if _probe(pt).winner:
            last_win = pt
            first_loss = None
            consecutive_losses = 0
        elif last_win is None:
            break
        else:
            if first_loss is None:
                first_loss = pt
            consecutive_losses += 1
            if consecutive_losses >= 2:
                break
        if pt >= upper:
            break
        pt = min(upper, pt * 2)

    if last_win is not None and first_loss is not None:
        lo, hi = last_win, first_loss
        for _ in range(ts.bisect_steps):
            mid = (lo + hi) // 2
            if mid <= lo or mid >= hi:
                break
            if _probe(mid).winner:
                lo = mid
            else:
                hi = mid

    ordered = tuple(probed[k] for k in sorted(probed))
    return StageReport(ctx.report_name, ordered, prep_s, coarse_s, fine_s, precompile_s=0.0)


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
    arch_tuning: Any = tuning_mod.resolve_arch_tuning(target)
    report_name = f"{defn.stage_id} ({target.backend}:{target.architecture})"
    validator = make_candidate_validator(defn)
    effective_cuda_graph = (
        (target.is_nvidia_cuda or target.is_amd_hip)
        and bench_fn is None
        and (defn.use_cuda_graph if opts.cuda_graph is None else opts.cuda_graph)
    )
    ctx = _TuneContext(
        defn=defn,
        harness=harness,
        report_name=report_name,
        spill_memo={},
        opts=opts,
        bench_fn=bench_fn,
        use_cuda_graph=effective_cuda_graph,
        cold_l2=defn.cold_l2,
    )
    if defn.threshold_search is not None:
        return _tune_adaptive_threshold(defn, target, arch_tuning, validator, ctx)

    shape_plans: list[tuple[ShapeT, CfgT | None, CfgT | None, list[CfgT]]] = []
    for shape in defn.resolve_shapes(target):
        prod, ref_cfg, cands = _resolve_shape_plan(
            defn, target, arch_tuning, shape, validator, report_name
        )
        shape_plans.append((shape, prod, ref_cfg, cands))

    workers = default_compile_workers() if opts.compile_workers is None else opts.compile_workers
    use_precompile = bench_fn is None and workers > 1
    pool_ctx = (
        nullcontext(compile_pool if use_precompile else None)
        if compile_pool is not None
        else (PrecompilePool(max_workers=workers) if use_precompile else nullcontext(None))
    )

    results: list[ShapeResult[ShapeT, CfgT]] = []
    with pool_ctx as active_pool:
        shape_batches: Sequence[PrecompileBatch | None] = (None,) * len(shape_plans)
        seen_hashes: set[str] | None = None
        if active_pool is not None:
            # Capture one shape at a time so fixture prep kernels run live outside capture
            # and uncached per-shape GPU fixtures are released before the next shape, then
            # submit per-shape batches so GPU tuning overlaps with background CPU compiles.
            t_pre = time.perf_counter()
            seen_hashes = set()
            shape_jobs: list[list[CompileJob]] = []
            for shape, _prod, _ref_cfg, cands in shape_plans:
                runners = _normalize_runners(harness.runners(shape))
                shape_jobs.append(
                    active_pool.capture(
                        _iter_candidate_probes(runners, cands),
                        skip_errors=(OutOfResources,),
                        seen_hashes=seen_hashes,
                    )
                )
                del runners
            shape_batches = active_pool.submit_batches(shape_jobs)
            precompile_s += time.perf_counter() - t_pre

        try:
            for (shape, prod, ref_cfg, cands), batch in zip(
                shape_plans, shape_batches, strict=True
            ):
                if batch:
                    t_wait = time.perf_counter()
                    batch.wait()
                    precompile_s += time.perf_counter() - t_wait
                res, prep_dt, coarse_dt, fine_dt, spill_pre_dt = _tune_one_shape(
                    ctx, shape, prod, ref_cfg, cands, pool=active_pool, seen_hashes=seen_hashes
                )
                results.append(res)
                prep_s += prep_dt
                coarse_s += coarse_dt
                fine_s += fine_dt
                precompile_s += spill_pre_dt
        finally:
            for batch in reversed(shape_batches):
                if batch is not None:
                    batch.cancel()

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
    "ColdWeightRing",
    "ParityBaseline",
    "PrecompilePool",
    "ShapeResult",
    "StageDefinition",
    "StageHarness",
    "StageReport",
    "TournamentConfig",
    "WaveTileCalibration",
    "all_launched_spills",
    "apply_stage_patch",
    "bench_cudagraph_ms",
    "build_shaped_workload_harness",
    "build_workload_stage_harness",
    "compiled_spills",
    "compress_crossover_threshold",
    "compute_source_hash",
    "default_compile_workers",
    "default_int8_parity",
    "describe_stage_space",
    "discover_plugins",
    "ephemeral_triton_cache",
    "expand_candidates",
    "format_dataclass_literal",
    "format_report",
    "is_benchmarking",
    "is_capturing",
    "llc_eviction_bytes",
    "make_provenance",
    "match_stage_selectors",
    "register_stage",
    "report_to_dict",
    "resolve_prod_tuning",
    "resolve_tuning_arch",
    "run_cold_weight_ring",
    "run_stage",
    "select_stages",
    "source_hash_files",
    "stage_coverage_summary",
    "stage_provenance_status",
    "triton_spills",
    "tune_stage",
    "unaligned_spills",
    "validate_stage_patch",
    "validate_stage_space",
    "write_json_run",
    "write_stage_patch",
]
