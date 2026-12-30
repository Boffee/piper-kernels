"""Pure-CPU multi-process Triton/Gluon pre-compilation for offline autotuning.

Dry-runs candidate probes with ``warmup=True`` (zero GPU kernel launches), deduplicates by
Triton's exact disk-cache hash across all shapes in one pass, and compiles missing binaries
across spawned pure-CPU workers (zero CUDA/ROCm contexts, zero GPU VRAM).
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import importlib
import io
import json
import multiprocessing
import os
import pickle
import re
import shutil
import sys
import tempfile
import uuid
from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
from concurrent.futures import Future, as_completed
from contextlib import contextmanager, redirect_stdout, suppress
from contextvars import ContextVar
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import triton
from triton import knobs
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.compiler.compiler import get_cache_invalidating_env_vars, get_cache_key, make_backend
from triton.experimental.gluon._runtime import GluonASTSource, GluonJITFunction
from triton.runtime.cache import get_cache_manager
from triton.runtime.errors import OutOfResources
from triton.runtime.jit import JITFunction

_CAPTURING: ContextVar[bool] = ContextVar("autotune_precompile_capturing", default=False)
_MIN_SHM_FREE_BYTES = 4 * 1024**3
_PTXAS_SPILL_SIDECAR = "ptxas_spill_stores.json"
_PTXAS_SPILL_PATTERN = re.compile(r"(\d+) bytes spill stores")
_IR_NUM_WARPS_PATTERN = re.compile(r'"ttg\.num-warps"\s*=\s*(\d+)')


def _pick_tmp_cache_root() -> Path | None:
    """Prefer Linux tmpfs (/dev/shm) when writable with >=4 GiB free; else default tempdir."""
    shm = Path("/dev/shm")
    if shm.is_dir() and os.access(shm, os.W_OK | os.X_OK):
        try:
            if shutil.disk_usage(shm).free >= _MIN_SHM_FREE_BYTES:
                return shm
        except OSError:
            return None
    return None


@contextmanager
def ephemeral_triton_cache(*, store_binary_only: bool = False) -> Generator[Path]:
    """Point Triton's disk cache at an auto-cleaned tmpfs/tempdir for throwaway tuning runs."""
    with (
        tempfile.TemporaryDirectory(
            prefix="piper_autotune_triton_", dir=_pick_tmp_cache_root()
        ) as tmp,
        knobs.cache.scope(),
        knobs.compilation.scope(),
    ):
        knobs.cache.dir = tmp
        if store_binary_only and "TRITON_STORE_BINARY_ONLY" not in os.environ:
            knobs.compilation.store_binary_only = True
        yield Path(tmp)


def default_compile_workers() -> int:
    """Return sensible pure-CPU compiler worker count (half of logical CPUs, capped at 24)."""
    return min(24, max(1, (os.cpu_count() or 1) // 2))


def is_capturing() -> bool:
    """Return True while ``PrecompilePool`` is dry-running probes with zero GPU launches."""
    return _CAPTURING.get()


@dataclass(frozen=True, slots=True)
class CapturedKernelAST:
    """Live Triton/Gluon kernel specialization captured with zero GPU launches."""

    kernel: Any
    signature: dict[str, Any]
    constexprs: dict[Any, Any]
    attrs: dict[Any, Any]
    target: GPUTarget
    options: dict[str, Any]


def capture_kernel_asts(
    run_fn: Callable[[], object],
    *,
    kernels: Sequence[object] | None = None,
) -> list[CapturedKernelAST]:
    """Dry-run ``run_fn`` with zero GPU launches and capture live Triton/Gluon AST specs."""
    wanted = None if kernels is None else {id(k) for k in kernels}
    captured: list[CapturedKernelAST] = []
    jit_cls: Any = JITFunction
    orig_run = jit_cls.run

    def _record_run(
        jit_self: object,
        *args: object,
        grid: object,
        warmup: bool,
        **kwargs: object,
    ) -> None:
        del grid, warmup
        if wanted is not None and id(jit_self) not in wanted:
            return None
        jit_any: Any = jit_self
        kwargs["debug"] = kwargs.get("debug", jit_any.debug) or knobs.runtime.debug
        kwargs["instrumentation_mode"] = knobs.compilation.instrumentation_mode
        kwargs["fpsan_homomorphic_casts"] = knobs.compilation.fpsan_homomorphic_casts
        active_driver: Any = triton.runtime.driver.active
        device = active_driver.get_current_device()
        _, _, target, backend, binder = jit_any.device_caches[device]
        bound_args, specialization, options = binder(*args, **kwargs)
        options, signature, constexprs, attrs = jit_any._pack_args(
            backend, kwargs, bound_args, specialization, options
        )
        captured.append(
            CapturedKernelAST(
                kernel=jit_any,
                signature=dict(signature),
                constexprs=dict(constexprs),
                attrs=dict(attrs),
                target=target,
                options=dict(options.__dict__),
            )
        )
        return None

    jit_cls.run = _record_run
    try:
        run_fn()
    finally:
        jit_cls.run = orig_run
    return captured


@dataclass(frozen=True, slots=True)
class CompileJob:
    """Pickleable specification of one uncached Triton/Gluon kernel specialization."""

    cache_hash: str
    module: str
    qualname: str
    is_gluon: bool
    signature: Any
    constexprs: Any
    attrs: Any
    target: Any
    options: dict[str, Any]


def _worker_init(cache_dir: str, extra_sys_path: tuple[str, ...], stage_hook: object) -> None:
    """Configure spawned pure-CPU worker's sys.path, Triton cache dir, and stage hooks."""
    for entry in reversed(extra_sys_path):
        if entry and entry not in sys.path:
            sys.path.insert(0, entry)
    os.environ["TRITON_CACHE_DIR"] = cache_dir
    knobs.cache.dir = cache_dir
    runtime_knobs: Any = knobs.runtime
    if stage_hook is not None and hasattr(runtime_knobs, "add_stages_inspection_hook"):
        runtime_knobs.add_stages_inspection_hook = stage_hook


def _sidecar_path(kernel_hash: str) -> Path | None:
    cache_dir = knobs.cache.dir
    return Path(cache_dir) / kernel_hash / _PTXAS_SPILL_SIDECAR if cache_dir else None


def read_cuda_spill_stores(kernel_hash: str) -> int | None:
    """Read cached ``ptxas -v`` spill-store bytes from the Triton cache sidecar if present."""
    path = _sidecar_path(kernel_hash)
    if path is None:
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except OSError, ValueError:
        return None
    if not isinstance(payload, dict) or payload.get("triton_version") != triton.__version__:
        return None
    val = payload.get("spill_store_bytes")
    return val if (isinstance(val, int) and not isinstance(val, bool) and val >= 0) else None


def _write_cuda_spill_stores(kernel_hash: str, spill_bytes: int) -> None:
    path = _sidecar_path(kernel_hash)
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex}"
    try:
        tmp_path.write_text(
            json.dumps({"triton_version": triton.__version__, "spill_store_bytes": spill_bytes}),
            encoding="utf-8",
        )
        tmp_path.replace(path)
    except OSError:
        with suppress(OSError):
            tmp_path.unlink(missing_ok=True)


def _parse_ptxas_spill_stores(ptxas_log: str) -> int | None:
    matches = _PTXAS_SPILL_PATTERN.findall(ptxas_log)
    return max(int(m) for m in matches) if matches else None


def _compile_cuda_with_spill_sidecar(
    src: object,
    target: object,
    options: dict[str, Any],
    *,
    force: bool = False,
) -> int | None:
    """Compile one CUDA Triton/Gluon source, ensuring its ``ptxas_spill_stores.json`` sidecar."""
    src_any: Any = src
    target_any: Any = target
    log = io.StringIO()
    with knobs.compilation.scope(), knobs.nvidia.scope(), redirect_stdout(log):
        if force:
            knobs.compilation.always_compile = True
        knobs.nvidia.dump_ptxas_log = True
        compiled = triton.compile(src_any, target=target_any, options=options)
    spills = _parse_ptxas_spill_stores(log.getvalue())
    if spills is None and not force:
        cached = read_cuda_spill_stores(compiled.hash)
        if cached is not None:
            return cached
        return _compile_cuda_with_spill_sidecar(src_any, target_any, options, force=True)
    if spills is not None:
        _write_cuda_spill_stores(compiled.hash, spills)
        return spills
    if force:
        name = getattr(compiled, "name", getattr(src_any, "name", "<unknown>"))
        raise RuntimeError(
            f"Failed to parse ptxas spill-store bytes for CUDA kernel {name!r} "
            f"(ptxas log length={len(log.getvalue())})"
        )
    return None


def cuda_spill_stores(compiled: object) -> int | None:
    """Return real NVIDIA ``ptxas -v`` spill-store bytes for a CUDA ``CompiledKernel``."""
    meta: Any = getattr(compiled, "metadata", None)
    target = getattr(meta, "target", None)
    if getattr(target, "backend", None) != "cuda":
        return None
    kernel_hash = getattr(compiled, "hash", None)
    if isinstance(kernel_hash, str):
        cached = read_cuda_spill_stores(kernel_hash)
        if cached is not None:
            return cached
    src = getattr(compiled, "src", None)
    if src is None or not isinstance(target, GPUTarget):
        return None
    meta_dict = meta._asdict()
    default_opts: Any = make_backend(target).parse_options({})
    valid_opt_names = {f.name for f in fields(default_opts)}
    opts = {
        k: tuple(meta_dict[k]) if isinstance(meta_dict[k], list) else meta_dict[k]
        for k in valid_opt_names
        if k in meta_dict
    }
    # Warp-specialized Gluon kernels expand metadata.num_warps to consumer + producer warps after
    # lowering; recover the pre-WS input num_warps from glir/ttgir so recompilation stays valid.
    asm = getattr(compiled, "asm", None)
    if isinstance(asm, Mapping):
        for ir_key in ("glir", "ttgir"):
            ir_text = asm.get(ir_key)
            if isinstance(ir_text, str):
                match = _IR_NUM_WARPS_PATTERN.search(ir_text)
                if match is not None:
                    opts["num_warps"] = int(match.group(1))
                    break
    return _compile_cuda_with_spill_sidecar(src, target, opts, force=True)


def _compile_one(job: CompileJob) -> bool:
    """Compile one Triton/Gluon specialization into the shared disk cache (CPU-only)."""
    try:
        jit_fn: Any = importlib.import_module(job.module)
        for part in job.qualname.split("."):
            jit_fn = getattr(jit_fn, part)
        ast_cls = GluonASTSource if job.is_gluon else ASTSource
        src = ast_cls(jit_fn, job.signature, job.constexprs, job.attrs)
        if getattr(job.target, "backend", None) == "cuda":
            _compile_cuda_with_spill_sidecar(src, job.target, job.options)
        else:
            triton.compile(src, target=job.target, options=job.options)
        return True
    except Exception:
        return False


def _pickleable_stage_hook() -> tuple[object, bool]:
    """Return ``(stage_hook, ok)`` for Triton's compiler-stage inspection hook."""
    hook = getattr(knobs.runtime, "add_stages_inspection_hook", None)
    if hook is None:
        return None, True
    try:
        pickle.dumps(hook)
        return hook, True
    except Exception:
        return None, False


def _disk_cache_hash(
    src: object,
    backend: object,
    options: object,
    env_vars: dict[str, str],
) -> tuple[str, bool]:
    """Return ``(cache_hash, already_on_disk)`` matching ``triton.compile``."""
    src_any: Any = src
    backend_any: Any = backend
    raw_opts = (
        dict(options) if isinstance(options, Mapping) else dict(getattr(options, "__dict__", {}))
    )
    parsed_opts = backend_any.parse_options({**raw_opts, **src_any.parse_options()})
    key = get_cache_key(src_any, backend_any, parsed_opts, env_vars=env_vars)
    hook = getattr(knobs.runtime, "add_stages_inspection_hook", None)
    if hook is not None:
        key += hook()[0]
    cache_hash = hashlib.sha256(key.encode("utf-8")).hexdigest()
    if knobs.compilation.always_compile:
        return cache_hash, False
    metadata_filename = f"{src_any.name[:150]}.json"
    metadata_group = get_cache_manager(cache_hash).get_group(metadata_filename) or {}
    return cache_hash, metadata_group.get(metadata_filename) is not None


def _build_compile_job(
    src: object,
    tgt: object,
    backend: object,
    options: object,
    *,
    env_vars: dict[str, str],
    skip_hashes: set[str],
) -> CompileJob | None:
    """Build a pickleable ``CompileJob`` for an uncached Triton/Gluon ``ASTSource``."""
    src_any: Any = src
    jit_fn = src_any.fn
    module = getattr(jit_fn.fn, "__module__", "")
    qualname = getattr(jit_fn.fn, "__qualname__", "")
    if not module or not qualname or "<locals>" in qualname:
        return None
    cache_hash, on_disk = _disk_cache_hash(src, backend, options, env_vars)
    cached = on_disk and (
        getattr(tgt, "backend", None) != "cuda" or read_cuda_spill_stores(cache_hash) is not None
    )
    if cached or cache_hash in skip_hashes:
        return None
    raw_opts = (
        dict(options) if isinstance(options, Mapping) else dict(getattr(options, "__dict__", {}))
    )
    job = CompileJob(
        cache_hash=cache_hash,
        module=module,
        qualname=qualname,
        is_gluon=isinstance(jit_fn, GluonJITFunction),
        signature=dict(src_any.signature),
        constexprs=dict(src_any.constants),
        attrs=dict(src_any.attrs),
        target=tgt,
        options=raw_opts,
    )
    try:
        pickle.dumps(job)
    except Exception:
        return None
    return job


def _job_sort_key(job: CompileJob) -> tuple[int, int, int]:
    """Order heavier kernels first (warps, constexpr tile magnitude, stages) to cut tail lag."""
    raw_warps = job.options.get("num_warps", 4)
    num_warps = raw_warps if isinstance(raw_warps, int) and not isinstance(raw_warps, bool) else 4
    raw_stages = job.options.get("num_stages", 1)
    num_stages = (
        raw_stages if isinstance(raw_stages, int) and not isinstance(raw_stages, bool) else 1
    )
    const_sum = (
        sum(
            v
            for v in job.constexprs.values()
            if isinstance(v, int) and not isinstance(v, bool) and v > 0
        )
        if isinstance(job.constexprs, Mapping)
        else 0
    )
    return (-num_warps, -const_sum, -num_stages)


@dataclass(slots=True)
class PrecompileBatch:
    """Handle to one submitted group of pure-CPU precompile jobs."""

    _items: tuple[tuple[str, Future[bool]], ...]
    _attempted: set[str]

    def __bool__(self) -> bool:
        return bool(self._items)

    def wait(self) -> int:
        """Wait for every job in this batch and return the count that succeeded."""
        if not self._items:
            return 0
        ok = sum(1 for fut in as_completed(fut for _, fut in self._items) if fut.result())
        self._attempted.update(h for h, _ in self._items)
        self._items = ()
        return ok

    def cancel(self) -> None:
        """Cancel unstarted jobs and drain any already-running jobs cleanly."""
        if not self._items:
            return
        in_flight = [(h, fut) for h, fut in self._items if not fut.cancel()]
        for h, fut in in_flight:
            with suppress(Exception):
                fut.result()
                self._attempted.add(h)
        self._items = ()


class PrecompilePool:
    """Lazy multi-process CPU Triton/Gluon compiler pool shared across stage sweeps."""

    def __init__(self, max_workers: int | None = None) -> None:
        self.max_workers = default_compile_workers() if max_workers is None else max_workers
        self._executor: concurrent.futures.ProcessPoolExecutor | None = None
        self._attempted: set[str] = set()

    def __enter__(self) -> PrecompilePool:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        """Shut down the worker process pool if it was lazily started."""
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=True)
            self._executor = None

    def _capture(
        self,
        probes: Iterable[Callable[[], object]],
        skip_errors: tuple[type[BaseException], ...],
        *,
        seen_hashes: set[str] | None = None,
    ) -> list[CompileJob]:
        env_vars = get_cache_invalidating_env_vars()
        seen_mem: set[tuple[int, object]] = set()
        jobs: dict[str, CompileJob] = {}
        skip_hashes = (
            set(self._attempted) if seen_hashes is None else (self._attempted | seen_hashes)
        )

        jit_cls: Any = JITFunction
        triton_mod: Any = triton
        orig_run = jit_cls.run
        orig_do_compile = jit_cls._do_compile
        orig_compile = triton_mod.compile

        def _warmup_only_run(jit_self: object, *args: object, **kwargs: object) -> object:
            kwargs["warmup"] = True
            return orig_run(jit_self, *args, **kwargs)

        def _enqueue(src: object, tgt: object, backend: object, options: object) -> None:
            job = _build_compile_job(
                src, tgt, backend, options, env_vars=env_vars, skip_hashes=skip_hashes
            )
            if job is not None:
                skip_hashes.add(job.cache_hash)
                jobs[job.cache_hash] = job

        def _capture_do_compile(
            jit_self: object,
            key: object,
            signature: object,
            device: object,
            constexprs: object,
            options: object,
            attrs: object,
            _warmup: bool,
        ) -> None:
            mem_key = (id(jit_self), key)
            if mem_key in seen_mem:
                return None
            seen_mem.add(mem_key)
            jit_any: Any = jit_self
            _, _, tgt, backend, _ = jit_any.device_caches[device]
            src = jit_any.ASTSource(jit_any, signature, constexprs, attrs)
            _enqueue(src, tgt, backend, options)
            return None

        def _capture_triton_compile(
            src: object,
            target: object = None,
            options: object = None,
            *args: object,
            **kwargs: object,
        ) -> object:
            if not isinstance(src, (ASTSource, GluonASTSource)) or not isinstance(
                target, GPUTarget
            ):
                return orig_compile(src, target, options, *args, **kwargs)
            _enqueue(src, target, make_backend(target), options or {})
            return None

        token = _CAPTURING.set(True)
        jit_cls.run = _warmup_only_run
        jit_cls._do_compile = _capture_do_compile
        triton_mod.compile = _capture_triton_compile
        try:
            for probe in probes:
                try:
                    probe()
                except skip_errors:
                    continue
        finally:
            jit_cls.run = orig_run
            jit_cls._do_compile = orig_do_compile
            triton_mod.compile = orig_compile
            _CAPTURING.reset(token)

        return list(jobs.values())

    def capture(
        self,
        probes: Iterable[Callable[[], object]],
        *,
        skip_errors: tuple[type[BaseException], ...] = (OutOfResources,),
        seen_hashes: set[str] | None = None,
    ) -> list[CompileJob]:
        """Dry-run ``probes`` with zero GPU launches and return unique uncached ``CompileJob``s."""
        if self.max_workers <= 1 or not _pickleable_stage_hook()[1]:
            return []
        jobs = self._capture(probes, skip_errors, seen_hashes=seen_hashes)
        if seen_hashes is not None:
            seen_hashes.update(job.cache_hash for job in jobs)
        return jobs

    def submit_batches(self, batches: Sequence[Sequence[CompileJob]]) -> list[PrecompileBatch]:
        """Submit per-shape job batches (heaviest-first per batch) without blocking.

        Returns one :class:`PrecompileBatch` per input batch so callers can wait on shape ``i``
        and immediately start GPU benchmarking while shapes ``i+1..`` keep compiling on CPU.
        """
        total_jobs = sum(len(b) for b in batches)
        if self.max_workers <= 1 or total_jobs == 0 or (self._executor is None and total_jobs < 2):
            return [PrecompileBatch((), self._attempted) for _ in batches]
        stage_hook, hook_ok = _pickleable_stage_hook()
        if not hook_ok:
            return [PrecompileBatch((), self._attempted) for _ in batches]

        if self._executor is None:
            self._executor = concurrent.futures.ProcessPoolExecutor(
                max_workers=self.max_workers,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=_worker_init,
                initargs=(str(knobs.cache.dir), tuple(p for p in sys.path if p), stage_hook),
            )
        executor = self._executor
        return [
            PrecompileBatch(
                tuple(
                    (job.cache_hash, executor.submit(_compile_one, job))
                    for job in sorted(batch, key=_job_sort_key)
                ),
                self._attempted,
            )
            for batch in batches
        ]

    def compile(self, jobs: Sequence[CompileJob]) -> int:
        """Compile previously captured ``jobs`` across spawned pure-CPU workers."""
        batch = self.submit_batches((jobs,))[0]
        try:
            return batch.wait()
        finally:
            batch.cancel()

    def precompile(
        self,
        probes: Iterable[Callable[[], object]],
        *,
        skip_errors: tuple[type[BaseException], ...] = (OutOfResources,),
    ) -> int:
        """Capture and compile unique uncached kernels for ``probes``; return count compiled."""
        return self.compile(self.capture(probes, skip_errors=skip_errors))


__all__ = [
    "CapturedKernelAST",
    "CompileJob",
    "PrecompileBatch",
    "PrecompilePool",
    "capture_kernel_asts",
    "cuda_spill_stores",
    "default_compile_workers",
    "ephemeral_triton_cache",
    "is_capturing",
    "read_cuda_spill_stores",
]
