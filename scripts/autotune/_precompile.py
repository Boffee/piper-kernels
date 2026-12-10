"""Pure-CPU multi-process Triton/Gluon pre-compilation for offline autotuning.

Captures unique uncached ``@triton.jit`` and ``@gluon.jit`` kernel compilations with zero
GPU kernel launches (via ``warmup=True``), deduplicates by Triton's exact disk cache hash,
and compiles missing binaries across spawned pure-CPU worker processes (zero CUDA/ROCm
contexts, zero GPU VRAM) so the main GPU benchmarking loop hits the disk cache immediately.
"""

from __future__ import annotations

import hashlib
import importlib
import multiprocessing
import os
import pickle
import sys
import time
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

import triton
from triton import knobs
from triton.compiler import ASTSource
from triton.compiler.compiler import get_cache_invalidating_env_vars, get_cache_key
from triton.experimental.gluon._runtime import GluonASTSource, GluonJITFunction
from triton.runtime.cache import get_cache_manager
from triton.runtime.errors import OutOfResources
from triton.runtime.jit import JITFunction

_CAPTURING: ContextVar[bool] = ContextVar("autotune_precompile_capturing", default=False)


def default_compile_workers() -> int:
    """Return sensible pure-CPU compiler worker count (half of logical CPUs, capped at 24)."""
    return min(24, max(1, (os.cpu_count() or 1) // 2))


def is_capturing() -> bool:
    """Return True while ``PrecompilePool.capture`` is dry-running probes with zero GPU launches."""
    return _CAPTURING.get()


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


@dataclass(frozen=True, slots=True)
class PrecompileStats:
    """Summary of one parallel pre-compilation batch."""

    captured: int = 0
    compiled: int = 0
    failed: int = 0
    elapsed_s: float = 0.0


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


def _resolve_jit(module_name: str, qualname: str) -> object:
    obj: object = importlib.import_module(module_name)
    for part in qualname.split("."):
        obj = getattr(obj, part)
    return obj


def _compile_one(job: CompileJob) -> tuple[str, bool, str | None]:
    """Compile one Triton/Gluon specialization into the shared disk cache (CPU-only)."""
    try:
        jit_fn: Any = _resolve_jit(job.module, job.qualname)
        ast_cls = GluonASTSource if job.is_gluon else ASTSource
        src = ast_cls(jit_fn, job.signature, job.constexprs, job.attrs)
        triton.compile(src, target=job.target, options=job.options)
        return job.cache_hash, True, None
    except Exception as exc:
        return job.cache_hash, False, f"{type(exc).__name__}: {exc}"


def _active_stage_hook() -> tuple[object, bool]:
    """Return ``(stage_hook, pickleable)`` for Triton's compiler-stage inspection hook."""
    runtime_knobs: Any = knobs.runtime
    hook = getattr(runtime_knobs, "add_stages_inspection_hook", None)
    if hook is None:
        return None, True
    try:
        pickle.dumps(hook)
        return hook, True
    except Exception:
        return hook, False


def _compute_disk_cache_hash(
    src: object,
    backend: object,
    options: object,
    env_vars: dict[str, str],
) -> tuple[str, bool]:
    """Return ``(cache_hash, already_cached_on_disk)`` matching ``triton.compile``."""
    src_any: Any = src
    backend_any: Any = backend
    options_any: Any = options
    extra_options = src_any.parse_options()
    parsed_opts = backend_any.parse_options(dict(options_any.__dict__, **extra_options))
    key = get_cache_key(src_any, backend_any, parsed_opts, env_vars=env_vars)
    runtime_knobs: Any = knobs.runtime
    hook = getattr(runtime_knobs, "add_stages_inspection_hook", None)
    if hook is not None:
        inspect_stages_key, _ = hook()
        key += inspect_stages_key
    cache_hash = hashlib.sha256(key.encode("utf-8")).hexdigest()
    if knobs.compilation.always_compile:
        return cache_hash, False
    fn_cache_manager = get_cache_manager(cache_hash)
    metadata_filename = f"{src_any.name[:150]}.json"
    metadata_group = fn_cache_manager.get_group(metadata_filename) or {}
    return cache_hash, metadata_group.get(metadata_filename) is not None


class PrecompilePool:
    """Lazy multi-process CPU Triton/Gluon compiler pool shared across stage sweeps."""

    def __init__(self, max_workers: int | None = None) -> None:
        self.max_workers = default_compile_workers() if max_workers is None else max_workers
        self._executor: ProcessPoolExecutor | None = None
        self._attempted: set[str] = set()

    def __enter__(self) -> PrecompilePool:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        """Shut down the worker process pool if it was lazily started."""
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None

    def capture(
        self,
        probes: Iterable[Callable[[], object]],
        *,
        skip_errors: tuple[type[BaseException], ...] = (OutOfResources,),
    ) -> list[CompileJob]:
        """Dry-run ``probes`` with zero GPU launches and return unique uncached ``CompileJob``s."""
        if self.max_workers <= 1:
            return []
        _, hook_pickleable = _active_stage_hook()
        if not hook_pickleable:
            return []

        env_vars = get_cache_invalidating_env_vars()
        seen_mem: set[tuple[int, object]] = set()
        jobs: dict[str, CompileJob] = {}
        attempted = self._attempted

        jit_cls: Any = JITFunction
        orig_run = jit_cls.run
        orig_do_compile = jit_cls._do_compile

        def _warmup_only_run(
            jit_self: object,
            *args: object,
            **kwargs: object,
        ) -> object:
            kwargs["warmup"] = True
            return orig_run(jit_self, *args, **kwargs)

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
            qualname = getattr(jit_any.fn, "__qualname__", "")
            module = getattr(jit_any.fn, "__module__", "")
            if not module or not qualname or "<locals>" in qualname:
                return None

            _, _, tgt, backend, _ = jit_any.device_caches[device]
            src = jit_any.ASTSource(jit_any, signature, constexprs, attrs)
            cache_hash, on_disk = _compute_disk_cache_hash(src, backend, options, env_vars)
            if on_disk or cache_hash in attempted or cache_hash in jobs:
                return None

            options_any: Any = options
            job = CompileJob(
                cache_hash=cache_hash,
                module=module,
                qualname=qualname,
                is_gluon=isinstance(jit_self, GluonJITFunction),
                signature=signature,
                constexprs=constexprs,
                attrs=attrs,
                target=tgt,
                options=dict(options_any.__dict__),
            )
            try:
                pickle.dumps(job)
            except Exception:
                return None
            jobs[cache_hash] = job
            return None

        token = _CAPTURING.set(True)
        jit_cls.run = _warmup_only_run
        jit_cls._do_compile = _capture_do_compile
        try:
            for probe in probes:
                try:
                    probe()
                except skip_errors:
                    continue
        finally:
            jit_cls.run = orig_run
            jit_cls._do_compile = orig_do_compile
            _CAPTURING.reset(token)

        return list(jobs.values())

    def compile_jobs(self, jobs: Sequence[CompileJob]) -> PrecompileStats:
        """Compile uncached ``jobs`` across spawned pure-CPU workers into Triton's disk cache."""
        pending = [job for job in jobs if job.cache_hash not in self._attempted]
        if not pending or self.max_workers <= 1:
            return PrecompileStats(captured=len(pending))
        if self._executor is None and len(pending) < 2:
            return PrecompileStats(captured=len(pending))

        stage_hook, hook_pickleable = _active_stage_hook()
        if not hook_pickleable:
            return PrecompileStats(captured=len(pending))

        for job in pending:
            self._attempted.add(job.cache_hash)

        t0 = time.perf_counter()
        if self._executor is None:
            cache_dir = str(knobs.cache.dir)
            extra_sys_path = tuple(p for p in sys.path if p)
            ctx = multiprocessing.get_context("spawn")
            self._executor = ProcessPoolExecutor(
                max_workers=self.max_workers,
                mp_context=ctx,
                initializer=_worker_init,
                initargs=(cache_dir, extra_sys_path, stage_hook),
            )

        compiled = 0
        failed = 0
        futures = [self._executor.submit(_compile_one, job) for job in pending]
        for fut in as_completed(futures):
            _, ok, _ = fut.result()
            if ok:
                compiled += 1
            else:
                failed += 1
        return PrecompileStats(
            captured=len(pending),
            compiled=compiled,
            failed=failed,
            elapsed_s=time.perf_counter() - t0,
        )


__all__ = [
    "CompileJob",
    "PrecompilePool",
    "PrecompileStats",
    "default_compile_workers",
    "is_capturing",
]
