"""Pure-CPU multi-process Triton/Gluon pre-compilation for offline autotuning.

Dry-runs candidate probes with ``warmup=True`` (zero GPU kernel launches), deduplicates by
Triton's exact disk-cache hash across all shapes in one pass, and compiles missing binaries
across spawned pure-CPU workers (zero CUDA/ROCm contexts, zero GPU VRAM).
"""

from __future__ import annotations

import hashlib
import importlib
import multiprocessing
import os
import pickle
import shutil
import sys
import tempfile
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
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
_MIN_SHM_FREE_BYTES = 4 * 1024**3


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
def ephemeral_triton_cache(*, store_binary_only: bool = False) -> Iterator[Path]:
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


def _compile_one(job: CompileJob) -> bool:
    """Compile one Triton/Gluon specialization into the shared disk cache (CPU-only)."""
    try:
        jit_fn: Any = importlib.import_module(job.module)
        for part in job.qualname.split("."):
            jit_fn = getattr(jit_fn, part)
        ast_cls = GluonASTSource if job.is_gluon else ASTSource
        src = ast_cls(jit_fn, job.signature, job.constexprs, job.attrs)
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
    options_any: Any = options
    parsed_opts = backend_any.parse_options(dict(options_any.__dict__, **src_any.parse_options()))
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

    def _capture(
        self,
        probes: Iterable[Callable[[], object]],
        skip_errors: tuple[type[BaseException], ...],
    ) -> list[CompileJob]:
        env_vars = get_cache_invalidating_env_vars()
        seen_mem: set[tuple[int, object]] = set()
        jobs: dict[str, CompileJob] = {}
        attempted = self._attempted

        jit_cls: Any = JITFunction
        orig_run = jit_cls.run
        orig_do_compile = jit_cls._do_compile

        def _warmup_only_run(jit_self: object, *args: object, **kwargs: object) -> object:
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
            module = getattr(jit_any.fn, "__module__", "")
            qualname = getattr(jit_any.fn, "__qualname__", "")
            if not module or not qualname or "<locals>" in qualname:
                return None

            _, _, tgt, backend, _ = jit_any.device_caches[device]
            src = jit_any.ASTSource(jit_any, signature, constexprs, attrs)
            cache_hash, on_disk = _disk_cache_hash(src, backend, options, env_vars)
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

    def precompile(
        self,
        probes: Iterable[Callable[[], object]],
        *,
        skip_errors: tuple[type[BaseException], ...] = (OutOfResources,),
    ) -> int:
        """Capture and compile unique uncached kernels for ``probes``; return count compiled."""
        if self.max_workers <= 1:
            return 0
        stage_hook, hook_ok = _pickleable_stage_hook()
        if not hook_ok:
            return 0
        jobs = self._capture(probes, skip_errors)
        if not jobs or (self._executor is None and len(jobs) < 2):
            return 0

        self._attempted.update(job.cache_hash for job in jobs)
        if self._executor is None:
            self._executor = ProcessPoolExecutor(
                max_workers=self.max_workers,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=_worker_init,
                initargs=(str(knobs.cache.dir), tuple(p for p in sys.path if p), stage_hook),
            )
        futures = [self._executor.submit(_compile_one, job) for job in jobs]
        return sum(1 for fut in as_completed(futures) if fut.result())


__all__ = [
    "CompileJob",
    "PrecompilePool",
    "default_compile_workers",
    "ephemeral_triton_cache",
    "is_capturing",
]
