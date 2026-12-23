"""Device ownership for host-side accelerator probing and kernel execution.

Capabilities belong to the requested device. Each host launcher establishes
that device for Triton, which reads its device and stream from runtime state.
The framework context restores the caller's device, including on exceptions;
it leaves each device's current stream unchanged.
"""

import os
import re
import threading
from contextlib import AbstractContextManager, nullcontext
from contextvars import ContextVar, Token
from typing import Any, Self

import torch
import triton
import triton.runtime
from torch._guards import detect_fake_mode  # noqa: TID251 - L0 leaf cannot import _validation

from piper_kernels._triton.targets import (
    AcceleratorTarget,
    device_multiprocessor_count,
    device_sm_count,
)

_LOAD_LOCKS_GUARD = threading.Lock()
_DEVICE_LOAD_LOCKS: dict[int, threading.Lock] = {}
_LOADED_KERNELS: set[tuple[object, ...]] = set()

_LAST_CTA_RING_SLOTS = 4
_LAST_CTA_DEFAULT_CAPACITY = 16384
# Default stream (0) + PyTorch's 32 per-device pooled normal-priority streams.
_LAST_CTA_MAX_POOLED_STREAMS_PER_DEVICE = 33


def _device_load_lock(device_index: int) -> threading.Lock:
    lock = _DEVICE_LOAD_LOCKS.get(device_index)
    if lock is not None:
        return lock
    with _LOAD_LOCKS_GUARD:
        return _DEVICE_LOAD_LOCKS.setdefault(device_index, threading.Lock())


def cdiv(numerator: int, denominator: int) -> int:
    """Return ceiling integer division ``ceil(numerator / denominator)``."""
    return (numerator + denominator - 1) // denominator


def parse_triton_version(version: str) -> tuple[int, int]:
    """Parse ``(major, minor)`` from a Triton version string (e.g. ``'3.9.0+git'``)."""
    parts = [int(part) for part in re.findall(r"\d+", version)[:2]]
    if not parts:
        return (0, 0)
    if len(parts) == 1:
        return (parts[0], 0)
    return (parts[0], parts[1])


def triton_version() -> tuple[int, int]:
    """Return the installed Triton ``(major, minor)`` version tuple."""
    return parse_triton_version(triton.__version__)


def device_context(device: torch.device) -> AbstractContextManager[object]:
    """Use the framework's device guard without naming a vendor."""
    if device.type in ("cpu", "meta"):
        return nullcontext()
    device_module = torch.get_device_module(device)
    guard = getattr(device_module, "device", None)
    if guard is None:
        raise RuntimeError(f"No device context is available for {device.type}")
    return guard(device)


def supports_device(device: torch.device) -> bool:
    """Probe whether ``device`` is a supported canonical GPU with an active Triton driver."""
    if device.type in ("cpu", "meta"):
        return False
    try:
        active = triton.runtime.driver.active
        if getattr(active.get_active_torch_device(), "type", None) != device.type:
            return False
        with device_context(device):
            active_device = active.get_active_torch_device()
            if device.index is not None and getattr(active_device, "index", None) != device.index:
                return False
            return AcceleratorTarget.from_compiler_target(active.get_current_target()).is_supported
    except RuntimeError, AttributeError, TypeError:
        # Only probing can fail closed. Never catch/retry a kernel failure after
        # an in-place operation may already have mutated its output.
        return False


def launch_serialized_kernel(
    kernel: Any,  # noqa: ANN401
    *,
    device: torch.device,
    grid: tuple[int, ...],
    args: tuple[object, ...],
    constexprs: dict[str, object],
    num_warps: int,
    warmup_only: bool = False,
) -> None:
    """Compile/load once per device under a lock, then launch on ``device``.

    NVIDIA's ``cuModuleLoadData`` synchronizes the entire CUDA context across streams,
    and Triton's ``JITFunction.run`` does not lock cold compile/module-load calls.
    Serializing cold ``warmup`` + handle initialization per device guarantees that
    concurrent same-device streams never load a module while a peer kernel is already
    spinning in ``tl.atomic_poll``.
    """
    ptr_dtypes = tuple(
        arg.dtype if isinstance(arg, torch.Tensor) else arg
        for arg in args
        if isinstance(arg, (torch.Tensor, torch.dtype))
    )
    with device_context(device):
        dev_idx = torch.cuda.current_device() if device.index is None else int(device.index)
        key = (
            os.getpid(),
            dev_idx,
            id(kernel),
            ptr_dtypes,
            tuple(sorted(constexprs.items())),
            num_warps,
        )
        if key not in _LOADED_KERNELS:
            with _device_load_lock(dev_idx):
                if key not in _LOADED_KERNELS:
                    compiled = kernel.warmup(*args, grid=grid, num_warps=num_warps, **constexprs)
                    if compiled is not None:
                        _ = compiled.run  # Force _init_handles() -> load_binary without launching.
                        _LOADED_KERNELS.add(key)
        if not warmup_only:
            kernel[grid](*args, num_warps=num_warps, **constexprs)


def _stream_handle_id(stream_obj: object) -> int | None:
    raw = getattr(stream_obj, "cuda_stream", getattr(stream_obj, "stream_id", None))
    return None if raw is None else int(raw)


def _resolve_concrete_device(device: torch.device) -> tuple[torch.device, object | None]:
    if device.type in ("cpu", "meta"):
        return device, None
    device_module = torch.get_device_module(device)
    current_device_fn = getattr(device_module, "current_device", None)
    if current_device_fn is None:
        return device, None
    with device_context(device):
        dev_idx = int(current_device_fn()) if device.index is None else int(device.index)
    return torch.device(device.type, dev_idx), device_module


class GraphWorkspace:
    """Reusable pre-zeroed scratch lane for serialized CUDA/HIP Graph capture and replay.

    Allocate once outside graph capture (parallel to
    ``torch.cuda.graphs.graph_pool_handle``) and enter as a context manager around
    capture::

        workspace = piper_kernels.ops.GraphWorkspace(device)
        with workspace, torch.cuda.graph(graph, pool=graph_pool):
            ...

    While bound, matching-device operators draw self-resetting arrival counters from this
    workspace's 4-slot ping-pong ring instead of recording in-graph ``torch.zeros`` memsets.
    Graphs captured against the same workspace must execute sequentially (never concurrently
    on different streams), at most 4 launches on the lane may overlap simultaneously (call
    ``gdc_wait()`` before ``arrive_last_cta()`` when using PDL), and the workspace must stay
    alive for as long as any graph captured with it may be replayed.
    """

    __slots__ = ("_counter_capacity", "_cursor", "_device", "_lock", "_slab")

    def __init__(
        self,
        device: torch.device | str,
        *,
        counter_capacity: int = _LAST_CTA_DEFAULT_CAPACITY,
    ) -> None:
        if isinstance(counter_capacity, bool) or not isinstance(counter_capacity, int):
            raise TypeError(
                f"counter_capacity must be an integer, got {type(counter_capacity).__name__}"
            )
        if counter_capacity < 1:
            raise ValueError(f"counter_capacity must be >= 1, got {counter_capacity}")
        raw_device = torch.device(device)
        if not supports_device(raw_device):
            raise ValueError(f"GraphWorkspace requires a supported GPU device, got {raw_device}")
        concrete_device, device_module = _resolve_concrete_device(raw_device)
        capturing_fn = (
            None
            if device_module is None
            else getattr(device_module, "is_current_stream_capturing", None)
        )
        with device_context(concrete_device):
            if capturing_fn is not None and bool(capturing_fn()):
                raise RuntimeError("GraphWorkspace must be created outside CUDA/HIP Graph capture")
            with torch.inference_mode(False), torch.no_grad():
                self._slab = torch.zeros(
                    (_LAST_CTA_RING_SLOTS, counter_capacity),
                    dtype=torch.int32,
                    device=concrete_device,
                )
        self._device = concrete_device
        self._counter_capacity = counter_capacity
        self._cursor = 0
        self._lock = threading.Lock()

    @property
    def device(self) -> torch.device:
        """Concrete supported GPU device owning this workspace."""
        return self._device

    @property
    def counter_capacity(self) -> int:
        """Maximum self-resetting arrival counters available per ring slot."""
        return self._counter_capacity

    def __enter__(self) -> Self:
        token = _ACTIVE_GRAPH_WORKSPACE.set(self)
        _ACTIVE_WORKSPACE_TOKENS.set((*_ACTIVE_WORKSPACE_TOKENS.get(), token))
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        tokens = _ACTIVE_WORKSPACE_TOKENS.get()
        token = tokens[-1]
        _ACTIVE_WORKSPACE_TOKENS.set(tokens[:-1])
        _ACTIVE_GRAPH_WORKSPACE.reset(token)

    def _acquire_counters(self, count: int) -> torch.Tensor:
        if count == 0:
            return torch.empty((0,), dtype=torch.int32, device=self._device)
        with self._lock:
            slot = self._cursor
            self._cursor = (slot + 1) % _LAST_CTA_RING_SLOTS
            return self._slab[slot, :count]


_ACTIVE_GRAPH_WORKSPACE: ContextVar[GraphWorkspace | None] = ContextVar(
    "_piper_active_graph_workspace", default=None
)
_ACTIVE_WORKSPACE_TOKENS: ContextVar[tuple[Token[GraphWorkspace | None], ...]] = ContextVar(
    "_piper_active_workspace_tokens", default=()
)
_LAST_CTA_COUNTERS_LOCK = threading.Lock()
_LAST_CTA_STREAM_POOLS: dict[tuple[int, int], dict[int, GraphWorkspace]] = {}


def _acquire_stream_pool_counters(
    concrete_device: torch.device,
    dev_idx: int,
    stream_id: int,
    count: int,
) -> torch.Tensor:
    dev_key = (os.getpid(), dev_idx)
    with _LAST_CTA_COUNTERS_LOCK:
        dev_pools = _LAST_CTA_STREAM_POOLS.get(dev_key)
        pool = None if dev_pools is None else dev_pools.get(stream_id)
        can_alloc = dev_pools is None or len(dev_pools) < _LAST_CTA_MAX_POOLED_STREAMS_PER_DEVICE
    if pool is not None:
        return pool._acquire_counters(count)
    if not can_alloc:
        return torch.zeros((count,), dtype=torch.int32, device=concrete_device)

    # Allocate outside _LAST_CTA_COUNTERS_LOCK so CUDACachingAllocator cannot deadlock
    # against another thread launching an unblocking peer kernel on a different GPU.
    new_pool = GraphWorkspace(concrete_device, counter_capacity=_LAST_CTA_DEFAULT_CAPACITY)
    with _LAST_CTA_COUNTERS_LOCK:
        dev_pools = _LAST_CTA_STREAM_POOLS.setdefault(dev_key, {})
        pool = dev_pools.get(stream_id)
        if pool is None:
            if len(dev_pools) >= _LAST_CTA_MAX_POOLED_STREAMS_PER_DEVICE:
                return new_pool._acquire_counters(count)
            pool = new_pool
            dev_pools[stream_id] = pool
    return pool._acquire_counters(count)


def _acquire_device_counters(device: torch.device, count: int) -> torch.Tensor:
    active_workspace = _ACTIVE_GRAPH_WORKSPACE.get()
    concrete_device, device_module = _resolve_concrete_device(device)
    if (
        active_workspace is not None
        and active_workspace.device == concrete_device
        and count <= active_workspace.counter_capacity
    ):
        return active_workspace._acquire_counters(count)

    current_stream_fn = (
        None if device_module is None else getattr(device_module, "current_stream", None)
    )
    if device_module is None or current_stream_fn is None or count > _LAST_CTA_DEFAULT_CAPACITY:
        return torch.zeros((count,), dtype=torch.int32, device=concrete_device)

    capturing_fn = getattr(device_module, "is_current_stream_capturing", None)
    with device_context(concrete_device):
        dev_idx = 0 if concrete_device.index is None else int(concrete_device.index)
        is_capturing = bool(capturing_fn()) if capturing_fn is not None else False
        stream_id = _stream_handle_id(current_stream_fn(dev_idx))
        if is_capturing or stream_id is None:
            return torch.zeros((count,), dtype=torch.int32, device=concrete_device)
        return _acquire_stream_pool_counters(concrete_device, dev_idx, stream_id, count)


def acquire_last_cta_counters(device: torch.device, count: int) -> torch.Tensor:
    """Return a zeroed ``int32[count]`` slice for ``arrive_last_cta(..., reset_on_last=True)``.

    Resolution order:
    1. If a :class:`GraphWorkspace` is active via ``with workspace:`` for this device and
       ``count <= workspace.counter_capacity``, returns its next 4-slot ping-pong slice
       (safe and zero-memset during CUDA/HIP Graph capture on that serialized lane).
    2. Outside graph capture on supported GPUs, reuses a per-stream :class:`GraphWorkspace`
       (up to 33 streams/device, allocated lazily outside the lock; safe for up to 4
       overlapping launches on the same stream, e.g., PDL with ``gdc_wait()`` before
       ``arrive_last_cta()``).
    3. Otherwise (graph capture without an active workspace, CPU/meta, FakeTensor/compile
       tracing, ``count > 16384``, missing stream handle, or beyond the stream cap), returns
       a fresh ``torch.zeros`` tensor so concurrent/cross-stream graph replays can never alias
       counters; callers still pass ``reset_on_last=True`` uniformly in all cases.
    """
    if isinstance(count, bool) or not isinstance(count, (int, torch.SymInt)):
        raise TypeError(f"count must be an integer, got {type(count).__name__}")
    if isinstance(count, torch.SymInt):
        torch._check(count >= 0, lambda: "count must be >= 0")
        return torch.zeros((count,), dtype=torch.int32, device=device)
    if count < 0:
        raise ValueError(f"count must be >= 0, got {count}")
    if count == 0:
        return torch.empty((0,), dtype=torch.int32, device=device)
    if torch.compiler.is_compiling() or detect_fake_mode() is not None:
        return torch.zeros((count,), dtype=torch.int32, device=device)
    return _acquire_device_counters(device, count)


__all__ = [
    "GraphWorkspace",
    "acquire_last_cta_counters",
    "cdiv",
    "device_context",
    "device_multiprocessor_count",
    "device_sm_count",
    "launch_serialized_kernel",
    "parse_triton_version",
    "supports_device",
    "triton_version",
]
