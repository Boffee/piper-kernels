"""Shared CUDA-event timing, cold-DRAM sizing, and Triton launch helpers for microbenchmarks."""

from __future__ import annotations

from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager

import torch
from triton import knobs as triton_knobs

MIB = 1024 * 1024

_DTYPE_MAP: dict[str, torch.dtype] = {
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
    "fp32": torch.float32,
}


def parse_dtype(name: str) -> torch.dtype:
    """Resolve a CLI dtype shorthand (``bf16``, ``fp16``, ``fp32``) to a ``torch.dtype``."""
    try:
        return _DTYPE_MAP[name]
    except KeyError as exc:
        valid = ", ".join(sorted(_DTYPE_MAP))
        raise ValueError(f"Unsupported dtype {name!r}; expected one of: {valid}") from exc


def require_cuda_device(script_label: str | None = None) -> torch.device:
    """Return the active CUDA/ROCm device or exit cleanly when no GPU is available."""
    if not torch.cuda.is_available():
        suffix = f" for {script_label}" if script_label else ""
        raise SystemExit(f"CUDA/ROCm GPU required{suffix}")
    return torch.device("cuda", torch.cuda.current_device())


def last_level_cache_bytes(device: torch.device) -> int:
    """Estimate last-level cache bytes (including RDNA4 Infinity Cache) for cold-DRAM sizing."""
    props = torch.cuda.get_device_properties(device)
    reported_l2 = int(getattr(props, "L2_cache_size", 0))
    if getattr(torch.version, "hip", None) is not None:
        arch = str(getattr(props, "gcnArchName", "")).lower().partition(":")[0]
        if arch == "gfx1201":
            return max(reported_l2, 64 * MIB)
        if arch == "gfx1200":
            return max(reported_l2, 32 * MIB)
        return max(reported_l2, 64 * MIB)
    major, minor = torch.cuda.get_device_capability(device)
    if (major, minor) == (12, 0):
        return max(reported_l2, 96 * MIB)
    return max(reported_l2, 64 * MIB)


def cold_pool_size(
    bytes_per_slot: int,
    target_bytes: int,
    *,
    min_pool: int = 1,
    max_pool: int | None = None,
) -> int:
    """Choose a rotating pool length whose working set meets ``target_bytes``."""
    if min_pool < 1:
        raise ValueError("min_pool must be at least 1")
    if max_pool is not None and max_pool < min_pool:
        raise ValueError("max_pool must be >= min_pool")
    slot_bytes = max(1, bytes_per_slot)
    needed = (max(0, target_bytes) + slot_bytes - 1) // slot_bytes
    slots = max(min_pool, needed)
    return min(max_pool, slots) if max_pool is not None else slots


def effective_bandwidth_gbs(byte_count: int | float, latency_us: float) -> float:
    """Compute effective memory bandwidth in GB/s from byte volume and microsecond latency."""
    if byte_count < 0:
        raise ValueError("byte_count must be non-negative")
    if latency_us <= 0:
        raise ValueError("latency_us must be positive")
    return float(byte_count) / (latency_us * 1e-6) / 1e9


def stabilize_gpu_clocks(device: torch.device, *, size: int = 2048, steps: int = 25) -> None:
    """Run a brief GEMM warmup so dynamic GPU clocks settle before timing small ops."""
    probe = torch.randn(size, size, device=device, dtype=torch.bfloat16)
    for _ in range(steps):
        probe = probe @ probe
    torch.cuda.synchronize()
    del probe


@contextmanager
def capture_triton_launches() -> Generator[list[str]]:
    """Record every launched Triton kernel name via Triton's ``launch_enter_hook`` chain."""
    launched: list[str] = []

    def _on_launch(metadata: object) -> None:
        if isinstance(metadata, Mapping):
            data: object = metadata
        else:
            get_fn = getattr(metadata, "get", None)
            data = get_fn() if callable(get_fn) else None
        if isinstance(data, Mapping) and "name" in data:
            launched.append(str(data["name"]))

    triton_knobs.runtime.launch_enter_hook.add(_on_launch)
    try:
        yield launched
    finally:
        triton_knobs.runtime.launch_enter_hook.remove(_on_launch)


def record_triton_launches(fn: Callable[[], object], *, sync: bool = False) -> list[str]:
    """Run ``fn()`` once and return the Triton kernel names launched during the call."""
    with capture_triton_launches() as launched:
        fn()
        if sync:
            torch.cuda.synchronize()
    return launched


def format_launch_summary(launched: Sequence[str]) -> str:
    """Format captured kernel launches as ``'<count>x [k1, k2]'``."""
    return f"{len(launched)}x [{', '.join(launched)}]"


def _time_cuda_events_us(body: Callable[[], None], calls: int) -> float:
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    body()
    end.record()
    torch.cuda.synchronize()
    return float(start.elapsed_time(end)) * 1e3 / calls


def _time_cuda_graph_us(
    capture_body: Callable[[], None],
    *,
    replays: int,
    calls_per_replay: int,
    warmup_replay: bool = False,
) -> float:
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        capture_body()
    torch.cuda.synchronize()
    if warmup_replay:
        graph.replay()
        torch.cuda.synchronize()

    def _replay_body() -> None:
        for _ in range(replays):
            graph.replay()

    return _time_cuda_events_us(_replay_body, replays * calls_per_replay)


def bench_cuda_us(
    fn: Callable[[], object],
    *,
    warmup: int = 10,
    iters: int = 40,
    cudagraph: bool = False,
    graph_batch: int = 1,
) -> float:
    """Time one callable in microseconds using CUDA events (eager or batched CUDA Graph)."""
    if warmup < 0 or iters <= 0 or graph_batch <= 0:
        raise ValueError("warmup must be >= 0 and iters/graph_batch must be positive")
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    def _run_batch(count: int) -> None:
        for _ in range(count):
            fn()

    if cudagraph:
        return _time_cuda_graph_us(
            lambda: _run_batch(graph_batch),
            replays=max(1, iters // graph_batch),
            calls_per_replay=graph_batch,
        )
    return _time_cuda_events_us(lambda: _run_batch(iters), iters)


def bench_cuda_pool_us(
    fns: Sequence[Callable[[], object]],
    *,
    warmup_passes: int = 8,
    passes: int = 40,
    cudagraph: bool = False,
) -> float:
    """Time mean per-call latency in microseconds across ``passes`` full passes of a pool."""
    if not fns:
        raise ValueError("fns must be non-empty")
    if warmup_passes < 0 or passes <= 0:
        raise ValueError("warmup_passes must be >= 0 and passes must be positive")
    pool_len = len(fns)

    def _one_pass() -> None:
        for fn in fns:
            fn()

    for _ in range(warmup_passes):
        _one_pass()
    torch.cuda.synchronize()

    if cudagraph:
        return _time_cuda_graph_us(
            _one_pass,
            replays=passes,
            calls_per_replay=pool_len,
            warmup_replay=True,
        )

    def _eager_passes() -> None:
        for _ in range(passes):
            _one_pass()

    return _time_cuda_events_us(_eager_passes, passes * pool_len)


def bench_cuda_ring_us(
    fns: Sequence[Callable[[], object]],
    *,
    warmup_calls: int = 4,
    min_calls: int = 40,
    cudagraph: bool = False,
) -> float:
    """Time mean per-call latency rotating through a cold ring pool (capped by ``min_calls``)."""
    if not fns:
        raise ValueError("fns must be non-empty")
    if warmup_calls < 0 or min_calls <= 0:
        raise ValueError("warmup_calls must be >= 0 and min_calls must be positive")
    pool_len = len(fns)

    def _run_ring(calls: int) -> None:
        for i in range(calls):
            fns[i % pool_len]()

    _run_ring(warmup_calls)
    torch.cuda.synchronize()

    if cudagraph:
        return _time_cuda_graph_us(
            lambda: _run_ring(pool_len),
            replays=max(1, (min_calls + pool_len - 1) // pool_len),
            calls_per_replay=pool_len,
        )
    return _time_cuda_events_us(lambda: _run_ring(min_calls), min_calls)
