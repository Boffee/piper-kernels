"""CPU unit tests for shared microbenchmark helpers and standalone script CLIs."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from contextlib import contextmanager
from types import SimpleNamespace

import bench_batched_decode
import bench_m1_decode
import bench_recurrent
import bench_sampling
import bench_sparse_indexer
import pytest
import torch
from lib.microbench import (
    MIB,
    bench_cuda_pool_us,
    bench_cuda_ring_us,
    bench_cuda_us,
    capture_triton_launches,
    cold_pool_size,
    effective_bandwidth_gbs,
    format_launch_summary,
    last_level_cache_bytes,
    parse_dtype,
    record_triton_launches,
    require_cuda_device,
)
from triton import knobs as triton_knobs


class _FakeCudaHarness:
    """In-memory stand-in for CUDA events, graphs, and stream sync."""

    def __init__(self, elapsed_ms: float = 2.5) -> None:
        self.elapsed_ms = elapsed_ms
        self.sync_calls = 0
        self.capture_count = 0
        self.replay_count = 0

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        harness = self

        class _FakeEvent:
            def __init__(self, *, enable_timing: bool = False) -> None:
                self.enable_timing = enable_timing
                self.recorded = False

            def record(self) -> None:
                self.recorded = True

            def elapsed_time(self, end: _FakeEvent) -> float:
                assert self.recorded
                assert end.recorded
                return harness.elapsed_ms

        class _FakeGraph:
            def __init__(self) -> None:
                self.replays = 0

            def replay(self) -> None:
                self.replays += 1
                harness.replay_count += 1

        @contextmanager
        def _fake_graph(graph: _FakeGraph):
            assert isinstance(graph, _FakeGraph)
            harness.capture_count += 1
            yield

        def _fake_sync() -> None:
            harness.sync_calls += 1

        monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)
        monkeypatch.setattr(torch.cuda, "CUDAGraph", _FakeGraph)
        monkeypatch.setattr(torch.cuda, "graph", _fake_graph)
        monkeypatch.setattr(torch.cuda, "synchronize", _fake_sync)


def test_parse_dtype_resolves_supported_shorthands_and_rejects_unknown() -> None:
    assert parse_dtype("bf16") is torch.bfloat16
    assert parse_dtype("fp16") is torch.float16
    assert parse_dtype("fp32") is torch.float32
    with pytest.raises(ValueError, match="Unsupported dtype"):
        parse_dtype("fp8")


def test_require_cuda_device_exits_without_gpu_and_returns_current_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(SystemExit, match=r"CUDA/ROCm GPU required for demo\.py"):
        require_cuda_device("demo.py")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 2)
    assert require_cuda_device() == torch.device("cuda", 2)


@pytest.mark.parametrize(
    ("hip", "props", "capability", "expected_mib"),
    [
        ("7.2", SimpleNamespace(L2_cache_size=4 * MIB, gcnArchName="gfx1201:xnack-"), (12, 0), 64),
        ("7.2", SimpleNamespace(L2_cache_size=4 * MIB, gcnArchName="gfx1200"), (12, 0), 32),
        ("7.2", SimpleNamespace(L2_cache_size=128 * MIB, gcnArchName="gfx1200"), (12, 0), 128),
        ("7.2", SimpleNamespace(L2_cache_size=8 * MIB, gcnArchName="gfx942"), (9, 4), 64),
        (None, SimpleNamespace(L2_cache_size=48 * MIB), (12, 0), 96),
        (None, SimpleNamespace(L2_cache_size=72 * MIB), (8, 9), 72),
        (None, SimpleNamespace(L2_cache_size=6 * MIB), (8, 6), 64),
    ],
)
def test_last_level_cache_bytes_estimates_nvidia_and_amd_targets(
    monkeypatch: pytest.MonkeyPatch,
    hip: str | None,
    props: SimpleNamespace,
    capability: tuple[int, int],
    expected_mib: int,
) -> None:
    monkeypatch.setattr(torch.version, "hip", hip)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _dev: props)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: capability)
    assert last_level_cache_bytes(torch.device("cuda", 0)) == expected_mib * MIB


def test_cold_pool_size_and_validation() -> None:
    assert cold_pool_size(300 * MIB, 320 * MIB, min_pool=1) == 2
    assert cold_pool_size(320 * MIB, 320 * MIB, min_pool=2) == 2
    assert cold_pool_size(1024, 0, min_pool=4) == 4
    assert cold_pool_size(1024, 100 * MIB, min_pool=8, max_pool=128) == 128
    assert cold_pool_size(0, 10, min_pool=1, max_pool=5) == 5

    with pytest.raises(ValueError, match="min_pool"):
        cold_pool_size(1024, 4096, min_pool=0)
    with pytest.raises(ValueError, match="max_pool"):
        cold_pool_size(1024, 4096, min_pool=8, max_pool=4)


def test_effective_bandwidth_gbs_and_validation() -> None:
    assert effective_bandwidth_gbs(1_000_000_000, 1_000_000.0) == pytest.approx(1.0)
    assert effective_bandwidth_gbs(512_000_000, 500.0) == pytest.approx(1024.0)
    with pytest.raises(ValueError, match="byte_count"):
        effective_bandwidth_gbs(-1, 10.0)
    with pytest.raises(ValueError, match="latency_us"):
        effective_bandwidth_gbs(1024, 0.0)


def test_capture_triton_launches_preserves_hook_chain_and_cleans_up_on_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed_by_other: list[object] = []
    hook_chain = triton_knobs.runtime.launch_enter_hook
    hook_chain.add(observed_by_other.append)
    try:
        meta_wrapper = SimpleNamespace(get=lambda: {"name": "kernel_wrapped"})
        with capture_triton_launches() as launched:
            hook_chain(meta_wrapper)
            hook_chain({"name": "kernel_mapping"})
            hook_chain({"other": "ignored"})

        assert launched == ["kernel_wrapped", "kernel_mapping"]
        assert len(observed_by_other) == 3
        assert observed_by_other.append in hook_chain.calls

        def _fail_inside_capture() -> None:
            with capture_triton_launches():
                hook_chain({"name": "before_error"})
                raise RuntimeError("boom")

        with pytest.raises(RuntimeError, match="boom"):
            _fail_inside_capture()

        # Hook was removed after exception and pre-existing hook still fires cleanly.
        assert hook_chain.calls == [observed_by_other.append]

        syncs = 0

        def _fake_sync() -> None:
            nonlocal syncs
            syncs += 1

        monkeypatch.setattr(torch.cuda, "synchronize", _fake_sync)
        names = record_triton_launches(lambda: hook_chain({"name": "recorded_k"}), sync=True)
        assert names == ["recorded_k"]
        assert syncs == 1
        assert format_launch_summary(["a", "b"]) == "2x [a, b]"
    finally:
        hook_chain.remove(observed_by_other.append)


def test_bench_cuda_us_eager_and_batched_cudagraph(monkeypatch: pytest.MonkeyPatch) -> None:
    harness = _FakeCudaHarness(elapsed_ms=2.0)
    harness.install(monkeypatch)

    calls = 0

    def _work() -> None:
        nonlocal calls
        calls += 1

    eager_us = bench_cuda_us(_work, warmup=3, iters=10, cudagraph=False)
    assert calls == 13
    assert eager_us == pytest.approx(200.0)
    assert harness.capture_count == 0
    assert harness.replay_count == 0

    calls = 0
    graph_us = bench_cuda_us(_work, warmup=2, iters=25, cudagraph=True, graph_batch=10)
    # 2 warmup + 10 captured calls; outer replays = max(1, 25 // 10) = 2 -> 20 timed calls.
    assert calls == 12
    assert harness.capture_count == 1
    assert harness.replay_count == 2
    assert graph_us == pytest.approx(2000.0 / 20)

    with pytest.raises(ValueError, match="warmup"):
        bench_cuda_us(_work, warmup=-1)
    with pytest.raises(ValueError, match="iters"):
        bench_cuda_us(_work, iters=0)
    with pytest.raises(ValueError, match="graph_batch"):
        bench_cuda_us(_work, graph_batch=0)


def test_bench_cuda_pool_us_eager_and_cudagraph(monkeypatch: pytest.MonkeyPatch) -> None:
    harness = _FakeCudaHarness(elapsed_ms=1.2)
    harness.install(monkeypatch)

    counts = [0, 0, 0]
    fns: list[Callable[[], object]] = [
        (lambda idx=i: counts.__setitem__(idx, counts[idx] + 1)) for i in range(3)
    ]

    eager_us = bench_cuda_pool_us(fns, warmup_passes=2, passes=4, cudagraph=False)
    assert counts == [6, 6, 6]
    assert eager_us == pytest.approx(1200.0 / 12)

    counts[:] = [0, 0, 0]
    graph_us = bench_cuda_pool_us(fns, warmup_passes=1, passes=5, cudagraph=True)
    # 1 warmup pass + 1 capture pass = 2 host invocations per slot; 1 warmup replay + 5 timed.
    assert counts == [2, 2, 2]
    assert harness.capture_count == 1
    assert harness.replay_count == 6
    assert graph_us == pytest.approx(1200.0 / 15)

    with pytest.raises(ValueError, match="non-empty"):
        bench_cuda_pool_us([])
    with pytest.raises(ValueError, match="warmup_passes"):
        bench_cuda_pool_us(fns, warmup_passes=-1)


def test_bench_cuda_ring_us_handles_small_and_large_pools(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness = _FakeCudaHarness(elapsed_ms=3.0)
    harness.install(monkeypatch)

    seen: list[int] = []
    small_pool: list[Callable[[], object]] = [(lambda idx=i: seen.append(idx)) for i in range(3)]
    eager_us = bench_cuda_ring_us(small_pool, warmup_calls=4, min_calls=10, cudagraph=False)
    assert seen == [0, 1, 2, 0, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0]
    assert eager_us == pytest.approx(300.0)

    seen.clear()
    graph_small_us = bench_cuda_ring_us(small_pool, warmup_calls=2, min_calls=10, cudagraph=True)
    # ceil(10 / 3) = 4 replays -> 12 timed calls.
    assert seen == [0, 1, 0, 1, 2]
    assert harness.replay_count == 4
    assert graph_small_us == pytest.approx(3000.0 / 12)

    # Large ring (len > min_calls) replays exactly once and divides by len(fns).
    harness.replay_count = 0
    large_pool: list[Callable[[], object]] = [lambda: None for _ in range(50)]
    graph_large_us = bench_cuda_ring_us(large_pool, warmup_calls=4, min_calls=20, cudagraph=True)
    assert harness.replay_count == 1
    assert graph_large_us == pytest.approx(3000.0 / 50)

    with pytest.raises(ValueError, match="non-empty"):
        bench_cuda_ring_us([])


@pytest.mark.parametrize(
    "module",
    [bench_batched_decode, bench_m1_decode, bench_recurrent, bench_sampling, bench_sparse_indexer],
)
def test_standalone_scripts_cli_help_and_clean_cpu_exit(
    monkeypatch: pytest.MonkeyPatch,
    module,
) -> None:
    with pytest.raises(SystemExit) as help_exc:
        module.main(["--help"])
    assert help_exc.value.code == 0

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(SystemExit, match="CUDA/ROCm GPU required"):
        module.main([])


def test_bench_m1_decode_tokens_parser_and_op_registry() -> None:
    assert bench_m1_decode._parse_tokens("1, 4, 2, 4") == (1, 4, 2)
    with pytest.raises(argparse.ArgumentTypeError, match="positive"):
        bench_m1_decode._parse_tokens("0")
    with pytest.raises(argparse.ArgumentTypeError, match="invalid"):
        bench_m1_decode._parse_tokens("abc")
    assert "moe_router_prep" in bench_m1_decode._OP_RUNNERS
    assert "moe_router_prep" not in bench_m1_decode._ALL_OPS
    assert set(bench_m1_decode._ALL_OPS).issubset(bench_m1_decode._OP_RUNNERS)
