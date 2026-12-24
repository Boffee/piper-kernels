"""Device capability and launch context do not depend on the caller's current GPU."""

import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import triton
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode

from piper_kernels._triton import runtime, targets
from piper_kernels.ops import GraphWorkspace


@pytest.fixture
def devices(monkeypatch):
    state = SimpleNamespace(
        current=0, device_type="cuda", streams={0: "stream-zero", 1: "stream-one"}, queries=[]
    )
    state.targets = {
        0: SimpleNamespace(backend="cuda", arch=60),
        1: SimpleNamespace(backend="cuda", arch=120),
    }

    @contextmanager
    def guard(device):
        previous = state.current
        state.current = previous if device.index is None else device.index
        try:
            yield
        finally:
            state.current = previous

    def target():
        state.queries.append(state.current)
        return state.targets[state.current]

    monkeypatch.setattr(torch, "get_device_module", lambda device: SimpleNamespace(device=guard))
    driver = SimpleNamespace(
        get_active_torch_device=lambda: torch.device(state.device_type, state.current),
        get_current_target=target,
    )
    monkeypatch.setattr(triton.runtime, "driver", SimpleNamespace(active=driver))
    return state


@pytest.mark.parametrize("device", ["cpu", "meta"])
def test_host_context_and_probe_do_not_initialize_accelerators(monkeypatch, device):
    unexpected = Mock(side_effect=AssertionError("host context initialized an accelerator"))
    monkeypatch.setattr(torch, "get_device_module", unexpected)
    monkeypatch.setattr(triton.runtime, "driver", None)
    with runtime.device_context(torch.device(device)):
        assert not runtime.supports_device(torch.device(device))
    unexpected.assert_not_called()


@pytest.mark.parametrize("fail", [False, True])
def test_nested_context_restores_device_and_preserves_each_current_stream(devices, fail):
    with runtime.device_context(torch.device("cuda:1")):
        assert devices.current == 1
        assert devices.streams[devices.current] == "stream-one"
        error_context = (
            pytest.raises(RuntimeError, match="launch failed") if fail else nullcontext()
        )
        with error_context, runtime.device_context(torch.device("cuda:0")):
            assert devices.current == 0
            assert devices.streams[devices.current] == "stream-zero"
            if fail:
                raise RuntimeError("launch failed")
        assert devices.current == 1
    assert devices.current == 0
    assert devices.streams == {0: "stream-zero", 1: "stream-one"}


@pytest.mark.parametrize("initial", [0, 1])
def test_probe_inspects_requested_gpu_not_current_gpu(devices, initial):
    devices.current = initial
    assert runtime.supports_device(torch.device("cuda:1"))
    assert not runtime.supports_device(torch.device("cuda:0"))
    assert devices.queries == [1, 0]
    assert devices.current == initial


@pytest.mark.parametrize(
    ("backend", "architecture", "device_type", "supported"),
    [
        ("cuda", 60, "cuda", False),
        ("cuda", 70, "cuda", False),
        ("cuda", 75, "cuda", False),
        ("cuda", 80, "cuda", True),
        ("cuda", 86, "cuda", True),
        ("cuda", 87, "cuda", False),
        ("cuda", 89, "cuda", True),
        ("cuda", 90, "cuda", False),
        ("cuda", 100, "cuda", False),
        ("cuda", 120, "cuda", True),
        ("cuda", 121, "cuda", True),
        ("hip", "gfx1200", "cuda", sys.platform in targets.SUPPORTED_AMD_PLATFORMS),
        ("hip", "gfx1201", "cuda", sys.platform in targets.SUPPORTED_AMD_PLATFORMS),
        ("hip", "gfx1201:sramecc-:xnack-", "cuda", sys.platform in targets.SUPPORTED_AMD_PLATFORMS),
        ("hip", "gfx1036", "cuda", False),
        ("hip", "gfx1100", "cuda", False),
        ("hip", "gfx942", "cuda", False),
        ("hip", "gfx9999", "cuda", False),
        ("xpu", "future_device", "xpu", False),
        (None, 120, "cuda", False),
    ],
)
def test_probe_enforces_canonical_supported_accelerator_targets(
    devices, backend, architecture, device_type, supported
):
    devices.device_type = device_type
    devices.targets[1] = SimpleNamespace(backend=backend, arch=architecture)
    assert runtime.supports_device(torch.device(device_type, 1)) is supported
    assert devices.queries == [1]
    assert devices.current == 0


def test_driver_for_other_device_family_is_not_used(devices):
    assert not runtime.supports_device(torch.device("xpu:1"))
    assert devices.queries == []
    assert devices.current == 0


def test_device_without_context_is_not_claimed_supported(monkeypatch, devices):
    monkeypatch.setattr(torch, "get_device_module", lambda device: SimpleNamespace())
    assert not runtime.supports_device(torch.device("cuda:1"))
    assert devices.queries == []


def test_probe_failure_restores_device_without_swallowing_execution_errors(monkeypatch, devices):
    def fail():
        assert devices.current == 1
        raise RuntimeError("query failed")

    monkeypatch.setattr(triton.runtime.driver.active, "get_current_target", fail)
    assert not runtime.supports_device(torch.device("cuda:1"))
    assert devices.current == 0
    with (
        pytest.raises(RuntimeError, match="launch failed"),
        runtime.device_context(torch.device("cuda:1")),
    ):
        raise RuntimeError("launch failed")
    assert devices.current == 0


def test_missing_driver_uses_fallback(monkeypatch):
    driver = SimpleNamespace(get_active_torch_device=Mock(side_effect=RuntimeError("no driver")))
    monkeypatch.setattr(triton.runtime, "driver", SimpleNamespace(active=driver))
    assert not runtime.supports_device(torch.device("cuda:1"))


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("3.9.0", (3, 9)),
        ("3.10.0+gitabc", (3, 10)),
        ("3.8.1.dev20260101", (3, 8)),
        ("4", (4, 0)),
        ("", (0, 0)),
        ("unknown", (0, 0)),
    ],
)
def test_parse_triton_version_extracts_major_minor(raw: str, expected: tuple[int, int]) -> None:
    assert runtime.parse_triton_version(raw) == expected


def test_triton_version_matches_installed_triton() -> None:
    assert runtime.triton_version() == runtime.parse_triton_version(triton.__version__)


def test_runtime_reexports_triton_free_device_multiprocessor_count() -> None:
    assert runtime.device_multiprocessor_count is targets.device_multiprocessor_count


# ---------------------------------------------------------------------------
# Reusable last-CTA arrival counter rings (pure-CPU lifecycle & capture tests)
# ---------------------------------------------------------------------------


def _make_fake_counter_device(monkeypatch, *, base_dev_idx: int, zeros_hook=None):
    """Build a mock accelerator module backed by CPU tensors for deterministic pool tests."""
    tls = threading.local()
    state = SimpleNamespace(
        current_dev=base_dev_idx,
        streams={base_dev_idx: 0},
        capturing=False,
        omit_stream_handle=False,
        zeros_calls=[],
        arch=120,
    )
    real_zeros = torch.zeros

    def current_dev() -> int:
        return getattr(tls, "current_dev", state.current_dev)

    @contextmanager
    def guard(device):
        prev = current_dev()
        tls.current_dev = prev if device.index is None else int(device.index)
        try:
            yield
        finally:
            tls.current_dev = prev

    def fake_zeros(size, *, dtype=None, device=None, **kwargs):
        if zeros_hook is not None:
            zeros_hook(size, dtype, device)
        state.zeros_calls.append((tuple(size), dtype, device))
        return real_zeros(size, dtype=dtype, device=torch.device("cpu"), **kwargs)

    def fake_current_stream(dev_idx=None):
        if state.omit_stream_handle:
            return SimpleNamespace()
        resolved = current_dev() if dev_idx is None else int(dev_idx)
        return SimpleNamespace(cuda_stream=state.streams.get(resolved, 0))

    dev_mod = SimpleNamespace(
        device=guard,
        current_device=current_dev,
        current_stream=fake_current_stream,
        is_current_stream_capturing=lambda: state.capturing,
    )
    driver = SimpleNamespace(
        get_active_torch_device=lambda: torch.device("cuda", current_dev()),
        get_current_target=lambda: SimpleNamespace(backend="cuda", arch=state.arch),
    )
    monkeypatch.setattr(torch, "get_device_module", lambda _device: dev_mod)
    monkeypatch.setattr(torch, "zeros", fake_zeros)
    monkeypatch.setattr(triton.runtime, "driver", SimpleNamespace(active=driver))
    return state


def test_acquire_last_cta_counters_validates_count_and_handles_host_devices(monkeypatch) -> None:
    unexpected = Mock(side_effect=AssertionError("host/meta device should not query driver"))
    monkeypatch.setattr(torch, "get_device_module", unexpected)

    for bad in (True, False, 1.5, "4"):
        with pytest.raises(TypeError, match="count must be an integer"):
            runtime.acquire_last_cta_counters(torch.device("cpu"), bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="count must be >= 0"):
        runtime.acquire_last_cta_counters(torch.device("cpu"), -1)

    # Plain negative int must still raise ValueError under torch.compiler.is_compiling().
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    with pytest.raises(ValueError, match="count must be >= 0"):
        runtime.acquire_last_cta_counters(torch.device("cpu"), -1)
    monkeypatch.undo()
    monkeypatch.setattr(torch, "get_device_module", unexpected)

    empty = runtime.acquire_last_cta_counters(torch.device("cpu"), 0)
    assert empty.shape == (0,)
    assert empty.dtype is torch.int32
    assert empty.device.type == "cpu"

    cpu_cnt = runtime.acquire_last_cta_counters(torch.device("cpu"), 16)
    assert cpu_cnt.shape == (16,)
    assert cpu_cnt.dtype is torch.int32
    assert torch.equal(cpu_cnt, torch.zeros((16,), dtype=torch.int32))

    meta_cnt = runtime.acquire_last_cta_counters(torch.device("meta"), 8)
    assert meta_cnt.shape == (8,)
    assert meta_cnt.dtype is torch.int32
    assert meta_cnt.device.type == "meta"
    unexpected.assert_not_called()


def test_acquire_last_cta_counters_bypasses_pool_in_fake_tensor_mode() -> None:
    with FakeTensorMode():
        cnt_a = runtime.acquire_last_cta_counters(torch.device("cuda:0"), 32)
        cnt_b = runtime.acquire_last_cta_counters(torch.device("cuda:0"), 32)
        assert isinstance(cnt_a, FakeTensor)
        assert isinstance(cnt_b, FakeTensor)
        assert cnt_a.shape == (32,)
        assert cnt_a.dtype is torch.int32
        assert cnt_a.untyped_storage()._cdata != cnt_b.untyped_storage()._cdata


def test_acquire_last_cta_counters_ping_pongs_four_disjoint_slots_and_handles_oversized(
    monkeypatch,
) -> None:
    dev_idx = 21
    state = _make_fake_counter_device(monkeypatch, base_dev_idx=dev_idx)
    dev = torch.device("cuda", dev_idx)

    # First 4 acquisitions allocate one 4-slot pool (16384/slot) and return 4 disjoint slices.
    slices = [runtime.acquire_last_cta_counters(dev, 16) for _ in range(4)]
    assert len(state.zeros_calls) == 1
    assert state.zeros_calls[0][0] == (4, 16384)
    offsets = [s.storage_offset() for s in slices]
    assert len(set(offsets)) == 4
    base_ptr = slices[0].untyped_storage().data_ptr()
    assert all(s.untyped_storage().data_ptr() == base_ptr for s in slices)
    assert all(not s.is_inference() for s in slices)

    # 5th acquisition wraps back to slot 0 with zero new allocations, up to capacity 16384.
    fifth = runtime.acquire_last_cta_counters(dev, 16384)
    assert len(state.zeros_calls) == 1
    assert fifth.shape == (16384,)
    assert fifth.storage_offset() == offsets[0]

    # Oversized counts bypass the stream pool cleanly without replacing the pooled slab.
    huge = runtime.acquire_last_cta_counters(dev, 20000)
    assert len(state.zeros_calls) == 2
    assert state.zeros_calls[1][0] == (20000,)
    assert huge.shape == (20000,)
    assert huge.untyped_storage().data_ptr() != base_ptr

    # Subsequent pooled request still reuses the original slab.
    pooled_again = runtime.acquire_last_cta_counters(dev, 16)
    assert len(state.zeros_calls) == 2
    assert pooled_again.untyped_storage().data_ptr() == base_ptr


def test_acquire_last_cta_counters_never_aliases_eager_ring_during_capture(monkeypatch) -> None:
    dev_idx = 23
    state = _make_fake_counter_device(monkeypatch, base_dev_idx=dev_idx)
    dev = torch.device("cuda", dev_idx)

    # Warm up eager stream 0 and side stream 101.
    state.streams[dev_idx] = 0
    s0_warm = runtime.acquire_last_cta_counters(dev, 64)
    state.streams[dev_idx] = 101
    s101_warm = runtime.acquire_last_cta_counters(dev, 64)
    assert len(state.zeros_calls) == 2
    assert s0_warm.untyped_storage().data_ptr() != s101_warm.untyped_storage().data_ptr()

    # Without an explicit LastCtaCounterPool, graph capture must NOT alias eager stream rings
    # (prevents races when graphs replay across streams or concurrently).
    state.capturing = True
    state.streams[dev_idx] = 101
    cap_a = runtime.acquire_last_cta_counters(dev, 64)
    cap_b = runtime.acquire_last_cta_counters(dev, 64)
    assert len(state.zeros_calls) == 4
    assert state.zeros_calls[-2][0] == (64,)
    assert state.zeros_calls[-1][0] == (64,)
    assert cap_a.untyped_storage().data_ptr() != s101_warm.untyped_storage().data_ptr()
    assert cap_a.untyped_storage().data_ptr() != cap_b.untyped_storage().data_ptr()

    # Streams without a native handle also fall back cleanly without poisoning the pool.
    state.capturing = False
    state.omit_stream_handle = True
    no_handle_a = runtime.acquire_last_cta_counters(dev, 64)
    no_handle_b = runtime.acquire_last_cta_counters(dev, 64)
    assert len(state.zeros_calls) == 6
    assert no_handle_a.untyped_storage().data_ptr() != no_handle_b.untyped_storage().data_ptr()


def test_graph_workspace_rejects_cpu_meta_and_unsupported_devices_before_allocating(
    monkeypatch, devices
) -> None:
    unexpected_zeros = Mock(side_effect=AssertionError("must not allocate on unsupported device"))
    monkeypatch.setattr(torch, "zeros", unexpected_zeros)

    for bad_device in ("cpu", torch.device("cpu"), "meta", torch.device("meta"), "xpu:0"):
        with pytest.raises(ValueError, match="requires a supported GPU device"):
            GraphWorkspace(bad_device)

    # Device 0 in the `devices` fixture is unsupported SM60; device 1 is SM120.
    with pytest.raises(ValueError, match="requires a supported GPU device"):
        GraphWorkspace("cuda:0")
    devices.targets[1] = SimpleNamespace(backend="hip", arch="gfx1100")
    with pytest.raises(ValueError, match="requires a supported GPU device"):
        GraphWorkspace("cuda:1")
    unexpected_zeros.assert_not_called()


def test_graph_workspace_provides_zero_memset_reentrant_capture_lane(monkeypatch) -> None:
    dev_idx = 24
    state = _make_fake_counter_device(monkeypatch, base_dev_idx=dev_idx)
    dev = torch.device("cuda", dev_idx)

    for bad in (True, False, 1.5, "4"):
        with pytest.raises(TypeError, match="counter_capacity must be an integer"):
            GraphWorkspace(dev, counter_capacity=bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="counter_capacity must be >= 1"):
        GraphWorkspace(dev, counter_capacity=0)

    # Creating a workspace inside capture is rejected immediately.
    state.capturing = True
    with pytest.raises(RuntimeError, match="outside CUDA/HIP Graph capture"):
        GraphWorkspace(dev, counter_capacity=128)
    state.capturing = False

    ws_a = GraphWorkspace(f"cuda:{dev_idx}", counter_capacity=128)
    ws_b = GraphWorkspace(dev, counter_capacity=64)
    assert len(state.zeros_calls) == 2
    assert state.zeros_calls[0][0] == (4, 128)
    assert state.zeros_calls[1][0] == (4, 64)
    assert ws_a.device == dev
    assert ws_a.counter_capacity == 128

    # During capture under `with ws_a:`, zero new allocations occur and nesting restores LIFO.
    state.capturing = True
    with ws_a as entered:
        assert entered is ws_a
        cap_slices = [runtime.acquire_last_cta_counters(dev, 32) for _ in range(5)]
        assert len(state.zeros_calls) == 2
        assert len({s.storage_offset() for s in cap_slices[:4]}) == 4
        assert cap_slices[4].storage_offset() == cap_slices[0].storage_offset()

        # Re-entrant and nested workspaces shadow and restore cleanly.
        with ws_a, ws_b:
            nested = runtime.acquire_last_cta_counters(dev, 32)
            assert len(state.zeros_calls) == 2
            assert nested.untyped_storage().data_ptr() != cap_slices[0].untyped_storage().data_ptr()
        restored = runtime.acquire_last_cta_counters(dev, 32)
        assert len(state.zeros_calls) == 2
        assert restored.untyped_storage().data_ptr() == cap_slices[0].untyped_storage().data_ptr()

        # Over-capacity or wrong-device requests fall back cleanly without touching ws_a.
        over = runtime.acquire_last_cta_counters(dev, 256)
        assert len(state.zeros_calls) == 3
        assert over.shape == (256,)
        other_dev = runtime.acquire_last_cta_counters(torch.device("cuda", dev_idx + 1), 32)
        assert len(state.zeros_calls) == 4
        assert other_dev.shape == (32,)

    # After exiting `with ws_a:`, capture falls back to graph-local zeros again.
    after_exit = runtime.acquire_last_cta_counters(dev, 32)
    assert len(state.zeros_calls) == 5
    assert after_exit.untyped_storage().data_ptr() != cap_slices[0].untyped_storage().data_ptr()


def test_acquire_last_cta_counters_caps_pooled_streams_per_device(monkeypatch) -> None:
    dev_idx = 26
    state = _make_fake_counter_device(monkeypatch, base_dev_idx=dev_idx)
    dev = torch.device("cuda", dev_idx)

    for sid in range(1, 34):
        state.streams[dev_idx] = sid
        _ = runtime.acquire_last_cta_counters(dev, 16)
    assert len(state.zeros_calls) == 33
    assert all(call[0] == (4, 16384) for call in state.zeros_calls)

    # Stream 34 exceeds the 33-stream per-device cap and falls back to fresh zeros without caching.
    state.streams[dev_idx] = 34
    overflow_a = runtime.acquire_last_cta_counters(dev, 16)
    overflow_b = runtime.acquire_last_cta_counters(dev, 16)
    assert len(state.zeros_calls) == 35
    assert state.zeros_calls[-2][0] == (16,)
    assert state.zeros_calls[-1][0] == (16,)
    assert overflow_a.untyped_storage().data_ptr() != overflow_b.untyped_storage().data_ptr()


def test_acquire_last_cta_counters_allocates_outside_lock_and_recovers_from_oom(
    monkeypatch,
) -> None:
    dev_a, dev_b = 27, 28
    in_alloc = threading.Event()
    release_alloc = threading.Event()
    fail_once = {"armed": True}

    def hook(_size, _dtype, device):
        if device == torch.device("cuda", dev_a):
            if fail_once["armed"]:
                fail_once["armed"] = False
                raise RuntimeError("simulated OOM")
            in_alloc.set()
            assert release_alloc.wait(timeout=5.0), "lock held across allocation deadlocked"

    state = _make_fake_counter_device(monkeypatch, base_dev_idx=dev_a, zeros_hook=hook)
    state.streams[dev_b] = 0

    # First call hits simulated OOM and must leave zero partial state.
    with pytest.raises(RuntimeError, match="simulated OOM"):
        runtime.acquire_last_cta_counters(torch.device("cuda", dev_a), 16)

    # Second call blocks inside torch.zeros on dev_a; dev_b must still succeed concurrently
    # (proves the global lock is NOT held across GPU allocation).
    with ThreadPoolExecutor(max_workers=2) as pool:
        fut_a = pool.submit(runtime.acquire_last_cta_counters, torch.device("cuda", dev_a), 16)
        assert in_alloc.wait(timeout=5.0)
        cnt_b = runtime.acquire_last_cta_counters(torch.device("cuda", dev_b), 16)
        assert cnt_b.shape == (16,)
        release_alloc.set()
        cnt_a = fut_a.result(timeout=5.0)
        assert cnt_a.shape == (16,)
        assert cnt_a.untyped_storage().data_ptr() != cnt_b.untyped_storage().data_ptr()


def test_acquire_last_cta_counters_is_thread_safe_across_distinct_streams(monkeypatch) -> None:
    dev_idx = 29
    tls = threading.local()
    real_zeros = torch.zeros
    zeros_count = 0
    zeros_lock = threading.Lock()

    @contextmanager
    def guard(_device):
        yield

    def fake_zeros(size, *, dtype=None, device=None, **kwargs):
        nonlocal zeros_count
        with zeros_lock:
            zeros_count += 1
        return real_zeros(size, dtype=dtype, device=torch.device("cpu"), **kwargs)

    dev_mod = SimpleNamespace(
        device=guard,
        current_device=lambda: dev_idx,
        current_stream=lambda _dev_idx=None: SimpleNamespace(cuda_stream=getattr(tls, "sid", 0)),
        is_current_stream_capturing=lambda: False,
    )
    driver = SimpleNamespace(
        get_active_torch_device=lambda: torch.device("cuda", dev_idx),
        get_current_target=lambda: SimpleNamespace(backend="cuda", arch=120),
    )
    monkeypatch.setattr(torch, "get_device_module", lambda _device: dev_mod)
    monkeypatch.setattr(torch, "zeros", fake_zeros)
    monkeypatch.setattr(triton.runtime, "driver", SimpleNamespace(active=driver))
    dev = torch.device("cuda", dev_idx)

    def worker(sid: int) -> tuple[int, set[int]]:
        tls.sid = sid
        ptrs: set[int] = set()
        offsets: set[int] = set()
        for _ in range(16):
            cnt = runtime.acquire_last_cta_counters(dev, 16)
            ptrs.add(cnt.untyped_storage().data_ptr())
            offsets.add(cnt.storage_offset())
        assert len(ptrs) == 1
        return next(iter(ptrs)), offsets

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(worker, range(100, 108)))

    assert zeros_count == 8
    assert len({ptr for ptr, _ in results}) == 8
    assert all(len(offsets) == 4 for _, offsets in results)
