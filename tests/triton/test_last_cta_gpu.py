"""GPU runtime, HIP/CUDA Graph, and multi-stream tests for self-resetting arrive_last_cta."""

from __future__ import annotations

from contextlib import nullcontext

import pytest
import torch
import triton
import triton.language as tl

from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.primitives import arrive_last_cta
from piper_kernels._triton.runtime import acquire_last_cta_counters, device_context
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops import GraphWorkspace

pytestmark = pytest.mark.gpu


def _require_supported_gpu() -> tuple[torch.device, AcceleratorTarget]:
    if not torch.cuda.is_available():
        pytest.skip("GPU required")
    dev = torch.device("cuda")
    target = AcceleratorTarget.from_device(dev)
    if not target.is_supported:
        pytest.skip(f"Unsupported GPU target: {target}")
    return dev, target


@triton.jit
def _split_sum_last_cta_kernel(
    src_ptr,
    partial_ptr,
    out_ptr,
    cnt_ptr,
    split_k,
    dim: tl.constexpr,
    accelerator_backend: tl.constexpr,
):
    group = tl.program_id(0)
    k = tl.program_id(1)
    d = tl.arange(0, dim)
    slot = (group * split_k + k) * dim + d
    val = tl.load(src_ptr + slot)
    tl.store(partial_ptr + slot, val, cache_modifier=".cg")
    if arrive_last_cta(cnt_ptr + group, split_k, accelerator_backend, reset_on_last=True):
        acc = tl.zeros([dim], dtype=tl.float32)
        for s in range(split_k):
            acc += tl.load(partial_ptr + (group * split_k + s) * dim + d, cache_modifier=".cg")
        tl.store(out_ptr + group * dim + d, acc)


def _launch_split_sum(
    src: torch.Tensor,
    partial: torch.Tensor,
    out: torch.Tensor,
    *,
    backend: str,
    is_amd: bool,
) -> torch.Tensor:
    groups, split_k, dim = src.shape
    cnt = acquire_last_cta_counters(src.device, groups)
    extra = lds_only_fence_options(True) if is_amd else {}
    with device_context(src.device):
        _split_sum_last_cta_kernel[(groups, split_k)](
            src,
            partial,
            out,
            cnt,
            split_k,
            dim=dim,
            accelerator_backend=backend,
            num_warps=4,
            **extra,
        )
    return cnt


@pytest.mark.parametrize("split_k", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("groups", [1, 16, 128])
def test_arrive_last_cta_self_reset_repeated_launches_exact_and_clean(
    split_k: int, groups: int
) -> None:
    dev, target = _require_supported_gpu()
    backend = target.backend
    dim = 128
    partial = torch.empty((groups, split_k, dim), dtype=torch.float32, device=dev)
    out = torch.empty((groups, dim), dtype=torch.float32, device=dev)

    # Run 12 consecutive launches (3 full 4-slot ring wraparounds) without any host memset.
    seen_ptrs: list[int] = []
    for step in range(12):
        src = torch.full(
            (groups, split_k, dim),
            float(step + 1),
            dtype=torch.float32,
            device=dev,
        )
        # Exercise both eager and inference_mode callers sharing the same stream pool.
        if step % 2 == 1:
            with torch.inference_mode():
                cnt = _launch_split_sum(
                    src, partial, out, backend=backend, is_amd=target.is_amd_hip
                )
        else:
            cnt = _launch_split_sum(src, partial, out, backend=backend, is_amd=target.is_amd_hip)
        seen_ptrs.append(cnt.data_ptr())
        expected = torch.full((groups, dim), float((step + 1) * split_k), device=dev)
        torch.testing.assert_close(out, expected, atol=0.0, rtol=0.0)
        assert torch.equal(cnt, torch.zeros((groups,), dtype=torch.int32, device=dev))

    # Ring rotates through 4 distinct slot pointers and wraps every 4 calls.
    assert len(set(seen_ptrs[:4])) == 4
    assert seen_ptrs[0] == seen_ptrs[4] == seen_ptrs[8]


@pytest.mark.parametrize("use_explicit_pool", [False, True])
def test_arrive_last_cta_self_reset_concurrent_graph_replays_across_streams(
    use_explicit_pool: bool,
) -> None:
    dev, target = _require_supported_gpu()
    backend = target.backend
    groups, split_k, dim = 64, 8, 128

    src_a = torch.ones((groups, split_k, dim), dtype=torch.float32, device=dev)
    src_b = torch.full((groups, split_k, dim), 2.0, dtype=torch.float32, device=dev)
    part_a = torch.empty_like(src_a)
    part_b = torch.empty_like(src_b)
    out_a = torch.empty((groups, dim), dtype=torch.float32, device=dev)
    out_b = torch.empty((groups, dim), dtype=torch.float32, device=dev)

    # Warm up Triton compilation outside capture.
    _launch_split_sum(src_a, part_a, out_a, backend=backend, is_amd=target.is_amd_hip)
    torch.cuda.synchronize(dev)

    ws_a = GraphWorkspace(dev, counter_capacity=groups) if use_explicit_pool else None
    ws_b = GraphWorkspace(dev, counter_capacity=groups) if use_explicit_pool else None

    graph_a = torch.cuda.CUDAGraph()
    ptrs_a: list[int] = []
    with ws_a if ws_a is not None else nullcontext(), torch.cuda.graph(graph_a):
        for _ in range(6):
            c = _launch_split_sum(src_a, part_a, out_a, backend=backend, is_amd=target.is_amd_hip)
            ptrs_a.append(c.data_ptr())

    graph_b = torch.cuda.CUDAGraph()
    ptrs_b: list[int] = []
    with ws_b if ws_b is not None else nullcontext(), torch.cuda.graph(graph_b):
        for _ in range(6):
            c = _launch_split_sum(src_b, part_b, out_b, backend=backend, is_amd=target.is_amd_hip)
            ptrs_b.append(c.data_ptr())

    if use_explicit_pool:
        # Each explicit workspace rotates through 4 zero-memset slots and wraps at call 5.
        assert len(set(ptrs_a[:4])) == 4
        assert ptrs_a[0] == ptrs_a[4]
        assert len(set(ptrs_b[:4])) == 4
        assert ptrs_b[0] == ptrs_b[4]
        assert set(ptrs_a).isdisjoint(set(ptrs_b))

    # Replay BOTH default-captured graphs concurrently on two separate side streams!
    s_a = torch.cuda.Stream(device=dev)
    s_b = torch.cuda.Stream(device=dev)
    for step in range(1, 21):
        with torch.cuda.stream(s_a):
            src_a.fill_(float(step))
            graph_a.replay()
        with torch.cuda.stream(s_b):
            src_b.fill_(float(step * 3))
            graph_b.replay()
        s_a.synchronize()
        s_b.synchronize()
        exp_a = torch.full((groups, dim), float(step * split_k), device=dev)
        exp_b = torch.full((groups, dim), float(step * 3 * split_k), device=dev)
        torch.testing.assert_close(out_a, exp_a, atol=0.0, rtol=0.0)
        torch.testing.assert_close(out_b, exp_b, atol=0.0, rtol=0.0)

    if ws_a is not None and ws_b is not None:
        # All 4 slots of both workspaces must be reset back to 0 after replays finish.
        with ws_a:
            for _ in range(4):
                assert torch.equal(
                    acquire_last_cta_counters(dev, groups),
                    torch.zeros((groups,), dtype=torch.int32, device=dev),
                )
        with ws_b:
            for _ in range(4):
                assert torch.equal(
                    acquire_last_cta_counters(dev, groups),
                    torch.zeros((groups,), dtype=torch.int32, device=dev),
                )


def test_arrive_last_cta_self_reset_concurrent_streams_isolated() -> None:
    dev, target = _require_supported_gpu()
    backend = target.backend
    groups, split_k, dim = 64, 8, 128

    s_a = torch.cuda.Stream(device=dev)
    s_b = torch.cuda.Stream(device=dev)
    src_a = torch.full((groups, split_k, dim), 3.0, dtype=torch.float32, device=dev)
    src_b = torch.full((groups, split_k, dim), 7.0, dtype=torch.float32, device=dev)
    part_a = torch.empty_like(src_a)
    part_b = torch.empty_like(src_b)
    out_a = torch.empty((groups, dim), dtype=torch.float32, device=dev)
    out_b = torch.empty((groups, dim), dtype=torch.float32, device=dev)

    cnt_a: torch.Tensor | None = None
    cnt_b: torch.Tensor | None = None
    for _ in range(16):
        with torch.cuda.stream(s_a):
            cnt_a = _launch_split_sum(
                src_a, part_a, out_a, backend=backend, is_amd=target.is_amd_hip
            )
        with torch.cuda.stream(s_b):
            cnt_b = _launch_split_sum(
                src_b, part_b, out_b, backend=backend, is_amd=target.is_amd_hip
            )

    s_a.synchronize()
    s_b.synchronize()
    assert cnt_a is not None
    assert cnt_b is not None
    assert cnt_a.untyped_storage().data_ptr() != cnt_b.untyped_storage().data_ptr()
    expected_a = torch.full((groups, dim), 24.0, device=dev)
    expected_b = torch.full((groups, dim), 56.0, device=dev)
    torch.testing.assert_close(out_a, expected_a, atol=0.0, rtol=0.0)
    torch.testing.assert_close(out_b, expected_b, atol=0.0, rtol=0.0)
    assert torch.equal(cnt_a, torch.zeros((groups,), dtype=torch.int32, device=dev))
    assert torch.equal(cnt_b, torch.zeros((groups,), dtype=torch.int32, device=dev))
