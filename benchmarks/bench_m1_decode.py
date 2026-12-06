"""Cold-DRAM ``--cudagraph`` benchmarks for M=1 decode operators (tracking issue #543)."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, cast

import torch
from triton import knobs as triton_knobs

from piper_kernels.ops import MoERouterScoring, moe_router

_MIB = 1024 * 1024


@dataclass(frozen=True, slots=True)
class _RouterCase:
    label: str
    num_experts: int
    hidden_size: int
    top_k: int
    x_dtype: torch.dtype
    w_dtype: torch.dtype
    scoring: MoERouterScoring = "softmax"
    has_bias: bool = False
    has_corr: bool = False
    num_shared: int = 0
    has_shared_gate: bool = False


_ROUTER_CASES: tuple[_RouterCase, ...] = (
    _RouterCase(
        "E256 H2048 k8 bf16 + 1sg (Qwen4)",
        256,
        2048,
        8,
        torch.bfloat16,
        torch.bfloat16,
        num_shared=1,
        has_shared_gate=True,
    ),
    _RouterCase(
        "E256 H2048 k8 fp32w + 1sg (Qwen4)",
        256,
        2048,
        8,
        torch.bfloat16,
        torch.float32,
        num_shared=1,
        has_shared_gate=True,
    ),
    _RouterCase(
        "E256 H2048 k8 bf16 routed-only",
        256,
        2048,
        8,
        torch.bfloat16,
        torch.bfloat16,
    ),
    _RouterCase(
        "E128 H2048 k8 bf16 (Qwen3-MoE)",
        128,
        2048,
        8,
        torch.bfloat16,
        torch.bfloat16,
    ),
    _RouterCase(
        "E256 H4096 k8 bf16 + 1sg",
        256,
        4096,
        8,
        torch.bfloat16,
        torch.bfloat16,
        num_shared=1,
        has_shared_gate=True,
    ),
    _RouterCase(
        "E256 H7168 k8 bf16 sig+corr (DS-V3)",
        256,
        7168,
        8,
        torch.bfloat16,
        torch.bfloat16,
        scoring="sigmoid",
        has_corr=True,
    ),
    _RouterCase(
        "E512 H2048 k10 bf16 + 1sg",
        512,
        2048,
        10,
        torch.bfloat16,
        torch.bfloat16,
        num_shared=1,
        has_shared_gate=True,
    ),
    _RouterCase(
        "E160 H2048 k6 bf16 non-pow2",
        160,
        2048,
        6,
        torch.bfloat16,
        torch.bfloat16,
        has_bias=True,
    ),
)


def _last_level_cache_bytes(device: torch.device) -> int:
    """Estimate last-level cache bytes (including RDNA4 Infinity Cache) for cold-DRAM sizing."""
    props = torch.cuda.get_device_properties(device)
    reported_l2 = int(getattr(props, "L2_cache_size", 0))
    if getattr(torch.version, "hip", None) is not None:
        arch = str(getattr(props, "gcnArchName", "")).lower().partition(":")[0]
        if arch == "gfx1201":
            return max(reported_l2, 64 * _MIB)
        if arch == "gfx1200":
            return max(reported_l2, 32 * _MIB)
        return max(reported_l2, 64 * _MIB)
    major, minor = torch.cuda.get_device_capability(device)
    if (major, minor) == (12, 0):
        return max(reported_l2, 96 * _MIB)
    return max(reported_l2, 64 * _MIB)


@contextmanager
def _capture_triton_launches() -> Iterator[list[str]]:
    """Record Triton kernel names launched inside the block."""
    launched: list[str] = []
    runtime_knobs = cast(Any, triton_knobs.runtime)
    prev_hook = runtime_knobs.launch_enter_hook

    def _hook(meta: object) -> None:
        get_fn = getattr(meta, "get", None)
        if callable(get_fn):
            data = get_fn()
            if isinstance(data, dict) and "name" in data:
                launched.append(str(data["name"]))

    runtime_knobs.launch_enter_hook = _hook
    try:
        yield launched
    finally:
        runtime_knobs.launch_enter_hook = prev_hook


def _stabilize_gpu_clocks(device: torch.device) -> None:
    """Run a brief GEMM warmup so dynamic GPU clocks settle before timing small ops."""
    probe = torch.randn(2048, 2048, device=device, dtype=torch.bfloat16)
    for _ in range(25):
        probe = probe @ probe
    torch.cuda.synchronize()
    del probe


def _bench_pool_us(
    fns: list[Callable[[], object]],
    *,
    warmup: int = 8,
    iters: int = 40,
    cudagraph: bool = False,
) -> float:
    """Measure mean per-call latency in microseconds across a rotating cold-weight pool."""
    pool_len = len(fns)
    for _ in range(warmup):
        for fn in fns:
            fn()
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    if cudagraph:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for fn in fns:
                fn()
        torch.cuda.synchronize()
        graph.replay()
        torch.cuda.synchronize()
        start.record()
        for _ in range(iters):
            graph.replay()
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end) * 1e3 / (iters * pool_len)

    start.record()
    for _ in range(iters):
        for fn in fns:
            fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1e3 / (iters * pool_len)


def _make_router_call(
    x: torch.Tensor,
    w: torch.Tensor,
    sw: torch.Tensor | None,
    bias: torch.Tensor | None,
    corr: torch.Tensor | None,
    case: _RouterCase,
) -> Callable[[], object]:
    num_shared = case.num_shared if case.num_shared > 0 else None
    return lambda: moe_router(
        x,
        w,
        top_k=case.top_k,
        bias=bias,
        scoring=case.scoring,
        renormalize=True,
        correction_bias=corr,
        num_shared_experts=num_shared,
        shared_gate_weight=sw,
    )


def _bench_moe_router(
    device: torch.device,
    *,
    cudagraph: bool,
    cold: bool,
    cache_mult: float,
    iters: int,
) -> None:
    llc_bytes = _last_level_cache_bytes(device)
    target_pool_bytes = int(llc_bytes * cache_mult) if cold else 0
    mode = f"{'cudagraph' if cudagraph else 'eager'}, {'cold' if cold else 'warm'}"
    print(
        f"\n=== moe_router M=1 ({mode}, LLC={llc_bytes // _MIB} MiB, "
        f"target_pool={target_pool_bytes // _MIB} MiB, {torch.cuda.get_device_name(device)}) ==="
    )
    print(
        f"{'Workload':44s} {'Pool':>4s} {'Bytes/call':>10s} "
        f"{'us':>8s} {'GB/s':>8s}  {'Launched kernels'}"
    )

    for case in _ROUTER_CASES:
        sg_rows = case.num_shared if case.has_shared_gate else 0
        w_bytes = (case.num_experts + sg_rows) * case.hidden_size * case.w_dtype.itemsize
        x_bytes = case.hidden_size * case.x_dtype.itemsize
        extra_bytes = (case.num_experts * 4 if case.has_bias else 0) + (
            case.num_experts * 4 if case.has_corr else 0
        )
        out_bytes = (case.top_k + case.num_shared) * 8
        total_bytes = w_bytes + x_bytes + extra_bytes + out_bytes
        pool_size = max(1, (target_pool_bytes + w_bytes - 1) // w_bytes) if cold else 16
        alloc_count = pool_size if cold else 1
        scale = case.hidden_size**-0.5

        x = torch.randn(1, case.hidden_size, device=device, dtype=case.x_dtype)
        w_pool = [
            torch.randn(case.num_experts, case.hidden_size, device=device, dtype=case.w_dtype)
            * scale
            for _ in range(alloc_count)
        ]
        sw_pool = (
            [
                torch.randn(sg_rows, case.hidden_size, device=device, dtype=case.w_dtype) * scale
                for _ in range(alloc_count)
            ]
            if case.has_shared_gate
            else None
        )
        bias = (
            torch.randn(case.num_experts, device=device, dtype=torch.float32) * 0.1
            if case.has_bias
            else None
        )
        corr = (
            torch.randn(case.num_experts, device=device, dtype=torch.float32) * 0.1
            if case.has_corr
            else None
        )

        fns = [
            _make_router_call(
                x,
                w_pool[idx if cold else 0],
                None if sw_pool is None else sw_pool[idx if cold else 0],
                bias,
                corr,
                case,
            )
            for idx in range(pool_size)
        ]

        with torch.inference_mode():
            fns[0]()
            torch.cuda.synchronize()
            with _capture_triton_launches() as launched:
                fns[0]()
                torch.cuda.synchronize()
            us = _bench_pool_us(fns, warmup=4, iters=iters, cudagraph=cudagraph)

        bw_gbs = total_bytes / (us * 1e-6) / 1e9
        kernel_summary = f"{len(launched)}x [{', '.join(launched)}]"
        print(
            f"{case.label:44s} {pool_size:4d} {total_bytes / _MIB:8.2f}MB "
            f"{us:8.2f} {bw_gbs:8.1f}  {kernel_summary}"
        )
        del w_pool, sw_pool, fns


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--op",
        choices=("all", "moe_router"),
        default="all",
        help="operator subset to benchmark",
    )
    parser.add_argument("--cudagraph", action="store_true", help="replay inside a CUDA/HIP Graph")
    parser.add_argument("--warm", action="store_true", help="reuse one weight copy (warm cache)")
    parser.add_argument(
        "--cache-mult",
        type=float,
        default=3.0,
        help="cold weight pool size as a multiple of last-level cache (default: 3.0)",
    )
    parser.add_argument("--iters", type=int, default=40, help="outer measurement iterations")
    args = parser.parse_args(argv)

    if not torch.cuda.is_available():
        raise SystemExit("CUDA/ROCm GPU required")
    device = torch.device("cuda", torch.cuda.current_device())
    _stabilize_gpu_clocks(device)

    if args.op in ("all", "moe_router"):
        _bench_moe_router(
            device,
            cudagraph=args.cudagraph,
            cold=not args.warm,
            cache_mult=args.cache_mult,
            iters=args.iters,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
