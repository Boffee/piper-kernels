"""Cold-DRAM CUDA-Graph benchmarks for ``top_k_top_p_sample`` and ``speculative_verify``."""

from __future__ import annotations

import argparse
from collections.abc import Callable

import torch
from triton import knobs as triton_knobs

from piper_kernels.ops import speculative_verify, top_k_top_p_sample


def _capture_launched_kernels(fn: Callable[[], object]) -> list[str]:
    launched: list[str] = []
    runtime_knobs = triton_knobs.runtime
    prev = runtime_knobs.launch_enter_hook

    def _hook(meta: object) -> None:
        get_fn = getattr(meta, "get", None)
        if callable(get_fn):
            data = get_fn()
            if isinstance(data, dict) and "name" in data:
                launched.append(str(data["name"]))

    runtime_knobs.launch_enter_hook = _hook  # type: ignore[assignment]
    try:
        fn()
    finally:
        runtime_knobs.launch_enter_hook = prev  # type: ignore[assignment]
    return launched


def _cold_pool_count(bytes_per_call: int, *, min_pool_mb: int = 320) -> int:
    """Choose ring pool length > 2.5x RTX 5090 96 MiB L2 (320 MiB) for cold-DRAM timing."""
    return max(2, (min_pool_mb * 1024 * 1024 + bytes_per_call - 1) // max(1, bytes_per_call))


def _bench_ring_us(
    fns: list[Callable[[], object]],
    *,
    warmup: int = 4,
    iters: int = 40,
    cudagraph: bool = True,
) -> float:
    n_pool = len(fns)
    for i in range(warmup):
        fns[i % n_pool]()
    torch.cuda.synchronize()
    if cudagraph:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for fn in fns:
                fn()
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        replays = max(1, (iters + n_pool - 1) // n_pool)
        start.record()
        for _ in range(replays):
            graph.replay()
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end) * 1e3 / (replays * n_pool)

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for i in range(iters):
        fns[i % n_pool]()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1e3 / iters


def _naive_pytorch_sample(
    logits: torch.Tensor,
    seen_bool: torch.Tensor,
    *,
    temperature: float,
    top_k: int,
    top_p: float,
    presence_penalty: float,
) -> torch.Tensor:
    z = logits.float()
    z = torch.where(seen_bool, z - presence_penalty, z)
    z = z / temperature
    vals, idx = torch.topk(z, top_k, dim=-1)
    probs = torch.softmax(vals, dim=-1)
    cs = torch.cumsum(probs, dim=-1) - probs
    keep = cs < top_p
    keep[:, 0] = True
    probs = torch.where(keep, probs, torch.zeros_like(probs))
    probs = probs / probs.sum(dim=-1, keepdim=True)
    picked = torch.multinomial(probs, num_samples=1).squeeze(-1)
    return idx.gather(-1, picked.unsqueeze(-1)).squeeze(-1)


def _naive_pytorch_verify_greedy(
    target_logits: torch.Tensor,
    draft_tokens: torch.Tensor,
    seen_bool: torch.Tensor,
    *,
    presence_penalty: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    z = target_logits.float()
    z = torch.where(seen_bool.unsqueeze(1), z - presence_penalty, z)
    argmax = z.argmax(dim=-1)
    matches = argmax[:, :-1] == draft_tokens
    cum_ok = torch.cumprod(matches.to(torch.int32), dim=-1)
    num_acc = cum_ok.sum(dim=-1)
    next_tok = argmax.gather(-1, num_acc.unsqueeze(-1)).squeeze(-1)
    return num_acc, next_tok


def _run_sample_bench(
    vocab_size: int, batches: list[int], *, cudagraph: bool, min_pool_mb: int
) -> None:
    dev = torch.device("cuda:0")
    mode = "cudagraph" if cudagraph else "eager"
    gpu_name = torch.cuda.get_device_name(dev)
    print(f"\n=== top_k_top_p_sample V={vocab_size} bf16 ({mode}, {gpu_name}) ===")
    print(
        f"{'B':>4s} {'Triton us':>10s} {'GB/s':>8s} "
        f"{'PyTorch us':>11s} {'Speedup':>8s}  {'Kernels'}"
    )
    packed_words = (vocab_size + 31) // 32
    for b in batches:
        bytes_per = b * (vocab_size * 2 + packed_words * 4)
        n_pool = _cold_pool_count(bytes_per, min_pool_mb=min_pool_mb)
        logits_pool = [
            torch.randn(b, vocab_size, device=dev, dtype=torch.bfloat16) for _ in range(n_pool)
        ]
        seen_packed = torch.randint(
            -(1 << 31), (1 << 31) - 1, (b, packed_words), device=dev, dtype=torch.int32
        )
        seen_bool = torch.rand(b, vocab_size, device=dev) < 0.25

        triton_fns: list[Callable[[], object]] = [
            (
                lambda x=x, sp=seen_packed: top_k_top_p_sample(
                    x,
                    temperature=0.7,
                    top_k=20,
                    top_p=0.8,
                    min_p=0.05,
                    presence_penalty=1.5,
                    seen_mask=sp,
                    seed=42,
                    pos=7,
                    return_probs=True,
                )
            )
            for x in logits_pool
        ]
        torch_fns: list[Callable[[], object]] = [
            (
                lambda x=x, sb=seen_bool: _naive_pytorch_sample(
                    x,
                    sb,
                    temperature=0.7,
                    top_k=20,
                    top_p=0.8,
                    presence_penalty=1.5,
                )
            )
            for x in logits_pool
        ]
        # Warm up and verify exact Triton kernel launches.
        triton_fns[0]()
        launched = _capture_launched_kernels(triton_fns[0])
        triton_us = _bench_ring_us(triton_fns, cudagraph=cudagraph)
        torch_us = _bench_ring_us(torch_fns, cudagraph=cudagraph)
        gb_s = bytes_per / (triton_us * 1e-6) / 1e9
        print(
            f"{b:4d} {triton_us:10.2f} {gb_s:8.1f} {torch_us:11.2f} "
            f"{torch_us / triton_us:7.2f}x  {launched}"
        )


def _run_verify_bench(
    vocab_size: int,
    shapes: list[tuple[int, int]],
    *,
    cudagraph: bool,
    min_pool_mb: int,
) -> None:
    dev = torch.device("cuda:0")
    mode = "cudagraph" if cudagraph else "eager"
    gpu_name = torch.cuda.get_device_name(dev)
    print(f"\n=== speculative_verify V={vocab_size} bf16 ({mode}, {gpu_name}) ===")
    print(
        f"{'B x K':>9s} {'Stoch us':>10s} {'Greedy us':>10s} {'GB/s':>8s} "
        f"{'PT Greedy':>10s} {'Speedup':>8s}  {'Kernels'}"
    )
    packed_words = (vocab_size + 31) // 32
    for b, k in shapes:
        bytes_per = b * (k + 1) * vocab_size * 2 + b * packed_words * 4
        n_pool = _cold_pool_count(bytes_per, min_pool_mb=min_pool_mb)
        tlog_pool = [
            torch.randn(b, k + 1, vocab_size, device=dev, dtype=torch.bfloat16)
            for _ in range(n_pool)
        ]
        dt = torch.randint(0, vocab_size, (b, k), device=dev, dtype=torch.int64)
        seen_packed = torch.randint(
            -(1 << 31), (1 << 31) - 1, (b, packed_words), device=dev, dtype=torch.int32
        )
        seen_bool = torch.rand(b, vocab_size, device=dev) < 0.25

        stoch_fns: list[Callable[[], object]] = [
            (
                lambda x=x, d=dt, sp=seen_packed: speculative_verify(
                    x,
                    d,
                    temperature=0.7,
                    top_k=20,
                    top_p=0.8,
                    presence_penalty=1.5,
                    seen_mask=sp,
                    seed=42,
                    pos=7,
                )
            )
            for x in tlog_pool
        ]
        greedy_fns: list[Callable[[], object]] = [
            (
                lambda x=x, d=dt, sp=seen_packed: speculative_verify(
                    x,
                    d,
                    temperature=0.0,
                    presence_penalty=1.5,
                    seen_mask=sp,
                )
            )
            for x in tlog_pool
        ]
        pt_fns: list[Callable[[], object]] = [
            (
                lambda x=x, d=dt, sb=seen_bool: _naive_pytorch_verify_greedy(
                    x, d, sb, presence_penalty=1.5
                )
            )
            for x in tlog_pool
        ]
        stoch_fns[0]()
        launched = _capture_launched_kernels(stoch_fns[0])
        stoch_us = _bench_ring_us(stoch_fns, cudagraph=cudagraph)
        greedy_us = _bench_ring_us(greedy_fns, cudagraph=cudagraph)
        pt_us = _bench_ring_us(pt_fns, cudagraph=cudagraph)
        gb_s = bytes_per / (stoch_us * 1e-6) / 1e9
        label = f"{b}xK{k}"
        print(
            f"{label:>9s} {stoch_us:10.2f} {greedy_us:10.2f} {gb_s:8.1f} "
            f"{pt_us:10.2f} {pt_us / greedy_us:7.2f}x  {launched}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cudagraph", action="store_true", help="Measure inside CUDA Graph replay")
    parser.add_argument(
        "--vocab", type=int, default=151936, help="Vocabulary size (e.g. 151936, 248320)"
    )
    parser.add_argument("--pool-mb", type=int, default=320, help="Cold-DRAM ring pool size in MiB")
    args = parser.parse_args()

    _run_sample_bench(
        args.vocab, [1, 2, 4, 8, 16, 32, 64], cudagraph=args.cudagraph, min_pool_mb=args.pool_mb
    )
    _run_verify_bench(
        args.vocab,
        [(1, 3), (1, 5), (4, 3), (16, 3), (32, 3), (64, 3)],
        cudagraph=args.cudagraph,
        min_pool_mb=args.pool_mb,
    )


if __name__ == "__main__":
    main()
