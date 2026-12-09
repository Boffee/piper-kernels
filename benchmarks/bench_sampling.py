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


def _make_confident_logits(
    shape: tuple[int, ...], *, device: torch.device, multi_winner: bool = False
) -> torch.Tensor:
    """Synthesize realistic sharp LLM logits (>15.75-nat gap past top few tokens)."""
    x = torch.randn(*shape, device=device, dtype=torch.bfloat16) * 1.8
    x[..., 0] = 26.0
    runners = [25.6, 25.2, 24.5] if multi_winner else [22.0, 19.0, 16.0, 13.0, 10.0]
    x[..., 1 : 1 + len(runners)] = torch.tensor(runners, device=device, dtype=torch.bfloat16)
    return x


def _run_regime_bench(vocab_size: int, *, cudagraph: bool, min_pool_mb: int) -> None:
    """Benchmark realistic confident LLM logits (#625) and forced/mixed fallbacks (#626)."""
    dev = torch.device("cuda:0")
    mode = "cudagraph" if cudagraph else "eager"
    gpu_name = torch.cuda.get_device_name(dev)
    print(f"\n=== Confident-LLM & Fallback Regimes V={vocab_size} bf16 ({mode}, {gpu_name}) ===")
    print(f"{'Case':48s} {'B=1 us':>10s} {'B=64 us':>10s}")

    def _bench_case(
        b: int,
        make_x: Callable[[int], torch.Tensor],
        call: Callable[[torch.Tensor], object],
    ) -> float:
        bytes_per = b * vocab_size * 2
        n_pool = _cold_pool_count(bytes_per, min_pool_mb=min_pool_mb)
        pool = [make_x(b) for _ in range(n_pool)]
        fns: list[Callable[[], object]] = [(lambda x=x: call(x)) for x in pool]
        fns[0]()
        return _bench_ring_us(fns, cudagraph=cudagraph, iters=20)

    cases: list[tuple[str, Callable[[int], torch.Tensor], Callable[[torch.Tensor], object]]] = [
        (
            "confident 1-hot (T=0.7, k=20, p=0.8, mp=0.05)",
            lambda b: _make_confident_logits((b, vocab_size), device=dev, multi_winner=False),
            lambda x: top_k_top_p_sample(
                x, temperature=0.7, top_k=20, top_p=0.8, min_p=0.05, seed=42, pos=0
            ),
        ),
        (
            "confident multi (T=0.7, k=20, p=0.8, mp=0.05)",
            lambda b: _make_confident_logits((b, vocab_size), device=dev, multi_winner=True),
            lambda x: top_k_top_p_sample(
                x, temperature=0.7, top_k=20, top_p=0.8, min_p=0.05, seed=42, pos=0
            ),
        ),
        (
            "confident multi (T=1.0, k=None, p=0.95)",
            lambda b: _make_confident_logits((b, vocab_size), device=dev, multi_winner=True),
            lambda x: top_k_top_p_sample(
                x, temperature=1.0, top_k=None, top_p=0.95, seed=42, pos=0
            ),
        ),
        (
            "confident multi (T=0.7, k=100, p=0.8, mp=0.05)",
            lambda b: _make_confident_logits((b, vocab_size), device=dev, multi_winner=True),
            lambda x: top_k_top_p_sample(
                x, temperature=0.7, top_k=100, top_p=0.8, min_p=0.05, seed=42, pos=0
            ),
        ),
        (
            "confident pure top_k (T=0.7, k=20, p=1.0)",
            lambda b: _make_confident_logits((b, vocab_size), device=dev, multi_winner=False),
            lambda x: top_k_top_p_sample(x, temperature=0.7, top_k=20, top_p=1.0, seed=42, pos=0),
        ),
        (
            "flat fallback (T=1.5, k=100, p=0.98)",
            lambda b: torch.randn(b, vocab_size, device=dev, dtype=torch.bfloat16) * 0.5,
            lambda x: top_k_top_p_sample(x, temperature=1.5, top_k=100, top_p=0.98, seed=42, pos=0),
        ),
        (
            "flat fallback (T=1.0, k=None, p=0.95)",
            lambda b: torch.randn(b, vocab_size, device=dev, dtype=torch.bfloat16) * 0.5,
            lambda x: top_k_top_p_sample(
                x, temperature=1.0, top_k=None, top_p=0.95, seed=42, pos=0
            ),
        ),
    ]
    for label, make_x, call in cases:
        t1 = _bench_case(1, make_x, call)
        t64 = _bench_case(64, make_x, call)
        print(f"{label:48s} {t1:10.2f} {t64:10.2f}")

    # Mixed B=64 continuous batch: 63 fast-path rows + 1 flat k=100 poison row (#626).
    tk_mix = torch.full((64,), 20, device=dev, dtype=torch.int32)
    tk_mix[0] = 100
    tp_mix = torch.full((64,), 0.8, device=dev, dtype=torch.float32)
    tp_mix[0] = 0.98
    t_mix = torch.full((64,), 0.7, device=dev, dtype=torch.float32)
    t_mix[0] = 1.5

    def _make_mixed(b: int) -> torch.Tensor:
        x = torch.randn(b, vocab_size, device=dev, dtype=torch.bfloat16)
        x[0] = torch.randn(vocab_size, device=dev, dtype=torch.bfloat16) * 0.5
        return x

    t_poison = _bench_case(
        64,
        _make_mixed,
        lambda x: top_k_top_p_sample(
            x, temperature=t_mix, top_k=tk_mix, top_p=tp_mix, seed=42, pos=0
        ),
    )
    print(f"{'mixed B=64 (63 fast + 1 k=100 poison)':48s} {'-':>10s} {t_poison:10.2f}")

    # speculative_verify 64xK3 confident (#625) and flat k=100 fallback (#626).
    dt = torch.zeros(64, 3, device=dev, dtype=torch.int64)
    n_vpool = _cold_pool_count(64 * 4 * vocab_size * 2, min_pool_mb=min_pool_mb)
    v_conf_pool = [
        _make_confident_logits((64, 4, vocab_size), device=dev, multi_winner=True)
        for _ in range(n_vpool)
    ]
    v_flat_pool = [
        torch.randn(64, 4, vocab_size, device=dev, dtype=torch.bfloat16) * 0.5
        for _ in range(n_vpool)
    ]
    v_conf_fns: list[Callable[[], object]] = [
        (
            lambda x=x: speculative_verify(
                x, dt, temperature=0.8, top_k=20, top_p=0.9, seed=42, pos=0
            )
        )
        for x in v_conf_pool
    ]
    v_flat_fns: list[Callable[[], object]] = [
        (
            lambda x=x: speculative_verify(
                x, dt, temperature=1.5, top_k=100, top_p=0.98, seed=42, pos=0
            )
        )
        for x in v_flat_pool
    ]
    v_conf_fns[0]()
    v_flat_fns[0]()
    tv_conf = _bench_ring_us(v_conf_fns, cudagraph=cudagraph, iters=12)
    tv_flat = _bench_ring_us(v_flat_fns, cudagraph=cudagraph, iters=12)
    print(f"{'verify 64xK3 confident (T=0.8, k=20, p=0.9)':48s} {'-':>10s} {tv_conf:10.2f}")
    print(f"{'verify 64xK3 flat fb (T=1.5, k=100, p=0.98)':48s} {'-':>10s} {tv_flat:10.2f}")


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
    _run_regime_bench(args.vocab, cudagraph=args.cudagraph, min_pool_mb=args.pool_mb)


if __name__ == "__main__":
    main()
