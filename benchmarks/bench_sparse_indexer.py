"""Benchmarks for sparse indexer scoring, top-k, and key compression on Qwen4 and DSA shapes."""

from __future__ import annotations

import argparse
from collections.abc import Callable

import torch
from triton import knobs as triton_knobs

from piper_kernels.attention import (
    SparseIndexerKeyCache,
    sparse_indexer_topk,
    update_sparse_indexer_keys_,
)


def _bench_us(
    fn: Callable[[], object],
    *,
    warmup: int = 10,
    iters: int = 40,
    cudagraph: bool = False,
) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    if cudagraph:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fn()
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            graph.replay()
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end) * 1e3 / iters
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1e3 / iters


def _naive_pytorch_topk(
    q: torch.Tensor,
    k: torch.Tensor,
    top_k: int,
    *,
    head_weights: torch.Tensor | None,
    scale: float,
) -> torch.Tensor:
    scores = torch.matmul(q.float(), k.float().transpose(-1, -2).unsqueeze(1))
    scores = torch.relu(scores * scale)
    if head_weights is not None:
        scores = (scores * head_weights.float().unsqueeze(-1)).sum(dim=-2)
    else:
        scores = scores.sum(dim=-2)
    return scores.topk(min(top_k, k.shape[1]), dim=-1).indices


def _bench_indexer_suite(
    dtype: torch.dtype, *, key_dtype: torch.dtype | None = None, cudagraph: bool = False
) -> None:
    dev = torch.device("cuda:0")
    resolved_key_dtype = dtype if key_dtype is None else key_dtype
    mode = "cudagraph" if cudagraph else "eager"
    dtype_label = (
        f"q={dtype}, k={resolved_key_dtype}" if resolved_key_dtype != dtype else f"{dtype}"
    )
    print(
        f"\n=== sparse_indexer_topk ({dtype_label}, {mode}, {torch.cuda.get_device_name(dev)}) ==="
    )
    header = (
        f"{'Workload':42s} {'Q':>5s} {'K_blk':>7s} "
        f"{'Triton us':>10s} {'Naive us':>10s} {'Speedup':>8s}"
    )
    print(header)

    cases: list[tuple[str, int, int, int, int, bool, int, int]] = []
    for ctx_label, ctx_tok in (("8K", 8192), ("64K", 65536), ("256K", 262144), ("1M", 1048576)):
        cases.extend(
            [
                (f"FlashNext dec {ctx_label} (H4 D128)", 4, 128, 4, 512, False, ctx_tok, 1),
                (f"Qwen4-MoE dec {ctx_label} (H4 D256)", 4, 256, 4, 512, False, ctx_tok, 1),
                (f"Qwen4-Dns dec {ctx_label} (H16 D256)", 16, 256, 4, 512, False, ctx_tok, 1),
                (f"Qwen4-Dns MTP {ctx_label} (H16 D256)", 16, 256, 4, 512, False, ctx_tok, 4),
            ]
        )

    for ctx_label, ctx_tok in (("8K", 8192), ("64K", 65536), ("256K", 262144), ("1M", 1048576)):
        cases.extend(
            [
                (f"FlashNext pre {ctx_label} (H4 D128)", 4, 128, 4, 512, False, ctx_tok, 512),
                (f"Qwen4-MoE pre {ctx_label} (H4 D256)", 4, 256, 4, 512, False, ctx_tok, 512),
                (f"Qwen4-Dns pre {ctx_label} (H16 D256)", 16, 256, 4, 512, False, ctx_tok, 512),
            ]
        )

    for ctx_label, ctx_tok in (("8K", 8192), ("64K", 65536), ("256K", 262144)):
        cases.extend(
            [
                (f"DSA dec {ctx_label} (H32 D128 k1)", 32, 128, 1, 2048, True, ctx_tok, 1),
                (f"DSA dec {ctx_label} (H64 D128 k1)", 64, 128, 1, 2048, True, ctx_tok, 1),
                (f"DSA pre {ctx_label} (H32 D128 k1)", 32, 128, 1, 2048, True, ctx_tok, 256),
            ]
        )

    for label, h_idx, d_idx, k_group, top_k, weighted, ctx_tok, seq_q in cases:
        k_blocks = ctx_tok // k_group
        q = torch.randn((1, seq_q, h_idx, d_idx), device=dev, dtype=dtype)
        if resolved_key_dtype is torch.int8:
            k_raw = torch.randn((1, k_blocks, d_idx), device=dev, dtype=torch.float32)
            k_scales: torch.Tensor | None = k_raw.abs().amax(dim=-1).clamp_min(1e-6) / 127.0
            k = (k_raw / k_scales.unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8)
            k_naive = k.to(torch.float32) * k_scales.unsqueeze(-1)
            del k_raw
        else:
            k = torch.randn((1, k_blocks, d_idx), device=dev, dtype=resolved_key_dtype)
            k_scales = None
            k_naive = k
        w = torch.randn((1, seq_q, h_idx), device=dev, dtype=torch.float32) if weighted else None
        q_off = ctx_tok - seq_q
        scale = d_idx**-0.5

        with torch.inference_mode():
            triton_us = _bench_us(
                lambda q_=q, k_=k, ks_=k_scales, tk_=top_k, w_=w, kg_=k_group, qo_=q_off: (
                    sparse_indexer_topk(
                        q_,
                        k_,
                        tk_,
                        head_weights=w_,
                        k_group=kg_,
                        is_causal=True,
                        query_offset=qo_,
                        key_scales=ks_,
                    )
                ),
                warmup=5,
                iters=20 if seq_q <= 4 else 10,
                cudagraph=cudagraph,
            )

            # Skip naive baseline when intermediate [1, Q, H, K_blocks] FP32 exceeds 1 GiB.
            naive_bytes = seq_q * h_idx * k_blocks * 4
            if naive_bytes <= 1024 * 1024 * 1024:
                naive_us = _bench_us(
                    lambda q_=q, k_=k_naive, tk_=top_k, w_=w, sc_=scale: _naive_pytorch_topk(
                        q_, k_, tk_, head_weights=w_, scale=sc_
                    ),
                    warmup=3,
                    iters=10,
                    cudagraph=cudagraph,
                )
                naive_str = f"{naive_us:10.1f}"
                spd_str = f"{naive_us / triton_us:7.2f}x"
            else:
                naive_str = f"{'OOM/' + str(naive_bytes // (1024**3)) + 'GB':>10s}"
                spd_str = "    N/A"

        print(f"{label:42s} {seq_q:5d} {k_blocks:7d} {triton_us:10.1f} {naive_str} {spd_str}")


def _bench_key_compression(
    dtype: torch.dtype, *, cache_dtype: torch.dtype | None = None, cudagraph: bool = False
) -> None:
    dev = torch.device("cuda:0")
    resolved_cache_dtype = dtype if cache_dtype is None else cache_dtype
    mode = "cudagraph" if cudagraph else "eager"
    dtype_label = (
        f"raw={dtype}, cache={resolved_cache_dtype}"
        if resolved_cache_dtype != dtype
        else f"{dtype}"
    )
    print(
        f"\n=== update_sparse_indexer_keys_ ({dtype_label}, {mode}, "
        "pool->norm->group-start RoPE) ==="
    )
    print(
        f"{'Workload':44s} {'kg':>3s} {'S':>6s} {'D':>4s} "
        f"{'commit':>6s} {'#k':>3s} {'Triton us':>10s}"
    )
    workloads: tuple[tuple[str, int, int, int, int, bool], ...] = (
        ("Decode S=1  (D128, full RoPE)", 4, 1, 128, 128, True),
        ("Decode S=1  (D256, partial RoPE64)", 4, 1, 256, 64, True),
        ("MTP    S=2  (D256, partial RoPE64)", 4, 2, 256, 64, False),
        ("MTP    S=2  (D256, partial RoPE64)", 4, 2, 256, 64, True),
        ("MTP    S=3  (D256, partial RoPE64)", 4, 3, 256, 64, False),
        ("MTP    S=3  (D256, partial RoPE64)", 4, 3, 256, 64, True),
        ("MTP    S=4  (D256, partial RoPE64)", 4, 4, 256, 64, False),
        ("MTP    S=4  (D256, partial RoPE64)", 4, 4, 256, 64, True),
        ("MTP    S=5  (D256, partial RoPE64)", 4, 5, 256, 64, False),
        ("MTP    S=5  (D256, partial RoPE64)", 4, 5, 256, 64, True),
        ("MTP    S=6  (D256, partial RoPE64)", 4, 6, 256, 64, False),
        ("MTP    S=6  (D256, partial RoPE64)", 4, 6, 256, 64, True),
        ("DSA    S=6  (D128, full RoPE)", 1, 6, 128, 128, False),
        ("DSA    S=6  (D128, full RoPE)", 1, 6, 128, 128, True),
        ("Prefill 8K  (D128, full RoPE)", 4, 8192, 128, 128, True),
        ("Prefill 8K  (D256, full RoPE)", 4, 8192, 256, 256, True),
        ("Prefill 64K (D256, full RoPE)", 4, 65536, 256, 256, True),
        ("Prefill 256K(D256, full RoPE)", 4, 262144, 256, 256, True),
    )
    for label, k_group, seq_len, d_idx, rope_dim, commit in workloads:
        is_small_decode = seq_len <= 16
        max_blocks = 65536 if (is_small_decode and commit) else max(64, (seq_len // k_group) + 16)
        cache = SparseIndexerKeyCache.empty(
            1,
            max_blocks,
            d_idx,
            k_group=k_group,
            rope_dim=rope_dim,
            dtype=resolved_cache_dtype,
            tail_dtype=dtype,
            device=dev,
        )
        if is_small_decode and not commit:
            cache.num_tokens.fill_(13)
        raw = torch.randn((1, seq_len, d_idx), device=dev, dtype=dtype)
        cos = torch.randn((1, seq_len, rope_dim), device=dev, dtype=dtype)
        sin = torch.randn((1, seq_len, rope_dim), device=dev, dtype=dtype)
        nw = torch.randn((d_idx,), device=dev, dtype=dtype)

        def run_step(
            raw_: torch.Tensor = raw,
            cache_: SparseIndexerKeyCache = cache,
            cos_: torch.Tensor = cos,
            sin_: torch.Tensor = sin,
            nw_: torch.Tensor = nw,
            commit_: bool = commit,
            reset_: bool = not is_small_decode,
        ) -> torch.Tensor:
            if reset_:
                cache_.reset_()
            return update_sparse_indexer_keys_(
                raw_, cache_, cos=cos_, sin=sin_, norm_weight=nw_, commit=commit_
            )

        launched: list[str] = []

        def _on_launch(metadata: object, out: list[str] = launched) -> None:
            get_fn = getattr(metadata, "get", None)
            data = get_fn() if callable(get_fn) else None
            if isinstance(data, dict) and "name" in data:
                out.append(str(data["name"]))

        with torch.inference_mode():
            run_step()
            torch.cuda.synchronize()
            triton_knobs.runtime.launch_enter_hook.add(_on_launch)
            try:
                run_step()
            finally:
                triton_knobs.runtime.launch_enter_hook.remove(_on_launch)
            us = _bench_us(run_step, warmup=5, iters=30, cudagraph=cudagraph)
        print(
            f"{label:44s} {k_group:3d} {seq_len:6d} {d_idx:4d} {commit!s:>6s} "
            f"{len(launched):3d} {us:10.2f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dtype", choices=("bf16", "fp16", "fp32", "int8"), default="bf16")
    parser.add_argument(
        "--cudagraph",
        action="store_true",
        help="Time replayed CUDA Graphs instead of eager host launches.",
    )
    args = parser.parse_args()
    if args.dtype == "int8":
        _bench_indexer_suite(torch.bfloat16, key_dtype=torch.int8, cudagraph=args.cudagraph)
        _bench_key_compression(torch.bfloat16, cache_dtype=torch.int8, cudagraph=args.cudagraph)
    else:
        dtype_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
        dtype = dtype_map[args.dtype]
        _bench_indexer_suite(dtype, cudagraph=args.cudagraph)
        _bench_key_compression(dtype, cudagraph=args.cudagraph)


if __name__ == "__main__":
    main()
