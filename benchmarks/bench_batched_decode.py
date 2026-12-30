"""Continuous-batching ``B=16..96`` decode/verify microbenchmarks (#607 Item 7b)."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial

import torch
from lib.microbench import (
    bench_cuda_pool_us,
    cold_pool_size,
    effective_bandwidth_gbs,
    format_launch_summary,
    last_level_cache_bytes,
    record_triton_launches,
    require_cuda_device,
    stabilize_gpu_clocks,
)

from piper_kernels.attention import ring_kv_attention
from piper_kernels.ops import candidate_selector, grouped_dynamic_conv1d

_DEFAULT_BATCHES = (1, 16, 32, 64, 96)


@dataclass(frozen=True, slots=True)
class _BenchOpts:
    dev: torch.device
    batches: tuple[int, ...]
    cudagraph: bool
    cold: bool
    target_bytes: int
    min_calls: int

    def pool_len(self, bytes_per_slot: int) -> int:
        return cold_pool_size(bytes_per_slot, self.target_bytes, min_pool=2) if self.cold else 1

    def bf16(self, gen: torch.Generator, shape: tuple[int, ...]) -> torch.Tensor:
        return torch.randn(shape, generator=gen, device=self.dev, dtype=torch.bfloat16)

    def run_row(
        self, batch: int, label: str, bytes_per_slot: int, fns: Sequence[Callable[[], object]]
    ) -> None:
        ring: Sequence[Callable[[], object]] = list(fns) * 16 if not self.cold else fns
        warmup = 1 if len(ring) >= 32 else 4
        passes = max(2, (self.min_calls + len(ring) - 1) // len(ring))
        with torch.inference_mode():
            launches = record_triton_launches(fns[0], sync=True)
            us = bench_cuda_pool_us(
                ring, warmup_passes=warmup, passes=passes, cudagraph=self.cudagraph
            )
        gbs = effective_bandwidth_gbs(bytes_per_slot, us)
        print(f"B={batch:<2d} {label:35s} {us:8.2f} {gbs:8.0f}  {format_launch_summary(launches)}")


def _print_section(title: str) -> None:
    print(f"\n=== {title} ===")
    print(f"{'Case':40s} {'us':>8s} {'GB/s':>8s}  Launches")


def _bench_ring_kv(opts: _BenchOpts) -> None:
    _print_section("ring_kv_attention (BF16, Hq=32, Hkv=4)")
    hq, hkv = 32, 4
    cases = (
        ("D=64  sq=4 cap=512", 4, 64, 512, 0),
        ("D=64  sq=8 cap=512", 8, 64, 512, 0),
        ("D=128 sq=1 cap=512", 1, 128, 512, 0),
        ("D=128 sq=4 cap=512", 4, 128, 512, 0),
        ("D=128 sq=8 cap=512", 8, 128, 512, 0),
        ("D=128 sq=4 cap=1024 +ex8", 4, 128, 1024, 8),
        ("D=128 sq=4 cap=2048", 4, 128, 2048, 0),
        ("D=256 sq=4 cap=512", 4, 256, 512, 0),
        ("D=256 sq=8 cap=512", 8, 256, 512, 0),
    )
    for label, sq, d, cap, extra in cases:
        for b in opts.batches:
            bps = 2 * b * (cap + extra) * hkv * d * 2 + 2 * b * sq * hq * d * 2
            n = opts.pool_len(bps)
            gen = torch.Generator(device=opts.dev).manual_seed(100 + b * 7 + d)
            q = opts.bf16(gen, (n, b, sq, hq, d))
            kc = opts.bf16(gen, (n, b, cap, hkv, d))
            vc = opts.bf16(gen, (n, b, cap, hkv, d))
            cl = torch.full((b,), cap + 17, device=opts.dev, dtype=torch.int32)
            ke = opts.bf16(gen, (n, b, extra, hkv, d)) if extra else None
            ve = opts.bf16(gen, (n, b, extra, hkv, d)) if extra else None
            fns = [
                partial(
                    ring_kv_attention,
                    q[s],
                    kc[s],
                    vc[s],
                    cl,
                    k_extra=None if ke is None else ke[s],
                    v_extra=None if ve is None else ve[s],
                )
                for s in range(n)
            ]
            opts.run_row(b, label, bps, fns)


def _bench_dynamic_conv(opts: _BenchOpts) -> None:
    _print_section("grouped_dynamic_conv1d (BF16, C=2048, K=4, groups=64)")
    channels, k_size, groups = 2048, 4, 64
    for sq in (4, 16):
        for b in opts.batches:
            bps = (2 * b * sq * channels + b * sq * k_size * groups + k_size * channels) * 2
            n = opts.pool_len(bps)
            gen = torch.Generator(device=opts.dev).manual_seed(200 + b * 13 + sq)
            x = opts.bf16(gen, (n, b, sq, channels))
            w = opts.bf16(gen, (n, k_size, channels))
            dw = opts.bf16(gen, (n, b, sq, k_size, groups))
            fns = [partial(grouped_dynamic_conv1d, x[s], w[s], dw[s]) for s in range(n)]
            opts.run_row(b, f"sq={sq}", bps, fns)


def _bench_candidate_selector(opts: _BenchOpts) -> None:
    _print_section("candidate_selector (BF16, S=16, V=131072)")
    seq_len, vocab = 16, 131072
    for k_slots, rank in ((32, 64), (64, 128)):
        n_cb = opts.pool_len(2 * vocab * rank * 2)
        cb_gen = torch.Generator(device=opts.dev).manual_seed(300 + k_slots * 7 + rank)
        pred_cbs = opts.bf16(cb_gen, (n_cb, vocab, rank))
        succ_cbs = opts.bf16(cb_gen, (n_cb, vocab, rank))
        for b in opts.batches:
            bps = (
                b * seq_len * k_slots * (8 + 2)
                + b * seq_len * rank * 2
                + b * seq_len * (k_slots + 1) * rank * 2
            )
            n = opts.pool_len(bps)
            gen = torch.Generator(device=opts.dev).manual_seed(400 + b * 17 + k_slots)
            cid = torch.randint(
                0,
                vocab,
                (n, b, seq_len, k_slots),
                generator=gen,
                device=opts.dev,
                dtype=torch.int64,
            )
            csc = opts.bf16(gen, (n, b, seq_len, k_slots))
            qry = opts.bf16(gen, (n, b, seq_len, rank))
            prv = torch.randint(0, vocab, (n, b), generator=gen, device=opts.dev, dtype=torch.int64)
            fns = [
                partial(
                    candidate_selector,
                    cid[s],
                    csc[s],
                    qry[s],
                    prv[s],
                    pred_cbs[s % n_cb],
                    succ_cbs[s % n_cb],
                )
                for s in range(n)
            ]
            opts.run_row(b, f"K={k_slots} R={rank}", bps, fns)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--batches",
        type=int,
        nargs="+",
        default=list(_DEFAULT_BATCHES),
        help="Batch sizes to benchmark (default: 1 16 32 64 96)",
    )
    parser.add_argument("--cudagraph", action="store_true", help="Time inside a CUDA/HIP Graph")
    parser.add_argument("--warm", action="store_true", help="Use warm-L2 single-slot inputs")
    parser.add_argument(
        "--min-calls",
        type=int,
        default=80,
        help="Minimum timed calls per case, rounded up to full pool passes (default: 80)",
    )
    parser.add_argument(
        "--ops",
        nargs="+",
        choices=("ring_kv", "dynamic_conv", "candidate_selector"),
        default=["ring_kv", "dynamic_conv", "candidate_selector"],
    )
    args = parser.parse_args(argv)
    if args.min_calls <= 0:
        parser.error("--min-calls must be positive")

    dev = require_cuda_device("bench_batched_decode.py")
    stabilize_gpu_clocks(dev)
    llc = last_level_cache_bytes(dev)
    cold = not args.warm
    mode = f"{'cudagraph' if args.cudagraph else 'eager'}, {'cold' if cold else 'warm'}"
    print(f"Device: {torch.cuda.get_device_name(dev)} ({mode}, LLC≈{llc // (1024 * 1024)} MiB)")

    opts = _BenchOpts(
        dev=dev,
        batches=tuple(args.batches),
        cudagraph=args.cudagraph,
        cold=cold,
        target_bytes=int(llc * 2.5) if cold else 0,
        min_calls=args.min_calls,
    )
    runners = {
        "ring_kv": _bench_ring_kv,
        "dynamic_conv": _bench_dynamic_conv,
        "candidate_selector": _bench_candidate_selector,
    }
    for op in args.ops:
        runners[op](opts)


if __name__ == "__main__":
    main()
