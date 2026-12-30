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
    passes: int

    def pool_len(self, bytes_per_slot: int, *, max_pool: int) -> int:
        return (
            cold_pool_size(bytes_per_slot, self.target_bytes, max_pool=max_pool) if self.cold else 1
        )

    def run_row(
        self, batch: int, label: str, bytes_per_slot: int, fns: Sequence[Callable[[], object]]
    ) -> None:
        with torch.inference_mode():
            launches = record_triton_launches(fns[0], sync=True)
            us = bench_cuda_pool_us(fns, passes=self.passes, cudagraph=self.cudagraph)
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
            fns: list[Callable[[], object]] = []
            for s in range(opts.pool_len(bps, max_pool=16)):
                gen = torch.Generator(device=opts.dev).manual_seed(100 + s + b * 7 + d)
                q = torch.randn(
                    (b, sq, hq, d), generator=gen, device=opts.dev, dtype=torch.bfloat16
                )
                kc = torch.randn(
                    (b, cap, hkv, d), generator=gen, device=opts.dev, dtype=torch.bfloat16
                )
                vc = torch.randn(
                    (b, cap, hkv, d), generator=gen, device=opts.dev, dtype=torch.bfloat16
                )
                cl = torch.full((b,), cap + 17, device=opts.dev, dtype=torch.int32)
                ke = (
                    torch.randn(
                        (b, extra, hkv, d), generator=gen, device=opts.dev, dtype=torch.bfloat16
                    )
                    if extra > 0
                    else None
                )
                ve = (
                    torch.randn(
                        (b, extra, hkv, d), generator=gen, device=opts.dev, dtype=torch.bfloat16
                    )
                    if extra > 0
                    else None
                )
                fns.append(partial(ring_kv_attention, q, kc, vc, cl, k_extra=ke, v_extra=ve))
            opts.run_row(b, label, bps, fns)


def _bench_dynamic_conv(opts: _BenchOpts) -> None:
    _print_section("grouped_dynamic_conv1d (BF16, C=2048, K=4, groups=64)")
    channels, k_size, groups = 2048, 4, 64
    for sq in (4, 16):
        for b in opts.batches:
            bps = (2 * b * sq * channels + b * sq * k_size * groups + k_size * channels) * 2
            fns: list[Callable[[], object]] = []
            for s in range(opts.pool_len(bps, max_pool=32)):
                gen = torch.Generator(device=opts.dev).manual_seed(200 + s + b * 13 + sq)
                fns.append(
                    partial(
                        grouped_dynamic_conv1d,
                        torch.randn(
                            (b, sq, channels), generator=gen, device=opts.dev, dtype=torch.bfloat16
                        ),
                        torch.randn(
                            (k_size, channels), generator=gen, device=opts.dev, dtype=torch.bfloat16
                        ),
                        torch.randn(
                            (b, sq, k_size, groups),
                            generator=gen,
                            device=opts.dev,
                            dtype=torch.bfloat16,
                        ),
                    )
                )
            opts.run_row(b, f"sq={sq}", bps, fns)


def _bench_candidate_selector(opts: _BenchOpts) -> None:
    _print_section("candidate_selector (BF16, S=16, V=131072)")
    seq_len, vocab = 16, 131072
    for k_slots, rank in ((32, 64), (64, 128)):
        cb_gen = torch.Generator(device=opts.dev).manual_seed(300 + k_slots * 7 + rank)
        pred_cb = torch.randn(
            (vocab, rank), generator=cb_gen, device=opts.dev, dtype=torch.bfloat16
        )
        succ_cb = torch.randn(
            (vocab, rank), generator=cb_gen, device=opts.dev, dtype=torch.bfloat16
        )
        for b in opts.batches:
            bps = (
                b * seq_len * k_slots * (8 + 2)
                + b * seq_len * rank * 2
                + b * seq_len * (k_slots + 1) * rank * 2
            )
            fns: list[Callable[[], object]] = []
            for s in range(opts.pool_len(bps, max_pool=8)):
                gen = torch.Generator(device=opts.dev).manual_seed(400 + s + b * 17 + k_slots)
                fns.append(
                    partial(
                        candidate_selector,
                        torch.randint(
                            0,
                            vocab,
                            (b, seq_len, k_slots),
                            generator=gen,
                            device=opts.dev,
                            dtype=torch.int64,
                        ),
                        torch.randn(
                            (b, seq_len, k_slots),
                            generator=gen,
                            device=opts.dev,
                            dtype=torch.bfloat16,
                        ),
                        torch.randn(
                            (b, seq_len, rank), generator=gen, device=opts.dev, dtype=torch.bfloat16
                        ),
                        torch.randint(
                            0, vocab, (b,), generator=gen, device=opts.dev, dtype=torch.int64
                        ),
                        pred_cb,
                        succ_cb,
                    )
                )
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
    parser.add_argument("--passes", type=int, default=40, help="Timed pool passes per case")
    parser.add_argument(
        "--ops",
        nargs="+",
        choices=("ring_kv", "dynamic_conv", "candidate_selector"),
        default=["ring_kv", "dynamic_conv", "candidate_selector"],
    )
    args = parser.parse_args(argv)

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
        passes=args.passes,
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
