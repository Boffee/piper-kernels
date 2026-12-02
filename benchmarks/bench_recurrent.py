"""Benchmarks for piper_kernels.recurrent operators on Qwen4 anchor shapes."""

from __future__ import annotations

import argparse
from collections.abc import Callable

import torch

from piper_kernels.recurrent import causal_conv1d, rms_norm
from piper_kernels.recurrent.reference import causal_conv1d_reference, rms_norm_reference


def _bench_us(fn: Callable[[], object], *, warmup: int = 20, iters: int = 100) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1e3 / iters


def _bench_conv1d(dtype: torch.dtype) -> None:
    print("\n=== causal_conv1d (BF16) ===")
    cases = [
        ("GDN decode M=1", 1, 1, 8192, 4, 1, "silu", False),
        ("GDN MTP verify K=4+replay", 1, 4, 8192, 4, 1, "silu", True),
        ("GDN prefill T=2048", 1, 2048, 8192, 4, 1, "silu", False),
        ("PLE decode M=1 (d=3)", 1, 1, 160, 4, 3, "none", False),
        ("PLE MTP verify K=4+replay (d=3)", 1, 4, 160, 4, 3, "none", True),
        ("PLE prefill T=2048 (d=3)", 1, 2048, 160, 4, 3, "none", False),
    ]
    for label, batch, seq_len, channels, k, d, act, with_pending in cases:
        state_len = (k - 1) * d
        x = torch.randn(batch, seq_len, channels, device="cuda", dtype=dtype)
        w = torch.randn(channels, k, device="cuda", dtype=dtype)
        state = torch.randn(batch, state_len, channels, device="cuda", dtype=dtype)
        px = torch.randn(batch, 4, channels, device="cuda", dtype=dtype) if with_pending else None
        pl = torch.full((batch,), 3, device="cuda", dtype=torch.int32) if with_pending else None
        commit = not with_pending

        with torch.inference_mode():
            triton_us = _bench_us(
                lambda x_=x, w_=w, s_=state, px_=px, pl_=pl, d_=d, a_=act, c_=commit: causal_conv1d(
                    x_,
                    w_,
                    dilation=d_,
                    activation=a_,  # type: ignore[arg-type]
                    conv_state=s_,
                    pending_x=px_,
                    pending_len=pl_,
                    commit=c_,
                )
            )
            ref_us = _bench_us(
                lambda x_=x, w_=w, s_=state, px_=px, pl_=pl, d_=d, a_=act, c_=commit: (
                    causal_conv1d_reference(
                        x_,
                        w_,
                        dilation=d_,
                        activation=a_,  # type: ignore[arg-type]
                        conv_state=s_,
                        pending_x=px_,
                        pending_len=pl_,
                        commit=c_,
                    )
                ),
                warmup=5,
                iters=25,
            )
        elem = x.element_size()
        rw_bytes = (2 * batch * seq_len * channels + 2 * batch * state_len * channels) * elem
        bw_gbs = rw_bytes / (triton_us * 1e-6) / 1e9
        print(
            f"  {label:32s}: triton={triton_us:7.1f} us  ref={ref_us:8.1f} us  "
            f"speedup={ref_us / triton_us:5.1f}x  eff_bw={bw_gbs:6.1f} GB/s"
        )


def _bench_rms_norm(dtype: torch.dtype) -> None:
    print("\n=== rms_norm (BF16) ===")
    cases = [
        ("GDN gated sigmoid M=1 (48x128)", (1, 1, 48, 128), "sigmoid"),
        ("GDN gated sigmoid K=4 (48x128)", (1, 4, 48, 128), "sigmoid"),
        ("GDN gated sigmoid T=2048 (48x128)", (1, 2048, 48, 128), "sigmoid"),
        ("Plain RMSNorm T=2048 (D=5120)", (1, 2048, 5120), None),
    ]
    for label, shape, gate_mode in cases:
        dim = shape[-1]
        x = torch.randn(shape, device="cuda", dtype=dtype)
        w = torch.randn(dim, device="cuda", dtype=dtype)
        gate = torch.randn_like(x) if gate_mode is not None else None
        gt = gate_mode or "silu"

        with torch.inference_mode():
            triton_us = _bench_us(
                lambda x_=x, w_=w, g_=gate, gt_=gt: rms_norm(
                    x_,
                    w_,
                    gate=g_,
                    gate_type=gt_,  # type: ignore[arg-type]
                )
            )
            ref_us = _bench_us(
                lambda x_=x, w_=w, g_=gate, gt_=gt: rms_norm_reference(
                    x_,
                    w_,
                    gate=g_,
                    gate_type=gt_,  # type: ignore[arg-type]
                ),
                warmup=5,
                iters=25,
            )
        rw_mult = 3 if gate is not None else 2
        rw_bytes = (rw_mult * x.numel() + dim) * x.element_size()
        bw_gbs = rw_bytes / (triton_us * 1e-6) / 1e9
        print(
            f"  {label:36s}: triton={triton_us:7.1f} us  ref={ref_us:8.1f} us  "
            f"speedup={ref_us / triton_us:5.1f}x  eff_bw={bw_gbs:6.1f} GB/s"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark piper_kernels.recurrent operators")
    parser.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA/ROCm GPU required for benchmarks/bench_recurrent.py")
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    print(f"Device: {torch.cuda.get_device_name(0)} | PyTorch {torch.__version__}")
    _bench_conv1d(dtype)
    _bench_rms_norm(dtype)


if __name__ == "__main__":
    main()
