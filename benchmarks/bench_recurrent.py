"""Benchmarks for piper_kernels.ops recurrent operators on Qwen4 anchor shapes."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from functools import partial

import torch

from piper_kernels.ops import (
    causal_conv1d,
    gated_delta_net,
    hc_gate_mix,
    hc_prepare,
    prepare_input,
    rms_norm,
    softplus_decay_gates,
)
from piper_kernels.ops._recurrent import reference as recurrent_ref
from piper_kernels.weights import ConvRotInt8Tensor


def _bench_us(
    fn: Callable[[], object],
    *,
    warmup: int = 20,
    iters: int = 100,
    cudagraph: bool = False,
) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    if cudagraph:
        graph = torch.cuda.CUDAGraph()
        replay_batch = 10
        with torch.cuda.graph(graph):
            for _ in range(replay_batch):
                fn()
        torch.cuda.synchronize()
        outer = max(1, iters // replay_batch)
        start.record()
        for _ in range(outer):
            graph.replay()
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end) * 1e3 / (outer * replay_batch)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1e3 / iters


def _bench_conv1d(dtype: torch.dtype, *, cudagraph: bool = False) -> None:
    print(f"\n=== causal_conv1d ({dtype}) ===")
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
                ),
                cudagraph=cudagraph,
            )
            ref_us = _bench_us(
                lambda x_=x, w_=w, s_=state, px_=px, pl_=pl, d_=d, a_=act, c_=commit: (
                    recurrent_ref.causal_conv1d_reference(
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
                cudagraph=cudagraph,
            )
        elem = x.element_size()
        rw_bytes = (2 * batch * seq_len * channels + 2 * batch * state_len * channels) * elem
        bw_gbs = rw_bytes / (triton_us * 1e-6) / 1e9
        print(
            f"  {label:32s}: triton={triton_us:7.1f} us  ref={ref_us:8.1f} us  "
            f"speedup={ref_us / triton_us:5.1f}x  eff_bw={bw_gbs:6.1f} GB/s"
        )


def _bench_rms_norm(dtype: torch.dtype, *, cudagraph: bool = False) -> None:
    print(f"\n=== rms_norm ({dtype}) ===")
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
                ),
                cudagraph=cudagraph,
            )
            ref_us = _bench_us(
                lambda x_=x, w_=w, g_=gate, gt_=gt: recurrent_ref.rms_norm_reference(
                    x_,
                    w_,
                    gate=g_,
                    gate_type=gt_,  # type: ignore[arg-type]
                ),
                warmup=5,
                iters=25,
                cudagraph=cudagraph,
            )
        rw_mult = 3 if gate is not None else 2
        rw_bytes = (rw_mult * x.numel() + dim) * x.element_size()
        bw_gbs = rw_bytes / (triton_us * 1e-6) / 1e9
        print(
            f"  {label:36s}: triton={triton_us:7.1f} us  ref={ref_us:8.1f} us  "
            f"speedup={ref_us / triton_us:5.1f}x  eff_bw={bw_gbs:6.1f} GB/s"
        )

    print(f"\n=== rms_norm + in-place residual ({dtype}) ===")
    for dim in (4096, 5120, 8192):
        w = torch.randn(dim, device="cuda", dtype=dtype)
        for rows in (1, 4, 512):
            # Scale delta down so repeated in-place replays stay finite in low precision.
            x = torch.randn(rows, dim, device="cuda", dtype=dtype) * 1e-3
            h_fused = torch.randn(rows, dim, device="cuda", dtype=dtype)
            h_unfused = h_fused.clone()
            with torch.inference_mode():
                fused_us = _bench_us(
                    lambda x_=x, w_=w, h_=h_fused: rms_norm(x_, w_, weight_offset=1.0, residual=h_),
                    cudagraph=cudagraph,
                )
                unfused_us = _bench_us(
                    lambda x_=x, w_=w, h_=h_unfused: (
                        h_.add_(x_),
                        rms_norm(h_, w_, weight_offset=1.0),
                    ),
                    cudagraph=cudagraph,
                )
            print(
                f"  D={dim:4d} M={rows:3d}: fused={fused_us:6.2f} us  "
                f"unfused={unfused_us:6.2f} us  speedup={unfused_us / fused_us:4.2f}x"
            )


def _bench_fused_prepare_input(dtype: torch.dtype, *, cudagraph: bool = False) -> None:
    print(f"\n=== fused prepare_input (residual + rms_norm + ConvRot INT8, {dtype}) ===")
    for dim in (2048, 4096, 5120, 8192):
        w_i8 = ConvRotInt8Tensor.from_hp(
            torch.randn(256, dim, device="cuda", dtype=dtype) * 0.05, group_size=256
        )
        nw = torch.randn(dim, device="cuda", dtype=dtype)
        for rows in (1, 4, 512):
            x = torch.randn(rows, dim, device="cuda", dtype=dtype) * 1e-3
            h1 = torch.randn(rows, dim, device="cuda", dtype=dtype)
            h2 = h1.clone()
            h3 = h1.clone()
            with torch.inference_mode():
                fused_us = _bench_us(
                    lambda x_=x, w_=w_i8, nw_=nw, h_=h1: prepare_input(
                        x_, w_, residual=h_, norm_weight=nw_, norm_weight_offset=1.0
                    ),
                    cudagraph=cudagraph,
                )
                two_op_us = _bench_us(
                    lambda x_=x, w_=w_i8, nw_=nw, h_=h2: prepare_input(
                        rms_norm(x_, nw_, weight_offset=1.0, residual=h_), w_
                    ),
                    cudagraph=cudagraph,
                )
                three_op_us = _bench_us(
                    lambda x_=x, w_=w_i8, nw_=nw, h_=h3: (
                        h_.add_(x_),
                        prepare_input(rms_norm(h_, nw_, weight_offset=1.0), w_),
                    ),
                    cudagraph=cudagraph,
                )
            print(
                f"  K={dim:4d} M={rows:3d}: 1-op={fused_us:6.2f} us  "
                f"2-op={two_op_us:6.2f} us  3-op={three_op_us:6.2f} us  "
                f"speedup={three_op_us / fused_us:4.2f}x (vs 3-op) / "
                f"{two_op_us / fused_us:4.2f}x (vs 2-op)"
            )


def _bench_grouped_hc(dtype: torch.dtype, *, cudagraph: bool = False) -> None:
    print(f"\n=== Qwen4 grouped rms_norm & HC combine / gate_mix (G=4, {dtype}) ===")
    for h in (2048, 2560, 5120):
        w4 = torch.randn(4, h, device="cuda", dtype=dtype)
        w1_list = [w4[g].contiguous() for g in range(4)]
        for rows in (1, 4, 512):
            x4 = torch.randn(rows, 4, h, device="cuda", dtype=dtype)
            x1 = torch.randn(rows, h, device="cuda", dtype=dtype) * 1e-3
            res_f = torch.randn(rows, 4, h, device="cuda", dtype=dtype)
            res_u = res_f.clone()
            rs = torch.randn(rows, 4, device="cuda", dtype=dtype)
            aux = torch.randn(rows, h, device="cuda", dtype=dtype) * 1e-3
            ag = torch.randn(rows, 1, device="cuda", dtype=dtype)
            gate_up = torch.randn(rows, 4 * h, device="cuda", dtype=dtype)

            with torch.inference_mode():
                g4_us = _bench_us(
                    lambda x_=x4, w_=w4: rms_norm(x_, w_, weight_offset=1.0),
                    cudagraph=cudagraph,
                )
                four_1d_us = _bench_us(
                    lambda x_=x4, ws_=w1_list: torch.stack(
                        [rms_norm(x_[:, g], ws_[g], weight_offset=1.0) for g in range(4)], dim=-2
                    ),
                    cudagraph=cudagraph,
                )
                hc_fused_us = _bench_us(
                    lambda x_=x1, w_=w4, r_=res_f, s_=rs, a_=aux, g_=ag: rms_norm(
                        x_,
                        w_,
                        weight_offset=1.0,
                        residual=r_,
                        residual_scale=s_,
                        residual_scale_mode="hc_sigmoid",
                        residual_aux=a_,
                        residual_aux_gate=g_,
                    ),
                    cudagraph=cudagraph,
                )
                hc_ref_us = _bench_us(
                    lambda x_=x1, w_=w4, r_=res_u, s_=rs, a_=aux, g_=ag: (
                        recurrent_ref.rms_norm_reference(
                            x_,
                            w_,
                            weight_offset=1.0,
                            residual=r_,
                            residual_scale=s_,
                            residual_scale_mode="hc_sigmoid",
                            residual_aux=a_,
                            residual_aux_gate=g_,
                        )
                    ),
                    warmup=5,
                    iters=25,
                    cudagraph=cudagraph,
                )
                mix_us = _bench_us(
                    lambda g_=gate_up, x_=x4: hc_gate_mix(g_, x_),
                    cudagraph=cudagraph,
                )
                mix_ref_us = _bench_us(
                    lambda g_=gate_up, x_=x4: (
                        (torch.sigmoid(g_.unflatten(-1, x_.shape[-2:]).float()) * x_.float()).mean(
                            dim=-2
                        )
                    ).to(x_.dtype),
                    warmup=5,
                    iters=25,
                    cudagraph=cudagraph,
                )
            print(
                f"  4x{h:4d} M={rows:3d}: grouped={g4_us:5.2f}us "
                f"({four_1d_us / g4_us:4.2f}x vs 4x1D)"
                f" | hc+norm={hc_fused_us:5.2f}us ({hc_ref_us / hc_fused_us:4.2f}x vs eager)"
                f" | mix={mix_us:5.2f}us ({mix_ref_us / mix_us:4.2f}x vs eager)"
            )

    _bench_hc_prepare(dtype, cudagraph=cudagraph)
    print(f"\n=== Qwen4 grouped prepare_input (G=4 -> K=4H, ConvRot INT8, {dtype}) ===")
    for h in (2048, 2560, 5120):
        w_q = ConvRotInt8Tensor.from_hp(
            torch.randn(256, 4 * h, device="cuda", dtype=dtype) * 0.05, group_size=256
        )
        nw = torch.randn(4, h, device="cuda", dtype=dtype)
        for rows in (1, 4, 512):
            x4 = torch.randn(rows, 4, h, device="cuda", dtype=dtype)
            x1 = torch.randn(rows, h, device="cuda", dtype=dtype) * 1e-3
            res1 = torch.randn(rows, 4, h, device="cuda", dtype=dtype)
            rs = torch.randn(rows, 4, device="cuda", dtype=dtype)
            aux = torch.randn(rows, h, device="cuda", dtype=dtype) * 1e-3
            ag = torch.randn(rows, 1, device="cuda", dtype=dtype)
            no = torch.empty_like(res1)
            with torch.inference_mode():
                two_op_us = _bench_us(
                    lambda x_=x4, nw_=nw, w_=w_q: prepare_input(
                        rms_norm(x_, nw_, weight_offset=1.0).flatten(-2), w_
                    ),
                    cudagraph=cudagraph,
                )
                fused_us = _bench_us(
                    lambda x_=x4, nw_=nw, w_=w_q, no_=no: prepare_input(
                        x_, w_, norm_weight=nw_, norm_weight_offset=1.0, norm_out=no_
                    ),
                    cudagraph=cudagraph,
                )
                hc_two_op_us = _bench_us(
                    lambda x_=x1, nw_=nw, w_=w_q, r_=res1, s_=rs, a_=aux, g_=ag: prepare_input(
                        rms_norm(
                            x_,
                            nw_,
                            weight_offset=1.0,
                            residual=r_,
                            residual_scale=s_,
                            residual_scale_mode="hc_sigmoid",
                            residual_aux=a_,
                            residual_aux_gate=g_,
                        ).flatten(-2),
                        w_,
                    ),
                    cudagraph=cudagraph,
                )
            print(
                f"  K={4 * h:5d} M={rows:3d}: grouped={fused_us:6.2f}us "
                f"(2-op={two_op_us:6.2f}us, {two_op_us / fused_us:4.2f}x)"
                f" | hc+norm+prep(2-op)={hc_two_op_us:6.2f}us"
            )


def _bench_hc_prepare(dtype: torch.dtype, *, cudagraph: bool = False) -> None:
    print(f"\n=== Qwen4 fused hc_prepare (G=4, R=256, {dtype}, cold-DRAM >=256MB pool) ===")
    for h in (2048, 2560):
        flat = 4 * h
        rank = 256
        dense_slabs = 32
        int8_slabs = 64
        w_dns = [
            torch.randn(rank, flat, device="cuda", dtype=dtype) * 0.02 for _ in range(dense_slabs)
        ]
        w_ups = [
            torch.randn(flat, rank, device="cuda", dtype=dtype) * 0.02 for _ in range(dense_slabs)
        ]
        w_injs = [
            torch.randn(4, flat, device="cuda", dtype=dtype) * 0.02 for _ in range(int8_slabs)
        ]
        wq_dns = [
            ConvRotInt8Tensor.from_hp(
                torch.randn(rank, flat, device="cuda", dtype=dtype) * 0.02, group_size=64
            )
            for _ in range(int8_slabs)
        ]
        wq_ups = [
            ConvRotInt8Tensor.from_hp(
                torch.randn(flat, rank, device="cuda", dtype=dtype) * 0.02, group_size=64
            )
            for _ in range(int8_slabs)
        ]
        for rows in (1, 4, 16, 32, 64, 128, 512):
            reps_dense = dense_slabs if rows <= 128 else 4
            reps_int8 = int8_slabs if rows <= 128 else 4
            x4 = torch.randn(rows, 4, h, device="cuda", dtype=dtype)
            xf = x4.reshape(rows, flat)
            with torch.inference_mode():
                fused_us = (
                    _bench_us(
                        lambda x_=x4, r_=reps_dense, wd_=w_dns, wu_=w_ups, wi_=w_injs: [
                            hc_prepare(x_, wd_[i], wu_[i], inject_weight=wi_[i]) for i in range(r_)
                        ],
                        warmup=5,
                        iters=20,
                        cudagraph=cudagraph,
                    )
                    / reps_dense
                )
                int8_us = (
                    _bench_us(
                        lambda x_=x4, r_=reps_int8, wd_=wq_dns, wu_=wq_ups, wi_=w_injs: [
                            hc_prepare(x_, wd_[i], wu_[i], inject_weight=wi_[i]) for i in range(r_)
                        ],
                        warmup=5,
                        iters=20,
                        cudagraph=cudagraph,
                    )
                    / reps_int8
                )
                eager_us = (
                    _bench_us(
                        lambda x_=x4, xf_=xf, r_=reps_dense, wd_=w_dns, wu_=w_ups, wi_=w_injs: [
                            (
                                hc_gate_mix(
                                    torch.nn.functional.linear(
                                        torch.nn.functional.silu(
                                            torch.nn.functional.linear(xf_, wd_[i])
                                        ),
                                        wu_[i],
                                    ),
                                    x_,
                                ),
                                torch.nn.functional.linear(xf_, wi_[i]),
                            )
                            for i in range(r_)
                        ],
                        warmup=5,
                        iters=20,
                        cudagraph=cudagraph,
                    )
                    / reps_dense
                )
            int8_bytes = (
                2 * rank * flat
                + (rank + flat) * 4
                + 4 * flat * x4.element_size()
                + rows * (flat + h + 4) * x4.element_size()
            )
            int8_bw = int8_bytes / (int8_us * 1e-6) / 1e9
            print(
                f"  4x{h:4d} M={rows:3d}: dense={fused_us:6.2f}us "
                f"({eager_us / fused_us:4.2f}x eager) | int8={int8_us:6.2f}us "
                f"({fused_us / int8_us:4.2f}x dense, {int8_bw:5.0f} GB/s)"
            )


def _bench_gdn(dtype: torch.dtype, *, cudagraph: bool = False) -> None:
    print(f"\n=== gated_delta_net ({dtype}) ===")
    cases = [
        ("Qwen4 decode M=1 (16->48, 128)", 1, 1, 16, 48, 128, 128, False),
        ("Qwen4 decode M=1 (16->32, 128)", 1, 1, 16, 32, 128, 128, False),
        ("Qwen4 MTP verify K=4+replay (48)", 1, 4, 16, 48, 128, 128, True),
        ("Qwen4 prefill T=512 (16->48)", 1, 512, 16, 48, 128, 128, False),
        ("Qwen4 prefill T=2048 (16->48)", 1, 2048, 16, 48, 128, 128, False),
        ("Qwen4 prefill T=4096 (16->48)", 1, 4096, 16, 48, 128, 128, False),
    ]
    for label, batch, seq_len, h_k, h_v, d_k, d_v, with_pending in cases:
        q = torch.randn(batch, seq_len, h_k, d_k, device="cuda", dtype=dtype)
        k = torch.randn(batch, seq_len, h_k, d_k, device="cuda", dtype=dtype)
        v = torch.randn(batch, seq_len, h_v, d_v, device="cuda", dtype=dtype)
        g = -torch.nn.functional.softplus(
            torch.randn(batch, seq_len, h_v, device="cuda", dtype=torch.float32)
        )
        beta = torch.sigmoid(torch.randn(batch, seq_len, h_v, device="cuda", dtype=torch.float32))
        state = torch.randn(batch, h_v, d_k, d_v, device="cuda", dtype=torch.float32) * 0.1
        pk = torch.randn(batch, 4, h_k, d_k, device="cuda", dtype=dtype) if with_pending else None
        pv = torch.randn(batch, 4, h_v, d_v, device="cuda", dtype=dtype) if with_pending else None
        pg = (
            -torch.nn.functional.softplus(
                torch.randn(batch, 4, h_v, device="cuda", dtype=torch.float32)
            )
            if with_pending
            else None
        )
        pb = (
            torch.sigmoid(torch.randn(batch, 4, h_v, device="cuda", dtype=torch.float32))
            if with_pending
            else None
        )
        pl = torch.full((batch,), 3, device="cuda", dtype=torch.int32) if with_pending else None
        commit = not with_pending

        iters = 100 if seq_len <= 16 else 25
        warmup = 20 if seq_len <= 16 else 5
        run_triton = partial(
            gated_delta_net,
            q,
            k,
            v,
            g,
            beta,
            state=state,
            pending_key=pk,
            pending_value=pv,
            pending_g=pg,
            pending_beta=pb,
            pending_len=pl,
            commit=commit,
        )
        run_ref = partial(
            recurrent_ref.gated_delta_net_reference,
            q,
            k,
            v,
            g,
            beta,
            state=state,
            pending_key=pk,
            pending_value=pv,
            pending_g=pg,
            pending_beta=pb,
            pending_len=pl,
            commit=commit,
        )

        with torch.inference_mode():
            triton_us = _bench_us(run_triton, warmup=warmup, iters=iters, cudagraph=cudagraph)
            if seq_len <= 512:
                ref_us = _bench_us(
                    run_ref,
                    warmup=2,
                    iters=5 if seq_len > 16 else 20,
                    cudagraph=cudagraph and seq_len <= 16,
                )
                ref_str = f"ref={ref_us:8.1f} us  speedup={ref_us / triton_us:6.1f}x"
            else:
                ref_str = f"tokens/s={batch * seq_len / (triton_us * 1e-6) / 1e6:5.2f}M"

        state_rw_bytes = 2 * state.numel() * state.element_size()
        io_bytes = (
            (2 * q.numel() + 2 * v.numel()) * q.element_size()
            + 2 * beta.numel() * beta.element_size()
            + state_rw_bytes
        )
        bw_gbs = io_bytes / (triton_us * 1e-6) / 1e9
        print(f"  {label:36s}: triton={triton_us:7.1f} us  {ref_str}  eff_bw={bw_gbs:6.1f} GB/s")


def _bench_decay_gates(dtype: torch.dtype, *, cudagraph: bool = False) -> None:
    print(f"\n=== softplus_decay_gates ({dtype}) ===")
    for label, shape in (
        ("GDN gates M=1 (H=48)", (1, 1, 48)),
        ("GDN gates K=4 (H=48)", (1, 4, 48)),
        ("GDN gates T=2048 (H=48)", (1, 2048, 48)),
        ("GDN gates T=2048 B=8 (H=48)", (8, 2048, 48)),
    ):
        a = torch.randn(shape, device="cuda", dtype=dtype)
        b = torch.randn(shape, device="cuda", dtype=dtype)
        a_log = torch.randn(shape[-1], device="cuda", dtype=torch.float32) * 0.2
        dt_bias = torch.randn(shape[-1], device="cuda", dtype=torch.float32) * 0.1
        with torch.inference_mode():
            triton_us = _bench_us(
                lambda a_=a, b_=b, al_=a_log, dt_=dt_bias: softplus_decay_gates(a_, b_, al_, dt_),
                cudagraph=cudagraph,
            )
            ref_us = _bench_us(
                lambda a_=a, b_=b, al_=a_log, dt_=dt_bias: (
                    recurrent_ref.softplus_decay_gates_reference(a_, b_, al_, dt_)
                ),
                warmup=5,
                iters=25,
                cudagraph=cudagraph,
            )
        rw_bytes = 2 * a.numel() * a.element_size() + 2 * a.numel() * 4
        bw_gbs = rw_bytes / (triton_us * 1e-6) / 1e9
        print(
            f"  {label:36s}: triton={triton_us:7.1f} us  ref={ref_us:8.1f} us  "
            f"speedup={ref_us / triton_us:5.1f}x  eff_bw={bw_gbs:6.1f} GB/s"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark piper_kernels.ops recurrent operators")
    parser.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    parser.add_argument("--cudagraph", action="store_true", help="Time inside CUDA Graph replay")
    parser.add_argument(
        "--op",
        choices=("all", "conv1d", "rms_norm", "prepare_input", "hc", "gdn", "decay_gates"),
        default="all",
        help="Run a single operator group instead of all groups",
    )
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA/ROCm GPU required for benchmarks/bench_recurrent.py")
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    mode = "CUDA Graph" if args.cudagraph else "eager"
    print(f"Device: {torch.cuda.get_device_name(0)} | PyTorch {torch.__version__} | {mode}")
    op_runners = {
        "conv1d": _bench_conv1d,
        "rms_norm": _bench_rms_norm,
        "prepare_input": _bench_fused_prepare_input,
        "hc": _bench_grouped_hc,
        "gdn": _bench_gdn,
        "decay_gates": _bench_decay_gates,
    }
    selected = tuple(op_runners) if args.op == "all" else (args.op,)
    for name in selected:
        op_runners[name](dtype, cudagraph=args.cudagraph)


if __name__ == "__main__":
    main()
