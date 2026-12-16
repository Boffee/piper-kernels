"""NVIDIA SM80/SM120 GPU tests for ConvRot Trellis W8A8 MoE."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch
from _accelerators import mock_cuda_target
from _triton_inspection import record_triton_launches
from torch._dynamo.testing import CompileCounter

from piper_kernels.ops import PreparedActivation, moe_router
from piper_kernels.weights import ConvRotTrellisTensor

from ._helpers import (
    REQUIRE_SM80_GPU,
    ActivationKind,
    MoEFixture,
    assert_matches_reference,
    call_moe,
    decode_trellis_moe_weights_to_int8,
    make_trellis_moe_weights,
    prep_moe,
    reference_for_weights,
    repack_trellis_with_gap,
    shift_qdata_by_4b,
)

pytestmark = [pytest.mark.gpu, REQUIRE_SM80_GPU]


def _assert_trellis_int8_prepared(prep: PreparedActivation, rows: int, hidden: int) -> None:
    assert prep.format == "convrot_int8"
    assert prep.data.shape == (rows, hidden)
    assert prep.data.dtype is torch.int8
    assert prep.scale is not None
    assert prep.scale.shape == (rows,)
    assert prep.scale.dtype is torch.float32


def test_gpu_sm120_trellis_w8a8_decode_and_prefill_bit_exact() -> None:
    torch.manual_seed(9875)
    # 1. Decode (m1 & batched): dp4a W8A8 GEMV across bs=64/128/192/256, bf16/fp16/fp32,
    #    4B-aligned 1-D storage, prepared_input, activations.
    decode_specs = [
        (
            "6bpw_bs64",
            256,
            128,
            64,
            64,
            6.0,
            torch.bfloat16,
            False,
            "swiglu",
        ),
        (
            "onewin_2bpw_bs256",
            512,
            256,
            256,
            256,
            2.0,
            torch.bfloat16,
            False,
            "swiglu",
        ),
        (
            "le4bpw_bs256",
            768,
            768,
            256,
            256,
            3.5,
            torch.bfloat16,
            False,
            "swiglu",
        ),
        (
            "bs128_fp32",
            256,
            128,
            128,
            128,
            4.5,
            torch.float32,
            False,
            "swiglu",
        ),
        (
            "fp16_prep",
            256,
            128,
            256,
            128,
            4.5,
            torch.float16,
            True,
            "gelu_tanh",
        ),
        (
            "bf16_clamped",
            256,
            128,
            256,
            128,
            4.5,
            torch.bfloat16,
            True,
            "swiglu",
        ),
    ]
    for idx, (label, hidden, inter, up_bs, dn_bs, bpw, dtype, use_prep, act) in enumerate(
        decode_specs
    ):
        bound = 7.0 if label == "bf16_clamped" else None
        w = make_trellis_moe_weights(
            4,
            hidden,
            inter,
            group_size=64,
            activation_fn=act,
            dtype=dtype,
            device="cuda",
            seed=9876 + idx,
            up_block_size=up_bs,
            down_block_size=dn_bs,
            code_bits=bpw,
            gate_bound=bound,
            up_bound=bound,
        )
        w_int8 = decode_trellis_moe_weights_to_int8(w)
        for rows in (1, 4):
            x = torch.randn((rows, hidden), device="cuda", dtype=dtype) * 0.25
            ids = torch.randint(0, 4, (rows, 2), device="cuda", dtype=torch.int64)
            wts = (torch.rand((rows, 2), device="cuda", dtype=dtype) + 0.1).to(dtype)
            prep = prep_moe(x, w) if use_prep else None
            if prep is not None:
                _assert_trellis_int8_prepared(prep, rows, hidden)
            actual, launches = record_triton_launches(
                lambda x=x, w=w, ids=ids, wts=wts, prep=prep: call_moe(
                    prep if prep is not None else x, w, ids, wts
                )
            )
            if rows == 1:
                expected_up = (
                    "moe_trellis_dp4a_w8a8_up_swiglu_nvidia_kernel"
                    if act == "swiglu"
                    else "moe_trellis_dp4a_w8a8_gemv_nvidia_kernel"
                )
                assert sum(expected_up in name for name in launches) == 1
                assert (
                    sum(
                        "moe_trellis_dp4a_w8a8_down_fused_nvidia_kernel" in name
                        for name in launches
                    )
                    == 1
                )
                assert not any("moe_m1_weighted_reduce_kernel" in name for name in launches)
            else:
                assert (
                    sum("moe_trellis_dp4a_w8a8_gemv_nvidia_kernel" in name for name in launches)
                    >= 2
                )
            if prep is not None:
                assert not any("rotate" in name or "quantize_rows" in name for name in launches)
            assert torch.equal(actual, call_moe(x, w_int8, ids, wts)), f"{label} rows={rows}"

    # 2. Prefill: Gluon SMEM mma_v2 across all 4 avg_m tiers (16, 32, 64, 128), bs=64/128/256,
    #    gather-free up, bit-exact INT8.
    prefill_specs: list[
        tuple[int, int, int, int, int, int, int, float, torch.dtype, ActivationKind, float | None]
    ] = [
        (32, 2, 4, 256, 128, 64, 64, 6.0, torch.bfloat16, "swiglu", None),
        (96, 2, 4, 256, 128, 128, 128, 4.5, torch.float16, "gelu_tanh", None),
        (200, 2, 4, 384, 192, 128, 64, 4.5, torch.float32, "swiglu", None),
        (400, 2, 4, 256, 128, 256, 128, 4.5, torch.bfloat16, "swiglu", 7.0),
    ]
    for idx, spec in enumerate(prefill_specs):
        rows, top_k, num_slots, hidden, inter, up_bs, dn_bs, bpw, dtype, act, bound = spec
        w = make_trellis_moe_weights(
            num_slots,
            hidden,
            inter,
            group_size=64,
            activation_fn=act,
            dtype=dtype,
            device="cuda",
            seed=9910 + idx,
            up_block_size=up_bs,
            down_block_size=dn_bs,
            code_bits=bpw,
            gate_bound=bound,
            up_bound=bound,
        )
        w_int8 = decode_trellis_moe_weights_to_int8(w)
        x = torch.randn((rows, hidden), device="cuda", dtype=dtype) * 0.25
        ids = torch.randint(0, num_slots, (rows, top_k), device="cuda", dtype=torch.int64)
        wts = (torch.rand((rows, top_k), device="cuda", dtype=dtype) + 0.1).to(dtype)
        actual, launches = record_triton_launches(
            lambda x=x, w=w, ids=ids, wts=wts: call_moe(x, w, ids, wts)
        )
        assert sum("moe_trellis_w8a8_gemm_nvidia_kernel" in name for name in launches) == 2
        assert not any("trellis_decode_slots_int8_kernel" in name for name in launches)
        assert torch.equal(actual, call_moe(x, w_int8, ids, wts)), f"prefill idx={idx} rows={rows}"
        if idx in (0, 3):
            prep = prep_moe(x, w)
            _assert_trellis_int8_prepared(prep, rows, hidden)
            actual_prep, prep_launches = record_triton_launches(
                lambda x=x, w=w, ids=ids, wts=wts, prep=prep: call_moe(prep, w, ids, wts)
            )
            assert sum("moe_trellis_w8a8_gemm_nvidia_kernel" in name for name in prep_launches) == 2
            assert not any("rotate" in name or "quantize_rows" in name for name in prep_launches)
            assert torch.equal(actual_prep, actual), f"prefill prep idx={idx} rows={rows}"


def test_gpu_sm120_trellis_w8a8_cuda_graph_shifted_offsets_and_fallback() -> None:
    torch.manual_seed(9885)
    # 1. Large out_features (> 2048 rows) + CUDA Graph capture/replay across decode & prefill.
    w_graph = make_trellis_moe_weights(
        4,
        256,
        1088,
        group_size=64,
        activation_fn="swiglu",
        dtype=torch.bfloat16,
        device="cuda",
        seed=9885,
        up_block_size=256,
        down_block_size=64,
    )
    w_graph_i8 = decode_trellis_moe_weights_to_int8(w_graph)
    for rows, expect_kernel in (
        (1, "moe_trellis_dp4a_w8a8_up_swiglu_nvidia_kernel"),
        (4, "moe_trellis_dp4a_w8a8_gemv_nvidia_kernel"),
        (32, "moe_trellis_w8a8_gemm_nvidia_kernel"),
    ):
        sx = torch.randn((rows, 256), device="cuda", dtype=torch.bfloat16) * 0.25
        sids = torch.randint(0, 4, (rows, 2), device="cuda", dtype=torch.int64)
        swts = (torch.rand((rows, 2), device="cuda", dtype=torch.bfloat16) + 0.1).to(torch.bfloat16)
        sout = torch.empty_like(sx)
        _, g_launches = record_triton_launches(
            lambda sx=sx, sids=sids, swts=swts, sout=sout: call_moe(
                sx, w_graph, sids, swts, out=sout
            )
        )
        if rows == 1:
            assert sum(expect_kernel in name for name in g_launches) == 1
            assert (
                sum("moe_trellis_dp4a_w8a8_down_fused_nvidia_kernel" in name for name in g_launches)
                == 1
            )
        else:
            assert sum(expect_kernel in name for name in g_launches) >= 2
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            call_moe(sx, w_graph, sids, swts, out=sout)
        sx.copy_(torch.randn((rows, 256), device="cuda", dtype=torch.bfloat16) * 0.25)
        graph.replay()
        assert torch.equal(sout, call_moe(sx, w_graph_i8, sids, swts))

    # 2. Slice-invariant non-zero per-slot row_offsets[:, 0] on both dp4a decode and Gluon prefill.
    assert w_graph.gate_up_row_offsets is not None
    assert w_graph.down_row_offsets is not None
    up_shift = torch.tensor([[16], [32], [48], [64]], device="cuda", dtype=torch.int32)
    dn_shift = torch.tensor([[12], [24], [36], [48]], device="cuda", dtype=torch.int32)
    w_shifted = MoEFixture.from_quantized(
        w_graph.gate_up_qdata,
        w_graph.gate_up_scale,
        w_graph.down_qdata,
        w_graph.down_scale,
        logical_dtype=torch.bfloat16,
        group_size=64,
        activation_fn="swiglu",
        gate_up_row_offsets=w_graph.gate_up_row_offsets + up_shift,
        down_row_offsets=w_graph.down_row_offsets + dn_shift,
        gate_up_slot_offsets=w_graph.gate_up_slot_offsets,
        down_slot_offsets=w_graph.down_slot_offsets,
        gate_up_block_scales=w_graph.gate_up_block_scales,
        down_block_scales=w_graph.down_block_scales,
        gate_up_block_size=256,
        down_block_size=64,
    )
    for rows, expect_kernel in (
        (2, "moe_trellis_dp4a_w8a8_gemv_nvidia_kernel"),
        (32, "moe_trellis_w8a8_gemm_nvidia_kernel"),
    ):
        x_sh = torch.randn((rows, 256), device="cuda", dtype=torch.bfloat16) * 0.25
        ids_sh = torch.randint(0, 4, (rows, 2), device="cuda", dtype=torch.int64)
        wts_sh = (torch.rand((rows, 2), device="cuda", dtype=torch.bfloat16) + 0.1).to(
            torch.bfloat16
        )
        out_sh, sh_launches = record_triton_launches(
            lambda x_sh=x_sh, ids_sh=ids_sh, wts_sh=wts_sh: call_moe(
                x_sh, w_shifted, ids_sh, wts_sh
            )
        )
        assert sum(expect_kernel in name for name in sh_launches) >= 2
        assert torch.equal(out_sh, call_moe(x_sh, w_graph, ids_sh, wts_sh))

    # 3. Ineligible block_size=32 on SM120 falls back cleanly to scratch W8A8 bit-exact with INT8.
    w_32 = make_trellis_moe_weights(
        3,
        256,
        128,
        group_size=16,
        dtype=torch.bfloat16,
        device="cuda",
        seed=9890,
        up_block_size=32,
        down_block_size=32,
    )
    w_32_i8 = decode_trellis_moe_weights_to_int8(w_32)
    for rows in (2, 24):
        x_fb = torch.randn((rows, 256), device="cuda", dtype=torch.bfloat16) * 0.25
        ids_fb = torch.randint(0, 3, (rows, 2), device="cuda", dtype=torch.int64)
        wts_fb = (torch.rand((rows, 2), device="cuda", dtype=torch.bfloat16) + 0.1).to(
            torch.bfloat16
        )
        out_fb, launches_fb = record_triton_launches(
            lambda x_fb=x_fb, ids_fb=ids_fb, wts_fb=wts_fb: call_moe(x_fb, w_32, ids_fb, wts_fb)
        )
        assert any("trellis_decode_slots_int8_kernel" in name for name in launches_fb)
        assert not any("moe_trellis_dp4a_w8a8_gemv_nvidia_kernel" in name for name in launches_fb)
        assert not any("moe_trellis_w8a8_gemm_nvidia_kernel" in name for name in launches_fb)
        assert torch.equal(out_fb, call_moe(x_fb, w_32_i8, ids_fb, wts_fb))
        prep_fb = prep_moe(x_fb, w_32)
        _assert_trellis_int8_prepared(prep_fb, rows, 256)
        out_fb_prep, launches_fb_prep = record_triton_launches(
            lambda x_fb=x_fb, ids_fb=ids_fb, wts_fb=wts_fb, prep_fb=prep_fb: call_moe(
                prep_fb, w_32, ids_fb, wts_fb
            )
        )
        assert not any("rotate" in name or "quantize_rows" in name for name in launches_fb_prep)
        assert torch.equal(out_fb_prep, out_fb)


def test_gpu_sm80_trellis_prepare_input_zero_rows_and_capability_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    w_32 = make_trellis_moe_weights(
        2,
        256,
        128,
        group_size=16,
        dtype=torch.bfloat16,
        device="cuda",
        seed=9895,
        up_block_size=32,
        down_block_size=32,
    )
    x_zero = torch.empty((0, 256), device="cuda", dtype=torch.bfloat16)
    _assert_trellis_int8_prepared(prep_moe(x_zero, w_32), 0, 256)

    x_cap = torch.randn((2, 256), device="cuda", dtype=torch.bfloat16) * 0.25
    # Prime Triton's active target cache on the real GPU before mocking PyTorch's capability probe.
    _assert_trellis_int8_prepared(prep_moe(x_cap, w_32), 2, 256)
    for cap in ((8, 0), (8, 6), (8, 9), (12, 0), (12, 1)):
        with monkeypatch.context() as mp:
            mock_cuda_target(mp, cap)
            _assert_trellis_int8_prepared(prep_moe(x_cap, w_32), 2, 256)


def _assert_trellis_cuda_graph_replay(
    weights: MoEFixture,
    w_i8: MoEFixture,
    x_buf: torch.Tensor,
    ids_buf: torch.Tensor,
    wts_buf: torch.Tensor,
) -> None:
    out_g = torch.empty_like(x_buf)
    prep = prep_moe(x_buf, weights)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        call_moe(prep, weights, ids_buf, wts_buf, out=out_g)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        call_moe(prep, weights, ids_buf, wts_buf, out=out_g)
    x_buf.copy_(torch.randn_like(x_buf) * 0.25)
    prep_new = prep_moe(x_buf, weights)
    prep.data.copy_(prep_new.data)
    assert prep.scale is not None
    assert prep_new.scale is not None
    prep.scale.copy_(prep_new.scale)
    out_g.zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_g, call_moe(x_buf, w_i8, ids_buf, wts_buf))


def test_gpu_sm80_trellis_midbatch_avgm_dispatch_parity_compile_and_cudagraph() -> None:
    torch.manual_seed(1480)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    num_slots, hidden, inter, top_k = 64, 256, 256, 3
    weights = make_trellis_moe_weights(
        num_slots,
        hidden,
        inter,
        group_size=64,
        up_block_size=256,
        down_block_size=256,
        code_bits=4.5,
        dtype=dtype,
        device=device,
        seed=1481,
    )
    w_i8 = decode_trellis_moe_weights_to_int8(weights)

    def _make_batch(rows: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = torch.randn((rows, hidden), device=device, dtype=dtype) * 0.25
        ids = torch.stack(
            [torch.randperm(num_slots, device=device)[:top_k] for _ in range(rows)]
        ).to(torch.int64)
        wts = torch.softmax(torch.randn((rows, top_k), device=device, dtype=torch.float32), dim=-1)
        return x, ids, wts.to(dtype)

    # rows=20 -> pairs=60 <= 64 stays on bucketed dp4a GEMV and matches INT8 bit-exact.
    x20, ids20, wts20 = _make_batch(20)
    out20, launches20 = record_triton_launches(lambda: call_moe(x20, weights, ids20, wts20))
    assert "moe_bucket_tokens_kernel" in launches20
    assert sum("moe_trellis_dp4a_w8a8_gemv_nvidia_kernel" in name for name in launches20) == 2
    assert not any("moe_trellis_w8a8_gemm_nvidia_kernel" in name for name in launches20)
    assert torch.equal(out20, call_moe(x20, w_i8, ids20, wts20))

    # active_slots_hint=8 raises avg_m to 7.5 -> routes to Gluon prefill while staying bit-exact.
    out20_hint, launches20_hint = record_triton_launches(
        lambda: call_moe(x20, weights, ids20, wts20, active_slots_hint=8)
    )
    assert sum("moe_trellis_w8a8_gemm_nvidia_kernel" in name for name in launches20_hint) == 2
    assert not any("moe_trellis_dp4a_w8a8_gemv_nvidia_kernel" in name for name in launches20_hint)
    assert torch.equal(out20_hint, out20)

    # rows=36 -> >32 and pairs=108 > 64 switches to Gluon prefill and matches INT8 bit-exact.
    x36, ids36, wts36 = _make_batch(36)
    out36, launches36 = record_triton_launches(lambda: call_moe(x36, weights, ids36, wts36))
    assert sum("moe_trellis_w8a8_gemm_nvidia_kernel" in name for name in launches36) == 2
    assert not any("moe_trellis_dp4a_w8a8_gemv_nvidia_kernel" in name for name in launches36)
    assert torch.equal(out36, call_moe(x36, w_i8, ids36, wts36))

    # Dynamic torch.compile(fullgraph=True, dynamic=True) stays single-frame across M=5..36.
    def _run(inp: torch.Tensor, r_ids: torch.Tensor, r_wts: torch.Tensor) -> torch.Tensor:
        return call_moe(inp, weights, r_ids, r_wts)

    torch._dynamo.reset()
    counter = CompileCounter()
    counted = torch.compile(_run, fullgraph=True, dynamic=True, backend=counter)
    with torch.inference_mode():
        for rows in (5, 12, 20, 24, 36):
            counted(*_make_batch(rows))
    assert counter.frame_count == 1

    torch._dynamo.reset()
    compiled = torch.compile(_run, fullgraph=True, dynamic=True)
    with torch.inference_mode():
        assert torch.equal(compiled(x20, ids20, wts20), out20)
        assert torch.equal(compiled(x36, ids36, wts36), out36)

    _assert_trellis_cuda_graph_replay(weights, w_i8, x20, ids20, wts20)


def test_gpu_sm80_plus_trellis_w8a8_m1_fused_down_contracts() -> None:
    """Verify NVIDIA SM80+ M=1 parallel-expert fused Trellis down_proj contracts."""
    torch.manual_seed(9940)
    device = torch.device("cuda")
    num_slots, hidden, inter = 12, 512, 512
    slot_map = torch.full((24,), -1, device=device, dtype=torch.int64)
    slot_map[2 : 2 + num_slots] = torch.arange(num_slots, device=device, dtype=torch.int64)

    for idx, (bs, bpw, top_k, dtype) in enumerate(
        (
            (256, 4.0, 8, torch.bfloat16),
            (256, 5.0, 3, torch.bfloat16),
            (128, 4.5, 6, torch.float16),
            (64, 5.5, 4, torch.float32),
        )
    ):
        w = make_trellis_moe_weights(
            num_slots,
            hidden,
            inter,
            group_size=64,
            dtype=dtype,
            device=device,
            seed=9941 + idx,
            up_block_size=bs,
            down_block_size=bs,
            code_bits=bpw,
        )
        w_i8 = decode_trellis_moe_weights_to_int8(w)
        x = torch.randn((1, hidden), device=device, dtype=dtype) * 0.25
        prep = prep_moe(x, w)
        ids = torch.arange(top_k, device=device, dtype=torch.int64).unsqueeze(0)
        wts = torch.softmax(torch.randn((1, top_k), device=device, dtype=torch.float32), dim=-1).to(
            dtype
        )

        actual, launches = record_triton_launches(
            lambda x=x, w=w, ids=ids, wts=wts, prep=prep: call_moe(prep, w, ids, wts)
        )
        assert launches == [
            "moe_trellis_dp4a_w8a8_up_swiglu_nvidia_kernel",
            "moe_int8_activate_quant_kernel",
            "moe_trellis_dp4a_w8a8_down_fused_nvidia_kernel",
        ]
        assert_matches_reference(
            actual,
            reference_for_weights(x, w_i8, ids, wts),
            weight_format="convrot_trellis",
            dtype=dtype,
        )

        # Partial hits + accumulate=True, and all-miss -0.0 / zero handling via expert_to_slot.
        mixed_ids = (ids + 2).clamp(max=23)
        mixed_ids[0, 0] = 0
        base = torch.randn((1, hidden), device=device, dtype=dtype) * 0.5
        out_acc = base.clone()
        call_moe(
            prep,
            w,
            mixed_ids,
            wts,
            expert_to_slot=slot_map,
            out=out_acc,
            accumulate=True,
        )
        ref_acc = base.to(torch.float32) + reference_for_weights(
            x, w_i8, mixed_ids, wts, expert_to_slot=slot_map
        ).to(device=device, dtype=torch.float32)
        assert_matches_reference(
            out_acc, ref_acc.to(dtype), weight_format="convrot_trellis", dtype=dtype
        )

        miss_ids = torch.zeros_like(ids)
        sentinel = torch.full((1, hidden), -0.0, device=device, dtype=dtype)
        call_moe(
            prep,
            w,
            miss_ids,
            wts,
            expert_to_slot=slot_map,
            out=sentinel,
            accumulate=True,
        )
        assert torch.equal(
            sentinel.view(torch.uint8), torch.full_like(sentinel, -0.0).view(torch.uint8)
        )
        out_zero = torch.ones((1, hidden), device=device, dtype=dtype)
        call_moe(
            prep,
            w,
            miss_ids,
            wts,
            expert_to_slot=slot_map,
            out=out_zero,
            accumulate=False,
        )
        assert torch.all(out_zero == 0)


def test_gpu_sm80_plus_trellis_w8a8_m1_fused_down_strided_compile_and_graph() -> None:
    """Verify strided-slot metadata, top_k=1 fallback, torch.compile, and CUDA Graph on M=1."""
    torch.manual_seed(9960)
    device = torch.device("cuda")
    w_full = make_trellis_moe_weights(
        8,
        512,
        512,
        group_size=64,
        dtype=torch.bfloat16,
        device=device,
        seed=9960,
        up_block_size=256,
        down_block_size=256,
        code_bits=4.5,
    )
    assert w_full.gate_up_row_offsets is not None
    assert w_full.down_row_offsets is not None
    assert w_full.gate_up_slot_offsets is not None
    assert w_full.down_slot_offsets is not None
    assert w_full.gate_up_block_scales is not None
    assert w_full.down_block_scales is not None
    w_strided = MoEFixture.from_quantized(
        w_full.gate_up_qdata,
        w_full.gate_up_scale[::2],
        w_full.down_qdata,
        w_full.down_scale[::2],
        logical_dtype=torch.bfloat16,
        group_size=64,
        activation_fn="swiglu",
        gate_up_row_offsets=w_full.gate_up_row_offsets[::2],
        down_row_offsets=w_full.down_row_offsets[::2],
        gate_up_slot_offsets=w_full.gate_up_slot_offsets[::2],
        down_slot_offsets=w_full.down_slot_offsets[::2],
        gate_up_block_scales=w_full.gate_up_block_scales[::2],
        down_block_scales=w_full.down_block_scales[::2],
        gate_up_block_size=256,
        down_block_size=256,
    )
    assert not w_strided.down_scale.is_contiguous()
    x_s = torch.randn((1, 512), device=device, dtype=torch.bfloat16) * 0.25
    ids_s = torch.tensor([[0, 1, 2, 3]], device=device, dtype=torch.int64)
    wts_s = torch.tensor([[0.1, 0.2, 0.3, 0.4]], device=device, dtype=torch.bfloat16)
    out_s, launches_s = record_triton_launches(lambda: call_moe(x_s, w_strided, ids_s, wts_s))
    assert "moe_trellis_dp4a_w8a8_down_fused_nvidia_kernel" in launches_s
    assert_matches_reference(
        out_s,
        reference_for_weights(x_s, decode_trellis_moe_weights_to_int8(w_strided), ids_s, wts_s),
        weight_format="convrot_trellis",
        dtype=torch.bfloat16,
    )

    # top_k=1 uses unfused GEMV + weighted_reduce; top_k=8 works under torch.compile & CUDA Graph.
    w_full_i8 = decode_trellis_moe_weights_to_int8(w_full)
    ids_k1 = torch.tensor([[2]], device=device, dtype=torch.int64)
    wts_k1 = torch.tensor([[0.75]], device=device, dtype=torch.bfloat16)
    out_k1, launches_k1 = record_triton_launches(lambda: call_moe(x_s, w_full, ids_k1, wts_k1))
    assert "moe_trellis_dp4a_w8a8_down_fused_nvidia_kernel" not in launches_k1
    assert "moe_m1_weighted_reduce_kernel" in launches_k1
    assert_matches_reference(
        out_k1,
        reference_for_weights(x_s, w_full_i8, ids_k1, wts_k1),
        weight_format="convrot_trellis",
        dtype=torch.bfloat16,
    )

    ids_k8 = torch.arange(8, device=device, dtype=torch.int64).unsqueeze(0)
    wts_k8 = torch.full((1, 8), 0.125, device=device, dtype=torch.bfloat16)
    ref_k8 = reference_for_weights(x_s, w_full_i8, ids_k8, wts_k8)
    compiled_fn = torch.compile(
        lambda a, i, wt: call_moe(a, w_full, i, wt), fullgraph=True, dynamic=True
    )
    assert_matches_reference(
        compiled_fn(x_s, ids_k8, wts_k8),
        ref_k8,
        weight_format="convrot_trellis",
        dtype=torch.bfloat16,
    )

    prep_g = prep_moe(x_s, w_full)
    out_g = torch.randn_like(x_s)
    base_g = out_g.clone()
    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        call_moe(prep_g, w_full, ids_k8, wts_k8, out=out_g, accumulate=True)
    out_g.copy_(base_g)
    graph.replay()
    torch.cuda.synchronize()
    assert_matches_reference(
        out_g,
        (base_g.to(torch.float32) + ref_k8.to(device=device, dtype=torch.float32)).to(
            torch.bfloat16
        ),
        weight_format="convrot_trellis",
        dtype=torch.bfloat16,
    )


def test_gpu_sm80_plus_trellis_w8a8_mtp_batched_adaptive_tiles() -> None:
    """Verify M=2..16 NVIDIA Trellis MTP adaptive tile-fill dispatch across routing patterns."""
    torch.manual_seed(9970)
    device = torch.device("cuda")
    num_slots, top_k, hidden, inter = 64, 4, 512, 512

    for idx, (bs, bpw) in enumerate(((256, 4.0), (256, 5.0), (128, 4.5), (64, 4.0))):
        w = make_trellis_moe_weights(
            num_slots,
            hidden,
            inter,
            group_size=64,
            dtype=torch.bfloat16,
            device=device,
            seed=9971 + idx,
            up_block_size=bs,
            down_block_size=bs,
            code_bits=bpw,
        )
        w_i8 = decode_trellis_moe_weights_to_int8(w)
        for rows in (2, 3, 4, 8, 16):
            x = torch.randn((rows, hidden), device=device, dtype=torch.bfloat16) * 0.25
            wts = torch.softmax(
                torch.randn((rows, top_k), device=device, dtype=torch.float32), dim=-1
            ).to(torch.bfloat16)
            prep = prep_moe(x, w)
            ids_shared = torch.arange(top_k, device=device, dtype=torch.int64).expand(rows, top_k)
            ids_disjoint = (
                torch.arange(rows * top_k, device=device, dtype=torch.int64).reshape(rows, top_k)
                % num_slots
            )
            ids_mixed = ids_disjoint.clone()
            ids_mixed[:, :2] = torch.tensor([0, 1], device=device, dtype=torch.int64)
            ids_mixed[-1, -1] = -1
            for name, ids in (
                ("shared", ids_shared),
                ("mixed", ids_mixed),
                ("disjoint", ids_disjoint),
            ):
                actual, launches = record_triton_launches(
                    lambda x=x, w=w, ids=ids, wts=wts, prep=prep: call_moe(prep, w, ids, wts)
                )
                assert sum("moe_trellis_dp4a_w8a8_gemv_nvidia_kernel" in n for n in launches) >= 2
                assert torch.equal(actual, call_moe(x, w_i8, ids, wts)), (
                    f"bs={bs} rows={rows} {name}"
                )

        if bs == 256 and bpw == 4.0:
            x4 = torch.randn((4, hidden), device=device, dtype=torch.bfloat16) * 0.25
            ids4 = torch.tensor(
                [[0, 1, 2, 3], [0, 1, 4, 5], [0, 1, 6, 7], [0, 1, 8, -1]],
                device=device,
                dtype=torch.int64,
            )
            wts4 = torch.full((4, top_k), 0.25, device=device, dtype=torch.bfloat16)
            expected4 = call_moe(x4, w_i8, ids4, wts4)
            compiled_mtp = torch.compile(
                lambda a, i, wt, w_cur=w: call_moe(a, w_cur, i, wt), fullgraph=True, dynamic=True
            )
            assert torch.equal(compiled_mtp(x4, ids4, wts4), expected4)
            prep4, out4 = prep_moe(x4, w), torch.empty_like(x4)
            graph = torch.cuda.CUDAGraph()
            torch.cuda.synchronize()
            with torch.cuda.graph(graph):
                call_moe(prep4, w, ids4, wts4, out=out4)
            out4.zero_()
            graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(out4, expected4)


def test_gpu_sm80_plus_trellis_w8a8_m1_fused_down_variable_row_tail_coop() -> None:
    """Verify M=1 fused-down cooperative tail across variable-row weights, odd K, and graphs."""
    torch.manual_seed(9980)
    device = torch.device("cuda")
    dtype = torch.bfloat16

    # Cover all block sizes, variable-row (2..6 bpw) and <=4 bpw, even and odd blocks_per_row
    # (including blocks_per_row == 1 and == 3), and all top_k % 4 remainders.
    configs = (
        (256, 512, 256, 6.0, (2, 5, 6, 9)),  # bs=256, bpr=1 (odd!), variable 2..6 bpw
        (256, 512, 512, 6.0, (2, 3, 6, 7, 8, 9, 10)),  # bs=256, bpr=2, variable 2..6 bpw
        (256, 512, 768, 6.0, (2, 6, 9)),  # bs=256, bpr=3 (odd!), variable 2..6 bpw
        (256, 512, 512, 4.0, (2, 6, 9)),  # bs=256, bpr=2, <=4.0 bpw
        (128, 512, 384, 6.0, (2, 6, 9)),  # bs=128, bpr=3 (odd!), variable 2..6 bpw
        (64, 512, 192, 6.0, (2, 6, 9)),  # bs=64, bpr=3, top_k=2 coop + top_k=6/9 standard
    )
    for idx, (bs, hidden, inter, code_bits, top_ks) in enumerate(configs):
        num_slots = 12
        w = make_trellis_moe_weights(
            num_slots,
            hidden,
            inter,
            group_size=64,
            dtype=dtype,
            device=device,
            seed=9981 + idx,
            up_block_size=bs,
            down_block_size=bs,
            code_bits=code_bits,
        )
        w_i8 = decode_trellis_moe_weights_to_int8(w)
        x = torch.randn((1, hidden), device=device, dtype=dtype) * 0.25
        prep = prep_moe(x, w)
        for top_k in top_ks:
            ids = torch.arange(top_k, device=device, dtype=torch.int64).unsqueeze(0)
            wts = torch.softmax(
                torch.randn((1, top_k), device=device, dtype=torch.float32), dim=-1
            ).to(dtype)
            actual, launches = record_triton_launches(
                lambda x=x, w=w, ids=ids, wts=wts, prep=prep: call_moe(
                    prep if prep is not None else x, w, ids, wts
                )
            )
            assert launches == [
                "moe_trellis_dp4a_w8a8_up_swiglu_nvidia_kernel",
                "moe_int8_activate_quant_kernel",
                "moe_trellis_dp4a_w8a8_down_fused_nvidia_kernel",
            ]
            assert_matches_reference(
                actual,
                reference_for_weights(x, w_i8, ids, wts),
                weight_format="convrot_trellis",
                dtype=dtype,
            )

    # Partial slot maps (misses in both full pass and cooperative tail), accumulate=True -0.0
    # preservation, torch.compile(fullgraph=True, dynamic=True), and CUDA Graph for top_k in (6, 9).
    w_q4 = make_trellis_moe_weights(
        12,
        512,
        512,
        group_size=64,
        dtype=dtype,
        device=device,
        seed=9995,
        up_block_size=256,
        down_block_size=256,
        code_bits=6.0,
    )
    w_q4_i8 = decode_trellis_moe_weights_to_int8(w_q4)
    x_q4 = torch.randn((1, 512), device=device, dtype=dtype) * 0.25
    prep_q4 = prep_moe(x_q4, w_q4)
    slot_map = torch.full((24,), -1, device=device, dtype=torch.int64)
    slot_map[2:14] = torch.arange(12, device=device, dtype=torch.int64)
    compiled_fn = torch.compile(
        lambda a, i, wt: call_moe(a, w_q4, i, wt), fullgraph=True, dynamic=True
    )

    for top_k in (6, 9):
        ids = torch.arange(top_k, device=device, dtype=torch.int64).unsqueeze(0)
        wts = torch.softmax(torch.randn((1, top_k), device=device, dtype=torch.float32), dim=-1).to(
            dtype
        )
        # Miss expert 0 (in main pass) and last expert (in cooperative tail).
        mixed_ids = ids + 2
        mixed_ids[0, 0] = 0
        mixed_ids[0, -1] = 1
        base = torch.randn((1, 512), device=device, dtype=dtype) * 0.5
        out_acc = base.clone()
        call_moe(
            prep_q4,
            w_q4,
            mixed_ids,
            wts,
            expert_to_slot=slot_map,
            out=out_acc,
            accumulate=True,
        )
        ref_acc = base.to(torch.float32) + reference_for_weights(
            x_q4, w_q4_i8, mixed_ids, wts, expert_to_slot=slot_map
        ).to(device=device, dtype=torch.float32)
        assert_matches_reference(
            out_acc, ref_acc.to(dtype), weight_format="convrot_trellis", dtype=dtype
        )

        # All-miss leaves -0.0 untouched on accumulate=True and zeros on accumulate=False.
        miss_ids = torch.zeros_like(ids)
        sentinel = torch.full((1, 512), -0.0, device=device, dtype=dtype)
        call_moe(
            prep_q4,
            w_q4,
            miss_ids,
            wts,
            expert_to_slot=slot_map,
            out=sentinel,
            accumulate=True,
        )
        assert torch.equal(
            sentinel.view(torch.uint8), torch.full_like(sentinel, -0.0).view(torch.uint8)
        )
        out_zero = torch.ones((1, 512), device=device, dtype=dtype)
        call_moe(
            prep_q4,
            w_q4,
            miss_ids,
            wts,
            expert_to_slot=slot_map,
            out=out_zero,
            accumulate=False,
        )
        assert torch.all(out_zero == 0)

        # torch.compile(fullgraph=True, dynamic=True) + CUDA Graph parity.
        ref = reference_for_weights(x_q4, w_q4_i8, ids, wts)
        assert_matches_reference(
            compiled_fn(x_q4, ids, wts), ref, weight_format="convrot_trellis", dtype=dtype
        )
        out_g = base.clone()
        graph = torch.cuda.CUDAGraph()
        torch.cuda.synchronize()
        with torch.cuda.graph(graph):
            call_moe(prep_q4, w_q4, ids, wts, out=out_g, accumulate=True)
        out_g.copy_(base)
        graph.replay()
        torch.cuda.synchronize()
        assert_matches_reference(
            out_g,
            (base.to(torch.float32) + ref.to(device=device, dtype=torch.float32)).to(dtype),
            weight_format="convrot_trellis",
            dtype=dtype,
        )


def _assert_nvidia_up_swiglu_strided_and_misses(device: torch.device) -> None:
    """Verify strided expert metadata views (has_slot_stride) and partial/all-miss routing."""
    # 1. Strided expert metadata views (w[::2] stride(0) = 2x dense) + partial misses + odd bpr=3.
    hidden = 768
    inter = 256
    num_slots_full = 8
    w_full = make_trellis_moe_weights(
        num_slots_full,
        hidden,
        inter,
        group_size=64,
        activation_fn="swiglu",
        up_first=True,
        dtype=torch.bfloat16,
        device=device,
        seed=11224,
        up_block_size=256,
        down_block_size=256,
        code_bits=6.0,
        gate_bound=5.0,
        up_bound=6.0,
        gate_alpha=1.2,
        up_bias=0.3,
    )
    gu_base = w_full.gate_up
    dn_base = w_full.down
    assert isinstance(gu_base, ConvRotTrellisTensor)
    assert isinstance(dn_base, ConvRotTrellisTensor)
    gu_strided = ConvRotTrellisTensor.from_quantized(
        gu_base.bitstreams,
        gu_base.block_scales[::2],
        gu_base.scale[::2],
        gu_base.row_offsets[::2],
        block_size=gu_base.block_size,
        group_size=gu_base.group_size,
        logical_dtype=gu_base.dtype,
        slot_offsets=gu_base.slot_offsets[::2].contiguous(),
    )
    dn_strided = ConvRotTrellisTensor.from_quantized(
        dn_base.bitstreams,
        dn_base.block_scales[::2],
        dn_base.scale[::2],
        dn_base.row_offsets[::2],
        block_size=dn_base.block_size,
        group_size=dn_base.group_size,
        logical_dtype=dn_base.dtype,
        slot_offsets=dn_base.slot_offsets[::2].contiguous(),
    )
    w_strided = MoEFixture(
        gate_up=gu_strided,
        down=dn_strided,
        activation_fn=w_full.activation_fn,
        up_first=w_full.up_first,
        gate_bound=w_full.gate_bound,
        up_bound=w_full.up_bound,
        gate_alpha=w_full.gate_alpha,
        up_bias=w_full.up_bias,
    )
    w_strided_i8 = decode_trellis_moe_weights_to_int8(w_strided)
    x = torch.randn((1, hidden), device=device, dtype=torch.bfloat16) * 0.25
    slot_map = torch.tensor([2, -1, 0, 3, -1, 1], device=device, dtype=torch.int64)
    ids = torch.tensor([[0, 1, 3, 4, 5]], device=device, dtype=torch.int64)
    wts = torch.tensor([[0.3, 0.2, 0.25, 0.1, 0.15]], device=device, dtype=torch.bfloat16)
    prep_strided = prep_moe(x, w_strided)
    actual, launches = record_triton_launches(
        lambda: call_moe(
            prep_strided,
            w_strided,
            ids,
            wts,
            expert_to_slot=slot_map,
        )
    )
    assert launches == [
        "moe_trellis_dp4a_w8a8_up_swiglu_nvidia_kernel",
        "moe_int8_activate_quant_kernel",
        "moe_trellis_dp4a_w8a8_down_fused_nvidia_kernel",
    ]
    expected_i8 = call_moe(x, w_strided_i8, ids, wts, expert_to_slot=slot_map)
    assert torch.equal(actual, expected_i8)

    # 2. All-miss routing produces zero output cleanly without mutating unmapped pairs.
    ids_miss = torch.tensor([[1, 4, 1, 4]], device=device, dtype=torch.int64)
    wts_miss = torch.full((1, 4), 0.25, device=device, dtype=torch.bfloat16)
    actual_miss = call_moe(x, w_strided, ids_miss, wts_miss, expert_to_slot=slot_map)
    assert torch.equal(actual_miss, torch.zeros_like(actual_miss))


def test_gpu_sm80_plus_trellis_w8a8_m1_fused_up_swiglu_variable_row() -> None:
    """Verify M=1 fused SwiGLU up_proj across variable-row bpw, odd bpr/inter, dtypes, & graphs."""
    torch.manual_seed(9973)
    device = torch.device("cuda")

    # 1. Mixed variable-row (2..6 bpw across paired gate/up rows), even & odd blocks_per_row
    #    (bpr=1, 2, 3, 8), bs=64/128/256, dtypes bf16/fp16/fp32, up_first, clamped/affine,
    #    and bit-exact torch.equal parity vs ConvRot INT8.
    cases: tuple[
        tuple[
            int,
            int,
            int,
            int,
            torch.dtype,
            bool,
            float | None,
            float | None,
            float | None,
            float | None,
        ],
        ...,
    ] = (
        (256, 2048, 512, 9, torch.bfloat16, False, None, None, None, None),
        (256, 768, 256, 6, torch.bfloat16, True, 6.0, 7.0, 1.25, 0.5),
        (256, 256, 256, 4, torch.float16, False, 5.0, None, None, None),
        (128, 384, 256, 5, torch.float16, True, None, 6.0, 0.85, -0.25),
        (64, 192, 128, 3, torch.float32, False, 4.0, 5.0, 1.1, 0.2),
    )
    for idx, (bs, hidden, inter, top_k, dtype, up_first, gb, ub, ga, ubi) in enumerate(cases):
        num_slots = max(12, top_k + 2)
        w = make_trellis_moe_weights(
            num_slots,
            hidden,
            inter,
            group_size=64,
            activation_fn="swiglu",
            up_first=up_first,
            dtype=dtype,
            device=device,
            seed=11050 + idx,
            up_block_size=bs,
            down_block_size=bs,
            code_bits=3.5 if idx == 2 else 6.0,
            gate_bound=gb,
            up_bound=ub,
            gate_alpha=ga,
            up_bias=ubi,
        )
        w_i8 = decode_trellis_moe_weights_to_int8(w)
        x = torch.randn((1, hidden), device=device, dtype=dtype) * 0.25
        prep = prep_moe(x, w)
        ids = torch.arange(top_k, device=device, dtype=torch.int64).unsqueeze(0)
        wts = torch.softmax(torch.randn((1, top_k), device=device, dtype=torch.float32), dim=-1).to(
            dtype
        )

        actual, launches = record_triton_launches(
            lambda x=x, w=w, ids=ids, wts=wts, prep=prep: call_moe(prep, w, ids, wts)
        )
        assert launches == [
            "moe_trellis_dp4a_w8a8_up_swiglu_nvidia_kernel",
            "moe_int8_activate_quant_kernel",
            "moe_trellis_dp4a_w8a8_down_fused_nvidia_kernel",
        ]
        expected_i8 = call_moe(x, w_i8, ids, wts)
        if dtype in (torch.bfloat16, torch.float16) or top_k <= 2:
            assert torch.equal(actual, expected_i8), f"bit-exact mismatch on case {idx}"
        else:
            # FP32 down_fused parallel-warp reduction differs from serial INT8 by <=1 ULP for k>=3.
            torch.testing.assert_close(actual, expected_i8, atol=1e-6, rtol=1e-6)
        assert_matches_reference(
            actual,
            reference_for_weights(x, w_i8, ids, wts),
            weight_format="convrot_trellis",
            dtype=dtype,
        )

    # 2. gelu_tanh stays on the unfused GEMV kernel and stays bit-exact.
    w_gelu = make_trellis_moe_weights(
        8,
        512,
        256,
        group_size=64,
        activation_fn="gelu_tanh",
        dtype=torch.bfloat16,
        device=device,
        seed=11101,
        up_block_size=256,
        down_block_size=256,
        code_bits=4.5,
    )
    w_gelu_i8 = decode_trellis_moe_weights_to_int8(w_gelu)
    x_g = torch.randn((1, 512), device=device, dtype=torch.bfloat16) * 0.25
    ids_g = torch.tensor([[0, 3, 5, 7]], device=device, dtype=torch.int64)
    wts_g = torch.full((1, 4), 0.25, device=device, dtype=torch.bfloat16)
    prep_g = prep_moe(x_g, w_gelu)
    actual_g, launches_g = record_triton_launches(lambda: call_moe(prep_g, w_gelu, ids_g, wts_g))
    assert launches_g == [
        "moe_trellis_dp4a_w8a8_gemv_nvidia_kernel",
        "moe_int8_activate_quant_kernel",
        "moe_trellis_dp4a_w8a8_down_fused_nvidia_kernel",
    ]
    assert torch.equal(actual_g, call_moe(x_g, w_gelu_i8, ids_g, wts_g))

    # 3. Strided expert metadata views (has_slot_stride=True), partial & all-miss routing.
    _assert_nvidia_up_swiglu_strided_and_misses(device)

    # 4. torch.compile(fullgraph=True, dynamic=True) + CUDA Graph on variable-row M=1 fused SwiGLU.
    w_var = make_trellis_moe_weights(
        12,
        512,
        512,
        group_size=64,
        activation_fn="swiglu",
        dtype=torch.bfloat16,
        device=device,
        seed=11199,
        up_block_size=256,
        down_block_size=256,
        code_bits=6.0,
    )
    w_var_i8 = decode_trellis_moe_weights_to_int8(w_var)
    x_v = torch.randn((1, 512), device=device, dtype=torch.bfloat16) * 0.25
    ids_v = torch.arange(9, device=device, dtype=torch.int64).unsqueeze(0)
    wts_v = torch.full((1, 9), 1.0 / 9.0, device=device, dtype=torch.bfloat16)
    expected_v = call_moe(x_v, w_var_i8, ids_v, wts_v)
    compiled_fn = torch.compile(
        lambda a, i, wt: call_moe(a, w_var, i, wt), fullgraph=True, dynamic=True
    )
    assert torch.equal(compiled_fn(x_v, ids_v, wts_v), expected_v)

    prep_v = prep_moe(x_v, w_var)
    out_v = torch.empty_like(x_v)
    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        call_moe(prep_v, w_var, ids_v, wts_v, out=out_v)
    out_v.zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_v, expected_v)


def test_gpu_sm80_plus_trellis_w8a8_bs256_align8_and_4b_fallback() -> None:
    """Verify bs=256 MoE uses 8B v2.u32 loads on 8B-aligned slots and falls back on 4B qdata."""
    device = torch.device("cuda")
    w_base = make_trellis_moe_weights(
        12,
        512,
        512,
        group_size=256,
        activation_fn="swiglu",
        dtype=torch.bfloat16,
        device=device,
        seed=11220,
        up_block_size=256,
        down_block_size=256,
        code_bits=6.0,
    )
    assert w_base.gate_up_slot_offsets is not None
    assert w_base.down_slot_offsets is not None
    assert w_base.gate_up_row_offsets is not None
    assert w_base.down_row_offsets is not None
    assert w_base.gate_up_block_scales is not None
    assert w_base.down_block_scales is not None
    assert w_base.gate_up_scale is not None
    assert w_base.down_scale is not None

    def _wrap(
        qdata: torch.Tensor,
        bscales: torch.Tensor,
        scale: torch.Tensor,
        roff: torch.Tensor,
        soff: torch.Tensor,
    ) -> ConvRotTrellisTensor:
        return ConvRotTrellisTensor.from_quantized(
            qdata,
            bscales,
            scale,
            roff,
            block_size=256,
            group_size=256,
            logical_dtype=torch.bfloat16,
            slot_offsets=soff,
        )

    # 1. 8-byte-aligned (non-16B) slot_offsets stay on the fused bs=256 dp4a v2.u32 path.
    up_q8, up_off8 = repack_trellis_with_gap(
        w_base.gate_up_qdata,
        w_base.gate_up_row_offsets,
        w_base.gate_up_slot_offsets,
        w_base.gate_up_block_scales.shape[2],
        gap_bytes=8,
    )
    dn_q8, dn_off8 = repack_trellis_with_gap(
        w_base.down_qdata,
        w_base.down_row_offsets,
        w_base.down_slot_offsets,
        w_base.down_block_scales.shape[2],
        gap_bytes=8,
    )
    assert int(up_off8[1].item()) % 16 == 8
    assert int(dn_off8[1].item()) % 16 == 8
    w_gap8 = replace(
        w_base,
        gate_up=_wrap(
            up_q8,
            w_base.gate_up_block_scales,
            w_base.gate_up_scale,
            w_base.gate_up_row_offsets,
            up_off8,
        ),
        down=_wrap(
            dn_q8,
            w_base.down_block_scales,
            w_base.down_scale,
            w_base.down_row_offsets,
            dn_off8,
        ),
    )
    w_i8 = decode_trellis_moe_weights_to_int8(w_gap8)
    for rows in (1, 4):
        x = torch.randn((rows, 512), device=device, dtype=torch.bfloat16) * 0.25
        ids = torch.arange(rows * 4, device=device, dtype=torch.int64).view(rows, 4) % 12
        wts = torch.full((rows, 4), 0.25, device=device, dtype=torch.bfloat16)
        actual, launches = record_triton_launches(
            lambda x=x, ids=ids, wts=wts: call_moe(x, w_gap8, ids, wts)
        )
        if rows == 1:
            assert "moe_trellis_dp4a_w8a8_up_swiglu_nvidia_kernel" in launches
            assert "moe_trellis_dp4a_w8a8_down_fused_nvidia_kernel" in launches
        else:
            assert "moe_trellis_dp4a_w8a8_gemv_nvidia_kernel" in launches
        assert torch.equal(actual, call_moe(x, w_i8, ids, wts))

    # 2. 4B-not-8B qdata base pointers fall back cleanly without misaligned-address faults.
    w_q4 = replace(
        w_base,
        gate_up=_wrap(
            shift_qdata_by_4b(up_q8),
            w_base.gate_up_block_scales,
            w_base.gate_up_scale,
            w_base.gate_up_row_offsets,
            up_off8,
        ),
        down=_wrap(
            shift_qdata_by_4b(dn_q8),
            w_base.down_block_scales,
            w_base.down_scale,
            w_base.down_row_offsets,
            dn_off8,
        ),
    )
    x1 = torch.randn((1, 512), device=device, dtype=torch.bfloat16) * 0.25
    ids1 = torch.tensor([[0, 1, 2, 3]], device=device, dtype=torch.int64)
    wts1 = torch.full((1, 4), 0.25, device=device, dtype=torch.bfloat16)
    out_q4, launches_q4 = record_triton_launches(lambda: call_moe(x1, w_q4, ids1, wts1))
    assert "moe_trellis_dp4a_w8a8_up_swiglu_nvidia_kernel" not in launches_q4
    assert "moe_trellis_dp4a_w8a8_down_fused_nvidia_kernel" not in launches_q4
    assert_matches_reference(
        out_q4,
        reference_for_weights(x1, w_i8, ids1, wts1),
        weight_format="convrot_trellis",
        dtype=torch.bfloat16,
    )


def test_gpu_sm80_plus_trellis_w8a8_m1_pdl_and_router_graph() -> None:
    """Verify M=1 MoE PDL CUDA Graph replay (full prep->up->act->down & router->prepared)."""
    device = torch.device("cuda")
    torch.manual_seed(11200)
    w_var = make_trellis_moe_weights(
        12,
        512,
        512,
        group_size=64,
        activation_fn="swiglu",
        dtype=torch.bfloat16,
        device=device,
        seed=11201,
        up_block_size=256,
        down_block_size=256,
        code_bits=6.0,
    )
    w_var_i8 = decode_trellis_moe_weights_to_int8(w_var)
    x_v = torch.randn((1, 512), device=device, dtype=torch.bfloat16) * 0.25
    ids_v = torch.arange(9, device=device, dtype=torch.int64).unsqueeze(0)
    wts_v = torch.full((1, 9), 1.0 / 9.0, device=device, dtype=torch.bfloat16)

    # Full internal PDL chain (prepare_input -> up_swiglu -> act_quant -> down_fused).
    static_x_full = x_v.clone()
    out_full = torch.empty_like(x_v)
    call_moe(static_x_full, w_var, ids_v, wts_v, out=out_full)
    torch.cuda.synchronize()
    graph_full = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph_full):
        call_moe(static_x_full, w_var, ids_v, wts_v, out=out_full)
    for replay_seed in (11210, 11211):
        torch.manual_seed(replay_seed)
        static_x_full.copy_(torch.randn_like(x_v) * 0.25)
        out_full.zero_()
        graph_full.replay()
        torch.cuda.synchronize()
        assert torch.equal(out_full, call_moe(static_x_full, w_var_i8, ids_v, wts_v))

    # Race-safety: moe_router writes topk_ids immediately before moe_ffn(PreparedActivation, ...).
    router_w = torch.randn((12, 512), device=device, dtype=torch.bfloat16) * 0.1
    static_x_r = x_v.clone()
    out_r = torch.empty_like(x_v)
    r_ids0, r_wts0 = moe_router(static_x_r, router_w, top_k=9, renormalize=True)
    prep0 = prep_moe(static_x_r, w_var)
    call_moe(prep0, w_var, r_ids0, r_wts0, out=out_r)
    torch.cuda.synchronize()
    graph_router = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph_router):
        prep_r = prep_moe(static_x_r, w_var)
        r_ids, r_wts = moe_router(static_x_r, router_w, top_k=9, renormalize=True)
        call_moe(prep_r, w_var, r_ids, r_wts, out=out_r)
    for replay_seed in (11220, 11221, 11222):
        torch.manual_seed(replay_seed)
        static_x_r.copy_(torch.randn_like(x_v) * 0.25)
        out_r.zero_()
        graph_router.replay()
        torch.cuda.synchronize()
        exp_ids, exp_wts = moe_router(static_x_r, router_w, top_k=9, renormalize=True)
        assert torch.equal(out_r, call_moe(static_x_r, w_var_i8, exp_ids, exp_wts))


def _assert_nvidia_batched_strided_and_misses(device: torch.device) -> None:
    """Verify batched strided metadata views (has_slot_stride=True) and partial/all-miss rows."""
    w_full = make_trellis_moe_weights(
        16,
        768,
        256,
        group_size=64,
        activation_fn="swiglu",
        up_first=True,
        dtype=torch.bfloat16,
        device=device,
        seed=11280,
        up_block_size=256,
        down_block_size=256,
        code_bits=6.0,
    )
    gu_b, dn_b = w_full.gate_up, w_full.down
    assert isinstance(gu_b, ConvRotTrellisTensor)
    assert isinstance(dn_b, ConvRotTrellisTensor)
    w_strided = MoEFixture(
        gate_up=ConvRotTrellisTensor.from_quantized(
            gu_b.bitstreams,
            gu_b.block_scales[::2],
            gu_b.scale[::2],
            gu_b.row_offsets[::2],
            block_size=gu_b.block_size,
            group_size=gu_b.group_size,
            logical_dtype=gu_b.dtype,
            slot_offsets=gu_b.slot_offsets[::2].contiguous(),
        ),
        down=ConvRotTrellisTensor.from_quantized(
            dn_b.bitstreams,
            dn_b.block_scales[::2],
            dn_b.scale[::2],
            dn_b.row_offsets[::2],
            block_size=dn_b.block_size,
            group_size=dn_b.group_size,
            logical_dtype=dn_b.dtype,
            slot_offsets=dn_b.slot_offsets[::2].contiguous(),
        ),
        activation_fn="swiglu",
        up_first=True,
    )
    w_strided_i8 = decode_trellis_moe_weights_to_int8(w_strided)
    slot_map = torch.tensor([0, -1, 1, 2, -1, 3, 4, 5, 6, 7], device=device, dtype=torch.int64)
    x_s = torch.randn((4, 768), device=device, dtype=torch.bfloat16) * 0.25
    ids_s = torch.tensor(
        [[0, 1, 2, 4], [0, 2, 3, 5], [0, 3, 6, 7], [1, 4, 1, 4]],
        device=device,
        dtype=torch.int64,
    )
    wts_s = torch.full((4, 4), 0.25, device=device, dtype=torch.bfloat16)
    actual_s = call_moe(x_s, w_strided, ids_s, wts_s, expert_to_slot=slot_map)
    expected_s = call_moe(x_s, w_strided_i8, ids_s, wts_s, expert_to_slot=slot_map)
    assert torch.equal(actual_s, expected_s)
    assert torch.equal(actual_s[3], torch.zeros_like(actual_s[3]))


def test_gpu_sm80_plus_trellis_w8a8_batched_pdl_router_graph_and_edge_cases() -> None:
    """Verify batched M=2..6 2-vs-4 GEMV parity, strided/misses, compile, & PDL CUDA Graphs."""
    device = torch.device("cuda")
    torch.manual_seed(11250)

    # 1. Mixed 1/2/3/4-token tile fills exercising both sides of the 2-vs-4 branch + v1/v3 masks,
    #    covering short-K static_bpr=1/2, dynamic bpr>=3, bs=64/128/256, and bf16/fp16/fp32.
    for idx, (bs, hidden, inter, dtype) in enumerate(
        (
            (256, 512, 256, torch.bfloat16),  # bs=256 static_bpr=1 (down) & 2 (up)
            (256, 512, 512, torch.bfloat16),  # bs=256 static_bpr=2
            (256, 768, 768, torch.bfloat16),  # bs=256 dynamic bpr=3 (split u32.cs)
            (128, 256, 128, torch.float16),  # bs=128 static_bpr=1 (down) & 2 (up)
            (128, 384, 256, torch.float16),  # bs=128 static_bpr=2 (down) & dynamic (up)
            (64, 192, 128, torch.float32),
        )
    ):
        w = make_trellis_moe_weights(
            20,
            hidden,
            inter,
            group_size=64,
            activation_fn="swiglu",
            dtype=dtype,
            device=device,
            seed=11260 + idx,
            up_block_size=bs,
            down_block_size=bs,
            code_bits=6.0,
        )
        w_i8 = decode_trellis_moe_weights_to_int8(w)
        # Rows=6 with explicit slot multiplicities: slot 0 -> 4 hits, slot 1 -> 3 hits,
        # slot 2 -> 2 hits, slots 3..14 -> 1 hit each (exercises 1/2/3/4-token tiles in one call).
        ids6 = torch.tensor(
            [
                [0, 1, 2, 3],
                [0, 1, 2, 4],
                [0, 1, 5, 6],
                [0, 7, 8, 9],
                [10, 11, 12, 13],
                [14, 15, 16, 17],
            ],
            device=device,
            dtype=torch.int64,
        )
        for rows in (2, 4, 6):
            x = torch.randn((rows, hidden), device=device, dtype=dtype) * 0.25
            ids = ids6[:rows]
            wts = torch.softmax(
                torch.randn((rows, 4), device=device, dtype=torch.float32), dim=-1
            ).to(dtype)
            prep = prep_moe(x, w)
            actual, launches = record_triton_launches(
                lambda prep=prep, w=w, ids=ids, wts=wts: call_moe(prep, w, ids, wts)
            )
            assert launches == [
                "moe_bucket_tokens_kernel",
                "moe_trellis_dp4a_w8a8_gemv_nvidia_kernel",
                "moe_int8_activate_quant_kernel",
                "moe_trellis_dp4a_w8a8_gemv_nvidia_kernel",
                "moe_m1_weighted_reduce_kernel",
            ]
            expected_i8 = call_moe(x, w_i8, ids, wts)
            assert torch.equal(actual, expected_i8), f"mismatch on bs={bs} dtype={dtype} M={rows}"
            assert_matches_reference(
                actual,
                reference_for_weights(x, w_i8, ids, wts),
                weight_format="convrot_trellis",
                dtype=dtype,
            )

    # 2. Strided expert metadata (has_slot_stride=True), partial & all-miss routing.
    _assert_nvidia_batched_strided_and_misses(device)


def test_gpu_sm80_plus_trellis_w8a8_batched_pdl_and_router_graph() -> None:
    """Verify batched M=2..6 dynamic compile & 5-stage PDL CUDA Graphs (full & router->prepared)."""
    device = torch.device("cuda")
    torch.manual_seed(11289)
    w_g = make_trellis_moe_weights(
        64,
        512,
        512,
        group_size=64,
        activation_fn="swiglu",
        dtype=torch.bfloat16,
        device=device,
        seed=11290,
        up_block_size=256,
        down_block_size=256,
        code_bits=6.0,
    )
    w_g_i8 = decode_trellis_moe_weights_to_int8(w_g)
    compiled_fn = torch.compile(
        lambda a, i, wt: call_moe(a, w_g, i, wt), fullgraph=True, dynamic=True
    )
    router_w = torch.randn((64, 512), device=device, dtype=torch.bfloat16) * 0.1
    for rows in (2, 4, 6):
        x_m = torch.randn((rows, 512), device=device, dtype=torch.bfloat16) * 0.25
        r_ids0, r_wts0 = moe_router(x_m, router_w, top_k=9, renormalize=True)
        assert torch.equal(compiled_fn(x_m, r_ids0, r_wts0), call_moe(x_m, w_g_i8, r_ids0, r_wts0))

        # Full internal 5-stage PDL CUDA Graph.
        static_x = x_m.clone()
        out_full = torch.empty_like(x_m)
        call_moe(static_x, w_g, r_ids0, r_wts0, out=out_full)
        torch.cuda.synchronize()
        graph_full = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph_full):
            call_moe(static_x, w_g, r_ids0, r_wts0, out=out_full)
        for seed in (11300 + rows, 11310 + rows):
            torch.manual_seed(seed)
            static_x.copy_(torch.randn_like(x_m) * 0.25)
            out_full.zero_()
            graph_full.replay()
            torch.cuda.synchronize()
            assert torch.equal(out_full, call_moe(static_x, w_g_i8, r_ids0, r_wts0))

        # Race-safety: moe_router -> moe_ffn(PreparedActivation) inside CUDA Graph.
        static_xr = x_m.clone()
        out_r = torch.empty_like(x_m)
        prep0 = prep_moe(static_xr, w_g)
        call_moe(prep0, w_g, r_ids0, r_wts0, out=out_r)
        torch.cuda.synchronize()
        graph_router = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph_router):
            prep_r = prep_moe(static_xr, w_g)
            r_ids, r_wts = moe_router(static_xr, router_w, top_k=9, renormalize=True)
            call_moe(prep_r, w_g, r_ids, r_wts, out=out_r)
        for seed in (11320 + rows, 11330 + rows, 11340 + rows):
            torch.manual_seed(seed)
            static_xr.copy_(torch.randn_like(x_m) * 0.25)
            out_r.zero_()
            graph_router.replay()
            torch.cuda.synchronize()
            exp_ids, exp_wts = moe_router(static_xr, router_w, top_k=9, renormalize=True)
            assert torch.equal(out_r, call_moe(static_xr, w_g_i8, exp_ids, exp_wts))
