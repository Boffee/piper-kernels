"""NVIDIA SM80/SM120 GPU tests for ConvRot Trellis W8A8 MoE."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Any

import pytest
import torch
from _accelerators import mock_cuda_target
from _triton_inspection import record_triton_launches
from torch._dynamo.testing import CompileCounterWithBackend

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

_BF16, _FP16, _FP32 = torch.bfloat16, torch.float16, torch.float32
_UP_SWIGLU = "moe_trellis_dp4a_w8a8_up_swiglu_nvidia_kernel"
_GEMV = "moe_trellis_dp4a_w8a8_gemv_nvidia_kernel"
_DOWN_FUSED = "moe_trellis_dp4a_w8a8_down_fused_nvidia_kernel"
_GEMM = "moe_trellis_w8a8_gemm_nvidia_kernel"
_ACT_QUANT = "moe_int8_activate_quant_kernel"
_REDUCE = "moe_m1_weighted_reduce_kernel"
_BUCKET = "moe_bucket_tokens_kernel"
_DECODE_I8 = "trellis_decode_slots_int8_kernel"
_M1_SWIGLU_LAUNCHES = [_UP_SWIGLU, _ACT_QUANT, _DOWN_FUSED]
_BATCHED_LAUNCHES = [_BUCKET, _GEMV, _ACT_QUANT, _GEMV, _REDUCE]


def _assert_trellis_int8_prepared(prep: PreparedActivation, rows: int, hidden: int) -> None:
    assert prep.format == "convrot_int8"
    assert prep.data.shape == (rows, hidden)
    assert prep.data.dtype is torch.int8
    assert prep.scale is not None
    assert prep.scale.shape == (rows,)
    assert prep.scale.dtype is _FP32


def _make_trellis(
    num_slots: int,
    hidden: int,
    inter: int,
    *,
    up_bs: int = 256,
    dn_bs: int | None = None,
    bpw: float = 4.5,
    dtype: torch.dtype = _BF16,
    group_size: int = 64,
    act: ActivationKind = "swiglu",
    seed: int = 101,
    **kw: Any,
) -> MoEFixture:
    return make_trellis_moe_weights(
        num_slots,
        hidden,
        inter,
        group_size=group_size,
        activation_fn=act,
        dtype=dtype,
        device="cuda",
        seed=seed,
        up_block_size=up_bs,
        down_block_size=up_bs if dn_bs is None else dn_bs,
        code_bits=bpw,
        **kw,
    )


def _make_trellis_pair(
    num_slots: int,
    hidden: int,
    inter: int,
    *,
    up_bs: int = 256,
    dn_bs: int | None = None,
    bpw: float = 4.5,
    dtype: torch.dtype = _BF16,
    group_size: int = 64,
    act: ActivationKind = "swiglu",
    seed: int = 101,
    **kw: Any,
) -> tuple[MoEFixture, MoEFixture]:
    w = _make_trellis(
        num_slots,
        hidden,
        inter,
        up_bs=up_bs,
        dn_bs=dn_bs,
        bpw=bpw,
        dtype=dtype,
        group_size=group_size,
        act=act,
        seed=seed,
        **kw,
    )
    return w, decode_trellis_moe_weights_to_int8(w)


def _replace_proj(
    tensor: torch.Tensor,
    *,
    qdata: torch.Tensor | None = None,
    block_scales: torch.Tensor | None = None,
    scale: torch.Tensor | None = None,
    row_offsets: torch.Tensor | None = None,
    slot_offsets: torch.Tensor | None = None,
) -> ConvRotTrellisTensor:
    assert isinstance(tensor, ConvRotTrellisTensor)
    return ConvRotTrellisTensor.from_quantized(
        tensor.bitstreams if qdata is None else qdata,
        tensor.block_scales if block_scales is None else block_scales,
        tensor.scale if scale is None else scale,
        tensor.row_offsets if row_offsets is None else row_offsets,
        block_size=tensor.block_size,
        group_size=tensor.group_size,
        logical_dtype=tensor.dtype,
        slot_offsets=tensor.slot_offsets if slot_offsets is None else slot_offsets,
    )


def _slice_strided_weights(w: MoEFixture, *, contiguous_slot_offsets: bool = False) -> MoEFixture:
    def _slice(t: torch.Tensor) -> ConvRotTrellisTensor:
        assert isinstance(t, ConvRotTrellisTensor)
        assert t.row_offsets is not None
        assert t.slot_offsets is not None
        so = t.slot_offsets[::2].contiguous() if contiguous_slot_offsets else t.slot_offsets[::2]
        return _replace_proj(
            t,
            block_scales=t.block_scales[::2],
            scale=t.scale[::2],
            row_offsets=t.row_offsets[::2],
            slot_offsets=so,
        )

    return replace(w, gate_up=_slice(w.gate_up), down=_slice(w.down))


def _i64(data: Any) -> torch.Tensor:
    return torch.tensor(data, device="cuda", dtype=torch.int64)


def _arange_ids(top_k: int) -> torch.Tensor:
    return torch.arange(top_k, device="cuda", dtype=torch.int64).unsqueeze(0)


def _randint_ids(rows: int, top_k: int, num_slots: int) -> torch.Tensor:
    return torch.randint(0, num_slots, (rows, top_k), device="cuda", dtype=torch.int64)


def _const_wts(rows: int, top_k: int, val: float) -> torch.Tensor:
    return torch.full((rows, top_k), val, device="cuda", dtype=_BF16)


def _rand_x(rows: int, hidden: int, dtype: torch.dtype = _BF16) -> torch.Tensor:
    return torch.randn((rows, hidden), device="cuda", dtype=dtype) * 0.25


def _softmax_wts(rows: int, top_k: int, dtype: torch.dtype = _BF16) -> torch.Tensor:
    return torch.softmax(torch.randn((rows, top_k), device="cuda", dtype=_FP32), dim=-1).to(dtype)


def _rand_wts(rows: int, top_k: int, dtype: torch.dtype = _BF16) -> torch.Tensor:
    return (torch.rand((rows, top_k), device="cuda", dtype=dtype) + 0.1).to(dtype)


def _run_and_record(
    x: torch.Tensor | PreparedActivation,
    w: MoEFixture,
    ids: torch.Tensor,
    wts: torch.Tensor,
    **kwargs: Any,
) -> tuple[torch.Tensor, list[str]]:
    return record_triton_launches(lambda: call_moe(x, w, ids, wts, **kwargs))


def _assert_matches_i8_ref(
    actual: torch.Tensor,
    x: torch.Tensor,
    w_i8: MoEFixture,
    ids: torch.Tensor,
    wts: torch.Tensor,
    *,
    expert_to_slot: torch.Tensor | None = None,
    base: torch.Tensor | None = None,
) -> torch.Tensor:
    ref = reference_for_weights(x, w_i8, ids, wts, expert_to_slot=expert_to_slot)
    expected = (
        ref if base is None else (base.float() + ref.to(device="cuda", dtype=_FP32)).to(x.dtype)
    )
    assert_matches_reference(actual, expected, weight_format="convrot_trellis", dtype=x.dtype)
    return ref


def _assert_neg_zero(t: torch.Tensor) -> None:
    assert torch.equal(t.view(torch.uint8), torch.full_like(t, -0.0).view(torch.uint8))


def _assert_graph_replay(
    capture_fn: Callable[[], Any],
    *,
    before_replay: Callable[[], None] | None = None,
) -> None:
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        capture_fn()
    if before_replay is not None:
        before_replay()
    graph.replay()
    torch.cuda.synchronize()


def _assert_prep_graph_replay(
    x: torch.Tensor,
    w: MoEFixture,
    ids: torch.Tensor,
    wts: torch.Tensor,
    expected: torch.Tensor,
    *,
    base: torch.Tensor | None = None,
) -> None:
    prep = prep_moe(x, w)
    out_g = torch.zeros_like(x) if base is None else base.clone()
    _assert_graph_replay(
        lambda: call_moe(prep, w, ids, wts, out=out_g, accumulate=base is not None),
        before_replay=out_g.zero_ if base is None else lambda: out_g.copy_(base),
    )
    if base is None:
        assert torch.equal(out_g, expected)
    else:
        ref = (base.float() + expected.to(device="cuda", dtype=_FP32)).to(x.dtype)
        assert_matches_reference(out_g, ref, weight_format="convrot_trellis", dtype=x.dtype)


def _assert_compiled_once(
    w: MoEFixture,
    x: torch.Tensor,
    ids: torch.Tensor,
    wts: torch.Tensor,
    expected: torch.Tensor,
    *,
    exact: bool = True,
) -> None:
    torch._dynamo.reset()
    try:
        compiled = torch.compile(
            lambda a, i, wt: call_moe(a, w, i, wt), fullgraph=True, dynamic=True
        )
        actual = compiled(x, ids, wts)
        if exact:
            assert torch.equal(actual, expected)
        else:
            assert_matches_reference(
                actual, expected, weight_format="convrot_trellis", dtype=x.dtype
            )
    finally:
        torch._dynamo.reset()


def _assert_m1_slot_map_acc_and_misses(
    x: torch.Tensor,
    prep: PreparedActivation,
    w: MoEFixture,
    w_i8: MoEFixture,
    ids: torch.Tensor,
    wts: torch.Tensor,
    slot_map: torch.Tensor,
    *,
    miss_last: bool = False,
) -> torch.Tensor:
    mixed_ids = (ids + 2).clamp(max=slot_map.shape[0] - 1)
    mixed_ids[0, 0] = 0
    if miss_last:
        mixed_ids[0, -1] = 1
    base = torch.randn_like(x) * 0.5
    out_acc = base.clone()
    call_moe(prep, w, mixed_ids, wts, expert_to_slot=slot_map, out=out_acc, accumulate=True)
    _assert_matches_i8_ref(out_acc, x, w_i8, mixed_ids, wts, expert_to_slot=slot_map, base=base)

    miss_ids = torch.zeros_like(ids)
    sentinel = torch.full_like(x, -0.0)
    call_moe(prep, w, miss_ids, wts, expert_to_slot=slot_map, out=sentinel, accumulate=True)
    _assert_neg_zero(sentinel)
    out_zero = torch.ones_like(x)
    call_moe(prep, w, miss_ids, wts, expert_to_slot=slot_map, out=out_zero, accumulate=False)
    assert torch.all(out_zero == 0)
    return base


def _assert_pdl_and_router_graphs(
    w: MoEFixture,
    w_i8: MoEFixture,
    x: torch.Tensor,
    ids: torch.Tensor,
    wts: torch.Tensor,
    router_w: torch.Tensor,
    *,
    top_k: int,
    full_seeds: tuple[int, ...],
    router_seeds: tuple[int, ...],
) -> None:
    def _verify_graph(
        static_x: torch.Tensor,
        out_buf: torch.Tensor,
        capture_fn: Callable[[], Any],
        seeds: tuple[int, ...],
        expected_fn: Callable[[], torch.Tensor],
    ) -> None:
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            capture_fn()
        for seed in seeds:
            torch.manual_seed(seed)
            static_x.copy_(torch.randn_like(x) * 0.25)
            out_buf.zero_()
            graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(out_buf, expected_fn())

    # Full internal PDL chain (prepare_input -> up -> act_quant -> down [-> reduce]).
    sx, out_full = x.clone(), torch.zeros_like(x)
    call_moe(sx, w, ids, wts, out=out_full)
    _verify_graph(
        sx,
        out_full,
        lambda: call_moe(sx, w, ids, wts, out=out_full),
        full_seeds,
        lambda: call_moe(sx, w_i8, ids, wts),
    )

    # Race-safety: moe_router writes topk_ids immediately before moe_ffn(PreparedActivation, ...).
    sxr, out_r = x.clone(), torch.zeros_like(x)
    r_ids0, r_wts0 = moe_router(sxr, router_w, top_k=top_k, renormalize=True)
    call_moe(prep_moe(sxr, w), w, r_ids0, r_wts0, out=out_r)

    def _capture_router() -> None:
        prep_r = prep_moe(sxr, w)
        r_ids, r_wts = moe_router(sxr, router_w, top_k=top_k, renormalize=True)
        call_moe(prep_r, w, r_ids, r_wts, out=out_r)

    _verify_graph(
        sxr,
        out_r,
        _capture_router,
        router_seeds,
        lambda: call_moe(sxr, w_i8, *moe_router(sxr, router_w, top_k=top_k, renormalize=True)),
    )


def test_gpu_sm120_trellis_w8a8_decode_and_prefill_bit_exact() -> None:
    torch.manual_seed(9875)
    # 1. Decode (m1 & batched): dp4a W8A8 GEMV across bs=64/128/256, bf16/fp16/fp32, prep, acts.
    decode_specs: tuple[
        tuple[str, int, int, int, int, float, torch.dtype, bool, ActivationKind], ...
    ] = (
        ("6bpw_bs64", 256, 128, 64, 64, 6.0, _BF16, False, "swiglu"),
        ("onewin_2bpw_bs256", 512, 256, 256, 256, 2.0, _BF16, False, "swiglu"),
        ("le4bpw_bs256", 768, 768, 256, 256, 3.5, _BF16, False, "swiglu"),
        ("bs128_fp32", 256, 128, 128, 128, 4.5, _FP32, False, "swiglu"),
        ("fp16_prep", 256, 128, 256, 128, 4.5, _FP16, True, "gelu_tanh"),
        ("bf16_clamped", 256, 128, 256, 128, 4.5, _BF16, True, "swiglu"),
    )
    for idx, (label, hidden, inter, up_bs, dn_bs, bpw, dtype, use_prep, act) in enumerate(
        decode_specs
    ):
        bound = 7.0 if label == "bf16_clamped" else None
        w, w_int8 = _make_trellis_pair(
            4,
            hidden,
            inter,
            up_bs=up_bs,
            dn_bs=dn_bs,
            bpw=bpw,
            dtype=dtype,
            act=act,
            seed=9876 + idx,
            gate_bound=bound,
            up_bound=bound,
        )
        for rows in (1, 4):
            x, ids, wts = (
                _rand_x(rows, hidden, dtype),
                _randint_ids(rows, 2, 4),
                _rand_wts(rows, 2, dtype),
            )
            prep = prep_moe(x, w) if use_prep else None
            if prep is not None:
                _assert_trellis_int8_prepared(prep, rows, hidden)
            actual, launches = _run_and_record(prep if prep is not None else x, w, ids, wts)
            if rows == 1:
                assert sum((_UP_SWIGLU if act == "swiglu" else _GEMV) in n for n in launches) == 1
                assert sum(_DOWN_FUSED in n for n in launches) == 1
                assert not any(_REDUCE in n for n in launches)
            else:
                assert sum(_GEMV in n for n in launches) >= 2
            if prep is not None:
                assert not any("rotate" in n or "quantize_rows" in n for n in launches)
            assert torch.equal(actual, call_moe(x, w_int8, ids, wts)), f"{label} rows={rows}"

    # 2. Prefill: Gluon SMEM mma_v2 across all 4 avg_m tiers (16, 32, 64, 128), bs=64/128/256.
    prefill_specs: tuple[
        tuple[int, int, int, int, int, int, int, float, torch.dtype, ActivationKind, float | None],
        ...,
    ] = (
        (32, 2, 4, 256, 128, 64, 64, 6.0, _BF16, "swiglu", None),
        (96, 2, 4, 256, 128, 128, 128, 4.5, _FP16, "gelu_tanh", None),
        (200, 2, 4, 384, 192, 128, 64, 4.5, _FP32, "swiglu", None),
        (400, 2, 4, 256, 128, 256, 128, 4.5, _BF16, "swiglu", 7.0),
    )
    for idx, (rows, top_k, slots, hidden, inter, ubs, dbs, bpw, dtype, act, bound) in enumerate(
        prefill_specs
    ):
        w, w_int8 = _make_trellis_pair(
            slots,
            hidden,
            inter,
            up_bs=ubs,
            dn_bs=dbs,
            bpw=bpw,
            dtype=dtype,
            act=act,
            seed=9910 + idx,
            gate_bound=bound,
            up_bound=bound,
        )
        x, ids, wts = (
            _rand_x(rows, hidden, dtype),
            _randint_ids(rows, top_k, slots),
            _rand_wts(rows, top_k, dtype),
        )
        actual, launches = _run_and_record(x, w, ids, wts)
        assert sum(_GEMM in n for n in launches) == 2
        assert not any(_DECODE_I8 in n for n in launches)
        assert torch.equal(actual, call_moe(x, w_int8, ids, wts)), f"prefill idx={idx} rows={rows}"
        if idx in (0, 3):
            prep = prep_moe(x, w)
            _assert_trellis_int8_prepared(prep, rows, hidden)
            actual_prep, prep_launches = _run_and_record(prep, w, ids, wts)
            assert sum(_GEMM in n for n in prep_launches) == 2
            assert not any("rotate" in n or "quantize_rows" in n for n in prep_launches)
            assert torch.equal(actual_prep, actual), f"prefill prep idx={idx} rows={rows}"


def test_gpu_sm120_trellis_w8a8_cuda_graph_shifted_offsets_and_fallback() -> None:
    torch.manual_seed(9885)
    # 1. Large out_features (> 2048 rows) + CUDA Graph capture/replay across decode & prefill.
    w_graph, w_graph_i8 = _make_trellis_pair(4, 256, 1088, up_bs=256, dn_bs=64, seed=9885)
    for rows, expect_kernel in ((1, _UP_SWIGLU), (4, _GEMV), (32, _GEMM)):
        sx = _rand_x(rows, 256)
        sids = _randint_ids(rows, 2, 4)
        swts, sout = _rand_wts(rows, 2), torch.zeros_like(sx)
        _, g_launches = _run_and_record(sx, w_graph, sids, swts, out=sout)
        if rows == 1:
            assert sum(expect_kernel in n for n in g_launches) == 1
            assert sum(_DOWN_FUSED in n for n in g_launches) == 1
        else:
            assert sum(expect_kernel in n for n in g_launches) >= 2
        _assert_graph_replay(
            lambda sx=sx, sids=sids, swts=swts, sout=sout: call_moe(
                sx, w_graph, sids, swts, out=sout
            ),
            before_replay=lambda sx=sx: sx.copy_(_rand_x(sx.shape[0], 256)),
        )
        assert torch.equal(sout, call_moe(sx, w_graph_i8, sids, swts))

    # 2. Slice-invariant non-zero per-slot row_offsets[:, 0] on both dp4a decode and Gluon prefill.
    assert w_graph.gate_up_row_offsets is not None
    assert w_graph.down_row_offsets is not None
    up_shift = torch.tensor([[16], [32], [48], [64]], device="cuda", dtype=torch.int32)
    dn_shift = torch.tensor([[12], [24], [36], [48]], device="cuda", dtype=torch.int32)
    w_shifted = replace(
        w_graph,
        gate_up=_replace_proj(w_graph.gate_up, row_offsets=w_graph.gate_up_row_offsets + up_shift),
        down=_replace_proj(w_graph.down, row_offsets=w_graph.down_row_offsets + dn_shift),
    )
    for rows, expect_kernel in ((2, _GEMV), (32, _GEMM)):
        x_sh, ids_sh, wts_sh = (
            _rand_x(rows, 256),
            _randint_ids(rows, 2, 4),
            _rand_wts(rows, 2),
        )
        out_sh, sh_launches = _run_and_record(x_sh, w_shifted, ids_sh, wts_sh)
        assert sum(expect_kernel in n for n in sh_launches) >= 2
        assert torch.equal(out_sh, call_moe(x_sh, w_graph, ids_sh, wts_sh))

    # 3. Ineligible block_size=32 on SM120 falls back cleanly to scratch W8A8 bit-exact with INT8.
    w_32, w_32_i8 = _make_trellis_pair(3, 256, 128, group_size=16, up_bs=32, seed=9890)
    for rows in (2, 24):
        x_fb, ids_fb, wts_fb = (
            _rand_x(rows, 256),
            _randint_ids(rows, 2, 3),
            _rand_wts(rows, 2),
        )
        out_fb, launches_fb = _run_and_record(x_fb, w_32, ids_fb, wts_fb)
        assert any(_DECODE_I8 in n for n in launches_fb)
        assert not any(_GEMV in n or _GEMM in n for n in launches_fb)
        assert torch.equal(out_fb, call_moe(x_fb, w_32_i8, ids_fb, wts_fb))
        prep_fb = prep_moe(x_fb, w_32)
        _assert_trellis_int8_prepared(prep_fb, rows, 256)
        out_fb_prep, launches_fb_prep = _run_and_record(prep_fb, w_32, ids_fb, wts_fb)
        assert not any("rotate" in n or "quantize_rows" in n for n in launches_fb_prep)
        assert torch.equal(out_fb_prep, out_fb)


def test_gpu_sm80_trellis_prepare_input_zero_rows_and_capability_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    w_32 = make_trellis_moe_weights(
        2, 256, 128, group_size=16, device="cuda", seed=9895, up_block_size=32, down_block_size=32
    )
    _assert_trellis_int8_prepared(
        prep_moe(torch.empty((0, 256), device="cuda", dtype=_BF16), w_32), 0, 256
    )

    x_cap = _rand_x(2, 256)
    # Prime Triton's active target cache on the real GPU before mocking PyTorch's capability probe.
    _assert_trellis_int8_prepared(prep_moe(x_cap, w_32), 2, 256)
    for cap in ((8, 0), (8, 6), (8, 9), (12, 0), (12, 1)):
        with monkeypatch.context() as mp:
            mock_cuda_target(mp, cap)
            _assert_trellis_int8_prepared(prep_moe(x_cap, w_32), 2, 256)


def test_gpu_sm80_trellis_midbatch_avgm_dispatch_parity_compile_and_cudagraph() -> None:
    torch.manual_seed(1480)
    num_slots, hidden, inter, top_k = 64, 256, 256, 3
    weights, w_i8 = _make_trellis_pair(num_slots, hidden, inter, up_bs=256, seed=1481)

    def _make_batch(rows: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ids = torch.stack(
            [torch.randperm(num_slots, device="cuda")[:top_k] for _ in range(rows)]
        ).to(torch.int64)
        return _rand_x(rows, hidden), ids, _softmax_wts(rows, top_k)

    # rows=20 (pairs=60 <= 64) -> bucketed dp4a GEMV; hint=8 & rows=36 -> Gluon prefill.
    x20, ids20, wts20 = _make_batch(20)
    out20, launches20 = _run_and_record(x20, weights, ids20, wts20)
    assert _BUCKET in launches20
    assert sum(_GEMV in n for n in launches20) == 2
    assert not any(_GEMM in n for n in launches20)
    assert torch.equal(out20, call_moe(x20, w_i8, ids20, wts20))

    out20_hint, launches20_hint = _run_and_record(x20, weights, ids20, wts20, active_slots_hint=8)
    assert sum(_GEMM in n for n in launches20_hint) == 2
    assert not any(_GEMV in n for n in launches20_hint)
    assert torch.equal(out20_hint, out20)

    x36, ids36, wts36 = _make_batch(36)
    out36, launches36 = _run_and_record(x36, weights, ids36, wts36)
    assert sum(_GEMM in n for n in launches36) == 2
    assert not any(_GEMV in n for n in launches36)
    assert torch.equal(out36, call_moe(x36, w_i8, ids36, wts36))

    # Dynamic torch.compile(fullgraph=True, dynamic=True) stays single-frame across M=5..36.
    compile_batches = (
        (_make_batch(5), None),
        (_make_batch(12), None),
        ((x20, ids20, wts20), out20),
        (_make_batch(24), None),
        ((x36, ids36, wts36), out36),
    )
    torch._dynamo.reset()
    try:
        counter = CompileCounterWithBackend("inductor")
        compiled = torch.compile(
            lambda inp, r_ids, r_wts: call_moe(inp, weights, r_ids, r_wts),
            fullgraph=True,
            dynamic=True,
            backend=counter,
        )
        with torch.inference_mode():
            for batch, expected in compile_batches:
                actual_c = compiled(*batch)
                if expected is not None:
                    assert torch.equal(actual_c, expected)
        assert counter.frame_count == 1
    finally:
        torch._dynamo.reset()

    # Non-default stream warmup + CUDA Graph replay with updated prepared input buffers.
    out_g, prep = torch.zeros_like(x20), prep_moe(x20, weights)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        call_moe(prep, weights, ids20, wts20, out=out_g)
    torch.cuda.current_stream().wait_stream(stream)

    def _update_prep() -> None:
        x20.copy_(torch.randn_like(x20) * 0.25)
        prep_new = prep_moe(x20, weights)
        assert prep.scale is not None
        assert prep_new.scale is not None
        prep.data.copy_(prep_new.data)
        prep.scale.copy_(prep_new.scale)
        out_g.zero_()

    _assert_graph_replay(
        lambda: call_moe(prep, weights, ids20, wts20, out=out_g), before_replay=_update_prep
    )
    assert torch.equal(out_g, call_moe(x20, w_i8, ids20, wts20))


def test_gpu_sm80_plus_trellis_w8a8_m1_fused_down_contracts_and_tail_coop() -> None:
    """Verify NVIDIA SM80+ M=1 fused down_proj contracts, variable-row coop tail, & graphs."""
    torch.manual_seed(9940)
    slot_map = torch.full((24,), -1, device="cuda", dtype=torch.int64)
    slot_map[2:14] = torch.arange(12, device="cuda", dtype=torch.int64)

    # 1. Core contracts across bs=64/128/256, dtypes, partial-hit accumulate, & all-miss guards.
    for idx, (bs, bpw, top_k, dtype) in enumerate(
        ((256, 4.0, 8, _BF16), (256, 5.0, 3, _BF16), (128, 4.5, 6, _FP16), (64, 5.5, 4, _FP32))
    ):
        w, w_i8 = _make_trellis_pair(12, 512, 512, up_bs=bs, bpw=bpw, dtype=dtype, seed=9941 + idx)
        x, ids, wts = _rand_x(1, 512, dtype), _arange_ids(top_k), _softmax_wts(1, top_k, dtype)
        prep = prep_moe(x, w)
        actual, launches = _run_and_record(prep, w, ids, wts)
        assert launches == _M1_SWIGLU_LAUNCHES
        _assert_matches_i8_ref(actual, x, w_i8, ids, wts)
        _assert_m1_slot_map_acc_and_misses(x, prep, w, w_i8, ids, wts, slot_map)

    # 2. Variable-row (2..6 & <=4 bpw), even/odd blocks_per_row (1..3), and all top_k % 4 tails.
    tail_configs = (
        (256, 512, 256, 6.0, (2, 5, 6, 9)),
        (256, 512, 512, 6.0, (2, 3, 6, 7, 8, 9, 10)),
        (256, 512, 768, 6.0, (2, 6, 9)),
        (256, 512, 512, 4.0, (2, 6, 9)),
        (128, 512, 384, 6.0, (2, 6, 9)),
        (64, 512, 192, 6.0, (2, 6, 9)),
    )
    for idx, (bs, hidden, inter, bpw, top_ks) in enumerate(tail_configs):
        w, w_i8 = _make_trellis_pair(12, hidden, inter, up_bs=bs, bpw=bpw, seed=9981 + idx)
        x = _rand_x(1, hidden)
        prep = prep_moe(x, w)
        for top_k in top_ks:
            ids, wts = _arange_ids(top_k), _softmax_wts(1, top_k)
            actual, launches = _run_and_record(prep, w, ids, wts)
            assert launches == _M1_SWIGLU_LAUNCHES
            _assert_matches_i8_ref(actual, x, w_i8, ids, wts)

    # 3. Cooperative tail partial misses (main + tail), torch.compile, and accumulate CUDA Graph.
    w_q4, w_q4_i8 = _make_trellis_pair(12, 512, 512, up_bs=256, bpw=6.0, seed=9995)
    x_q4 = _rand_x(1, 512)
    prep_q4 = prep_moe(x_q4, w_q4)
    torch._dynamo.reset()
    try:
        compiled_fn = torch.compile(
            lambda a, i, wt: call_moe(a, w_q4, i, wt), fullgraph=True, dynamic=True
        )
        for top_k in (6, 9):
            ids, wts = _arange_ids(top_k), _softmax_wts(1, top_k)
            base = _assert_m1_slot_map_acc_and_misses(
                x_q4, prep_q4, w_q4, w_q4_i8, ids, wts, slot_map, miss_last=True
            )
            ref = _assert_matches_i8_ref(compiled_fn(x_q4, ids, wts), x_q4, w_q4_i8, ids, wts)
            _assert_prep_graph_replay(x_q4, w_q4, ids, wts, ref, base=base)
    finally:
        torch._dynamo.reset()


def test_gpu_sm80_plus_trellis_w8a8_m1_fused_down_strided_compile_and_graph() -> None:
    """Verify strided-slot metadata, top_k=1 fallback, torch.compile, and CUDA Graph on M=1."""
    torch.manual_seed(9960)
    w_full, w_full_i8 = _make_trellis_pair(8, 512, 512, up_bs=256, bpw=4.5, seed=9960)
    w_strided = _slice_strided_weights(w_full, contiguous_slot_offsets=False)
    assert w_strided.down_scale is not None
    assert not w_strided.down_scale.is_contiguous()

    x_s, ids_s = _rand_x(1, 512), _i64([[0, 1, 2, 3]])
    wts_s = torch.tensor([[0.1, 0.2, 0.3, 0.4]], device="cuda", dtype=_BF16)
    out_s, launches_s = _run_and_record(x_s, w_strided, ids_s, wts_s)
    assert _DOWN_FUSED in launches_s
    _assert_matches_i8_ref(out_s, x_s, decode_trellis_moe_weights_to_int8(w_strided), ids_s, wts_s)

    # top_k=1 uses unfused GEMV + weighted_reduce; top_k=8 works under torch.compile & CUDA Graph.
    ids_k1, wts_k1 = _i64([[2]]), torch.tensor([[0.75]], device="cuda", dtype=_BF16)
    out_k1, launches_k1 = _run_and_record(x_s, w_full, ids_k1, wts_k1)
    assert _DOWN_FUSED not in launches_k1
    assert _REDUCE in launches_k1
    _assert_matches_i8_ref(out_k1, x_s, w_full_i8, ids_k1, wts_k1)

    ids_k8, wts_k8 = _arange_ids(8), _const_wts(1, 8, 0.125)
    ref_k8 = reference_for_weights(x_s, w_full_i8, ids_k8, wts_k8)
    _assert_compiled_once(w_full, x_s, ids_k8, wts_k8, ref_k8, exact=False)
    _assert_prep_graph_replay(x_s, w_full, ids_k8, wts_k8, ref_k8, base=torch.randn_like(x_s))


def test_gpu_sm80_plus_trellis_w8a8_mtp_batched_adaptive_tiles() -> None:
    """Verify M=2..16 NVIDIA Trellis MTP adaptive tile-fill dispatch across routing patterns."""
    torch.manual_seed(9970)
    num_slots, top_k, hidden, inter = 64, 4, 512, 512

    for idx, (bs, bpw) in enumerate(((256, 4.0), (256, 5.0), (128, 4.5), (64, 4.0))):
        w, w_i8 = _make_trellis_pair(num_slots, hidden, inter, up_bs=bs, bpw=bpw, seed=9971 + idx)
        for rows in (2, 3, 4, 8, 16):
            x, wts = _rand_x(rows, hidden), _softmax_wts(rows, top_k)
            prep = prep_moe(x, w)
            ids_shared = _arange_ids(top_k).expand(rows, top_k)
            ids_disjoint = (
                torch.arange(rows * top_k, device="cuda", dtype=torch.int64).reshape(rows, top_k)
                % num_slots
            )
            ids_mixed = ids_disjoint.clone()
            ids_mixed[:, :2] = _i64([0, 1])
            ids_mixed[-1, -1] = -1
            for name, ids in (
                ("shared", ids_shared),
                ("mixed", ids_mixed),
                ("disjoint", ids_disjoint),
            ):
                actual, launches = _run_and_record(prep, w, ids, wts)
                assert sum(_GEMV in n for n in launches) >= 2
                assert torch.equal(actual, call_moe(x, w_i8, ids, wts)), (
                    f"bs={bs} rows={rows} {name}"
                )

        if bs == 256 and bpw == 4.0:
            x4 = _rand_x(4, hidden)
            ids4 = _i64([[0, 1, 2, 3], [0, 1, 4, 5], [0, 1, 6, 7], [0, 1, 8, -1]])
            wts4 = _const_wts(4, top_k, 0.25)
            expected4 = call_moe(x4, w_i8, ids4, wts4)
            _assert_compiled_once(w, x4, ids4, wts4, expected4)
            _assert_prep_graph_replay(x4, w, ids4, wts4, expected4)


def test_gpu_sm80_plus_trellis_w8a8_m1_fused_up_swiglu_variable_row() -> None:
    """Verify M=1 fused SwiGLU up_proj across variable-row bpw, odd bpr/inter, dtypes, & graphs."""
    torch.manual_seed(9973)

    # 1. Mixed variable-row (2..6 bpw), even & odd bpr=(1, 2, 3, 8), bs=64/128/256, dtypes, affine.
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
        (256, 2048, 512, 9, _BF16, False, None, None, None, None),
        (256, 768, 256, 6, _BF16, True, 6.0, 7.0, 1.25, 0.5),
        (256, 256, 256, 4, _FP16, False, 5.0, None, None, None),
        (128, 384, 256, 5, _FP16, True, None, 6.0, 0.85, -0.25),
        (64, 192, 128, 3, _FP32, False, 4.0, 5.0, 1.1, 0.2),
    )
    for idx, (bs, hidden, inter, top_k, dtype, up_first, gb, ub, ga, ubi) in enumerate(cases):
        w, w_i8 = _make_trellis_pair(
            max(12, top_k + 2),
            hidden,
            inter,
            up_bs=bs,
            bpw=3.5 if idx == 2 else 6.0,
            dtype=dtype,
            up_first=up_first,
            seed=11050 + idx,
            gate_bound=gb,
            up_bound=ub,
            gate_alpha=ga,
            up_bias=ubi,
        )
        x, ids, wts = _rand_x(1, hidden, dtype), _arange_ids(top_k), _softmax_wts(1, top_k, dtype)
        actual, launches = _run_and_record(prep_moe(x, w), w, ids, wts)
        assert launches == _M1_SWIGLU_LAUNCHES
        expected_i8 = call_moe(x, w_i8, ids, wts)
        if dtype in (_BF16, _FP16) or top_k <= 2:
            assert torch.equal(actual, expected_i8), f"bit-exact mismatch on case {idx}"
        else:
            # FP32 down_fused parallel-warp reduction differs from serial INT8 by <=1 ULP for k>=3.
            torch.testing.assert_close(actual, expected_i8, atol=1e-6, rtol=1e-6)
        _assert_matches_i8_ref(actual, x, w_i8, ids, wts)

    # 2. gelu_tanh stays on the unfused GEMV kernel and stays bit-exact.
    w_gelu, w_gelu_i8 = _make_trellis_pair(8, 512, 256, bpw=4.5, act="gelu_tanh", seed=11101)
    x_g, ids_g, wts_g = (
        _rand_x(1, 512),
        _i64([[0, 3, 5, 7]]),
        _const_wts(1, 4, 0.25),
    )
    actual_g, launches_g = _run_and_record(prep_moe(x_g, w_gelu), w_gelu, ids_g, wts_g)
    assert launches_g == [_GEMV, _ACT_QUANT, _DOWN_FUSED]
    assert torch.equal(actual_g, call_moe(x_g, w_gelu_i8, ids_g, wts_g))

    # 3. Strided expert metadata views (has_slot_stride=True), partial & all-miss routing, bpr=3.
    w_full = _make_trellis(
        8,
        768,
        256,
        bpw=6.0,
        up_first=True,
        seed=11224,
        gate_bound=5.0,
        up_bound=6.0,
        gate_alpha=1.2,
        up_bias=0.3,
    )
    w_strided = _slice_strided_weights(w_full, contiguous_slot_offsets=True)
    w_strided_i8 = decode_trellis_moe_weights_to_int8(w_strided)
    x_st, slot_map = _rand_x(1, 768), _i64([2, -1, 0, 3, -1, 1])
    ids_st = _i64([[0, 1, 3, 4, 5]])
    wts_st = torch.tensor([[0.3, 0.2, 0.25, 0.1, 0.15]], device="cuda", dtype=_BF16)
    actual_st, launches_st = _run_and_record(
        prep_moe(x_st, w_strided), w_strided, ids_st, wts_st, expert_to_slot=slot_map
    )
    assert launches_st == _M1_SWIGLU_LAUNCHES
    assert torch.equal(
        actual_st, call_moe(x_st, w_strided_i8, ids_st, wts_st, expert_to_slot=slot_map)
    )
    actual_miss = call_moe(
        x_st,
        w_strided,
        _i64([[1, 4, 1, 4]]),
        _const_wts(1, 4, 0.25),
        expert_to_slot=slot_map,
    )
    assert torch.equal(actual_miss, torch.zeros_like(actual_miss))

    # 4. torch.compile(fullgraph=True, dynamic=True) + CUDA Graph on variable-row M=1 fused SwiGLU.
    w_var, w_var_i8 = _make_trellis_pair(12, 512, 512, bpw=6.0, seed=11199)
    x_v, ids_v, wts_v = (
        _rand_x(1, 512),
        _arange_ids(9),
        _const_wts(1, 9, 1.0 / 9.0),
    )
    expected_v = call_moe(x_v, w_var_i8, ids_v, wts_v)
    _assert_compiled_once(w_var, x_v, ids_v, wts_v, expected_v)
    _assert_prep_graph_replay(x_v, w_var, ids_v, wts_v, expected_v)


def test_gpu_sm80_plus_trellis_w8a8_bs256_align8_and_4b_fallback() -> None:
    """Verify bs=256 MoE uses 8B v2.u32 loads on 8B-aligned slots and falls back on 4B qdata."""
    w_base = _make_trellis(12, 512, 512, group_size=256, bpw=6.0, seed=11220)

    def _repack8(t: torch.Tensor) -> tuple[ConvRotTrellisTensor, torch.Tensor, torch.Tensor]:
        assert isinstance(t, ConvRotTrellisTensor)
        assert t.row_offsets is not None
        assert t.slot_offsets is not None
        q, off = repack_trellis_with_gap(
            t.bitstreams, t.row_offsets, t.slot_offsets, t.block_scales.shape[2], gap_bytes=8
        )
        assert int(off[1].item()) % 16 == 8
        return _replace_proj(t, qdata=q, slot_offsets=off), q, off

    # 1. 8-byte-aligned (non-16B) slot_offsets stay on the fused bs=256 dp4a v2.u32 path.
    gu8, up_q8, _ = _repack8(w_base.gate_up)
    dn8, dn_q8, _ = _repack8(w_base.down)
    w_gap8 = replace(w_base, gate_up=gu8, down=dn8)
    w_i8 = decode_trellis_moe_weights_to_int8(w_gap8)
    for rows in (1, 4):
        x = _rand_x(rows, 512)
        ids = torch.arange(rows * 4, device="cuda", dtype=torch.int64).view(rows, 4) % 12
        wts = _const_wts(rows, 4, 0.25)
        actual, launches = _run_and_record(x, w_gap8, ids, wts)
        if rows == 1:
            assert _UP_SWIGLU in launches
            assert _DOWN_FUSED in launches
        else:
            assert _GEMV in launches
        assert torch.equal(actual, call_moe(x, w_i8, ids, wts))

    # 2. 4B-not-8B qdata base pointers fall back cleanly without misaligned-address faults.
    w_q4 = replace(
        w_gap8,
        gate_up=_replace_proj(w_gap8.gate_up, qdata=shift_qdata_by_4b(up_q8)),
        down=_replace_proj(w_gap8.down, qdata=shift_qdata_by_4b(dn_q8)),
    )
    x1, ids1, wts1 = _rand_x(1, 512), _i64([[0, 1, 2, 3]]), _const_wts(1, 4, 0.25)
    out_q4, launches_q4 = _run_and_record(x1, w_q4, ids1, wts1)
    assert _UP_SWIGLU not in launches_q4
    assert _DOWN_FUSED not in launches_q4
    _assert_matches_i8_ref(out_q4, x1, w_i8, ids1, wts1)


def test_gpu_sm80_plus_trellis_w8a8_batched_edge_cases() -> None:
    """Verify batched M=2..6 2-vs-4 GEMV parity, short-K static_bpr, strided views, & misses."""
    torch.manual_seed(11250)
    # Explicit slot multiplicities: slot 0 -> 4, slot 1 -> 3, slot 2 -> 2, slots 3..14 -> 1 hit.
    ids6 = _i64(
        [
            [0, 1, 2, 3],
            [0, 1, 2, 4],
            [0, 1, 5, 6],
            [0, 7, 8, 9],
            [10, 11, 12, 13],
            [14, 15, 16, 17],
        ]
    )
    for idx, (bs, hidden, inter, dtype) in enumerate(
        (
            (256, 512, 256, _BF16),
            (256, 512, 512, _BF16),
            (256, 768, 768, _BF16),
            (128, 256, 128, _FP16),
            (128, 384, 256, _FP16),
            (64, 192, 128, _FP32),
        )
    ):
        w, w_i8 = _make_trellis_pair(
            20, hidden, inter, up_bs=bs, bpw=6.0, dtype=dtype, seed=11260 + idx
        )
        for rows in (2, 4, 6):
            x, ids, wts = _rand_x(rows, hidden, dtype), ids6[:rows], _softmax_wts(rows, 4, dtype)
            actual, launches = _run_and_record(prep_moe(x, w), w, ids, wts)
            assert launches == _BATCHED_LAUNCHES
            assert torch.equal(actual, call_moe(x, w_i8, ids, wts)), (
                f"mismatch on bs={bs} dtype={dtype} M={rows}"
            )
            _assert_matches_i8_ref(actual, x, w_i8, ids, wts)

    # Strided expert metadata (has_slot_stride=True), partial & all-miss rows.
    w_full = _make_trellis(16, 768, 256, bpw=6.0, up_first=True, seed=11280)
    w_strided = _slice_strided_weights(w_full, contiguous_slot_offsets=True)
    w_strided_i8 = decode_trellis_moe_weights_to_int8(w_strided)
    slot_map = _i64([0, -1, 1, 2, -1, 3, 4, 5, 6, 7])
    x_s = _rand_x(4, 768)
    ids_s = _i64([[0, 1, 2, 4], [0, 2, 3, 5], [0, 3, 6, 7], [1, 4, 1, 4]])
    wts_s = _const_wts(4, 4, 0.25)
    actual_s = call_moe(x_s, w_strided, ids_s, wts_s, expert_to_slot=slot_map)
    assert torch.equal(actual_s, call_moe(x_s, w_strided_i8, ids_s, wts_s, expert_to_slot=slot_map))
    assert torch.equal(actual_s[3], torch.zeros_like(actual_s[3]))


def test_gpu_sm80_plus_trellis_w8a8_pdl_and_router_graphs() -> None:
    """Verify M=1 & batched M=2..6 dynamic compile and PDL CUDA Graphs (full & router->prepared)."""
    # 1. M=1 full PDL chain + router->prepared race-safety CUDA Graph.
    torch.manual_seed(11200)
    w_m1, w_m1_i8 = _make_trellis_pair(12, 512, 512, bpw=6.0, seed=11201)
    _assert_pdl_and_router_graphs(
        w_m1,
        w_m1_i8,
        _rand_x(1, 512),
        _arange_ids(9),
        _const_wts(1, 9, 1.0 / 9.0),
        torch.randn((12, 512), device="cuda", dtype=_BF16) * 0.1,
        top_k=9,
        full_seeds=(11210, 11211),
        router_seeds=(11220, 11221, 11222),
    )

    # 2. Batched M=2..6 dynamic torch.compile + 5-stage PDL CUDA Graphs.
    torch.manual_seed(11289)
    w_g, w_g_i8 = _make_trellis_pair(64, 512, 512, bpw=6.0, seed=11290)
    router_w = torch.randn((64, 512), device="cuda", dtype=_BF16) * 0.1
    torch._dynamo.reset()
    try:
        compiled_fn = torch.compile(
            lambda a, i, wt: call_moe(a, w_g, i, wt), fullgraph=True, dynamic=True
        )
        for rows in (2, 4, 6):
            x_m = _rand_x(rows, 512)
            r_ids0, r_wts0 = moe_router(x_m, router_w, top_k=9, renormalize=True)
            assert torch.equal(
                compiled_fn(x_m, r_ids0, r_wts0), call_moe(x_m, w_g_i8, r_ids0, r_wts0)
            )
            _assert_pdl_and_router_graphs(
                w_g,
                w_g_i8,
                x_m,
                r_ids0,
                r_wts0,
                router_w,
                top_k=9,
                full_seeds=(11300 + rows, 11310 + rows),
                router_seeds=(11320 + rows, 11330 + rows, 11340 + rows),
            )
    finally:
        torch._dynamo.reset()
