"""AMD RDNA4 GPU tests for ConvRot Trellis W8A8 MoE."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Any

import pytest
import torch
from _trellis_fixtures import make_trellis_3d, uniform_to_variable
from _triton_inspection import record_triton_launches
from torch._dynamo.testing import CompileCounterWithBackend

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops import PreparedActivation
from piper_kernels.weights import ConvRotTrellisTensor

from ._helpers import (
    REQUIRE_RDNA4_GPU,
    ActivationKind,
    MoEFixture,
    assert_matches_reference,
    assert_trellis_decode_matches_oracle,
    call_moe,
    decode_trellis_moe_weights_to_int8,
    make_trellis_moe_weights,
    prep_moe,
    reference_for_weights,
    repack_trellis_with_gap,
    shift_qdata_by_4b,
)

pytestmark = [pytest.mark.gpu, REQUIRE_RDNA4_GPU]

_BF16, _FP16, _FP32 = torch.bfloat16, torch.float16, torch.float32
_GEMM = "moe_trellis_w8a8_gemm_amd_kernel"
_DOT4_GEMV = "moe_trellis_int8_dot4_gemv_amd_kernel"
_DOWN_FUSED = "moe_trellis_int8_dot4_down_fused_amd_kernel"
_DOWN_COOP = "moe_trellis_int8_dot4_down_fused_coop_amd_kernel"
_UP_LDS = "moe_trellis_int8_dot4_up_lds_amd_kernel"
_BATCHED = "moe_trellis_int8_batched_amd_kernel"
_ACT_QUANT = "moe_int8_activate_quant_kernel"
_REDUCE = "moe_m1_weighted_reduce_kernel"
_BUCKET = "moe_bucket_tokens_kernel"
_ROTATE_QUANT = "convrot_int8_rotate_quantize_rows_kernel"
_DECODE_I8 = "trellis_decode_slots_int8_kernel"
_I8_GROUPED = "moe_int8_grouped_gemm_kernel"
_I8_GEMV = "moe_int8_gemv_kernel"
_I8_DOWN_FUSED = "moe_int8_down_fused_kernel"
_BATCHED_PREP_LAUNCHES = [_BUCKET, _BATCHED, _ACT_QUANT, _BATCHED, _REDUCE]
_BATCHED_LAUNCHES = [_ROTATE_QUANT, *_BATCHED_PREP_LAUNCHES]


def _make_trellis(
    num_slots: int,
    hidden: int,
    inter: int,
    *,
    up_bs: int | None = 256,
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
    up_bs: int | None = 256,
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


def _slice_strided_weights(w: MoEFixture) -> MoEFixture:
    def _slice(t: torch.Tensor) -> ConvRotTrellisTensor:
        assert isinstance(t, ConvRotTrellisTensor)
        assert t.row_offsets is not None
        assert t.slot_offsets is not None
        return _replace_proj(
            t,
            block_scales=t.block_scales[::2],
            scale=t.scale[::2],
            row_offsets=t.row_offsets[::2],
            slot_offsets=t.slot_offsets[::2].contiguous(),
        )

    return replace(w, gate_up=_slice(w.gate_up), down=_slice(w.down))


def _with_4b_qdata(
    w: MoEFixture, *, shift_up: bool = False, shift_down: bool = False
) -> MoEFixture:
    return replace(
        w,
        gate_up=(
            _replace_proj(w.gate_up, qdata=shift_qdata_by_4b(w.gate_up_qdata))
            if shift_up
            else w.gate_up
        ),
        down=(
            _replace_proj(w.down, qdata=shift_qdata_by_4b(w.down_qdata)) if shift_down else w.down
        ),
    )


def _repack_moe_fixture_with_gap(
    w_base: MoEFixture, *, gap_bytes: int
) -> tuple[MoEFixture, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Repack both MoE Trellis projections with ``gap_bytes`` padding between slots."""

    def _repack(t: torch.Tensor) -> tuple[ConvRotTrellisTensor, torch.Tensor, torch.Tensor]:
        assert isinstance(t, ConvRotTrellisTensor)
        assert t.row_offsets is not None
        assert t.slot_offsets is not None
        q, off = repack_trellis_with_gap(
            t.bitstreams,
            t.row_offsets,
            t.slot_offsets,
            t.block_scales.shape[2],
            gap_bytes=gap_bytes,
        )
        return _replace_proj(t, qdata=q, slot_offsets=off), q, off

    gu, up_q, up_off = _repack(w_base.gate_up)
    dn, dn_q, dn_off = _repack(w_base.down)
    return replace(w_base, gate_up=gu, down=dn), up_q, up_off, dn_q, dn_off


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
) -> torch.Tensor:
    ref = reference_for_weights(x, w_i8, ids, wts, expert_to_slot=expert_to_slot)
    assert_matches_reference(actual, ref, weight_format="convrot_trellis", dtype=x.dtype)
    return ref


def _assert_neg_zero(t: torch.Tensor) -> None:
    assert torch.equal(t.view(torch.uint8), torch.full_like(t, -0.0).view(torch.uint8))


def _assert_hip_graph_replay(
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
    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        call_moe(prep, w, ids, wts, out=out_g, accumulate=base is not None)
    if base is None:
        out_g.zero_()
    else:
        out_g.copy_(base)
    graph.replay()
    torch.cuda.synchronize()
    if base is None:
        assert torch.equal(out_g, expected)
    else:
        ref = (base.float() + expected.to(device="cuda", dtype=_FP32)).to(x.dtype)
        assert_matches_reference(out_g, ref, weight_format="convrot_trellis", dtype=x.dtype)


def _assert_rdna4_trellis_parity(
    actual: torch.Tensor,
    x: torch.Tensor,
    w_i8: MoEFixture,
    ids: torch.Tensor,
    wts: torch.Tensor,
    *,
    exact_bf16_fp16: bool,
    label: str = "",
) -> None:
    dtype = x.dtype
    expected_i8 = call_moe(x, w_i8, ids, wts)
    if exact_bf16_fp16 and dtype in (_BF16, _FP16):
        assert torch.equal(actual, expected_i8), f"bit-exact mismatch {label}"
    elif dtype in (_BF16, _FP16):
        # Cooperative 4-warp down_fused tree-reduces k>=4 experts vs serial int8 (<=1 ULP).
        torch.testing.assert_close(actual.float(), expected_i8.float(), atol=1e-5, rtol=1e-2)
    else:
        torch.testing.assert_close(actual, expected_i8, atol=1e-6, rtol=1e-6)
    _assert_matches_i8_ref(actual, x, w_i8, ids, wts)


def _assert_compiled_once(
    w: MoEFixture,
    x: torch.Tensor,
    ids: torch.Tensor,
    wts: torch.Tensor,
    expected: torch.Tensor,
) -> None:
    torch._dynamo.reset()
    try:
        compiled = torch.compile(
            lambda a, i, wt: call_moe(a, w, i, wt), fullgraph=True, dynamic=True
        )
        assert torch.equal(compiled(x, ids, wts), expected)
    finally:
        torch._dynamo.reset()


def _assert_compile_dynamic(
    run_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    frame_rows: tuple[int, ...],
    extra_rows: tuple[int, ...],
    make_inputs: Callable[[int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    *,
    exact: bool = True,
) -> None:
    def _check(rows_seq: tuple[int, ...], compiled: Any) -> None:
        for rows in rows_seq:
            inp = make_inputs(rows)
            actual, expected = compiled(*inp), run_fn(*inp)
            if exact:
                assert torch.equal(actual, expected)
            else:
                torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)

    torch._dynamo.reset()
    try:
        counter = CompileCounterWithBackend("inductor")
        compiled = torch.compile(run_fn, fullgraph=True, dynamic=True, backend=counter)
        with torch.inference_mode():
            _check(frame_rows, compiled)
            assert counter.frame_count == 1
            _check(extra_rows, compiled)
    finally:
        torch._dynamo.reset()


def test_gpu_rdna4_trellis_prefill_gluon_w8a8_bit_exact() -> None:
    # Cover all 6 M-tiers (avg_m=8..512), non-multiple-of-128 out_features, bs=64..256, <=6.0 bpw.
    cases: tuple[
        tuple[int, int, int, int, int, int, float, torch.dtype, ActivationKind, float | None], ...
    ] = (
        (32, 2, 8, 192, 192, 64, 4.5, _BF16, "swiglu", 6.0),
        (48, 2, 4, 256, 192, 64, 6.0, _FP16, "gelu_tanh", None),
        (96, 2, 4, 256, 256, 128, 6.0, _FP32, "swiglu", None),
        (192, 2, 4, 192, 192, 64, 6.0, _BF16, "swiglu", None),
        (256, 2, 4, 256, 256, 128, 4.5, _BF16, "swiglu", None),
        (384, 2, 4, 256, 256, 256, 4.5, _FP16, "gelu_tanh", None),
        (512, 2, 4, 256, 256, 128, 4.5, _BF16, "swiglu", None),
        (1024, 2, 4, 256, 256, 256, 4.5, _BF16, "swiglu", None),
    )
    for idx, (rows, top_k, num_slots, hidden, inter, bs, bpw, dtype, act, bound) in enumerate(
        cases
    ):
        torch.manual_seed(9800 + idx)
        w, w_i8 = _make_trellis_pair(
            num_slots,
            hidden,
            inter,
            up_bs=bs,
            bpw=bpw,
            dtype=dtype,
            act=act,
            seed=9810 + idx,
            gate_bound=bound,
            up_bound=bound,
        )
        x, ids, wts = (
            _rand_x(rows, hidden, dtype),
            _randint_ids(rows, top_k, num_slots),
            _rand_wts(rows, top_k, dtype),
        )
        actual, launches = _run_and_record(x, w, ids, wts)
        assert sum(_GEMM in n for n in launches) == 2
        assert not any(_DECODE_I8 in n for n in launches)
        assert torch.equal(actual, call_moe(x, w_i8, ids, wts))

    # Accumulate=True, partial slot map, and all-miss caller-owned output preservation.
    torch.manual_seed(9850)
    w_acc, w_acc_i8 = _make_trellis_pair(4, 256, 128, up_bs=64, bpw=6.0, seed=9851)
    x_acc, ids_acc = _rand_x(32, 256), _randint_ids(32, 2, 6)
    wts_acc, slot_map = _rand_wts(32, 2), _i64([1, -1, 0, 3, -1, 2])
    out_t = torch.full_like(x_acc, 0.5)
    out_i = out_t.clone()
    call_moe(x_acc, w_acc, ids_acc, wts_acc, expert_to_slot=slot_map, out=out_t, accumulate=True)
    call_moe(x_acc, w_acc_i8, ids_acc, wts_acc, expert_to_slot=slot_map, out=out_i, accumulate=True)
    assert torch.equal(out_t, out_i)

    out_miss = torch.full_like(x_acc, 1.25)
    call_moe(
        x_acc,
        w_acc,
        torch.full((32, 2), -1, device="cuda", dtype=torch.int64),
        wts_acc,
        out=out_miss,
        accumulate=True,
    )
    assert torch.equal(out_miss, torch.full_like(x_acc, 1.25))

    # avg_m = 520 > 512 falls back to decoded INT8 scratch grouped GEMM while staying bit-exact.
    x_fb, ids_fb, wts_fb = _rand_x(1040, 256), _randint_ids(1040, 2, 4), _rand_wts(1040, 2)
    actual_fb, launches_fb = _run_and_record(x_fb, w_acc, ids_fb, wts_fb)
    assert not any(_GEMM in n for n in launches_fb)
    assert sum(_DECODE_I8 in n for n in launches_fb) >= 2
    assert sum(_I8_GROUPED in n for n in launches_fb) >= 2
    assert torch.equal(actual_fb, call_moe(x_fb, w_acc_i8, ids_fb, wts_fb))


def test_gpu_rdna4_trellis_decode_int8_dot4_edge_cases() -> None:
    torch.manual_seed(9860)
    # 6.0 bpw, block_size=16, prepared_input, and FP32.
    specs: tuple[tuple[int | None, int | None, float, torch.dtype, bool], ...] = (
        (64, 64, 6.0, _BF16, False),
        (64, 16, 6.0, _FP16, False),
        (None, None, 4.5, _FP16, True),
        (None, None, 4.5, _BF16, True),
        (64, 64, 4.5, _FP32, False),
    )
    for idx, (up_bs, dn_bs, bpw, dtype, use_prep) in enumerate(specs):
        w, w_int8 = _make_trellis_pair(
            4, 256, 128, up_bs=up_bs, dn_bs=dn_bs, bpw=bpw, dtype=dtype, seed=9861 + idx
        )
        for rows in (1, 4, 16):
            x, ids, wts = (
                _rand_x(rows, 256, dtype),
                _randint_ids(rows, 2, 4),
                _rand_wts(rows, 2, dtype),
            )
            prep = prep_moe(x, w) if use_prep else None
            if prep is not None:
                assert prep.format == "convrot_int8"
                assert prep.data.dtype is torch.int8
                assert prep.scale is not None
                assert prep.scale.dtype is _FP32
            actual, launches = _run_and_record(prep if prep is not None else x, w, ids, wts)
            if rows == 1:
                assert any(_DOT4_GEMV in n for n in launches)
                assert any(_DOWN_FUSED in n for n in launches)
            else:
                eff_dn_bs = 128 if dn_bs is None else dn_bs
                assert _BATCHED in launches
                assert (_DOT4_GEMV if eff_dn_bs < 64 else _BATCHED) in launches
            if dtype != _FP32:
                assert torch.equal(actual, call_moe(x, w_int8, ids, wts))
            assert_trellis_decode_matches_oracle(actual, x, w, ids, wts)

    # bs=256 across all 4B-aligned width tiers (64..192B), H=2048 (grid_n=2064 guard), I=512.
    w_qwen, w_qwen_i8 = _make_trellis_pair(4, 2048, 512, group_size=256, seed=9868)
    for rows in (1, 4):
        x, ids, wts = _rand_x(rows, 2048), _randint_ids(rows, 2, 4), _rand_wts(rows, 2)
        assert torch.equal(call_moe(x, w_qwen, ids, wts), call_moe(x, w_qwen_i8, ids, wts))

    # Misaligned qdata (storage_offset / data_ptr % 4 != 0) is rejected by MoEFixture.
    w_base = _make_trellis(2, 256, 128, up_bs=64, seed=9870)
    pad = torch.empty(w_base.gate_up_qdata.numel() + 16, dtype=torch.uint8, device="cuda")
    off = 1 if pad.data_ptr() % 4 == 0 else 0
    misaligned_up = pad[off : off + w_base.gate_up_qdata.numel()].view_as(w_base.gate_up_qdata)
    misaligned_up.copy_(w_base.gate_up_qdata)
    with pytest.raises(ValueError, match="4-byte aligned"):
        _replace_proj(w_base.gate_up, qdata=misaligned_up)


def _make_rdna4_sparse_decode_fixture(
    seed: int,
) -> tuple[MoEFixture, MoEFixture, torch.Tensor, int, int]:
    num_slots, hidden, inter = 16, 2048, 512
    w_trellis, w_i8 = _make_trellis_pair(num_slots, hidden, inter, group_size=256, seed=seed)
    slot_map = _i64([i if i % 4 != 3 else -1 for i in range(num_slots)])
    return w_trellis, w_i8, slot_map, num_slots, hidden


def test_gpu_rdna4_sparse_decode_unbatched_and_fused_down() -> None:
    """Verify RDNA4 sparse M=2 unbatched and multi-row fused-down decode parity and dispatch."""
    torch.manual_seed(9872)
    w_trellis, w_i8, slot_map, num_slots, hidden = _make_rdna4_sparse_decode_fixture(seed=9873)

    # 1. Trellis sparse decode: M=2/4/8 route through multi-warp batched LDS up + short down.
    for rows in (2, 4, 8):
        x, ids, wts = _rand_x(rows, hidden), _randint_ids(rows, 2, num_slots), _rand_wts(rows, 2)
        ids[0], ids[1, 0], ids[1, 1] = 3, 3, 2
        out_t = torch.full((rows, hidden), -0.0, device="cuda", dtype=_BF16)
        out_i8 = out_t.clone()
        actual, launches = _run_and_record(
            x, w_trellis, ids, wts, expert_to_slot=slot_map, out=out_t, accumulate=True
        )
        assert actual is out_t
        assert launches == _BATCHED_LAUNCHES
        expected_i8 = call_moe(
            x, w_i8, ids, wts, expert_to_slot=slot_map, out=out_i8, accumulate=True
        )
        assert torch.signbit(actual[0]).all()
        assert torch.equal(actual, expected_i8)

    # 2. ConvRot INT8 sparse decode: M=2 (k=2) and M=4 (k=1) use fused_down & preserve -0.0.
    unbatched_max_rows = (
        4 if AcceleratorTarget.from_device(torch.device("cuda")).architecture == "gfx1201" else 2
    )
    for rows, top_k in ((2, 2), (4, 1)):
        x, ids, wts = (
            _rand_x(rows, hidden),
            _randint_ids(rows, top_k, num_slots),
            _rand_wts(rows, top_k),
        )
        ids[0], ids[1, 0] = 3, 4
        out_buf = torch.full((rows, hidden), -0.0, device="cuda", dtype=_BF16)
        expected = reference_for_weights(
            x, w_i8, ids, wts, expert_to_slot=slot_map, out=out_buf.clone(), accumulate=True
        )
        actual, launches = _run_and_record(
            x, w_i8, ids, wts, expert_to_slot=slot_map, out=out_buf, accumulate=True
        )
        assert (_BUCKET in launches) is (rows > unbatched_max_rows)
        assert any(_I8_GEMV in n for n in launches)
        assert any(_I8_DOWN_FUSED in n for n in launches)
        assert _REDUCE not in launches
        assert torch.signbit(actual[0]).all()
        assert_matches_reference(
            actual[1:], expected[1:], weight_format="convrot_int8", dtype=_BF16
        )


def test_gpu_rdna4_sparse_decode_compile_dynamic() -> None:
    """Verify ``torch.compile(fullgraph=True, dynamic=True)`` across sparse RDNA4 decode paths."""
    torch.manual_seed(9874)
    w_trellis, w_i8, slot_map, num_slots, hidden = _make_rdna4_sparse_decode_fixture(seed=9875)

    def _make_inputs(rows: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return _rand_x(rows, hidden), _randint_ids(rows, 2, num_slots), _rand_wts(rows, 2)

    for w_cur in (w_trellis, w_i8):
        # Start with rows=3 != top_k=2 so Dynamo does not specialize rows == top_k.
        _assert_compile_dynamic(
            lambda inp, r_ids, r_wts, w_cur=w_cur: call_moe(
                inp, w_cur, r_ids, r_wts, expert_to_slot=slot_map
            ),
            frame_rows=(3, 2, 4, 8),
            extra_rows=(1,),
            make_inputs=_make_inputs,
            exact=False,
        )


def test_gpu_rdna4_trellis_adaptive_m_tiles_bit_exact() -> None:
    # Skewed per-slot counts exercising quarter, half, and full adaptive M-tiles across 3 tiers.
    cases = (
        ([4, 16, 18, 34], 256),
        ([12, 46, 90, 148], 64),
        ([16, 48, 80, 144], 128),
        ([20, 96, 200, 564], 256),
    )
    for idx, (counts, bs) in enumerate(cases):
        torch.manual_seed(9890 + idx)
        total_pairs = sum(counts)
        rows = total_pairs // 2
        assert total_pairs % 2 == 0
        w, w_i8 = _make_trellis_pair(len(counts), 256, 256, up_bs=bs, seed=9895 + idx)
        flat_ids = torch.cat(
            [torch.full((c,), s, device="cuda", dtype=torch.int64) for s, c in enumerate(counts)]
        )
        ids = flat_ids[torch.randperm(total_pairs, device="cuda")].view(rows, 2).contiguous()
        x, wts = _rand_x(rows, 256), _rand_wts(rows, 2)
        actual, launches = _run_and_record(x, w, ids, wts)
        expected = call_moe(x, w_i8, ids, wts)
        assert sum(_GEMM in n for n in launches) == 2
        assert torch.equal(actual, expected)
        if idx == 1:
            assert_matches_reference(
                expected,
                reference_for_weights(x, w_i8, ids, wts),
                weight_format="convrot_int8",
                dtype=_BF16,
            )


def test_gpu_rdna4_trellis_m1_fused_down_coop_shapes() -> None:
    """Verify RDNA4 cooperative 4-warp x 4-row down_fused dispatch and parity across shapes."""
    torch.manual_seed(9996)
    configs: tuple[tuple[int, int, int, float, torch.dtype, tuple[int, ...], bool], ...] = (
        (256, 2048, 512, 6.0, _BF16, (4, 5, 6, 7, 8, 9, 10), True),
        (256, 4096, 512, 6.0, _BF16, (9,), True),
        (256, 256, 256, 6.0, _BF16, (5, 6, 9), True),
        (256, 512, 768, 6.0, _FP16, (6, 9), True),
        (256, 512, 512, 4.0, _FP32, (6, 8, 9), True),
        (256, 512, 512, 6.0, _BF16, (2, 3), False),
        (256, 512, 1024, 6.0, _BF16, (9,), False),
        (128, 512, 256, 6.0, _BF16, (6, 9), False),
    )
    for idx, (bs, hidden, inter, bpw, dtype, top_ks, expect_coop) in enumerate(configs):
        w, w_i8 = _make_trellis_pair(
            12, hidden, inter, up_bs=bs, bpw=bpw, dtype=dtype, seed=9997 + idx
        )
        x = _rand_x(1, hidden, dtype)
        prep = prep_moe(x, w)
        expected_up = _UP_LDS if (bs == 256 and hidden in (1024, 2048, 3072, 4096)) else _DOT4_GEMV
        expected_down = _DOWN_COOP if expect_coop else _DOWN_FUSED
        for top_k in top_ks:
            ids, wts = _arange_ids(top_k), _softmax_wts(1, top_k, dtype)
            actual, launches = _run_and_record(prep, w, ids, wts)
            assert launches == [expected_up, _ACT_QUANT, expected_down]
            _assert_matches_i8_ref(actual, x, w_i8, ids, wts)


def _assert_rdna4_m1_coop_slot_map_and_acc(
    x2: torch.Tensor,
    ids2: torch.Tensor,
    wts2: torch.Tensor,
    w_q4: MoEFixture,
    w_q4_i8: MoEFixture,
    slot_map: torch.Tensor,
) -> torch.Tensor:
    dtype = x2.dtype
    out_miss = torch.full((1, 2048), -0.0, device="cuda", dtype=dtype)
    _, launches_miss = _run_and_record(
        prep_moe(x2[:1], w_q4),
        w_q4,
        ids2[:1],
        wts2[:1],
        expert_to_slot=slot_map,
        out=out_miss,
        accumulate=True,
    )
    assert _DOWN_COOP in launches_miss
    _assert_neg_zero(out_miss[0])

    base1 = torch.randn((1, 2048), device="cuda", dtype=dtype) * 0.5
    out_part = base1.clone()
    _, launches_part = _run_and_record(
        prep_moe(x2[1:2], w_q4),
        w_q4,
        ids2[1:2],
        wts2[1:2],
        expert_to_slot=slot_map,
        out=out_part,
        accumulate=True,
    )
    assert _DOWN_COOP in launches_part
    ref_delta = reference_for_weights(
        x2[1:2], w_q4_i8, ids2[1:2], wts2[1:2], expert_to_slot=slot_map
    )[0].to(device="cuda", dtype=_FP32)
    assert_matches_reference(
        out_part[0],
        (base1[0].float() + ref_delta).to(dtype),
        weight_format="convrot_trellis",
        dtype=dtype,
    )
    return ref_delta


def test_gpu_rdna4_trellis_m1_fused_down_coop_edges_and_compile() -> None:
    """Verify RDNA4 down_fused M=1, M=2 batched, slot_map, accumulate, compile, and graph."""
    torch.manual_seed(10009)
    w_q4, w_q4_i8 = _make_trellis_pair(20, 2048, 512, group_size=256, bpw=6.0, seed=10010)
    slot_map = torch.full((32,), -1, device="cuda", dtype=torch.int64)
    slot_map[2:22] = torch.arange(20, device="cuda", dtype=torch.int64)
    torch._dynamo.reset()
    try:
        compiled_fn = torch.compile(
            lambda a, i, wt: call_moe(a, w_q4, i, wt), fullgraph=True, dynamic=True
        )
        for top_k in (6, 8, 9):
            x2 = _rand_x(2, 2048)
            ids2 = _arange_ids(top_k).repeat(2, 1) + 2
            ids2[0], ids2[1, 0], ids2[1, -1] = 0, 0, 1
            wts2 = _softmax_wts(2, top_k)
            ref_row1_delta = _assert_rdna4_m1_coop_slot_map_and_acc(
                x2, ids2, wts2, w_q4, w_q4_i8, slot_map
            )

            base2 = torch.randn((2, 2048), device="cuda", dtype=_BF16) * 0.5
            base2[0] = -0.0
            out_acc = base2.clone()
            _, launches_acc = _run_and_record(
                prep_moe(x2, w_q4),
                w_q4,
                ids2,
                wts2,
                expert_to_slot=slot_map,
                out=out_acc,
                accumulate=True,
            )
            assert launches_acc.count(_BATCHED) == 2
            assert _REDUCE in launches_acc
            _assert_neg_zero(out_acc[0])
            assert_matches_reference(
                out_acc[1],
                (base2[1].float() + ref_row1_delta).to(_BF16),
                weight_format="convrot_trellis",
                dtype=_BF16,
            )

            out_zero = torch.ones((1, 2048), device="cuda", dtype=_BF16)
            call_moe(
                x2[:1],
                w_q4,
                torch.zeros((1, top_k), device="cuda", dtype=torch.int64),
                wts2[:1],
                expert_to_slot=slot_map,
                out=out_zero,
                accumulate=False,
            )
            assert torch.all(out_zero == 0)

            ids1 = _arange_ids(top_k)
            ref1 = _assert_matches_i8_ref(
                compiled_fn(x2[:1], ids1, wts2[:1]), x2[:1], w_q4_i8, ids1, wts2[:1]
            )
            _assert_hip_graph_replay(x2[:1], w_q4, ids1, wts2[:1], ref1, base=base2[1:2])
    finally:
        torch._dynamo.reset()

    # 4B-aligned (non-8B) down_qdata falls back cleanly to 1-warp down_fused.
    w_4b = _with_4b_qdata(w_q4, shift_down=True)
    x1, ids9, wts9 = _rand_x(1, 2048), _arange_ids(9), _softmax_wts(1, 9)
    actual_4b, launches_4b = _run_and_record(x1, w_4b, ids9, wts9)
    assert _DOWN_FUSED in launches_4b
    assert _DOWN_COOP not in launches_4b
    _assert_matches_i8_ref(actual_4b, x1, w_q4_i8, ids9, wts9)


def _assert_rdna4_up_swiglu_strided_and_4b() -> None:
    w_full, w_full_i8 = _make_trellis_pair(
        8,
        2048,
        512,
        bpw=6.0,
        up_first=True,
        seed=12201,
        gate_bound=5.0,
        up_bound=6.0,
        gate_alpha=1.2,
        up_bias=0.3,
    )
    w_strided = _slice_strided_weights(w_full)
    w_strided_i8 = decode_trellis_moe_weights_to_int8(w_strided)
    x_st, slot_map = _rand_x(1, 2048), _i64([2, -1, 0, 3, -1, 1])
    ids_st = _i64([[0, 1, 3, 4, 5, 0]])
    wts_st = torch.tensor([[0.25, 0.15, 0.2, 0.1, 0.15, 0.15]], device="cuda", dtype=_BF16)
    actual_st, launches_st = _run_and_record(
        prep_moe(x_st, w_strided), w_strided, ids_st, wts_st, expert_to_slot=slot_map
    )
    assert launches_st == [_UP_LDS, _ACT_QUANT, _DOWN_COOP]
    _assert_matches_i8_ref(actual_st, x_st, w_strided_i8, ids_st, wts_st, expert_to_slot=slot_map)
    assert torch.equal(
        call_moe(
            x_st, w_strided, _i64([[1, 4, 1, 4]]), _const_wts(1, 4, 0.25), expert_to_slot=slot_map
        ),
        torch.zeros_like(x_st),
    )

    w_4b = _with_4b_qdata(w_full, shift_up=True)
    ids4 = _i64([[0, 2, 4, 6, 1, 3]])
    actual_4b, launches_4b = _run_and_record(x_st, w_4b, ids4, wts_st)
    assert _DOT4_GEMV in launches_4b
    assert _UP_LDS not in launches_4b
    actual_full, launches_full = _run_and_record(x_st, w_full, ids4, wts_st)
    assert _UP_LDS in launches_full
    assert torch.equal(actual_full, actual_4b)
    _assert_matches_i8_ref(actual_4b, x_st, w_full_i8, ids4, wts_st)


def test_gpu_rdna4_trellis_fused_up_swiglu_variable_row() -> None:
    """Verify RDNA4 fused up_proj+SwiGLU across bpr=4/8/12/16, cliff grids, M=2, compile, graph."""
    torch.manual_seed(12101)

    # 1. Mixed variable-row 2..6 bpw across bpr=(4, 8, 12, 16), cliff top_k, M=1/2, dtypes, affine.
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
        (1, 2048, 512, 9, _BF16, False, None, None, None, None),
        (1, 2048, 512, 8, _BF16, False, None, None, None, None),
        (1, 2048, 512, 6, _BF16, True, 6.0, 7.0, 1.25, 0.5),
        (1, 2048, 512, 2, _BF16, True, 6.0, 7.0, 1.25, 0.5),
        (2, 2048, 256, 6, _BF16, False, None, None, None, None),
        (1, 1024, 256, 9, _FP16, True, 5.0, None, None, None),
        (1, 3072, 512, 8, _FP16, False, None, 6.0, 0.85, -0.25),
        (1, 4096, 512, 6, _FP32, True, 4.0, 5.0, 1.1, 0.2),
    )
    for idx, (rows, hidden, inter, top_k, dtype, up_first, gb, ub, ga, ubi) in enumerate(cases):
        w, w_i8 = _make_trellis_pair(
            max(16, rows * top_k + 4),
            hidden,
            inter,
            bpw=4.0 if idx == 5 else 6.0,
            dtype=dtype,
            up_first=up_first,
            seed=12110 + idx,
            gate_bound=gb,
            up_bound=ub,
            gate_alpha=ga,
            up_bias=ubi,
        )
        x = _rand_x(rows, hidden, dtype)
        ids = torch.arange(rows * top_k, device="cuda", dtype=torch.int64).view(rows, top_k)
        wts = _softmax_wts(rows, top_k, dtype)
        actual, launches = _run_and_record(prep_moe(x, w), w, ids, wts)
        if rows == 1:
            assert launches == [_UP_LDS, _ACT_QUANT, _DOWN_COOP if top_k >= 4 else _DOWN_FUSED]
        else:
            assert launches == _BATCHED_PREP_LAUNCHES
        _assert_rdna4_trellis_parity(
            actual, x, w_i8, ids, wts, exact_bf16_fp16=top_k < 4, label=f"RDNA4 case {idx}"
        )

    # 2. gelu_tanh routes through 4-warp LDS up_proj; asymmetric (up=256, down=64, I=320) exact.
    w_gelu, w_gelu_i8 = _make_trellis_pair(10, 2048, 512, bpw=6.0, act="gelu_tanh", seed=12150)
    x_g, ids_g, wts_g = _rand_x(1, 2048), _i64([[0, 2, 5, 7, 8, 9]]), _const_wts(1, 6, 1.0 / 6.0)
    actual_g, launches_g = _run_and_record(prep_moe(x_g, w_gelu), w_gelu, ids_g, wts_g)
    assert launches_g == [_UP_LDS, _ACT_QUANT, _DOWN_COOP]
    _assert_matches_i8_ref(actual_g, x_g, w_gelu_i8, ids_g, wts_g)

    w_asym, w_asym_i8 = _make_trellis_pair(8, 1024, 320, dn_bs=64, bpw=6.0, seed=12188)
    x_a, ids_a, wts_a = _rand_x(1, 1024), _i64([[0, 2, 5, 7]]), _const_wts(1, 4, 0.25)
    actual_a, launches_a = _run_and_record(prep_moe(x_a, w_asym), w_asym, ids_a, wts_a)
    assert launches_a == [_UP_LDS, _ACT_QUANT, _DOWN_FUSED]
    assert torch.equal(actual_a, call_moe(x_a, w_asym_i8, ids_a, wts_a))

    # 3. Strided [::2] views, misses, duplicates, 4B fallback, torch.compile, & HIP Graph.
    _assert_rdna4_up_swiglu_strided_and_4b()
    w_var, w_var_i8 = _make_trellis_pair(12, 2048, 512, bpw=6.0, seed=12199)
    x_v, ids_v, wts_v = _rand_x(1, 2048), _arange_ids(9), _const_wts(1, 9, 1.0 / 9.0)
    eager_v = call_moe(x_v, w_var, ids_v, wts_v)
    _assert_matches_i8_ref(eager_v, x_v, w_var_i8, ids_v, wts_v)
    _assert_compiled_once(w_var, x_v, ids_v, wts_v, eager_v)
    _assert_hip_graph_replay(x_v, w_var, ids_v, wts_v, eager_v)


def test_gpu_rdna4_trellis_batched_multiwarp_parity_and_edges() -> None:
    """Verify RDNA4 batched multi-warp parity, active_m=1..8 tiles, edges, compile, & HIP Graph."""
    torch.manual_seed(12301)

    # 1. MTP/overlapping + shared-expert routing across short/lds/general & non-pow2 shapes.
    shape_cases = (
        (2, 2048, 256, 256, _BF16),
        (3, 2048, 512, 256, _BF16),
        (5, 2048, 256, 256, _BF16),
        (6, 1024, 768, 256, _FP16),
        (8, 1024, 768, 256, _BF16),
        (8, 2048, 512, 256, _BF16),
        (12, 2048, 512, 256, _BF16),
        (4, 3072, 1024, 256, _BF16),
        (7, 3072, 1024, 256, _BF16),
        (4, 4096, 512, 256, _FP32),
        (8, 4096, 512, 256, _FP32),
        (4, 512, 320, 256, _BF16),
        (4, 1280, 512, 256, _BF16),
        (8, 1280, 512, 256, _BF16),
        (4, 1536, 512, 256, _BF16),
        (8, 1536, 512, 256, _FP16),
        (8, 2560, 512, 256, _BF16),
        (4, 5120, 512, 256, _BF16),
        (4, 512, 256, 128, _BF16),
        (6, 512, 256, 128, _BF16),
        (3, 512, 256, 64, _FP16),
        (7, 512, 256, 64, _FP16),
    )
    for idx, (rows, hidden, inter, bs, dtype) in enumerate(shape_cases):
        num_slots, top_k = 16, 5
        w, w_i8 = _make_trellis_pair(
            num_slots,
            hidden,
            inter,
            up_bs=bs,
            dn_bs=bs if inter % bs == 0 else 64,
            bpw=6.0,
            dtype=dtype,
            seed=12310 + idx,
        )
        x, wts = _rand_x(rows, hidden, dtype), _softmax_wts(rows, top_k, dtype)
        ids = torch.zeros((rows, top_k), device="cuda", dtype=torch.int64)
        for r in range(rows):
            ids[r, 1] = 1 if r < 5 else (6 + r) % num_slots
            ids[r, 2] = 2 if r < 3 else (9 + r) % num_slots
            ids[r, 3] = 3 if r < 2 else (12 + r) % num_slots
            ids[r, 4] = (4 + r) % num_slots
        actual, launches = _run_and_record(x, w, ids, wts)
        assert launches == _BATCHED_LAUNCHES, (
            f"case {idx} (M={rows}, H={hidden}, I={inter}, bs={bs}): {launches}"
        )
        _assert_rdna4_trellis_parity(
            actual, x, w_i8, ids, wts, exact_bf16_fp16=True, label=f"case {idx}"
        )

    # 2. Strided block_scales, 4B qdata fallback, HIP Graph (bm=4 & bm=8), and dynamic compile.
    def _pad_last(t: torch.Tensor, new_k: int) -> torch.Tensor:
        padded = torch.zeros((*t.shape[:2], new_k), dtype=t.dtype, device=t.device)
        padded[:, :, : t.shape[2]].copy_(t)
        return padded[:, :, : t.shape[2]]

    w_full, w_full_i8 = _make_trellis_pair(16, 2048, 512, bpw=6.0, seed=12399)
    assert w_full.gate_up_block_scales is not None
    assert w_full.down_block_scales is not None
    w_strided = replace(
        w_full,
        gate_up=_replace_proj(
            w_full.gate_up, block_scales=_pad_last(w_full.gate_up_block_scales, 10)
        ),
        down=_replace_proj(w_full.down, block_scales=_pad_last(w_full.down_block_scales, 5)),
    )
    x4, ids4, wts4 = _rand_x(4, 2048), _randint_ids(4, 6, 16), _softmax_wts(4, 6)
    eager4 = call_moe(x4, w_full, ids4, wts4)
    strided4, launches_strided = _run_and_record(x4, w_strided, ids4, wts4)
    assert launches_strided.count(_BATCHED) == 2
    assert torch.equal(strided4, eager4)

    w_4b = _with_4b_qdata(w_full, shift_up=True, shift_down=True)
    x6, ids6, wts6 = _rand_x(6, 2048), _randint_ids(6, 6, 16), _softmax_wts(6, 6)
    ids6[:, 0] = 0
    for xm, idm, wtm, eager_m in (
        (x4, ids4, wts4, eager4),
        (x6, ids6, wts6, call_moe(x6, w_full, ids6, wts6)),
    ):
        out_4b, launches_4b = _run_and_record(xm, w_4b, idm, wtm)
        assert launches_4b.count(_DOT4_GEMV) == 2
        assert torch.equal(out_4b, eager_m)
        _assert_hip_graph_replay(xm, w_full, idm, wtm, eager_m)

    torch._dynamo.reset()
    try:
        compiled_fn = torch.compile(
            lambda a, i, wt: call_moe(a, w_full, i, wt), fullgraph=True, dynamic=True
        )
        for m_dyn in (1, 2, 4, 6, 8):
            xm, idm, wtm = _rand_x(m_dyn, 2048), _randint_ids(m_dyn, 6, 16), _softmax_wts(m_dyn, 6)
            eager_m = call_moe(xm, w_full, idm, wtm)
            assert torch.equal(compiled_fn(xm, idm, wtm), eager_m)
            _assert_matches_i8_ref(eager_m, xm, w_full_i8, idm, wtm)
    finally:
        torch._dynamo.reset()


def _assert_rdna4_bs256_invalid_slot_offsets(
    w_gap8: MoEFixture,
    up_q8: torch.Tensor,
    up_off8: torch.Tensor,
    dn_q8: torch.Tensor,
    dn_off8: torch.Tensor,
) -> None:
    slot_map_miss = torch.arange(8, device="cuda", dtype=torch.int64)
    slot_map_miss[1] = -1
    w_4b_fb = replace(
        w_gap8,
        gate_up=_replace_proj(
            w_gap8.gate_up, qdata=shift_qdata_by_4b(up_q8), slot_offsets=up_off8.clone()
        ),
        down=_replace_proj(
            w_gap8.down, qdata=shift_qdata_by_4b(dn_q8), slot_offsets=dn_off8.clone()
        ),
    )
    assert w_4b_fb.gate_up_slot_offsets is not None
    assert w_4b_fb.down_slot_offsets is not None
    x1, x4 = _rand_x(1, 1024), _rand_x(4, 1024)
    guard_batches: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for bx, raw_ids, wt_val in (
        (x1, [[0, 2, 3, 4, 5, 1]], 1.0 / 6.0),
        (x1, [[0, 2, 3, 4, 1]], 0.2),
        (x1, [[0, 1, 2, 3]], 0.25),
        (x1, [[0, 1]], 0.5),
        (x4, [[0, 1], [2, 1], [1, 3], [0, 2]], 0.5),
    ):
        bids = _i64(raw_ids)
        bwts = torch.full(bids.shape, wt_val, device="cuda", dtype=_BF16)
        guard_batches.append(
            (bx, bids, bwts, call_moe(bx, w_gap8, bids, bwts, expert_to_slot=slot_map_miss))
        )
    bx4, ids_m4, wts_m4, ref_m4 = guard_batches[-1]
    for mutate_down in (False, True):
        target_numel = dn_q8.numel() if mutate_down else up_q8.numel()
        for bad_kind, bad_val in (
            ("misaligned_4b", 4),
            ("oob_tail", target_numel - 4),
            ("oob_far", target_numel + 64),
            ("negative", -8),
        ):
            up_so, dn_so = up_off8.clone(), dn_off8.clone()
            (dn_so if mutate_down else up_so)[1] = bad_val
            w_bad = replace(
                w_gap8,
                gate_up=_replace_proj(w_gap8.gate_up, slot_offsets=up_so),
                down=_replace_proj(w_gap8.down, slot_offsets=dn_so),
            )
            for bx, bids, bwts, bref in guard_batches:
                assert torch.equal(call_moe(bx, w_bad, bids, bwts), bref)
            if bad_kind in ("misaligned_4b", "oob_tail"):
                w_4b_fb.gate_up_slot_offsets.copy_(up_so)
                w_4b_fb.down_slot_offsets.copy_(dn_so)
                out_fb, launches_fb = _run_and_record(bx4, w_4b_fb, ids_m4, wts_m4)
                assert launches_fb.count(_DOT4_GEMV) == 2
                assert torch.equal(out_fb, ref_m4)


def test_gpu_rdna4_trellis_slot_offsets_align_and_bounds_guards() -> None:
    """Verify RDNA4 Trellis MoE 8B/4B slot_offsets alignment and buffer-length bounds guards."""
    torch.manual_seed(12401)

    # 1. 8B-aligned (non-16B) slot_offsets work bit-exact on bs=256 M=1 and M=4.
    w_base = _make_trellis(8, 1024, 512, bpw=6.0, seed=12402)
    w_gap8, up_q8, up_off8, dn_q8, dn_off8 = _repack_moe_fixture_with_gap(w_base, gap_bytes=8)
    assert int(up_off8[1].item()) % 16 == 8
    assert int(dn_off8[1].item()) % 16 == 8
    w_gap8_i8 = decode_trellis_moe_weights_to_int8(w_gap8)
    for rows, top_k, exp_kernels in (
        (1, 5, (_UP_LDS, _DOWN_COOP)),
        (1, 2, (_UP_LDS, _DOWN_FUSED)),
        (4, 4, (_BATCHED,)),
    ):
        x = _rand_x(rows, 1024)
        ids = torch.arange(rows * top_k, device="cuda", dtype=torch.int64).view(rows, top_k) % 8
        wts = _softmax_wts(rows, top_k)
        actual, launches = _run_and_record(x, w_gap8, ids, wts)
        for kname in exp_kernels:
            assert kname in launches
        if top_k < 4 or rows > 1:
            assert torch.equal(actual, call_moe(x, w_gap8_i8, ids, wts))
        else:
            _assert_matches_i8_ref(actual, x, w_gap8_i8, ids, wts)

    # 2. Live-mutated invalid bs=256 slot_offsets safely zero the bad slot across all AMD kernels.
    _assert_rdna4_bs256_invalid_slot_offsets(w_gap8, up_q8, up_off8, dn_q8, dn_off8)

    # 3. bs=128 keeps 4B slot_offsets valid (gap=4) while guarding OOB / non-4B offsets.
    w_128 = _make_trellis(6, 512, 256, up_bs=128, bpw=4.0, seed=12403)
    w_128_g4, _, up_off4, dn_q4, dn_off4 = _repack_moe_fixture_with_gap(w_128, gap_bytes=4)
    assert int(up_off4[1].item()) % 8 == 4
    assert int(dn_off4[1].item()) % 8 == 4
    w_128_i8 = decode_trellis_moe_weights_to_int8(w_128_g4)
    x_128, ids_128, wts_128 = (
        _rand_x(4, 512),
        _i64([[0, 1], [1, 2], [2, 3], [0, 3]]),
        _const_wts(4, 2, 0.5),
    )
    actual_128, launches_128 = _run_and_record(x_128, w_128_g4, ids_128, wts_128)
    assert launches_128.count(_BATCHED) == 2
    assert torch.equal(actual_128, call_moe(x_128, w_128_i8, ids_128, wts_128))

    slot_map_128 = torch.arange(6, device="cuda", dtype=torch.int64)
    slot_map_128[1] = -1
    ref_128_miss = call_moe(x_128, w_128_g4, ids_128, wts_128, expert_to_slot=slot_map_128)
    assert w_128_g4.down_slot_offsets is not None
    for bad_val in (2, dn_q4.numel(), -4):
        w_128_g4.down_slot_offsets[1] = bad_val
        assert torch.equal(call_moe(x_128, w_128_g4, ids_128, wts_128), ref_128_miss)
    torch.cuda.synchronize()


def test_gpu_rdna4_trellis_m1_up_lds_1input_and_bpr3() -> None:
    """Verify RDNA4 M=1 4-warp LDS up_proj for 1-input activations and bpr=3..16 shapes."""
    torch.manual_seed(12501)

    # 1. bpr=3 (LatentMoE H=768) across rpw=1/2/4, non-pow2 I=320, & wide bpr=4..16 1-input shapes.
    cases: tuple[tuple[int, int, int, ActivationKind, float | None, torch.dtype, int], ...] = (
        (768, 256, 2, "relu2", None, _BF16, 256),
        (768, 256, 10, "relu2", 16.0, _BF16, 256),
        (768, 320, 10, "relu2", 16.0, _BF16, 64),
        (768, 512, 10, "relu2", 16.0, _BF16, 256),
        (768, 768, 10, "gelu_tanh", 16.0, _FP16, 256),
        (768, 1024, 10, "relu2", 16.0, _BF16, 256),
        (768, 512, 10, "swiglu", None, _BF16, 256),
        (1024, 512, 8, "relu2", 16.0, _BF16, 256),
        (1536, 768, 8, "relu2", None, _BF16, 256),
        (2048, 512, 2, "relu2", 16.0, _FP16, 256),
        (3072, 768, 8, "gelu_tanh", None, _FP32, 256),
        (4096, 768, 8, "relu2", 16.0, _BF16, 256),
    )
    for idx, (hidden, inter, top_k, act_fn, softcap, dtype, dn_bs) in enumerate(cases):
        w, w_i8 = _make_trellis_pair(
            max(16, top_k + 4),
            hidden,
            inter,
            dn_bs=dn_bs,
            bpw=6.0,
            dtype=dtype,
            act=act_fn,
            input_softcap=softcap,
            seed=12510 + idx,
        )
        x, ids, wts = _rand_x(1, hidden, dtype), _arange_ids(top_k), _softmax_wts(1, top_k, dtype)
        actual, launches = _run_and_record(prep_moe(x, w), w, ids, wts)
        expected_down = (
            _DOWN_COOP if (dn_bs == 256 and top_k >= 4 and inter // 256 <= 3) else _DOWN_FUSED
        )
        assert launches == [_UP_LDS, _ACT_QUANT, expected_down]
        _assert_rdna4_trellis_parity(
            actual, x, w_i8, ids, wts, exact_bf16_fp16=top_k < 4, label=f"case {idx}"
        )

    # 2. bpr=3 m1_up_lds edges: native 3-D uniform parity, 4B fallback, invalid slot_offsets.
    w_full, w_full_i8 = _make_trellis_pair(
        12, 768, 512, bpw=6.0, act="relu2", input_softcap=16.0, seed=12590
    )
    x1, ids10, wts10 = _rand_x(1, 768), _arange_ids(10), _softmax_wts(1, 10)
    out_lds, launches_lds = _run_and_record(x1, w_full, ids10, wts10)
    assert _UP_LDS in launches_lds
    _assert_matches_i8_ref(out_lds, x1, w_full_i8, ids10, wts10)

    gen = torch.Generator(device="cpu").manual_seed(12591)
    u_kw: dict[str, Any] = {
        "block_size": 256,
        "group_size": 64,
        "dtype": _BF16,
        "device": "cuda",
        "bytes_per_block": 128,
        "generator": gen,
        "uniform_3d": True,
    }
    gu_u, dn_u = make_trellis_3d(10, 512, 768, **u_kw), make_trellis_3d(10, 768, 512, **u_kw)
    w_unif = MoEFixture(gate_up=gu_u, down=dn_u, activation_fn="relu2", input_softcap=16.0)
    w_var = MoEFixture(
        gate_up=uniform_to_variable(gu_u),
        down=uniform_to_variable(dn_u),
        activation_fn="relu2",
        input_softcap=16.0,
    )
    out_u, launches_u = _run_and_record(x1, w_unif, ids10, wts10)
    assert _UP_LDS in launches_u
    assert torch.equal(out_u, call_moe(x1, w_var, ids10, wts10))

    out_4b, launches_4b = _run_and_record(x1, _with_4b_qdata(w_full, shift_up=True), ids10, wts10)
    assert _DOT4_GEMV in launches_4b
    assert _UP_LDS not in launches_4b
    assert torch.equal(out_lds, out_4b)

    w_gap8, up_q8, up_off8, _, _ = _repack_moe_fixture_with_gap(w_full, gap_bytes=8)
    slot_map_miss = torch.arange(12, device="cuda", dtype=torch.int64)
    slot_map_miss[1] = -1
    ref_miss = call_moe(x1, w_gap8, ids10, wts10, expert_to_slot=slot_map_miss)
    for bad_val in (4, up_q8.numel() - 4, up_q8.numel() + 64, -8):
        bad_so = up_off8.clone()
        bad_so[1] = bad_val
        w_bad = replace(w_gap8, gate_up=_replace_proj(w_gap8.gate_up, slot_offsets=bad_so))
        assert torch.equal(call_moe(x1, w_bad, ids10, wts10), ref_miss)

    # 3. Dynamic torch.compile across M=(5, 2, 4, 8) (1 frame) + M=(3, 1) + HIP Graph.
    _assert_compile_dynamic(
        lambda inp, r_ids, r_wts: call_moe(inp, w_full, r_ids, r_wts),
        frame_rows=(5, 2, 4, 8),
        extra_rows=(3, 1),
        make_inputs=lambda r: (_rand_x(r, 768), _randint_ids(r, 10, 12), _softmax_wts(r, 10)),
        exact=True,
    )
    _assert_hip_graph_replay(x1, w_full, ids10, wts10, out_lds)
