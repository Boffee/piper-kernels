"""AMD RDNA4 GPU tests for ConvRot Trellis W8A8 MoE."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest
import torch
from _trellis_fixtures import make_trellis_3d, uniform_to_variable

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._tuning import DispatchThreshold
from piper_kernels.ops import moe_ffn
from piper_kernels.ops._moe._amd import backend as amd_backend
from piper_kernels.ops._moe._amd import tuning as amd_tuning

from ._helpers import (
    REQUIRE_RDNA4_GPU,
    ActivationKind,
    MoEFixture,
    arange_ids,
    assert_compile_dynamic,
    assert_compiled_once,
    assert_matches_i8_ref,
    assert_matches_reference,
    assert_neg_zero_bits,
    assert_prep_graph_replay,
    assert_trellis_decode_matches_oracle,
    call_moe,
    const_wts,
    cuda_i64,
    decode_trellis_moe_weights_to_int8,
    make_trellis_pair,
    make_trellis_weights,
    prep_moe,
    rand_wts,
    rand_x,
    randint_ids,
    reference_for_weights,
    repack_trellis_fixture_with_gap,
    replace_trellis_proj,
    run_moe_and_record,
    shift_qdata_by_4b,
    slice_strided_trellis_weights,
    softmax_wts,
    with_4b_trellis_qdata,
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
        # Fused down_fused / cooperative tree-reduce vs separate weighted_reduce (<=1 ULP).
        torch.testing.assert_close(actual.float(), expected_i8.float(), atol=1e-5, rtol=1e-2)
    else:
        torch.testing.assert_close(actual, expected_i8, atol=1e-6, rtol=1e-6)
    assert_matches_i8_ref(actual, x, w_i8, ids, wts)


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
        # Deep K >= 2048 (odd n_blks, num_stages=1/2, k_chunks=1/2) exercises 2-segment K-stagger.
        (32, 2, 4, 2304, 2048, 256, 4.0, _BF16, "swiglu", None),
        (64, 2, 4, 2176, 2048, 128, 4.0, _BF16, "swiglu", None),
        (64, 2, 4, 4096, 2048, 256, 4.0, _BF16, "swiglu", None),
    )
    for idx, (rows, top_k, num_slots, hidden, inter, bs, bpw, dtype, act, bound) in enumerate(
        cases
    ):
        torch.manual_seed(9800 + idx)
        w, w_i8 = make_trellis_pair(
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
            rand_x(rows, hidden, dtype),
            randint_ids(rows, top_k, num_slots),
            rand_wts(rows, top_k, dtype),
        )
        actual, launches = run_moe_and_record(x, w, ids, wts)
        assert sum(_GEMM in n for n in launches) == 2
        assert not any(_DECODE_I8 in n for n in launches)
        assert torch.equal(actual, call_moe(x, w_i8, ids, wts))

    # Accumulate=True, partial slot map, and all-miss caller-owned output preservation.
    torch.manual_seed(9850)
    w_acc, w_acc_i8 = make_trellis_pair(4, 256, 128, up_bs=64, bpw=6.0, seed=9851)
    x_acc, ids_acc = rand_x(32, 256), randint_ids(32, 2, 6)
    wts_acc, slot_map = rand_wts(32, 2), cuda_i64([1, -1, 0, 3, -1, 2])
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

    # avg_m > trellis_gemm_max_avg_m falls back to decoded INT8 scratch grouped GEMM bit-exactly.
    over_rows = 48  # avg_m = 48 * 2 / 4 = 24 (> 16 cap, > decode max_avg_m)
    x_fb = rand_x(over_rows, 256)
    ids_fb, wts_fb = randint_ids(over_rows, 2, 4), rand_wts(over_rows, 2)
    arch_fb = amd_tuning.resolve_arch_tuning(AcceleratorTarget.from_device(x_fb.device))
    capped_be = amd_backend.make_backend(
        replace(arch_fb, trellis_gemm_max_avg_m=DispatchThreshold(16))
    )
    actual_fb, launches_fb = run_moe_and_record(x_fb, w_acc, ids_fb, wts_fb, backend=capped_be)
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
        w, w_int8 = make_trellis_pair(
            16, 256, 128, up_bs=up_bs, dn_bs=dn_bs, bpw=bpw, dtype=dtype, seed=9861 + idx
        )
        for rows in (1, 4, 16):
            x, ids, wts = (
                rand_x(rows, 256, dtype),
                randint_ids(rows, 2, 16),
                rand_wts(rows, 2, dtype),
            )
            prep = prep_moe(x, w) if use_prep else None
            if prep is not None:
                assert prep.format == "convrot_int8"
                assert prep.data.dtype is torch.int8
                assert prep.scale is not None
                assert prep.scale.dtype is _FP32
            actual, launches = run_moe_and_record(prep if prep is not None else x, w, ids, wts)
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
    w_qwen, w_qwen_i8 = make_trellis_pair(4, 2048, 512, group_size=256, seed=9868)
    for rows in (1, 4):
        x, ids, wts = rand_x(rows, 2048), randint_ids(rows, 2, 4), rand_wts(rows, 2)
        assert torch.equal(call_moe(x, w_qwen, ids, wts), call_moe(x, w_qwen_i8, ids, wts))

    # Misaligned qdata (storage_offset / data_ptr % 4 != 0) is rejected by MoEFixture.
    w_base = make_trellis_weights(2, 256, 128, up_bs=64, seed=9870)
    pad = torch.empty(w_base.gate_up_qdata.numel() + 16, dtype=torch.uint8, device="cuda")
    off = 1 if pad.data_ptr() % 4 == 0 else 0
    misaligned_up = pad[off : off + w_base.gate_up_qdata.numel()].view_as(w_base.gate_up_qdata)
    misaligned_up.copy_(w_base.gate_up_qdata)
    with pytest.raises(ValueError, match="4-byte aligned"):
        replace_trellis_proj(w_base.gate_up, qdata=misaligned_up)


def _make_rdna4_sparse_decode_fixture(
    seed: int,
) -> tuple[MoEFixture, MoEFixture, torch.Tensor, int, int]:
    num_slots, hidden, inter = 16, 2048, 512
    w_trellis, w_i8 = make_trellis_pair(num_slots, hidden, inter, group_size=256, seed=seed)
    slot_map = cuda_i64([i if i % 4 != 3 else -1 for i in range(num_slots)])
    return w_trellis, w_i8, slot_map, num_slots, hidden


def test_gpu_rdna4_sparse_decode_unbatched_and_fused_down() -> None:
    """Verify RDNA4 sparse M=2 unbatched and multi-row fused-down decode parity and dispatch."""
    torch.manual_seed(9872)
    w_trellis, w_i8, slot_map, num_slots, hidden = _make_rdna4_sparse_decode_fixture(seed=9873)

    # 1. Trellis sparse decode: M=2/4/8 route through multi-warp batched LDS up + short down.
    for rows in (2, 4, 8):
        x, ids, wts = rand_x(rows, hidden), randint_ids(rows, 2, num_slots), rand_wts(rows, 2)
        ids[0], ids[1, 0], ids[1, 1] = 3, 3, 2
        out_t = torch.full((rows, hidden), -0.0, device="cuda", dtype=_BF16)
        out_i8 = out_t.clone()
        actual, launches = run_moe_and_record(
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
    for rows, top_k in ((2, 2), (4, 1)):
        x, ids, wts = (
            rand_x(rows, hidden),
            randint_ids(rows, top_k, num_slots),
            rand_wts(rows, top_k),
        )
        ids[0], ids[1, 0] = 3, 4
        out_buf = torch.full((rows, hidden), -0.0, device="cuda", dtype=_BF16)
        expected = reference_for_weights(
            x, w_i8, ids, wts, expert_to_slot=slot_map, out=out_buf.clone(), accumulate=True
        )
        actual, launches = run_moe_and_record(
            x, w_i8, ids, wts, expert_to_slot=slot_map, out=out_buf, accumulate=True
        )
        assert _BUCKET not in launches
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
        return rand_x(rows, hidden), randint_ids(rows, 2, num_slots), rand_wts(rows, 2)

    for w_cur in (w_trellis, w_i8):
        # Start with rows=3 != top_k=2 so Dynamo does not specialize rows == top_k.
        assert_compile_dynamic(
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
        ([20, 96, 200, 564], 64),
    )
    for idx, (counts, bs) in enumerate(cases):
        torch.manual_seed(9890 + idx)
        total_pairs = sum(counts)
        rows = total_pairs // 2
        assert total_pairs % 2 == 0
        w, w_i8 = make_trellis_pair(len(counts), 256, 256, up_bs=bs, seed=9895 + idx)
        flat_ids = torch.cat(
            [torch.full((c,), s, device="cuda", dtype=torch.int64) for s, c in enumerate(counts)]
        )
        ids = flat_ids[torch.randperm(total_pairs, device="cuda")].view(rows, 2).contiguous()
        x, wts = rand_x(rows, 256), rand_wts(rows, 2)
        actual, launches = run_moe_and_record(x, w, ids, wts)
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
        w, w_i8 = make_trellis_pair(
            12, hidden, inter, up_bs=bs, bpw=bpw, dtype=dtype, seed=9997 + idx
        )
        x = rand_x(1, hidden, dtype)
        prep = prep_moe(x, w)
        expected_up = _UP_LDS if (bs == 256 and hidden in (1024, 2048, 3072, 4096)) else _DOT4_GEMV
        expected_down = _DOWN_COOP if expect_coop else _DOWN_FUSED
        for top_k in top_ks:
            ids, wts = arange_ids(top_k), softmax_wts(1, top_k, dtype)
            actual, launches = run_moe_and_record(prep, w, ids, wts)
            assert launches == [expected_up, _ACT_QUANT, expected_down]
            assert_matches_i8_ref(actual, x, w_i8, ids, wts)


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
    _, launches_miss = run_moe_and_record(
        prep_moe(x2[:1], w_q4),
        w_q4,
        ids2[:1],
        wts2[:1],
        expert_to_slot=slot_map,
        out=out_miss,
        accumulate=True,
    )
    assert _DOWN_COOP in launches_miss
    assert_neg_zero_bits(out_miss[0])

    base1 = torch.randn((1, 2048), device="cuda", dtype=dtype) * 0.5
    out_part = base1.clone()
    _, launches_part = run_moe_and_record(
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
    w_q4, w_q4_i8 = make_trellis_pair(20, 2048, 512, group_size=256, bpw=6.0, seed=10010)
    slot_map = torch.full((32,), -1, device="cuda", dtype=torch.int64)
    slot_map[2:22] = torch.arange(20, device="cuda", dtype=torch.int64)
    torch.compiler.reset()
    try:
        compiled_fn = torch.compile(
            lambda a, i, wt: call_moe(a, w_q4, i, wt), fullgraph=True, dynamic=True
        )
        for top_k in (6, 8, 9):
            x2 = rand_x(2, 2048)
            ids2 = arange_ids(top_k).repeat(2, 1) + 2
            ids2[0], ids2[1, 0], ids2[1, -1] = 0, 0, 1
            wts2 = softmax_wts(2, top_k)
            ref_row1_delta = _assert_rdna4_m1_coop_slot_map_and_acc(
                x2, ids2, wts2, w_q4, w_q4_i8, slot_map
            )

            base2 = torch.randn((2, 2048), device="cuda", dtype=_BF16) * 0.5
            base2[0] = -0.0
            out_acc = base2.clone()
            _, launches_acc = run_moe_and_record(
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
            assert_neg_zero_bits(out_acc[0])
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

            ids1 = arange_ids(top_k)
            ref1 = assert_matches_i8_ref(
                compiled_fn(x2[:1], ids1, wts2[:1]), x2[:1], w_q4_i8, ids1, wts2[:1]
            )
            assert_prep_graph_replay(x2[:1], w_q4, ids1, wts2[:1], ref1, base=base2[1:2])
    finally:
        torch.compiler.reset()

    # 4B-aligned (non-8B) down_qdata falls back cleanly to 1-warp down_fused.
    w_4b = with_4b_trellis_qdata(w_q4, shift_down=True)
    x1, ids9, wts9 = rand_x(1, 2048), arange_ids(9), softmax_wts(1, 9)
    actual_4b, launches_4b = run_moe_and_record(x1, w_4b, ids9, wts9)
    assert _DOWN_FUSED in launches_4b
    assert _DOWN_COOP not in launches_4b
    assert_matches_i8_ref(actual_4b, x1, w_q4_i8, ids9, wts9)


def _assert_rdna4_up_swiglu_strided_and_4b() -> None:
    w_full, w_full_i8 = make_trellis_pair(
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
    w_strided = slice_strided_trellis_weights(w_full, contiguous_slot_offsets=True)
    w_strided_i8 = decode_trellis_moe_weights_to_int8(w_strided)
    x_st, slot_map = rand_x(1, 2048), cuda_i64([2, -1, 0, 3, -1, 1])
    ids_st = cuda_i64([[0, 1, 3, 4, 5, 0]])
    wts_st = torch.tensor([[0.25, 0.15, 0.2, 0.1, 0.15, 0.15]], device="cuda", dtype=_BF16)
    actual_st, launches_st = run_moe_and_record(
        prep_moe(x_st, w_strided), w_strided, ids_st, wts_st, expert_to_slot=slot_map
    )
    assert launches_st == [_UP_LDS, _ACT_QUANT, _DOWN_COOP]
    assert_matches_i8_ref(actual_st, x_st, w_strided_i8, ids_st, wts_st, expert_to_slot=slot_map)
    assert torch.equal(
        call_moe(
            x_st,
            w_strided,
            cuda_i64([[1, 4, 1, 4]]),
            const_wts(1, 4, 0.25),
            expert_to_slot=slot_map,
        ),
        torch.zeros_like(x_st),
    )

    w_4b = with_4b_trellis_qdata(w_full, shift_up=True)
    ids4 = cuda_i64([[0, 2, 4, 6, 1, 3]])
    actual_4b, launches_4b = run_moe_and_record(x_st, w_4b, ids4, wts_st)
    assert _DOT4_GEMV in launches_4b
    assert _UP_LDS not in launches_4b
    actual_full, launches_full = run_moe_and_record(x_st, w_full, ids4, wts_st)
    assert _UP_LDS in launches_full
    assert torch.equal(actual_full, actual_4b)
    assert_matches_i8_ref(actual_4b, x_st, w_full_i8, ids4, wts_st)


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
        w, w_i8 = make_trellis_pair(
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
        x = rand_x(rows, hidden, dtype)
        ids = torch.arange(rows * top_k, device="cuda", dtype=torch.int64).view(rows, top_k)
        wts = softmax_wts(rows, top_k, dtype)
        actual, launches = run_moe_and_record(prep_moe(x, w), w, ids, wts)
        if rows == 1:
            assert launches == [_UP_LDS, _ACT_QUANT, _DOWN_COOP if top_k >= 4 else _DOWN_FUSED]
        else:
            assert launches == _BATCHED_PREP_LAUNCHES
        _assert_rdna4_trellis_parity(
            actual, x, w_i8, ids, wts, exact_bf16_fp16=top_k < 4, label=f"RDNA4 case {idx}"
        )

    # 2. gelu_tanh routes through 4-warp LDS up_proj; asymmetric (up=256, down=64, I=320) exact.
    w_gelu, w_gelu_i8 = make_trellis_pair(10, 2048, 512, bpw=6.0, act="gelu_tanh", seed=12150)
    x_g, ids_g, wts_g = (
        rand_x(1, 2048),
        cuda_i64([[0, 2, 5, 7, 8, 9]]),
        const_wts(1, 6, 1.0 / 6.0),
    )
    actual_g, launches_g = run_moe_and_record(prep_moe(x_g, w_gelu), w_gelu, ids_g, wts_g)
    assert launches_g == [_UP_LDS, _ACT_QUANT, _DOWN_COOP]
    assert_matches_i8_ref(actual_g, x_g, w_gelu_i8, ids_g, wts_g)

    w_asym, w_asym_i8 = make_trellis_pair(8, 1024, 320, dn_bs=64, bpw=6.0, seed=12188)
    x_a, ids_a, wts_a = rand_x(1, 1024), cuda_i64([[0, 2, 5, 7]]), const_wts(1, 4, 0.25)
    actual_a, launches_a = run_moe_and_record(prep_moe(x_a, w_asym), w_asym, ids_a, wts_a)
    assert launches_a == [_UP_LDS, _ACT_QUANT, _DOWN_FUSED]
    assert torch.equal(actual_a, call_moe(x_a, w_asym_i8, ids_a, wts_a))

    # 3. Strided [::2] views, misses, duplicates, 4B fallback, torch.compile, & HIP Graph.
    _assert_rdna4_up_swiglu_strided_and_4b()
    w_var, w_var_i8 = make_trellis_pair(12, 2048, 512, bpw=6.0, seed=12199)
    x_v, ids_v, wts_v = rand_x(1, 2048), arange_ids(9), const_wts(1, 9, 1.0 / 9.0)
    eager_v = call_moe(x_v, w_var, ids_v, wts_v)
    assert_matches_i8_ref(eager_v, x_v, w_var_i8, ids_v, wts_v)
    assert_compiled_once(w_var, x_v, ids_v, wts_v, eager_v)
    assert_prep_graph_replay(x_v, w_var, ids_v, wts_v, eager_v)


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
    max_avg_m = amd_tuning.ARCH_TUNINGS["gfx1201"].trellis_gemv_max_avg_m.limit
    for idx, (rows, hidden, inter, bs, dtype) in enumerate(shape_cases):
        top_k = 5
        num_slots = max(16, (rows * top_k + max_avg_m - 1) // max_avg_m)
        w, w_i8 = make_trellis_pair(
            num_slots,
            hidden,
            inter,
            up_bs=bs,
            dn_bs=bs if inter % bs == 0 else 64,
            bpw=6.0,
            dtype=dtype,
            seed=12310 + idx,
        )
        x, wts = rand_x(rows, hidden, dtype), softmax_wts(rows, top_k, dtype)
        ids = torch.zeros((rows, top_k), device="cuda", dtype=torch.int64)
        for r in range(rows):
            ids[r, 1] = 1 if r < 5 else (6 + r) % num_slots
            ids[r, 2] = 2 if r < 3 else (9 + r) % num_slots
            ids[r, 3] = 3 if r < 2 else (12 + r) % num_slots
            ids[r, 4] = (4 + r) % num_slots
        actual, launches = run_moe_and_record(x, w, ids, wts)
        assert launches == _BATCHED_LAUNCHES, (
            f"case {idx} (M={rows}, H={hidden}, I={inter}, bs={bs}): {launches}"
        )
        _assert_rdna4_trellis_parity(
            actual, x, w_i8, ids, wts, exact_bf16_fp16=(rows >= 3), label=f"case {idx}"
        )

    # 2. Strided block_scales, 4B qdata fallback, HIP Graph (bm=4 & bm=8), and dynamic compile.
    def _pad_last(t: torch.Tensor, new_k: int) -> torch.Tensor:
        padded = torch.zeros((*t.shape[:2], new_k), dtype=t.dtype, device=t.device)
        padded[:, :, : t.shape[2]].copy_(t)
        return padded[:, :, : t.shape[2]]

    edge_slots = max(16, (8 * 6 + max_avg_m - 1) // max_avg_m)
    w_full, w_full_i8 = make_trellis_pair(edge_slots, 2048, 512, bpw=6.0, seed=12399)
    assert w_full.gate_up_block_scales is not None
    assert w_full.down_block_scales is not None
    w_strided = replace(
        w_full,
        gate_up=replace_trellis_proj(
            w_full.gate_up, block_scales=_pad_last(w_full.gate_up_block_scales, 10)
        ),
        down=replace_trellis_proj(w_full.down, block_scales=_pad_last(w_full.down_block_scales, 5)),
    )
    x4, ids4, wts4 = rand_x(4, 2048), randint_ids(4, 6, edge_slots), softmax_wts(4, 6)
    eager4 = call_moe(x4, w_full, ids4, wts4)
    strided4, launches_strided = run_moe_and_record(x4, w_strided, ids4, wts4)
    assert launches_strided.count(_BATCHED) == 2
    assert torch.equal(strided4, eager4)

    w_4b = with_4b_trellis_qdata(w_full, shift_up=True, shift_down=True)
    x6, ids6, wts6 = rand_x(6, 2048), randint_ids(6, 6, edge_slots), softmax_wts(6, 6)
    ids6[:, 0] = 0
    for xm, idm, wtm, eager_m in (
        (x4, ids4, wts4, eager4),
        (x6, ids6, wts6, call_moe(x6, w_full, ids6, wts6)),
    ):
        out_4b, launches_4b = run_moe_and_record(xm, w_4b, idm, wtm)
        assert launches_4b.count(_DOT4_GEMV) == 2
        assert torch.equal(out_4b, eager_m)
        assert_prep_graph_replay(xm, w_full, idm, wtm, eager_m)

    torch.compiler.reset()
    try:
        compiled_fn = torch.compile(
            lambda a, i, wt: call_moe(a, w_full, i, wt), fullgraph=True, dynamic=True
        )
        for m_dyn in (1, 2, 4, 6, 8):
            xm = rand_x(m_dyn, 2048)
            idm, wtm = randint_ids(m_dyn, 6, edge_slots), softmax_wts(m_dyn, 6)
            eager_m = call_moe(xm, w_full, idm, wtm)
            assert torch.equal(compiled_fn(xm, idm, wtm), eager_m)
            assert_matches_i8_ref(eager_m, xm, w_full_i8, idm, wtm)
    finally:
        torch.compiler.reset()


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
        gate_up=replace_trellis_proj(
            w_gap8.gate_up, qdata=shift_qdata_by_4b(up_q8), slot_offsets=up_off8.clone()
        ),
        down=replace_trellis_proj(
            w_gap8.down, qdata=shift_qdata_by_4b(dn_q8), slot_offsets=dn_off8.clone()
        ),
    )
    assert w_4b_fb.gate_up_slot_offsets is not None
    assert w_4b_fb.down_slot_offsets is not None
    x1, x4 = rand_x(1, 1024), rand_x(4, 1024)
    guard_batches: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for bx, raw_ids, wt_val in (
        (x1, [[0, 2, 3, 4, 5, 1]], 1.0 / 6.0),
        (x1, [[0, 2, 3, 4, 1]], 0.2),
        (x1, [[0, 1, 2, 3]], 0.25),
        (x1, [[0, 1]], 0.5),
        (x4, [[0, 1], [2, 1], [1, 3], [0, 2]], 0.5),
    ):
        bids = cuda_i64(raw_ids)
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
                gate_up=replace_trellis_proj(w_gap8.gate_up, slot_offsets=up_so),
                down=replace_trellis_proj(w_gap8.down, slot_offsets=dn_so),
            )
            for bx, bids, bwts, bref in guard_batches:
                assert torch.equal(call_moe(bx, w_bad, bids, bwts), bref)
            if bad_kind in ("misaligned_4b", "oob_tail"):
                w_4b_fb.gate_up_slot_offsets.copy_(up_so)
                w_4b_fb.down_slot_offsets.copy_(dn_so)
                out_fb, launches_fb = run_moe_and_record(bx4, w_4b_fb, ids_m4, wts_m4)
                assert launches_fb.count(_DOT4_GEMV) == 2
                assert torch.equal(out_fb, ref_m4)


def test_gpu_rdna4_trellis_slot_offsets_align_and_bounds_guards() -> None:
    """Verify RDNA4 Trellis MoE 8B/4B slot_offsets alignment and buffer-length bounds guards."""
    torch.manual_seed(12401)

    # 1. 8B-aligned (non-16B) slot_offsets work bit-exact on bs=256 M=1 and M=4.
    w_base = make_trellis_weights(8, 1024, 512, bpw=6.0, seed=12402)
    w_gap8, up_q8, up_off8, dn_q8, dn_off8 = repack_trellis_fixture_with_gap(w_base, gap_bytes=8)
    assert int(up_off8[1].item()) % 16 == 8
    assert int(dn_off8[1].item()) % 16 == 8
    w_gap8_i8 = decode_trellis_moe_weights_to_int8(w_gap8)
    for rows, top_k, exp_kernels in (
        (1, 5, (_UP_LDS, _DOWN_COOP)),
        (1, 2, (_UP_LDS, _DOWN_FUSED)),
        (4, 4, (_BATCHED,)),
    ):
        x = rand_x(rows, 1024)
        ids = torch.arange(rows * top_k, device="cuda", dtype=torch.int64).view(rows, top_k) % 8
        wts = softmax_wts(rows, top_k)
        actual, launches = run_moe_and_record(x, w_gap8, ids, wts)
        for kname in exp_kernels:
            assert kname in launches
        if top_k < 4 or rows > 1:
            assert torch.equal(actual, call_moe(x, w_gap8_i8, ids, wts))
        else:
            assert_matches_i8_ref(actual, x, w_gap8_i8, ids, wts)

    # 2. Live-mutated invalid bs=256 slot_offsets safely zero the bad slot across all AMD kernels.
    _assert_rdna4_bs256_invalid_slot_offsets(w_gap8, up_q8, up_off8, dn_q8, dn_off8)

    # 3. bs=128 keeps 4B slot_offsets valid (gap=4) while guarding OOB / non-4B offsets.
    w_128 = make_trellis_weights(6, 512, 256, up_bs=128, bpw=4.0, seed=12403)
    w_128_g4, _, up_off4, dn_q4, dn_off4 = repack_trellis_fixture_with_gap(w_128, gap_bytes=4)
    assert int(up_off4[1].item()) % 8 == 4
    assert int(dn_off4[1].item()) % 8 == 4
    w_128_i8 = decode_trellis_moe_weights_to_int8(w_128_g4)
    x_128, ids_128, wts_128 = (
        rand_x(4, 512),
        cuda_i64([[0, 1], [1, 2], [2, 3], [0, 3]]),
        const_wts(4, 2, 0.5),
    )
    actual_128, launches_128 = run_moe_and_record(x_128, w_128_g4, ids_128, wts_128)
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
        w, w_i8 = make_trellis_pair(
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
        x, ids, wts = rand_x(1, hidden, dtype), arange_ids(top_k), softmax_wts(1, top_k, dtype)
        actual, launches = run_moe_and_record(prep_moe(x, w), w, ids, wts)
        expected_down = (
            _DOWN_COOP if (dn_bs == 256 and top_k >= 4 and inter // 256 <= 3) else _DOWN_FUSED
        )
        assert launches == [_UP_LDS, _ACT_QUANT, expected_down]
        _assert_rdna4_trellis_parity(
            actual, x, w_i8, ids, wts, exact_bf16_fp16=top_k < 4, label=f"case {idx}"
        )

    # 2. bpr=3 m1_up_lds edges: native 3-D uniform parity, 4B fallback, invalid slot_offsets.
    w_full, w_full_i8 = make_trellis_pair(
        12, 768, 512, bpw=6.0, act="relu2", input_softcap=16.0, seed=12590
    )
    x1, ids10, wts10 = rand_x(1, 768), arange_ids(10), softmax_wts(1, 10)
    out_lds, launches_lds = run_moe_and_record(x1, w_full, ids10, wts10)
    assert _UP_LDS in launches_lds
    assert_matches_i8_ref(out_lds, x1, w_full_i8, ids10, wts10)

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
    out_u, launches_u = run_moe_and_record(x1, w_unif, ids10, wts10)
    assert _UP_LDS in launches_u
    assert torch.equal(out_u, call_moe(x1, w_var, ids10, wts10))

    out_4b, launches_4b = run_moe_and_record(
        x1, with_4b_trellis_qdata(w_full, shift_up=True), ids10, wts10
    )
    assert _DOT4_GEMV in launches_4b
    assert _UP_LDS not in launches_4b
    assert torch.equal(out_lds, out_4b)

    w_gap8, up_q8, up_off8, _, _ = repack_trellis_fixture_with_gap(w_full, gap_bytes=8)
    slot_map_miss = torch.arange(12, device="cuda", dtype=torch.int64)
    slot_map_miss[1] = -1
    ref_miss = call_moe(x1, w_gap8, ids10, wts10, expert_to_slot=slot_map_miss)
    for bad_val in (4, up_q8.numel() - 4, up_q8.numel() + 64, -8):
        bad_so = up_off8.clone()
        bad_so[1] = bad_val
        w_bad = replace(w_gap8, gate_up=replace_trellis_proj(w_gap8.gate_up, slot_offsets=bad_so))
        assert torch.equal(call_moe(x1, w_bad, ids10, wts10), ref_miss)

    # 3. Dynamic torch.compile across M=(5, 2, 4, 8) (1 frame) + M=(3, 1) + HIP Graph.
    # Hoist Activation outside the compiled lambda so its encoded softcap stays static under
    # PyTorch 2.15 Inductor (avoids TensorifyScalarRestartAnalysis on SymFloat custom_op args).
    fixed_act = w_full.to_activation()
    assert_compile_dynamic(
        lambda inp, r_ids, r_wts: moe_ffn(
            inp, w_full.gate_up, w_full.down, r_ids, r_wts, activation=fixed_act
        ),
        frame_rows=(5, 2, 4, 8),
        extra_rows=(3, 1),
        make_inputs=lambda r: (rand_x(r, 768), randint_ids(r, 10, 12), softmax_wts(r, 10)),
        exact=True,
    )
    assert_prep_graph_replay(x1, w_full, ids10, wts10, out_lds)
