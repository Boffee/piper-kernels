"""AMD RDNA4 GPU tests for ConvRot Trellis W8A8 MoE."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch
from _trellis_fixtures import make_trellis_3d, uniform_to_variable
from _triton_inspection import record_triton_launches
from torch._dynamo.testing import CompileCounter

from piper_kernels._triton.targets import AcceleratorTarget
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


def test_gpu_rdna4_trellis_prefill_gluon_w8a8_bit_exact() -> None:
    # Cover all 6 M-tiers (avg_m=8, 24, 48, 96, 128, 192, 256, 512), non-multiple-of-128
    # out_features, all block sizes (64..256), and rates up to 6.0 bpw.
    cases: list[
        tuple[
            int,
            int,
            int,
            int,
            int,
            int,
            float,
            torch.dtype,
            ActivationKind,
            float | None,
        ]
    ] = [
        (32, 2, 8, 192, 192, 64, 4.5, torch.bfloat16, "swiglu", 6.0),
        (48, 2, 4, 256, 192, 64, 6.0, torch.float16, "gelu_tanh", None),
        (96, 2, 4, 256, 256, 128, 6.0, torch.float32, "swiglu", None),
        (192, 2, 4, 192, 192, 64, 6.0, torch.bfloat16, "swiglu", None),
        (256, 2, 4, 256, 256, 128, 4.5, torch.bfloat16, "swiglu", None),
        (384, 2, 4, 256, 256, 256, 4.5, torch.float16, "gelu_tanh", None),
        (512, 2, 4, 256, 256, 128, 4.5, torch.bfloat16, "swiglu", None),
        (1024, 2, 4, 256, 256, 256, 4.5, torch.bfloat16, "swiglu", None),
    ]
    for idx, (
        rows,
        top_k,
        num_slots,
        hidden_size,
        inter_size,
        block_size,
        bpw,
        dtype,
        act,
        bound,
    ) in enumerate(cases):
        torch.manual_seed(9800 + idx)
        w = make_trellis_moe_weights(
            num_slots,
            hidden_size,
            inter_size,
            group_size=64,
            activation_fn=act,
            dtype=dtype,
            device="cuda",
            seed=9810 + idx,
            up_block_size=block_size,
            down_block_size=block_size,
            code_bits=bpw,
            gate_bound=bound,
            up_bound=bound,
        )
        w_i8 = decode_trellis_moe_weights_to_int8(w)
        x = torch.randn((rows, hidden_size), device="cuda", dtype=dtype) * 0.25
        ids = torch.randint(0, num_slots, (rows, top_k), device="cuda", dtype=torch.int64)
        wts = (torch.rand((rows, top_k), device="cuda", dtype=dtype) + 0.1).to(dtype)

        actual, launches = record_triton_launches(
            lambda x=x, w=w, ids=ids, wts=wts: call_moe(x, w, ids, wts)
        )
        expected = call_moe(x, w_i8, ids, wts)
        gluon_launches = [name for name in launches if "moe_trellis_w8a8_gemm_amd_kernel" in name]
        assert len(gluon_launches) == 2
        assert not any("trellis_decode_slots_int8_kernel" in name for name in launches)
        assert torch.equal(actual, expected)

    # Accumulate=True, partial slot map, and all-miss caller-owned output preservation.
    torch.manual_seed(9850)
    w_acc = make_trellis_moe_weights(
        4,
        256,
        128,
        group_size=64,
        dtype=torch.bfloat16,
        device="cuda",
        seed=9851,
        up_block_size=64,
        down_block_size=64,
        code_bits=6.0,
    )
    w_acc_i8 = decode_trellis_moe_weights_to_int8(w_acc)
    x_acc = torch.randn((32, 256), device="cuda", dtype=torch.bfloat16) * 0.25
    ids_acc = torch.randint(0, 6, (32, 2), device="cuda", dtype=torch.int64)
    wts_acc = torch.rand((32, 2), device="cuda", dtype=torch.bfloat16) + 0.1
    slot_map = torch.tensor([1, -1, 0, 3, -1, 2], device="cuda", dtype=torch.int64)
    out_t = torch.full_like(x_acc, 0.5)
    out_i = out_t.clone()
    call_moe(x_acc, w_acc, ids_acc, wts_acc, expert_to_slot=slot_map, out=out_t, accumulate=True)
    call_moe(x_acc, w_acc_i8, ids_acc, wts_acc, expert_to_slot=slot_map, out=out_i, accumulate=True)
    assert torch.equal(out_t, out_i)

    all_miss = torch.full((32, 2), -1, device="cuda", dtype=torch.int64)
    out_miss = torch.full_like(x_acc, 1.25)
    call_moe(x_acc, w_acc, all_miss, wts_acc, out=out_miss, accumulate=True)
    assert torch.equal(out_miss, torch.full_like(x_acc, 1.25))

    # avg_m = 520 > 512 falls back to decoded INT8 scratch grouped GEMM while staying bit-exact.
    x_fb = torch.randn((1040, 256), device="cuda", dtype=torch.bfloat16) * 0.25
    ids_fb = torch.randint(0, 4, (1040, 2), device="cuda", dtype=torch.int64)
    wts_fb = torch.rand((1040, 2), device="cuda", dtype=torch.bfloat16) + 0.1
    actual_fb, launches_fb = record_triton_launches(lambda: call_moe(x_fb, w_acc, ids_fb, wts_fb))
    expected_fb = call_moe(x_fb, w_acc_i8, ids_fb, wts_fb)
    assert not any("moe_trellis_w8a8_gemm_amd_kernel" in name for name in launches_fb)
    assert sum("trellis_decode_slots_int8_kernel" in name for name in launches_fb) >= 2
    assert sum("moe_int8_grouped_gemm_kernel" in name for name in launches_fb) >= 2
    assert torch.equal(actual_fb, expected_fb)


def test_gpu_rdna4_trellis_decode_int8_dot4_edge_cases() -> None:
    torch.manual_seed(9860)
    # 6.0 bpw, block_size=16, prepared_input, and FP32.
    specs = [
        ("6bpw", 64, 64, 6.0, torch.bfloat16, False),
        ("down_bs16", 64, 16, 6.0, torch.float16, False),
        ("fp16_prep", None, None, 4.5, torch.float16, True),
        ("bf16_prep", None, None, 4.5, torch.bfloat16, True),
        ("fp32", 64, 64, 4.5, torch.float32, False),
    ]
    for idx, (_label, up_bs, dn_bs, bpw, dtype, use_prep) in enumerate(specs):
        w = make_trellis_moe_weights(
            4,
            256,
            128,
            group_size=64,
            activation_fn="swiglu",
            dtype=dtype,
            device="cuda",
            seed=9861 + idx,
            up_block_size=up_bs,
            down_block_size=dn_bs,
            code_bits=bpw,
        )
        w_int8 = decode_trellis_moe_weights_to_int8(w)
        for rows in (1, 4, 16):
            x = torch.randn((rows, 256), device="cuda", dtype=dtype) * 0.25
            ids = torch.randint(0, 4, (rows, 2), device="cuda", dtype=torch.int64)
            wts = (torch.rand((rows, 2), device="cuda", dtype=dtype) + 0.1).to(dtype)
            prep = prep_moe(x, w) if use_prep else None
            if prep is not None:
                assert prep.format == "convrot_int8"
                assert prep.data.dtype is torch.int8
                assert prep.scale is not None
                assert prep.scale.dtype is torch.float32
            actual, launches = record_triton_launches(
                lambda x=x, w=w, ids=ids, wts=wts, prep=prep: call_moe(
                    prep if prep is not None else x, w, ids, wts
                )
            )
            if rows == 1:
                assert any("moe_trellis_int8_dot4_gemv_amd_kernel" in name for name in launches)
                assert any(
                    "moe_trellis_int8_dot4_down_fused_amd_kernel" in name for name in launches
                )
            else:
                eff_dn_bs = 128 if dn_bs is None else dn_bs
                exp_dn = (
                    "moe_trellis_int8_dot4_gemv_amd_kernel"
                    if eff_dn_bs < 64
                    else "moe_trellis_int8_batched_amd_kernel"
                )
                assert "moe_trellis_int8_batched_amd_kernel" in launches
                assert exp_dn in launches
            expected_i8 = call_moe(x, w_int8, ids, wts)
            if dtype != torch.float32:
                assert torch.equal(actual, expected_i8)
            assert_trellis_decode_matches_oracle(actual, x, w, ids, wts)

    # bs=256 across all 4B-aligned width tiers (64..192B), H=2048 (grid_n=2064 guard),
    # and I=512 (2 blocks/row).
    w_qwen = make_trellis_moe_weights(
        4,
        2048,
        512,
        group_size=256,
        activation_fn="swiglu",
        dtype=torch.bfloat16,
        device="cuda",
        seed=9868,
        up_block_size=256,
        down_block_size=256,
        code_bits=4.5,
    )
    w_qwen_i8 = decode_trellis_moe_weights_to_int8(w_qwen)
    for rows in (1, 4):
        x = torch.randn((rows, 2048), device="cuda", dtype=torch.bfloat16) * 0.25
        ids = torch.randint(0, 4, (rows, 2), device="cuda", dtype=torch.int64)
        wts = (torch.rand((rows, 2), device="cuda", dtype=torch.bfloat16) + 0.1).to(torch.bfloat16)
        actual = call_moe(x, w_qwen, ids, wts)
        expected_i8 = call_moe(x, w_qwen_i8, ids, wts)
        assert torch.equal(actual, expected_i8)

    # Misaligned qdata (storage_offset / data_ptr % 4 != 0) is rejected by MoEFixture.
    w_base = make_trellis_moe_weights(
        2,
        256,
        128,
        group_size=64,
        dtype=torch.bfloat16,
        device="cuda",
        seed=9870,
        up_block_size=64,
        down_block_size=64,
    )
    pad = torch.empty(w_base.gate_up_qdata.numel() + 16, dtype=torch.uint8, device="cuda")
    off = 1 if pad.data_ptr() % 4 == 0 else 0
    misaligned_up = pad[off : off + w_base.gate_up_qdata.numel()].view_as(w_base.gate_up_qdata)
    misaligned_up.copy_(w_base.gate_up_qdata)
    with pytest.raises(ValueError, match="4-byte aligned"):
        MoEFixture.from_quantized(
            misaligned_up,
            w_base.gate_up_scale,
            w_base.down_qdata,
            w_base.down_scale,
            logical_dtype=torch.bfloat16,
            group_size=64,
            gate_up_block_scales=w_base.gate_up_block_scales,
            down_block_scales=w_base.down_block_scales,
            gate_up_row_offsets=w_base.gate_up_row_offsets,
            down_row_offsets=w_base.down_row_offsets,
            gate_up_slot_offsets=w_base.gate_up_slot_offsets,
            down_slot_offsets=w_base.down_slot_offsets,
            gate_up_block_size=64,
            down_block_size=64,
        )


def _make_rdna4_sparse_decode_fixture(
    seed: int,
) -> tuple[MoEFixture, MoEFixture, torch.Tensor, int, int]:
    num_slots, hidden, inter = 16, 2048, 512
    w_trellis = make_trellis_moe_weights(
        num_slots,
        hidden,
        inter,
        group_size=256,
        activation_fn="swiglu",
        dtype=torch.bfloat16,
        device="cuda",
        seed=seed,
        up_block_size=256,
        down_block_size=256,
        code_bits=4.5,
    )
    w_i8 = decode_trellis_moe_weights_to_int8(w_trellis)
    slot_map = torch.tensor(
        [i if i % 4 != 3 else -1 for i in range(num_slots)],
        device="cuda",
        dtype=torch.int64,
    )
    return w_trellis, w_i8, slot_map, num_slots, hidden


def test_gpu_rdna4_sparse_decode_unbatched_and_fused_down() -> None:
    """Verify RDNA4 sparse M=2 unbatched and multi-row fused-down decode parity and dispatch."""
    torch.manual_seed(9872)
    w_trellis, w_i8, slot_map, num_slots, hidden = _make_rdna4_sparse_decode_fixture(seed=9873)

    # 1. Trellis sparse decode: M=2/4/8 all route through multi-warp batched LDS up + short down
    #    + weighted_reduce, including H=2048 cliff dodging, all-miss -0.0 preservation, and parity.
    for rows in (2, 4, 8):
        top_k = 2
        x = torch.randn((rows, hidden), device="cuda", dtype=torch.bfloat16) * 0.25
        ids = torch.randint(0, num_slots, (rows, top_k), device="cuda", dtype=torch.int64)
        ids[0] = 3  # all-miss row under slot_map
        ids[1, 0] = 3  # partial-miss row
        ids[1, 1] = 2
        wts = (torch.rand((rows, top_k), device="cuda", dtype=torch.bfloat16) + 0.1).to(
            torch.bfloat16
        )
        out_t = torch.full((rows, hidden), -0.0, device="cuda", dtype=torch.bfloat16)
        out_i8 = out_t.clone()
        actual, launches = record_triton_launches(
            lambda x=x, ids=ids, wts=wts, out_t=out_t: call_moe(
                x, w_trellis, ids, wts, expert_to_slot=slot_map, out=out_t, accumulate=True
            )
        )
        assert actual is out_t
        assert launches == [
            "convrot_int8_rotate_quantize_rows_kernel",
            "moe_bucket_tokens_kernel",
            "moe_trellis_int8_batched_amd_kernel",
            "moe_int8_activate_quant_kernel",
            "moe_trellis_int8_batched_amd_kernel",
            "moe_m1_weighted_reduce_kernel",
        ]
        expected_i8 = call_moe(
            x, w_i8, ids, wts, expert_to_slot=slot_map, out=out_i8, accumulate=True
        )
        assert torch.signbit(actual[0]).all()
        assert torch.equal(actual, expected_i8)

    # 2. ConvRot INT8 sparse decode: M=2 (top_k=2 -> P*4=16<=16) and M=4 (top_k=1 -> P*4=16<=16)
    #    both use fused_down (and M=4 skips bucketing on gfx1201 where unbatched_max_rows=4),
    #    preserving -0.0 on all-miss rows.
    unbatched_max_rows = (
        4 if AcceleratorTarget.from_device(torch.device("cuda")).architecture == "gfx1201" else 2
    )
    for rows, top_k in ((2, 2), (4, 1)):
        expect_bucket = rows > unbatched_max_rows
        x = torch.randn((rows, hidden), device="cuda", dtype=torch.bfloat16) * 0.25
        ids = torch.randint(0, num_slots, (rows, top_k), device="cuda", dtype=torch.int64)
        ids[0] = 3  # all-miss row under slot_map
        ids[1, 0] = 4
        wts = (torch.rand((rows, top_k), device="cuda", dtype=torch.bfloat16) + 0.1).to(
            torch.bfloat16
        )
        out_buf = torch.full((rows, hidden), -0.0, device="cuda", dtype=torch.bfloat16)
        expected = reference_for_weights(
            x, w_i8, ids, wts, expert_to_slot=slot_map, out=out_buf.clone(), accumulate=True
        )
        actual, launches = record_triton_launches(
            lambda x=x, ids=ids, wts=wts, out_buf=out_buf: call_moe(
                x, w_i8, ids, wts, expert_to_slot=slot_map, out=out_buf, accumulate=True
            )
        )
        assert ("moe_bucket_tokens_kernel" in launches) is expect_bucket
        assert any("moe_int8_gemv_kernel" in name for name in launches)
        assert any("moe_int8_down_fused_kernel" in name for name in launches)
        assert "moe_m1_weighted_reduce_kernel" not in launches
        assert torch.signbit(actual[0]).all()
        assert_matches_reference(
            actual[1:], expected[1:], weight_format="convrot_int8", dtype=torch.bfloat16
        )


def test_gpu_rdna4_sparse_decode_compile_dynamic() -> None:
    """Verify ``torch.compile(fullgraph=True, dynamic=True)`` across sparse RDNA4 decode paths."""
    torch.manual_seed(9874)
    w_trellis, w_i8, slot_map, num_slots, hidden = _make_rdna4_sparse_decode_fixture(seed=9875)

    for w_cur in (w_trellis, w_i8):

        def _run_compiled(
            inp: torch.Tensor,
            r_ids: torch.Tensor,
            r_wts: torch.Tensor,
            w_cur: MoEFixture = w_cur,
        ) -> torch.Tensor:
            return call_moe(inp, w_cur, r_ids, r_wts, expert_to_slot=slot_map)

        torch._dynamo.reset()
        counter = CompileCounter()
        counted = torch.compile(_run_compiled, fullgraph=True, dynamic=True, backend=counter)
        with torch.inference_mode():
            # Start with rows=3 != top_k=2 so Dynamo does not specialize rows == top_k.
            for rows in (3, 2, 4, 8):
                x_c = torch.randn((rows, hidden), device="cuda", dtype=torch.bfloat16) * 0.25
                ids_c = torch.randint(0, num_slots, (rows, 2), device="cuda", dtype=torch.int64)
                wts_c = (torch.rand((rows, 2), device="cuda", dtype=torch.bfloat16) + 0.1).to(
                    torch.bfloat16
                )
                counted(x_c, ids_c, wts_c)
        assert counter.frame_count == 1

        torch._dynamo.reset()
        compiled = torch.compile(_run_compiled, fullgraph=True, dynamic=True)
        with torch.inference_mode():
            for rows in (3, 2, 4, 8, 1):
                x_c = torch.randn((rows, hidden), device="cuda", dtype=torch.bfloat16) * 0.25
                ids_c = torch.randint(0, num_slots, (rows, 2), device="cuda", dtype=torch.int64)
                wts_c = (torch.rand((rows, 2), device="cuda", dtype=torch.bfloat16) + 0.1).to(
                    torch.bfloat16
                )
                torch.testing.assert_close(
                    compiled(x_c, ids_c, wts_c),
                    _run_compiled(x_c, ids_c, wts_c),
                    rtol=1e-4,
                    atol=1e-4,
                )


def test_gpu_rdna4_trellis_adaptive_m_tiles_bit_exact() -> None:
    # Construct skewed per-slot counts so a single launch exercises quarter, half, and full
    # adaptive M-tile branches across all 3 tiers (32, 128, 256) and bs=64/128/256.
    cases = [
        ([4, 16, 18, 34], 256),  # avg_m=18 -> bm=32 (hits <=16 and >16, plus 32+2 tail)
        ([12, 46, 90, 148], 64),  # avg_m=74 -> bm=128 (hits <=32, <=64, >64, plus 128+20 tail)
        ([16, 48, 80, 144], 128),  # avg_m=72 -> bm=128 bs=128 (hits <=32, <=64, >64, 128+16)
        ([20, 96, 200, 564], 256),  # avg_m=220 -> bm=256 (hits <=64, <=128, >128, plus 256+256+52)
    ]
    for idx, (counts, block_size) in enumerate(cases):
        torch.manual_seed(9890 + idx)
        num_slots = len(counts)
        total_pairs = sum(counts)
        rows = total_pairs // 2
        assert total_pairs % 2 == 0
        w = make_trellis_moe_weights(
            num_slots,
            256,
            256,
            group_size=64,
            dtype=torch.bfloat16,
            device="cuda",
            seed=9895 + idx,
            up_block_size=block_size,
            down_block_size=block_size,
            code_bits=4.5,
        )
        w_i8 = decode_trellis_moe_weights_to_int8(w)
        flat_ids = torch.cat(
            [torch.full((c,), s, device="cuda", dtype=torch.int64) for s, c in enumerate(counts)]
        )
        perm = torch.randperm(total_pairs, device="cuda")
        ids = flat_ids[perm].view(rows, 2).contiguous()
        x = torch.randn((rows, 256), device="cuda", dtype=torch.bfloat16) * 0.25
        wts = (torch.rand((rows, 2), device="cuda", dtype=torch.bfloat16) + 0.1).to(torch.bfloat16)

        actual, launches = record_triton_launches(
            lambda x=x, w=w, ids=ids, wts=wts: call_moe(x, w, ids, wts)
        )
        expected = call_moe(x, w_i8, ids, wts)
        assert sum("moe_trellis_w8a8_gemm_amd_kernel" in name for name in launches) == 2
        assert torch.equal(actual, expected)
        # Also verify aligned 128-row ConvRot INT8 adaptive M-tiles against CPU reference.
        if idx == 1:
            ref = reference_for_weights(x, w_i8, ids, wts)
            assert_matches_reference(
                expected, ref, weight_format="convrot_int8", dtype=torch.bfloat16
            )


def test_gpu_rdna4_trellis_m1_fused_down_coop_shapes() -> None:
    """Verify RDNA4 cooperative 4-warp x 4-row down_fused dispatch and parity across shapes."""
    torch.manual_seed(9996)
    device = torch.device("cuda")

    # Cover cooperative shapes (bs=256, bpr in 1..3, top_k >= 4, including 2048/4096 wave-cliff
    # grids) and 1-warp exclusions (top_k < 4, bs=128, bpr=4), across variable 2..6 and <=4 bpw.
    configs: tuple[tuple[int, int, int, float, torch.dtype, tuple[int, ...], bool], ...] = (
        (256, 2048, 512, 6.0, torch.bfloat16, (4, 5, 6, 7, 8, 9, 10), True),
        (256, 4096, 512, 6.0, torch.bfloat16, (9,), True),
        (256, 256, 256, 6.0, torch.bfloat16, (5, 6, 9), True),
        (256, 512, 768, 6.0, torch.float16, (6, 9), True),
        (256, 512, 512, 4.0, torch.float32, (6, 8, 9), True),
        (256, 512, 512, 6.0, torch.bfloat16, (2, 3), False),
        (256, 512, 1024, 6.0, torch.bfloat16, (9,), False),
        (128, 512, 256, 6.0, torch.bfloat16, (6, 9), False),
    )
    for idx, (bs, hidden, inter, code_bits, dtype, top_ks, expect_coop) in enumerate(configs):
        num_slots = 12
        w = make_trellis_moe_weights(
            num_slots,
            hidden,
            inter,
            group_size=64,
            dtype=dtype,
            device=device,
            seed=9997 + idx,
            up_block_size=bs,
            down_block_size=bs,
            code_bits=code_bits,
        )
        w_i8 = decode_trellis_moe_weights_to_int8(w)
        x = torch.randn((1, hidden), device=device, dtype=dtype) * 0.25
        prep = prep_moe(x, w)
        expected_down = (
            "moe_trellis_int8_dot4_down_fused_coop_amd_kernel"
            if expect_coop
            else "moe_trellis_int8_dot4_down_fused_amd_kernel"
        )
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
            expected_up = (
                "moe_trellis_int8_dot4_up_lds_amd_kernel"
                if (bs == 256 and hidden in (1024, 2048, 3072, 4096))
                else "moe_trellis_int8_dot4_gemv_amd_kernel"
            )
            assert launches == [
                expected_up,
                "moe_int8_activate_quant_kernel",
                expected_down,
            ]
            assert_matches_reference(
                actual,
                reference_for_weights(x, w_i8, ids, wts),
                weight_format="convrot_trellis",
                dtype=dtype,
            )


def _assert_rdna4_4b_aligned_down_falls_back(
    w_q4: MoEFixture,
    w_q4_i8: MoEFixture,
    dtype: torch.dtype,
    device: torch.device,
) -> None:
    pad = torch.empty(w_q4.down_qdata.numel() + 16, dtype=torch.uint8, device=device)
    off = 4 if pad.data_ptr() % 8 == 0 else (4 - pad.data_ptr() % 8) % 8
    assert (pad.data_ptr() + off) % 8 == 4
    qdata_4b = pad[off : off + w_q4.down_qdata.numel()].view_as(w_q4.down_qdata)
    qdata_4b.copy_(w_q4.down_qdata)
    w_4b = MoEFixture.from_quantized(
        w_q4.gate_up_qdata,
        w_q4.gate_up_scale,
        qdata_4b,
        w_q4.down_scale,
        logical_dtype=dtype,
        group_size=256,
        gate_up_block_scales=w_q4.gate_up_block_scales,
        down_block_scales=w_q4.down_block_scales,
        gate_up_row_offsets=w_q4.gate_up_row_offsets,
        down_row_offsets=w_q4.down_row_offsets,
        gate_up_slot_offsets=w_q4.gate_up_slot_offsets,
        down_slot_offsets=w_q4.down_slot_offsets,
        gate_up_block_size=256,
        down_block_size=256,
    )
    x1 = torch.randn((1, 2048), device=device, dtype=dtype) * 0.25
    ids9 = torch.arange(9, device=device, dtype=torch.int64).unsqueeze(0)
    wts9 = torch.softmax(torch.randn((1, 9), device=device, dtype=torch.float32), dim=-1).to(dtype)
    actual_4b, launches_4b = record_triton_launches(lambda: call_moe(x1, w_4b, ids9, wts9))
    assert "moe_trellis_int8_dot4_down_fused_amd_kernel" in launches_4b
    assert "moe_trellis_int8_dot4_down_fused_coop_amd_kernel" not in launches_4b
    assert_matches_reference(
        actual_4b,
        reference_for_weights(x1, w_q4_i8, ids9, wts9),
        weight_format="convrot_trellis",
        dtype=dtype,
    )


def _assert_rdna4_m1_coop_slot_map_and_acc(
    x2: torch.Tensor,
    ids2: torch.Tensor,
    wts2: torch.Tensor,
    w_q4: MoEFixture,
    w_q4_i8: MoEFixture,
    slot_map: torch.Tensor,
    dtype: torch.dtype,
    device: torch.device,
) -> None:
    """Verify M=1 cooperative down_fused all-miss -0.0 preservation and partial-miss accumulate."""
    out_m1_miss = torch.full((1, 2048), -0.0, device=device, dtype=dtype)
    prep1_miss = prep_moe(x2[:1], w_q4)
    _, launches_m1_miss = record_triton_launches(
        lambda: call_moe(
            prep1_miss,
            w_q4,
            ids2[:1],
            wts2[:1],
            expert_to_slot=slot_map,
            out=out_m1_miss,
            accumulate=True,
        )
    )
    assert "moe_trellis_int8_dot4_down_fused_coop_amd_kernel" in launches_m1_miss
    assert torch.equal(
        out_m1_miss[0].view(torch.uint8),
        torch.full_like(out_m1_miss[0], -0.0).view(torch.uint8),
    )
    base1 = torch.randn((1, 2048), device=device, dtype=dtype) * 0.5
    out_m1_part = base1.clone()
    prep1_part = prep_moe(x2[1:2], w_q4)
    _, launches_m1_part = record_triton_launches(
        lambda: call_moe(
            prep1_part,
            w_q4,
            ids2[1:2],
            wts2[1:2],
            expert_to_slot=slot_map,
            out=out_m1_part,
            accumulate=True,
        )
    )
    assert "moe_trellis_int8_dot4_down_fused_coop_amd_kernel" in launches_m1_part
    ref_m1_part = base1[0].to(torch.float32) + reference_for_weights(
        x2[1:2], w_q4_i8, ids2[1:2], wts2[1:2], expert_to_slot=slot_map
    )[0].to(device=device, dtype=torch.float32)
    assert_matches_reference(
        out_m1_part[0], ref_m1_part.to(dtype), weight_format="convrot_trellis", dtype=dtype
    )


def test_gpu_rdna4_trellis_m1_fused_down_coop_edges_and_compile() -> None:
    """Verify RDNA4 down_fused M=1, M=2 batched, slot_map, accumulate, compile, and graph."""
    torch.manual_seed(10009)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    w_q4 = make_trellis_moe_weights(
        20,
        2048,
        512,
        group_size=256,
        dtype=dtype,
        device=device,
        seed=10010,
        up_block_size=256,
        down_block_size=256,
        code_bits=6.0,
    )
    w_q4_i8 = decode_trellis_moe_weights_to_int8(w_q4)
    slot_map = torch.full((32,), -1, device=device, dtype=torch.int64)
    slot_map[2:22] = torch.arange(20, device=device, dtype=torch.int64)
    compiled_fn = torch.compile(
        lambda a, i, wt: call_moe(a, w_q4, i, wt), fullgraph=True, dynamic=True
    )

    for top_k in (6, 8, 9):
        x2 = torch.randn((2, 2048), device=device, dtype=dtype) * 0.25
        prep2 = prep_moe(x2, w_q4)
        ids2 = torch.arange(top_k, device=device, dtype=torch.int64).unsqueeze(0).repeat(2, 1) + 2
        ids2[0] = 0  # all-miss row 0
        ids2[1, 0] = 0  # miss in main loop
        ids2[1, -1] = 1  # miss in cooperative tail
        wts2 = torch.softmax(
            torch.randn((2, top_k), device=device, dtype=torch.float32), dim=-1
        ).to(dtype)

        _assert_rdna4_m1_coop_slot_map_and_acc(
            x2, ids2, wts2, w_q4, w_q4_i8, slot_map, dtype, device
        )

        # M=2 batched multi-warp path preserves -0.0 on all-miss rows and accumulates accurately.
        base2 = torch.randn((2, 2048), device=device, dtype=dtype) * 0.5
        base2[0] = -0.0
        out_acc = base2.clone()
        _, launches_acc = record_triton_launches(
            lambda x2=x2, ids2=ids2, wts2=wts2, out_acc=out_acc, prep2=prep2: call_moe(
                prep2,
                w_q4,
                ids2,
                wts2,
                expert_to_slot=slot_map,
                out=out_acc,
                accumulate=True,
            )
        )
        assert launches_acc.count("moe_trellis_int8_batched_amd_kernel") == 2
        assert "moe_m1_weighted_reduce_kernel" in launches_acc
        assert torch.equal(
            out_acc[0].view(torch.uint8), torch.full_like(out_acc[0], -0.0).view(torch.uint8)
        )
        ref_row1 = base2[1].to(torch.float32) + reference_for_weights(
            x2[1:2], w_q4_i8, ids2[1:2], wts2[1:2], expert_to_slot=slot_map
        )[0].to(device=device, dtype=torch.float32)
        assert_matches_reference(
            out_acc[1], ref_row1.to(dtype), weight_format="convrot_trellis", dtype=dtype
        )

        miss_ids = torch.zeros((1, top_k), device=device, dtype=torch.int64)
        out_zero = torch.ones((1, 2048), device=device, dtype=dtype)
        call_moe(
            x2[:1],
            w_q4,
            miss_ids,
            wts2[:1],
            expert_to_slot=slot_map,
            out=out_zero,
            accumulate=False,
        )
        assert torch.all(out_zero == 0)

        ids1 = torch.arange(top_k, device=device, dtype=torch.int64).unsqueeze(0)
        ref1 = reference_for_weights(x2[:1], w_q4_i8, ids1, wts2[:1])
        assert_matches_reference(
            compiled_fn(x2[:1], ids1, wts2[:1]), ref1, weight_format="convrot_trellis", dtype=dtype
        )
        out_g = base2[1:2].clone()
        prep1 = prep_moe(x2[:1], w_q4)
        graph = torch.cuda.CUDAGraph()
        torch.cuda.synchronize()
        with torch.cuda.graph(graph):
            call_moe(prep1, w_q4, ids1, wts2[:1], out=out_g, accumulate=True)
        out_g.copy_(base2[1:2])
        graph.replay()
        torch.cuda.synchronize()
        assert_matches_reference(
            out_g,
            (base2[1:2].to(torch.float32) + ref1.to(device=device, dtype=torch.float32)).to(dtype),
            weight_format="convrot_trellis",
            dtype=dtype,
        )

    _assert_rdna4_4b_aligned_down_falls_back(w_q4, w_q4_i8, dtype, device)


def _assert_rdna4_up_swiglu_strided_and_4b(device: torch.device) -> None:
    """Verify strided expert metadata views, misses, duplicates, and 4B qdata fallback."""
    # 1. Strided [::2] metadata views + partial/all-miss + duplicate slot hits.
    w_full = make_trellis_moe_weights(
        8,
        2048,
        512,
        group_size=64,
        activation_fn="swiglu",
        up_first=True,
        dtype=torch.bfloat16,
        device=device,
        seed=12201,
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
    x = torch.randn((1, 2048), device=device, dtype=torch.bfloat16) * 0.25
    slot_map = torch.tensor([2, -1, 0, 3, -1, 1], device=device, dtype=torch.int64)
    ids = torch.tensor([[0, 1, 3, 4, 5, 0]], device=device, dtype=torch.int64)
    wts = torch.tensor([[0.25, 0.15, 0.2, 0.1, 0.15, 0.15]], device=device, dtype=torch.bfloat16)
    prep = prep_moe(x, w_strided)
    actual, launches = record_triton_launches(
        lambda: call_moe(prep, w_strided, ids, wts, expert_to_slot=slot_map)
    )
    assert launches == [
        "moe_trellis_int8_dot4_up_lds_amd_kernel",
        "moe_int8_activate_quant_kernel",
        "moe_trellis_int8_dot4_down_fused_coop_amd_kernel",
    ]
    assert_matches_reference(
        actual,
        reference_for_weights(x, w_strided_i8, ids, wts, expert_to_slot=slot_map),
        weight_format="convrot_trellis",
        dtype=torch.bfloat16,
    )

    # 2. All-miss routing produces exact zeros.
    ids_miss = torch.tensor([[1, 4, 1, 4]], device=device, dtype=torch.int64)
    wts_miss = torch.full((1, 4), 0.25, device=device, dtype=torch.bfloat16)
    assert torch.equal(
        call_moe(x, w_strided, ids_miss, wts_miss, expert_to_slot=slot_map),
        torch.zeros_like(x),
    )

    # 3. 4B-aligned (non-8B) gate_up_qdata falls back cleanly to unfused dot4 GEMV.
    pad = torch.empty(w_full.gate_up_qdata.numel() + 16, dtype=torch.uint8, device=device)
    off = 4 if pad.data_ptr() % 8 == 0 else (4 - pad.data_ptr() % 8) % 8
    assert (pad.data_ptr() + off) % 8 == 4
    qdata_4b = pad[off : off + w_full.gate_up_qdata.numel()].view_as(w_full.gate_up_qdata)
    qdata_4b.copy_(w_full.gate_up_qdata)
    w_4b = MoEFixture.from_quantized(
        qdata_4b,
        w_full.gate_up_scale,
        w_full.down_qdata,
        w_full.down_scale,
        logical_dtype=torch.bfloat16,
        group_size=64,
        activation_fn=w_full.activation_fn,
        up_first=w_full.up_first,
        gate_up_block_scales=w_full.gate_up_block_scales,
        down_block_scales=w_full.down_block_scales,
        gate_up_row_offsets=w_full.gate_up_row_offsets,
        down_row_offsets=w_full.down_row_offsets,
        gate_up_slot_offsets=w_full.gate_up_slot_offsets,
        down_slot_offsets=w_full.down_slot_offsets,
        gate_up_block_size=256,
        down_block_size=256,
        gate_bound=w_full.gate_bound,
        up_bound=w_full.up_bound,
        gate_alpha=w_full.gate_alpha,
        up_bias=w_full.up_bias,
    )
    w_full_i8 = decode_trellis_moe_weights_to_int8(w_full)
    ids4 = torch.tensor([[0, 2, 4, 6, 1, 3]], device=device, dtype=torch.int64)
    actual_4b, launches_4b = record_triton_launches(lambda: call_moe(x, w_4b, ids4, wts))
    assert "moe_trellis_int8_dot4_gemv_amd_kernel" in launches_4b
    assert "moe_trellis_int8_dot4_up_lds_amd_kernel" not in launches_4b
    actual_full, launches_full = record_triton_launches(lambda: call_moe(x, w_full, ids4, wts))
    assert "moe_trellis_int8_dot4_up_lds_amd_kernel" in launches_full
    assert torch.equal(actual_full, actual_4b)
    assert_matches_reference(
        actual_4b,
        reference_for_weights(x, w_full_i8, ids4, wts),
        weight_format="convrot_trellis",
        dtype=torch.bfloat16,
    )


def _assert_rdna4_up_swiglu_compile_and_graph(device: torch.device) -> None:
    """Verify torch.compile(fullgraph=True, dynamic=True) and HIP Graph replay on fused up_proj."""
    w_var = make_trellis_moe_weights(
        12,
        2048,
        512,
        group_size=64,
        activation_fn="swiglu",
        dtype=torch.bfloat16,
        device=device,
        seed=12199,
        up_block_size=256,
        down_block_size=256,
        code_bits=6.0,
    )
    w_var_i8 = decode_trellis_moe_weights_to_int8(w_var)
    x_v = torch.randn((1, 2048), device=device, dtype=torch.bfloat16) * 0.25
    ids_v = torch.arange(9, device=device, dtype=torch.int64).unsqueeze(0)
    wts_v = torch.full((1, 9), 1.0 / 9.0, device=device, dtype=torch.bfloat16)
    eager_v = call_moe(x_v, w_var, ids_v, wts_v)
    assert_matches_reference(
        eager_v,
        reference_for_weights(x_v, w_var_i8, ids_v, wts_v),
        weight_format="convrot_trellis",
        dtype=torch.bfloat16,
    )
    compiled_fn = torch.compile(
        lambda a, i, wt: call_moe(a, w_var, i, wt), fullgraph=True, dynamic=True
    )
    assert torch.equal(compiled_fn(x_v, ids_v, wts_v), eager_v)

    prep_v = prep_moe(x_v, w_var)
    out_v = torch.empty_like(x_v)
    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        call_moe(prep_v, w_var, ids_v, wts_v, out=out_v)
    out_v.zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_v, eager_v)


def test_gpu_rdna4_trellis_fused_up_swiglu_variable_row() -> None:
    """Verify RDNA4 fused up_proj+SwiGLU across bpr=4/8/12/16, cliff grids, M=2, compile, graph."""
    torch.manual_seed(12101)
    device = torch.device("cuda")

    # 1. Mixed variable-row 2..6 bpw across all supported bpr=(4, 8, 12, 16), cliff top_k=(6, 8, 9),
    #    M=1 and sparse M=2, bf16/fp16/fp32, up_first, and clamped/affine SwiGLU.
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
        (1, 2048, 512, 9, torch.bfloat16, False, None, None, None, None),
        (1, 2048, 512, 8, torch.bfloat16, False, None, None, None, None),
        (1, 2048, 512, 6, torch.bfloat16, True, 6.0, 7.0, 1.25, 0.5),
        (1, 2048, 512, 2, torch.bfloat16, True, 6.0, 7.0, 1.25, 0.5),
        (2, 2048, 256, 6, torch.bfloat16, False, None, None, None, None),
        (1, 1024, 256, 9, torch.float16, True, 5.0, None, None, None),
        (1, 3072, 512, 8, torch.float16, False, None, 6.0, 0.85, -0.25),
        (1, 4096, 512, 6, torch.float32, True, 4.0, 5.0, 1.1, 0.2),
    )
    for idx, (rows, hidden, inter, top_k, dtype, up_first, gb, ub, ga, ubi) in enumerate(cases):
        num_slots = max(16, rows * top_k + 4)
        w = make_trellis_moe_weights(
            num_slots,
            hidden,
            inter,
            group_size=64,
            activation_fn="swiglu",
            up_first=up_first,
            dtype=dtype,
            device=device,
            seed=12110 + idx,
            up_block_size=256,
            down_block_size=256,
            code_bits=4.0 if idx == 5 else 6.0,
            gate_bound=gb,
            up_bound=ub,
            gate_alpha=ga,
            up_bias=ubi,
        )
        w_i8 = decode_trellis_moe_weights_to_int8(w)
        x = torch.randn((rows, hidden), device=device, dtype=dtype) * 0.25
        prep = prep_moe(x, w)
        ids = torch.arange(rows * top_k, device=device, dtype=torch.int64).view(rows, top_k)
        wts = torch.softmax(
            torch.randn((rows, top_k), device=device, dtype=torch.float32), dim=-1
        ).to(dtype)

        actual, launches = record_triton_launches(
            lambda x=x, w=w, ids=ids, wts=wts, prep=prep: call_moe(prep, w, ids, wts)
        )
        if rows == 1:
            expected_down = (
                "moe_trellis_int8_dot4_down_fused_coop_amd_kernel"
                if top_k >= 4
                else "moe_trellis_int8_dot4_down_fused_amd_kernel"
            )
            assert launches == [
                "moe_trellis_int8_dot4_up_lds_amd_kernel",
                "moe_int8_activate_quant_kernel",
                expected_down,
            ]
        else:
            assert launches == [
                "moe_bucket_tokens_kernel",
                "moe_trellis_int8_batched_amd_kernel",
                "moe_int8_activate_quant_kernel",
                "moe_trellis_int8_batched_amd_kernel",
                "moe_m1_weighted_reduce_kernel",
            ]
        expected_i8 = call_moe(x, w_i8, ids, wts)
        if top_k < 4 and dtype in (torch.bfloat16, torch.float16):
            assert torch.equal(actual, expected_i8), f"bit-exact mismatch on RDNA4 case {idx}"
        elif dtype in (torch.bfloat16, torch.float16):
            # Cooperative 4-warp down_fused tree-reduces k>=4 experts vs serial int8 (<=1 ULP).
            torch.testing.assert_close(actual.float(), expected_i8.float(), atol=1e-5, rtol=1e-2)
        else:
            torch.testing.assert_close(actual, expected_i8, atol=1e-6, rtol=1e-6)
        assert_matches_reference(
            actual,
            reference_for_weights(x, w_i8, ids, wts),
            weight_format="convrot_trellis",
            dtype=dtype,
        )

    # 2. gelu_tanh routes through 4-warp LDS up_proj (bf16 intermediate) and remains accurate.
    w_gelu = make_trellis_moe_weights(
        10,
        2048,
        512,
        group_size=64,
        activation_fn="gelu_tanh",
        dtype=torch.bfloat16,
        device=device,
        seed=12150,
        up_block_size=256,
        down_block_size=256,
        code_bits=6.0,
    )
    w_gelu_i8 = decode_trellis_moe_weights_to_int8(w_gelu)
    x_g = torch.randn((1, 2048), device=device, dtype=torch.bfloat16) * 0.25
    ids_g = torch.tensor([[0, 2, 5, 7, 8, 9]], device=device, dtype=torch.int64)
    wts_g = torch.full((1, 6), 1.0 / 6.0, device=device, dtype=torch.bfloat16)
    prep_g = prep_moe(x_g, w_gelu)
    actual_g, launches_g = record_triton_launches(lambda: call_moe(prep_g, w_gelu, ids_g, wts_g))
    assert launches_g == [
        "moe_trellis_int8_dot4_up_lds_amd_kernel",
        "moe_int8_activate_quant_kernel",
        "moe_trellis_int8_dot4_down_fused_coop_amd_kernel",
    ]
    assert_matches_reference(
        actual_g,
        reference_for_weights(x_g, w_gelu_i8, ids_g, wts_g),
        weight_format="convrot_trellis",
        dtype=torch.bfloat16,
    )

    # 3. Asymmetric block sizes (up bs=256, down bs=64) with non-pow2 inter_size=320 exercises
    #    wave32 activate_quant tail masking (320 < block_k=512) and matches INT8 bit-exact.
    w_asym = make_trellis_moe_weights(
        8,
        1024,
        320,
        group_size=64,
        activation_fn="swiglu",
        dtype=torch.bfloat16,
        device=device,
        seed=12188,
        up_block_size=256,
        down_block_size=64,
        code_bits=6.0,
    )
    w_asym_i8 = decode_trellis_moe_weights_to_int8(w_asym)
    x_a = torch.randn((1, 1024), device=device, dtype=torch.bfloat16) * 0.25
    ids_a = torch.tensor([[0, 2, 5, 7]], device=device, dtype=torch.int64)
    wts_a = torch.full((1, 4), 0.25, device=device, dtype=torch.bfloat16)
    prep_a = prep_moe(x_a, w_asym)
    actual_a, launches_a = record_triton_launches(lambda: call_moe(prep_a, w_asym, ids_a, wts_a))
    assert launches_a == [
        "moe_trellis_int8_dot4_up_lds_amd_kernel",
        "moe_int8_activate_quant_kernel",
        "moe_trellis_int8_dot4_down_fused_amd_kernel",
    ]
    assert torch.equal(actual_a, call_moe(x_a, w_asym_i8, ids_a, wts_a))

    # 4. Strided views, misses, 4B qdata fallback, torch.compile, and HIP Graph.
    _assert_rdna4_up_swiglu_strided_and_4b(device)
    _assert_rdna4_up_swiglu_compile_and_graph(device)


def _assert_rdna4_batched_edges_compile_and_graph(device: torch.device) -> None:
    """Verify strided block_scales, 4B qdata fallback, dynamic compile, and HIP Graph on M=2..8."""
    w_full = make_trellis_moe_weights(
        16,
        2048,
        512,
        group_size=64,
        activation_fn="swiglu",
        dtype=torch.bfloat16,
        device=device,
        seed=12399,
        up_block_size=256,
        down_block_size=256,
        code_bits=6.0,
    )
    w_full_i8 = decode_trellis_moe_weights_to_int8(w_full)

    # Non-contiguous strided block_scales on both up_proj (lds) and down_proj (short).
    up_bs_pad = torch.empty(
        (w_full.gate_up_block_scales.shape[0], w_full.gate_up_block_scales.shape[1], 10),
        dtype=torch.uint8,
        device=device,
    )
    up_bs_pad[:, :, :8].copy_(w_full.gate_up_block_scales)
    dn_bs_pad = torch.empty(
        (w_full.down_block_scales.shape[0], w_full.down_block_scales.shape[1], 5),
        dtype=torch.uint8,
        device=device,
    )
    dn_bs_pad[:, :, :2].copy_(w_full.down_block_scales)
    w_strided = MoEFixture.from_quantized(
        w_full.gate_up_qdata,
        w_full.gate_up_scale,
        w_full.down_qdata,
        w_full.down_scale,
        logical_dtype=torch.bfloat16,
        group_size=64,
        gate_up_block_scales=up_bs_pad[:, :, :8],
        down_block_scales=dn_bs_pad[:, :, :2],
        gate_up_row_offsets=w_full.gate_up_row_offsets,
        down_row_offsets=w_full.down_row_offsets,
        gate_up_slot_offsets=w_full.gate_up_slot_offsets,
        down_slot_offsets=w_full.down_slot_offsets,
        gate_up_block_size=256,
        down_block_size=256,
    )
    x4 = torch.randn((4, 2048), device=device, dtype=torch.bfloat16) * 0.25
    ids4 = torch.randint(0, 16, (4, 6), device=device, dtype=torch.int64)
    wts4 = torch.softmax(torch.randn((4, 6), device=device, dtype=torch.float32), dim=-1).to(
        torch.bfloat16
    )
    eager4 = call_moe(x4, w_full, ids4, wts4)
    strided4, launches_strided = record_triton_launches(lambda: call_moe(x4, w_strided, ids4, wts4))
    assert launches_strided.count("moe_trellis_int8_batched_amd_kernel") == 2
    assert torch.equal(strided4, eager4)

    # 4B-aligned (non-8B) qdata cleanly falls back to 1w dot4_gemv on batched M=4.
    pad_u = torch.empty(w_full.gate_up_qdata.numel() + 16, dtype=torch.uint8, device=device)
    off_u = 4 if pad_u.data_ptr() % 8 == 0 else (4 - pad_u.data_ptr() % 8) % 8
    qdata_up_4b = pad_u[off_u : off_u + w_full.gate_up_qdata.numel()].view_as(w_full.gate_up_qdata)
    qdata_up_4b.copy_(w_full.gate_up_qdata)
    pad_d = torch.empty(w_full.down_qdata.numel() + 16, dtype=torch.uint8, device=device)
    off_d = 4 if pad_d.data_ptr() % 8 == 0 else (4 - pad_d.data_ptr() % 8) % 8
    qdata_dn_4b = pad_d[off_d : off_d + w_full.down_qdata.numel()].view_as(w_full.down_qdata)
    qdata_dn_4b.copy_(w_full.down_qdata)
    w_4b = MoEFixture.from_quantized(
        qdata_up_4b,
        w_full.gate_up_scale,
        qdata_dn_4b,
        w_full.down_scale,
        logical_dtype=torch.bfloat16,
        group_size=64,
        gate_up_block_scales=w_full.gate_up_block_scales,
        down_block_scales=w_full.down_block_scales,
        gate_up_row_offsets=w_full.gate_up_row_offsets,
        down_row_offsets=w_full.down_row_offsets,
        gate_up_slot_offsets=w_full.gate_up_slot_offsets,
        down_slot_offsets=w_full.down_slot_offsets,
        gate_up_block_size=256,
        down_block_size=256,
    )
    # 4B-aligned (non-8B) qdata cleanly falls back to 1w dot4_gemv on M=4 (bm=4) and M=6 (bm=8),
    # and HIP Graph capture & replay matches eager on both tiles.
    x6 = torch.randn((6, 2048), device=device, dtype=torch.bfloat16) * 0.25
    ids6 = torch.randint(0, 16, (6, 6), device=device, dtype=torch.int64)
    ids6[:, 0] = 0
    wts6 = torch.softmax(torch.randn((6, 6), device=device, dtype=torch.float32), dim=-1).to(
        torch.bfloat16
    )
    for xm, idm, wtm, eager_m in (
        (x4, ids4, wts4, eager4),
        (x6, ids6, wts6, call_moe(x6, w_full, ids6, wts6)),
    ):
        out_4b, launches_4b = record_triton_launches(
            lambda xm=xm, idm=idm, wtm=wtm: call_moe(xm, w_4b, idm, wtm)
        )
        assert launches_4b.count("moe_trellis_int8_dot4_gemv_amd_kernel") == 2
        assert torch.equal(out_4b, eager_m)
        prepm = prep_moe(xm, w_full)
        out_g = torch.empty_like(xm)
        graph = torch.cuda.CUDAGraph()
        torch.cuda.synchronize()
        with torch.cuda.graph(graph):
            call_moe(prepm, w_full, idm, wtm, out=out_g)
        out_g.zero_()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out_g, eager_m)

    # torch.compile(fullgraph=True, dynamic=True) across changing M in (1, 2, 4, 6, 8).
    compiled_fn = torch.compile(
        lambda a, i, wt: call_moe(a, w_full, i, wt), fullgraph=True, dynamic=True
    )
    for m_dyn in (1, 2, 4, 6, 8):
        xm = torch.randn((m_dyn, 2048), device=device, dtype=torch.bfloat16) * 0.25
        idm = torch.randint(0, 16, (m_dyn, 6), device=device, dtype=torch.int64)
        wtm = torch.softmax(torch.randn((m_dyn, 6), device=device, dtype=torch.float32), dim=-1).to(
            torch.bfloat16
        )
        eager_m = call_moe(xm, w_full, idm, wtm)
        assert torch.equal(compiled_fn(xm, idm, wtm), eager_m)
        assert_matches_reference(
            eager_m,
            reference_for_weights(xm, w_full_i8, idm, wtm),
            weight_format="convrot_trellis",
            dtype=torch.bfloat16,
        )


def test_gpu_rdna4_trellis_batched_multiwarp_parity_and_edges() -> None:
    """Verify RDNA4 batched multi-warp parity, active_m=1..8 tiles, edges, compile, & HIP Graph."""
    torch.manual_seed(12301)
    device = torch.device("cuda")

    # Realistic MTP/overlapping + shared-expert routing hitting active_m=1..8 and multi-tile
    # experts across bpr=1..3 (short), bpr=4..16 (lds, incl. non-div-4 bpr=5/6/10 & 2-half 16KB),
    # bs=64/128/bpr=20 (general), and non-pow2 intermediate shapes.
    shape_cases = (
        (2, 2048, 256, 256, torch.bfloat16),
        (3, 2048, 512, 256, torch.bfloat16),
        (5, 2048, 256, 256, torch.bfloat16),
        (6, 1024, 768, 256, torch.float16),
        (8, 1024, 768, 256, torch.bfloat16),
        (8, 2048, 512, 256, torch.bfloat16),
        (12, 2048, 512, 256, torch.bfloat16),
        (4, 3072, 1024, 256, torch.bfloat16),
        (7, 3072, 1024, 256, torch.bfloat16),
        (4, 4096, 512, 256, torch.float32),
        (8, 4096, 512, 256, torch.float32),
        (4, 512, 320, 256, torch.bfloat16),
        (4, 1280, 512, 256, torch.bfloat16),
        (8, 1280, 512, 256, torch.bfloat16),
        (4, 1536, 512, 256, torch.bfloat16),
        (8, 1536, 512, 256, torch.float16),
        (8, 2560, 512, 256, torch.bfloat16),
        (4, 5120, 512, 256, torch.bfloat16),
        (4, 512, 256, 128, torch.bfloat16),
        (6, 512, 256, 128, torch.bfloat16),
        (3, 512, 256, 64, torch.float16),
        (7, 512, 256, 64, torch.float16),
    )
    for idx, (rows, hidden, inter, bs, dtype) in enumerate(shape_cases):
        down_bs = bs if inter % bs == 0 else 64
        num_slots = 16
        top_k = 5
        w = make_trellis_moe_weights(
            num_slots,
            hidden,
            inter,
            group_size=64,
            activation_fn="swiglu",
            dtype=dtype,
            device=device,
            seed=12310 + idx,
            up_block_size=bs,
            down_block_size=down_bs,
            code_bits=6.0,
        )
        w_i8 = decode_trellis_moe_weights_to_int8(w)
        x = torch.randn((rows, hidden), device=device, dtype=dtype) * 0.25
        # Craft routing so slot 0 is shared by all rows (active_m=5..8 and multi-tile for rows>8),
        # slot 1 gets min(5, rows) hits, slot 2 gets min(3, rows), slot 3 gets min(2, rows),
        # and remaining entries hit distinct 1-row slots.
        ids = torch.zeros((rows, top_k), device=device, dtype=torch.int64)
        for r in range(rows):
            ids[r, 0] = 0
            ids[r, 1] = 1 if r < 5 else (6 + r) % num_slots
            ids[r, 2] = 2 if r < 3 else (9 + r) % num_slots
            ids[r, 3] = 3 if r < 2 else (12 + r) % num_slots
            ids[r, 4] = (4 + r) % num_slots
        wts = torch.softmax(
            torch.randn((rows, top_k), device=device, dtype=torch.float32), dim=-1
        ).to(dtype)

        actual, launches = record_triton_launches(
            lambda x=x, w=w, ids=ids, wts=wts: call_moe(x, w, ids, wts)
        )
        assert launches == [
            "convrot_int8_rotate_quantize_rows_kernel",
            "moe_bucket_tokens_kernel",
            "moe_trellis_int8_batched_amd_kernel",
            "moe_int8_activate_quant_kernel",
            "moe_trellis_int8_batched_amd_kernel",
            "moe_m1_weighted_reduce_kernel",
        ], f"case {idx} (M={rows}, H={hidden}, I={inter}, bs={bs}): {launches}"
        expected_i8 = call_moe(x, w_i8, ids, wts)
        if dtype in (torch.bfloat16, torch.float16):
            assert torch.equal(actual, expected_i8), f"bit-exact mismatch on case {idx}"
        else:
            torch.testing.assert_close(actual, expected_i8, atol=1e-6, rtol=1e-6)
        assert_matches_reference(
            actual,
            reference_for_weights(x, w_i8, ids, wts),
            weight_format="convrot_trellis",
            dtype=dtype,
        )

    _assert_rdna4_batched_edges_compile_and_graph(device)


def _repack_moe_fixture_with_gap(
    w_base: MoEFixture,
    *,
    gap_bytes: int,
    block_size: int,
    dtype: torch.dtype,
) -> tuple[MoEFixture, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Repack both MoE Trellis projections with ``gap_bytes`` padding between slots."""
    assert w_base.gate_up_slot_offsets is not None
    assert w_base.down_slot_offsets is not None
    assert w_base.gate_up_row_offsets is not None
    assert w_base.down_row_offsets is not None
    assert w_base.gate_up_block_scales is not None
    assert w_base.down_block_scales is not None
    assert w_base.gate_up_scale is not None
    assert w_base.down_scale is not None
    up_q, up_off = repack_trellis_with_gap(
        w_base.gate_up_qdata,
        w_base.gate_up_row_offsets,
        w_base.gate_up_slot_offsets,
        w_base.gate_up_block_scales.shape[2],
        gap_bytes=gap_bytes,
    )
    dn_q, dn_off = repack_trellis_with_gap(
        w_base.down_qdata,
        w_base.down_row_offsets,
        w_base.down_slot_offsets,
        w_base.down_block_scales.shape[2],
        gap_bytes=gap_bytes,
    )
    repacked = replace(
        w_base,
        gate_up=ConvRotTrellisTensor.from_quantized(
            up_q,
            w_base.gate_up_block_scales,
            w_base.gate_up_scale,
            w_base.gate_up_row_offsets,
            block_size=block_size,
            group_size=64,
            logical_dtype=dtype,
            slot_offsets=up_off,
        ),
        down=ConvRotTrellisTensor.from_quantized(
            dn_q,
            w_base.down_block_scales,
            w_base.down_scale,
            w_base.down_row_offsets,
            block_size=block_size,
            group_size=64,
            logical_dtype=dtype,
            slot_offsets=dn_off,
        ),
    )
    return repacked, up_q, up_off, dn_q, dn_off


def _assert_rdna4_bs256_invalid_slot_offsets_zeroed(
    w_gap8: MoEFixture,
    up_q8: torch.Tensor,
    up_off8: torch.Tensor,
    dn_q8: torch.Tensor,
    dn_off8: torch.Tensor,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> None:
    """Verify invalid live GPU bs=256 slot_offsets zero the bad slot across all AMD kernels."""
    assert w_gap8.gate_up_block_scales is not None
    assert w_gap8.down_block_scales is not None
    assert w_gap8.gate_up_scale is not None
    assert w_gap8.down_scale is not None
    assert w_gap8.gate_up_row_offsets is not None
    assert w_gap8.down_row_offsets is not None

    def _with_offsets(
        up_q: torch.Tensor, up_so: torch.Tensor, dn_q: torch.Tensor, dn_so: torch.Tensor
    ) -> MoEFixture:
        return replace(
            w_gap8,
            gate_up=ConvRotTrellisTensor.from_quantized(
                up_q,
                w_gap8.gate_up_block_scales,
                w_gap8.gate_up_scale,
                w_gap8.gate_up_row_offsets,
                block_size=256,
                group_size=64,
                logical_dtype=dtype,
                slot_offsets=up_so,
            ),
            down=ConvRotTrellisTensor.from_quantized(
                dn_q,
                w_gap8.down_block_scales,
                w_gap8.down_scale,
                w_gap8.down_row_offsets,
                block_size=256,
                group_size=64,
                logical_dtype=dtype,
                slot_offsets=dn_so,
            ),
        )

    slot_map_miss = torch.arange(8, device=device, dtype=torch.int64)
    slot_map_miss[1] = -1
    w_4b_fb = _with_offsets(
        shift_qdata_by_4b(up_q8), up_off8.clone(), shift_qdata_by_4b(dn_q8), dn_off8.clone()
    )
    assert w_4b_fb.gate_up_slot_offsets is not None
    assert w_4b_fb.down_slot_offsets is not None

    x1 = torch.randn((1, 1024), device=device, dtype=dtype) * 0.25
    x4 = torch.randn((4, 1024), device=device, dtype=dtype) * 0.25
    ids_m1_k6 = torch.tensor([[0, 2, 3, 4, 5, 1]], device=device, dtype=torch.int64)
    ids_m1_k5 = torch.tensor([[0, 2, 3, 4, 1]], device=device, dtype=torch.int64)
    ids_m1_k4 = torch.tensor([[0, 1, 2, 3]], device=device, dtype=torch.int64)
    ids_m1_k2 = torch.tensor([[0, 1]], device=device, dtype=torch.int64)
    ids_m4_k2 = torch.tensor([[0, 1], [2, 1], [1, 3], [0, 2]], device=device, dtype=torch.int64)
    wts_k6 = torch.full((1, 6), 1.0 / 6.0, device=device, dtype=dtype)
    wts_k5 = torch.full((1, 5), 0.2, device=device, dtype=dtype)
    wts_k4 = torch.full((1, 4), 0.25, device=device, dtype=dtype)
    wts_k2 = torch.full((1, 2), 0.5, device=device, dtype=dtype)
    wts_m4 = torch.full((4, 2), 0.5, device=device, dtype=dtype)

    ref_m1_k6 = call_moe(x1, w_gap8, ids_m1_k6, wts_k6, expert_to_slot=slot_map_miss)
    ref_m1_k5 = call_moe(x1, w_gap8, ids_m1_k5, wts_k5, expert_to_slot=slot_map_miss)
    ref_m1_k4 = call_moe(x1, w_gap8, ids_m1_k4, wts_k4, expert_to_slot=slot_map_miss)
    ref_m1_k2 = call_moe(x1, w_gap8, ids_m1_k2, wts_k2, expert_to_slot=slot_map_miss)
    ref_m4 = call_moe(x4, w_gap8, ids_m4_k2, wts_m4, expert_to_slot=slot_map_miss)

    for mutate_down in (False, True):
        target_numel = dn_q8.numel() if mutate_down else up_q8.numel()
        bad_vals = (
            ("misaligned_4b", 4),
            ("oob_tail", target_numel - 4),
            ("oob_far", target_numel + 64),
            ("negative", -8),
        )
        for bad_kind, bad_val in bad_vals:
            up_so = up_off8.clone()
            dn_so = dn_off8.clone()
            (dn_so if mutate_down else up_so)[1] = bad_val
            w_bad = _with_offsets(up_q8, up_so, dn_q8, dn_so)
            assert torch.equal(call_moe(x1, w_bad, ids_m1_k6, wts_k6), ref_m1_k6)
            assert torch.equal(call_moe(x1, w_bad, ids_m1_k5, wts_k5), ref_m1_k5)
            assert torch.equal(call_moe(x1, w_bad, ids_m1_k4, wts_k4), ref_m1_k4)
            assert torch.equal(call_moe(x1, w_bad, ids_m1_k2, wts_k2), ref_m1_k2)
            assert torch.equal(call_moe(x4, w_bad, ids_m4_k2, wts_m4), ref_m4)

            if bad_kind in ("misaligned_4b", "oob_tail"):
                w_4b_fb.gate_up_slot_offsets.copy_(up_so)
                w_4b_fb.down_slot_offsets.copy_(dn_so)
                out_fb, launches_fb = record_triton_launches(
                    lambda: call_moe(x4, w_4b_fb, ids_m4_k2, wts_m4)
                )
                assert launches_fb.count("moe_trellis_int8_dot4_gemv_amd_kernel") == 2
                assert torch.equal(out_fb, ref_m4)


def test_gpu_rdna4_trellis_slot_offsets_align_and_bounds_guards() -> None:
    """Verify RDNA4 Trellis MoE 8B/4B slot_offsets alignment and buffer-length bounds guards."""
    torch.manual_seed(12401)
    device = torch.device("cuda")
    dtype = torch.bfloat16

    # 1. 8B-aligned (non-16B) slot_offsets work bit-exact on bs=256 M=1 and M=4.
    w_base = make_trellis_moe_weights(
        8,
        1024,
        512,
        group_size=64,
        activation_fn="swiglu",
        dtype=dtype,
        device=device,
        seed=12402,
        up_block_size=256,
        down_block_size=256,
        code_bits=6.0,
    )
    w_gap8, up_q8, up_off8, dn_q8, dn_off8 = _repack_moe_fixture_with_gap(
        w_base, gap_bytes=8, block_size=256, dtype=dtype
    )
    assert int(up_off8[1].item()) % 16 == 8
    assert int(dn_off8[1].item()) % 16 == 8
    w_gap8_i8 = decode_trellis_moe_weights_to_int8(w_gap8)
    valid_cases = (
        (
            1,
            5,
            (
                "moe_trellis_int8_dot4_up_lds_amd_kernel",
                "moe_trellis_int8_dot4_down_fused_coop_amd_kernel",
            ),
        ),
        (
            1,
            2,
            (
                "moe_trellis_int8_dot4_up_lds_amd_kernel",
                "moe_trellis_int8_dot4_down_fused_amd_kernel",
            ),
        ),
        (4, 4, ("moe_trellis_int8_batched_amd_kernel",)),
    )
    for rows, top_k, exp_kernels in valid_cases:
        x = torch.randn((rows, 1024), device=device, dtype=dtype) * 0.25
        ids = torch.arange(rows * top_k, device=device, dtype=torch.int64).view(rows, top_k) % 8
        wts = torch.softmax(torch.randn((rows, top_k), device=device), dim=-1).to(dtype)
        actual, launches = record_triton_launches(
            lambda x=x, ids=ids, wts=wts: call_moe(x, w_gap8, ids, wts)
        )
        for kname in exp_kernels:
            assert kname in launches
        expected_i8 = call_moe(x, w_gap8_i8, ids, wts)
        if top_k < 4 or rows > 1:
            assert torch.equal(actual, expected_i8)
        else:
            assert_matches_reference(
                actual,
                reference_for_weights(x, w_gap8_i8, ids, wts),
                weight_format="convrot_trellis",
                dtype=dtype,
            )

    # 2. Live-mutated invalid bs=256 slot_offsets safely zero the bad slot across all AMD kernels.
    _assert_rdna4_bs256_invalid_slot_offsets_zeroed(
        w_gap8, up_q8, up_off8, dn_q8, dn_off8, dtype=dtype, device=device
    )

    # 3. bs=128 keeps 4B slot_offsets valid (gap=4) while guarding OOB / non-4B offsets.
    w_128 = make_trellis_moe_weights(
        6,
        512,
        256,
        group_size=64,
        activation_fn="swiglu",
        dtype=dtype,
        device=device,
        seed=12403,
        up_block_size=128,
        down_block_size=128,
        code_bits=4.0,
    )
    w_128_g4, _, up_off4, dn_q4, dn_off4 = _repack_moe_fixture_with_gap(
        w_128, gap_bytes=4, block_size=128, dtype=dtype
    )
    assert int(up_off4[1].item()) % 8 == 4
    assert int(dn_off4[1].item()) % 8 == 4
    w_128_i8 = decode_trellis_moe_weights_to_int8(w_128_g4)
    x_128 = torch.randn((4, 512), device=device, dtype=dtype) * 0.25
    ids_128 = torch.tensor([[0, 1], [1, 2], [2, 3], [0, 3]], device=device, dtype=torch.int64)
    wts_128 = torch.full((4, 2), 0.5, device=device, dtype=dtype)
    actual_128, launches_128 = record_triton_launches(
        lambda: call_moe(x_128, w_128_g4, ids_128, wts_128)
    )
    assert launches_128.count("moe_trellis_int8_batched_amd_kernel") == 2
    assert torch.equal(actual_128, call_moe(x_128, w_128_i8, ids_128, wts_128))

    slot_map_128 = torch.arange(6, device=device, dtype=torch.int64)
    slot_map_128[1] = -1
    ref_128_miss = call_moe(x_128, w_128_g4, ids_128, wts_128, expert_to_slot=slot_map_128)
    assert w_128_g4.down_slot_offsets is not None
    for bad_val in (2, dn_q4.numel(), -4):
        w_128_g4.down_slot_offsets[1] = bad_val
        assert torch.equal(call_moe(x_128, w_128_g4, ids_128, wts_128), ref_128_miss)
    torch.cuda.synchronize()


def _assert_rdna4_m1_up_lds_uniform_and_guards(
    w_full: MoEFixture,
    x1: torch.Tensor,
    ids10: torch.Tensor,
    wts10: torch.Tensor,
    out_lds: torch.Tensor,
    device: torch.device,
) -> None:
    """Verify bpr=3 m1_up_lds uniform 3-D parity, 4B fallback, and invalid slot_offsets guards."""
    dtype = torch.bfloat16

    # 1. Native 3-D uniform (row_offsets=None) matches variable-row bit-exact on bpr=3 relu2+sc.
    gen = torch.Generator(device="cpu").manual_seed(12591)
    gu_u = make_trellis_3d(
        10,
        512,
        768,
        block_size=256,
        group_size=64,
        dtype=dtype,
        device=device,
        bytes_per_block=128,
        generator=gen,
        uniform_3d=True,
    )
    dn_u = make_trellis_3d(
        10,
        768,
        512,
        block_size=256,
        group_size=64,
        dtype=dtype,
        device=device,
        bytes_per_block=128,
        generator=gen,
        uniform_3d=True,
    )
    w_unif = MoEFixture(gate_up=gu_u, down=dn_u, activation_fn="relu2", input_softcap=16.0)
    w_var = MoEFixture(
        gate_up=uniform_to_variable(gu_u),
        down=uniform_to_variable(dn_u),
        activation_fn="relu2",
        input_softcap=16.0,
    )
    out_u, launches_u = record_triton_launches(lambda: call_moe(x1, w_unif, ids10, wts10))
    assert "moe_trellis_int8_dot4_up_lds_amd_kernel" in launches_u
    assert torch.equal(out_u, call_moe(x1, w_var, ids10, wts10))

    # 2. 4B-aligned (non-8B) gate_up_qdata falls back cleanly to 1w dot4_gemv matching up_lds.
    assert w_full.gate_up_block_scales is not None
    assert w_full.gate_up_scale is not None
    assert w_full.gate_up_row_offsets is not None
    assert w_full.gate_up_slot_offsets is not None
    w_4b = replace(
        w_full,
        gate_up=ConvRotTrellisTensor.from_quantized(
            shift_qdata_by_4b(w_full.gate_up_qdata),
            w_full.gate_up_block_scales,
            w_full.gate_up_scale,
            w_full.gate_up_row_offsets,
            block_size=256,
            group_size=64,
            logical_dtype=dtype,
            slot_offsets=w_full.gate_up_slot_offsets,
        ),
    )
    out_4b, launches_4b = record_triton_launches(lambda: call_moe(x1, w_4b, ids10, wts10))
    assert "moe_trellis_int8_dot4_gemv_amd_kernel" in launches_4b
    assert "moe_trellis_int8_dot4_up_lds_amd_kernel" not in launches_4b
    assert torch.equal(out_lds, out_4b)

    # 3. Invalid live GPU slot_offsets safely zero the bad slot in up_lds.
    w_gap8, up_q8, up_off8, _, _ = _repack_moe_fixture_with_gap(
        w_full, gap_bytes=8, block_size=256, dtype=dtype
    )
    assert w_gap8.gate_up_block_scales is not None
    assert w_gap8.gate_up_scale is not None
    assert w_gap8.gate_up_row_offsets is not None
    slot_map_miss = torch.arange(12, device=device, dtype=torch.int64)
    slot_map_miss[1] = -1
    ref_miss = call_moe(x1, w_gap8, ids10, wts10, expert_to_slot=slot_map_miss)
    for bad_val in (4, up_q8.numel() - 4, up_q8.numel() + 64, -8):
        bad_so = up_off8.clone()
        bad_so[1] = bad_val
        w_bad = replace(
            w_gap8,
            gate_up=ConvRotTrellisTensor.from_quantized(
                up_q8,
                w_gap8.gate_up_block_scales,
                w_gap8.gate_up_scale,
                w_gap8.gate_up_row_offsets,
                block_size=256,
                group_size=64,
                logical_dtype=dtype,
                slot_offsets=bad_so,
            ),
        )
        assert torch.equal(call_moe(x1, w_bad, ids10, wts10), ref_miss)


def _assert_rdna4_m1_up_lds_edges_compile_and_graph(device: torch.device) -> None:
    """Verify bpr=3 m1_up_lds uniform/guard edges, dynamic torch.compile, and HIP Graph."""
    dtype = torch.bfloat16
    w_full = make_trellis_moe_weights(
        12,
        768,
        512,
        group_size=64,
        activation_fn="relu2",
        input_softcap=16.0,
        dtype=dtype,
        device=device,
        seed=12590,
        up_block_size=256,
        down_block_size=256,
        code_bits=6.0,
    )
    w_full_i8 = decode_trellis_moe_weights_to_int8(w_full)
    x1 = torch.randn((1, 768), device=device, dtype=dtype) * 0.25
    ids10 = torch.arange(10, device=device, dtype=torch.int64).unsqueeze(0)
    wts10 = torch.softmax(torch.randn((1, 10), device=device, dtype=torch.float32), dim=-1).to(
        dtype
    )
    out_lds, launches_lds = record_triton_launches(lambda: call_moe(x1, w_full, ids10, wts10))
    assert "moe_trellis_int8_dot4_up_lds_amd_kernel" in launches_lds
    assert_matches_reference(
        out_lds,
        reference_for_weights(x1, w_full_i8, ids10, wts10),
        weight_format="convrot_trellis",
        dtype=dtype,
    )
    _assert_rdna4_m1_up_lds_uniform_and_guards(w_full, x1, ids10, wts10, out_lds, device)

    # torch.compile(fullgraph=True, dynamic=True) across M=(5, 2, 4, 8) (1 frame) + M=1 + Graph.
    def _run(inp: torch.Tensor, r_ids: torch.Tensor, r_wts: torch.Tensor) -> torch.Tensor:
        return call_moe(inp, w_full, r_ids, r_wts)

    torch._dynamo.reset()
    counter = CompileCounter()
    counted = torch.compile(_run, fullgraph=True, dynamic=True, backend=counter)
    with torch.inference_mode():
        # Start with rows=5 (distinct from bpr=3, top_k=10, num_slots=12) to avoid SymInt aliasing.
        for rows in (5, 2, 4, 8):
            xm = torch.randn((rows, 768), device=device, dtype=dtype) * 0.25
            idm = torch.randint(0, 12, (rows, 10), device=device, dtype=torch.int64)
            wtm = torch.softmax(torch.randn((rows, 10), device=device), dim=-1).to(dtype)
            counted(xm, idm, wtm)
    assert counter.frame_count == 1

    torch._dynamo.reset()
    compiled = torch.compile(_run, fullgraph=True, dynamic=True)
    with torch.inference_mode():
        for rows in (3, 1, 2, 4):
            xm = torch.randn((rows, 768), device=device, dtype=dtype) * 0.25
            idm = torch.randint(0, 12, (rows, 10), device=device, dtype=torch.int64)
            wtm = torch.softmax(torch.randn((rows, 10), device=device), dim=-1).to(dtype)
            assert torch.equal(compiled(xm, idm, wtm), _run(xm, idm, wtm))

    prep1 = prep_moe(x1, w_full)
    out_g = torch.empty_like(x1)
    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        call_moe(prep1, w_full, ids10, wts10, out=out_g)
    out_g.zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_g, out_lds)


def test_gpu_rdna4_trellis_m1_up_lds_1input_and_bpr3() -> None:
    """Verify RDNA4 M=1 4-warp LDS up_proj for 1-input activations and bpr=3..16 shapes."""
    torch.manual_seed(12501)
    device = torch.device("cuda")

    cases: tuple[
        tuple[int, int, int, ActivationKind, float | None, torch.dtype, int],
        ...,
    ] = (
        # bpr=3 (LatentMoE H=768) across rpw=1 (256*2), rpw=2 (256*10), rpw=4 (512*10/768*10),
        # non-pow2 I=320, relu2/gelu_tanh with and without softcap, and bpr=3 SwiGLU.
        (768, 256, 2, "relu2", None, torch.bfloat16, 256),
        (768, 256, 10, "relu2", 16.0, torch.bfloat16, 256),
        (768, 320, 10, "relu2", 16.0, torch.bfloat16, 64),
        (768, 512, 10, "relu2", 16.0, torch.bfloat16, 256),
        (768, 768, 10, "gelu_tanh", 16.0, torch.float16, 256),
        (768, 1024, 10, "relu2", 16.0, torch.bfloat16, 256),
        (768, 512, 10, "swiglu", None, torch.bfloat16, 256),
        # Wide bpr=4, 6, 8, 12, 16 1-input shapes across bf16/fp16/fp32.
        (1024, 512, 8, "relu2", 16.0, torch.bfloat16, 256),
        (1536, 768, 8, "relu2", None, torch.bfloat16, 256),
        (2048, 512, 2, "relu2", 16.0, torch.float16, 256),
        (3072, 768, 8, "gelu_tanh", None, torch.float32, 256),
        (4096, 768, 8, "relu2", 16.0, torch.bfloat16, 256),
    )
    for idx, (hidden, inter, top_k, act_fn, softcap, dtype, dn_bs) in enumerate(cases):
        num_slots = max(16, top_k + 4)
        w = make_trellis_moe_weights(
            num_slots,
            hidden,
            inter,
            group_size=64,
            activation_fn=act_fn,
            input_softcap=softcap,
            dtype=dtype,
            device=device,
            seed=12510 + idx,
            up_block_size=256,
            down_block_size=dn_bs,
            code_bits=6.0,
        )
        w_i8 = decode_trellis_moe_weights_to_int8(w)
        x = torch.randn((1, hidden), device=device, dtype=dtype) * 0.25
        prep = prep_moe(x, w)
        ids = torch.arange(top_k, device=device, dtype=torch.int64).unsqueeze(0)
        wts = torch.softmax(torch.randn((1, top_k), device=device, dtype=torch.float32), dim=-1).to(
            dtype
        )

        actual, launches = record_triton_launches(
            lambda w=w, ids=ids, wts=wts, prep=prep: call_moe(prep, w, ids, wts)
        )
        expected_up = "moe_trellis_int8_dot4_up_lds_amd_kernel"
        expected_down = (
            "moe_trellis_int8_dot4_down_fused_coop_amd_kernel"
            if (dn_bs == 256 and top_k >= 4 and inter // 256 <= 3)
            else "moe_trellis_int8_dot4_down_fused_amd_kernel"
        )
        assert launches == [expected_up, "moe_int8_activate_quant_kernel", expected_down]
        expected_i8 = call_moe(x, w_i8, ids, wts)
        if top_k < 4 and dtype in (torch.bfloat16, torch.float16):
            assert torch.equal(actual, expected_i8), f"bit-exact mismatch on case {idx}"
        elif dtype in (torch.bfloat16, torch.float16):
            torch.testing.assert_close(actual.float(), expected_i8.float(), atol=1e-5, rtol=1e-2)
        else:
            torch.testing.assert_close(actual, expected_i8, atol=1e-6, rtol=1e-6)
        assert_matches_reference(
            actual,
            reference_for_weights(x, w_i8, ids, wts),
            weight_format="convrot_trellis",
            dtype=dtype,
        )

    _assert_rdna4_m1_up_lds_edges_compile_and_graph(device)
