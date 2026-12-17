"""Vendor-neutral GPU tests for ConvRot Trellis W8A8 MoE."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch
import triton
from _accelerators import (
    exact_sm120_available,
    mock_cuda_target,
    rdna4_available,
    sm80_plus_available,
)
from _trellis_fixtures import make_trellis_3d, uniform_to_variable
from _triton_inspection import record_triton_launches
from torch._dynamo.testing import CompileCounter

from piper_kernels.ops import moe_ffn
from piper_kernels.ops._moe import reference as moe_reference
from piper_kernels.weights import ConvRotTrellisTensor

from ._helpers import (
    MOE_GPU_AVAILABLE,
    REQUIRE_CUDA_GPU,
    REQUIRE_MOE_GPU,
    REQUIRE_MULTI_MOE_GPU,
    ActivationKind,
    MoEFixture,
    assert_matches_reference,
    assert_trellis_decode_matches_oracle,
    assert_trellis_prefill_matches_oracle,
    call_moe,
    decode_trellis_moe_weights_to_int8,
    make_moe_weights,
    make_trellis_moe_weights,
    pack_interleaved_slot_slab,
    prep_moe,
    reference_for_weights,
)

pytestmark = pytest.mark.gpu


@REQUIRE_MOE_GPU
def test_gpu_trellis_prepared_waves_and_misses() -> None:
    torch.manual_seed(156)
    w = make_trellis_moe_weights(
        4,
        128,
        128,
        group_size=64,
        dtype=torch.bfloat16,
        device="cuda",
        seed=157,
    )
    x = torch.randn((3, 128), device="cuda", dtype=torch.bfloat16)
    ids = torch.tensor([[0, 2], [1, 3], [-1, 5]], device="cuda", dtype=torch.int64)
    wts = torch.tensor([[0.6, 0.4], [0.5, 0.5], [0.2, 0.8]], device="cuda", dtype=torch.bfloat16)
    slot_map = torch.tensor([2, 0, -1, 3], device="cuda", dtype=torch.int64)
    prep = prep_moe(x, w)
    if prep.format == "convrot_int8":
        assert prep.data.dtype is torch.int8
        assert prep.scale is not None
    else:
        assert prep.data.dtype is torch.float32
        assert prep.scale is None
    out = torch.full((3, 128), 1.0, device="cuda", dtype=torch.bfloat16)
    expected = reference_for_weights(
        x, w, ids, wts, expert_to_slot=slot_map, out=out, accumulate=True
    )
    call_moe(
        prep,
        w,
        ids,
        wts,
        expert_to_slot=slot_map,
        out=out,
        accumulate=True,
    )
    assert_matches_reference(out, expected, weight_format="convrot_trellis", dtype=torch.bfloat16)


@REQUIRE_MOE_GPU
@pytest.mark.parametrize("rows", [1, 4, 8])
def test_gpu_trellis_m1_and_batched_parity(
    rows: int,
) -> None:
    torch.manual_seed(960 + rows)
    # Cover asymmetric block sizes (256 vs 128), misses, duplicate experts, and out accumulation.
    # 12 slots keeps rows=4 (avg_m=1 -> bm=2) and rows=8 (avg_m=2 -> bm=4) on batched GEMV.
    weights = make_trellis_moe_weights(
        12,
        256,
        128,
        group_size=64,
        activation_fn="swiglu",
        up_first=(rows == 4),
        dtype=torch.bfloat16,
        device="cuda",
        seed=961 + rows,
    )
    x = torch.randn((rows, 256), device="cuda", dtype=torch.bfloat16)
    topk_ids = torch.randint(0, 14, (rows, 3), device="cuda", dtype=torch.int64)
    topk_ids[0, 0] = topk_ids[0, 1] = 2  # duplicate slot hit within row
    topk_weights = torch.rand((rows, 3), device="cuda", dtype=torch.bfloat16) + 0.1
    slot_map = torch.tensor(
        [1, -1, 0, 3, -1, 2, 5, 4, 7, 6, 9, 8, 11, 10], device="cuda", dtype=torch.int64
    )

    expected_gemv = (
        (
            "moe_trellis_dp4a_w8a8_up_swiglu_nvidia_kernel"
            if rows == 1
            else "moe_trellis_dp4a_w8a8_gemv_nvidia_kernel"
        )
        if sm80_plus_available()
        else (
            (
                "moe_trellis_int8_dot4_gemv_amd_kernel"
                if rows == 1
                else "moe_trellis_int8_batched_amd_kernel"
            )
            if rdna4_available()
            else "moe_int8_grouped_gemm_kernel"
        )
    )
    out, launches = record_triton_launches(
        lambda: call_moe(x, weights, topk_ids, topk_weights, expert_to_slot=slot_map)
    )
    assert any(expected_gemv in name for name in launches)
    assert_trellis_decode_matches_oracle(
        out, x, weights, topk_ids, topk_weights, expert_to_slot=slot_map
    )

    # Preserve caller-owned strided out on all-miss accumulate and verify two-wave prepared reuse.
    all_miss = torch.full((rows, 3), -1, device="cuda", dtype=torch.int64)
    backing = torch.full((rows, 288), float("nan"), device="cuda", dtype=torch.bfloat16)
    out_view = backing[:, :256]
    out_view.fill_(2.5)
    call_moe(x, weights, all_miss, topk_weights, out=out_view, accumulate=True)
    assert torch.equal(out_view, torch.full_like(out_view, 2.5))
    assert torch.isnan(backing[:, 256:]).all()

    prep = prep_moe(x, weights)
    wave1 = torch.tensor(
        [1, -1, 0, -1, -1, -1, 5, -1, 7, -1, 9, -1, 11, -1], device="cuda", dtype=torch.int64
    )
    wave2 = torch.tensor(
        [-1, -1, -1, 3, -1, 2, -1, 4, -1, 6, -1, 8, -1, 10], device="cuda", dtype=torch.int64
    )
    acc = torch.full_like(x, 0.5)
    acc_before = acc.clone()
    for wave in (wave1, wave2):
        call_moe(
            prep,
            weights,
            topk_ids,
            topk_weights,
            expert_to_slot=wave,
            out=acc,
            accumulate=True,
        )
    assert_trellis_decode_matches_oracle(
        acc,
        x,
        weights,
        topk_ids,
        topk_weights,
        expert_to_slot=slot_map,
        out_before=acc_before,
        accumulate=True,
    )

    # Extra coverage: non-pow2 T=224, GeLU, FP16/FP32, and wide Split-K > 1.
    if rows == 1:
        for dtype, act in ((torch.float16, "gelu_tanh"), (torch.float32, "swiglu")):
            w_224 = make_trellis_moe_weights(
                3,
                448,
                224,
                group_size=16,
                activation_fn=act,
                dtype=dtype,
                device="cuda",
                seed=965,
            )
            x_224 = torch.randn((1, 448), device="cuda", dtype=dtype)
            ids_224 = torch.tensor([[0, 2]], device="cuda", dtype=torch.int64)
            wts_224 = torch.tensor([[0.6, 0.4]], device="cuda", dtype=dtype)
            assert_trellis_decode_matches_oracle(
                call_moe(x_224, w_224, ids_224, wts_224), x_224, w_224, ids_224, wts_224
            )
    if rows == 4:
        # Narrow out_features + deep K triggers fused Split-K up-projection without a reduce launch.
        w_splitk = make_trellis_moe_weights(
            2,
            36864,
            64,
            group_size=64,
            activation_fn="gelu_tanh",
            dtype=torch.bfloat16,
            device="cuda",
            seed=966,
        )
        for splitk_rows in (1, 2):
            x_sk = torch.randn((splitk_rows, 36864), device="cuda", dtype=torch.bfloat16)
            ids_sk = torch.zeros((splitk_rows, 1), device="cuda", dtype=torch.int64)
            wts_sk = torch.full((splitk_rows, 1), 0.75, device="cuda", dtype=torch.bfloat16)
            out_sk, launches_sk = record_triton_launches(
                lambda x_sk=x_sk, ids_sk=ids_sk, wts_sk=wts_sk: call_moe(
                    x_sk, w_splitk, ids_sk, wts_sk, active_slots_hint=1
                )
            )
            expected_sk_gemv = (
                (
                    "moe_trellis_int8_dot4_gemv_amd_kernel"
                    if splitk_rows == 1
                    else "moe_trellis_int8_batched_amd_kernel"
                )
                if rdna4_available() and not sm80_plus_available()
                else expected_gemv
            )
            assert any(expected_sk_gemv in name for name in launches_sk)
            assert not any("moe_splitk_reduce_kernel" in name for name in launches_sk)
            assert_trellis_decode_matches_oracle(out_sk, x_sk, w_splitk, ids_sk, wts_sk)

        # Sparse-batched parity (covers low-avg_m RDNA4 schedule as well as denser batched).
        w_sparse = make_trellis_moe_weights(
            16,
            256,
            128,
            group_size=64,
            activation_fn="swiglu",
            dtype=torch.bfloat16,
            device="cuda",
            seed=967,
        )
        x_sp = torch.randn((2, 256), device="cuda", dtype=torch.bfloat16)
        ids_sp = torch.tensor([[0, 3], [5, 9]], device="cuda", dtype=torch.int64)
        wts_sp = torch.tensor([[0.6, 0.4], [0.3, 0.7]], device="cuda", dtype=torch.bfloat16)
        assert_trellis_decode_matches_oracle(
            call_moe(x_sp, w_sparse, ids_sp, wts_sp), x_sp, w_sparse, ids_sp, wts_sp
        )


@REQUIRE_MOE_GPU
def test_gpu_trellis_single_slot_high_tile_batched_parity() -> None:
    torch.manual_seed(968)
    w_hi = make_trellis_moe_weights(
        1,
        32768,
        128,
        group_size=64,
        activation_fn="gelu_tanh",
        dtype=torch.bfloat16,
        device="cuda",
        seed=968,
    )
    x_hi = torch.randn((16, 32768), device="cuda", dtype=torch.bfloat16) * 0.05
    ids_hi = torch.zeros((16, 1), device="cuda", dtype=torch.int64)
    wts_hi = torch.ones((16, 1), device="cuda", dtype=torch.bfloat16)
    # avg_m = 16 > 2 (SM80+) and > 8 (RDNA4): both use Gluon W8A8; other AMD uses scratch.
    expected_kernel = (
        (
            "moe_trellis_w8a8_gemm_amd_kernel"
            if rdna4_available()
            else "moe_trellis_w8a8_gemm_nvidia_kernel"
        )
        if (sm80_plus_available() or rdna4_available())
        else "moe_int8_grouped_gemm_kernel"
    )
    out_hi, launches_hi = record_triton_launches(lambda: call_moe(x_hi, w_hi, ids_hi, wts_hi))
    assert any(expected_kernel in name for name in launches_hi)
    assert_trellis_decode_matches_oracle(out_hi, x_hi, w_hi, ids_hi, wts_hi)


def _assert_trellis_prefill_multiwindow_dispatch() -> None:
    # 6 slots x 5632 x 2048 = 66 MiB (> 64 MiB scratch) exercises Gluon vs multi-window scratch.
    w_multi = make_trellis_moe_weights(
        6,
        2048,
        2816,
        group_size=64,
        dtype=torch.bfloat16,
        device="cuda",
        seed=975,
    )
    x_m = torch.randn((24, 2048), device="cuda", dtype=torch.bfloat16)
    ids_m = torch.randint(0, 6, (24, 2), device="cuda", dtype=torch.int64)
    wts_m = torch.rand((24, 2), device="cuda", dtype=torch.bfloat16) + 0.1
    out_m, launches_m = record_triton_launches(lambda: call_moe(x_m, w_multi, ids_m, wts_m))
    decode_launches = [name for name in launches_m if "trellis_decode_slots_int8_kernel" in name]
    grouped_launches = [name for name in launches_m if "moe_int8_grouped_gemm_kernel" in name]
    gluon_launches = [name for name in launches_m if "moe_trellis_w8a8_gemm_" in name]
    if sm80_plus_available() or rdna4_available():
        # SM80+ and RDNA4 route both gate_up and down through fused Gluon W8A8.
        assert len(decode_launches) == 0
        assert len(grouped_launches) == 0
        assert len(gluon_launches) == 2
    else:
        assert len(decode_launches) >= 3  # >=2 up windows + >=1 down window
        assert len(grouped_launches) >= 3
    assert_trellis_prefill_matches_oracle(out_m, x_m, w_multi, ids_m, wts_m)
    if sm80_plus_available() or rdna4_available():
        # Non-Gluon bs=224 (6 * 5824 * 2016 = 67 MiB) still exercises multi-window scratch.
        w_scratch = make_trellis_moe_weights(
            6,
            2016,
            2912,
            group_size=16,
            dtype=torch.bfloat16,
            device="cuda",
            seed=976,
        )
        x_s = torch.randn((24, 2016), device="cuda", dtype=torch.bfloat16)
        out_s, launches_s = record_triton_launches(lambda: call_moe(x_s, w_scratch, ids_m, wts_m))
        assert sum("trellis_decode_slots_int8_kernel" in name for name in launches_s) >= 3
        assert sum("moe_int8_grouped_gemm_kernel" in name for name in launches_s) >= 3
        assert_trellis_prefill_matches_oracle(out_s, x_s, w_scratch, ids_m, wts_m)


@REQUIRE_MOE_GPU
@pytest.mark.parametrize(
    ("activation_fn", "up_first", "dtype", "rows"),
    [
        pytest.param("gelu_tanh", False, torch.float16, 32, id="gelu-fp16-r32"),
        pytest.param("swiglu", True, torch.bfloat16, 32, id="swiglu-upfirst-bf16-r32"),
        pytest.param("swiglu", False, torch.bfloat16, 64, id="swiglu-bf16-r64"),
    ],
)
def test_gpu_trellis_prefill_parity_and_multichunk(
    activation_fn: ActivationKind,
    up_first: bool,
    dtype: torch.dtype,
    rows: int,
) -> None:
    torch.manual_seed(970 + rows + int(up_first))
    weights = make_trellis_moe_weights(
        6,
        256,
        128,
        group_size=64,
        activation_fn=activation_fn,
        up_first=up_first,
        dtype=dtype,
        device="cuda",
        seed=971,
    )
    x = torch.randn((rows, 256), device="cuda", dtype=dtype)
    topk_ids = torch.randint(0, 8, (rows, 2), device="cuda", dtype=torch.int64)
    topk_weights = torch.rand((rows, 2), device="cuda", dtype=dtype) + 0.1
    # Map subsets of experts with unmapped slots (slots 4 and 5 stay inactive and get skipped).
    slot_map = torch.tensor([1, -1, 0, 3, -1, 2, -1, -1], device="cuda", dtype=torch.int64)

    actual = call_moe(x, weights, topk_ids, topk_weights, expert_to_slot=slot_map)
    assert_trellis_prefill_matches_oracle(
        actual, x, weights, topk_ids, topk_weights, expert_to_slot=slot_map
    )

    # Prepared input reuse across prefill waves with accumulate=True.
    prep = prep_moe(x, weights)
    wave1 = torch.tensor([1, -1, 0, -1, -1, -1, -1, -1], device="cuda", dtype=torch.int64)
    wave2 = torch.tensor([-1, -1, -1, 3, -1, 2, -1, -1], device="cuda", dtype=torch.int64)
    out_acc = torch.full_like(x, 0.75)
    oracle_acc = out_acc.clone()
    call_moe(
        prep,
        weights,
        topk_ids,
        topk_weights,
        expert_to_slot=wave1,
        out=out_acc,
        accumulate=True,
    )
    call_moe(
        prep,
        weights,
        topk_ids,
        topk_weights,
        expert_to_slot=wave2,
        out=out_acc,
        accumulate=True,
    )
    if MOE_GPU_AVAILABLE:
        int8_oracle = decode_trellis_moe_weights_to_int8(weights)
        prep_i8 = prep_moe(x, int8_oracle)
        call_moe(
            prep_i8,
            int8_oracle,
            topk_ids,
            topk_weights,
            expert_to_slot=wave1,
            out=oracle_acc,
            accumulate=True,
        )
        call_moe(
            prep_i8,
            int8_oracle,
            topk_ids,
            topk_weights,
            expert_to_slot=wave2,
            out=oracle_acc,
            accumulate=True,
        )
        torch.testing.assert_close(out_acc, oracle_acc, rtol=1e-4, atol=1e-4)
    else:
        assert_matches_reference(
            out_acc,
            reference_for_weights(
                x,
                weights,
                topk_ids,
                topk_weights,
                expert_to_slot=slot_map,
                out=oracle_acc,
                accumulate=True,
            ),
            weight_format="convrot_trellis",
            dtype=dtype,
        )

    if rows == 64:
        # Non-pow2 T=224 in prefill regime.
        w_224 = make_trellis_moe_weights(
            4,
            448,
            224,
            group_size=16,
            dtype=torch.bfloat16,
            device="cuda",
            seed=974,
        )
        x_224 = torch.randn((32, 448), device="cuda", dtype=torch.bfloat16)
        ids_224 = torch.randint(0, 4, (32, 2), device="cuda", dtype=torch.int64)
        wts_224 = torch.rand((32, 2), device="cuda", dtype=torch.bfloat16) + 0.1
        assert_trellis_prefill_matches_oracle(
            call_moe(x_224, w_224, ids_224, wts_224), x_224, w_224, ids_224, wts_224
        )

    if up_first and MOE_GPU_AVAILABLE:
        _assert_trellis_prefill_multiwindow_dispatch()


@REQUIRE_MOE_GPU
def test_gpu_trellis_prefill_edge_cases() -> None:
    torch.manual_seed(973)
    weights = make_trellis_moe_weights(
        3,
        256,
        128,
        group_size=64,
        dtype=torch.float32,
        device="cuda",
        seed=973,
    )
    x = torch.randn((24, 256), device="cuda", dtype=torch.float32)
    ids_i32 = torch.randint(0, 4, (24, 2), device="cuda", dtype=torch.int32)
    wts = torch.rand((24, 2), device="cuda", dtype=torch.float32) + 0.1
    map_i32 = torch.tensor([1, -1, 0, 2], device="cuda", dtype=torch.int32)

    direct = call_moe(x, weights, ids_i32, wts, expert_to_slot=map_i32)
    assert_trellis_prefill_matches_oracle(direct, x, weights, ids_i32, wts, expert_to_slot=map_i32)
    prep = prep_moe(x, weights)
    alias_out = x.clone()
    call_moe(
        prep,
        weights,
        ids_i32,
        wts,
        expert_to_slot=map_i32,
        out=alias_out,
    )
    torch.testing.assert_close(alias_out, direct, rtol=1e-5, atol=1e-5)

    all_miss = torch.full((24, 2), -1, device="cuda", dtype=torch.int32)
    backing = torch.full((24, 288), float("nan"), device="cuda", dtype=torch.float32)
    out_view = backing[:, :256]
    out_view.fill_(1.75)
    call_moe(x, weights, all_miss, wts, out=out_view, accumulate=True)
    assert torch.equal(out_view, torch.full_like(out_view, 1.75))
    assert torch.isnan(backing[:, 256:]).all()


@REQUIRE_MOE_GPU
def test_gpu_trellis_prefill_intra_expert_row_windowing() -> None:
    torch.manual_seed(976)
    # Single expert where gate_up=72 MiB (>64 MiB) and down=36 MiB (>32 MiB) trigger row windowing.
    weights = make_trellis_moe_weights(
        1,
        4608,
        8192,
        group_size=64,
        activation_fn="swiglu",
        up_first=False,
        dtype=torch.bfloat16,
        device="cuda",
        seed=977,
    )
    x = torch.randn((24, 4608), device="cuda", dtype=torch.bfloat16)
    topk_ids = torch.zeros((24, 1), device="cuda", dtype=torch.int64)
    topk_weights = torch.full((24, 1), 0.75, device="cuda", dtype=torch.bfloat16)

    # Warm JIT/caches first, then measure peak workspace during windowed execution.
    _ = call_moe(x, weights, topk_ids, topk_weights)
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    actual, launches = record_triton_launches(lambda: call_moe(x, weights, topk_ids, topk_weights))
    torch.cuda.synchronize()
    peak_delta = torch.cuda.max_memory_allocated() - baseline

    decode_launches = [name for name in launches if "trellis_decode_slots_int8_kernel" in name]
    grouped_launches = [name for name in launches if "moe_int8_grouped_gemm_kernel" in name]
    gluon_launches = [name for name in launches if "moe_trellis_w8a8_gemm_" in name]
    if MOE_GPU_AVAILABLE and (sm80_plus_available() or rdna4_available()):
        assert len(gluon_launches) == 2
        assert len(decode_launches) == 0
        assert len(grouped_launches) == 0
        assert peak_delta < 16 * 1024 * 1024
        assert_trellis_prefill_matches_oracle(actual, x, weights, topk_ids, topk_weights)

        # avg_m=520 > 512 falls back cleanly to intra-expert row windowing.
        x_hi = torch.randn((520, 4608), device="cuda", dtype=torch.bfloat16)
        ids_hi = torch.zeros((520, 1), device="cuda", dtype=torch.int64)
        wts_hi = torch.full((520, 1), 0.75, device="cuda", dtype=torch.bfloat16)
        _ = call_moe(x_hi, weights, ids_hi, wts_hi)
        torch.cuda.synchronize()
        baseline_hi = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        actual_hi, launches_hi = record_triton_launches(
            lambda: call_moe(x_hi, weights, ids_hi, wts_hi)
        )
        torch.cuda.synchronize()
        peak_delta_hi = torch.cuda.max_memory_allocated() - baseline_hi
        assert not any("moe_trellis_w8a8_gemm_" in name for name in launches_hi)
        dec_hi = [name for name in launches_hi if "trellis_decode_slots_int8_kernel" in name]
        grp_hi = [name for name in launches_hi if "moe_int8_grouped_gemm_kernel" in name]
        assert len(dec_hi) > 2
        assert len(grp_hi) == len(dec_hi)
        assert peak_delta_hi < (88 if exact_sm120_available() else 56) * 1024 * 1024
        assert_trellis_prefill_matches_oracle(actual_hi, x_hi, weights, ids_hi, wts_hi)
        return
    assert len(decode_launches) > 2
    assert len(grouped_launches) == len(decode_launches)
    assert peak_delta < (88 if exact_sm120_available() else 56) * 1024 * 1024
    assert_trellis_prefill_matches_oracle(actual, x, weights, topk_ids, topk_weights)


@REQUIRE_MOE_GPU
def test_gpu_convrot_int8_gather_free_prefill_tiers_and_trellis_parity() -> None:
    torch.manual_seed(9865)
    # Exercise both RDNA4 INT8 prefill avg_m tiers (20 <= 48, 100 & 160 > 48)
    # plus unaligned (N, K) tail handling across dtypes (gather-free up projection).
    for dtype in (torch.bfloat16, torch.float16):
        w_i8 = make_moe_weights(
            4,
            208,
            144,
            weight_format="convrot_int8",
            group_size=16,
            dtype=dtype,
            device="cuda",
            seed=9866 + int(dtype is torch.float16),
        )
        slot_map = torch.tensor([2, -1, 0, 3, -1, 1], device="cuda", dtype=torch.int64)
        for rows in (40, 200, 320):
            x = torch.randn((rows, 208), device="cuda", dtype=dtype) * 0.25
            ids = torch.randint(-1, 6, (rows, 2), device="cuda", dtype=torch.int64)
            wts = (torch.rand((rows, 2), device="cuda", dtype=dtype) + 0.1).to(dtype)
            out_actual = torch.full_like(x, 0.5)
            out_expected = out_actual.clone()
            res, launches = record_triton_launches(
                lambda x=x, w_i8=w_i8, ids=ids, wts=wts, slot_map=slot_map, out_actual=out_actual: (
                    call_moe(
                        x,
                        w_i8,
                        ids,
                        wts,
                        expert_to_slot=slot_map,
                        out=out_actual,
                        accumulate=True,
                    )
                )
            )
            assert res is out_actual
            assert launches.count("moe_int8_grouped_gemm_kernel") == 2
            expected = reference_for_weights(
                x, w_i8, ids, wts, expert_to_slot=slot_map, out=out_expected, accumulate=True
            )
            assert_matches_reference(res, expected, weight_format="convrot_int8", dtype=dtype)

    if MOE_GPU_AVAILABLE:
        w_t = make_trellis_moe_weights(
            4,
            192,
            192,
            group_size=64,
            dtype=torch.bfloat16,
            device="cuda",
            seed=9870,
        )
        w_i8 = decode_trellis_moe_weights_to_int8(w_t)
        for rows in (40, 200, 320, 400):
            x = torch.randn((rows, 192), device="cuda", dtype=torch.bfloat16) * 0.25
            ids = torch.randint(0, 4, (rows, 2), device="cuda", dtype=torch.int64)
            wts = torch.rand((rows, 2), device="cuda", dtype=torch.bfloat16) + 0.1
            out_t = call_moe(x, w_t, ids, wts)
            out_i = call_moe(x, w_i8, ids, wts)
            assert torch.equal(out_t, out_i)


@REQUIRE_MULTI_MOE_GPU
def test_gpu_trellis_executes_cleanly_on_non_current_device() -> None:
    torch.cuda.set_device(0)
    torch.manual_seed(9880)
    dev1 = torch.device("cuda:1")
    dev1_arch = getattr(torch.cuda.get_device_properties(1), "gcnArchName", "").split(":", 1)[0]
    dev1_rdna4 = torch.version.hip is not None and dev1_arch in ("gfx1200", "gfx1201")
    dev1_sm80_plus = sm80_plus_available(dev1)

    w = make_trellis_moe_weights(
        4,
        256,
        128,
        group_size=64,
        dtype=torch.bfloat16,
        device=dev1,
        seed=9881,
    )
    for rows in (1, 4, 24):
        x = torch.randn((rows, 256), device=dev1, dtype=torch.bfloat16) * 0.25
        ids = torch.randint(0, 4, (rows, 2), device=dev1, dtype=torch.int64)
        wts = torch.rand((rows, 2), device=dev1, dtype=torch.bfloat16) + 0.1
        out = call_moe(x, w, ids, wts)
        assert out.device == dev1
        assert torch.cuda.current_device() == 0
        if rows >= 24 or dev1_sm80_plus:
            assert_trellis_prefill_matches_oracle(out, x, w, ids, wts)
            if (dev1_sm80_plus or dev1_rdna4) and MOE_GPU_AVAILABLE:
                expected_i8 = call_moe(x, decode_trellis_moe_weights_to_int8(w), ids, wts)
                assert torch.equal(out, expected_i8)
        else:
            assert_trellis_decode_matches_oracle(out, x, w, ids, wts, rdna4_device=dev1_rdna4)


@REQUIRE_MOE_GPU
def test_gpu_trellis_compile_dynamic_all_regimes() -> None:
    torch.manual_seed(980)
    weights = make_trellis_moe_weights(
        4,
        256,
        256,
        group_size=64,
        dtype=torch.bfloat16,
        device="cuda",
        seed=981,
    )
    slot_map = torch.tensor([2, -1, 0, 3], device="cuda", dtype=torch.int64)

    def run_fn(
        inp: torch.Tensor,
        r_ids: torch.Tensor,
        r_wts: torch.Tensor,
        out_buf: torch.Tensor,
    ) -> torch.Tensor:
        prep = prep_moe(inp, weights)
        return call_moe(
            prep,
            weights,
            r_ids,
            r_wts,
            expert_to_slot=slot_map,
            out=out_buf,
            accumulate=True,
        )

    torch._dynamo.reset()
    counter = CompileCounter()
    counted = torch.compile(run_fn, fullgraph=True, dynamic=True, backend=counter)
    with torch.inference_mode():
        # Start above top_k=2 so Dynamo duck-sizing does not specialize rows == top_k.
        for rows in (3, 8, 12, 32):
            x_c = torch.randn((rows, 256), device="cuda", dtype=torch.bfloat16)
            ids_c = torch.randint(0, 4, (rows, 2), device="cuda", dtype=torch.int64)
            wts_c = torch.rand((rows, 2), device="cuda", dtype=torch.bfloat16) + 0.1
            out_c = torch.ones_like(x_c)
            counted(x_c, ids_c, wts_c, out_c)
    assert counter.frame_count == 1

    torch._dynamo.reset()
    compiled = torch.compile(run_fn, fullgraph=True, dynamic=True)
    with torch.inference_mode():
        for rows in (3, 8, 12, 32, 1):
            x_d = torch.randn((rows, 256), device="cuda", dtype=torch.bfloat16)
            ids_d = torch.randint(0, 4, (rows, 2), device="cuda", dtype=torch.int64)
            wts_d = torch.rand((rows, 2), device="cuda", dtype=torch.bfloat16) + 0.1
            out_eager = torch.ones_like(x_d)
            out_comp = out_eager.clone()
            run_fn(x_d, ids_d, wts_d, out_eager)
            compiled(x_d, ids_d, wts_d, out_comp)
            torch.testing.assert_close(out_comp, out_eager, rtol=1e-4, atol=1e-4)


@REQUIRE_MOE_GPU
@pytest.mark.parametrize(
    "rows",
    [
        pytest.param(1, id="m1"),
        pytest.param(4, id="batched"),
        pytest.param(32, id="prefill"),
    ],
)
def test_gpu_trellis_cuda_graph_replay(
    rows: int,
) -> None:
    torch.manual_seed(990 + rows)
    weights = make_trellis_moe_weights(
        4,
        256,
        256,
        group_size=64,
        dtype=torch.bfloat16,
        device="cuda",
        seed=991 + rows,
    )
    x_buf = torch.randn((rows, 256), device="cuda", dtype=torch.bfloat16)
    ids_buf = torch.randint(0, 4, (rows, 2), device="cuda", dtype=torch.int64)
    wts_buf = torch.rand((rows, 2), device="cuda", dtype=torch.bfloat16) + 0.1
    slot_map_buf = torch.tensor([1, 2, -1, 0], device="cuda", dtype=torch.int64)
    out_buf = torch.full((rows, 256), 0.25, device="cuda", dtype=torch.bfloat16)

    for _ in range(2):
        call_moe(
            x_buf,
            weights,
            ids_buf,
            wts_buf,
            expert_to_slot=slot_map_buf,
            out=out_buf,
            accumulate=True,
        )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        call_moe(
            x_buf,
            weights,
            ids_buf,
            wts_buf,
            expert_to_slot=slot_map_buf,
            out=out_buf,
            accumulate=True,
        )

    patterns = [
        (
            torch.randint(0, 4, (rows, 2), device="cuda", dtype=torch.int64),
            torch.tensor([3, 0, -1, 1], device="cuda", dtype=torch.int64),
        ),
        (
            torch.zeros((rows, 2), device="cuda", dtype=torch.int64),
            torch.tensor([2, -1, -1, -1], device="cuda", dtype=torch.int64),
        ),
        (
            torch.randint(0, 4, (rows, 2), device="cuda", dtype=torch.int64),
            torch.full((4,), -1, device="cuda", dtype=torch.int64),
        ),
    ]
    for new_ids, new_slots in patterns:
        x_buf.normal_()
        ids_buf.copy_(new_ids)
        slot_map_buf.copy_(new_slots)
        out_buf.fill_(0.5)
        expected_eager = call_moe(
            x_buf,
            weights,
            ids_buf,
            wts_buf,
            expert_to_slot=slot_map_buf,
            out=out_buf.clone(),
            accumulate=True,
        )
        graph.replay()
        torch.testing.assert_close(out_buf, expected_eager, rtol=1e-4, atol=1e-4)


@REQUIRE_MOE_GPU
def test_gpu_trellis_reference_cuda_graph_replay() -> None:
    torch.manual_seed(995)
    weights = make_trellis_moe_weights(
        4,
        256,
        256,
        group_size=64,
        dtype=torch.bfloat16,
        device="cuda",
        seed=996,
    )
    x_buf = torch.randn((2, 256), device="cuda", dtype=torch.bfloat16)
    ids_buf = torch.randint(0, 4, (2, 2), device="cuda", dtype=torch.int64)
    wts_buf = torch.rand((2, 2), device="cuda", dtype=torch.bfloat16) + 0.1
    slot_map_buf = torch.tensor([1, 2, -1, 0], device="cuda", dtype=torch.int64)
    out_buf = torch.full((2, 256), 0.25, device="cuda", dtype=torch.bfloat16)

    def _run_ref(out_target: torch.Tensor) -> torch.Tensor:
        return moe_reference.moe_ffn_reference(
            x_buf,
            ids_buf,
            wts_buf,
            weights.gate_up_qdata,
            weights.gate_up_scale,
            weights.down_qdata,
            weights.down_scale,
            expert_to_slot=slot_map_buf,
            out=out_target,
            accumulate=True,
            group_size=weights.group_size,
            activation_fn=weights.activation_fn,
            up_first=weights.up_first,
            gate_up_block_scales=weights.gate_up_block_scales,
            down_block_scales=weights.down_block_scales,
            gate_up_row_offsets=weights.gate_up_row_offsets,
            down_row_offsets=weights.down_row_offsets,
            gate_up_slot_offsets=weights.gate_up_slot_offsets,
            down_slot_offsets=weights.down_slot_offsets,
            gate_up_block_size=weights.gate_up_block_size,
            down_block_size=weights.down_block_size,
        )

    for _ in range(2):
        _run_ref(out_buf)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _run_ref(out_buf)

    patterns = [
        (
            torch.randint(0, 4, (2, 2), device="cuda", dtype=torch.int64),
            torch.tensor([3, 0, -1, 1], device="cuda", dtype=torch.int64),
        ),
        (
            torch.zeros((2, 2), device="cuda", dtype=torch.int64),
            torch.tensor([2, -1, -1, -1], device="cuda", dtype=torch.int64),
        ),
        (
            torch.randint(0, 4, (2, 2), device="cuda", dtype=torch.int64),
            torch.full((4,), -1, device="cuda", dtype=torch.int64),
        ),
    ]
    for new_ids, new_slots in patterns:
        x_buf.normal_()
        ids_buf.copy_(new_ids)
        slot_map_buf.copy_(new_slots)
        out_buf.fill_(0.5)
        expected_eager = _run_ref(out_buf.clone())
        graph.replay()
        torch.testing.assert_close(out_buf, expected_eager, rtol=1e-4, atol=1e-4)


@REQUIRE_CUDA_GPU
def test_gpu_sm70_trellis_gelu_tanh_rejects_without_mutating_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(1009)
    weights = make_trellis_moe_weights(
        3,
        256,
        256,
        group_size=64,
        activation_fn="gelu_tanh",
        dtype=torch.float16,
        device="cuda",
        seed=1010,
    )
    x = torch.randn((2, 256), device="cuda", dtype=torch.float16)
    ids = torch.tensor([[0, 2], [1, 0]], device="cuda", dtype=torch.int64)
    wts = torch.tensor([[0.6, 0.4], [0.25, 0.75]], device="cuda", dtype=torch.float16)
    slot_map = torch.tensor([2, -1, 0], device="cuda", dtype=torch.int64)
    out = torch.full_like(x, -5.0)
    out_ver = out._version

    # Initialize Triton driver before stubbing torch.version.hip so isolated ROCm runs keep HIP.
    assert triton.runtime.driver.active is not None
    mock_cuda_target(monkeypatch, (7, 0))

    def _call() -> None:
        with pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"):
            call_moe(x, weights, ids, wts, expert_to_slot=slot_map, out=out)

    _, launches = record_triton_launches(_call)
    assert launches == []
    assert torch.all(out == -5.0)
    assert out._version == out_ver


def _pack_trellis_split_arena_moe(
    w_contig: MoEFixture,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, MoEFixture]:
    """Pack Trellis MoE fixed metadata into one meta_slab and bitstreams into one shared arena."""
    assert w_contig.gate_up_scale is not None
    assert w_contig.down_scale is not None
    assert w_contig.gate_up_block_scales is not None
    assert w_contig.down_block_scales is not None
    assert w_contig.gate_up_row_offsets is not None
    assert w_contig.down_row_offsets is not None
    assert w_contig.gate_up_slot_offsets is not None
    assert w_contig.down_slot_offsets is not None

    device = w_contig.gate_up_qdata.device
    num_slots = w_contig.num_slots
    meta_slab, views = pack_interleaved_slot_slab(
        [
            w_contig.gate_up_scale.unsqueeze(-1),
            w_contig.gate_up_block_scales,
            w_contig.down_scale.unsqueeze(-1),
            w_contig.down_block_scales,
            w_contig.gate_up_row_offsets,
            w_contig.down_row_offsets,
        ]
    )
    up_blocks = w_contig.gate_up_block_scales.shape[2]
    dn_blocks = w_contig.down_block_scales.shape[2]
    arena_chunks: list[torch.Tensor] = []
    up_offsets = [0] * num_slots
    dn_offsets = [0] * num_slots
    cursor = 0
    gap = 16
    for s in reversed(range(num_slots)):
        up_start = int(w_contig.gate_up_slot_offsets[s].item())
        up_len = int(w_contig.gate_up_row_offsets[s, -1].item()) * up_blocks
        dn_start = int(w_contig.down_slot_offsets[s].item())
        dn_len = int(w_contig.down_row_offsets[s, -1].item()) * dn_blocks
        up_offsets[s] = cursor
        arena_chunks.append(w_contig.gate_up_qdata[up_start : up_start + up_len].clone())
        arena_chunks.append(torch.full((gap,), 0x5A, dtype=torch.uint8, device=device))
        cursor += up_len + gap
        dn_offsets[s] = cursor
        arena_chunks.append(w_contig.down_qdata[dn_start : dn_start + dn_len].clone())
        arena_chunks.append(torch.full((gap,), 0xA5, dtype=torch.uint8, device=device))
        cursor += dn_len + gap
    payload_arena = torch.cat(arena_chunks)
    up_slot_offsets = torch.tensor(up_offsets, dtype=torch.int64, device=device)
    dn_slot_offsets = torch.tensor(dn_offsets, dtype=torch.int64, device=device)

    gu = ConvRotTrellisTensor.from_storage(
        {
            "bitstreams": payload_arena,
            "scale": views[0],
            "block_scales": views[1],
            "row_offsets": views[4],
            "slot_offsets": up_slot_offsets,
        },
        {
            "block_size": w_contig.gate_up_block_size,
            "group_size": w_contig.group_size,
            "dtype": w_contig.logical_dtype,
        },
    )
    dn = ConvRotTrellisTensor.from_storage(
        {
            "bitstreams": payload_arena,
            "scale": views[2],
            "block_scales": views[3],
            "row_offsets": views[5],
            "slot_offsets": dn_slot_offsets,
        },
        {
            "block_size": w_contig.down_block_size,
            "group_size": w_contig.group_size,
            "dtype": w_contig.logical_dtype,
        },
    )
    assert gu.bitstreams is payload_arena
    assert dn.bitstreams is payload_arena
    assert gu.slot_offsets is up_slot_offsets
    assert dn.slot_offsets is dn_slot_offsets
    return (
        meta_slab,
        payload_arena,
        up_slot_offsets,
        dn_slot_offsets,
        replace(w_contig, gate_up=gu, down=dn),
    )


@REQUIRE_MOE_GPU
def test_gpu_trellis_split_arena_mixed_bpw_in_place_rebind_compile_and_cudagraph() -> None:
    """Shared 1-D Trellis payload arena + in-place slot_offsets swap under compile & CUDAGraph."""
    torch.manual_seed(1430)
    device = torch.device("cuda")
    num_slots, hidden, inter = 6, 128, 64
    slot_map = torch.tensor([0, -1, 1, 2, -1, 3, 4, 5], device=device, dtype=torch.int64)
    w_contig = make_trellis_moe_weights(
        num_slots,
        hidden,
        inter,
        group_size=64,
        device=device,
        up_block_size=64,
        down_block_size=64,
        seed=1431,
    )
    meta_slab, _payload_arena, up_slot_offsets, dn_slot_offsets, w_arena = (
        _pack_trellis_split_arena_moe(w_contig)
    )
    gu, dn = w_arena.gate_up, w_arena.down
    assert isinstance(gu, ConvRotTrellisTensor)
    assert isinstance(dn, ConvRotTrellisTensor)

    # Eager parity across decode (rows=1), batched (rows=4), and prefill (rows=40) + accumulate.
    for rows in (1, 4, 40):
        x = torch.randn((rows, hidden), device=device, dtype=torch.bfloat16)
        ids = torch.randint(0, slot_map.shape[0], (rows, 2), device=device, dtype=torch.int64)
        wts = torch.softmax(torch.randn((rows, 2), device=device, dtype=torch.float32), dim=-1).to(
            torch.bfloat16
        )
        assert torch.equal(
            call_moe(x, w_arena, ids, wts, expert_to_slot=slot_map),
            call_moe(x, w_contig, ids, wts, expert_to_slot=slot_map),
        )
        out_c = torch.randn_like(x)
        out_a = out_c.clone()
        call_moe(x, w_contig, ids, wts, expert_to_slot=slot_map, out=out_c, accumulate=True)
        call_moe(x, w_arena, ids, wts, expert_to_slot=slot_map, out=out_a, accumulate=True)
        assert torch.equal(out_a, out_c)

    # torch.compile(fullgraph=True, dynamic=True) parity.
    compiled_moe = torch.compile(
        lambda x_in, ids_in, wts_in: moe_ffn(x_in, gu, dn, ids_in, wts_in, expert_to_slot=slot_map),
        fullgraph=True,
        dynamic=True,
    )
    for rows in (1, 16):
        x = torch.randn((rows, hidden), device=device, dtype=torch.bfloat16)
        ids = torch.randint(0, slot_map.shape[0], (rows, 2), device=device, dtype=torch.int64)
        wts = torch.full((rows, 2), 0.5, device=device, dtype=torch.bfloat16)
        assert torch.equal(
            compiled_moe(x, ids, wts),
            call_moe(x, w_contig, ids, wts, expert_to_slot=slot_map),
        )

    # Capture CUDAGraph, then swap slot 0 <-> slot 5 in place (meta_slab + live slot_offsets)
    # and replay the SAME captured graph and compiled function without re-wrapping or recapturing.
    x_buf = torch.randn((1, hidden), device=device, dtype=torch.bfloat16)
    ids_buf = torch.tensor([[0, 7]], device=device, dtype=torch.int64)
    wts_buf = torch.tensor([[0.75, 0.25]], device=device, dtype=torch.bfloat16)
    out_buf = torch.empty_like(x_buf)
    call_moe(x_buf, w_arena, ids_buf, wts_buf, expert_to_slot=slot_map, out=out_buf)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        call_moe(x_buf, w_arena, ids_buf, wts_buf, expert_to_slot=slot_map, out=out_buf)

    row0 = meta_slab[0].clone()
    meta_slab[0].copy_(meta_slab[5])
    meta_slab[5].copy_(row0)
    for so in (up_slot_offsets, dn_slot_offsets):
        tmp = so[0].clone()
        so[0].copy_(so[5])
        so[5].copy_(tmp)

    swapped_slot_map = slot_map.clone()
    swapped_slot_map[0] = 5
    swapped_slot_map[7] = 0

    x_buf.copy_(torch.randn_like(x_buf))
    graph.replay()
    torch.cuda.synchronize()
    expected_after_swap = call_moe(
        x_buf, w_contig, ids_buf, wts_buf, expert_to_slot=swapped_slot_map
    )
    assert torch.equal(out_buf, expected_after_swap)
    assert torch.equal(compiled_moe(x_buf, ids_buf, wts_buf), expected_after_swap)


@REQUIRE_MOE_GPU
def test_gpu_trellis_var1d_aligned_and_batched_single_warp() -> None:
    torch.manual_seed(1450)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    hidden, inter = 512, 512

    # Cover 4B-aligned 1-D slots across <=4 bpw and mixed <=6 bpw rates and odd slot counts.
    for num_slots, bpw in (
        (32, 4.0),
        (32, 5.0),
        (19, 5.0),
    ):
        weights = make_trellis_moe_weights(
            num_slots,
            hidden,
            inter,
            group_size=64,
            up_block_size=256,
            down_block_size=256,
            code_bits=bpw,
            dtype=dtype,
            device=device,
            seed=1451 + num_slots + int(bpw * 10),
        )
        for rows in (1, 4):
            top_k = 4
            x = torch.randn((rows, hidden), device=device, dtype=dtype)
            ids = torch.stack(
                [
                    torch.tensor([(r * 3 + k) % num_slots for k in range(top_k)], device=device)
                    for r in range(rows)
                ]
            ).to(torch.int64)
            wts = torch.softmax(
                torch.randn((rows, top_k), device=device, dtype=torch.float32), dim=-1
            ).to(dtype)
            prepared = prep_moe(x, weights)
            out = call_moe(prepared, weights, ids, wts)
            ref = reference_for_weights(x, weights, ids, wts).to(device)
            assert_matches_reference(out, ref, weight_format="convrot_trellis", dtype=dtype)

    # Verify torch.compile(fullgraph=True, dynamic=True) and CUDA graph replay on sparse M=4,
    # and confirm the SM80+ Gluon W8A8 GEMV runs without a separate fill kernel before bucketing.
    weights_graph = make_trellis_moe_weights(
        32,
        hidden,
        inter,
        group_size=64,
        up_block_size=256,
        down_block_size=256,
        code_bits=4.0,
        dtype=dtype,
        device=device,
        seed=1460,
    )
    x4 = torch.randn((4, hidden), device=device, dtype=dtype)
    ids4 = torch.stack([torch.randperm(32, device=device)[:4] for _ in range(4)]).to(torch.int64)
    wts4 = torch.full((4, 4), 0.25, device=device, dtype=dtype)
    prep4 = prep_moe(x4, weights_graph)
    ref4 = reference_for_weights(x4, weights_graph, ids4, wts4).to(device)

    compiled_fn = torch.compile(
        lambda a, i, w: call_moe(a, weights_graph, i, w),
        fullgraph=True,
        dynamic=True,
    )
    out_compiled = compiled_fn(x4, ids4, wts4)
    assert_matches_reference(out_compiled, ref4, weight_format="convrot_trellis", dtype=dtype)

    out_graph = torch.empty_like(x4)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        call_moe(prep4, weights_graph, ids4, wts4, out=out_graph)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        call_moe(prep4, weights_graph, ids4, wts4, out=out_graph)
    out_graph.zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert_matches_reference(out_graph, ref4, weight_format="convrot_trellis", dtype=dtype)

    if sm80_plus_available():
        _, launches = record_triton_launches(
            lambda: call_moe(prep4, weights_graph, ids4, wts4, out=out_graph)
        )
        assert launches == [
            "moe_bucket_tokens_kernel",
            "moe_trellis_dp4a_w8a8_gemv_nvidia_kernel",
            "moe_int8_activate_quant_kernel",
            "moe_trellis_dp4a_w8a8_gemv_nvidia_kernel",
            "moe_m1_weighted_reduce_kernel",
        ]


def _make_uniform_3d_trellis_pair(
    num_slots: int,
    hidden: int,
    inter: int,
    *,
    block_size: int,
    bpb: int,
    strided_slab: bool = False,
    seed: int = 76650,
) -> tuple[ConvRotTrellisTensor, ConvRotTrellisTensor, ConvRotTrellisTensor, ConvRotTrellisTensor]:
    """Return ``(gu_u, dn_u, gu_v, dn_v)`` with identical bytes in uniform vs variable storage."""
    gen = torch.Generator().manual_seed(seed)

    def _build(out_f: int, in_f: int) -> tuple[ConvRotTrellisTensor, ConvRotTrellisTensor]:
        u_w = make_trellis_3d(
            num_slots,
            out_f,
            in_f,
            block_size=block_size,
            group_size=64,
            dtype=torch.bfloat16,
            device="cuda",
            bytes_per_block=bpb,
            uniform_3d=True,
            generator=gen,
        )
        v_w = uniform_to_variable(u_w)
        if strided_slab:
            tensors, meta = u_w.as_storage()
            bs_3d = tensors["bitstreams"]
            row_bytes = int(bs_3d.shape[2])
            pad = (8 if block_size == 256 else 4) * 3
            slab = torch.randint(
                0, 256, (num_slots, out_f * row_bytes + pad), dtype=torch.uint8, device="cuda"
            )
            bs_view = slab[:, : out_f * row_bytes].view(num_slots, out_f, row_bytes)
            bs_view.copy_(bs_3d)
            u_w = ConvRotTrellisTensor.from_storage({**tensors, "bitstreams": bs_view}, meta)
        return u_w, v_w

    gu_u, gu_v = _build(2 * inter, hidden)
    dn_u, dn_v = _build(hidden, inter)
    return gu_u, dn_u, gu_v, dn_v


@REQUIRE_MOE_GPU
@pytest.mark.parametrize("strided_slab", [False, True], ids=["contiguous", "strided-1dma-slab"])
@pytest.mark.parametrize(
    ("block_size", "bpb", "rows", "top_k"),
    [
        (256, 112, 1, 4),
        (256, 112, 4, 2),
        (256, 112, 64, 2),
        (128, 56, 4, 2),
        (32, 16, 32, 2),
    ],
    ids=["m1-bs256", "m4-batched-bs256", "m64-prefill-bs256", "m4-bs128", "m32-bs32-scratch"],
)
def test_gpu_uniform_3d_moe_contiguous_strided_mixed_and_compile(
    strided_slab: bool,
    block_size: int,
    bpb: int,
    rows: int,
    top_k: int,
) -> None:
    """Verify native 3-D uniform MoE (contiguous, outer-strided slab, mixed) across all regimes."""
    torch.manual_seed(76660 + rows + block_size)
    num_slots, hidden, inter = 6, 256, 256
    gu_u, dn_u, gu_v, dn_v = _make_uniform_3d_trellis_pair(
        num_slots,
        hidden,
        inter,
        block_size=block_size,
        bpb=bpb,
        strided_slab=strided_slab,
        seed=76661 + rows + block_size + int(strided_slab),
    )
    assert gu_u.row_offsets is None
    assert gu_u.slot_offsets is None
    assert dn_u.row_offsets is None
    assert dn_u.slot_offsets is None
    if strided_slab:
        assert not gu_u.bitstreams.is_contiguous()
        assert not dn_u.bitstreams.is_contiguous()

    x = torch.randn((rows, hidden), device="cuda", dtype=torch.bfloat16) * 0.1
    ids = torch.randint(0, num_slots, (rows, top_k), device="cuda", dtype=torch.int64)
    wts = torch.softmax(torch.randn((rows, top_k), device="cuda"), dim=-1).to(torch.bfloat16)

    with torch.inference_mode():
        ref = moe_ffn(x, gu_v, dn_v, ids, wts)
        out_u, launches = record_triton_launches(lambda: moe_ffn(x, gu_u, dn_u, ids, wts))
        torch.testing.assert_close(out_u, ref, rtol=0, atol=0)
        if block_size >= 128 and (sm80_plus_available() or rdna4_available()):
            assert any("trellis" in name for name in launches), launches

        # Mixed projections: gate_up uniform + down variable-row, and vice versa.
        torch.testing.assert_close(moe_ffn(x, gu_u, dn_v, ids, wts), ref, rtol=0, atol=0)
        torch.testing.assert_close(moe_ffn(x, gu_v, dn_u, ids, wts), ref, rtol=0, atol=0)

        # In-place accumulate (moe_ffn_).
        acc_u = torch.full_like(x, 0.25)
        acc_v = acc_u.clone()
        moe_ffn(x, gu_u, dn_u, ids, wts, out=acc_u, accumulate=True)
        moe_ffn(x, gu_v, dn_v, ids, wts, out=acc_v, accumulate=True)
        torch.testing.assert_close(acc_u, acc_v, rtol=0, atol=0)

        # torch.compile(fullgraph=True, dynamic=True) on uniform 3-D MoE.
        if rows in (1, 4, 64) and block_size == 256:
            compiled_moe = torch.compile(
                lambda inp, i, w: moe_ffn(inp, gu_u, dn_u, i, w),
                fullgraph=True,
                dynamic=True,
            )
            torch.testing.assert_close(compiled_moe(x, ids, wts), ref, rtol=0, atol=0)
