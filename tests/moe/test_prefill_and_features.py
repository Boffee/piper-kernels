"""GPU prefill and multi-format feature tests (SwiGLU, opcheck, strided slabs, reduce) for MoE."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch
from _accelerators import rdna4_available, sm80_plus_available
from _triton_inspection import record_triton_launches
from torch._dynamo.testing import CompileCounter, CompileCounterWithBackend

from piper_kernels.ops import Activation, GraphWorkspace, moe_ffn

from ._helpers import (
    MOE_GPU_AVAILABLE,
    REQUIRE_CUDA_GPU,
    REQUIRE_MOE_GPU,
    REQUIRE_MULTI_MOE_GPU,
    MoEFixture,
    MoEFormat,
    assert_matches_reference,
    call_moe,
    decode_trellis_moe_weights_to_int8,
    make_dense_weights,
    make_moe_weights,
    make_trellis_moe_weights,
    prep_moe,
    reference_for_weights,
    wrap_in_interleaved_slab,
)

pytestmark = pytest.mark.gpu


@REQUIRE_MOE_GPU
def test_gpu_prefill_matches_reference() -> None:
    weight_format: MoEFormat = "convrot_int8"
    group_size = 64
    torch.manual_seed(800 + group_size)
    # 1. Dense regime (avg_m >= 20 > 16) across dtypes and activations.
    for activation_fn, up_first in (("swiglu", False), ("swiglu", True), ("gelu_tanh", False)):
        for dtype in (torch.float16, torch.bfloat16):
            w_dense = make_moe_weights(
                2,
                256,
                256,
                weight_format=weight_format,
                group_size=group_size,
                activation_fn=activation_fn,
                up_first=up_first,
                dtype=dtype,
                device="cuda",
                seed=810 + group_size + int(up_first),
            )
            x = torch.randn((24, 256), device="cuda", dtype=dtype)
            ids = torch.randint(0, 2, (24, 2), device="cuda", dtype=torch.int64)
            wts = torch.rand((24, 2), device="cuda", dtype=dtype) + 0.1
            assert_matches_reference(
                call_moe(x, w_dense, ids, wts),
                reference_for_weights(x, w_dense, ids, wts),
                weight_format=weight_format,
                dtype=dtype,
            )

    # 2. Sparse regime (avg_m = 9 <= 16) across 8 slots.
    w_sparse = make_moe_weights(
        8,
        256,
        256,
        weight_format=weight_format,
        group_size=group_size,
        dtype=torch.bfloat16,
        device="cuda",
        seed=820 + group_size,
    )
    x_sp = torch.randn((36, 256), device="cuda", dtype=torch.bfloat16)
    ids_sp = torch.randint(0, 8, (36, 2), device="cuda", dtype=torch.int64)
    wts_sp = torch.rand((36, 2), device="cuda", dtype=torch.bfloat16) + 0.1
    assert_matches_reference(
        call_moe(x_sp, w_sparse, ids_sp, wts_sp),
        reference_for_weights(x_sp, w_sparse, ids_sp, wts_sp),
        weight_format=weight_format,
        dtype=torch.bfloat16,
    )

    # 3-D [B, T, H] input + int32 routing + active_slots_hint switching sparse (9) -> dense (18).
    x_3d = x_sp.view(3, 12, 256)
    ids_32 = torch.randint(0, 10, (3, 12, 2), device="cuda", dtype=torch.int32)
    wts_3d = wts_sp.view(3, 12, 2)
    slot_map_32 = torch.tensor([3, -1, 0, 5, -1, 2, 7, 1, 4, 6], device="cuda", dtype=torch.int32)
    res_3d = call_moe(
        x_3d, w_sparse, ids_32, wts_3d, expert_to_slot=slot_map_32, active_slots_hint=4
    )
    assert res_3d.shape == (3, 12, 256)
    assert_matches_reference(
        res_3d,
        reference_for_weights(x_3d, w_sparse, ids_32, wts_3d, expert_to_slot=slot_map_32),
        weight_format=weight_format,
        dtype=torch.bfloat16,
    )

    # 3. FP32 logical dtype.
    w_f32 = make_moe_weights(
        2,
        256,
        256,
        weight_format=weight_format,
        group_size=group_size,
        dtype=torch.float32,
        device="cuda",
        seed=830 + group_size,
    )
    x_f32 = torch.randn((20, 256), device="cuda", dtype=torch.float32)
    ids_f32 = torch.randint(0, 2, (20, 2), device="cuda", dtype=torch.int64)
    wts_f32 = torch.rand((20, 2), device="cuda", dtype=torch.float32) + 0.1
    assert_matches_reference(
        call_moe(x_f32, w_f32, ids_f32, wts_f32),
        reference_for_weights(x_f32, w_f32, ids_f32, wts_f32),
        weight_format=weight_format,
        dtype=torch.float32,
    )


def _assert_prefill_launch_counts(launches: list[str]) -> None:
    for k_name in (
        "moe_prefill_bucket_count_kernel",
        "moe_prefill_bucket_scatter_kernel",
        "moe_m1_weighted_reduce_kernel",
    ):
        assert launches.count(k_name) == 1
    assert launches.count("moe_int8_grouped_gemm_kernel") == 2
    assert "moe_int8_gemv_kernel" not in launches


@REQUIRE_MOE_GPU
def test_gpu_prefill_skew_tails_waves_and_launches() -> None:
    weight_format: MoEFormat = "convrot_int8"
    group_size = 64
    torch.manual_seed(850 + group_size)
    w = make_moe_weights(
        3,
        256,
        256,
        weight_format=weight_format,
        group_size=group_size,
        dtype=torch.bfloat16,
        device="cuda",
        seed=855 + group_size,
    )
    # 1. Single-slot heavy skew (> block_m hits on one slot) + duplicate topk_ids + launches.
    x_skew = torch.randn((72, 256), device="cuda", dtype=torch.bfloat16)
    ids_skew = torch.ones((72, 2), device="cuda", dtype=torch.int64)
    wts_skew = torch.rand((72, 2), device="cuda", dtype=torch.bfloat16) + 0.1
    actual_skew, launches = record_triton_launches(
        lambda: call_moe(
            x_skew, w, ids_skew, wts_skew, expert_to_slot=torch.tensor([1, 2, 0], device="cuda")
        )
    )
    _assert_prefill_launch_counts(launches)
    assert_matches_reference(
        actual_skew,
        reference_for_weights(
            x_skew, w, ids_skew, wts_skew, expert_to_slot=torch.tensor([1, 2, 0], device="cuda")
        ),
        weight_format=weight_format,
        dtype=torch.bfloat16,
    )

    # 2. Mixed hit / all-miss rows preserving -0.0 and padded NaN guard columns + two-wave out=x.
    backing = torch.full((24, 272), float("nan"), device="cuda", dtype=torch.bfloat16)
    out_view = backing[:, :256]
    out_view.fill_(-0.0)
    slot_map = torch.tensor([2, -1, 0, -1], device="cuda", dtype=torch.int64)
    ids_mix = torch.randint(0, 4, (24, 3), device="cuda", dtype=torch.int64)
    ids_mix[1::3] = torch.tensor([1, 3, 99], device="cuda", dtype=torch.int64)
    ids_mix[2::6] = torch.tensor([-1, 1, -2], device="cuda", dtype=torch.int64)
    wts_mix = torch.rand((24, 3), device="cuda", dtype=torch.bfloat16) + 0.1
    x_mix = torch.randn((24, 256), device="cuda", dtype=torch.bfloat16)
    expected_mix = reference_for_weights(
        x_mix, w, ids_mix, wts_mix, expert_to_slot=slot_map, out=out_view, accumulate=True
    )
    actual_mix = call_moe(
        x_mix, w, ids_mix, wts_mix, expert_to_slot=slot_map, out=out_view, accumulate=True
    )
    assert actual_mix is out_view
    assert torch.isnan(backing[:, 256:]).all()
    all_miss_rows = [r for r in range(24) if r % 3 == 1 or r % 6 == 2]
    hit_rows = [r for r in range(24) if r not in all_miss_rows]
    assert torch.signbit(actual_mix[all_miss_rows]).all()
    assert_matches_reference(
        actual_mix[hit_rows],
        expected_mix[hit_rows],
        weight_format=weight_format,
        dtype=torch.bfloat16,
    )

    x_wave = x_mix.clone()
    prep = prep_moe(x_wave, w)
    slot_w0 = torch.tensor([0, -1, 1, -1], device="cuda", dtype=torch.int64)
    slot_w1 = torch.tensor([-1, 0, -1, 2], device="cuda", dtype=torch.int64)
    exp_w0 = reference_for_weights(
        x_wave, w, ids_mix, wts_mix, expert_to_slot=slot_w0, out=x_wave, accumulate=True
    )
    exp_w1 = reference_for_weights(
        x_wave,
        w,
        ids_mix,
        wts_mix,
        expert_to_slot=slot_w1,
        prepared=prep,
        out=exp_w0,
        accumulate=True,
    )
    call_moe(
        prep,
        w,
        ids_mix,
        wts_mix,
        expert_to_slot=slot_w0,
        out=x_wave,
        accumulate=True,
    )
    assert (
        call_moe(
            prep,
            w,
            ids_mix,
            wts_mix,
            expert_to_slot=slot_w1,
            out=x_wave,
            accumulate=True,
        )
        is x_wave
    )
    assert_matches_reference(x_wave, exp_w1, weight_format=weight_format, dtype=torch.bfloat16)

    x_alias = x_mix.clone()
    exp_alias = reference_for_weights(
        x_alias, w, ids_mix, wts_mix, expert_to_slot=slot_map, out=x_alias, accumulate=True
    )
    assert (
        call_moe(
            x_alias, w, ids_mix, wts_mix, expert_to_slot=slot_map, out=x_alias, accumulate=True
        )
        is x_alias
    )
    assert_matches_reference(x_alias, exp_alias, weight_format=weight_format, dtype=torch.bfloat16)

    # 3. Unaligned N/K tails at M=32 (group_size=16).
    for h_tail, i_tail in ((80, 80), (144, 112)):
        w_tail = make_moe_weights(
            2,
            h_tail,
            i_tail,
            weight_format=weight_format,
            group_size=16 if group_size > 0 else 0,
            up_first=False,
            dtype=torch.bfloat16,
            device="cuda",
            seed=870 + h_tail,
        )
        x_t = torch.randn((32, h_tail), device="cuda", dtype=torch.bfloat16)
        ids_t = torch.randint(0, 2, (32, 2), device="cuda", dtype=torch.int64)
        wts_t = torch.rand((32, 2), device="cuda", dtype=torch.bfloat16) + 0.1
        assert_matches_reference(
            call_moe(x_t, w_tail, ids_t, wts_t),
            reference_for_weights(x_t, w_tail, ids_t, wts_t),
            weight_format=weight_format,
            dtype=torch.bfloat16,
        )


@REQUIRE_MOE_GPU
def test_gpu_prefill_multichunk() -> None:
    weight_format: MoEFormat = "convrot_int8"
    group_size = 256
    # Natural multi-chunk prefill (M=600, top_k=64, H=4096, I=1024 exceeds 512 MiB workspace).
    torch.manual_seed(890 + group_size)
    w_mc = make_moe_weights(
        2,
        4096,
        1024,
        weight_format=weight_format,
        group_size=group_size,
        dtype=torch.bfloat16,
        device="cuda",
        seed=890 + group_size,
    )
    x_mc = torch.randn((600, 4096), device="cuda", dtype=torch.bfloat16)
    ids_mc = torch.randint(0, 2, (600, 64), device="cuda", dtype=torch.int64)
    ids_mc[186] = -1
    ids_mc[550] = -1
    wts_mc = torch.full((600, 64), 1.0 / 64.0, device="cuda", dtype=torch.bfloat16)
    backing = torch.full((600, 4112), float("nan"), device="cuda", dtype=torch.bfloat16)
    out_mc = backing[:, :4096]
    out_mc.fill_(0.25)
    res_mc, launches = record_triton_launches(
        lambda x_mc=x_mc, w_mc=w_mc, ids_mc=ids_mc, wts_mc=wts_mc, out_mc=out_mc: call_moe(
            x_mc, w_mc, ids_mc, wts_mc, out=out_mc, accumulate=True
        )
    )
    assert res_mc is out_mc
    assert torch.isnan(backing[:, 4096:]).all()
    assert torch.all(res_mc[186] == 0.25)
    assert torch.all(res_mc[550] == 0.25)
    assert launches.count("moe_prefill_bucket_count_kernel") >= 2
    assert launches.count("moe_m1_weighted_reduce_kernel") >= 2

    sample_rows = [0, 185, 480, 549, 599]
    sample_out = torch.full((len(sample_rows), 4096), 0.25, dtype=torch.bfloat16)
    expected_sample = reference_for_weights(
        x_mc[sample_rows],
        w_mc,
        ids_mc[sample_rows],
        wts_mc[sample_rows],
        out=sample_out,
        accumulate=True,
    )
    assert_matches_reference(
        res_mc[sample_rows], expected_sample, weight_format=weight_format, dtype=torch.bfloat16
    )


@REQUIRE_MOE_GPU
def test_gpu_prefill_cuda_graph_replay() -> None:
    weight_format: MoEFormat = "convrot_int8"
    group_size = 64
    torch.manual_seed(900 + group_size)
    weights = make_moe_weights(
        4,
        256,
        256,
        weight_format=weight_format,
        group_size=group_size,
        dtype=torch.bfloat16,
        device="cuda",
        seed=905 + group_size,
    )
    x_buf = torch.randn((64, 256), device="cuda", dtype=torch.bfloat16)
    ids_buf = torch.randint(0, 4, (64, 2), device="cuda", dtype=torch.int64)
    wts_buf = torch.rand((64, 2), device="cuda", dtype=torch.bfloat16) + 0.1
    slot_map_buf = torch.tensor([1, 2, -1, 0], device="cuda", dtype=torch.int64)
    out_buf = torch.full((64, 256), 0.25, device="cuda", dtype=torch.bfloat16)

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
            torch.randint(0, 4, (64, 2), device="cuda", dtype=torch.int64),
            torch.tensor([3, 0, -1, 1], device="cuda", dtype=torch.int64),
        ),
        (
            torch.zeros((64, 2), device="cuda", dtype=torch.int64),
            torch.tensor([2, -1, -1, -1], device="cuda", dtype=torch.int64),
        ),
        (
            torch.randint(0, 4, (64, 2), device="cuda", dtype=torch.int64),
            torch.full((4,), -1, device="cuda", dtype=torch.int64),
        ),
    ]
    for new_ids, new_slots in patterns:
        x_buf.normal_()
        ids_buf.copy_(new_ids)
        slot_map_buf.copy_(new_slots)
        out_buf.fill_(0.5)
        expected = reference_for_weights(
            x_buf,
            weights,
            ids_buf,
            wts_buf,
            expert_to_slot=slot_map_buf,
            out=out_buf,
            accumulate=True,
        )
        graph.replay()
        assert_matches_reference(
            out_buf, expected, weight_format=weight_format, dtype=torch.bfloat16
        )


@REQUIRE_MOE_GPU
def test_gpu_prefill_compile_dynamic_all_regimes() -> None:
    weight_format: MoEFormat = "convrot_int8"
    group_size = 64
    torch.manual_seed(920 + group_size)
    weights = make_moe_weights(
        4,
        256,
        256,
        weight_format=weight_format,
        group_size=group_size,
        dtype=torch.bfloat16,
        device="cuda",
        seed=925 + group_size,
    )
    slot_map = torch.tensor([2, -1, 0, 3], device="cuda", dtype=torch.int64)
    rtol = 1e-3 if weight_format != "convrot_int8" else 1e-2
    atol = 1e-3 if weight_format != "convrot_int8" else 1e-2

    def run_fn(
        inp: torch.Tensor,
        r_ids: torch.Tensor,
        r_wts: torch.Tensor,
        out_buf: torch.Tensor,
        hint: int,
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
            active_slots_hint=hint,
        )

    torch._dynamo.reset()
    counter = CompileCounter()
    counted = torch.compile(run_fn, fullgraph=True, dynamic=True, backend=counter)
    with torch.inference_mode():
        # Exclude rows=1 from frame_count == 1 (PyTorch Dynamo's 0/1 static specialization).
        for rows in (3, 8, 32, 128):
            x_c = torch.randn((rows, 256), device="cuda", dtype=torch.bfloat16)
            ids_c = torch.randint(0, 4, (rows, 2), device="cuda", dtype=torch.int64)
            wts_c = torch.rand((rows, 2), device="cuda", dtype=torch.bfloat16) + 0.1
            out_c = torch.ones_like(x_c)
            counted(x_c, ids_c, wts_c, out_c, 2)
    assert counter.frame_count == 1

    torch._dynamo.reset()
    compiled = torch.compile(run_fn, fullgraph=True, dynamic=True)
    with torch.inference_mode():
        for rows in (3, 8, 32, 128, 1):
            x_d = torch.randn((rows, 256), device="cuda", dtype=torch.bfloat16)
            ids_d = torch.randint(0, 4, (rows, 2), device="cuda", dtype=torch.int64)
            wts_d = torch.rand((rows, 2), device="cuda", dtype=torch.bfloat16) + 0.1
            out_eager = torch.ones_like(x_d)
            out_comp = out_eager.clone()
            run_fn(x_d, ids_d, wts_d, out_eager, 2)
            compiled(x_d, ids_d, wts_d, out_comp, 2)
            torch.testing.assert_close(out_comp, out_eager, rtol=rtol, atol=atol)


@REQUIRE_MULTI_MOE_GPU
def test_gpu_prefill_noncurrent_device() -> None:
    torch.manual_seed(950)
    with torch.cuda.device(0):
        target_device = torch.device("cuda", 1)
        x_d1 = torch.randn((32, 256), device=target_device, dtype=torch.bfloat16)
        ids_d1 = torch.randint(0, 2, (32, 2), device=target_device, dtype=torch.int64)
        wts_d1 = torch.rand((32, 2), device=target_device, dtype=torch.bfloat16) + 0.1
        w_d1 = make_moe_weights(
            2,
            256,
            256,
            weight_format="convrot_int8",
            group_size=64,
            dtype=torch.bfloat16,
            device=target_device,
            seed=1014,
        )
        prepared = prep_moe(x_d1, w_d1)
        assert torch.cuda.current_device() == 0
        assert prepared.data.device == target_device
        actual = call_moe(prepared, w_d1, ids_d1, wts_d1)
        assert torch.cuda.current_device() == 0
        assert actual.device == target_device
        expected = reference_for_weights(x_d1, w_d1, ids_d1, wts_d1)
        assert_matches_reference(
            actual, expected, weight_format="convrot_int8", dtype=torch.bfloat16
        )


@REQUIRE_MOE_GPU
@pytest.mark.parametrize(
    ("weight_format", "group_size"),
    [
        ("convrot_int8", 64),
        ("convrot_trellis", 64),
    ],
)
@pytest.mark.parametrize("rows", [1, 4, 64])
@pytest.mark.parametrize("up_first", [False, True])
def test_gpu_swiglu_clamped_parity_all_formats_and_regimes(
    weight_format: MoEFormat,
    group_size: int,
    rows: int,
    up_first: bool,
) -> None:
    if weight_format == "convrot_int8" and not MOE_GPU_AVAILABLE:
        pytest.skip("requires INT8 GPU MoE backend")

    torch.manual_seed(1200 + rows + group_size + int(up_first))
    num_slots, hidden_size, inter_size, top_k = 3, 256, 256, 2
    gate_bound, up_bound = 0.75, 1.25
    weights = make_moe_weights(
        num_slots,
        hidden_size,
        inter_size,
        weight_format=weight_format,
        group_size=group_size,
        activation_fn="swiglu",
        up_first=up_first,
        gate_bound=gate_bound,
        up_bound=up_bound,
        dtype=torch.bfloat16,
        device="cuda",
        seed=1210 + rows + int(up_first),
    )
    # Input scale 2.5 pushes mid strongly past both +L and -L on gate and up.
    x = torch.randn((rows, hidden_size), device="cuda", dtype=torch.bfloat16) * 2.5
    ids = torch.randint(0, num_slots, (rows, top_k), device="cuda", dtype=torch.int64)
    wts = torch.softmax(torch.randn((rows, top_k), device="cuda"), dim=-1).to(torch.bfloat16)

    actual = call_moe(x, weights, ids, wts)
    if weight_format == "convrot_trellis" and (
        rows >= 17 or rdna4_available() or sm80_plus_available()
    ):
        # ConvRot Trellis executes via W8A8 (all batch sizes on SM80+/RDNA4; prefill elsewhere).
        int8_equiv = decode_trellis_moe_weights_to_int8(weights)
        expected = reference_for_weights(x, int8_equiv, ids, wts)
        assert_matches_reference(
            actual, expected, weight_format="convrot_int8", dtype=torch.bfloat16
        )
    else:
        expected = reference_for_weights(x, weights, ids, wts)
        assert_matches_reference(
            actual, expected, weight_format=weight_format, dtype=torch.bfloat16
        )

    # Confirm clamp materially altered output relative to unclamped swiglu.
    unclamped = MoEFixture.from_quantized(
        weights.gate_up_qdata,
        weights.gate_up_scale,
        weights.down_qdata,
        weights.down_scale,
        logical_dtype=weights.logical_dtype,
        group_size=weights.group_size,
        activation_fn="swiglu",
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
    out_unclamped = call_moe(x, unclamped, ids, wts)
    assert float((actual.float() - out_unclamped.float()).abs().max().item()) > 0.5

    # Verify prepare_input reuse matches direct execution.
    prep = prep_moe(x, weights)
    actual_prep = call_moe(prep, weights, ids, wts)
    torch.testing.assert_close(actual_prep, actual, rtol=1e-3, atol=1e-3)


def _assert_moe_custom_ops_pass_opcheck(device: str) -> None:
    w = make_moe_weights(
        3,
        64,
        64,
        weight_format="convrot_int8",
        group_size=16,
        activation_fn="swiglu",
        up_first=False,
        gate_bound=3.0,
        up_bound=4.0,
        dtype=torch.bfloat16,
        device=device,
        seed=1330,
    )
    x = torch.randn((3, 64), device=device, dtype=torch.bfloat16)
    ids = torch.tensor([[0, 1], [1, 2], [2, 0]], device=device, dtype=torch.int32)
    wts = torch.tensor([[0.6, 0.4], [0.5, 0.5], [0.7, 0.3]], device=device, dtype=torch.float32)
    base_args = (x, ids, wts, w.gate_up_qdata, w.gate_up_scale, w.down_qdata, w.down_scale)
    min_kwargs = {"group_size": w.group_size}
    full_kwargs = {
        "group_size": w.group_size,
        "activation": "swiglu",
        "up_first": False,
        "active_slots_hint": 2,
        "act_params": [3.0, 4.0, 1.0, 0.0],
    }
    for kwargs in (min_kwargs, full_kwargs):
        res = torch.library.opcheck(torch.ops.piper_kernels.moe_ffn.default, base_args, kwargs)
        assert set(res.values()) == {"SUCCESS"}
        out = torch.zeros_like(x)
        res_inplace = torch.library.opcheck(
            torch.ops.piper_kernels.moe_ffn_.default,
            (*base_args, out),
            {**kwargs, "accumulate": True},
        )
        assert set(res_inplace.values()) == {"SUCCESS"}

    prep_int8 = prep_moe(x, w)
    assert prep_int8.scale is not None
    prep_base = (
        prep_int8.data,
        ids,
        wts,
        w.gate_up_qdata,
        w.gate_up_scale,
        w.down_qdata,
        w.down_scale,
    )
    prep_kwargs = {
        **full_kwargs,
        "prepared_scale": prep_int8.scale,
        "logical_dtype": x.dtype,
    }
    res_prep = torch.library.opcheck(
        torch.ops.piper_kernels.moe_ffn.default, prep_base, prep_kwargs
    )
    assert set(res_prep.values()) == {"SUCCESS"}
    res_prep_in = torch.library.opcheck(
        torch.ops.piper_kernels.moe_ffn_.default,
        (*prep_base, torch.zeros_like(x)),
        {**prep_kwargs, "accumulate": True},
    )
    assert set(res_prep_in.values()) == {"SUCCESS"}


@REQUIRE_MOE_GPU
def test_gpu_moe_custom_ops_pass_opcheck() -> None:
    _assert_moe_custom_ops_pass_opcheck("cuda")


@REQUIRE_MOE_GPU
def test_gpu_stride0_slab_parity_all_formats_and_cudagraph() -> None:
    torch.manual_seed(1420)
    device = torch.device("cuda")
    num_slots, hidden, inter = 6, 128, 64
    slot_map = torch.tensor([0, -1, 1, 2, -1, 3, 4, 5], device=device, dtype=torch.int64)
    gu_hp, dn_hp = make_dense_weights(
        num_slots, hidden, inter, dtype=torch.bfloat16, device=device, seed=1421
    )

    cases: list[tuple[str, MoEFixture]] = [
        ("int8", MoEFixture.from_hp(gu_hp, dn_hp, weight_format="convrot_int8", group_size=64)),
        (
            "trellis_var1d_slab",
            make_trellis_moe_weights(
                num_slots,
                hidden,
                inter,
                group_size=64,
                device=device,
                up_block_size=64,
                down_block_size=64,
                seed=1423,
            ),
        ),
        (
            "trellis_fallback_bs32",
            make_trellis_moe_weights(
                num_slots,
                96,
                96,
                group_size=16,
                device=device,
                up_block_size=32,
                down_block_size=32,
                seed=1425,
            ),
        ),
    ]

    for label, w_contig in cases:
        _slab, w_slab = wrap_in_interleaved_slab(w_contig)
        h_dim = w_contig.hidden_size
        for rows in (1, 4, 40):
            x = torch.randn((rows, h_dim), device=device, dtype=torch.bfloat16)
            ids = torch.randint(0, slot_map.shape[0], (rows, 2), device=device, dtype=torch.int64)
            wts = torch.softmax(
                torch.randn((rows, 2), device=device, dtype=torch.float32), dim=-1
            ).to(torch.bfloat16)
            y_c = call_moe(x, w_contig, ids, wts, expert_to_slot=slot_map)
            y_s = call_moe(x, w_slab, ids, wts, expert_to_slot=slot_map)
            assert torch.equal(y_c, y_s), f"slab parity mismatch for {label} rows={rows}"

            out_c = torch.randn_like(x)
            out_s = out_c.clone()
            call_moe(x, w_contig, ids, wts, expert_to_slot=slot_map, out=out_c, accumulate=True)
            call_moe(x, w_slab, ids, wts, expert_to_slot=slot_map, out=out_s, accumulate=True)
            assert torch.equal(out_c, out_s), f"slab accumulate mismatch for {label} rows={rows}"

        if label in ("int8", "trellis_var1d_slab"):
            for rows in (1, 24):
                x_buf = torch.randn((rows, h_dim), device=device, dtype=torch.bfloat16)
                ids_buf = torch.randint(
                    0, slot_map.shape[0], (rows, 2), device=device, dtype=torch.int64
                )
                wts_buf = torch.full((rows, 2), 0.5, device=device, dtype=torch.bfloat16)
                out_buf = torch.empty_like(x_buf)
                call_moe(x_buf, w_slab, ids_buf, wts_buf, expert_to_slot=slot_map, out=out_buf)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    call_moe(x_buf, w_slab, ids_buf, wts_buf, expert_to_slot=slot_map, out=out_buf)
                x_buf.copy_(torch.randn_like(x_buf))
                graph.replay()
                torch.cuda.synchronize()
                expected = call_moe(x_buf, w_contig, ids_buf, wts_buf, expert_to_slot=slot_map)
                assert torch.equal(out_buf, expected)


@REQUIRE_MOE_GPU
@pytest.mark.parametrize("weight_format", ["convrot_int8", "convrot_trellis"])
def test_gpu_vectorized_weighted_reduce_topk_edge_cases(weight_format: MoEFormat) -> None:
    torch.manual_seed(1440)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    num_slots = 18
    hidden, inter = 256, 256
    weights = make_moe_weights(
        num_slots,
        hidden,
        inter,
        weight_format=weight_format,
        group_size=64,
        dtype=dtype,
        device=device,
        seed=1441,
    )
    slot_map = torch.tensor(
        [i if i % 3 != 1 else -1 for i in range(num_slots + 4)],
        device=device,
        dtype=torch.int64,
    )

    for rows in (1, 4):
        x = torch.randn((rows, hidden), device=device, dtype=dtype)
        prepared = prep_moe(x, weights)
        for top_k in (1, 3, 8, 17):
            ids = torch.stack(
                [torch.randperm(slot_map.shape[0], device=device)[:top_k] for _ in range(rows)]
            ).to(torch.int64)
            wts = torch.softmax(
                torch.randn((rows, top_k), device=device, dtype=torch.float32), dim=-1
            ).to(dtype)
            # Inject NaN router weight on miss lanes to verify masked loads skip misses cleanly.
            is_miss = slot_map[ids] < 0
            wts_with_nan = torch.where(is_miss, torch.full_like(wts, float("nan")), wts)
            wts_ref = torch.where(is_miss, torch.zeros_like(wts), wts)

            init = torch.randn((rows, hidden), device=device, dtype=dtype)
            out = init.clone()
            call_moe(
                prepared,
                weights,
                ids,
                wts_with_nan,
                expert_to_slot=slot_map,
                out=out,
                accumulate=True,
            )
            ref = reference_for_weights(
                x,
                weights,
                ids,
                wts_ref,
                expert_to_slot=slot_map,
                out=init.clone(),
                accumulate=True,
            ).to(device)
            assert_matches_reference(out, ref, weight_format=weight_format, dtype=dtype)

            # All-miss with accumulate=True preserves -0.0 bit-for-bit.
            miss_ids = torch.full((rows, top_k), 1, device=device, dtype=torch.int64)
            sentinel = torch.full((rows, hidden), -0.0, device=device, dtype=dtype)
            call_moe(
                prepared,
                weights,
                miss_ids,
                torch.full((rows, top_k), float("nan"), device=device, dtype=dtype),
                expert_to_slot=slot_map,
                out=sentinel,
                accumulate=True,
            )
            assert torch.signbit(sentinel).all()


@REQUIRE_MOE_GPU
@pytest.mark.parametrize(
    ("weight_format", "group_size"),
    [("unquantized", 0), ("convrot_int8", 64), ("convrot_trellis", 64)],
)
@pytest.mark.parametrize("rows", [1, 4, 64])
@pytest.mark.parametrize("up_first", [False, True])
def test_gpu_parameterized_swiglu_moe_parity_all_formats_and_regimes(
    weight_format: MoEFormat,
    group_size: int,
    rows: int,
    up_first: bool,
) -> None:
    if weight_format == "convrot_int8" and not MOE_GPU_AVAILABLE:
        pytest.skip("requires INT8 GPU MoE backend")

    torch.manual_seed(1750 + rows + group_size + int(up_first))
    num_slots, hidden_size, inter_size, top_k = 3, 256, 256, 2
    base_weights = make_moe_weights(
        num_slots,
        hidden_size,
        inter_size,
        weight_format=weight_format,
        group_size=group_size,
        activation_fn="swiglu",
        up_first=up_first,
        gate_bound=7.0,
        up_bound=7.0,
        gate_alpha=1.702,
        up_bias=1.0,
        dtype=torch.bfloat16,
        device="cuda",
        seed=1760 + rows + int(up_first),
    )
    x = torch.randn((rows, hidden_size), device="cuda", dtype=torch.bfloat16) * 3.0
    ids = torch.randint(0, num_slots, (rows, top_k), device="cuda", dtype=torch.int64)
    wts = torch.softmax(torch.randn((rows, top_k), device="cuda"), dim=-1).to(torch.bfloat16)
    trellis_as_int8 = weight_format == "convrot_trellis" and (
        rows >= 17 or rdna4_available() or sm80_plus_available()
    )

    def _check(w: MoEFixture) -> torch.Tensor:
        actual = call_moe(x, w, ids, wts)
        ref_w = decode_trellis_moe_weights_to_int8(w) if trellis_as_int8 else w
        ref_fmt: MoEFormat = "convrot_int8" if trellis_as_int8 else weight_format
        assert_matches_reference(
            actual, reference_for_weights(x, ref_w, ids, wts), weight_format=ref_fmt, dtype=x.dtype
        )
        return actual

    actual_gpt_oss = _check(base_weights)
    _check(replace(base_weights, gate_bound=7.0, up_bound=None, gate_alpha=None, up_bias=None))
    _check(replace(base_weights, gate_bound=None, up_bound=None, gate_alpha=1.5, up_bias=0.5))

    plain_weights = replace(
        base_weights, gate_bound=None, up_bound=None, gate_alpha=None, up_bias=None
    )
    assert (
        float((actual_gpt_oss.float() - call_moe(x, plain_weights, ids, wts).float()).abs().max())
        > 0.5
    )

    prep = prep_moe(x, base_weights)
    torch.testing.assert_close(
        call_moe(prep, base_weights, ids, wts),
        actual_gpt_oss,
        rtol=1e-3,
        atol=1e-3,
    )


@REQUIRE_MOE_GPU
def test_gpu_parameterized_swiglu_moe_magi2_shape_compile_opcheck_and_graph() -> None:
    torch.manual_seed(1780)
    # MAGI-2 Preview Multi-Head MoE per-head shape: H=256, I=1280, top_k=6, strided head output.
    w_m2 = make_moe_weights(
        8,
        256,
        1280,
        weight_format="convrot_int8",
        group_size=64,
        activation_fn="swiglu",
        up_first=False,
        gate_bound=7.0,
        up_bound=7.0,
        gate_alpha=1.702,
        up_bias=1.0,
        dtype=torch.bfloat16,
        device="cuda",
        seed=1781,
    )

    def _batch(
        num_rows: int, scale: float = 2.5
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            torch.randn((num_rows, 256), device="cuda", dtype=torch.bfloat16) * scale,
            torch.randint(0, 8, (num_rows, 6), device="cuda", dtype=torch.int64),
            torch.softmax(torch.randn((num_rows, 6), device="cuda"), dim=-1).to(torch.bfloat16),
        )

    rows = 48
    x, ids, wts = _batch(rows)
    multihead_out = torch.full((rows, 4, 256), 9.0, device="cuda", dtype=torch.bfloat16)
    head_view = multihead_out[:, 1, :]
    call_moe(x, w_m2, ids, wts, out=head_view)
    assert_matches_reference(
        head_view,
        reference_for_weights(x, w_m2, ids, wts),
        weight_format="convrot_int8",
        dtype=x.dtype,
    )
    assert torch.equal(multihead_out[:, 0, :], torch.full_like(head_view, 9.0))
    assert torch.equal(multihead_out[:, 2:, :], torch.full_like(multihead_out[:, 2:, :], 9.0))

    # Plain MoEFixture stays at 1 Inductor frame (no SymFloat restart); parameterized SwiGLU
    # stays at 1 Dynamo frame across dynamic rows and traces varying float params without breaks.
    w_plain = replace(w_m2, gate_bound=None, up_bound=None, gate_alpha=None, up_bias=None)
    torch._dynamo.reset()
    plain_counter = CompileCounterWithBackend("inductor")
    compiled_plain = torch.compile(
        lambda inp, inp_ids, inp_wts: call_moe(inp, w_plain, inp_ids, inp_wts),
        backend=plain_counter,
        fullgraph=True,
        dynamic=True,
    )
    for r in (5, 17):
        xr, ir, wr = _batch(r)
        torch.testing.assert_close(
            compiled_plain(xr, ir, wr), call_moe(xr, w_plain, ir, wr), rtol=0, atol=0
        )
    assert plain_counter.frame_count == 1

    torch._dynamo.reset()
    counter = CompileCounter()
    compiled_gpu = torch.compile(
        lambda inp, inp_ids, inp_wts: call_moe(inp, w_m2, inp_ids, inp_wts),
        backend=counter,
        fullgraph=True,
        dynamic=True,
    )
    for r in (5, 17, 48):
        xr, ir, wr = _batch(r)
        assert_matches_reference(
            compiled_gpu(xr, ir, wr),
            reference_for_weights(xr, w_m2, ir, wr),
            weight_format="convrot_int8",
            dtype=torch.bfloat16,
        )
    assert counter.frame_count == 1
    torch._dynamo.reset()

    op_mid = (
        w_m2.gate_up_qdata,
        w_m2.gate_up_scale,
        w_m2.down_qdata,
        w_m2.down_scale,
        None,
        None,
        64,
        "swiglu",
        False,
        0,
        None,
        None,
        None,
        None,
        None,
        None,
        0,
        0,
    )
    compiled_params = torch.compile(
        lambda inp, inp_ids, inp_wts, g_b, u_b, alpha, bias: torch.ops.piper_kernels.moe_ffn(
            inp, inp_ids, inp_wts, *op_mid, [g_b, u_b, alpha, bias]
        ),
        backend="eager",
        fullgraph=True,
        dynamic=True,
    )
    for r, g_b, u_b, alpha, bias in (
        (5, 7.0, 7.0, 1.702, 1.0),
        (17, 8.0, 6.0, 1.5, 0.5),
        (48, 5.5, 9.0, 2.0, -0.25),
    ):
        xr, ir, wr = _batch(r)
        w_cur = replace(w_m2, gate_bound=g_b, up_bound=u_b, gate_alpha=alpha, up_bias=bias)
        assert_matches_reference(
            compiled_params(xr, ir, wr, g_b, u_b, alpha, bias),
            reference_for_weights(xr, w_cur, ir, wr),
            weight_format="convrot_int8",
            dtype=torch.bfloat16,
        )
    torch._dynamo.reset()

    # opcheck & CUDA / HIP graph capture and replay.
    x_op, ids_op, wts_op = _batch(4, scale=2.0)
    torch.library.opcheck(
        torch.ops.piper_kernels.moe_ffn, (x_op, ids_op, wts_op, *op_mid, [7.0, 7.0, 1.702, 1.0])
    )

    x_buf, ids_buf, wts_buf = _batch(24)
    out_buf = torch.empty_like(x_buf)
    call_moe(x_buf, w_m2, ids_buf, wts_buf, out=out_buf)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        call_moe(x_buf, w_m2, ids_buf, wts_buf, out=out_buf)
    x_buf.copy_(torch.randn_like(x_buf) * 2.5)
    graph.replay()
    torch.cuda.synchronize()
    assert_matches_reference(
        out_buf,
        reference_for_weights(x_buf, w_m2, ids_buf, wts_buf),
        weight_format="convrot_int8",
        dtype=torch.bfloat16,
    )


@REQUIRE_MOE_GPU
def test_gpu_prefill_bucket_scan_large_slots_and_misses() -> None:
    # Exercise multi-iteration bucket scan (> PREFILL_BUCKET_SCAN_BLOCK_S = 1024 slots),
    # mixed hits/misses, and all-miss caller output preservation. Keep rows * top_k >
    # BUCKET_MAX_PAIRS (1024) so NVIDIA stays on prefill bucketing rather than raw INT8 GEMV.
    torch.manual_seed(9880)
    num_slots = 1152
    rows, top_k, hidden, inter = 300, 4, 128, 128
    w = make_moe_weights(
        num_slots,
        hidden,
        inter,
        weight_format="convrot_int8",
        group_size=64,
        dtype=torch.bfloat16,
        device="cuda",
        seed=9881,
    )
    x = torch.randn((rows, hidden), device="cuda", dtype=torch.bfloat16) * 0.25
    ids = torch.randint(-32, num_slots + 32, (rows, top_k), device="cuda", dtype=torch.int64)
    # Guarantee hits in both the first (< 1024) and second (>= 1024) scan blocks.
    ids[:8, 0] = torch.arange(1100, 1108, device="cuda", dtype=torch.int64)
    ids[8:16, 0] = torch.arange(0, 8, device="cuda", dtype=torch.int64)
    wts = (torch.rand((rows, top_k), device="cuda", dtype=torch.bfloat16) + 0.1).to(torch.bfloat16)

    actual, launches = record_triton_launches(lambda: call_moe(x, w, ids, wts))
    assert "moe_prefill_bucket_scan_kernel" in launches
    expected = reference_for_weights(x, w, ids, wts)
    assert_matches_reference(actual, expected, weight_format="convrot_int8", dtype=torch.bfloat16)

    all_miss = torch.full((rows, top_k), -1, device="cuda", dtype=torch.int64)
    neg_zero = torch.full_like(x, -0.0)
    call_moe(x, w, all_miss, wts, out=neg_zero, accumulate=True)
    assert torch.signbit(neg_zero).all()


@REQUIRE_CUDA_GPU
def test_gpu_prefill_exceeds_65535_rows_and_pairs() -> None:
    """Verify single-chunk prefill executes cleanly above 65,535 rows and 65,535 routed pairs."""
    torch.manual_seed(9920)
    rows_hi = 70_000
    sample_rows_hi = [0, 1, 32_767, 65_534, 65_535, 65_536, 69_998, 69_999]
    ids_hi = torch.randint(0, 2, (rows_hi, 1), device="cuda", dtype=torch.int64)
    ids_hi[65_536, 0] = -1
    wts_hi = (torch.rand((rows_hi, 1), device="cuda", dtype=torch.bfloat16) + 0.1).to(
        torch.bfloat16
    )

    # rows=70_000, top_k=1 exercises packed 2-D grid in moe_m1_weighted_reduce_kernel (>65,535 rows)
    # and >65,535 pairs in a single chunk for unquantized and ConvRot INT8.
    formats_hi: list[tuple[MoEFormat, int, str]] = [
        ("unquantized", 0, "moe_unquantized_grouped_gemm_kernel"),
    ]
    if MOE_GPU_AVAILABLE:
        formats_hi.append(("convrot_int8", 64, "moe_int8_grouped_gemm_kernel"))

    for weight_format, group_size, expected_gemm in formats_hi:
        w = make_moe_weights(
            2,
            64,
            64,
            weight_format=weight_format,
            group_size=group_size,
            dtype=torch.bfloat16,
            device="cuda",
            seed=9925 + group_size,
        )
        x = torch.randn((rows_hi, 64), device="cuda", dtype=torch.bfloat16) * 0.25
        actual, launches = record_triton_launches(
            lambda x=x, w=w: call_moe(x, w, ids_hi, wts_hi, active_slots_hint=2)
        )
        assert launches.count("moe_prefill_bucket_count_kernel") == 1
        assert launches.count("moe_m1_weighted_reduce_kernel") == 1
        assert expected_gemm in launches
        assert torch.all(actual[65_536] == 0)
        ref = reference_for_weights(
            x[sample_rows_hi], w, ids_hi[sample_rows_hi], wts_hi[sample_rows_hi]
        )
        assert_matches_reference(
            actual[sample_rows_hi], ref, weight_format=weight_format, dtype=torch.bfloat16
        )
        del w, x, actual

    # rows=35_000, top_k=2 (70,000 pairs) with 140 slots (avg_m=500 <= 512) exercises
    # Trellis Gluon W8A8 prefill in a single chunk on RDNA4 and NVIDIA SM80+.
    if MOE_GPU_AVAILABLE and MOE_GPU_AVAILABLE:
        rows_tr = 35_000
        num_slots_tr = 140
        sample_rows_tr = [0, 1, 16_384, 32_767, 32_768, 34_998, 34_999]
        w_tr = make_trellis_moe_weights(
            num_slots_tr,
            64,
            64,
            group_size=64,
            dtype=torch.bfloat16,
            device="cuda",
            seed=9930,
            up_block_size=64,
            down_block_size=64,
            code_bits=4.5,
        )
        w_tr_i8 = decode_trellis_moe_weights_to_int8(w_tr)
        x_tr = torch.randn((rows_tr, 64), device="cuda", dtype=torch.bfloat16) * 0.25
        ids_tr = torch.randint(0, num_slots_tr, (rows_tr, 2), device="cuda", dtype=torch.int64)
        ids_tr[32_768] = -1
        wts_tr = (torch.rand((rows_tr, 2), device="cuda", dtype=torch.bfloat16) + 0.1).to(
            torch.bfloat16
        )
        actual_tr, launches_tr = record_triton_launches(
            lambda: call_moe(x_tr, w_tr, ids_tr, wts_tr, active_slots_hint=num_slots_tr)
        )
        expected_tr = call_moe(x_tr, w_tr_i8, ids_tr, wts_tr, active_slots_hint=num_slots_tr)
        assert launches_tr.count("moe_prefill_bucket_count_kernel") == 1
        assert launches_tr.count("moe_m1_weighted_reduce_kernel") == 1
        if rdna4_available() or sm80_plus_available():
            assert sum("moe_trellis_w8a8_gemm_" in name for name in launches_tr) == 2
        assert torch.all(actual_tr[32_768] == 0)
        assert torch.equal(actual_tr, expected_tr)
        ref_tr = reference_for_weights(
            x_tr[sample_rows_tr], w_tr_i8, ids_tr[sample_rows_tr], wts_tr[sample_rows_tr]
        )
        assert_matches_reference(
            actual_tr[sample_rows_tr], ref_tr, weight_format="convrot_int8", dtype=torch.bfloat16
        )


@REQUIRE_MOE_GPU
def test_gpu_moe_fused_splitk_graph_workspace_replay() -> None:
    """Verify fused MoE up-proj Split-K replays deterministically inside CUDA/HIP Graphs."""
    torch.manual_seed(12501)
    device = torch.device("cuda")
    dtype = torch.bfloat16

    w_i8 = make_moe_weights(
        2, 16384, 128, weight_format="convrot_int8", group_size=64, dtype=dtype, device="cuda",
        seed=12502,
    )  # fmt: skip
    w_tr_m1 = make_trellis_moe_weights(
        2, 36864, 64, group_size=64, activation_fn="gelu_tanh", dtype=dtype, device="cuda",
        seed=12503, up_block_size=64, down_block_size=64,
    )  # fmt: skip
    w_tr_batched = make_trellis_moe_weights(
        4, 36864, 64, group_size=64, activation_fn="swiglu", dtype=dtype, device="cuda",
        seed=12504, up_block_size=64, down_block_size=64,
    )  # fmt: skip

    cases = (
        ("int8_m1", w_i8, 1, 16384, 1),
        ("int8_batched", w_i8, 4, 16384, 1),
        ("trellis_m1", w_tr_m1, 1, 36864, 1),
        # active_slots_hint=2 keeps avg_m=2 so both NVIDIA (<=2) and AMD (<=4) route to batched
        # Split-K GEMV while still routing all 4 rows to slot 0 (exercising active_m=4).
        ("trellis_batched", w_tr_batched, 4, 36864, 2),
    )
    for label, weights, rows, hidden, active_hint in cases:
        x_a = torch.randn((rows, hidden), device=device, dtype=dtype) * 0.05
        x_b = torch.randn((rows, hidden), device=device, dtype=dtype) * 0.05
        ids = torch.zeros((rows, 1), device=device, dtype=torch.int64)
        wts = torch.full((rows, 1), 0.75, device=device, dtype=dtype)

        ref_a, launches = record_triton_launches(
            lambda x_a=x_a, weights=weights, ids=ids, wts=wts, active_hint=active_hint: call_moe(
                x_a, weights, ids, wts, active_slots_hint=active_hint
            )
        )
        assert "moe_splitk_reduce_kernel" not in launches, label
        if label.startswith("int8"):
            assert "moe_int8_gemv_kernel" in launches, (label, launches)
        elif sm80_plus_available():
            assert "moe_trellis_dp4a_w8a8_gemv_nvidia_kernel" in launches, (label, launches)
        elif rdna4_available():
            expected_tr = (
                "moe_trellis_int8_dot4_gemv_amd_kernel"
                if rows == 1
                else "moe_trellis_int8_batched_amd_kernel"
            )
            assert expected_tr in launches, (label, launches)
        ref_b = call_moe(x_b, weights, ids, wts, active_slots_hint=active_hint)

        # Pooled GraphWorkspace capture + multi-replay with alternating inputs.
        x_buf = x_a.clone()
        ws = GraphWorkspace(device)
        torch.cuda.synchronize()
        g_pooled = torch.cuda.CUDAGraph()
        with ws, torch.cuda.graph(g_pooled):
            out_pooled = call_moe(x_buf, weights, ids, wts, active_slots_hint=active_hint)
        for _ in range(2):
            x_buf.copy_(x_a)
            g_pooled.replay()
            assert torch.equal(out_pooled, ref_a), f"{label} pooled replay a"
            x_buf.copy_(x_b)
            g_pooled.replay()
            assert torch.equal(out_pooled, ref_b), f"{label} pooled replay b"

        # Unpooled capture fallback + multi-replay.
        x_unpooled = x_a.clone()
        torch.cuda.synchronize()
        g_unpooled = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_unpooled):
            out_unpooled = call_moe(x_unpooled, weights, ids, wts, active_slots_hint=active_hint)
        x_unpooled.copy_(x_b)
        g_unpooled.replay()
        assert torch.equal(out_unpooled, ref_b), f"{label} unpooled replay b"
        x_unpooled.copy_(x_a)
        g_unpooled.replay()
        assert torch.equal(out_unpooled, ref_a), f"{label} unpooled replay a"
    torch.cuda.synchronize()


@REQUIRE_MOE_GPU
def test_gpu_moe_relu2_and_input_softcap_all_formats() -> None:  # noqa: PLR0915
    """Verify MoE relu2 and input_softcap across formats, regimes, compile, opcheck, and graphs."""
    device = torch.device("cuda")
    dtype = torch.bfloat16
    torch.manual_seed(12600)

    def _batch(rows: int, hidden: int = 256, num_experts: int = 4, scale: float = 8.0):
        x = torch.randn((rows, hidden), device=device, dtype=dtype) * scale
        ids = torch.randint(0, num_experts, (rows, 2), device=device, dtype=torch.int64)
        wts = torch.softmax(torch.randn((rows, 2), device=device, dtype=torch.float32), dim=-1).to(
            dtype
        )
        return x, ids, wts

    act_cases = (
        ("relu2", None),
        ("relu2", 16.0),
        ("gelu_tanh", 16.0),
    )

    # 1) All 3 formats (unquantized, convrot_int8, convrot_trellis) x decode/batched/prefill.
    for weight_format in ("unquantized", "convrot_int8", "convrot_trellis"):
        for act_fn, softcap in act_cases:
            if weight_format == "convrot_trellis":
                weights = make_trellis_moe_weights(
                    4,
                    256,
                    256,
                    group_size=64,
                    activation_fn=act_fn,
                    input_softcap=softcap,
                    dtype=dtype,
                    device="cuda",
                    seed=12610,
                )
            else:
                weights = make_moe_weights(
                    4,
                    256,
                    256,
                    weight_format=weight_format,
                    group_size=0 if weight_format == "unquantized" else 64,
                    activation_fn=act_fn,
                    input_softcap=softcap,
                    dtype=dtype,
                    device="cuda",
                    seed=12610,
                )
            trellis_as_int8 = weight_format == "convrot_trellis" and (
                rdna4_available() or sm80_plus_available()
            )
            ref_w = decode_trellis_moe_weights_to_int8(weights) if trellis_as_int8 else weights
            ref_fmt: MoEFormat = "convrot_int8" if trellis_as_int8 else weight_format
            for rows in (1, 4, 32):
                x, ids, wts = _batch(rows)
                actual = call_moe(x, weights, ids, wts)
                expected = reference_for_weights(x, ref_w, ids, wts).to(actual.device)
                assert actual.dtype is dtype
                assert torch.isfinite(actual).all()
                # scale=8.0 drives relu2 outputs to ~150-390 in BF16 (1 ULP >= 1.0), so scale atol
                # to the output peak while keeping tight relative-L2 and elementwise rtol checks.
                denom = expected.float().norm().clamp_min(1e-6)
                rel_l2 = float((actual.float() - expected.float()).norm() / denom)
                assert rel_l2 < 5e-3
                base_rtol = 3.5e-2 if ref_fmt == "unquantized" else 4e-2
                base_atol = 2e-2 if ref_fmt == "unquantized" else 4e-2
                peak = float(expected.float().abs().max().item())
                torch.testing.assert_close(
                    actual,
                    expected,
                    rtol=base_rtol,
                    atol=max(base_atol, 2e-3 * peak),
                )

    # 2) Confirm softcap materially clamps large-input relu2 outputs vs uncapped relu2,
    #    and a huge softcap (1e8) approaches uncapped outputs without FP32 cancellation.
    w_i8_uncapped = make_moe_weights(
        4,
        256,
        256,
        weight_format="convrot_int8",
        group_size=64,
        activation_fn="relu2",
        dtype=dtype,
        device="cuda",
        seed=12620,
    )
    w_i8_capped = replace(w_i8_uncapped, input_softcap=16.0)
    x_big, ids_big, wts_big = _batch(16, scale=10.0)
    out_uncapped = call_moe(x_big, w_i8_uncapped, ids_big, wts_big)
    out_capped = call_moe(x_big, w_i8_capped, ids_big, wts_big)
    assert float((out_uncapped.float() - out_capped.float()).abs().max().item()) > 1.0

    x_unit, ids_unit, wts_unit = _batch(8, scale=1.0)
    for weight_format, base_w in (
        ("convrot_int8", w_i8_uncapped),
        (
            "unquantized",
            make_moe_weights(
                4,
                256,
                256,
                weight_format="unquantized",
                group_size=0,
                activation_fn="relu2",
                dtype=dtype,
                device="cuda",
                seed=12621,
            ),
        ),
    ):
        for act_fn in ("relu2", "gelu_tanh"):
            w_plain = replace(base_w, activation_fn=act_fn, input_softcap=None)
            w_huge_cap = replace(base_w, activation_fn=act_fn, input_softcap=1e8)
            out_plain = call_moe(x_unit, w_plain, ids_unit, wts_unit)
            out_huge = call_moe(x_unit, w_huge_cap, ids_unit, wts_unit)
            assert_matches_reference(out_huge, out_plain, weight_format=weight_format, dtype=dtype)

    # 3) torch.compile(fullgraph=True, dynamic=True): 1 frame across rows + dynamic input_softcap.
    counter = CompileCounterWithBackend("inductor")
    fixed_act = Activation.relu2(input_softcap=16.0)

    @torch.compile(backend=counter, fullgraph=True, dynamic=True)
    def compiled_moe_fixed(
        inp: torch.Tensor, inp_ids: torch.Tensor, inp_wts: torch.Tensor
    ) -> torch.Tensor:
        return moe_ffn(
            inp,
            w_i8_capped.gate_up,
            w_i8_capped.down,
            inp_ids,
            inp_wts,
            activation=fixed_act,
        )

    for rows in (5, 17, 24):
        xr, ir, wr = _batch(rows)
        torch.testing.assert_close(
            compiled_moe_fixed(xr, ir, wr),
            call_moe(xr, w_i8_capped, ir, wr),
            rtol=0,
            atol=0,
        )
    assert counter.frame_count == 1
    torch._dynamo.reset()

    @torch.compile(backend="eager", fullgraph=True, dynamic=True)
    def compiled_moe_cap(
        inp: torch.Tensor, inp_ids: torch.Tensor, inp_wts: torch.Tensor, cap: float
    ) -> torch.Tensor:
        return moe_ffn(
            inp,
            w_i8_capped.gate_up,
            w_i8_capped.down,
            inp_ids,
            inp_wts,
            activation=Activation.relu2(input_softcap=cap),
        )

    for rows, cap in ((5, 8.0), (17, 16.0), (24, 30.0)):
        xr, ir, wr = _batch(rows)
        torch.testing.assert_close(
            compiled_moe_cap(xr, ir, wr, cap),
            call_moe(xr, replace(w_i8_capped, input_softcap=cap), ir, wr),
            rtol=0,
            atol=0,
        )
    torch._dynamo.reset()

    # 4) opcheck & CUDA / HIP Graph capture and replay for relu2 + input_softcap.
    x_op, ids_op, wts_op = _batch(4)
    torch.library.opcheck(
        torch.ops.piper_kernels.moe_ffn,
        (
            x_op,
            ids_op,
            wts_op,
            w_i8_capped.gate_up_qdata,
            w_i8_capped.gate_up_scale,
            w_i8_capped.down_qdata,
            w_i8_capped.down_scale,
        ),
        {"group_size": 64, "activation": "relu2", "act_params": [16.0]},
    )

    x_buf, ids_buf, wts_buf = _batch(16)
    expected_graph = call_moe(x_buf, w_i8_capped, ids_buf, wts_buf)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_graph = call_moe(x_buf, w_i8_capped, ids_buf, wts_buf)
    x_fresh, ids_fresh, wts_fresh = _batch(16)
    expected_fresh = call_moe(x_fresh, w_i8_capped, ids_fresh, wts_fresh)
    x_buf.copy_(x_fresh)
    ids_buf.copy_(ids_fresh)
    wts_buf.copy_(wts_fresh)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_graph, expected_fresh)
    assert not torch.equal(expected_graph, expected_fresh)
