"""GPU decode, small-batch, and NVIDIA dp4a GEMV tests for ConvRot INT8 MoE."""

from __future__ import annotations

import pytest
import torch
import triton
from _accelerators import (
    forbid_triton_driver,
    mock_cuda_target,
    rdna4_available,
    sm80_plus_available,
)
from _triton_inspection import record_triton_launches
from torch._dynamo.testing import CompileCounter
from torch._subclasses.fake_tensor import FakeTensorMode

from piper_kernels._triton.targets import AcceleratorTarget

from ._helpers import (
    MOE_GPU_AVAILABLE,
    REQUIRE_CUDA_GPU,
    REQUIRE_MOE_GPU,
    REQUIRE_MULTI_MOE_GPU,
    REQUIRE_SM80_GPU,
    ActivationKind,
    MoEFixture,
    MoEFormat,
    assert_matches_reference,
    assert_trellis_decode_matches_oracle,
    call_moe,
    decode_trellis_moe_weights_to_int8,
    independent_moe_oracle,
    make_dense_weights,
    make_moe_weights,
    make_trellis_moe_weights,
    prep_moe,
    reference_for_weights,
)

pytestmark = pytest.mark.gpu


@REQUIRE_MOE_GPU
@pytest.mark.parametrize(
    ("weight_format", "group_size"),
    [
        ("convrot_int8", 64),
        ("convrot_trellis", 64),
    ],
)
def test_gpu_two_wave_prepared_input_accumulation_formats(
    weight_format: MoEFormat, group_size: int
) -> None:
    torch.manual_seed(92 + group_size)
    weights = make_moe_weights(
        4,
        128,
        128,
        weight_format=weight_format,
        group_size=group_size,
        dtype=torch.float16,
        device="cuda",
        seed=93 + group_size,
    )
    x = torch.randn((1, 128), device="cuda", dtype=torch.float16)
    topk_ids = torch.tensor([[0, 2, 3, 5]], device="cuda", dtype=torch.int64)
    topk_weights = torch.tensor([[0.4, 0.3, 0.2, 0.1]], device="cuda", dtype=torch.float16)

    full_map = torch.tensor([0, -1, 1, 2, -1, 3], device="cuda", dtype=torch.int64)
    wave1_map = torch.tensor([0, -1, 1, -1, -1, -1], device="cuda", dtype=torch.int64)
    wave2_map = torch.tensor([-1, -1, -1, 2, -1, 3], device="cuda", dtype=torch.int64)

    prepared = prep_moe(x, weights)
    expected = call_moe(prepared, weights, topk_ids, topk_weights, expert_to_slot=full_map)

    acc = torch.empty_like(x)
    call_moe(
        prepared,
        weights,
        topk_ids,
        topk_weights,
        expert_to_slot=wave1_map,
        out=acc,
        accumulate=False,
    )
    call_moe(
        prepared,
        weights,
        topk_ids,
        topk_weights,
        expert_to_slot=wave2_map,
        out=acc,
        accumulate=True,
    )
    rtol = 1e-2
    atol = 1e-2
    torch.testing.assert_close(acc, expected, rtol=rtol, atol=atol)

    # PreparedActivation owns an independent snapshot even when wave 1 writes out=x.
    x_inout = x.clone()
    prepared_inout = prep_moe(x_inout, weights)
    call_moe(
        prepared_inout,
        weights,
        topk_ids,
        topk_weights,
        expert_to_slot=wave1_map,
        out=x_inout,
        accumulate=False,
    )
    call_moe(
        prepared_inout,
        weights,
        topk_ids,
        topk_weights,
        expert_to_slot=wave2_map,
        out=x_inout,
        accumulate=True,
    )
    torch.testing.assert_close(x_inout, expected, rtol=rtol, atol=atol)


@REQUIRE_MOE_GPU
def test_gpu_empty_and_multi_row() -> None:
    weights = make_moe_weights(
        2,
        128,
        128,
        weight_format="convrot_int8",
        group_size=64,
        dtype=torch.bfloat16,
        device="cuda",
        seed=105,
    )

    x_empty = torch.empty((0, 128), device="cuda", dtype=torch.bfloat16)
    ids_empty = torch.empty((0, 2), device="cuda", dtype=torch.int64)
    wts_empty = torch.empty((0, 2), device="cuda", dtype=torch.bfloat16)
    out_empty = torch.empty((0, 128), device="cuda", dtype=torch.bfloat16)
    assert (
        call_moe(x_empty, weights, ids_empty, wts_empty, out=out_empty, accumulate=True)
        is out_empty
    )

    x_one = torch.randn((1, 128), device="cuda", dtype=torch.bfloat16)
    ids_k0 = torch.empty((1, 0), device="cuda", dtype=torch.int64)
    wts_k0 = torch.empty((1, 0), device="cuda", dtype=torch.bfloat16)
    neg_zero = torch.full((1, 128), -0.0, device="cuda", dtype=torch.bfloat16)
    call_moe(x_one, weights, ids_k0, wts_k0, out=neg_zero, accumulate=True)
    assert torch.signbit(neg_zero).all()

    up_e0, down_e0 = make_dense_weights(0, 128, 128, dtype=torch.bfloat16, device="cuda", seed=106)
    w_s0 = MoEFixture.from_hp(up_e0, down_e0, weight_format="convrot_int8", group_size=64)
    empty_slot_out = torch.full((1, 128), 7.0, device="cuda", dtype=torch.bfloat16)
    call_moe(
        x_one,
        w_s0,
        torch.tensor([[0]], device="cuda", dtype=torch.int64),
        torch.tensor([[1.0]], device="cuda", dtype=torch.bfloat16),
        out=empty_slot_out,
        accumulate=False,
    )
    assert torch.equal(empty_slot_out, torch.zeros_like(empty_slot_out))

    # Multi-row 2-D and 3-D shapes match reference.
    x_2d = torch.randn((2, 128), device="cuda", dtype=torch.bfloat16)
    ids_2d = torch.tensor([[0, 1], [1, 0]], device="cuda", dtype=torch.int64)
    wts_2d = torch.tensor([[0.6, 0.4], [0.25, 0.75]], device="cuda", dtype=torch.bfloat16)
    actual_2d = call_moe(x_2d, weights, ids_2d, wts_2d)
    expected_2d = reference_for_weights(x_2d, weights, ids_2d, wts_2d)
    assert_matches_reference(
        actual_2d, expected_2d, weight_format="convrot_int8", dtype=torch.bfloat16
    )

    x_3d = x_2d.unsqueeze(0)
    actual_3d = call_moe(x_3d, weights, ids_2d.unsqueeze(0), wts_2d.unsqueeze(0))
    assert actual_3d.shape == (1, 2, 128)
    assert_matches_reference(
        actual_3d, expected_2d.unsqueeze(0), weight_format="convrot_int8", dtype=torch.bfloat16
    )


@REQUIRE_MOE_GPU
def test_gpu_noncontiguous_inputs_and_aliasing_guards() -> None:
    for weight_format, group_size in (
        ("convrot_int8", 64),
        ("convrot_trellis", 64),
    ):
        torch.manual_seed(115 + group_size)
        weights = make_moe_weights(
            3,
            64,
            64,
            weight_format=weight_format,  # type: ignore[arg-type]
            group_size=group_size,
            dtype=torch.bfloat16,
            device="cuda",
            seed=116 + group_size,
        )
        # 2-D transposed input with stride (1, 3) and 3-D transposed input.
        x_2d_t = torch.randn((64, 3), device="cuda", dtype=torch.bfloat16).t()
        ids_2d = torch.tensor([[0, 2], [1, 0], [2, 1]], device="cuda", dtype=torch.int64)
        wts_2d = torch.tensor(
            [[0.6, 0.4], [0.5, 0.5], [0.3, 0.7]], device="cuda", dtype=torch.bfloat16
        )
        out_2d = call_moe(x_2d_t, weights, ids_2d, wts_2d)
        assert out_2d.is_contiguous()
        assert_matches_reference(
            out_2d,
            reference_for_weights(x_2d_t, weights, ids_2d, wts_2d),
            weight_format=weight_format,  # type: ignore[arg-type]
            dtype=torch.bfloat16,
        )

        x_3d_t = torch.randn((2, 3, 64), device="cuda", dtype=torch.bfloat16).transpose(0, 1)
        ids_3d = torch.tensor([[[0, 1], [1, 2]], [[2, 0], [0, 2]], [[1, 0], [2, 1]]], device="cuda")
        wts_3d = torch.full((3, 2, 2), 0.5, device="cuda", dtype=torch.bfloat16)
        out_3d = call_moe(x_3d_t, weights, ids_3d, wts_3d)
        assert out_3d.shape == (3, 2, 64)
        assert out_3d.is_contiguous()
        assert_matches_reference(
            out_3d,
            reference_for_weights(x_3d_t, weights, ids_3d, wts_3d),
            weight_format=weight_format,  # type: ignore[arg-type]
            dtype=torch.bfloat16,
        )

    w_tr = make_trellis_moe_weights(
        2, 64, 64, group_size=64, dtype=torch.float32, device="cuda", seed=122
    )
    ids3 = torch.tensor([[0, 1], [1, 0], [0, 0]], device="cuda", dtype=torch.int64)
    wts3 = torch.tensor([[0.5, 0.5], [0.2, 0.8], [0.9, 0.1]], device="cuda", dtype=torch.float32)

    # Shifted input/out and prepared/out aliasing preserves correctness.
    buf = torch.randn((4, 64), device="cuda", dtype=torch.float32)
    x_shift = buf[:-1]
    out_shift = buf[1:]
    expected_shift = reference_for_weights(x_shift, w_tr, ids3, wts3)
    call_moe(x_shift, w_tr, ids3, wts3, out=out_shift, accumulate=False)
    assert_matches_reference(
        out_shift, expected_shift, weight_format="convrot_trellis", dtype=torch.float32
    )

    buf_prep = torch.randn((4, 64), device="cuda", dtype=torch.float32)
    x_prep_shift = buf_prep[:-1]
    prep_shift = prep_moe(x_prep_shift, w_tr)
    out_prep_shift = buf_prep[1:]
    expected_prep_shift = reference_for_weights(x_prep_shift, w_tr, ids3, wts3, prepared=prep_shift)
    call_moe(prep_shift, w_tr, ids3, wts3, out=out_prep_shift)
    assert_matches_reference(
        out_prep_shift, expected_prep_shift, weight_format="convrot_trellis", dtype=torch.float32
    )

    # out aliasing routing weights preserves routing reads.
    wts_alias_buf = torch.tensor([[0.6, 0.4] + [0.0] * 62], device="cuda", dtype=torch.float32)
    x1 = torch.randn((1, 64), device="cuda", dtype=torch.float32)
    ids1 = torch.tensor([[0, 1]], device="cuda", dtype=torch.int64)
    expected_alias = reference_for_weights(x1, w_tr, ids1, wts_alias_buf[:, :2].clone())
    call_moe(x1, w_tr, ids1, wts_alias_buf[:, :2], out=wts_alias_buf, accumulate=False)
    assert_matches_reference(
        wts_alias_buf, expected_alias, weight_format="convrot_trellis", dtype=torch.float32
    )

    # Exact M=1 in-place out is input stays valid (including with PreparedActivation).
    x_inplace = x1.clone()
    expected_m1_inplace = reference_for_weights(x_inplace, w_tr, ids1, wts3[:1])
    assert call_moe(x_inplace, w_tr, ids1, wts3[:1], out=x_inplace) is x_inplace
    assert_matches_reference(
        x_inplace, expected_m1_inplace, weight_format="convrot_trellis", dtype=torch.float32
    )

    x_alias_prep = x1.clone()
    prep_inplace = prep_moe(x_alias_prep, w_tr)
    assert (
        call_moe(
            prep_inplace,
            w_tr,
            ids1,
            wts3[:1],
            out=x_alias_prep,
        )
        is x_alias_prep
    )
    assert_matches_reference(
        x_alias_prep, expected_m1_inplace, weight_format="convrot_trellis", dtype=torch.float32
    )


@REQUIRE_MOE_GPU
def test_gpu_autocast_and_bf16_rounding_parity() -> None:
    weights = make_trellis_moe_weights(
        2, 64, 64, group_size=16, dtype=torch.float16, device="cuda", seed=132
    )
    x = torch.randn((1, 64), device="cuda", dtype=torch.float16)
    ids = torch.tensor([[0, 1]], device="cuda", dtype=torch.int64)
    wts = torch.tensor([[0.6, 0.4]], device="cuda", dtype=torch.float16)

    # BF16 autocast preserves FP32 behavior across both ConvRot formats and prepared reuse.
    w_int8_ac = make_moe_weights(
        1,
        16,
        16,
        weight_format="convrot_int8",
        group_size=16,
        dtype=torch.float32,
        device="cuda",
        seed=134,
    )
    x_ac = torch.full((1, 16), 1.001, device="cuda", dtype=torch.float32)
    ids_ac = torch.zeros((1, 1), device="cuda", dtype=torch.int64)
    wts_ac = torch.ones((1, 1), device="cuda", dtype=torch.float32)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        prep_autocast = prep_moe(x, weights)
        assert prep_autocast.data.dtype is (
            torch.int8 if prep_autocast.format == "convrot_int8" else torch.float32
        )
        out_autocast = call_moe(prep_autocast, weights, ids, wts)
        assert out_autocast.dtype is torch.float16
        assert torch.equal(out_autocast, call_moe(x, weights, ids, wts))

        prep_int8_ac = prep_moe(x_ac, w_int8_ac)
        out_int8_ac = call_moe(prep_int8_ac, w_int8_ac, ids_ac, wts_ac)
        assert torch.equal(out_int8_ac, call_moe(x_ac, w_int8_ac, ids_ac, wts_ac))

    # BF16 ConvRot Trellis prepared vs unprepared parity on a rounding-sensitive group-16 vector.
    w_bf16 = make_trellis_moe_weights(
        2,
        16,
        16,
        group_size=16,
        dtype=torch.bfloat16,
        device="cuda",
        seed=133,
    )
    x_round = torch.zeros((1, 16), device="cuda", dtype=torch.bfloat16)
    x_round[0, :4] = torch.tensor(
        [-515.0, -517.0, 257.0, -259.0], device="cuda", dtype=torch.bfloat16
    )
    prep_bf16 = prep_moe(x_round, w_bf16)
    assert prep_bf16.data.dtype is (
        torch.int8 if prep_bf16.format == "convrot_int8" else torch.float32
    )
    assert torch.equal(
        call_moe(prep_bf16, w_bf16, ids, wts.to(torch.bfloat16)),
        call_moe(x_round, w_bf16, ids, wts.to(torch.bfloat16)),
    )


@REQUIRE_MOE_GPU
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    ("activation_fn", "up_first"),
    [("swiglu", False), ("swiglu", True), ("gelu_tanh", False)],
)
def test_gpu_moe_matches_reference_int8(
    dtype: torch.dtype,
    activation_fn: ActivationKind,
    up_first: bool,
) -> None:
    torch.manual_seed(240 + int(up_first))
    weights = make_moe_weights(
        4,
        256,
        256,
        weight_format="convrot_int8",
        group_size=64,
        activation_fn=activation_fn,
        up_first=up_first,
        dtype=dtype,
        device="cuda",
        seed=250 + int(up_first),
    )
    x = torch.randn((1, 256), device="cuda", dtype=dtype)
    topk_ids = torch.tensor([[2, 1, 0]], device="cuda", dtype=torch.int64)
    topk_weights = torch.tensor([[0.45, 0.35, 0.2]], device="cuda", dtype=dtype)

    actual = call_moe(x, weights, topk_ids, topk_weights)
    expected = reference_for_weights(x, weights, topk_ids, topk_weights)
    assert_matches_reference(actual, expected, weight_format="convrot_int8", dtype=dtype)


@REQUIRE_MOE_GPU
def test_gpu_moe_tails_splitk_multirow_and_deepseek_anchor() -> None:
    # 1. Mid-tile up_first=False + unaligned block_k tails (I=80 g=16 and I=192 g=64)
    for hidden_size, intermediate_size, group_size in ((128, 80, 16), (256, 192, 64)):
        w_int8 = make_moe_weights(
            2,
            hidden_size,
            intermediate_size,
            weight_format="convrot_int8",
            group_size=group_size,
            up_first=False,
            dtype=torch.bfloat16,
            device="cuda",
            seed=300 + intermediate_size,
        )
        x = torch.randn((1, hidden_size), device="cuda", dtype=torch.bfloat16)
        ids = torch.tensor([[1, 0]], device="cuda", dtype=torch.int64)
        wts = torch.tensor([[0.6, 0.4]], device="cuda", dtype=torch.bfloat16)
        assert_matches_reference(
            call_moe(x, w_int8, ids, wts),
            reference_for_weights(x, w_int8, ids, wts),
            weight_format="convrot_int8",
            dtype=torch.bfloat16,
        )

    # 2. Narrow Split-K + M=2 multi-row
    w_narrow = make_moe_weights(
        2,
        4096,
        256,
        weight_format="convrot_int8",
        group_size=256,
        dtype=torch.bfloat16,
        device="cuda",
        seed=576,
    )
    x2 = torch.randn((2, 4096), device="cuda", dtype=torch.bfloat16)
    ids2 = torch.tensor([[0, 1], [1, 0]], device="cuda", dtype=torch.int64)
    wts2 = torch.tensor([[0.7, 0.3], [0.2, 0.8]], device="cuda", dtype=torch.bfloat16)
    assert_matches_reference(
        call_moe(x2, w_narrow, ids2, wts2),
        reference_for_weights(x2, w_narrow, ids2, wts2),
        weight_format="convrot_int8",
        dtype=torch.bfloat16,
    )

    # 3. DeepSeek anchor decode shape H=5120, I=2304, top_k=6.
    torch.manual_seed(330)
    up_hp = torch.randn((6, 4608, 5120), device="cuda", dtype=torch.bfloat16) * (5120**-0.5)
    down_hp = torch.randn((6, 5120, 2304), device="cuda", dtype=torch.bfloat16) * (2304**-0.5)
    ds_ids = torch.tensor([[0, 1, 2, 3, 4, 5]], device="cuda", dtype=torch.int64)
    ds_wts = torch.tensor(
        [[0.25, 0.2, 0.18, 0.15, 0.12, 0.10]], device="cuda", dtype=torch.bfloat16
    )
    x_ds = torch.randn((1, 5120), device="cuda", dtype=torch.bfloat16)
    w_ds = MoEFixture.from_hp(up_hp, down_hp, weight_format="convrot_int8", group_size=256)
    del up_hp, down_hp
    actual_ds = call_moe(x_ds, w_ds, ds_ids, ds_wts)
    expected_ds = reference_for_weights(x_ds, w_ds, ds_ids, ds_wts)
    assert_matches_reference(
        actual_ds,
        expected_ds,
        weight_format="convrot_int8",
        dtype=torch.bfloat16,
    )


@REQUIRE_MOE_GPU
def test_gpu_slot_indirection_misses_accumulate_and_strided_out() -> None:
    torch.manual_seed(424)
    weights = make_moe_weights(
        4,
        256,
        256,
        weight_format="convrot_int8",
        group_size=64,
        dtype=torch.bfloat16,
        device="cuda",
        seed=425,
    )
    x = torch.randn((1, 256), device="cuda", dtype=torch.bfloat16)
    slot_map = torch.tensor([3, -1, 1, -1, 0, -1], device="cuda", dtype=torch.int32)
    ids = torch.tensor([[1, 2, 99, 0]], device="cuda", dtype=torch.int32)
    wts = torch.tensor([[0.25, 0.35, 0.2, 0.2]], device="cuda", dtype=torch.bfloat16)

    backing = torch.full((1, 272), float("nan"), device="cuda", dtype=torch.bfloat16)
    out_view = backing[:, :256]
    out_view.fill_(1.25)
    expected = reference_for_weights(
        x, weights, ids, wts, expert_to_slot=slot_map, out=out_view, accumulate=True
    )
    actual = call_moe(x, weights, ids, wts, expert_to_slot=slot_map, out=out_view, accumulate=True)
    assert actual is out_view
    assert_matches_reference(actual, expected, weight_format="convrot_int8", dtype=torch.bfloat16)
    assert torch.isnan(backing[:, 256:]).all()

    neg_zero_backing = torch.full((1, 272), float("nan"), device="cuda", dtype=torch.bfloat16)
    neg_zero_view = neg_zero_backing[:, :256]
    neg_zero_view.fill_(-0.0)
    all_miss_ids = torch.tensor([[1, 3, -5, 100]], device="cuda", dtype=torch.int32)
    call_moe(
        x, weights, all_miss_ids, wts, expert_to_slot=slot_map, out=neg_zero_view, accumulate=True
    )
    assert torch.signbit(neg_zero_view).all()
    assert torch.isnan(neg_zero_backing[:, 256:]).all()


@REQUIRE_MOE_GPU
def test_gpu_two_wave_prepared_input_accumulation() -> None:
    torch.manual_seed(444)
    weights = make_moe_weights(
        4,
        256,
        256,
        weight_format="convrot_int8",
        group_size=64,
        dtype=torch.float16,
        device="cuda",
        seed=445,
    )
    x = torch.randn((1, 256), device="cuda", dtype=torch.float16)
    ids = torch.tensor([[0, 2, 3, 5]], device="cuda", dtype=torch.int64)
    wts = torch.tensor([[0.4, 0.3, 0.2, 0.1]], device="cuda", dtype=torch.float16)

    full_map = torch.tensor([0, -1, 1, 2, -1, 3], device="cuda", dtype=torch.int64)
    wave1_map = torch.tensor([0, -1, 1, -1, -1, -1], device="cuda", dtype=torch.int64)
    wave2_map = torch.tensor([-1, -1, -1, 2, -1, 3], device="cuda", dtype=torch.int64)

    prepared = prep_moe(x, weights)
    expected = call_moe(prepared, weights, ids, wts, expert_to_slot=full_map)
    acc = torch.empty_like(x)
    call_moe(
        prepared,
        weights,
        ids,
        wts,
        expert_to_slot=wave1_map,
        out=acc,
        accumulate=False,
    )
    call_moe(
        prepared,
        weights,
        ids,
        wts,
        expert_to_slot=wave2_map,
        out=acc,
        accumulate=True,
    )
    torch.testing.assert_close(acc, expected, rtol=1e-2, atol=1e-2)

    # PreparedActivation owns an independent snapshot even when wave 1 writes out=x.
    x_inout = x.clone()
    prepared_inout = prep_moe(x_inout, weights)
    call_moe(
        prepared_inout,
        weights,
        ids,
        wts,
        expert_to_slot=wave1_map,
        out=x_inout,
        accumulate=False,
    )
    call_moe(
        prepared_inout,
        weights,
        ids,
        wts,
        expert_to_slot=wave2_map,
        out=x_inout,
        accumulate=True,
    )
    torch.testing.assert_close(x_inout, expected, rtol=1e-2, atol=1e-2)


@REQUIRE_MOE_GPU
def test_gpu_launch_canary_int8() -> None:
    torch.manual_seed(400)
    ids = torch.tensor([[0, 1]], device="cuda", dtype=torch.int64)
    wts = torch.tensor([[0.6, 0.4]], device="cuda", dtype=torch.bfloat16)

    # Up-projection Split-K canary (H=16384, I=512 for INT8).
    x_up = torch.randn((1, 16384), device="cuda", dtype=torch.bfloat16)
    w_int8_up = make_moe_weights(
        2,
        16384,
        512,
        weight_format="convrot_int8",
        group_size=256,
        dtype=torch.bfloat16,
        device="cuda",
        seed=402,
    )
    ref_int8_up = reference_for_weights(x_up, w_int8_up, ids, wts)
    int8_first, int8_launches = record_triton_launches(
        lambda: call_moe(x_up, w_int8_up, ids, wts, active_slots_hint=1)
    )
    int8_second = call_moe(x_up, w_int8_up, ids, wts, active_slots_hint=1)
    assert torch.equal(int8_first, int8_second)
    assert_matches_reference(
        int8_first, ref_int8_up, weight_format="convrot_int8", dtype=torch.bfloat16
    )
    assert "moe_int8_gemv_kernel" in int8_launches
    assert "moe_int8_down_fused_kernel" in int8_launches
    w_narrow_sk = make_moe_weights(
        2,
        16384,
        128,
        weight_format="convrot_int8",
        group_size=64,
        dtype=torch.bfloat16,
        device="cuda",
        seed=403,
    )
    sk_out, sk_launches = record_triton_launches(
        lambda: call_moe(x_up, w_narrow_sk, ids, wts, active_slots_hint=1)
    )
    assert "moe_int8_gemv_kernel" in sk_launches
    assert "moe_splitk_reduce_kernel" not in sk_launches
    assert "moe_int8_down_fused_kernel" in sk_launches
    assert_matches_reference(
        sk_out,
        reference_for_weights(x_up, w_narrow_sk, ids, wts),
        weight_format="convrot_int8",
        dtype=torch.bfloat16,
    )

    # Down-projection Split-K parity and repeatability (H=512, I=16384, active_slots_hint=1).
    x_down = torch.randn((1, 512), device="cuda", dtype=torch.bfloat16)
    w_down = make_moe_weights(
        2,
        512,
        16384,
        weight_format="convrot_int8",
        group_size=256,
        dtype=torch.bfloat16,
        device="cuda",
        seed=661,
    )
    res_1 = call_moe(x_down, w_down, ids, wts, active_slots_hint=1)
    res_2 = call_moe(x_down, w_down, ids, wts, active_slots_hint=1)
    assert torch.equal(res_1, res_2)
    assert_matches_reference(
        res_1,
        reference_for_weights(x_down, w_down, ids, wts),
        weight_format="convrot_int8",
        dtype=torch.bfloat16,
    )


@REQUIRE_MOE_GPU
@pytest.mark.parametrize(
    ("weight_format", "group_size"),
    [
        ("convrot_trellis", 64),
        pytest.param(
            "convrot_int8",
            64,
            marks=pytest.mark.skipif(
                not MOE_GPU_AVAILABLE,
                reason="requires supported ConvRot INT8 GPU target (ROCm or NVIDIA SM80+)",
            ),
        ),
    ],
)
def test_gpu_faketensor_prepare_and_ffn(weight_format: MoEFormat, group_size: int) -> None:
    weights = make_moe_weights(
        2,
        128,
        128,
        weight_format=weight_format,
        group_size=group_size,
        dtype=torch.bfloat16,
        device="cuda",
        seed=415 + group_size,
    )
    with forbid_triton_driver() as guard, FakeTensorMode(allow_non_fake_inputs=True):
        fx = torch.empty((1, 128), device="cuda", dtype=torch.bfloat16)
        fids = torch.empty((1, 2), device="cuda", dtype=torch.int64)
        fwts = torch.empty((1, 2), device="cuda", dtype=torch.bfloat16)
        fprep = prep_moe(fx, weights)
        fout = call_moe(fprep, weights, fids, fwts)
        assert fout.shape == (1, 128)
        assert fout.dtype is torch.bfloat16
        assert fout.device.type == "cuda"
        assert guard.call_count == 0


@REQUIRE_MOE_GPU
@pytest.mark.parametrize(
    ("weight_format", "group_size"),
    [
        ("convrot_trellis", 64),
        pytest.param(
            "convrot_int8",
            64,
            marks=pytest.mark.skipif(
                not MOE_GPU_AVAILABLE,
                reason="requires supported ConvRot INT8 GPU target (ROCm or NVIDIA SM80+)",
            ),
        ),
    ],
)
def test_gpu_torch_compile_fullgraph(weight_format: MoEFormat, group_size: int) -> None:
    torch._dynamo.reset()
    torch.manual_seed(420 + group_size)
    weights = make_moe_weights(
        3,
        256,
        256,
        weight_format=weight_format,
        group_size=group_size,
        dtype=torch.bfloat16,
        device="cuda",
        seed=421 + group_size,
    )
    x = torch.randn((1, 256), device="cuda", dtype=torch.bfloat16)
    ids = torch.tensor([[0, 2]], device="cuda", dtype=torch.int64)
    wts = torch.tensor([[0.6, 0.4]], device="cuda", dtype=torch.bfloat16)
    slot_map = torch.tensor([2, -1, 0], device="cuda", dtype=torch.int64)

    def run_functional(inp: torch.Tensor, r_ids: torch.Tensor, r_wts: torch.Tensor) -> torch.Tensor:
        return call_moe(inp, weights, r_ids, r_wts, expert_to_slot=slot_map)

    def run_prepared(inp: torch.Tensor, r_ids: torch.Tensor, r_wts: torch.Tensor) -> torch.Tensor:
        prep = prep_moe(inp, weights)
        return call_moe(prep, weights, r_ids, r_wts, expert_to_slot=slot_map)

    def run_inplace(
        inp: torch.Tensor, r_ids: torch.Tensor, r_wts: torch.Tensor, out_buf: torch.Tensor
    ) -> torch.Tensor:
        return call_moe(
            inp, weights, r_ids, r_wts, expert_to_slot=slot_map, out=out_buf, accumulate=True
        )

    with torch.inference_mode():
        eager_fn = run_functional(x, ids, wts)
        compiled_fn = torch.compile(run_functional, fullgraph=True)(x, ids, wts)
        assert torch.equal(compiled_fn, eager_fn)

        eager_prep = run_prepared(x, ids, wts)
        compiled_prep = torch.compile(run_prepared, fullgraph=True)(x, ids, wts)
        torch.testing.assert_close(compiled_prep, eager_prep, rtol=1e-4, atol=1e-4)

        eager_out = torch.ones_like(x)
        compiled_out = eager_out.clone()
        run_inplace(x, ids, wts, eager_out)
        torch.compile(run_inplace, fullgraph=True)(x, ids, wts, compiled_out)
        assert torch.equal(compiled_out, eager_out)


@REQUIRE_MOE_GPU
def test_gpu_edge_layout_aliasing_and_inference_guards() -> None:
    torch.manual_seed(435)
    weight_format: MoEFormat = "convrot_int8"
    group_size = 64
    weights = make_moe_weights(
        3,
        64,
        64,
        weight_format=weight_format,
        group_size=group_size,
        dtype=torch.bfloat16,
        device="cuda",
        seed=436 + group_size,
    )
    x_2d_t = torch.randn((64, 3), device="cuda", dtype=torch.bfloat16).t()
    ids_2d = torch.tensor([[0, 2], [1, 0], [2, 1]], device="cuda", dtype=torch.int64)
    wts_2d = torch.tensor([[0.6, 0.4], [0.5, 0.5], [0.3, 0.7]], device="cuda", dtype=torch.bfloat16)
    out_2d = call_moe(x_2d_t, weights, ids_2d, wts_2d)
    assert out_2d.is_contiguous()
    assert_matches_reference(
        out_2d,
        reference_for_weights(x_2d_t, weights, ids_2d, wts_2d),
        weight_format=weight_format,
        dtype=torch.bfloat16,
    )

    x_3d_t = torch.randn((2, 3, 64), device="cuda", dtype=torch.bfloat16).transpose(0, 1)
    ids_3d = torch.tensor(
        [[[0, 1], [1, 2]], [[2, 0], [0, 2]], [[1, 0], [2, 1]]],
        device="cuda",
        dtype=torch.int64,
    )
    wts_3d = torch.full((3, 2, 2), 0.5, device="cuda", dtype=torch.bfloat16)
    out_3d = call_moe(x_3d_t, weights, ids_3d, wts_3d)
    assert out_3d.shape == (3, 2, 64)
    assert out_3d.is_contiguous()
    assert_matches_reference(
        out_3d,
        reference_for_weights(x_3d_t, weights, ids_3d, wts_3d),
        weight_format=weight_format,
        dtype=torch.bfloat16,
    )

    # Shifted buf[:-1] / buf[1:] aliasing.
    buf = torch.randn((4, 64), device="cuda", dtype=torch.bfloat16)
    x_shift = buf[:-1]
    out_shift = buf[1:]
    expected_shift = reference_for_weights(x_shift, weights, ids_2d, wts_2d)
    call_moe(x_shift, weights, ids_2d, wts_2d, out=out_shift)
    assert_matches_reference(
        out_shift,
        expected_shift,
        weight_format=weight_format,
        dtype=torch.bfloat16,
    )

    # Inference-tensor out outside inference_mode fails before any GPU write.
    with torch.inference_mode():
        inf_out = torch.full((2, 64), 5.0, device="cuda", dtype=torch.bfloat16)
    for empty_k in (False, True):
        r_ids = ids_2d[:2, :0] if empty_k else ids_2d[:2]
        r_wts = wts_2d[:2, :0] if empty_k else wts_2d[:2]
        with pytest.raises(RuntimeError, match="InferenceMode"):
            call_moe(buf[:2], weights, r_ids, r_wts, out=inf_out, accumulate=False)
        assert torch.equal(inf_out, torch.full((2, 64), 5.0, device="cuda", dtype=torch.bfloat16))

    # Direct custom-op validation before GPU mutation and _neg_view rejection on out.
    bad_out = torch.full((1, 5), 8.0, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="out tensor"):
        torch.ops.piper_kernels.moe_ffn_(
            buf[:1],
            ids_2d[:1, :0],
            wts_2d[:1, :0],
            weights.gate_up_qdata,
            weights.gate_up_scale,
            weights.down_qdata,
            weights.down_scale,
            bad_out,
            group_size=weights.group_size,
        )
    assert torch.equal(bad_out, torch.full((1, 5), 8.0, device="cuda", dtype=torch.bfloat16))

    neg_backing = torch.full((1, 64), 3.0, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="negated or conjugated"):
        call_moe(buf[:1], weights, ids_2d[:1], wts_2d[:1], out=torch._neg_view(neg_backing))
    assert torch.equal(neg_backing, torch.full((1, 64), 3.0, device="cuda", dtype=torch.bfloat16))

    # Compiled aot_eager rejects out aliasing weight storage before overwriting it.
    orig_scale = weights.down_scale.clone()
    f32_w = MoEFixture.from_quantized(
        weights.gate_up_qdata,
        weights.gate_up_scale,
        weights.down_qdata,
        weights.down_scale,
        logical_dtype=torch.float32,
        group_size=weights.group_size,
    )
    f32_x = torch.randn((2, 64), device="cuda", dtype=torch.float32)
    f32_w_wts = torch.tensor([[0.6, 0.4], [0.5, 0.5]], device="cuda", dtype=torch.float32)

    @torch.compile(fullgraph=True, backend="aot_eager")
    def gpu_alias_out(
        inp: torch.Tensor,
        alias_w: MoEFixture = f32_w,
        alias_ids: torch.Tensor = ids_2d[:2],
        alias_wts: torch.Tensor = f32_w_wts,
    ) -> torch.Tensor:
        return call_moe(inp, alias_w, alias_ids, alias_wts, out=alias_w.down_scale[1:])

    with pytest.raises(Exception, match="alias weight storage"):
        gpu_alias_out(f32_x)
    assert torch.equal(weights.down_scale, orig_scale)


@REQUIRE_MOE_GPU
def test_gpu_numerical_overflow_zero_scale_and_bf16_parity() -> None:
    torch.manual_seed(439)
    # 1. Wide FP16 ConvRot INT8 unfused preparation (H=16400, ±24000 -> rotated 96000).
    sign16 = torch.tensor(
        [1, 1, 1, -1, 1, 1, 1, -1, 1, 1, 1, -1, -1, -1, -1, 1],
        device="cuda",
        dtype=torch.float16,
    )
    x_wide = (sign16.repeat(16400 // 16) * 24000.0).unsqueeze(0)
    up_w_wide, down_w_wide = make_dense_weights(
        1, 16400, 16, dtype=torch.float16, device="cuda", seed=440
    )
    up_w_wide = up_w_wide * 1e-3
    w_wide = MoEFixture.from_hp(up_w_wide, down_w_wide, weight_format="convrot_int8", group_size=16)
    wide_ids = torch.zeros((1, 1), device="cuda", dtype=torch.int64)
    wide_wts = torch.ones((1, 1), device="cuda", dtype=torch.float16)
    prep_wide = prep_moe(x_wide, w_wide)
    assert prep_wide.scale is not None
    assert torch.isfinite(prep_wide.scale).all()
    actual_wide = call_moe(prep_wide, w_wide, wide_ids, wide_wts)
    expected_wide = reference_for_weights(x_wide, w_wide, wide_ids, wide_wts)
    assert torch.isfinite(actual_wide).all()
    assert float(actual_wide.abs().max()) > 0.0
    assert_matches_reference(
        actual_wide, expected_wide, weight_format="convrot_int8", dtype=torch.float16
    )


@REQUIRE_CUDA_GPU
@pytest.mark.parametrize("weight_format", ["unquantized", "convrot_int8", "convrot_trellis"])
def test_gpu_sm75_rejects_without_mutating_out(
    monkeypatch: pytest.MonkeyPatch,
    weight_format: MoEFormat,
) -> None:
    torch.manual_seed(446)
    weights = make_moe_weights(
        3,
        128,
        128,
        weight_format=weight_format,
        group_size=0 if weight_format == "unquantized" else 64,
        dtype=torch.float16,
        device="cuda",
    )
    x = torch.randn((1, 128), device="cuda", dtype=torch.float16)
    ids = torch.tensor([[0, 2]], device="cuda", dtype=torch.int64)
    wts = torch.tensor([[0.6, 0.4]], device="cuda", dtype=torch.float16)
    slot_map = torch.tensor([2, -1, 0], device="cuda", dtype=torch.int64)
    out = torch.full_like(x, 7.0)
    out_ver = out._version

    # Initialize Triton driver before stubbing torch.version.hip so isolated ROCm runs keep HIP.
    assert triton.runtime.driver.active is not None
    mock_cuda_target(monkeypatch, (7, 5))

    def _call() -> None:
        with pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"):
            call_moe(x, weights, ids, wts, expert_to_slot=slot_map, out=out, accumulate=True)

    _, launches = record_triton_launches(_call)
    assert launches == []
    assert torch.all(out == 7.0)
    assert out._version == out_ver


@REQUIRE_MOE_GPU
def test_gpu_cuda_graph_replay_slot_updates() -> None:
    torch.manual_seed(514)
    weights = make_moe_weights(
        4,
        256,
        256,
        weight_format="convrot_int8",
        group_size=64,
        dtype=torch.bfloat16,
        device="cuda",
        seed=515,
    )
    x = torch.randn((1, 256), device="cuda", dtype=torch.bfloat16)
    ids = torch.tensor([[0, 2]], device="cuda", dtype=torch.int64)
    wts = torch.tensor([[0.6, 0.4]], device="cuda", dtype=torch.bfloat16)
    slot_map = torch.tensor([1, -1, 3, -1], device="cuda", dtype=torch.int64)
    out = torch.empty_like(x)

    # Warm up Triton compilation before graph capture.
    call_moe(x, weights, ids, wts, expert_to_slot=slot_map, out=out, accumulate=True)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        call_moe(x, weights, ids, wts, expert_to_slot=slot_map, out=out, accumulate=True)

    # Replay 1: hit case
    init_1 = torch.full((1, 256), 0.5, device="cuda", dtype=torch.bfloat16)
    out.copy_(init_1)
    graph.replay()
    exp_1 = call_moe(
        x, weights, ids, wts, expert_to_slot=slot_map, out=init_1.clone(), accumulate=True
    )
    assert torch.equal(out, exp_1)

    # Replay 2: all-miss in-place update -> preserves out unchanged
    slot_map.fill_(-1)
    sentinel = torch.full((1, 256), -0.0, device="cuda", dtype=torch.bfloat16)
    out.copy_(sentinel)
    graph.replay()
    assert torch.signbit(out).all()

    # Replay 3: different hit routing & weights mutated in place
    slot_map.copy_(torch.tensor([2, 0, -1, 1], device="cuda", dtype=torch.int64))
    ids.copy_(torch.tensor([[3, 1]], device="cuda", dtype=torch.int64))
    wts.copy_(torch.tensor([[0.3, 0.7]], device="cuda", dtype=torch.bfloat16))
    init_3 = torch.full((1, 256), -1.0, device="cuda", dtype=torch.bfloat16)
    out.copy_(init_3)
    graph.replay()
    exp_3 = call_moe(
        x, weights, ids, wts, expert_to_slot=slot_map, out=init_3.clone(), accumulate=True
    )
    assert torch.equal(out, exp_3)


@REQUIRE_MULTI_MOE_GPU
def test_gpu_noncurrent_device_preserves_caller_device() -> None:
    torch.manual_seed(470)
    with torch.cuda.device(0):
        target_device = torch.device("cuda", 1)
        x = torch.randn((1, 256), device=target_device, dtype=torch.bfloat16)
        ids = torch.tensor([[1, 0]], device=target_device, dtype=torch.int64)
        wts = torch.tensor([[0.55, 0.45]], device=target_device, dtype=torch.bfloat16)
        weights = make_moe_weights(
            2,
            256,
            256,
            weight_format="convrot_int8",
            group_size=64,
            dtype=torch.bfloat16,
            device=target_device,
            seed=535,
        )
        prepared = prep_moe(x, weights)
        assert torch.cuda.current_device() == 0
        assert prepared.data.device == target_device
        actual = call_moe(prepared, weights, ids, wts)
        assert torch.cuda.current_device() == 0
        assert actual.device == target_device
        expected = reference_for_weights(x, weights, ids, wts)
        assert_matches_reference(
            actual,
            expected,
            weight_format="convrot_int8",
            dtype=torch.bfloat16,
        )


@REQUIRE_MOE_GPU
def test_gpu_small_batch_matches_reference() -> None:
    weight_format: MoEFormat = "convrot_int8"
    group_size = 64
    torch.manual_seed(500 + group_size)
    weights = make_moe_weights(
        4,
        256,
        256,
        weight_format=weight_format,
        group_size=group_size,
        dtype=torch.bfloat16,
        device="cuda",
        seed=501 + group_size,
    )
    slot_map = torch.tensor([3, -1, 1, -1, 0, 2], device="cuda", dtype=torch.int64)
    for rows in (2, 4, 8, 16, 20):
        x = torch.randn((rows, 256), device="cuda", dtype=torch.bfloat16)
        ids = torch.randint(0, 6, (rows, 3), device="cuda", dtype=torch.int64)
        wts = torch.rand((rows, 3), device="cuda", dtype=torch.bfloat16) + 0.1
        actual = call_moe(x, weights, ids, wts, expert_to_slot=slot_map)
        expected = reference_for_weights(x, weights, ids, wts, expert_to_slot=slot_map)
        assert_matches_reference(
            actual, expected, weight_format=weight_format, dtype=torch.bfloat16
        )

    # Multi-wave prepared input reuse + out=x aliasing across a small batch.
    x_wave = torch.randn((6, 256), device="cuda", dtype=torch.bfloat16)
    ids_wave = torch.tensor(
        [[0, 2, 4, 5], [1, 3, 2, 0], [4, 5, 1, 2], [0, 3, 4, 1], [5, 2, 0, 3], [2, 4, 5, 0]],
        device="cuda",
        dtype=torch.int64,
    )
    wts_wave = torch.full((6, 4), 0.25, device="cuda", dtype=torch.bfloat16)
    wave1 = torch.tensor([3, -1, 1, -1, -1, -1], device="cuda", dtype=torch.int64)
    wave2 = torch.tensor([-1, -1, -1, -1, 0, 2], device="cuda", dtype=torch.int64)
    prep = prep_moe(x_wave, weights)
    expected_full = call_moe(prep, weights, ids_wave, wts_wave, expert_to_slot=slot_map)
    out_wave = x_wave.clone()
    call_moe(
        prep,
        weights,
        ids_wave,
        wts_wave,
        expert_to_slot=wave1,
        out=out_wave,
        accumulate=False,
    )
    call_moe(
        prep,
        weights,
        ids_wave,
        wts_wave,
        expert_to_slot=wave2,
        out=out_wave,
        accumulate=True,
    )
    rtol = 1e-2 if weight_format != "convrot_int8" else 2e-2
    atol = 1e-2 if weight_format != "convrot_int8" else 2e-2
    torch.testing.assert_close(out_wave, expected_full, rtol=rtol, atol=atol)

    # FP16 and FP32 parity at M=4 (nodot) and M=8 (dot/nodot), plus activations & packing variants.
    for dtype in (torch.float16, torch.float32):
        w_dt = make_moe_weights(
            4,
            256,
            256,
            weight_format=weight_format,
            group_size=group_size,
            dtype=dtype,
            device="cuda",
            seed=520 + group_size,
        )
        for rows in (4, 8):
            x_dt = torch.randn((rows, 256), device="cuda", dtype=dtype)
            ids_dt = torch.randint(0, 4, (rows, 3), device="cuda", dtype=torch.int64)
            wts_dt = torch.rand((rows, 3), device="cuda", dtype=dtype) + 0.1
            assert_matches_reference(
                call_moe(x_dt, w_dt, ids_dt, wts_dt),
                reference_for_weights(x_dt, w_dt, ids_dt, wts_dt),
                weight_format=weight_format,
                dtype=dtype,
            )

    for activation_fn, up_first in (("swiglu", True), ("gelu_tanh", False)):
        w_act = make_moe_weights(
            4,
            256,
            256,
            weight_format=weight_format,
            group_size=group_size,
            activation_fn=activation_fn,
            up_first=up_first,
            dtype=torch.bfloat16,
            device="cuda",
            seed=540 + int(up_first),
        )
        x_act = torch.randn((8, 256), device="cuda", dtype=torch.bfloat16)
        ids_act = torch.randint(0, 4, (8, 3), device="cuda", dtype=torch.int64)
        wts_act = torch.rand((8, 3), device="cuda", dtype=torch.bfloat16) + 0.1
        assert_matches_reference(
            call_moe(x_act, w_act, ids_act, wts_act),
            reference_for_weights(x_act, w_act, ids_act, wts_act),
            weight_format=weight_format,
            dtype=torch.bfloat16,
        )


@REQUIRE_MOE_GPU
def test_gpu_small_batch_edge_cases_and_launch_counts() -> None:
    weight_format: MoEFormat = "convrot_int8"
    group_size = 64
    torch.manual_seed(600 + group_size)
    w = make_moe_weights(
        3,
        256,
        256,
        weight_format=weight_format,
        group_size=group_size,
        dtype=torch.bfloat16,
        device="cuda",
        seed=610 + group_size,
    )
    # 1. Duplicate topk_ids + slot overflow (> 16 hits) + trailing 17th row.
    x_dup = torch.randn((4, 256), device="cuda", dtype=torch.bfloat16)
    ids_dup = torch.tensor(
        [[1, 1, 0, 1], [2, 2, 2, 2], [0, 1, 0, 2], [1, 0, 1, 0]],
        device="cuda",
        dtype=torch.int64,
    )
    wts_dup = torch.tensor(
        [
            [0.4, 0.3, 0.2, 0.1],
            [0.1, 0.2, 0.3, 0.4],
            [0.25, 0.25, 0.25, 0.25],
            [0.5, 0.2, 0.2, 0.1],
        ],
        device="cuda",
        dtype=torch.bfloat16,
    )
    assert_matches_reference(
        call_moe(x_dup, w, ids_dup, wts_dup),
        reference_for_weights(x_dup, w, ids_dup, wts_dup),
        weight_format=weight_format,
        dtype=torch.bfloat16,
    )

    x_ovf = torch.randn((16, 256), device="cuda", dtype=torch.bfloat16)
    ids_ovf = torch.zeros((16, 2), device="cuda", dtype=torch.int64)
    wts_ovf = torch.full((16, 2), 0.5, device="cuda", dtype=torch.bfloat16)
    assert_matches_reference(
        call_moe(x_ovf, w, ids_ovf, wts_ovf),
        reference_for_weights(x_ovf, w, ids_ovf, wts_ovf),
        weight_format=weight_format,
        dtype=torch.bfloat16,
    )

    x_17 = torch.randn((17, 256), device="cuda", dtype=torch.bfloat16)
    ids_17 = torch.randint(0, 3, (17, 2), device="cuda", dtype=torch.int64)
    wts_17 = torch.rand((17, 2), device="cuda", dtype=torch.bfloat16) + 0.1
    assert_matches_reference(
        call_moe(x_17, w, ids_17, wts_17),
        reference_for_weights(x_17, w, ids_17, wts_17),
        weight_format=weight_format,
        dtype=torch.bfloat16,
    )

    # 2. Mixed hit & all-miss rows preserving -0.0 and leaving padded out guard intact.
    backing = torch.full((8, 272), float("nan"), device="cuda", dtype=torch.bfloat16)
    out_view = backing[:, :256]
    out_view.fill_(-0.0)
    slot_map = torch.tensor([2, -1, 0, -1], device="cuda", dtype=torch.int64)
    ids_mix = torch.tensor(
        [
            [0, 2, 1],
            [1, 3, 99],
            [2, 1, 0],
            [-1, 1, 3],
            [3, 3, 1],
            [0, 1, 2],
            [10, -2, 1],
            [2, 2, 0],
        ],
        device="cuda",
        dtype=torch.int64,
    )
    wts_mix = torch.rand((8, 3), device="cuda", dtype=torch.bfloat16) + 0.1
    x_mix = torch.randn((8, 256), device="cuda", dtype=torch.bfloat16)
    expected_mix = reference_for_weights(
        x_mix, w, ids_mix, wts_mix, expert_to_slot=slot_map, out=out_view, accumulate=True
    )
    actual_mix = call_moe(
        x_mix, w, ids_mix, wts_mix, expert_to_slot=slot_map, out=out_view, accumulate=True
    )
    assert actual_mix is out_view
    assert torch.signbit(actual_mix[[1, 3, 4, 6]]).all()
    assert_matches_reference(
        actual_mix[[0, 2, 5, 7]],
        expected_mix[[0, 2, 5, 7]],
        weight_format=weight_format,
        dtype=torch.bfloat16,
    )
    assert torch.isnan(backing[:, 256:]).all()

    # 3. Single-pass batched launch counts across decode GEMV and grouped prefill regimes.
    ids_cnt = torch.tensor([[0, 1], [1, 2], [2, 0], [0, 2]], device="cuda", dtype=torch.int64)
    wts_cnt = torch.full((4, 2), 0.5, device="cuda", dtype=torch.bfloat16)
    x_cnt = torch.randn((4, 256), device="cuda", dtype=torch.bfloat16)
    is_gfx1201 = AcceleratorTarget.from_device(torch.device("cuda")).architecture == "gfx1201"
    max_batched_rows = 8 if is_gfx1201 else 4
    for rows_cnt in (4, 8, 16):
        ids_r = ids_cnt.repeat(rows_cnt // 4, 1)
        wts_r = wts_cnt.repeat(rows_cnt // 4, 1)
        x_r = x_cnt.repeat(rows_cnt // 4, 1)
        _, launches = record_triton_launches(
            lambda x_r=x_r, ids_r=ids_r, wts_r=wts_r, w=w: call_moe(x_r, w, ids_r, wts_r)
        )
        use_gemv = (rdna4_available() or sm80_plus_available()) and rows_cnt <= max_batched_rows
        if use_gemv:
            assert launches.count("moe_bucket_tokens_kernel") == 1
            assert launches.count("moe_int8_gemv_kernel") == 2
        else:
            assert launches.count("moe_prefill_bucket_count_kernel") == 1
            assert launches.count("moe_int8_grouped_gemm_kernel") == 2
        assert launches.count("moe_m1_weighted_reduce_kernel") == 1


@REQUIRE_MOE_GPU
def test_gpu_small_batch_big_k_fallback() -> None:
    torch.manual_seed(640)
    # rows=2, top_k=513 (> _BUCKET_MAX_PAIRS) routes cleanly through prefill bucketing.
    w_tiny = make_moe_weights(
        2,
        16,
        16,
        weight_format="convrot_int8",
        group_size=16,
        dtype=torch.bfloat16,
        device="cuda",
        seed=640,
    )
    x_bigk = torch.randn((2, 16), device="cuda", dtype=torch.bfloat16)
    ids_bigk = (
        torch.arange(513, device="cuda", dtype=torch.int64).remainder(2).unsqueeze(0).repeat(2, 1)
    )
    wts_bigk = torch.full((2, 513), 1.0 / 513.0, device="cuda", dtype=torch.bfloat16)
    assert_matches_reference(
        call_moe(x_bigk, w_tiny, ids_bigk, wts_bigk),
        reference_for_weights(x_bigk, w_tiny, ids_bigk, wts_bigk),
        weight_format="convrot_int8",
        dtype=torch.bfloat16,
    )


@REQUIRE_MOE_GPU
@pytest.mark.parametrize("rows", [4, 8])
def test_gpu_small_batch_cuda_graph_replay(rows: int) -> None:
    weight_format: MoEFormat = "convrot_int8"
    group_size = 64
    torch.manual_seed(700 + group_size + rows)
    weights = make_moe_weights(
        4,
        256,
        256,
        weight_format=weight_format,
        group_size=group_size,
        dtype=torch.bfloat16,
        device="cuda",
        seed=710 + group_size,
    )
    x = torch.randn((rows, 256), device="cuda", dtype=torch.bfloat16)
    ids = torch.tensor([[0, 2]], device="cuda", dtype=torch.int64).repeat(rows, 1)
    wts = torch.tensor([[0.6, 0.4]], device="cuda", dtype=torch.bfloat16).repeat(rows, 1)
    slot_map = torch.tensor([1, -1, 3, -1], device="cuda", dtype=torch.int64)
    out = torch.empty_like(x)
    call_moe(x, weights, ids, wts, expert_to_slot=slot_map, out=out, accumulate=True)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        call_moe(x, weights, ids, wts, expert_to_slot=slot_map, out=out, accumulate=True)

    init_1 = torch.full((rows, 256), 0.5, device="cuda", dtype=torch.bfloat16)
    out.copy_(init_1)
    graph.replay()
    exp_1 = call_moe(
        x, weights, ids, wts, expert_to_slot=slot_map, out=init_1.clone(), accumulate=True
    )
    assert torch.equal(out, exp_1)

    slot_map.fill_(-1)
    out.fill_(-0.0)
    graph.replay()
    assert torch.signbit(out).all()

    slot_map.copy_(torch.tensor([2, 0, -1, 1], device="cuda", dtype=torch.int64))
    ids.copy_(torch.tensor([[3, 1]], device="cuda", dtype=torch.int64).repeat(rows, 1))
    wts.copy_(torch.tensor([[0.3, 0.7]], device="cuda", dtype=torch.bfloat16).repeat(rows, 1))
    init_3 = torch.full((rows, 256), -1.0, device="cuda", dtype=torch.bfloat16)
    out.copy_(init_3)
    graph.replay()
    exp_3 = call_moe(
        x, weights, ids, wts, expert_to_slot=slot_map, out=init_3.clone(), accumulate=True
    )
    assert torch.equal(out, exp_3)


@REQUIRE_MOE_GPU
def test_gpu_small_batch_splitk_with_misses() -> None:
    weight_format: MoEFormat = "convrot_int8"
    group_size = 256
    dtype = torch.bfloat16
    torch.manual_seed(770 + group_size)
    weights = make_moe_weights(
        2,
        16384,
        512,
        weight_format=weight_format,
        group_size=group_size,
        dtype=dtype,
        device="cuda",
        seed=771 + group_size,
    )
    slot_map = torch.tensor([1, -1, 0], device="cuda", dtype=torch.int64)
    for rows in (2, 16):
        x = torch.randn((rows, 16384), device="cuda", dtype=dtype)
        ids = torch.tensor(
            [[0, 1], [1, 2], [2, 0], [1, 1]], device="cuda", dtype=torch.int64
        ).repeat((rows + 3) // 4, 1)[:rows]
        wts = torch.tensor(
            [[0.6, 0.4], [0.3, 0.7], [0.5, 0.5], [0.5, 0.5]], device="cuda", dtype=dtype
        ).repeat((rows + 3) // 4, 1)[:rows]
        actual, launches = record_triton_launches(
            lambda x=x, ids=ids, wts=wts: call_moe(
                x, weights, ids, wts, expert_to_slot=slot_map, active_slots_hint=1
            )
        )
        if (rdna4_available() or sm80_plus_available()) and rows <= 2:
            assert "moe_int8_gemv_kernel" in launches
        else:
            assert "moe_int8_grouped_gemm_kernel" in launches
        expected = reference_for_weights(x, weights, ids, wts, expert_to_slot=slot_map)
        assert_matches_reference(actual, expected, weight_format=weight_format, dtype=dtype)

    if rdna4_available() or sm80_plus_available():
        w_narrow = make_moe_weights(
            2,
            16384,
            64,
            weight_format=weight_format,
            group_size=64,
            dtype=dtype,
            device="cuda",
            seed=772 + group_size,
        )
        x2 = torch.randn((2, 16384), device="cuda", dtype=dtype)
        ids2 = torch.tensor([[0, 1], [1, 2]], device="cuda", dtype=torch.int64)
        wts2 = torch.tensor([[0.6, 0.4], [0.3, 0.7]], device="cuda", dtype=dtype)
        actual2, launches2 = record_triton_launches(
            lambda: call_moe(x2, w_narrow, ids2, wts2, expert_to_slot=slot_map, active_slots_hint=1)
        )
        assert "moe_int8_gemv_kernel" in launches2
        assert "moe_splitk_reduce_kernel" not in launches2
        assert_matches_reference(
            actual2,
            reference_for_weights(x2, w_narrow, ids2, wts2, expert_to_slot=slot_map),
            weight_format=weight_format,
            dtype=dtype,
        )


@REQUIRE_MOE_GPU
@pytest.mark.parametrize(
    ("hidden_size", "intermediate_size", "group_size"), [(128, 80, 16), (256, 192, 64)]
)
@pytest.mark.parametrize(
    ("activation_fn", "up_first"), [("swiglu", False), ("swiglu", True), ("gelu_tanh", False)]
)
def test_gpu_small_batch_int8_unaligned_tails(
    hidden_size: int,
    intermediate_size: int,
    group_size: int,
    activation_fn: ActivationKind,
    up_first: bool,
) -> None:
    torch.manual_seed(780 + intermediate_size + int(up_first))
    weights = make_moe_weights(
        3,
        hidden_size,
        intermediate_size,
        weight_format="convrot_int8",
        group_size=group_size,
        activation_fn=activation_fn,
        up_first=up_first,
        dtype=torch.bfloat16,
        device="cuda",
        seed=781 + intermediate_size,
    )
    for rows in (4, 8):
        x = torch.randn((rows, hidden_size), device="cuda", dtype=torch.bfloat16)
        ids = torch.randint(0, 3, (rows, 2), device="cuda", dtype=torch.int64)
        wts = torch.rand((rows, 2), device="cuda", dtype=torch.bfloat16) + 0.1
        assert_matches_reference(
            call_moe(x, weights, ids, wts),
            reference_for_weights(x, weights, ids, wts),
            weight_format="convrot_int8",
            dtype=torch.bfloat16,
        )


@REQUIRE_MOE_GPU
def test_gpu_small_batch_compile_dynamic() -> None:
    weight_format: MoEFormat = "convrot_int8"
    group_size = 64
    torch.manual_seed(720 + group_size)
    weights = make_moe_weights(
        4,
        256,
        256,
        weight_format=weight_format,
        group_size=group_size,
        dtype=torch.bfloat16,
        device="cuda",
        seed=730 + group_size,
    )
    slot_map = torch.tensor([2, -1, 0, 3], device="cuda", dtype=torch.int64)
    rtol = 1e-3 if weight_format != "convrot_int8" else 1e-2
    atol = 1e-3 if weight_format != "convrot_int8" else 1e-2

    def run_closure(inp: torch.Tensor, r_ids: torch.Tensor, r_wts: torch.Tensor) -> torch.Tensor:
        return call_moe(inp, weights, r_ids, r_wts, expert_to_slot=slot_map)

    def run_with_weights(
        inp: torch.Tensor,
        w: MoEFixture,
        r_ids: torch.Tensor,
        r_wts: torch.Tensor,
        s: torch.Tensor,
    ) -> torch.Tensor:
        return call_moe(inp, w, r_ids, r_wts, expert_to_slot=s)

    def run_extras(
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
    counter_closure = CompileCounter()
    compiled_count_closure = torch.compile(
        run_closure, fullgraph=True, dynamic=True, backend=counter_closure
    )
    counter_arg = CompileCounter()
    compiled_count_arg = torch.compile(
        run_with_weights, fullgraph=True, dynamic=True, backend=counter_arg
    )
    with torch.inference_mode():
        # Use M not equal to num_slots (4) so rows==num_slots cannot guard-specialize.
        for rows in (3, 7, 13, 16):
            x_cnt = torch.randn((rows, 256), device="cuda", dtype=torch.bfloat16)
            ids_cnt = torch.randint(0, 4, (rows, 2), device="cuda", dtype=torch.int64)
            wts_cnt = torch.rand((rows, 2), device="cuda", dtype=torch.bfloat16) + 0.1
            compiled_count_closure(x_cnt, ids_cnt, wts_cnt)
            compiled_count_arg(x_cnt, weights, ids_cnt, wts_cnt, slot_map)
    assert counter_closure.frame_count == 1
    assert counter_arg.frame_count == 1

    torch._dynamo.reset()
    compiled_closure = torch.compile(run_closure, fullgraph=True, dynamic=True)
    compiled_arg = torch.compile(run_with_weights, fullgraph=True, dynamic=True)
    compiled_extras = torch.compile(run_extras, fullgraph=True, dynamic=True)
    with torch.inference_mode():
        for rows in (3, 7, 16, 1):
            x_dyn = torch.randn((rows, 256), device="cuda", dtype=torch.bfloat16)
            ids_dyn = torch.randint(0, 4, (rows, 2), device="cuda", dtype=torch.int64)
            wts_dyn = torch.rand((rows, 2), device="cuda", dtype=torch.bfloat16) + 0.1
            eager = run_closure(x_dyn, ids_dyn, wts_dyn)
            torch.testing.assert_close(
                compiled_closure(x_dyn, ids_dyn, wts_dyn), eager, rtol=rtol, atol=atol
            )
            torch.testing.assert_close(
                compiled_arg(x_dyn, weights, ids_dyn, wts_dyn, slot_map),
                eager,
                rtol=rtol,
                atol=atol,
            )
            out_eager = torch.ones_like(x_dyn)
            out_comp = out_eager.clone()
            run_extras(x_dyn, ids_dyn, wts_dyn, out_eager, 2)
            compiled_extras(x_dyn, ids_dyn, wts_dyn, out_comp, 2)
            torch.testing.assert_close(out_comp, out_eager, rtol=rtol, atol=atol)

        x_bad = torch.randn((3, 256), device="cuda", dtype=torch.bfloat16)
        ids_bad = torch.randint(0, 4, (3, 2), device="cuda", dtype=torch.int64)
        wts_bad = torch.rand((3, 2), device="cuda", dtype=torch.bfloat16) + 0.1
        out_bad = torch.ones_like(x_bad)
        for bad_hint in (0, -1, True):
            with pytest.raises((TypeError, ValueError, torch._dynamo.exc.TorchDynamoException)):
                compiled_extras(x_bad, ids_bad, wts_bad, out_bad, bad_hint)


@REQUIRE_MULTI_MOE_GPU
def test_gpu_small_batch_noncurrent_device() -> None:
    torch.manual_seed(760)
    with torch.cuda.device(0):
        target_device = torch.device("cuda", 1)
        x_d1 = torch.randn((8, 256), device=target_device, dtype=torch.bfloat16)
        ids_d1 = torch.randint(0, 2, (8, 2), device=target_device, dtype=torch.int64)
        wts_d1 = torch.rand((8, 2), device=target_device, dtype=torch.bfloat16) + 0.1
        w_d1 = make_moe_weights(
            2,
            256,
            256,
            weight_format="convrot_int8",
            group_size=64,
            dtype=torch.bfloat16,
            device=target_device,
            seed=824,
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


def _select_m1_grid_y_splitk_shape(num_sms: int) -> tuple[int, int, int, int, int]:
    """Return minimal ``(slots, hidden, inter, group_size, est_split_k_up)`` triggering Split-K."""
    if rdna4_available() or sm80_plus_available():
        slots, hidden, inter, group_size = 2, 4096, 64, 64
        est_split_k_up = min((4 * num_sms) // (slots * ((2 * inter) // 4)), 8)
        return slots, hidden, inter, group_size, est_split_k_up
    if num_sms >= 128:
        slots, hidden, inter, group_size = 4, 2048, 512, 256
    elif num_sms >= 64:
        slots, hidden, inter, group_size = 4, 4096, 256, 256
    else:
        slots, hidden, inter, group_size = 4, 8192, 128, 128
    est_split_k_up = min(num_sms // (slots * ((2 * inter) // 64)), 16)
    return slots, hidden, inter, group_size, est_split_k_up


def _assert_m1_grid_y_splitk(ids: torch.Tensor, wts: torch.Tensor, top_k: int) -> None:
    """Exercise flattened fused Split-K up-projection and guard ``up_partial`` peak VRAM."""
    num_sms = torch.cuda.get_device_properties(0).multi_processor_count
    if num_sms < 32:
        return
    sk_slots, sk_h, sk_i, sk_g, est_split_k_up = _select_m1_grid_y_splitk_shape(num_sms)
    w_splitk = make_moe_weights(
        sk_slots,
        sk_h,
        sk_i,
        weight_format="convrot_int8",
        group_size=sk_g,
        dtype=torch.bfloat16,
        device="cuda",
        seed=1006,
    )
    x_splitk = torch.randn((1, sk_h), device="cuda", dtype=torch.bfloat16)
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    actual_sk, launches_sk = record_triton_launches(
        lambda: call_moe(x_splitk, w_splitk, ids, wts, active_slots_hint=sk_slots)
    )
    torch.cuda.synchronize()
    peak_delta = torch.cuda.max_memory_allocated() - baseline
    assert "moe_int8_gemv_kernel" in launches_sk
    assert "moe_splitk_reduce_kernel" not in launches_sk
    assert "moe_int8_activate_quant_kernel" in launches_sk
    # Guard against overlapping up_partial and down_partial allocations in _run_w8a8_chunk.
    up_partial_bytes = max(2, est_split_k_up) * top_k * (2 * sk_i) * 4
    down_partial_bytes = top_k * sk_h * 4
    assert peak_delta < up_partial_bytes + down_partial_bytes
    assert_matches_reference(
        actual_sk,
        independent_moe_oracle(x_splitk, w_splitk, ids, wts),
        weight_format="convrot_int8",
        dtype=torch.bfloat16,
    )


@REQUIRE_MOE_GPU
def test_gpu_m1_top_k_exceeds_cuda_grid_y_limit() -> None:
    torch.manual_seed(1001)
    expected_trellis_gemv = (
        "moe_trellis_dp4a_w8a8_up_swiglu_nvidia_kernel"
        if sm80_plus_available()
        else (
            "moe_trellis_int8_dot4_gemv_amd_kernel"
            if rdna4_available()
            else "moe_int8_grouped_gemm_kernel"
        )
    )
    expected_trellis_wide = (
        "moe_trellis_int8_dot4_up_swiglu_amd_kernel"
        if rdna4_available() and not sm80_plus_available()
        else expected_trellis_gemv
    )
    formats: list[tuple[MoEFormat, int, int, int, str]] = [
        ("convrot_trellis", 64, 256, 256, expected_trellis_gemv),
        # Wide H on ConvRot Trellis M1 (down_proj grid_x * blockDim.x exceeds HIP grid_size_x).
        ("convrot_trellis", 64, 2048, 256, expected_trellis_wide),
    ]
    if MOE_GPU_AVAILABLE:
        formats.append(("convrot_int8", 64, 64, 64, "moe_int8_gemv_kernel"))

    top_k = 70_000
    hit_cols = torch.tensor([0, 35_000, 69_999], device="cuda", dtype=torch.int64)
    ids = torch.full((1, top_k), -1, device="cuda", dtype=torch.int64)
    ids[0, hit_cols] = torch.tensor([0, 1, 0], device="cuda", dtype=torch.int64)
    wts = torch.zeros((1, top_k), device="cuda", dtype=torch.bfloat16)
    wts[0, hit_cols] = torch.tensor([0.3, 0.5, 0.2], device="cuda", dtype=torch.bfloat16)

    for weight_format, group_size, hidden_size, inter_size, expected_kernel in formats:
        weights = make_moe_weights(
            2,
            hidden_size,
            inter_size,
            weight_format=weight_format,
            group_size=group_size,
            dtype=torch.bfloat16,
            device="cuda",
            seed=1002 + hidden_size + inter_size + group_size,
        )
        x = torch.randn((1, hidden_size), device="cuda", dtype=torch.bfloat16)
        actual, launches = record_triton_launches(
            lambda x=x, weights=weights: call_moe(x, weights, ids, wts, active_slots_hint=2)
        )
        assert expected_kernel in launches
        if rdna4_available() and weight_format == "convrot_trellis":
            assert "moe_trellis_int8_dot4_down_fused_coop_amd_kernel" in launches
        elif sm80_plus_available() and weight_format == "convrot_trellis":
            assert "moe_trellis_dp4a_w8a8_down_fused_nvidia_kernel" in launches
        elif (rdna4_available() or sm80_plus_available()) and weight_format == "convrot_int8":
            assert "moe_int8_down_fused_kernel" in launches
        else:
            assert "moe_m1_weighted_reduce_kernel" in launches
        assert "moe_int8_activate_quant_kernel" in launches
        if weight_format == "convrot_trellis":
            assert_trellis_decode_matches_oracle(actual, x, weights, ids, wts)
        else:
            assert_matches_reference(
                actual,
                independent_moe_oracle(x, weights, ids, wts),
                weight_format=weight_format,
                dtype=torch.bfloat16,
            )
        del weights, x, actual

    if MOE_GPU_AVAILABLE:
        # rows=2, top_k=70_000 with H=2048, I=512 overflows 512 MiB workspace on a single row,
        # triggering select_moe_execution_regime prefill-to-M1 fallback.
        w_int8 = make_moe_weights(
            2,
            2048,
            512,
            weight_format="convrot_int8",
            group_size=64,
            dtype=torch.bfloat16,
            device="cuda",
            seed=1005,
        )
        x_two = torch.randn((2, 2048), device="cuda", dtype=torch.bfloat16)
        ids_two = ids.repeat(2, 1)
        wts_two = wts.repeat(2, 1)
        actual_two, launches_two = record_triton_launches(
            lambda: call_moe(x_two, w_int8, ids_two, wts_two, active_slots_hint=2)
        )
        assert "moe_int8_gemv_kernel" in launches_two
        assert "moe_int8_down_fused_kernel" in launches_two
        assert_matches_reference(
            actual_two,
            independent_moe_oracle(x_two, w_int8, ids_two, wts_two),
            weight_format="convrot_int8",
            dtype=torch.bfloat16,
        )
        del w_int8, x_two, ids_two, wts_two, actual_two
        _assert_m1_grid_y_splitk(ids, wts, top_k)


@REQUIRE_MOE_GPU
def test_gpu_int8_decoupled_wide_tiled_misses_splitk_compile_and_cuda_graph() -> None:
    torch.manual_seed(1300)
    # 1) Wide intermediate_size (> 4096 threshold) exercises both split-I (num_pairs <= 128)
    # and the 2-pass single-CTA fallback (num_pairs > 128), plus partial-tail width 4608.
    for up_first in (False, True):
        w_wide = make_moe_weights(
            2,
            256,
            6144,
            weight_format="convrot_int8",
            group_size=64,
            activation_fn="swiglu",
            up_first=up_first,
            gate_bound=1.5,
            up_bound=2.0,
            dtype=torch.bfloat16,
            device="cuda",
            seed=1301 + int(up_first),
        )
        for rows in (1, 4, 32, 65):
            xw = torch.randn((rows, 256), device="cuda", dtype=torch.bfloat16) * 3.5
            idsw = torch.randint(0, 2, (rows, 2), device="cuda", dtype=torch.int64)
            wtsw = torch.full((rows, 2), 0.5, device="cuda", dtype=torch.bfloat16)
            actual_w, launches_w = record_triton_launches(
                lambda xw=xw, w_wide=w_wide, idsw=idsw, wtsw=wtsw: call_moe(xw, w_wide, idsw, wtsw)
            )
            assert "moe_int8_activate_quant_kernel" in launches_w
            assert ("moe_int8_quantize_split_kernel" in launches_w) == (rows * 2 <= 128)
            assert "convrot_int8_rotate_quantize_rows_kernel" not in launches_w[1:]
            expected_w = reference_for_weights(xw, w_wide, idsw, wtsw)
            assert_matches_reference(
                actual_w, expected_w, weight_format="convrot_int8", dtype=torch.bfloat16
            )

    # 2) Missed slots + split_k_up > 1 + accumulate=False/True verify mid=torch.empty safety.
    w_sk = make_moe_weights(
        2,
        4096,
        512,
        weight_format="convrot_int8",
        group_size=64,
        activation_fn="swiglu",
        up_first=False,
        gate_bound=2.0,
        up_bound=2.0,
        dtype=torch.bfloat16,
        device="cuda",
        seed=1310,
    )
    slot_map = torch.tensor([0, -1, 1], device="cuda", dtype=torch.int64)
    for rows in (1, 4, 24):
        xs = torch.randn((rows, 4096), device="cuda", dtype=torch.bfloat16) * 2.5
        ids_miss = torch.tensor([[1, 2]] * rows, device="cuda", dtype=torch.int64)
        ids_all_miss = torch.full((rows, 2), 1, device="cuda", dtype=torch.int64)
        wtss = torch.tensor([[0.7, 0.3]] * rows, device="cuda", dtype=torch.bfloat16)

        actual_m = call_moe(xs, w_sk, ids_miss, wtss, expert_to_slot=slot_map)
        expected_m = reference_for_weights(xs, w_sk, ids_miss, wtss, expert_to_slot=slot_map)
        assert_matches_reference(
            actual_m, expected_m, weight_format="convrot_int8", dtype=torch.bfloat16
        )

        out_acc = torch.full((rows, 4096), 1.5, device="cuda", dtype=torch.bfloat16)
        ref_acc = reference_for_weights(
            xs, w_sk, ids_all_miss, wtss, expert_to_slot=slot_map, out=out_acc, accumulate=True
        )
        call_moe(
            xs, w_sk, ids_all_miss, wtss, expert_to_slot=slot_map, out=out_acc, accumulate=True
        )
        torch.testing.assert_close(out_acc, ref_acc.to("cuda"), rtol=1e-4, atol=1e-4)

    # 3) GPU torch.compile(fullgraph=True, dynamic=True) & CUDA graph replay with swiglu_clamped.
    w_cg = make_moe_weights(
        3,
        256,
        256,
        weight_format="convrot_int8",
        group_size=64,
        activation_fn="swiglu",
        up_first=False,
        gate_bound=1.5,
        up_bound=2.5,
        dtype=torch.bfloat16,
        device="cuda",
        seed=1320,
    )

    def _gpu_fn(inp: torch.Tensor, inp_ids: torch.Tensor, inp_wts: torch.Tensor) -> torch.Tensor:
        return call_moe(inp, w_cg, inp_ids, inp_wts)

    torch._dynamo.reset()
    counter = CompileCounter()
    compiled_gpu = torch.compile(_gpu_fn, backend=counter, fullgraph=True, dynamic=True)
    for rows in (5, 7, 24):
        xg = torch.randn((rows, 256), device="cuda", dtype=torch.bfloat16) * 2.5
        ig = torch.randint(0, 3, (rows, 2), device="cuda", dtype=torch.int64)
        wg = torch.full((rows, 2), 0.5, device="cuda", dtype=torch.bfloat16)
        assert_matches_reference(
            compiled_gpu(xg, ig, wg),
            reference_for_weights(xg, w_cg, ig, wg),
            weight_format="convrot_int8",
            dtype=torch.bfloat16,
        )
    assert counter.frame_count == 1
    torch._dynamo.reset()

    for rows in (1, 24):
        x_buf = torch.randn((rows, 256), device="cuda", dtype=torch.bfloat16) * 3.0
        ids_buf = torch.randint(0, 3, (rows, 2), device="cuda", dtype=torch.int64)
        wts_buf = torch.full((rows, 2), 0.5, device="cuda", dtype=torch.bfloat16)
        out_buf = torch.empty_like(x_buf)
        # Warm up Triton compilation before graph capture.
        call_moe(x_buf, w_cg, ids_buf, wts_buf, out=out_buf)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            call_moe(x_buf, w_cg, ids_buf, wts_buf, out=out_buf)
        x_buf.copy_(torch.randn_like(x_buf) * 3.0)
        graph.replay()
        torch.cuda.synchronize()
        assert_matches_reference(
            out_buf,
            reference_for_weights(x_buf, w_cg, ids_buf, wts_buf),
            weight_format="convrot_int8",
            dtype=torch.bfloat16,
        )


@REQUIRE_MOE_GPU
def test_gpu_int8_wide_split_i_partial_tail_misses_trellis_and_cuda_graph() -> None:
    torch.manual_seed(1305)
    slot_map = torch.tensor([0, -1, 1], device="cuda", dtype=torch.int64)
    w_tail = make_moe_weights(
        2,
        256,
        4608,
        weight_format="convrot_int8",
        group_size=64,
        activation_fn="swiglu",
        up_first=False,
        dtype=torch.bfloat16,
        device="cuda",
        seed=1305,
    )
    for rows in (1, 4, 24):
        xt = torch.randn((rows, 256), device="cuda", dtype=torch.bfloat16) * 2.5
        ids_miss = torch.tensor([[1, 2]] * rows, device="cuda", dtype=torch.int64)
        ids_all_miss = torch.full((rows, 2), 1, device="cuda", dtype=torch.int64)
        wtst = torch.tensor([[0.7, 0.3]] * rows, device="cuda", dtype=torch.bfloat16)
        actual, launches = record_triton_launches(
            lambda xt=xt, ids_miss=ids_miss, wtst=wtst: call_moe(
                xt, w_tail, ids_miss, wtst, expert_to_slot=slot_map
            )
        )
        assert "moe_int8_quantize_split_kernel" in launches
        expected = reference_for_weights(xt, w_tail, ids_miss, wtst, expert_to_slot=slot_map)
        assert_matches_reference(
            actual, expected, weight_format="convrot_int8", dtype=torch.bfloat16
        )
        out_acc = torch.full((rows, 256), 1.25, device="cuda", dtype=torch.bfloat16)
        ref_acc = reference_for_weights(
            xt,
            w_tail,
            ids_all_miss,
            wtst,
            expert_to_slot=slot_map,
            out=out_acc,
            accumulate=True,
        )
        call_moe(
            xt,
            w_tail,
            ids_all_miss,
            wtst,
            expert_to_slot=slot_map,
            out=out_acc,
            accumulate=True,
        )
        torch.testing.assert_close(out_acc, ref_acc.to("cuda"), rtol=1e-4, atol=1e-4)

    for rows in (1, 24):
        x_buf = torch.randn((rows, 256), device="cuda", dtype=torch.bfloat16) * 3.0
        ids_buf = torch.randint(0, 2, (rows, 2), device="cuda", dtype=torch.int64)
        wts_buf = torch.full((rows, 2), 0.5, device="cuda", dtype=torch.bfloat16)
        out_buf = torch.empty_like(x_buf)
        call_moe(x_buf, w_tail, ids_buf, wts_buf, out=out_buf)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            call_moe(x_buf, w_tail, ids_buf, wts_buf, out=out_buf)
        x_buf.copy_(torch.randn_like(x_buf) * 3.0)
        graph.replay()
        torch.cuda.synchronize()
        assert_matches_reference(
            out_buf,
            reference_for_weights(x_buf, w_tail, ids_buf, wts_buf),
            weight_format="convrot_int8",
            dtype=torch.bfloat16,
        )

    if rdna4_available() or sm80_plus_available():
        w_trellis = make_moe_weights(
            2,
            576,
            4608,
            weight_format="convrot_trellis",
            group_size=64,
            activation_fn="swiglu",
            up_first=False,
            dtype=torch.bfloat16,
            device="cuda",
            seed=1306,
        )
        int8_equiv = decode_trellis_moe_weights_to_int8(w_trellis)
        for rows in (1, 24):
            xtr = torch.randn((rows, 576), device="cuda", dtype=torch.bfloat16) * 2.0
            idstr = torch.randint(0, 2, (rows, 2), device="cuda", dtype=torch.int64)
            wtstr = torch.full((rows, 2), 0.5, device="cuda", dtype=torch.bfloat16)
            actual_tr, launches_tr = record_triton_launches(
                lambda xtr=xtr, idstr=idstr, wtstr=wtstr: call_moe(xtr, w_trellis, idstr, wtstr)
            )
            assert "moe_int8_quantize_split_kernel" in launches_tr
            expected_tr = reference_for_weights(xtr, int8_equiv, idstr, wtstr)
            assert_matches_reference(
                actual_tr, expected_tr, weight_format="convrot_int8", dtype=torch.bfloat16
            )


def _assert_nvidia_dp4a_strided_slabs(w_base: MoEFixture, x_m1: torch.Tensor) -> None:
    """Verify outer-strided weight slabs across vec_u32=4, 2, and 1 match contiguous weights."""
    device = x_m1.device
    ids_hit = torch.tensor([[0, 2]], device=device, dtype=torch.int64)
    wts_hit = torch.tensor([[0.6, 0.4]], device=device, dtype=torch.bfloat16)
    expected = call_moe(x_m1, w_base, ids_hit, wts_hit)
    up_raw = w_base.gate_up_qdata
    dn_raw = w_base.down_qdata
    for pad_elems in (16, 8, 4):
        up_buf = torch.empty(
            (4, up_raw.shape[1] * up_raw.shape[2] + pad_elems), device=device, dtype=torch.int8
        )
        dn_buf = torch.empty(
            (4, dn_raw.shape[1] * dn_raw.shape[2] + pad_elems), device=device, dtype=torch.int8
        )
        up_slab = up_buf[:, : up_raw.shape[1] * up_raw.shape[2]].view_as(up_raw)
        dn_slab = dn_buf[:, : dn_raw.shape[1] * dn_raw.shape[2]].view_as(dn_raw)
        up_slab.copy_(up_raw)
        dn_slab.copy_(dn_raw)
        w_strided = MoEFixture.from_quantized(
            up_slab,
            w_base.gate_up_scale,
            dn_slab,
            w_base.down_scale,
            logical_dtype=torch.bfloat16,
            group_size=64,
            activation_fn="swiglu",
        )
        out_s, s_launches = record_triton_launches(
            lambda w_s=w_strided: call_moe(x_m1, w_s, ids_hit, wts_hit)
        )
        assert "moe_int8_gemv_kernel" in s_launches
        assert "moe_int8_down_fused_kernel" in s_launches
        assert torch.equal(out_s, expected)

    # Unaligned slot stride (stride(0) % 4 != 0) falls back cleanly to grouped GEMM.
    up_unaligned_buf = torch.empty(
        (4, up_raw.shape[1] * up_raw.shape[2] + 1), device=device, dtype=torch.int8
    )
    up_unaligned = up_unaligned_buf[:, : up_raw.shape[1] * up_raw.shape[2]].view_as(up_raw)
    up_unaligned.copy_(up_raw)
    w_unaligned = MoEFixture.from_quantized(
        up_unaligned,
        w_base.gate_up_scale,
        w_base.down_qdata,
        w_base.down_scale,
        logical_dtype=torch.bfloat16,
        group_size=64,
        activation_fn="swiglu",
    )
    out_u, u_launches = record_triton_launches(
        lambda: call_moe(x_m1, w_unaligned, ids_hit, wts_hit)
    )
    assert u_launches.count("moe_int8_grouped_gemm_kernel") == 2
    assert "moe_int8_gemv_kernel" not in u_launches
    assert_matches_reference(
        out_u,
        reference_for_weights(x_m1, w_unaligned, ids_hit, wts_hit),
        weight_format="convrot_int8",
        dtype=torch.bfloat16,
    )


@REQUIRE_SM80_GPU
def test_gpu_nvidia_int8_dp4a_gemv_tails_misses_and_slabs() -> None:
    """Exercise NVIDIA SM80+ INT8 dp4a GEMV tails, dtypes, misses, slabs, and down Split-K."""
    device = torch.device("cuda")
    torch.manual_seed(1501)

    for idx, (hidden, inter, group_size, dtype) in enumerate(
        (
            (2048, 768, 64, torch.bfloat16),
            (512, 512, 64, torch.float16),
            (256, 256, 64, torch.float32),
            (272, 272, 16, torch.bfloat16),
            (144, 112, 16, torch.bfloat16),
        )
    ):
        w = make_moe_weights(
            4,
            hidden,
            inter,
            weight_format="convrot_int8",
            group_size=group_size,
            dtype=dtype,
            device=device,
            seed=1510 + idx,
        )
        for rows in (1, 4, 8):
            x = torch.randn((rows, hidden), device=device, dtype=dtype) * 0.25
            ids = torch.randint(0, 4, (rows, 2), device=device, dtype=torch.int64)
            wts = (torch.rand((rows, 2), device=device, dtype=dtype) + 0.1).to(dtype)
            actual, launches = record_triton_launches(
                lambda x=x, w=w, ids=ids, wts=wts: call_moe(x, w, ids, wts)
            )
            assert "moe_int8_gemv_kernel" in launches
            if rows == 1:
                assert "moe_int8_down_fused_kernel" in launches
            else:
                assert launches.count("moe_int8_gemv_kernel") == 2
            assert_matches_reference(
                actual,
                reference_for_weights(x, w, ids, wts),
                weight_format="convrot_int8",
                dtype=dtype,
            )

    # M=1 fused down: all-miss -0.0 preservation, NaN router weights on miss, non-contig out.
    w_miss = make_moe_weights(
        4,
        256,
        768,
        weight_format="convrot_int8",
        group_size=64,
        dtype=torch.bfloat16,
        device=device,
        seed=1530,
    )
    x_m1 = torch.randn((1, 256), device=device, dtype=torch.bfloat16) * 0.25
    slot_map = torch.tensor([2, -1, 0, -1], device=device, dtype=torch.int64)
    backing = torch.full((1, 272), float("nan"), device=device, dtype=torch.bfloat16)
    out_view = backing[:, :256]
    out_view.fill_(-0.0)
    ids_all_miss = torch.tensor([[1, 3, -1, 99]], device=device, dtype=torch.int64)
    wts_nan = torch.full((1, 4), float("nan"), device=device, dtype=torch.bfloat16)
    _, miss_launches = record_triton_launches(
        lambda: call_moe(
            x_m1,
            w_miss,
            ids_all_miss,
            wts_nan,
            expert_to_slot=slot_map,
            out=out_view,
            accumulate=True,
        )
    )
    assert "moe_int8_down_fused_kernel" in miss_launches
    assert torch.signbit(out_view).all()
    assert (out_view == 0).all()
    assert torch.isnan(backing[:, 256:]).all()

    ids_partial = torch.tensor([[0, 1, 2, 3]], device=device, dtype=torch.int64)
    wts_partial = torch.tensor(
        [[0.6, float("nan"), 0.4, float("nan")]], device=device, dtype=torch.bfloat16
    )
    out_part = backing[:, :256]
    out_part.fill_(0.5)
    expected_part = reference_for_weights(
        x_m1,
        w_miss,
        ids_partial,
        wts_partial,
        expert_to_slot=slot_map,
        out=out_part.clone(),
        accumulate=True,
    )
    call_moe(
        x_m1,
        w_miss,
        ids_partial,
        wts_partial,
        expert_to_slot=slot_map,
        out=out_part,
        accumulate=True,
    )
    assert torch.isnan(backing[:, 256:]).all()
    assert_matches_reference(
        out_part, expected_part, weight_format="convrot_int8", dtype=torch.bfloat16
    )
    _assert_nvidia_dp4a_strided_slabs(w_miss, x_m1)


@REQUIRE_SM80_GPU
def test_gpu_nvidia_int8_dp4a_gemv_regimes_splitk_and_compile() -> None:
    """Verify down Split-K, sparse prefill vs Tensor-Core cutoff, and dynamic torch.compile."""
    device = torch.device("cuda")
    torch.manual_seed(1535)

    # 1. Down-projection Split-K (H=64 -> dn_n_tiles=16; I=16384 -> weight_bytes=1 MiB).
    if torch.cuda.get_device_properties(0).multi_processor_count >= 16:
        w_dn_sk = make_moe_weights(
            2,
            64,
            16384,
            weight_format="convrot_int8",
            group_size=64,
            dtype=torch.bfloat16,
            device=device,
            seed=1535,
        )
        x_dn_sk = torch.randn((1, 64), device=device, dtype=torch.bfloat16) * 0.25
        ids_dn = torch.tensor([[0, 1]], device=device, dtype=torch.int64)
        wts_dn = torch.tensor([[0.6, 0.4]], device=device, dtype=torch.bfloat16)
        out_dn_sk, dn_sk_launches = record_triton_launches(
            lambda: call_moe(x_dn_sk, w_dn_sk, ids_dn, wts_dn, active_slots_hint=1)
        )
        assert dn_sk_launches.count("moe_int8_gemv_kernel") == 2
        assert "moe_int8_down_fused_kernel" not in dn_sk_launches
        assert "moe_m1_weighted_reduce_kernel" in dn_sk_launches
        assert_matches_reference(
            out_dn_sk,
            reference_for_weights(x_dn_sk, w_dn_sk, ids_dn, wts_dn),
            weight_format="convrot_int8",
            dtype=torch.bfloat16,
        )

    # 2. Sparse mid-batch prefill (avg_m<=4 -> dp4a bm=8) vs dense (avg_m>=8 -> grouped GEMM)
    #    and single-frame torch.compile(fullgraph=True, dynamic=True) across all regimes.
    w_reg = make_moe_weights(
        16,
        512,
        768,
        weight_format="convrot_int8",
        group_size=64,
        dtype=torch.bfloat16,
        device=device,
        seed=1540,
    )

    def _make_reg_batch(rows: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = torch.randn((rows, 512), device=device, dtype=torch.bfloat16) * 0.25
        ids = (torch.arange(rows * 2, device=device, dtype=torch.int64) % 16).view(rows, 2)
        wts = torch.full((rows, 2), 0.5, device=device, dtype=torch.bfloat16)
        return x, ids, wts

    batches = {rows: _make_reg_batch(rows) for rows in (1, 4, 16, 32, 64, 128, 256, 512)}
    eager_outs: dict[int, torch.Tensor] = {}
    for rows, (xb, idsb, wtsb) in batches.items():
        out_b, launches_b = record_triton_launches(
            lambda xb=xb, idsb=idsb, wtsb=wtsb: call_moe(xb, w_reg, idsb, wtsb)
        )
        eager_outs[rows] = out_b
        if rows == 1:
            assert "moe_int8_gemv_kernel" in launches_b
            assert "moe_int8_down_fused_kernel" in launches_b
        elif rows <= 32:
            assert launches_b.count("moe_int8_gemv_kernel") == 2
            assert "moe_int8_grouped_gemm_kernel" not in launches_b
        else:
            assert launches_b.count("moe_int8_grouped_gemm_kernel") == 2
            assert "moe_int8_gemv_kernel" not in launches_b
        assert_matches_reference(
            out_b,
            reference_for_weights(xb, w_reg, idsb, wtsb),
            weight_format="convrot_int8",
            dtype=torch.bfloat16,
        )

    # 3. Verify FP16 and FP32 dense-tier (64x128x128) prefill parity with hoisted input_scale.
    for extra_dtype in (torch.float16, torch.float32):
        w_extra = make_moe_weights(
            4,
            256,
            256,
            weight_format="convrot_int8",
            group_size=64,
            dtype=extra_dtype,
            device=device,
            seed=1550 + extra_dtype.itemsize,
        )
        x_extra = torch.randn((128, 256), device=device, dtype=extra_dtype) * 0.25
        ids_extra = (torch.arange(256, device=device, dtype=torch.int64) % 4).view(128, 2)
        wts_extra = torch.full((128, 2), 0.5, device=device, dtype=extra_dtype)
        out_extra, extra_launches = record_triton_launches(
            lambda x_e=x_extra, w_e=w_extra, i_e=ids_extra, wt_e=wts_extra: call_moe(
                x_e, w_e, i_e, wt_e
            )
        )
        assert extra_launches.count("moe_int8_grouped_gemm_kernel") == 2
        assert_matches_reference(
            out_extra,
            reference_for_weights(x_extra, w_extra, ids_extra, wts_extra),
            weight_format="convrot_int8",
            dtype=extra_dtype,
        )

    def _run_reg(inp: torch.Tensor, r_ids: torch.Tensor, r_wts: torch.Tensor) -> torch.Tensor:
        return call_moe(inp, w_reg, r_ids, r_wts)

    torch._dynamo.reset()
    counter = CompileCounter()
    counted = torch.compile(_run_reg, fullgraph=True, dynamic=True, backend=counter)
    with torch.inference_mode():
        # Start at rows >= 2 so Dynamo does not 0/1-specialize dim 0.
        for rows in (4, 16, 32, 64, 128, 256, 512):
            counted(*batches[rows])
    assert counter.frame_count == 1

    torch._dynamo.reset()
    compiled_fn = torch.compile(_run_reg, fullgraph=True, dynamic=True)
    with torch.inference_mode():
        for rows in (1, 4, 16, 32, 64, 128, 256, 512):
            assert torch.equal(compiled_fn(*batches[rows]), eager_outs[rows])
