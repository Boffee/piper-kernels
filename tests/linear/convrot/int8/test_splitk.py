"""Contract and GPU runtime tests for small-M ConvRot INT8 W8A8 Split-K execution."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace

import pytest
import torch
from _accelerators import (
    exact_gfx1201_available,
    exact_sm120_available,
    sm8x_available,
)
from _triton_inspection import capture_triton_launches
from torch.nn import functional as F  # noqa: N812

import piper_kernels.ops  # noqa: F401 - register ConvRot custom ops
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._tuning import TileConfig, WaveSchedule, WaveTile
from piper_kernels.ops import GraphWorkspace
from piper_kernels.ops._linear.convrot.int8 import dispatch as int8_dispatch
from piper_kernels.ops._linear.convrot.int8 import reference
from piper_kernels.ops._linear.convrot.int8._amd import backend as amd_backend_mod
from piper_kernels.ops._linear.convrot.int8._amd import tuning as amd_tuning_mod
from piper_kernels.ops._linear.convrot.int8._nvidia import backend as nvidia_backend_mod
from piper_kernels.ops._linear.convrot.int8._nvidia import tuning as nvidia_tuning_mod
from piper_kernels.ops._linear.convrot.int8.contracts import LinearExecutionPlan
from piper_kernels.weights import ConvRotInt8Tensor

_TUNED_SPLITK_AVAILABLE = exact_gfx1201_available() or exact_sm120_available() or sm8x_available()


def _amd_single_tile_backend(bm: int, bn: int, bk: int) -> amd_backend_mod.AmdBackend:
    base = amd_tuning_mod.ARCH_TUNINGS["gfx1201"]
    return amd_backend_mod.make_backend(
        replace(base, gemm=WaveSchedule(tiles=(WaveTile(TileConfig(bm, bn, bk, 4, 2)),)))
    )


def _nvidia_single_tile_backend(bm: int, bn: int, bk: int) -> nvidia_backend_mod.NvidiaBackend:
    base = nvidia_tuning_mod.ARCH_TUNINGS["sm120"]
    return nvidia_backend_mod.make_backend(
        replace(
            base,
            gemm=WaveSchedule(tiles=(WaveTile(TileConfig(bm, bn, bk, 4, 3, variant="triton")),)),
        )
    )


def test_select_int8_splitk_contracts() -> None:
    gfx1201 = AcceleratorTarget("hip", "gfx1201")
    sm120 = AcceleratorTarget("cuda", "sm120")
    amd_32x128 = _amd_single_tile_backend(32, 128, 64)
    amd_16x128 = _amd_single_tile_backend(16, 128, 64)
    amd_16x64 = _amd_single_tile_backend(16, 64, 256)
    nv_32x64 = _nvidia_single_tile_backend(32, 64, 128)

    # Batches above 16 rows must stay on the single unsplit GEMM.
    assert (
        amd_32x128.select_execution_plan(
            gfx1201, in_features=16384, rows=17, out_features=512, num_sms=32
        ).gemm_split_k
        == 1
    )
    assert (
        amd_32x128.select_execution_plan(
            gfx1201, in_features=4096, rows=32, out_features=2048, num_sms=32
        ).gemm_split_k
        == 1
    )
    # Nearly-full waves (> num_sms // 2 output tiles) must never spill into multiple waves.
    assert (
        amd_16x128.select_execution_plan(
            gfx1201, in_features=16384, rows=1, out_features=3840, num_sms=32
        ).gemm_split_k
        == 1
    )
    assert (
        amd_16x128.select_execution_plan(
            gfx1201, in_features=16384, rows=1, out_features=3072, num_sms=32
        ).gemm_split_k
        == 1
    )
    assert (
        nvidia_backend_mod.BACKEND.select_execution_plan(
            sm120, in_features=4096, rows=8, out_features=4096, num_sms=170
        ).gemm_split_k
        == 1
    )
    # Uneven K partition on 170-SM SM120 selects 14 splits for 97 K-tiles (minimum splits
    # achieving ceil(97 / s) == 7 K-tiles/CTA within 1 wave, zero empty splits).
    assert (
        nv_32x64.select_execution_plan(
            sm120, in_features=12416, rows=1, out_features=704, num_sms=170
        ).gemm_split_k
        == 14
    )
    # Paired projections double column output tiles when sizing Split-K.
    meta_w = torch.empty((512, 16384), device="meta", dtype=torch.int8)
    assert (
        int8_dispatch.LinearBackend(amd_16x64)
        .default_execution_plan(meta_w, target=gfx1201, rows=1, paired=True)
        .gemm_split_k
        == 2
    )
    # Extreme K depth exceeding the signed INT32 per-slice bound disables Split-K.
    assert (
        nv_32x64.select_execution_plan(
            sm120, in_features=4_194_304, rows=1, out_features=2, num_sms=170
        ).gemm_split_k
        == 1
    )
    # Contradictory Split-K plans (grouped swizzle or non-Triton kernel) must be rejected.
    with pytest.raises(ValueError, match="Split-K"):
        LinearExecutionPlan(True, 8, 4, 4, 32, 64, 128, gemm_group_m=8, gemm_split_k=2)
    with pytest.raises(ValueError, match="Split-K"):
        LinearExecutionPlan(True, 8, 4, 4, 128, 256, 128, gemm_kernel="gluon_tma", gemm_split_k=2)


@pytest.mark.parametrize(
    ("backend_kind", "arch", "rows", "out_features", "in_features", "num_sms", "expect_splitk"),
    [
        ("cuda", "sm120", 1, 2560, 5120, 170, True),
        ("cuda", "sm80", 1, 8192, 16384, 108, False),
        ("cuda", "sm120", 32, 512, 16384, 170, False),
        ("cuda", "sm120", 64, 512, 16384, 170, False),
        ("cuda", "sm120", 1, 512, 512, 170, False),
        ("cuda", "sm120", 1, 2, 4_194_304, 170, False),
        ("hip", "gfx1201", 1, 512, 16384, 32, True),
        ("hip", "gfx1201", 1, 1024, 16384, 32, False),
        ("hip", "gfx1201", 1, 2048, 16384, 32, False),
        ("hip", "gfx1200", 1, 512, 16384, 16, False),
        ("hip", "gfx1201", 1, 17408, 5120, 32, False),
        ("hip", "gfx1201", 17, 2048, 4096, 32, False),
        ("hip", "gfx1201", 32, 512, 16384, 32, False),
        ("hip", "gfx1201", 64, 512, 16384, 32, False),
        ("hip", "gfx1201", 1, 512, 512, 32, False),
    ],
)
def test_vendor_plan_splitk_selection_boundaries(
    backend_kind: str,
    arch: str,
    rows: int,
    out_features: int,
    in_features: int,
    num_sms: int,
    expect_splitk: bool,
) -> None:
    target = AcceleratorTarget(backend_kind, arch)
    if backend_kind == "cuda":
        plan = nvidia_backend_mod.BACKEND.select_execution_plan(
            target, in_features=in_features, rows=rows, out_features=out_features, num_sms=num_sms
        )
    else:
        plan = amd_backend_mod.BACKEND.select_execution_plan(
            target, in_features=in_features, rows=rows, out_features=out_features, num_sms=num_sms
        )
    assert (plan.gemm_split_k > 1) is expect_splitk


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm GPU is not available")
@pytest.mark.parametrize(
    ("rows", "in_features", "out_features", "dtype", "bias_dtype"),
    [
        (1, 16384, 512, torch.bfloat16, None),
        (1, 16384, 512, torch.float16, torch.float32),
        (1, 16384, 1024, torch.bfloat16, torch.bfloat16),
        (1, 16640, 512, torch.float32, torch.float16),
        (1, 16896, 512, torch.bfloat16, torch.float32),
        (1, 17152, 512, torch.float16, None),
        (4, 16384, 512, torch.bfloat16, torch.float16),
        (16, 16384, 512, torch.float32, torch.float32),
        (1, 16384, 515, torch.bfloat16, torch.bfloat16),
        (3, 16400, 512, torch.float16, torch.float16),
    ],
)
def test_gpu_splitk_linear_matches_reference(
    rows: int,
    in_features: int,
    out_features: int,
    dtype: torch.dtype,
    bias_dtype: torch.dtype | None,
) -> None:
    torch.manual_seed(410 + rows + out_features)
    group_size = 256 if in_features % 256 == 0 else 16
    qdata = torch.randint(-127, 128, (out_features, in_features), device="cuda", dtype=torch.int8)
    scale = torch.rand((out_features, 1), device="cuda", dtype=torch.float32) * 0.01
    bias = (
        None
        if bias_dtype is None
        else torch.randn(out_features, device="cuda", dtype=bias_dtype) * 0.1
    )
    weight = ConvRotInt8Tensor.from_quantized(
        qdata, scale, group_size=group_size, logical_dtype=dtype
    )
    activation = torch.randn((rows, in_features), device="cuda", dtype=dtype)

    actual = F.linear(activation, weight, bias)
    prepared_q, prepared_scale = torch.ops.piper_kernels.convrot_int8_prepare_input(
        activation, group_size
    )
    expected = reference.linear_prepared(
        prepared_q.cpu(),
        prepared_scale.cpu(),
        qdata.cpu(),
        scale.cpu(),
        dtype,
        None if bias is None else bias.cpu(),
    ).cuda()

    torch.testing.assert_close(
        actual,
        expected,
        rtol=2 * torch.finfo(dtype).eps,
        atol=1e-6,
    )


@pytest.mark.gpu
@pytest.mark.skipif(
    not _TUNED_SPLITK_AVAILABLE,
    reason="requires tuned INT8 Split-K target (gfx1201, SM8x, or SM120)",
)
def test_gpu_splitk_public_linear_launches_splitk_kernels() -> None:
    sm_count = torch.cuda.get_device_properties(0).multi_processor_count
    if sm_count < 8:
        pytest.skip("requires at least 8 SMs or WGPs for INT8 Split-K")
    torch.manual_seed(415)
    out_features, in_features = (512, 16384) if sm_count >= 16 else (256, 32768)
    qdata = torch.randint(-127, 128, (out_features, in_features), device="cuda", dtype=torch.int8)
    scale = torch.rand((out_features, 1), device="cuda", dtype=torch.float32) * 0.01
    weight = ConvRotInt8Tensor.from_quantized(
        qdata, scale, group_size=256, logical_dtype=torch.bfloat16
    )
    activation = torch.randn((1, in_features), device="cuda", dtype=torch.bfloat16)

    # Warm up compilation before recording a clean single execution.
    F.linear(activation, weight)
    with capture_triton_launches() as launched:
        actual = F.linear(activation, weight)

    assert "int8_gemm_splitk_kernel" in launched
    assert "int8_splitk_reduce_kernel" not in launched

    prepared_q, prepared_scale = torch.ops.piper_kernels.convrot_int8_prepare_input(activation, 256)
    expected = reference.linear_prepared(
        prepared_q.cpu(),
        prepared_scale.cpu(),
        qdata.cpu(),
        scale.cpu(),
        torch.bfloat16,
        None,
    ).cuda()
    torch.testing.assert_close(
        actual,
        expected,
        rtol=2 * torch.finfo(torch.bfloat16).eps,
        atol=1e-6,
    )


@pytest.mark.gpu
@pytest.mark.skipif(
    not _TUNED_SPLITK_AVAILABLE,
    reason="requires tuned INT8 Split-K target (gfx1201, SM8x, or SM120)",
)
def test_gpu_splitk_exact_integer_sum_matches_reference() -> None:
    sm_count = torch.cuda.get_device_properties(0).multi_processor_count
    if sm_count < 8:
        pytest.skip("requires at least 8 SMs or WGPs for INT8 Split-K")
    # Use 256 columns (4 N-tiles) so every tuned device with >= 8 SMs splits K,
    # keeping [0..2048) within slice 0 (up to 16 splits) for +33,276,033 (> 2^24).
    in_features, out_features = 32768, 256
    input_q = torch.zeros((1, in_features), device="cuda", dtype=torch.int8)
    weight_q = torch.zeros((out_features, in_features), device="cuda", dtype=torch.int8)

    # Slice 0 [0..2048): +33,276,033 (odd > 2^24, rounds in FP32 partial summation)
    input_q[:, :2047] = -128
    weight_q[:, :2047] = -127
    input_q[:, 2047] = 1
    weight_q[:, 2047] = 1
    # Second half [16384..18431): -33,276,032
    input_q[:, 16384:18431] = -128
    weight_q[:, 16384:18431] = 127
    # Tail [32761..32768): +7
    input_q[:, 32761:32768] = 1
    weight_q[:, 32761:32768] = 1

    input_scale = torch.ones((1,), device="cuda", dtype=torch.float32)
    weight_scale = torch.ones((out_features,), device="cuda", dtype=torch.float32)

    torch.ops.piper_kernels.convrot_int8_linear_prepared(
        input_q, input_scale, weight_q, weight_scale, None, torch.float32
    )
    with capture_triton_launches() as launched:
        actual = torch.ops.piper_kernels.convrot_int8_linear_prepared(
            input_q, input_scale, weight_q, weight_scale, None, torch.float32
        )
    assert "int8_gemm_splitk_kernel" in launched
    assert "int8_splitk_reduce_kernel" not in launched
    expected = reference.linear_prepared(
        input_q.cpu(), input_scale.cpu(), weight_q.cpu(), weight_scale.cpu(), torch.float32, None
    ).cuda()
    assert torch.equal(actual, torch.full_like(actual, 8.0))
    assert torch.equal(actual, expected)


@pytest.mark.gpu
@pytest.mark.skipif(
    not _TUNED_SPLITK_AVAILABLE,
    reason="requires tuned INT8 Split-K target (gfx1201, SM8x, or SM120)",
)
@pytest.mark.parametrize("use_explicit_pool", [False, True])
def test_gpu_splitk_graph_capture_and_replay(use_explicit_pool: bool) -> None:
    sm_count = torch.cuda.get_device_properties(0).multi_processor_count
    if sm_count < 8:
        pytest.skip("requires at least 8 SMs or WGPs for INT8 Split-K")
    torch.manual_seed(418)
    dev = torch.device("cuda", 0)
    out_features, in_features = (512, 16384) if sm_count >= 16 else (256, 32768)
    input_q = torch.randint(-127, 128, (4, in_features), device=dev, dtype=torch.int8)
    input_scale = torch.rand((4,), device=dev, dtype=torch.float32) * 0.01
    weight_q = torch.randint(-127, 128, (out_features, in_features), device=dev, dtype=torch.int8)
    weight_scale = torch.rand((out_features,), device=dev, dtype=torch.float32) * 0.01
    bias = torch.randn((out_features,), device=dev, dtype=torch.bfloat16) * 0.1

    # Warm up compilation before graph capture.
    _ = torch.ops.piper_kernels.convrot_int8_linear_prepared(
        input_q, input_scale, weight_q, weight_scale, bias, torch.bfloat16
    )
    torch.cuda.synchronize(dev)

    workspace = GraphWorkspace(dev, counter_capacity=256) if use_explicit_pool else None
    graph = torch.cuda.CUDAGraph()
    with workspace if workspace is not None else nullcontext(), torch.cuda.graph(graph):
        out = torch.ops.piper_kernels.convrot_int8_linear_prepared(
            input_q, input_scale, weight_q, weight_scale, bias, torch.bfloat16
        )

    for step in range(8):
        input_q.fill_((step % 5) - 2)
        graph.replay()
        torch.cuda.synchronize(dev)
        expected = reference.linear_prepared(
            input_q.cpu(),
            input_scale.cpu(),
            weight_q.cpu(),
            weight_scale.cpu(),
            torch.bfloat16,
            bias.cpu(),
        ).to(dev)
        torch.testing.assert_close(
            out, expected, rtol=2 * torch.finfo(torch.bfloat16).eps, atol=1e-6
        )


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm GPU is not available")
def test_gpu_splitk_torch_compile_fullgraph() -> None:
    torch._dynamo.reset()
    torch.manual_seed(420)
    in_features, out_features = 16384, 512
    qdata = torch.randint(-127, 128, (out_features, in_features), device="cuda", dtype=torch.int8)
    scale = torch.rand((out_features, 1), device="cuda", dtype=torch.float32) * 0.01
    bias = torch.randn(out_features, device="cuda", dtype=torch.bfloat16) * 0.1
    weight = ConvRotInt8Tensor.from_quantized(
        qdata, scale, group_size=256, logical_dtype=torch.bfloat16
    )
    activation = torch.randn((1, in_features), device="cuda", dtype=torch.bfloat16)

    def projection(inp: torch.Tensor) -> torch.Tensor:
        return F.linear(inp, weight, bias)

    with torch.inference_mode():
        eager = projection(activation)
        compiled = torch.compile(projection, fullgraph=True)(activation)
    assert torch.equal(compiled, eager)


@pytest.mark.gpu
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires at least two GPUs")
def test_gpu_splitk_noncurrent_device_preserves_caller_device() -> None:
    torch.manual_seed(430)
    in_features, out_features = 16384, 512
    with torch.cuda.device(0):
        target_device = torch.device("cuda", 1)
        qdata = torch.randint(
            -127, 128, (out_features, in_features), device=target_device, dtype=torch.int8
        )
        scale = torch.rand((out_features, 1), device=target_device, dtype=torch.float32) * 0.01
        weight = ConvRotInt8Tensor.from_quantized(
            qdata, scale, group_size=256, logical_dtype=torch.bfloat16
        )
        activation = torch.randn((1, in_features), device=target_device, dtype=torch.bfloat16)
        actual = F.linear(activation, weight)
        assert torch.cuda.current_device() == 0
        assert actual.device == target_device
        prepared_q, prepared_scale = torch.ops.piper_kernels.convrot_int8_prepare_input(
            activation, 256
        )
        expected = reference.linear_prepared(
            prepared_q.cpu(),
            prepared_scale.cpu(),
            qdata.cpu(),
            scale.cpu(),
            torch.bfloat16,
            None,
        ).to(target_device)
        assert torch.equal(actual, expected)
