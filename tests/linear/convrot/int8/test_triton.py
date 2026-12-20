"""Shared custom-op tests and NVIDIA low-level utility tests."""

from dataclasses import replace

import pytest
import torch
import triton
import triton.language as tl
from _accelerators import ensure_convrot_int8_linear_ops, exact_sm120_available
from _oracles import rotate_groups
from _triton_inspection import capture_triton_launch_metadata, capture_triton_launches
from torch import nn

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops import Activation, linear_projections
from piper_kernels.ops._linear.convrot.int8 import dispatch as int8_dispatch
from piper_kernels.ops._linear.convrot.int8._nvidia import backend as nvidia_backend
from piper_kernels.ops._linear.convrot.int8.kernels import gemm as int8_kernels
from piper_kernels.ops._linear.convrot.int8.reference import linear, linear_prepared
from piper_kernels.weights import ConvRotInt8Tensor
from piper_kernels.weights._convrot import dispatch as convrot_backend

int8_nvidia = int8_dispatch.select_linear_backend_for_target(AcceleratorTarget("cuda", "sm120"))
assert int8_nvidia is not None


@triton.jit
def _scaled_projection_epilogue_probe(  # noqa: PLR0913, PLR0917
    input_ptr,
    weight_ptr,
    input_scale_ptr,
    weight_scale_ptr,
    output_ptr,
    rows,
    out_features,
    in_features,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
):
    """Exercise ConvRot's reusable scaled accumulator with a non-linear epilogue."""
    offsets_m = tl.program_id(0) * block_m + tl.arange(0, block_m)
    offsets_n = tl.program_id(1) * block_n + tl.arange(0, block_n)
    projected = int8_kernels.scaled_int8_matmul(
        input_ptr,
        weight_ptr,
        input_scale_ptr,
        weight_scale_ptr,
        offsets_m,
        offsets_n,
        rows,
        out_features,
        in_features,
        block_m,
        block_n,
        block_k,
        False,
    )
    # A future attention projection substitutes normalization, RoPE, and
    # quantization here. This probe makes sure the reusable boundary returns an
    # accumulator rather than owning the ordinary BF16 store.
    projected = projected * projected + 0.25
    output_offsets = offsets_m[:, None] * out_features + offsets_n[None, :]
    tl.store(
        output_ptr + output_offsets,
        projected,
        mask=(offsets_m[:, None] < rows) & (offsets_n[None, :] < out_features),
    )


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm GPU is not available")
@pytest.mark.parametrize("group_size", [16, 64, 256])
def test_triton_linear_matches_gpu_reference(group_size: int) -> None:
    torch.manual_seed(9)
    in_features = 2 * group_size
    qdata = torch.randint(-127, 128, (96, in_features), dtype=torch.int8, device="cuda")
    scale = torch.rand(96, 1, dtype=torch.float32, device="cuda") * 0.01
    wrapped = ConvRotInt8Tensor.from_quantized(qdata, scale, group_size=group_size)
    activation = torch.randn(37, in_features, dtype=torch.bfloat16, device="cuda")
    bias = torch.randn(96, dtype=torch.bfloat16, device="cuda")

    expected = linear(activation, qdata, scale, group_size, bias)
    actual = torch.nn.functional.linear(activation, wrapped, bias)
    assert torch.equal(actual, expected)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm GPU is not available")
@pytest.mark.parametrize("bias_dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("compiled", [False, True])
def test_triton_linear_supports_mixed_precision_bias(
    bias_dtype: torch.dtype,
    compiled: bool,
) -> None:
    torch.manual_seed(154)
    in_features, out_features = 256, 96
    qdata = torch.randint(
        -127,
        128,
        (out_features, in_features),
        dtype=torch.int8,
        device="cuda",
    )
    scale = torch.rand(out_features, 1, dtype=torch.float32, device="cuda") * 0.01
    weight = ConvRotInt8Tensor.from_quantized(qdata, scale, group_size=256)
    activation = torch.randn(37, in_features, dtype=torch.bfloat16, device="cuda")
    bias = torch.randn(out_features, dtype=bias_dtype, device="cuda")

    def projection(value: torch.Tensor, offset: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.linear(value, weight, offset)

    expected = linear(activation, qdata, scale, 256, bias)
    call = torch.compile(projection, fullgraph=True) if compiled else projection
    actual = call(activation, bias)

    assert actual.dtype is torch.bfloat16
    assert torch.equal(actual, expected)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm GPU is not available")
def test_scaled_projection_tile_supports_specialized_epilogues() -> None:
    torch.manual_seed(153)
    rows, out_features, in_features = 19, 23, 48
    input_qdata = torch.randint(
        -127,
        128,
        (rows, in_features),
        dtype=torch.int8,
        device="cuda",
    )
    weight_qdata = torch.randint(
        -127,
        128,
        (out_features, in_features),
        dtype=torch.int8,
        device="cuda",
    )
    input_scale = torch.rand(rows, dtype=torch.float32, device="cuda") * 0.01
    weight_scale = torch.rand(out_features, dtype=torch.float32, device="cuda") * 0.01
    actual = torch.empty(rows, out_features, dtype=torch.float32, device="cuda")
    block_m, block_n, block_k = 16, 32, 32

    _scaled_projection_epilogue_probe[
        (triton.cdiv(rows, block_m), triton.cdiv(out_features, block_n))
    ](
        input_qdata,
        weight_qdata,
        input_scale,
        weight_scale,
        actual,
        rows,
        out_features,
        in_features,
        block_m=block_m,
        block_n=block_n,
        block_k=block_k,
    )

    # FP32 exactly represents this short INT8 reduction on CUDA.
    accumulated = input_qdata.float() @ weight_qdata.T.float()
    projected = accumulated * input_scale[:, None] * weight_scale[None, :]
    expected = projected * projected + 0.25
    torch.testing.assert_close(actual, expected)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.parametrize(
    ("in_features", "dtype"),
    [
        (512, torch.float16),
        (5_376, torch.bfloat16),
        (7_168, torch.float16),
        (8_192, torch.bfloat16),
        (9_728, torch.float16),
        (14_336, torch.bfloat16),
        (16_640, torch.float16),
        (28_672, torch.bfloat16),
        (32_768, torch.float16),
    ],
)
@pytest.mark.skipif(torch.version.hip is not None, reason="NVIDIA-only low-level utility")
def test_fused_rotation_quantization_matches_fp32_rotation_exactly(
    in_features: int,
    dtype: torch.dtype,
) -> None:
    torch.manual_seed(63)
    rows = 7
    activation = torch.randn(rows, in_features, dtype=dtype, device="cuda")
    rotated = torch.empty_like(activation, dtype=torch.float32)
    expected_qdata = torch.empty_like(activation, dtype=torch.int8)
    expected_scale = torch.empty(rows, dtype=torch.float32, device="cuda")
    convrot_backend.rotate_input(activation, rotated, 256, num_warps=4)
    int8_nvidia._prep_kernels.quantize_input(
        rotated,
        expected_qdata,
        expected_scale,
        num_warps=8,
    )

    actual_qdata = torch.empty_like(expected_qdata)
    actual_scale = torch.empty_like(expected_scale)
    int8_nvidia._prep_kernels.fused_rotate_quantize_input(
        activation,
        actual_qdata,
        actual_scale,
        256,
        num_warps=nvidia_backend.BACKEND.select_execution_plan(
            AcceleratorTarget.from_device(activation.device), in_features=in_features
        ).fused_num_warps,
    )

    assert torch.equal(actual_qdata, expected_qdata)
    assert torch.equal(actual_scale, expected_scale)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.parametrize(
    ("in_features", "dtype", "up_first"),
    [
        (512, torch.bfloat16, False),
        (5_376, torch.float16, True),
        (8_192, torch.bfloat16, True),
        (9_728, torch.float16, False),
        (14_336, torch.bfloat16, False),
        (16_640, torch.float16, True),
        (28_672, torch.bfloat16, True),
        (32_768, torch.float16, False),
    ],
)
@pytest.mark.skipif(torch.version.hip is not None, reason="NVIDIA-only low-level utility")
def test_fused_swiglu_preparation_matches_materialized_path(
    in_features: int,
    dtype: torch.dtype,
    up_first: bool,
) -> None:
    torch.manual_seed(75)
    rows = 7
    raw_activation = torch.randn(rows, 2 * in_features, dtype=dtype, device="cuda")
    first, second = raw_activation.chunk(2, dim=-1)
    up, gate = (first, second) if up_first else (second, first)
    activation = up.float() * torch.nn.functional.silu(gate.float())
    rotated = torch.empty_like(activation, dtype=torch.float32)
    expected_qdata = torch.empty_like(activation, dtype=torch.int8)
    expected_scale = torch.empty(rows, dtype=torch.float32, device="cuda")
    convrot_backend.rotate_input(activation, rotated, 256, num_warps=4)
    int8_nvidia._prep_kernels.quantize_input(
        rotated,
        expected_qdata,
        expected_scale,
        num_warps=8,
    )

    actual_qdata = torch.empty_like(expected_qdata)
    actual_scale = torch.empty_like(expected_scale)
    int8_nvidia._prep_kernels.fused_rotate_quantize_input(
        raw_activation,
        actual_qdata,
        actual_scale,
        256,
        activation=Activation.swiglu(up_first=up_first),
        num_warps=nvidia_backend.BACKEND.select_execution_plan(
            AcceleratorTarget.from_device(activation.device), in_features=in_features
        ).fused_num_warps,
    )

    qdata_error = (actual_qdata.to(torch.int16) - expected_qdata.to(torch.int16)).abs()
    assert qdata_error.max().item() <= 1
    torch.testing.assert_close(
        actual_scale,
        expected_scale,
        rtol=2 * torch.finfo(dtype).eps,
        atol=0,
    )


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.parametrize(
    ("in_features", "dtype"),
    [
        (512, torch.float16),
        (5_376, torch.bfloat16),
        (8_192, torch.float32),
        (14_336, torch.float16),
        (16_640, torch.bfloat16),
        (28_672, torch.float32),
        (32_768, torch.bfloat16),
    ],
)
@pytest.mark.skipif(torch.version.hip is not None, reason="NVIDIA-only low-level utility")
def test_fused_gelu_tanh_preparation_matches_materialized_path(
    in_features: int,
    dtype: torch.dtype,
) -> None:
    torch.manual_seed(76)
    rows = 7
    raw_input = torch.randn(rows, in_features, dtype=dtype, device="cuda")
    activated_input = torch.nn.functional.gelu(raw_input.float(), approximate="tanh")
    rotated = torch.empty_like(activated_input)
    expected_qdata = torch.empty_like(activated_input, dtype=torch.int8)
    expected_scale = torch.empty(rows, dtype=torch.float32, device="cuda")
    convrot_backend.rotate_input(activated_input, rotated, 256, num_warps=4)
    int8_nvidia._prep_kernels.quantize_input(
        rotated,
        expected_qdata,
        expected_scale,
        num_warps=8,
    )

    actual_qdata = torch.empty_like(expected_qdata)
    actual_scale = torch.empty_like(expected_scale)
    int8_nvidia._prep_kernels.fused_rotate_quantize_input(
        raw_input,
        actual_qdata,
        actual_scale,
        256,
        activation=Activation.gelu_tanh(),
        num_warps=nvidia_backend.BACKEND.select_execution_plan(
            AcceleratorTarget.from_device(raw_input.device), in_features=in_features
        ).fused_num_warps,
    )

    qdata_error = (actual_qdata.to(torch.int16) - expected_qdata.to(torch.int16)).abs()
    assert qdata_error.max().item() <= 1
    torch.testing.assert_close(
        actual_scale,
        expected_scale,
        rtol=max(2 * torch.finfo(dtype).eps, 2e-6),
        atol=0,
    )


def test_default_linear_execution_plan_accepts_explicit_target_for_meta_weight() -> None:
    qdata = torch.empty((96, 512), dtype=torch.int8, device="meta")

    plan = int8_nvidia.default_execution_plan(qdata, target=AcceleratorTarget("cuda", "sm120"))

    assert plan.fuse_rotation_quantization
    assert plan.gemm_block_m == 128
    assert plan.gemm_block_n == 256


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.skipif(torch.version.hip is not None, reason="NVIDIA-only launch policy")
@pytest.mark.parametrize(
    ("rows", "k", "n", "dtype"),
    [
        (1, 272, 73, torch.bfloat16),
        (127, 272, 73, torch.float16),
        (128, 272, 73, torch.float32),
        (129, 272, 73, torch.bfloat16),
        (384, 272, 73, torch.float16),
        (511, 272, 73, torch.float32),
        (512, 272, 73, torch.bfloat16),
        (513, 272, 73, torch.float16),
        (1025, 272, 73, torch.float32),
        (2177, 272, 73, torch.bfloat16),
        (128, 256, 1024, torch.float16),
        (512, 256, 1024, torch.float32),
        (2304, 256, 1024, torch.bfloat16),
        (2305, 256, 1024, torch.float16),
    ],
)
def test_shape_aware_paired_projection_matches_previous_schedule_with_tails(rows, k, n, dtype):
    torch.manual_seed(512)
    # Tail K/N, leading dimensions, mixed bias types, and row-strided outputs
    # exercise all three schedules with two independent projections.
    value = torch.randint(-127, 128, (1, rows, k), device="cuda", dtype=torch.int8)
    row_scale = torch.rand(1, rows, device="cuda") * 0.01
    weight = torch.randint(-127, 128, (n, k), device="cuda", dtype=torch.int8)
    scale = torch.rand(n, 1, device="cuda") * 0.01
    second_weight = torch.randint(-127, 128, (n, k), device="cuda", dtype=torch.int8)
    second_scale = torch.rand(n, 1, device="cuda") * 0.01
    bias = torch.randn(n, device="cuda", dtype=torch.float32)
    second_bias = torch.randn(n, device="cuda", dtype=torch.float16)
    second_projection = (second_weight, second_scale, second_bias)
    previous = int8_nvidia.default_execution_plan(weight)
    expected = int8_nvidia.execute_prepared_linear(
        value,
        row_scale,
        weight,
        scale,
        bias,
        dtype,
        previous,
        second_projection=second_projection,
    )
    storage = torch.full((1, rows, 2 * n + 13), 42, device="cuda", dtype=dtype)
    out = storage[..., : 2 * n]
    actual = int8_nvidia.linear_prepared(
        value,
        row_scale,
        weight,
        scale,
        bias,
        dtype,
        out=out,
        second_projection=second_projection,
    )
    assert actual is out
    assert torch.equal(actual, expected)
    assert torch.all(storage[..., 2 * n :] == 42)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.parametrize("activation_fn", [None, "gelu_tanh", "swiglu"])
@pytest.mark.skipif(torch.version.hip is not None, reason="NVIDIA-only low-level utility")
def test_injected_linear_execution_plan_matches_reference(activation_fn: str | None) -> None:
    torch.manual_seed(129)
    rows, in_features, out_features = 17, 256, 96
    input_factor = 2 if activation_fn == "swiglu" else 1
    activation = torch.randn(
        rows,
        input_factor * in_features,
        dtype=torch.bfloat16,
        device="cuda",
    )
    qdata = torch.randint(
        -127,
        128,
        (out_features, in_features),
        dtype=torch.int8,
        device="cuda",
    )
    scale = torch.rand(out_features, 1, dtype=torch.float32, device="cuda") * 0.01
    bias = torch.randn(out_features, dtype=torch.bfloat16, device="cuda")
    production = int8_nvidia.default_execution_plan(qdata)
    candidate = replace(
        production,
        fuse_rotation_quantization=False,
        gemm_kernel="triton",
        gemm_group_m=0,
        gemm_block_m=16,
        gemm_block_n=32,
        gemm_block_k=64,
        gemm_num_stages=2,
    )

    target = AcceleratorTarget.from_device(activation.device)
    act = None if activation_fn is None else getattr(Activation, activation_fn)()
    prepared = int8_nvidia.prepare_input_with_plan(
        activation,
        in_features,
        256,
        activation=act,
        execution_plan=candidate,
        target=target,
    )
    if act is None:
        actual = int8_nvidia.linear(
            activation,
            qdata,
            scale,
            bias,
            256,
            execution_plan=candidate,
        )
    else:
        actual = int8_nvidia.execute_prepared_linear(
            *prepared,
            qdata,
            scale,
            bias,
            activation.dtype,
            candidate,
            target=target,
        )
    expected = linear_prepared(*prepared, qdata, scale, activation.dtype, bias)

    assert torch.equal(actual, expected)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.parametrize("activation_fn", [None, "swiglu"])
@pytest.mark.parametrize("fused", [False, True], ids=["split", "fused"])
@pytest.mark.skipif(torch.version.hip is not None, reason="NVIDIA-only low-level utility")
def test_input_preparation_populates_caller_owned_storage(
    activation_fn: str | None,
    fused: bool,
) -> None:
    torch.manual_seed(131)
    rows, in_features = 17, 256
    input_factor = 2 if activation_fn == "swiglu" else 1
    activation = torch.randn(
        rows,
        input_factor * in_features,
        dtype=torch.bfloat16,
        device="cuda",
    )
    qdata = torch.empty((96, in_features), dtype=torch.int8, device="cuda")
    plan = replace(
        int8_nvidia.default_execution_plan(qdata),
        fuse_rotation_quantization=fused,
    )
    target = AcceleratorTarget.from_device(activation.device)
    act = Activation.swiglu() if activation_fn == "swiglu" else None
    expected_qdata, expected_scale = int8_nvidia.prepare_input_with_plan(
        activation,
        in_features,
        256,
        activation=act,
        execution_plan=plan,
        target=target,
    )
    qdata_storage = torch.full(
        (rows + 2, in_features),
        -128,
        dtype=torch.int8,
        device="cuda",
    )
    scale_storage = torch.full(
        (rows + 2,),
        -1.0,
        dtype=torch.float32,
        device="cuda",
    )

    qdata_out = qdata_storage[1:-1]
    scale_out = scale_storage[1:-1]
    actual = int8_nvidia.prepare_input_with_plan(
        activation,
        in_features,
        256,
        activation=act,
        execution_plan=plan,
        target=target,
        out=(qdata_out, scale_out),
    )

    assert actual[0] is qdata_out
    assert actual[1] is scale_out
    assert torch.equal(qdata_out, expected_qdata)
    assert torch.equal(scale_out, expected_scale)
    assert torch.all(qdata_storage[[0, -1]] == -128)
    assert torch.all(scale_storage[[0, -1]] == -1.0)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.parametrize("with_bias", [False, True], ids=["no-bias", "bias"])
@pytest.mark.skipif(torch.version.hip is not None, reason="NVIDIA-only low-level utility")
def test_prepared_linear_populates_caller_owned_output(with_bias: bool) -> None:
    torch.manual_seed(132)
    rows, in_features, out_features = 129, 256, 257
    input_qdata = torch.randint(
        -127,
        128,
        (rows, in_features),
        dtype=torch.int8,
        device="cuda",
    )
    input_scale = torch.rand(rows, dtype=torch.float32, device="cuda") * 0.01
    weight_qdata = torch.randint(
        -127,
        128,
        (out_features, in_features),
        dtype=torch.int8,
        device="cuda",
    )
    weight_scale = torch.rand(out_features, 1, dtype=torch.float32, device="cuda") * 0.01
    bias = torch.randn(out_features, dtype=torch.bfloat16, device="cuda") if with_bias else None
    plan = int8_nvidia.default_execution_plan(weight_qdata)
    expected = int8_nvidia.execute_prepared_linear(
        input_qdata,
        input_scale,
        weight_qdata,
        weight_scale,
        bias,
        torch.bfloat16,
        plan,
    )
    output_storage = torch.full(
        (rows + 2, out_features),
        torch.nan,
        dtype=torch.bfloat16,
        device="cuda",
    )

    output = output_storage[1:-1]
    actual = int8_nvidia.execute_prepared_linear(
        input_qdata,
        input_scale,
        weight_qdata,
        weight_scale,
        bias,
        torch.bfloat16,
        plan,
        out=output,
    )

    assert actual is output
    assert torch.equal(output, expected)
    assert torch.isnan(output_storage[[0, -1]]).all()


@pytest.mark.gpu
@pytest.mark.skipif(not exact_sm120_available(), reason="requires exact NVIDIA SM120")
@pytest.mark.parametrize("activation_fn", [None, "swiglu"])
def test_fused_preparation_keeps_rotation_beyond_fp16_range(activation_fn):
    signs = rotate_groups(torch.eye(256, device="cuda")[:1], 256).sign().to(torch.float16)
    if activation_fn == "swiglu":
        activation = torch.cat((torch.full_like(signs, 128), signs * 128), dim=-1)
        maximum = 262144.0
    else:
        activation = signs * 8192
        maximum = 131072.0
    output = torch.empty((1, 256), device="cuda", dtype=torch.int8)
    scale = torch.empty(1, device="cuda")
    int8_nvidia._prep_kernels.fused_rotate_quantize_input(
        activation,
        output,
        scale,
        256,
        activation=Activation.swiglu() if activation_fn == "swiglu" else None,
        num_warps=4,
    )
    expected = torch.zeros_like(output)
    expected[0, 0] = 127
    assert torch.equal(output, expected)
    torch.testing.assert_close(scale, torch.full_like(scale, maximum / 127), rtol=1e-7, atol=0)


@pytest.mark.gpu
@pytest.mark.skipif(not exact_sm120_available(), reason="exact SM120 is not available")
@pytest.mark.parametrize(
    ("rows", "out_features", "in_features", "group_size", "dtype"),
    [
        (512, 256, 256, 256, torch.bfloat16),
        (513, 256, 256, 256, torch.bfloat16),
        (513, 257, 256, 256, torch.bfloat16),
        (513, 257, 272, 16, torch.bfloat16),
        (2177, 257, 272, 16, torch.bfloat16),
        (513, 257, 64, 64, torch.bfloat16),
        (512, 256, 256, 256, torch.float32),
    ],
    ids=[
        "aligned",
        "ragged-m",
        "ragged-mn",
        "ragged-mnk",
        "second-m-group",
        "short-k",
        "float32",
    ],
)
@pytest.mark.parametrize("with_bias", [False, True], ids=["no-bias", "bias"])
@pytest.mark.skipif(torch.version.hip is not None, reason="NVIDIA-only low-level utility")
def test_sm120_large_matmul_matches_reference(
    rows: int,
    out_features: int,
    in_features: int,
    group_size: int,
    dtype: torch.dtype,
    with_bias: bool,
) -> None:
    torch.manual_seed(139)
    activation = torch.randn(rows, in_features, dtype=dtype, device="cuda")
    qdata = torch.randint(
        -127,
        128,
        (out_features, in_features),
        dtype=torch.int8,
        device="cuda",
    )
    scale = torch.rand(out_features, 1, dtype=torch.float32, device="cuda") * 0.01
    bias = torch.randn(out_features, dtype=dtype, device="cuda") if with_bias else None

    plan = int8_nvidia.default_execution_plan(qdata)
    assert (
        plan.gemm_kernel,
        plan.gemm_block_m,
        plan.gemm_block_n,
        plan.gemm_block_k,
        plan.gemm_num_warps,
    ) == ("gluon_tma", 128, 256, 64, 8)

    actual = int8_nvidia.linear(
        activation,
        qdata,
        scale,
        bias,
        group_size,
        execution_plan=plan,
    )
    prepared = int8_nvidia.prepare_input_with_plan(
        activation,
        in_features,
        group_size,
        activation=None,
        execution_plan=plan,
        target=AcceleratorTarget.from_device(activation.device),
    )
    expected = linear_prepared(*prepared, qdata, scale, dtype, bias)

    if dtype is torch.bfloat16:
        if bias is None:
            assert torch.equal(actual, expected)
        else:
            torch.testing.assert_close(actual, expected)
    else:
        torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.04)


@pytest.mark.gpu
@pytest.mark.skipif(not exact_sm120_available(), reason="requires exact NVIDIA SM120")
@pytest.mark.parametrize(
    ("rows", "k", "n", "dtype", "paired"),
    [
        (1, 64, 96, torch.bfloat16, False),
        (512, 512, 256, torch.bfloat16, True),
        (513, 512, 256, torch.float16, False),
        (2177, 512, 256, torch.float32, True),
        (512, 512, 257, torch.bfloat16, False),
        (513, 512, 257, torch.float16, True),
        (512, 272, 256, torch.float32, False),
        (513, 272, 257, torch.bfloat16, True),
        (2177, 272, 257, torch.float16, False),
        (513, 64, 96, torch.float32, True),
    ],
)
def test_per_tile_tail_matches_split_with_bias_and_strided_output(rows, k, n, dtype, paired):
    torch.manual_seed(927)
    value = torch.randint(-127, 128, (1, rows, k), device="cuda", dtype=torch.int8)
    row_scale = torch.rand(1, rows, device="cuda") * 0.01
    weight = torch.randint(-127, 128, (n, k), device="cuda", dtype=torch.int8)
    scale = torch.rand(n, 1, device="cuda") * 0.01
    bias = torch.randn(n, device="cuda", dtype=torch.float32)
    second = None
    if paired:
        second = (
            torch.randint(-127, 128, (n, k), device="cuda", dtype=torch.int8),
            torch.rand(n, 1, device="cuda") * 0.01,
            torch.randn(n, device="cuda", dtype=torch.float16),
        )
    plan = nvidia_backend.BACKEND.baseline_execution_plan(in_features=k)
    args = (value, row_scale, weight, scale, bias, dtype, plan)
    width = n * (2 if paired else 1)
    first_expected = linear_prepared(value, row_scale, weight, scale, dtype, bias)
    expected = (
        first_expected
        if second is None
        else torch.cat(
            (
                first_expected,
                linear_prepared(value, row_scale, second[0], second[1], dtype, second[2]),
            ),
            dim=-1,
        )
    )
    storage = torch.full((1, rows, width + 13), 42, device="cuda", dtype=dtype)
    out = storage[..., :width]
    actual = int8_nvidia.execute_prepared_linear(*args, second_projection=second, out=out)
    assert actual is out
    torch.testing.assert_close(actual, expected)
    assert torch.all(storage[..., width:] == 42)


@pytest.mark.gpu
@pytest.mark.skipif(not exact_sm120_available(), reason="requires exact NVIDIA SM120")
@pytest.mark.parametrize(
    ("k", "dtype", "paired", "bias_dtypes"),
    [
        (16, torch.bfloat16, False, (None, None)),
        (48, torch.float16, False, (torch.float32, None)),
        (64, torch.float32, True, (None, None)),
        (80, torch.bfloat16, True, (torch.float16, torch.float32)),
        (144, torch.float16, True, (None, torch.bfloat16)),
        (192, torch.float32, False, (torch.float32, None)),
        (208, torch.bfloat16, True, (torch.float16, torch.float32)),
        (208, torch.float16, False, (None, None)),
        (528, torch.bfloat16, True, (None, torch.bfloat16)),
        (528, torch.float32, True, (None, None)),
    ],
)
def test_sm120_tma_gemm_matches_baseline_across_tails_dtypes_and_paired(
    k, dtype, paired, bias_dtypes
):
    torch.manual_seed(600 + k)
    rows, n = 259, 515
    value = torch.randint(-127, 128, (rows, k), device="cuda", dtype=torch.int8)
    row_scale = torch.rand(rows, device="cuda") * 0.02
    weight = torch.randint(-127, 128, (n, k), device="cuda", dtype=torch.int8)
    scale = torch.rand(n, 1, device="cuda") * 0.03
    bias_dtype, second_bias_dtype = bias_dtypes
    bias = None if bias_dtype is None else torch.randn(n, device="cuda", dtype=bias_dtype)
    second = None
    if paired:
        second = (
            torch.randint(-127, 128, (n, k), device="cuda", dtype=torch.int8),
            torch.rand(n, 1, device="cuda") * 0.03,
            None
            if second_bias_dtype is None
            else torch.randn(n, device="cuda", dtype=second_bias_dtype),
        )
    reference_plan = nvidia_backend.BACKEND.grouped_triton_plan(
        nvidia_backend.BACKEND.baseline_execution_plan(in_features=k)
    )
    expected = int8_nvidia.execute_prepared_linear(
        value, row_scale, weight, scale, bias, dtype, reference_plan, second_projection=second
    )
    tma_plan = nvidia_backend.BACKEND.select_execution_plan(
        AcceleratorTarget("cuda", "sm120"), in_features=k
    )
    assert tma_plan.gemm_kernel == "gluon_tma"
    width = n * (2 if paired else 1)
    group_ms = (0, 8, 16) if k == 208 and paired and bias_dtype is not None else (16,)
    with capture_triton_launches() as launched:
        for group_m in group_ms:
            plan = replace(tma_plan, gemm_group_m=group_m)
            storage = torch.full((rows, width + 16), 42, device="cuda", dtype=dtype)
            out = storage[:, :width]
            actual = int8_nvidia.execute_prepared_linear(
                value,
                row_scale,
                weight,
                scale,
                bias,
                dtype,
                plan,
                out=out,
                second_projection=second,
            )
            assert actual is out
            assert torch.equal(actual, expected)
            assert torch.all(storage[:, width:] == 42)
    assert launched.count("int8_tma_gemm_nvidia_kernel") == len(group_ms)


@pytest.mark.gpu
@pytest.mark.skipif(not exact_sm120_available(), reason="requires exact NVIDIA SM120")
def test_sm120_tma_gemm_compiles_once_across_row_counts():
    torch.manual_seed(701)
    k, n = 512, 1024
    weight = torch.randint(-127, 128, (n, k), device="cuda", dtype=torch.int8)
    scale = torch.rand(n, 1, device="cuda") * 0.01
    with capture_triton_launch_metadata() as metadata_records:
        for rows in (2304, 2305, 4096, 8192, 8193):
            value = torch.randint(-127, 128, (rows, k), device="cuda", dtype=torch.int8)
            row_scale = torch.rand(rows, device="cuda") * 0.01
            plan = int8_nvidia.default_execution_plan(
                weight, target=AcceleratorTarget("cuda", "sm120"), rows=rows
            )
            assert plan.gemm_kernel == "gluon_tma"
            int8_nvidia.execute_prepared_linear(
                value, row_scale, weight, scale, None, torch.bfloat16, plan
            )
    tma_launches = [
        meta for meta in metadata_records if meta.get("name") == "int8_tma_gemm_nvidia_kernel"
    ]
    assert len(tma_launches) == 5
    assert len({meta["function"] for meta in tma_launches}) == 1


@pytest.mark.gpu
@pytest.mark.skipif(not exact_sm120_available(), reason="requires exact NVIDIA SM120")
@pytest.mark.parametrize("case", ["aligned", "offset", "k_tail", "non_contiguous", "second_weight"])
def test_sm120_tma_gemm_falls_back_for_unaligned_operands(case):
    torch.manual_seed(702)
    rows, n = 2304, 1024
    k = 520 if case == "k_tail" else 512
    input_offset = 8 if case == "offset" else 0
    in_storage = torch.randint(
        -127, 128, (rows * k + input_offset,), device="cuda", dtype=torch.int8
    )
    value = in_storage[input_offset:].view(rows, k)
    if case == "non_contiguous":
        weight_storage = torch.randint(-127, 128, (n, k + 16), device="cuda", dtype=torch.int8)
        weight = weight_storage[:, :k]
    else:
        weight = torch.randint(-127, 128, (n, k), device="cuda", dtype=torch.int8)
    second = None
    if case == "second_weight":
        sec_storage = torch.randint(-127, 128, (n * k + 8,), device="cuda", dtype=torch.int8)
        second = (
            sec_storage[8:].view(n, k),
            torch.rand(n, 1, device="cuda") * 0.02,
            torch.randn(n, device="cuda", dtype=torch.float16),
        )
    row_scale = torch.rand(rows, device="cuda") * 0.02
    scale = torch.rand(n, 1, device="cuda") * 0.02
    bias = torch.randn(n, device="cuda", dtype=torch.bfloat16)
    plan = int8_nvidia.default_execution_plan(
        weight, target=AcceleratorTarget("cuda", "sm120"), rows=rows
    )
    assert plan.gemm_kernel == "gluon_tma"
    reference_plan = nvidia_backend.BACKEND.grouped_triton_plan(
        nvidia_backend.BACKEND.baseline_execution_plan(in_features=k)
    )
    expected = int8_nvidia.execute_prepared_linear(
        value,
        row_scale,
        weight,
        scale,
        bias,
        torch.bfloat16,
        reference_plan,
        second_projection=second,
    )
    with capture_triton_launches() as launched:
        actual = int8_nvidia.execute_prepared_linear(
            value,
            row_scale,
            weight,
            scale,
            bias,
            torch.bfloat16,
            plan,
            second_projection=second,
        )
    assert [name for name in launched if name == "int8_tma_gemm_nvidia_kernel"] == (
        ["int8_tma_gemm_nvidia_kernel"] if case == "aligned" else []
    )
    assert torch.equal(actual, expected)


@pytest.mark.gpu
@pytest.mark.skipif(not exact_sm120_available(), reason="requires exact NVIDIA SM120")
def test_sm120_tma_gemm_supports_cuda_graph_capture_and_replay():
    torch.manual_seed(703)
    rows, k, n = 2304, 512, 1024
    value = torch.randint(-127, 128, (rows, k), device="cuda", dtype=torch.int8)
    row_scale = torch.rand(rows, device="cuda") * 0.02
    weight = torch.randint(-127, 128, (n, k), device="cuda", dtype=torch.int8)
    scale = torch.rand(n, 1, device="cuda") * 0.02
    bias = torch.randn(n, device="cuda", dtype=torch.bfloat16)
    second_weight = torch.randint(-127, 128, (n, k), device="cuda", dtype=torch.int8)
    second_scale = torch.rand(n, 1, device="cuda") * 0.02
    second = (second_weight, second_scale, None)
    plan = int8_nvidia.default_execution_plan(
        weight, target=AcceleratorTarget("cuda", "sm120"), rows=rows
    )
    assert plan.gemm_kernel == "gluon_tma"
    out_plain = torch.empty((rows, n), device="cuda", dtype=torch.bfloat16)
    out_paired = torch.empty((rows, 2 * n), device="cuda", dtype=torch.bfloat16)
    with capture_triton_launches() as launched:
        int8_nvidia.execute_prepared_linear(
            value, row_scale, weight, scale, bias, torch.bfloat16, plan, out=out_plain
        )
        int8_nvidia.execute_prepared_linear(
            value,
            row_scale,
            weight,
            scale,
            bias,
            torch.bfloat16,
            plan,
            out=out_paired,
            second_projection=second,
        )
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            int8_nvidia.execute_prepared_linear(
                value, row_scale, weight, scale, bias, torch.bfloat16, plan, out=out_plain
            )
            int8_nvidia.execute_prepared_linear(
                value,
                row_scale,
                weight,
                scale,
                bias,
                torch.bfloat16,
                plan,
                out=out_paired,
                second_projection=second,
            )
    assert launched.count("int8_tma_gemm_nvidia_kernel") == 4
    out_plain.zero_()
    out_paired.zero_()
    value.random_(-127, 128)
    graph.replay()
    torch.cuda.synchronize()
    reference_plan = nvidia_backend.BACKEND.grouped_triton_plan(
        nvidia_backend.BACKEND.baseline_execution_plan(in_features=k)
    )
    expected_plain = int8_nvidia.execute_prepared_linear(
        value, row_scale, weight, scale, bias, torch.bfloat16, reference_plan
    )
    expected_paired = int8_nvidia.execute_prepared_linear(
        value,
        row_scale,
        weight,
        scale,
        bias,
        torch.bfloat16,
        reference_plan,
        second_projection=second,
    )
    assert torch.equal(out_plain, expected_plain)
    assert torch.equal(out_paired, expected_paired)


def _mma_v2_available() -> bool:
    if not torch.cuda.is_available():
        return False
    target = AcceleratorTarget.from_device(torch.device("cuda"))
    return target.is_nvidia_cuda and target.is_supported


@pytest.mark.gpu
@pytest.mark.skipif(not _mma_v2_available(), reason="requires NVIDIA SM80 or newer")
@pytest.mark.parametrize(
    ("rows", "k", "n", "dtype", "paired", "bias_dtypes"),
    [
        (1, 64, 96, torch.bfloat16, False, (None, None)),
        (16, 272, 257, torch.float16, False, (torch.bfloat16, None)),
        (97, 512, 256, torch.float32, True, (None, None)),
        (513, 512, 256, torch.bfloat16, True, (torch.float32, None)),
        (513, 272, 257, torch.float16, True, (None, torch.float16)),
        (2177, 512, 1024, torch.bfloat16, True, (torch.float32, torch.float16)),
        (2177, 272, 257, torch.float32, False, (torch.bfloat16, None)),
        (8193, 256, 64, torch.float16, True, (None, None)),
        (513, 512, 256, torch.float32, True, (torch.float32, torch.float16)),
        (2177, 512, 1024, torch.float16, False, (None, None)),
    ],
)
def test_sm8x_schedules_match_base_schedule_with_tails(rows, k, n, dtype, paired, bias_dtypes):
    # SM8x bias adds are explicit FMAs, so tiles can branch per tile on ragged M.
    torch.manual_seed(889)
    value = torch.randint(-127, 128, (1, rows, k), device="cuda", dtype=torch.int8)
    row_scale = torch.rand(1, rows, device="cuda") * 0.01
    weight = torch.randint(-127, 128, (n, k), device="cuda", dtype=torch.int8)
    scale = torch.rand(n, 1, device="cuda") * 0.01
    bias_dtype, second_bias_dtype = bias_dtypes
    bias = None if bias_dtype is None else torch.randn(n, device="cuda", dtype=bias_dtype)
    second = None
    if paired:
        second = (
            torch.randint(-127, 128, (n, k), device="cuda", dtype=torch.int8),
            torch.rand(n, 1, device="cuda") * 0.01,
            None
            if second_bias_dtype is None
            else torch.randn(n, device="cuda", dtype=second_bias_dtype),
        )
    base = nvidia_backend.BACKEND.baseline_execution_plan(in_features=k)
    args = (value, row_scale, weight, scale, bias, dtype)
    expected = int8_nvidia.execute_prepared_linear(*args, base, second_projection=second)
    width = n * (2 if paired else 1)
    storage = torch.full((1, rows, width + 13), 42, device="cuda", dtype=dtype)
    out = storage[..., :width]
    selected = nvidia_backend.BACKEND.select_execution_plan(
        AcceleratorTarget("cuda", "sm89"), in_features=k, rows=rows, out_features=n
    )
    actual = int8_nvidia.execute_prepared_linear(*args, selected, out=out, second_projection=second)
    assert actual is out
    assert torch.equal(actual, expected)
    assert torch.all(storage[..., width:] == 42)
    # Every SM8x tile class must agree on each tail shape, not only the selected one.
    # Small, medium, and large Triton tiles, then the 128- and 256-row Gluon tiles.
    classes = ((1, 64), (256, 1024), (8192, 128), (2048, 1024), (8192, 4096))
    for class_rows, class_n in classes:
        plan = nvidia_backend.BACKEND.select_execution_plan(
            AcceleratorTarget("cuda", "sm89"),
            in_features=k,
            rows=class_rows,
            out_features=class_n,
        )
        if plan == selected:  # Already checked with caller-owned, strided output.
            continue
        forced = int8_nvidia.execute_prepared_linear(*args, plan, second_projection=second)
        assert torch.equal(forced, expected), plan


@pytest.mark.gpu
@pytest.mark.skipif(not _mma_v2_available(), reason="requires NVIDIA SM80 or newer")
@pytest.mark.parametrize(("k", "n"), [(256, 1024), (256, 2048), (512, 96), (8192, 1024)])
def test_sm8x_layer_compiles_at_most_three_gemms_across_row_counts(k, n):
    torch.manual_seed(k + n)
    weight = torch.randint(-127, 128, (n, k), device="cuda", dtype=torch.int8)
    scale = torch.rand(n, 1, device="cuda") * 0.01
    tiles = set()
    with capture_triton_launch_metadata() as metadata_records:
        for rows in (1, 2, 15, 16, 17, 64, 97, 128, 255, 256, 769, 1535, 1536, 2048, 4097, 8192):
            value = torch.randint(-127, 128, (rows, k), device="cuda", dtype=torch.int8)
            row_scale = torch.rand(rows, device="cuda") * 0.01
            plan = int8_nvidia.default_execution_plan(
                weight, target=AcceleratorTarget("cuda", "sm89"), rows=rows
            )
            int8_nvidia.execute_prepared_linear(
                value, row_scale, weight, scale, None, torch.bfloat16, plan
            )
            tiles.add((plan.gemm_block_m, plan.gemm_block_n))
    launched: dict[str, set[object]] = {}
    for meta in metadata_records:
        launched.setdefault(meta["name"], set()).add(meta["function"])
    unsplit_compiled = len(launched.get("int8_gemm_kernel", ())) + len(
        launched.get("int8_async_copy_gemm_nvidia_kernel", ())
    )
    splitk_compiled = len(launched.get("int8_gemm_splitk_kernel", ()))
    reduce_compiled = len(launched.get("int8_splitk_reduce_kernel", ()))
    assert len(tiles) == 3
    assert unsplit_compiled <= 3
    if k < 8192:
        assert unsplit_compiled == 3
        assert splitk_compiled == 0
        assert reduce_compiled == 0
    else:
        assert splitk_compiled <= 1
        assert reduce_compiled == 0
        assert unsplit_compiled + splitk_compiled <= 4


@pytest.mark.gpu
@pytest.mark.skipif(not _mma_v2_available(), reason="requires NVIDIA SM80 or newer")
@pytest.mark.parametrize(("n", "group_m"), [(1000, 0), (1000, 16), (2000, 0)])
def test_sm8x_gluon_gemm_matches_base_schedule_with_any_grouping(n, group_m):
    # Tuner candidates keep the production plan's grouping, which may be 0 (ungrouped).
    torch.manual_seed(n + group_m)
    rows, k = 1537, 512
    value = torch.randint(-127, 128, (rows, k), device="cuda", dtype=torch.int8)
    row_scale = torch.rand(rows, device="cuda") * 0.01
    weight = torch.randint(-127, 128, (n, k), device="cuda", dtype=torch.int8)
    scale = torch.rand(n, 1, device="cuda") * 0.01
    bias = torch.randn(n, device="cuda", dtype=torch.bfloat16)
    args = (value, row_scale, weight, scale, bias, torch.bfloat16)
    base = nvidia_backend.BACKEND.baseline_execution_plan(in_features=k)
    plan = replace(
        int8_nvidia.default_execution_plan(
            weight, target=AcceleratorTarget("cuda", "sm89"), rows=rows
        ),
        gemm_group_m=group_m,
    )

    assert plan.gemm_kernel == "gluon_async_copy"
    actual = int8_nvidia.execute_prepared_linear(*args, plan)
    assert torch.equal(actual, int8_nvidia.execute_prepared_linear(*args, base))


@pytest.mark.gpu
@pytest.mark.skipif(not _mma_v2_available(), reason="requires NVIDIA SM80 or newer")
@pytest.mark.parametrize(("offset", "k"), [(0, 512), (8, 512), (0, 520)])
def test_sm8x_gluon_gemm_falls_back_for_unaligned_operands(offset, k):
    # An unaligned input pointer or a K that is not a multiple of 16 bytes runs Triton.
    torch.manual_seed(417)
    rows, n = 1600, 1000
    storage = torch.randint(-127, 128, (rows * k + 16,), device="cuda", dtype=torch.int8)
    value = storage[offset : offset + rows * k].view(rows, k)
    row_scale = torch.rand(rows, device="cuda") * 0.01
    weight = torch.randint(-127, 128, (n, k), device="cuda", dtype=torch.int8)
    scale = torch.rand(n, 1, device="cuda") * 0.01
    bias = torch.randn(n, device="cuda", dtype=torch.bfloat16)
    args = (value, row_scale, weight, scale, bias, torch.bfloat16)
    base = nvidia_backend.BACKEND.baseline_execution_plan(in_features=k)
    plan = int8_nvidia.default_execution_plan(
        weight, target=AcceleratorTarget("cuda", "sm89"), rows=rows
    )
    with capture_triton_launches() as launched:
        actual = int8_nvidia.execute_prepared_linear(*args, plan)

    assert plan.gemm_kernel == "gluon_async_copy"
    assert ("int8_async_copy_gemm_nvidia_kernel" in launched) is (offset == 0 and k % 16 == 0)
    assert torch.equal(actual, int8_nvidia.execute_prepared_linear(*args, base))


@pytest.mark.gpu
@pytest.mark.skipif(not _mma_v2_available(), reason="requires NVIDIA SM80 or newer")
@pytest.mark.parametrize("unaligned_operand", ["input", "second_weight"])
def test_explicit_async_copy_plan_preserves_paired_fma_on_unaligned_operand(unaligned_operand):
    # Start with SM120's implicit-FMA defaults, then explicitly select Gluon. Its
    # fallback must retain Gluon's rounding even though this is not an SM8x policy plan.
    torch.manual_seed(889)
    rows, k, n = 513, 512, 1024
    input_offset = 8 if unaligned_operand == "input" else 0
    storage = torch.randint(-127, 128, (rows * k + input_offset,), device="cuda", dtype=torch.int8)
    value = storage[input_offset:].view(rows, k)
    row_scale = torch.rand(rows, device="cuda") * 0.01
    weight = torch.randint(-127, 128, (n, k), device="cuda", dtype=torch.int8)
    scale = torch.rand(n, 1, device="cuda") * 0.01
    bias = torch.randn(n, device="cuda", dtype=torch.float32)
    weight_offset = 8 if unaligned_operand == "second_weight" else 0
    second_storage = torch.randint(
        -127, 128, (n * k + weight_offset,), device="cuda", dtype=torch.int8
    )
    second = (
        second_storage[weight_offset:].view(n, k),
        torch.rand(n, 1, device="cuda") * 0.01,
        torch.randn(n, device="cuda", dtype=torch.float16),
    )
    base = nvidia_backend.BACKEND.baseline_execution_plan(in_features=k)
    plan = replace(
        base,
        gemm_kernel="gluon_async_copy",
        gemm_block_m=128,
        gemm_block_n=128,
        gemm_block_k=64,
        gemm_num_warps=4,
        gemm_num_stages=3,
    )
    args = (value, row_scale, weight, scale, bias, torch.float32)
    actual = int8_nvidia.execute_prepared_linear(*args, plan, second_projection=second)
    expected = int8_nvidia.execute_prepared_linear(*args, base, second_projection=second)
    assert torch.equal(actual, expected)


@pytest.mark.gpu
@pytest.mark.skipif(not _mma_v2_available(), reason="requires NVIDIA SM80 or newer")
@pytest.mark.parametrize(
    ("shape", "dtype", "bias_dtypes", "group_m"),
    [
        ((1537, 256, 1000), torch.bfloat16, (None, None), 0),
        ((1537, 256, 1000), torch.float16, (torch.float16, torch.float32), 8),
        ((1024, 256, 2560), torch.bfloat16, (None, torch.float32), 8),
        ((1024, 256, 2560), torch.float16, (torch.float32, None), 0),
        ((1041, 272, 2577), torch.bfloat16, (torch.float16, torch.float32), 0),
        ((1041, 272, 2577), torch.float16, (None, None), 8),
    ],
)
def test_sm8x_async_copy_swiglu_matches_paired_reference(
    shape, dtype, bias_dtypes, group_m
) -> None:
    torch.manual_seed(901)
    rows, features, width = shape
    qdata = torch.randint(-127, 128, (rows, features), device="cuda", dtype=torch.int8)
    scale = torch.rand(rows, device="cuda") * 0.01
    weights = [
        torch.randint(-127, 128, (width, features), device="cuda", dtype=torch.int8)
        for _ in range(2)
    ]
    scales = [torch.rand(width, device="cuda") * 0.01 for _ in range(2)]
    biases = [
        None if bias_dtype is None else torch.randn(width, device="cuda", dtype=bias_dtype)
        for bias_dtype in bias_dtypes
    ]
    plan = replace(
        int8_nvidia.default_execution_plan(
            weights[0], target=AcceleratorTarget("cuda", "sm89"), rows=rows
        ),
        gemm_group_m=group_m,
    )
    assert plan.gemm_kernel == "gluon_async_copy"
    target = AcceleratorTarget("cuda", "sm89")
    assert int8_nvidia.supports_prepared_swiglu(
        weights[0], weights[1], dtype, execution_plan=plan, target=target
    )

    second = (weights[1], scales[1], biases[1])
    paired = int8_nvidia.execute_prepared_linear(
        qdata,
        scale,
        weights[0],
        scales[0],
        biases[0],
        dtype,
        plan,
        second_projection=second,
        target=target,
    )
    up_part, gate_part = paired.chunk(2, dim=-1)
    expected = (up_part.float() * torch.nn.functional.silu(gate_part.float())).to(dtype)

    actual = int8_nvidia.linear_prepared_swiglu(
        qdata,
        scale,
        weights[0],
        scales[0],
        biases[0],
        second,
        dtype,
        execution_plan=plan,
        target=target,
    )
    torch.testing.assert_close(
        actual,
        expected,
        rtol=2 * torch.finfo(dtype).eps,
        atol=torch.finfo(dtype).smallest_normal,
    )

    storage = torch.full((rows, width + 32), torch.nan, device="cuda", dtype=dtype)
    out = storage[:, 16:-16]
    returned = int8_nvidia.linear_prepared_swiglu(
        qdata,
        scale,
        weights[0],
        scales[0],
        biases[0],
        second,
        dtype,
        out=out,
        execution_plan=plan,
        target=target,
    )
    assert returned is out
    torch.testing.assert_close(out, actual, rtol=0, atol=0)
    assert storage[:, :16].isnan().all()
    assert storage[:, -16:].isnan().all()


@pytest.mark.gpu
@pytest.mark.skipif(not _mma_v2_available(), reason="requires NVIDIA SM80 or newer")
def test_sm8x_async_copy_swiglu_dispatches_medium_large_and_auto_target() -> None:
    torch.manual_seed(903)
    dtype = torch.bfloat16
    target = AcceleratorTarget("cuda", "sm89")

    for rows, features, width in ((1537, 256, 1000), (1024, 256, 2560)):
        qdata = torch.randint(-127, 128, (rows, features), device="cuda", dtype=torch.int8)
        scale = torch.rand(rows, device="cuda") * 0.01
        w = [
            torch.randint(-127, 128, (width, features), device="cuda", dtype=torch.int8)
            for _ in range(2)
        ]
        s = [torch.rand(width, device="cuda") * 0.01 for _ in range(2)]
        second = (w[1], s[1], None)
        plan = int8_nvidia.default_execution_plan(w[0], target=target, rows=rows)
        assert plan.gemm_kernel == "gluon_async_copy"
        with capture_triton_launches() as launched:
            actual = int8_nvidia.linear_prepared_swiglu(
                qdata, scale, w[0], s[0], None, second, dtype, execution_plan=plan, target=target
            )
        assert "int8_async_copy_swiglu_gemm_nvidia_kernel" in launched
        paired = int8_nvidia.execute_prepared_linear(
            qdata, scale, w[0], s[0], None, dtype, plan, second_projection=second, target=target
        )
        up_p, gate_p = paired.chunk(2, dim=-1)
        expected = (up_p.float() * torch.nn.functional.silu(gate_p.float())).to(dtype)
        torch.testing.assert_close(
            actual,
            expected,
            rtol=2 * torch.finfo(dtype).eps,
            atol=torch.finfo(dtype).smallest_normal,
        )

    device_target = AcceleratorTarget.from_device(torch.device("cuda"))
    if device_target.is_nvidia_cuda and device_target.is_supported:
        assert int8_nvidia.supports_prepared_swiglu(w[0], w[1], dtype, execution_plan=plan)
        with capture_triton_launches() as launched:
            auto_actual = int8_nvidia.linear_prepared_swiglu(
                qdata, scale, w[0], s[0], None, second, dtype, execution_plan=plan
            )
        assert "int8_async_copy_swiglu_gemm_nvidia_kernel" in launched
        torch.testing.assert_close(auto_actual, actual, rtol=0, atol=0)


@pytest.mark.gpu
@pytest.mark.skipif(not _mma_v2_available(), reason="requires NVIDIA SM80 or newer")
def test_sm8x_async_copy_swiglu_falls_back_on_fp32_and_unaligned_operands() -> None:
    torch.manual_seed(902)
    rows, features, width = 1024, 256, 2560
    dtype = torch.bfloat16
    qdata = torch.randint(-127, 128, (rows, features), device="cuda", dtype=torch.int8)
    scale = torch.rand(rows, device="cuda") * 0.01
    weights = [
        torch.randint(-127, 128, (width, features), device="cuda", dtype=torch.int8)
        for _ in range(2)
    ]
    scales = [torch.rand(width, device="cuda") * 0.01 for _ in range(2)]
    biases = (
        torch.randn(width, device="cuda", dtype=torch.float16),
        torch.randn(width, device="cuda", dtype=torch.float32),
    )
    target = AcceleratorTarget("cuda", "sm89")
    plan = int8_nvidia.default_execution_plan(weights[0], target=target, rows=rows)

    def assert_fallback(
        in_tensor: torch.Tensor,
        w0: torch.Tensor,
        w1: torch.Tensor,
        out_dtype: torch.dtype,
    ) -> None:
        sec = (w1, scales[1], biases[1])
        paired = int8_nvidia.execute_prepared_linear(
            in_tensor,
            scale,
            w0,
            scales[0],
            biases[0],
            out_dtype,
            plan,
            second_projection=sec,
            target=target,
        )
        up_p, gate_p = paired.chunk(2, dim=-1)
        expected = (up_p.float() * torch.nn.functional.silu(gate_p.float())).to(out_dtype)
        with capture_triton_launches() as launched:
            actual = int8_nvidia.linear_prepared_swiglu(
                in_tensor,
                scale,
                w0,
                scales[0],
                biases[0],
                sec,
                out_dtype,
                execution_plan=plan,
                target=target,
            )
        assert "int8_async_copy_swiglu_gemm_nvidia_kernel" not in launched
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    assert_fallback(qdata, weights[0], weights[1], torch.float32)

    unaligned_q = torch.randint(-127, 128, (rows * features + 16,), device="cuda", dtype=torch.int8)
    unaligned_in = unaligned_q[8 : 8 + rows * features].view(rows, features)
    assert_fallback(unaligned_in, weights[0], weights[1], dtype)

    k_unaligned = features + 8
    in_u = torch.randint(-127, 128, (rows, k_unaligned), device="cuda", dtype=torch.int8)
    w_u = [
        torch.randint(-127, 128, (width, k_unaligned), device="cuda", dtype=torch.int8)
        for _ in range(2)
    ]
    assert not int8_nvidia.supports_prepared_swiglu(
        w_u[0], w_u[1], dtype, execution_plan=plan, target=target
    )
    assert_fallback(in_u, w_u[0], w_u[1], dtype)

    w_strided = torch.randint(-127, 128, (width, 2 * features), device="cuda", dtype=torch.int8)[
        :, :features
    ]
    assert not int8_nvidia.supports_prepared_swiglu(
        w_strided, weights[1], dtype, execution_plan=plan, target=target
    )
    assert_fallback(qdata, w_strided, weights[1], dtype)


@pytest.mark.gpu
@pytest.mark.skipif(not _mma_v2_available(), reason="requires NVIDIA SM80 or newer")
@pytest.mark.parametrize(
    ("rows", "in_features", "group_size", "activation_fn", "dtype", "static"),
    [
        (1, 16, 16, None, torch.bfloat16, False),
        (7, 96, 16, "gelu_tanh", torch.float16, True),
        (129, 256, 256, "swiglu", torch.bfloat16, False),
        (1000, 768, 64, None, torch.float32, True),
        (1000, 1024, 256, "gelu_tanh", torch.bfloat16, False),
        (129, 256, 256, "swiglu", torch.float16, True),
        (1000, 768, 64, "swiglu", torch.float32, False),
        (7, 96, 16, None, torch.float16, False),
        (1000, 1024, 256, "gelu_tanh", torch.float32, True),
    ],
)
def test_sm8x_one_warp_preparation_stays_within_one_code(
    rows, in_features, group_size, activation_fn, dtype, static
):
    torch.manual_seed(rows + in_features)
    width = in_features * (2 if activation_fn == "swiglu" else 1)
    value = (torch.randn(rows, width, device="cuda") * 4).to(dtype)
    input_scale = torch.tensor(0.05, device="cuda") if static else None
    base = nvidia_backend.BACKEND.select_execution_plan(
        AcceleratorTarget("cuda", "sm120"), in_features=in_features
    )
    act = None if activation_fn is None else getattr(Activation, activation_fn)()
    expected_qdata, expected_scale = int8_nvidia.prepare_input_with_plan(
        value,
        in_features,
        group_size,
        activation=act,
        input_scale=input_scale,
        execution_plan=base,
        target=AcceleratorTarget.from_device(value.device),
    )
    one_warp = replace(base, fused_num_warps=1)
    qdata, scale = int8_nvidia.prepare_input_with_plan(
        value,
        in_features,
        group_size,
        activation=act,
        input_scale=input_scale,
        execution_plan=one_warp,
        target=AcceleratorTarget.from_device(value.device),
    )

    if activation_fn is None:
        # Plain rows do not depend on the preparation warp count.
        assert torch.equal(qdata, expected_qdata)
        assert torch.equal(scale, expected_scale)
    else:
        code_error = (qdata.to(torch.int16) - expected_qdata.to(torch.int16)).abs()
        assert code_error.max().item() <= 1
        torch.testing.assert_close(scale, expected_scale, rtol=2e-6, atol=0)


@pytest.mark.parametrize("activation", [None, Activation.gelu_tanh(), Activation.swiglu()])
def test_fused_preparation_validates_input_width_from_qdata(
    activation: Activation | None,
) -> None:
    rows, in_features = 2, 16
    expected_width = in_features * (2 if activation is not None and activation.is_gated else 1)
    value = torch.empty(rows, expected_width + 1)
    input_qdata = torch.empty(rows, in_features, dtype=torch.int8)
    input_scale = torch.empty(rows, dtype=torch.float32)

    with pytest.raises(ValueError, match=f"must have shape \\({rows}, {expected_width}\\)"):
        int8_nvidia._prep_kernels.fused_rotate_quantize_input(
            value,
            input_qdata,
            input_scale,
            16,
            activation=activation,
            num_warps=4,
        )


def test_fused_preparation_rejects_unsupported_row_width() -> None:
    rows, in_features = 2, 49_408
    activation = torch.empty(rows, in_features)
    input_qdata = torch.empty(rows, in_features, dtype=torch.int8)
    input_scale = torch.empty(rows, dtype=torch.float32)

    with pytest.raises(ValueError, match=f"does not support row width {in_features}"):
        int8_nvidia._prep_kernels.fused_rotate_quantize_input(
            activation,
            input_qdata,
            input_scale,
            256,
            num_warps=4,
            target=AcceleratorTarget("cuda", "sm120"),
        )


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm GPU is not available")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("with_bias", [False, True], ids=["no-bias", "bias"])
def test_fused_swiglu_linear_matches_materialized_path(
    dtype: torch.dtype,
    with_bias: bool,
) -> None:
    torch.manual_seed(82)
    rows, in_features, out_features = 512, 512, 96
    qdata = torch.randint(
        -127,
        128,
        (out_features, in_features),
        dtype=torch.int8,
        device="cuda",
    )
    scale = torch.rand(out_features, 1, dtype=torch.float32, device="cuda") * 0.01
    weight = ConvRotInt8Tensor.from_quantized(
        qdata,
        scale,
        group_size=256,
        logical_dtype=dtype,
    )
    raw_up_gate = torch.randn(rows, 2 * in_features, dtype=dtype, device="cuda")
    bias = torch.randn(out_features, dtype=dtype, device="cuda") if with_bias else None
    up, gate = raw_up_gate.chunk(2, dim=-1)
    raw_gate_up = torch.cat((gate, up), dim=-1)

    expected = linear(
        up.float() * torch.nn.functional.silu(gate.float()),
        qdata,
        scale,
        256,
        bias,
    ).to(dtype)
    (actual_default,) = linear_projections(
        raw_gate_up, [(weight, bias)], activation=Activation.swiglu()
    )
    (actual_up_first,) = linear_projections(
        raw_up_gate, [(weight, bias)], activation=Activation.swiglu(up_first=True)
    )

    assert torch.equal(actual_default, actual_up_first)
    torch.testing.assert_close(actual_default, expected, rtol=0.02, atol=0.02)


@pytest.mark.parametrize(
    ("activation_fn", "input_factor", "with_bias"),
    [
        (None, 1, False),
        ("gelu_tanh", 1, True),
        ("relu2", 1, True),
        ("swiglu", 2, True),
    ],
)
def test_semantic_linear_fake_kernel_traces_large_shapes_under_fullgraph_compile(
    activation_fn: str | None,
    input_factor: int,
    with_bias: bool,
) -> None:
    rows, in_features, out_features = 131_072, 14_336, 28_672
    activation = torch.empty(
        rows,
        input_factor * in_features,
        dtype=torch.bfloat16,
        device="meta",
    )
    qdata = torch.empty(out_features, in_features, dtype=torch.int8, device="meta")
    scale = torch.empty(out_features, 1, dtype=torch.float32, device="meta")
    bias = torch.empty(out_features, dtype=torch.bfloat16, device="meta") if with_bias else None

    ensure_convrot_int8_linear_ops()

    def call(
        value: torch.Tensor,
        packed: torch.Tensor,
        weight_scale: torch.Tensor,
        linear_bias: torch.Tensor | None,
    ) -> torch.Tensor:
        if activation_fn is None:
            return torch.ops.piper_kernels.convrot_int8_linear(
                value,
                packed,
                weight_scale,
                linear_bias,
                256,
            )
        prep_q, prep_s = torch.ops.piper_kernels.convrot_int8_prepare_input(
            value,
            256,
            activation_fn,
        )
        return torch.ops.piper_kernels.convrot_int8_linear_prepared(
            prep_q,
            prep_s,
            packed,
            weight_scale,
            linear_bias,
            value.dtype,
        )

    actual = torch.compile(call, backend="eager", fullgraph=True)(
        activation,
        qdata,
        scale,
        bias,
    )

    assert actual.shape == (rows, out_features)
    assert actual.numel() > 2**31
    assert actual.dtype is activation.dtype
    assert actual.device.type == "meta"


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm GPU is not available")
@pytest.mark.parametrize(
    ("activation_fn", "rows", "in_features", "group_size", "input_factor"),
    [
        (None, 17, 64, 64, 1),
        ("gelu_tanh", 512, 512, 256, 1),
        ("relu2", 512, 512, 256, 1),
        ("swiglu", 512, 512, 256, 2),
    ],
)
def test_cuda_semantic_linear_custom_ops_pass_opcheck(
    activation_fn: str | None,
    rows: int,
    in_features: int,
    group_size: int,
    input_factor: int,
) -> None:
    torch.manual_seed(124)
    out_features = 32
    activation = torch.randn(
        rows,
        input_factor * in_features,
        dtype=torch.bfloat16,
        device="cuda",
    )
    qdata = torch.randint(
        -127,
        128,
        (out_features, in_features),
        dtype=torch.int8,
        device="cuda",
    )
    scale = torch.rand(out_features, 1, dtype=torch.float32, device="cuda") * 0.01
    bias = torch.randn(out_features, dtype=torch.bfloat16, device="cuda")
    ensure_convrot_int8_linear_ops()
    if activation_fn is None:
        result = torch.library.opcheck(
            torch.ops.piper_kernels.convrot_int8_linear.default,
            (activation, qdata, scale, bias, group_size),
        )
    else:
        result = torch.library.opcheck(
            torch.ops.piper_kernels.convrot_int8_prepare_input.default,
            (activation, group_size, activation_fn),
        )

    assert set(result.values()) == {"SUCCESS"}


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm GPU is not available")
def test_cuda_semantic_addmm_custom_op_passes_opcheck() -> None:
    torch.manual_seed(126)
    qdata = torch.randint(-127, 128, (32, 64), dtype=torch.int8, device="cuda")
    scale = torch.rand(32, 1, dtype=torch.float32, device="cuda") * 0.01
    mat1 = torch.randn(32, 4, dtype=torch.bfloat16, device="cuda")
    mat2 = torch.randn(4, 64, dtype=torch.bfloat16, device="cuda")
    # Trigger lazy registration of the weight-update custom ops via the public API.
    ConvRotInt8Tensor.from_quantized(qdata, scale, group_size=64).addmm_(mat1, mat2, alpha=0)

    result = torch.library.opcheck(
        torch.ops.piper_kernels.convrot_int8_addmm_.default,
        (qdata, scale, mat1, mat2, 64, 0.5, 1.25, 123),
    )

    assert set(result.values()) == {"SUCCESS"}


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm GPU is not available")
def test_cuda_semantic_add_custom_op_passes_opcheck() -> None:
    torch.manual_seed(127)
    qdata = torch.randint(-127, 128, (32, 64), dtype=torch.int8, device="cuda")
    scale = torch.rand(32, 1, dtype=torch.float32, device="cuda") * 0.01
    update = torch.randn(32, 64, dtype=torch.bfloat16, device="cuda")
    # Trigger lazy registration of the weight-update custom ops via the public API.
    ConvRotInt8Tensor.from_quantized(qdata, scale, group_size=64).add_(update, alpha=0)

    result = torch.library.opcheck(
        torch.ops.piper_kernels.convrot_int8_add_.default,
        (qdata, scale, update, 64, 1.25, 123),
        kwargs={"beta": 0.25},
    )

    assert set(result.values()) == {"SUCCESS"}


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm GPU is not available")
@pytest.mark.parametrize("input_activation", [None, "gelu_tanh", "swiglu"])
def test_cuda_linear_accepts_noncontiguous_vector_bias(
    input_activation: str | None,
) -> None:
    torch.manual_seed(125)
    rows, in_features, out_features = 512, 512, 96
    qdata = torch.randint(
        -127,
        128,
        (out_features, in_features),
        dtype=torch.int8,
        device="cuda",
    )
    scale = torch.rand(out_features, 1, dtype=torch.float32, device="cuda") * 0.01
    weight = ConvRotInt8Tensor.from_quantized(qdata, scale, group_size=256)
    input_factor = 2 if input_activation == "swiglu" else 1
    activation = torch.randn(
        rows,
        input_factor * in_features,
        dtype=torch.bfloat16,
        device="cuda",
    )
    bias = torch.randn(2 * out_features, dtype=torch.bfloat16, device="cuda")[::2]
    assert not bias.is_contiguous()

    if input_activation is None:
        expected = torch.nn.functional.linear(activation, weight, bias.contiguous())
        actual = torch.nn.functional.linear(activation, weight, bias)
    else:
        act = getattr(Activation, input_activation)()
        (expected,) = linear_projections(
            activation,
            [(weight, bias.contiguous())],
            activation=act,
        )
        (actual,) = linear_projections(
            activation,
            [(weight, bias)],
            activation=act,
        )

    assert torch.equal(actual, expected)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm GPU is not available")
def test_triton_linear_runs_under_fullgraph_compile_with_noncontiguous_input() -> None:
    module = nn.Linear(64, 96, bias=True, device="meta", dtype=torch.bfloat16)
    module.weight = nn.Parameter(
        ConvRotInt8Tensor.from_quantized(
            torch.randint(-127, 128, (96, 64), dtype=torch.int8, device="cuda"),
            torch.rand(96, 1, dtype=torch.float32, device="cuda") * 0.01,
            group_size=64,
        ),
        requires_grad=False,
    )
    module.bias = nn.Parameter(
        torch.randn(96, dtype=torch.bfloat16, device="cuda"),
        requires_grad=False,
    )
    activation = torch.randn(2, 17, 64, dtype=torch.bfloat16, device="cuda").transpose(0, 1)
    assert not activation.is_contiguous()
    expected = module(activation)
    actual = torch.compile(module, fullgraph=True)(activation)
    assert torch.equal(actual, expected)


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("grad_mode", "autocast_dtype", "compiled"),
    [
        (torch.no_grad, torch.bfloat16, False),
        (torch.inference_mode, torch.float16, False),
        (torch.no_grad, torch.float16, True),
        (torch.inference_mode, torch.bfloat16, True),
    ],
)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm GPU is not available")
def test_cuda_autocast_normalizes_semantic_linear(
    compiled: bool,
    grad_mode: type[torch.no_grad | torch.inference_mode],
    autocast_dtype: torch.dtype,
) -> None:
    torch.manual_seed(126)
    input = torch.randn(17, 256, device="cuda", dtype=torch.float32) * 0.01  # noqa: A001
    source = torch.randn(128, 256, device="cuda", dtype=torch.bfloat16) * 0.01
    weight = ConvRotInt8Tensor.from_hp(source, group_size=16)
    bias = torch.randn(128, device="cuda", dtype=torch.float32) * 0.01

    def projection(value: torch.Tensor, offset: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.linear(value, weight, offset)

    call = torch.compile(projection, fullgraph=True) if compiled else projection
    with grad_mode(), torch.autocast("cuda", dtype=autocast_dtype):
        actual = call(input, bias)
    with torch.no_grad():
        expected = torch.nn.functional.linear(
            input.to(autocast_dtype),
            weight.to(dtype=autocast_dtype),
            bias.to(autocast_dtype),
        )

    assert actual.dtype is autocast_dtype
    assert torch.isfinite(actual).all()
    assert torch.equal(actual, expected)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm GPU is not available")
@pytest.mark.parametrize("rows", [17, 512], ids=["split", "fused"])
def test_swiglu_linear_runs_under_fullgraph_compile_with_noncontiguous_input(rows: int) -> None:
    torch.manual_seed(97)
    in_features, out_features = 512, 96
    qdata = torch.randint(
        -127,
        128,
        (out_features, in_features),
        dtype=torch.int8,
        device="cuda",
    )
    scale = torch.rand(out_features, 1, dtype=torch.float32, device="cuda") * 0.01
    weight = ConvRotInt8Tensor.from_quantized(qdata, scale, group_size=256)
    activation_storage = torch.randn(
        rows,
        2,
        2 * in_features,
        dtype=torch.bfloat16,
        device="cuda",
    )
    raw_activation = activation_storage[:, 0, :]
    assert not raw_activation.is_contiguous()

    def call(value: torch.Tensor) -> torch.Tensor:
        return linear_projections(value, [weight], activation=Activation.swiglu())[0]

    expected = call(raw_activation)
    actual = torch.compile(call, fullgraph=True)(raw_activation)

    assert torch.equal(actual, expected)


def _reference_requantize_update(
    qdata: torch.Tensor,
    scale: torch.Tensor,
    update: torch.Tensor,
    *,
    group_size: int,
    beta: float,
    alpha: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    rotated_before = qdata.to(torch.float32) * scale
    rotated_merged = beta * rotated_before + alpha * rotate_groups(update.float(), group_size)
    max_abs = rotated_merged.abs().amax(dim=1, keepdim=True)
    expected_scale = torch.where(max_abs > 0, max_abs / 127.0, torch.ones_like(max_abs))
    expected_qdata = torch.where(
        max_abs > 0,
        torch.round(rotated_merged / expected_scale).clamp(-127, 127),
        torch.zeros_like(rotated_merged),
    ).to(torch.int8)
    return expected_qdata, expected_scale


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm GPU is not available")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize(("beta", "alpha"), [(0.25, 1.5), (0, 1.5), (0.25, 0)])
def test_triton_addmm_matches_gpu_reference(
    dtype: torch.dtype,
    beta: float,
    alpha: float,
) -> None:
    torch.manual_seed(18)
    weight = torch.randn(96, 64, dtype=dtype, device="cuda")
    mat1 = torch.randn(96, 8, dtype=dtype, device="cuda")
    mat2 = torch.randn(8, 64, dtype=dtype, device="cuda")
    actual = ConvRotInt8Tensor.from_hp(weight, group_size=64)
    expected_qdata, expected_scale = _reference_requantize_update(
        actual.qdata.cpu(),
        actual.scale.cpu(),
        mat1.cpu().float() @ mat2.cpu().float(),
        group_size=64,
        beta=beta,
        alpha=alpha,
    )

    result = actual.addmm_(mat1, mat2, beta=beta, alpha=alpha)

    assert result is actual
    qdata_error = (
        actual.qdata.to(torch.int16) - expected_qdata.to(actual.qdata.device, torch.int16)
    ).abs()
    assert qdata_error.max().item() <= 2
    assert torch.allclose(
        actual.scale,
        expected_scale.to(actual.scale.device),
        rtol=2 * torch.finfo(dtype).eps,
        atol=1e-7,
    )


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm GPU is not available")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize(("beta", "alpha"), [(1, 1.5), (0.25, -0.25), (-0.5, 1.5), (0, -0.25)])
def test_triton_add_matches_gpu_reference(dtype: torch.dtype, beta: float, alpha: float) -> None:
    torch.manual_seed(19)
    weight = torch.randn(96, 64, dtype=dtype, device="cuda")
    update = torch.randn_like(weight)
    actual = ConvRotInt8Tensor.from_hp(weight, group_size=64)
    expected_qdata, expected_scale = _reference_requantize_update(
        actual.qdata.cpu(),
        actual.scale.cpu(),
        update.cpu(),
        group_size=64,
        beta=beta,
        alpha=alpha,
    )

    result = actual.add_(update, beta=beta, alpha=alpha)

    assert result is actual
    qdata_error = (
        actual.qdata.to(torch.int16) - expected_qdata.to(actual.qdata.device, torch.int16)
    ).abs()
    assert qdata_error.max().item() <= 2
    assert torch.allclose(
        actual.scale,
        expected_scale.to(actual.scale.device),
        rtol=2 * torch.finfo(dtype).eps,
        atol=1e-7,
    )


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm GPU is not available")
def test_triton_addmm_runs_under_torch_compile() -> None:
    torch.manual_seed(30)
    weight = torch.randn(32, 64, dtype=torch.bfloat16, device="cuda")
    mat1 = torch.randn(32, 4, dtype=torch.bfloat16, device="cuda")
    mat2 = torch.randn(4, 64, dtype=torch.bfloat16, device="cuda")
    expected = ConvRotInt8Tensor.from_hp(weight, group_size=64)
    actual = expected.clone()
    expected.addmm_(mat1, mat2, beta=0.5, alpha=1.25, rounding_seed=123)

    def merge(
        target: ConvRotInt8Tensor,
        left: torch.Tensor,
        right: torch.Tensor,
    ) -> ConvRotInt8Tensor:
        return target.addmm_(
            left,
            right,
            beta=0.5,
            alpha=1.25,
            rounding_seed=123,
        )

    result = torch.compile(merge, fullgraph=True)(actual, mat1, mat2)

    assert result is actual
    assert torch.equal(actual.qdata, expected.qdata)
    assert torch.equal(actual.scale, expected.scale)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm GPU is not available")
def test_triton_add_runs_under_torch_compile() -> None:
    torch.manual_seed(31)
    weight = torch.randn(32, 64, dtype=torch.bfloat16, device="cuda")
    update = torch.randn_like(weight)
    expected = ConvRotInt8Tensor.from_hp(weight, group_size=64)
    actual = expected.clone()
    expected.add_(update, alpha=1.25)

    def merge(
        target: ConvRotInt8Tensor,
        dense_update: torch.Tensor,
    ) -> ConvRotInt8Tensor:
        return target.add_(dense_update, alpha=1.25)

    result = torch.compile(merge, fullgraph=True)(actual, update)

    assert result is actual
    assert torch.equal(actual.qdata, expected.qdata)
    assert torch.equal(actual.scale, expected.scale)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm GPU is not available")
def test_triton_addmm_stochastic_rounding_replays_and_is_unbiased() -> None:
    rows, cols = 32, 8192
    rotated_update = torch.ones(rows, cols, dtype=torch.bfloat16, device="cuda")
    rotated_update[:, -1] = 2.0
    mat1 = torch.eye(rows, dtype=torch.bfloat16, device="cuda")
    mat2 = rotate_groups(rotated_update, 256)

    def make_weight() -> ConvRotInt8Tensor:
        return ConvRotInt8Tensor.from_quantized(
            torch.zeros(rows, cols, dtype=torch.int8, device="cuda"),
            torch.ones(rows, 1, dtype=torch.float32, device="cuda"),
            group_size=256,
            logical_dtype=torch.bfloat16,
        )

    first = make_weight()
    replay = make_weight()
    other = make_weight()
    first.addmm_(mat1, mat2, beta=0, rounding_seed=(1 << 64) - 1)
    replay.addmm_(mat1, mat2, beta=0, rounding_seed=(1 << 64) - 1)
    other.addmm_(mat1, mat2, beta=0, rounding_seed=(1 << 64) - 2)

    assert torch.equal(first.qdata, replay.qdata)
    assert torch.equal(first.scale, replay.scale)
    assert not torch.equal(first.qdata, other.qdata)
    assert torch.equal(first.scale, other.scale)
    samples = first.qdata[:, :-1]
    assert bool(((samples == 63) | (samples == 64)).all())
    assert samples.to(torch.float32).mean().item() == pytest.approx(63.5, abs=0.01)
    assert bool((first.qdata[:, -1] == 127).all())


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm GPU is not available")
def test_triton_addmm_handles_underflowing_float16_scale() -> None:
    rotated_update = torch.zeros(1, 16, dtype=torch.float16, device="cuda")
    rotated_update[0, 0] = 1e-6
    mat1 = torch.ones(1, 1, dtype=torch.float16, device="cuda")
    mat2 = rotate_groups(rotated_update, 16)
    qdata = torch.zeros(1, 16, dtype=torch.int8, device="cuda")
    scale = torch.ones(1, 1, dtype=torch.float32, device="cuda")
    actual = ConvRotInt8Tensor.from_quantized(
        qdata.clone(),
        scale.clone(),
        group_size=16,
        logical_dtype=torch.float16,
    )
    expected_qdata, expected_scale = _reference_requantize_update(
        actual.qdata.cpu(),
        actual.scale.cpu(),
        mat1.cpu().float() @ mat2.cpu().float(),
        group_size=16,
        beta=0,
        alpha=1.0,
    )
    actual.addmm_(mat1, mat2, beta=0)

    assert torch.equal(actual.qdata, expected_qdata.to(actual.qdata.device))
    assert torch.equal(actual.scale, expected_scale.to(actual.scale.device))
    assert actual.qdata[0, 0] == 127
    assert torch.count_nonzero(actual.qdata[0, 1:]) == 0


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm GPU is not available")
def test_triton_linear_handles_underflowing_float16_input_scale() -> None:
    rotated_activation = torch.zeros(1, 16, dtype=torch.float16, device="cuda")
    rotated_activation[0, 0] = 1e-6
    activation = rotate_groups(rotated_activation, 16)
    qdata = torch.arange(-8, 8, dtype=torch.int8, device="cuda").reshape(1, 16)
    scale = torch.ones(1, 1, dtype=torch.float32, device="cuda")
    weight = ConvRotInt8Tensor.from_quantized(
        qdata,
        scale,
        group_size=16,
        logical_dtype=torch.float16,
    )

    expected = linear(activation, qdata, scale, 16)
    actual = torch.nn.functional.linear(activation, weight)

    assert torch.equal(actual, expected)
