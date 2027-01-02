"""Paired prepared projections preserve the ordinary INT8 GEMM semantics."""

import pytest
import torch
from _accelerators import rdna4_available, sm80_plus_available
from _triton_inspection import capture_triton_launches
from torch.nn import functional as F  # noqa: N812

from piper_kernels._triton.targets import AcceleratorTarget, device_multiprocessor_count
from piper_kernels.ops._linear.convrot.int8.dispatch import require_linear_backend


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm GPU is not available")
@pytest.mark.parametrize(
    ("shape", "dtype", "bias_dtypes"),
    [
        ((1, 256, 384), torch.bfloat16, (None, None)),
        ((1, 256, 384), torch.float16, (torch.float16, torch.float32)),
        ((1, 16384, 256), torch.bfloat16, (torch.bfloat16, torch.bfloat16)),
        ((1, 16384, 256), torch.float32, (None, torch.float32)),
        ((3, 16384, 300), torch.float16, (torch.float32, None)),
        ((3, 16384, 300), torch.bfloat16, (None, None)),
        ((385, 512, 300), torch.bfloat16, (torch.float16, torch.float32)),
        ((385, 512, 300), torch.float32, (torch.bfloat16, torch.bfloat16)),
        ((129, 5376, 768), torch.bfloat16, (None, torch.float32)),
        ((129, 5376, 768), torch.float16, (torch.float32, None)),
    ],
)
def test_paired_projection_matches_separate(shape, dtype, bias_dtypes) -> None:
    torch.manual_seed(891)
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
    implementation = require_linear_backend(qdata)
    expected = torch.cat(
        [
            implementation.linear_prepared(qdata, scale, w, s, b, dtype)
            for w, s, b in zip(weights, scales, biases, strict=True)
        ],
        dim=-1,
    )
    arguments = (qdata, scale, weights[0], scales[0], biases[0], dtype)
    second = (weights[1], scales[1], biases[1])
    actual = implementation.linear_prepared(*arguments, second_projection=second)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    storage = torch.full((rows, 2 * width + 32), torch.nan, device="cuda", dtype=dtype)
    out = storage[:, 16:-16]
    result = implementation.linear_prepared(*arguments, second_projection=second, out=out)
    assert result is out
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    assert storage[:, :16].isnan().all()
    assert storage[:, -16:].isnan().all()


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm GPU is not available")
def test_paired_projection_rejects_mismatched_weights() -> None:
    qdata = torch.zeros((1, 256), device="cuda", dtype=torch.int8)
    scale = torch.ones(1, device="cuda")
    weight = torch.zeros((384, 256), device="cuda", dtype=torch.int8)
    weight_scale = torch.ones(384, device="cuda")
    with pytest.raises(ValueError, match="matching weight shapes"):
        require_linear_backend(qdata).linear_prepared(
            qdata,
            scale,
            weight,
            weight_scale,
            None,
            torch.bfloat16,
            second_projection=(weight[:128], weight_scale[:128], None),
        )


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm GPU is not available")
@pytest.mark.parametrize(
    ("shape", "dtype", "bias_dtypes"),
    [
        ((1, 256, 384), torch.bfloat16, (None, None)),
        ((32, 256, 2048), torch.bfloat16, (None, None)),
        ((129, 512, 300), torch.float16, (torch.bfloat16, torch.bfloat16)),
        ((1024, 256, 320), torch.bfloat16, (None, None)),
        ((1024, 256, 2560), torch.bfloat16, (None, None)),
        ((1024, 256, 2560), torch.float16, (torch.float16, torch.float32)),
        ((1024, 256, 2560), torch.float32, (None, torch.float32)),
        ((1041, 256, 2560), torch.bfloat16, (torch.float32, None)),
        ((1041, 256, 2560), torch.float16, (None, torch.float32)),
        ((1024, 264, 2560), torch.bfloat16, (torch.bfloat16, torch.bfloat16)),
        ((1041, 272, 2577), torch.bfloat16, (torch.float16, torch.float32)),
        ((1041, 272, 2577), torch.float32, (None, None)),
    ],
)
def test_prepared_swiglu_matches_paired_reference(shape, dtype, bias_dtypes) -> None:
    torch.manual_seed(893)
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
    implementation = require_linear_backend(qdata)
    expected_paired = False
    if rdna4_available():
        plan = implementation.default_execution_plan(
            weights[0], rows=rows, paired=True, swiglu=True
        )
        expected_paired = (
            plan.gemm_split_k == 1
            and plan.gemm_block_m >= 16
            and plan.gemm_block_n >= 32
            and (plan.gemm_block_m // 16) * (plan.gemm_block_n // 32) >= plan.gemm_num_warps
            and width % (plan.gemm_block_n // 2) == 0
            and features % plan.gemm_block_k == 0
        )
        expected_fused = dtype in (torch.float16, torch.bfloat16) and expected_paired
    else:
        sms = device_multiprocessor_count(qdata.device)
        gluon_ctas = ((rows + 127) // 128) * ((2 * width + 255) // 256)
        expected_fused = (
            dtype in (torch.float16, torch.bfloat16)
            and sm80_plus_available()
            and features % 16 == 0
            and gluon_ctas * 2 >= sms
        )
    assert (
        implementation.supports_prepared_swiglu(weights[0], weights[1], dtype, rows=rows)
        is expected_fused
    )
    arguments = (qdata, scale, weights[0], scales[0], biases[0])
    second = (weights[1], scales[1], biases[1])
    paired = implementation.linear_prepared(*arguments, dtype, second_projection=second)
    up_part, gate_part = paired.chunk(2, dim=-1)
    expected = (up_part.float() * F.silu(gate_part.float())).to(dtype)

    with capture_triton_launches() as launched:
        actual = implementation.linear_prepared_swiglu(*arguments, second, dtype)
    if rdna4_available():
        assert ("int8_paired_gemm_amd_kernel" in launched) is expected_paired
    elif sm80_plus_available():
        nv_swiglu_kernel = (
            "int8_tma_swiglu_gemm_nvidia_kernel"
            if AcceleratorTarget.from_device(qdata.device).supports_tma
            else "int8_async_copy_swiglu_gemm_nvidia_kernel"
        )
        assert (nv_swiglu_kernel in launched) is expected_fused
    if expected_fused:
        torch.testing.assert_close(
            actual,
            expected,
            rtol=2 * torch.finfo(dtype).eps,
            atol=torch.finfo(dtype).smallest_normal,
        )
    else:
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    storage = torch.full((rows, width + 32), torch.nan, device="cuda", dtype=dtype)
    out = storage[:, 16:-16]
    result = implementation.linear_prepared_swiglu(*arguments, second, dtype, out=out)
    assert result is out
    torch.testing.assert_close(result, actual, rtol=0, atol=0)
    assert storage[:, :16].isnan().all()
    assert storage[:, -16:].isnan().all()


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm GPU is not available")
def test_prepared_swiglu_validates_outputs_handles_3d_and_empty() -> None:
    torch.manual_seed(895)
    batch, seq, features, width = 2, 512, 256, 2_560
    dtype = torch.bfloat16
    qdata = torch.randint(-127, 128, (batch, seq, features), device="cuda", dtype=torch.int8)
    scale = torch.rand((batch, seq), device="cuda") * 0.01
    weights = [
        torch.randint(-127, 128, (width, features), device="cuda", dtype=torch.int8)
        for _ in range(2)
    ]
    scales = [torch.rand(width, device="cuda") * 0.01 for _ in range(2)]
    implementation = require_linear_backend(qdata)
    second = (weights[1], scales[1], None)
    args = (qdata, scale, weights[0], scales[0], None, second, dtype)

    with pytest.raises(ValueError, match="matching weight shapes"):
        implementation.linear_prepared_swiglu(
            qdata,
            scale,
            weights[0],
            scales[0],
            None,
            (weights[1][:128], scales[1][:128], None),
            dtype,
        )

    wrong_shape = torch.empty((batch, seq, width + 1), device="cuda", dtype=dtype)
    with pytest.raises(ValueError, match="expected shape"):
        implementation.linear_prepared_swiglu(*args, out=wrong_shape)

    wrong_dtype = torch.full((batch, seq, width), float("nan"), device="cuda", dtype=torch.float16)
    with pytest.raises(ValueError, match="expected shape"):
        implementation.linear_prepared_swiglu(*args, out=wrong_dtype)
    assert wrong_dtype.isnan().all()

    transposed = (
        torch.empty((width, batch * seq), device="cuda", dtype=dtype).t().view(batch, seq, width)
    )
    with pytest.raises(ValueError, match="column-contiguous"):
        implementation.linear_prepared_swiglu(*args, out=transposed)

    nonviewable = torch.full(
        (batch, seq + 2, width + 32), float("nan"), device="cuda", dtype=dtype
    )[:, :seq, 16:-16]
    with pytest.raises(ValueError, match="viewable as a 2-D row-strided matrix"):
        implementation.linear_prepared_swiglu(*args, out=nonviewable)
    assert nonviewable.isnan().all()

    paired = implementation.linear_prepared(
        qdata, scale, weights[0], scales[0], None, dtype, second_projection=second
    )
    up_part, gate_part = paired.chunk(2, dim=-1)
    expected = (up_part.float() * F.silu(gate_part.float())).to(dtype)
    actual = implementation.linear_prepared_swiglu(*args)
    assert actual.shape == (batch, seq, width)
    if sm80_plus_available() or rdna4_available():
        torch.testing.assert_close(
            actual,
            expected,
            rtol=2 * torch.finfo(dtype).eps,
            atol=torch.finfo(dtype).smallest_normal,
        )
    else:
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    storage = torch.full((batch, seq, width + 32), float("nan"), device="cuda", dtype=dtype)
    strided_out = storage[:, :, 16:-16]
    returned = implementation.linear_prepared_swiglu(*args, out=strided_out)
    assert returned is strided_out
    torch.testing.assert_close(strided_out, actual, rtol=0, atol=0)
    assert storage[:, :, :16].isnan().all()
    assert storage[:, :, -16:].isnan().all()

    empty = implementation.linear_prepared_swiglu(
        qdata[:0].view(0, features),
        scale[:0].view(0),
        weights[0],
        scales[0],
        None,
        second,
        dtype,
    )
    assert empty.shape == (0, width)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm GPU is not available")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_prepared_swiglu_preserves_projection_rounding(dtype: torch.dtype) -> None:
    rows, features, width = 1_024, 256, 2_560
    qdata = torch.ones((rows, features), device="cuda", dtype=torch.int8)
    scale = torch.ones(rows, device="cuda")
    weights = [torch.ones((width, features), device="cuda", dtype=torch.int8) for _ in range(2)]
    # 1.0 + 0.49 * eps rounds back to 1.0 in 16-bit, so only pre-activation
    # rounding matches (1.0 * silu(1.0)).to(dtype).
    unrounded_value = 1.0 + 0.49 * torch.finfo(dtype).eps
    weight_scale = torch.full((width,), unrounded_value / features, device="cuda")
    implementation = require_linear_backend(qdata)

    paired = implementation.linear_prepared(
        qdata,
        scale,
        weights[0],
        weight_scale,
        None,
        dtype,
        second_projection=(weights[1], weight_scale, None),
    )
    assert torch.equal(paired, torch.ones_like(paired))

    actual = implementation.linear_prepared_swiglu(
        qdata,
        scale,
        weights[0],
        weight_scale,
        None,
        (weights[1], weight_scale, None),
        dtype,
    )
    ones = torch.ones((rows, width), device="cuda", dtype=torch.float32)
    expected_rounded = (ones * F.silu(ones)).to(dtype)
    unrounded = torch.full((rows, width), unrounded_value, device="cuda", dtype=torch.float32)
    expected_unrounded = (unrounded * F.silu(unrounded)).to(dtype)
    assert not torch.equal(expected_rounded, expected_unrounded)
    torch.testing.assert_close(actual, expected_rounded, rtol=0, atol=0)
