"""Tests for shared semantic-linear bias dtype and autocast dispatch contracts."""

import pytest
import torch
from _accelerators import convrot_int8_w8a8_available
from torch.nn import functional as F  # noqa: N812

from piper_kernels.weights import ConvRotInt8Tensor


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_supported_bias_dtypes(dtype: torch.dtype) -> None:
    weight = ConvRotInt8Tensor.from_quantized(
        torch.empty((64, 64), dtype=torch.int8, device="meta"),
        torch.empty((64, 1), dtype=torch.float32, device="meta"),
        group_size=64,
        logical_dtype=torch.bfloat16,
    )
    bias = torch.empty(64, dtype=dtype, device="meta")

    output = F.linear(torch.empty((4, 64), dtype=torch.bfloat16, device="meta"), weight, bias)

    assert output.shape == (4, 64)
    assert output.dtype is torch.bfloat16


@pytest.mark.parametrize("dtype", [torch.float64, torch.int64, torch.complex64])
def test_unsupported_bias_dtypes(dtype: torch.dtype) -> None:
    weight = ConvRotInt8Tensor.from_quantized(
        torch.empty((64, 64), dtype=torch.int8, device="meta"),
        torch.empty((64, 1), dtype=torch.float32, device="meta"),
        group_size=64,
        logical_dtype=torch.bfloat16,
    )
    bias = torch.empty(64, dtype=dtype, device="meta")

    with pytest.raises(ValueError, match="must be FP16, BF16, or FP32"):
        F.linear(torch.empty((4, 64), dtype=torch.bfloat16, device="meta"), weight, bias)


@pytest.mark.parametrize("dtype", [torch.float64, torch.int64])
def test_linear_autocast_preserves_ineligible_operands(dtype: torch.dtype) -> None:
    weight = ConvRotInt8Tensor.from_hp(torch.zeros((64, 64), dtype=torch.bfloat16), group_size=64)
    input_tensor = torch.ones((4, 64), dtype=dtype)
    bias = torch.ones(64, dtype=torch.bfloat16)

    with (
        torch.autocast("cpu", dtype=torch.bfloat16),
        pytest.raises(ValueError, match="logical dtype"),
    ):
        F.linear(input_tensor, weight, bias)

    ineligible_bias = torch.ones(64, dtype=dtype)
    with (
        torch.autocast("cpu", dtype=torch.bfloat16),
        pytest.raises(ValueError, match="bias dtype must be FP16, BF16, or FP32"),
    ):
        F.linear(torch.ones((4, 64), dtype=torch.bfloat16), weight, ineligible_bias)


@pytest.mark.gpu
@pytest.mark.skipif(not convrot_int8_w8a8_available(), reason="requires INT8 linear backend")
@pytest.mark.parametrize("input_dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("weight_dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("bias_dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_linear_autocast_converts_each_eligible_operand(
    input_dtype: torch.dtype,
    weight_dtype: torch.dtype,
    bias_dtype: torch.dtype,
) -> None:
    weight = ConvRotInt8Tensor.from_hp(
        torch.ones((64, 64), device="cuda", dtype=weight_dtype), group_size=64
    )
    input_tensor = torch.ones((4, 64), device="cuda", dtype=input_dtype)
    bias = torch.full((64,), 0.5, device="cuda", dtype=bias_dtype)

    with torch.autocast("cuda", dtype=torch.bfloat16):
        output = F.linear(input_tensor, weight, bias)

    assert output.dtype is torch.bfloat16
    torch.testing.assert_close(
        output,
        torch.full((4, 64), 64.5, device="cuda", dtype=torch.bfloat16),
        atol=1.0,
        rtol=1e-2,
    )
