"""Tests for shared semantic-linear autocast dispatch behavior."""

import pytest
import torch
from torch.nn import functional as F  # noqa: N812

from piper_kernels.weights.convrot.int8 import ConvRotInt8Tensor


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


@pytest.mark.parametrize("input_dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("weight_dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("bias_dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_linear_autocast_converts_each_eligible_operand(
    input_dtype: torch.dtype,
    weight_dtype: torch.dtype,
    bias_dtype: torch.dtype,
) -> None:
    weight = ConvRotInt8Tensor.from_hp(torch.ones((64, 64), dtype=weight_dtype), group_size=64)
    input_tensor = torch.ones((4, 64), dtype=input_dtype)
    bias = torch.full((64,), 0.5, dtype=bias_dtype)

    with torch.autocast("cpu", dtype=torch.bfloat16):
        output = F.linear(input_tensor, weight, bias)

    assert output.dtype is torch.bfloat16
    torch.testing.assert_close(
        output, torch.full((4, 64), 64.5, dtype=torch.bfloat16), atol=1.0, rtol=1e-2
    )
