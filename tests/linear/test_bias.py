"""Tests for the bias dtype contract shared by Piper linear operators."""

import pytest
import torch
from torch.nn import functional as F  # noqa: N812

from piper_kernels.weights.convrot.int8 import ConvRotInt8Tensor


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
