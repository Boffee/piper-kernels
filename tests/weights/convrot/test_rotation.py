"""Tests for the regular Hadamard rotation exercised through public ConvRot APIs."""

import hashlib
import math

import pytest
import torch

from piper_kernels.ops._linear.convrot.int8 import reference as int8_reference
from piper_kernels.weights import ConvRotInt8Tensor


def _dense_hadamard(size: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    h4 = torch.tensor(
        ((1, 1, 1, -1), (1, 1, -1, 1), (1, -1, 1, 1), (-1, 1, 1, 1)),
        dtype=dtype,
    )
    matrix = h4
    while matrix.shape[0] < size:
        matrix = torch.kron(matrix, h4)
    return matrix / math.sqrt(size)


@pytest.mark.parametrize(
    ("size", "digest"),
    [
        (16, "9b46fb3c57a096bd73a10d9a089ce835fd22c80fc252f10576658e3f958d72ac"),
        (64, "42759176f7fc530ed4a0ae8acbfcf1bb3c4f86fc34ab1b89e3e50a4ed44383af"),
        (256, "de75fba5a830070acfbfec9cf3fba8a70ef4bfc05e9e6e4dc1fa9bb994f3bc5d"),
    ],
)
def test_regular_hadamard_order_matches_comfy_kitchen(size: int, digest: str) -> None:
    """Pin the full sign pattern on ConvRot's production rotation; orthogonality is insufficient."""
    matrix = ConvRotInt8Tensor.from_quantized(
        torch.eye(size, dtype=torch.int8),
        torch.ones((size, 1), dtype=torch.float32),
        group_size=size,
        logical_dtype=torch.float32,
    ).dequantize()
    signs = (matrix * size**0.5).to(torch.int8).view(torch.uint8).flatten().tolist()
    assert hashlib.sha256(bytes(signs)).hexdigest() == digest
    assert torch.equal(matrix @ matrix.T, torch.eye(size))


@pytest.mark.parametrize("group_size", [16, 64, 256])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("leading_shape", [(0,), (5,), (2, 3)])
def test_cpu_butterfly_rotation_matches_dense_hadamard(
    group_size: int,
    dtype: torch.dtype,
    leading_shape: tuple[int, ...],
) -> None:
    torch.manual_seed(17 + group_size)
    features = 2 * group_size
    qdata = torch.randint(-127, 128, (*leading_shape, features), dtype=torch.int8)
    scale = (torch.rand((*leading_shape, 1), dtype=torch.float32) + 0.1) / 127.0
    actual = ConvRotInt8Tensor.from_quantized(
        qdata,
        scale,
        group_size=group_size,
        logical_dtype=dtype,
    ).dequantize()

    matrix = _dense_hadamard(group_size, torch.float32)
    grouped = (qdata.float() * scale).reshape(-1, features // group_size, group_size)
    expected = torch.matmul(grouped, matrix).to(dtype).reshape(qdata.shape)
    assert actual.shape == qdata.shape
    assert actual.dtype is dtype
    torch.testing.assert_close(actual, expected)


def test_cpu_butterfly_rotation_handles_empty_features() -> None:
    empty = torch.empty(3, 0, dtype=torch.float32)
    qdata, scales = int8_reference.prepare_input(empty, 64, input_scale=torch.tensor(1.0))
    assert qdata.shape == (3, 0)
    assert scales.shape == (3,)


@pytest.mark.parametrize("group_size", [16, 64, 256])
def test_cpu_butterfly_rotation_preserves_fp32_large_magnitude_range(group_size: int) -> None:
    """Per-stage 0.5 scaling avoids intermediate FP32 overflow near FLT_MAX."""
    expected = torch.full((2, group_size), 1e38, dtype=torch.float32)
    actual = ConvRotInt8Tensor.from_quantized(
        torch.ones((2, group_size), dtype=torch.int8),
        torch.full((2, 1), 1e38, dtype=torch.float32),
        group_size=group_size,
        logical_dtype=torch.float32,
    ).dequantize()
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e2)

    quantized = ConvRotInt8Tensor.from_hp(expected, group_size=group_size)
    assert torch.isfinite(quantized.scale).all()
    torch.testing.assert_close(quantized.dequantize(), expected, rtol=1e-2, atol=1e36)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm GPU is not available")
@pytest.mark.parametrize("group_size", [16, 64, 256])
def test_gpu_rotation_is_batch_invariant_and_matches_cpu_butterfly(group_size: int) -> None:
    """GPU FP32 rotation must be bit-exact with CPU butterfly across arbitrary batch sizes."""
    torch.manual_seed(41 + group_size)
    features = max(2048, group_size * 4)
    cpu_value = torch.randn(24, features, dtype=torch.float32)
    gpu_value = cpu_value.cuda()
    ids = torch.tensor([5, 0, 23, 11], device=gpu_value.device)

    cpu_quantized = ConvRotInt8Tensor.from_hp(cpu_value, group_size=group_size)
    gpu_quantized = ConvRotInt8Tensor.from_hp(gpu_value, group_size=group_size)
    gpu_subset = ConvRotInt8Tensor.from_hp(gpu_value[ids], group_size=group_size)

    assert torch.equal(gpu_quantized.qdata.cpu(), cpu_quantized.qdata)
    torch.testing.assert_close(gpu_quantized.scale.cpu(), cpu_quantized.scale, rtol=1e-6, atol=0)
    assert torch.equal(gpu_quantized.qdata[ids], gpu_subset.qdata)
    assert torch.equal(gpu_quantized.scale[ids], gpu_subset.scale)

    # Check bit-exact FP32 rotation between CPU butterfly and GPU kernel via dequantize()
    # on shared (qdata, scale) storage, avoiding CPU/CUDA 1-ULP differences in `/ 127.0`.
    shared_cpu = ConvRotInt8Tensor.from_quantized(
        cpu_quantized.qdata,
        cpu_quantized.scale,
        group_size=group_size,
        logical_dtype=torch.float32,
    )
    shared_gpu = ConvRotInt8Tensor.from_quantized(
        cpu_quantized.qdata.cuda(),
        cpu_quantized.scale.cuda(),
        group_size=group_size,
        logical_dtype=torch.float32,
    )
    shared_gpu_sub = ConvRotInt8Tensor.from_quantized(
        cpu_quantized.qdata.cuda()[ids],
        cpu_quantized.scale.cuda()[ids],
        group_size=group_size,
        logical_dtype=torch.float32,
    )
    cpu_deq = shared_cpu.dequantize()
    gpu_deq = shared_gpu.dequantize()
    assert torch.equal(gpu_deq.cpu(), cpu_deq)
    assert torch.equal(gpu_deq[ids], shared_gpu_sub.dequantize())

    large = torch.full((2, group_size), 1e38, device=gpu_value.device, dtype=torch.float32)
    large_out = ConvRotInt8Tensor.from_quantized(
        torch.ones((2, group_size), dtype=torch.int8, device=gpu_value.device),
        torch.full((2, 1), 1e38, dtype=torch.float32, device=gpu_value.device),
        group_size=group_size,
        logical_dtype=torch.float32,
    ).dequantize()
    assert torch.isfinite(large_out).all()
    torch.testing.assert_close(large_out, large, rtol=1e-5, atol=1e2)

    neg_view = torch._neg_view(gpu_value)
    assert neg_view.is_neg()
    neg_quantized = ConvRotInt8Tensor.from_hp(neg_view, group_size=group_size)
    assert torch.equal(neg_quantized.qdata, -gpu_quantized.qdata)
    assert torch.equal(neg_quantized.scale, gpu_quantized.scale)

    strided_neg = torch._neg_view(gpu_value[:, : group_size * 2 : 2])
    assert strided_neg.is_neg()
    strided_actual = ConvRotInt8Tensor.from_hp(strided_neg, group_size=group_size)
    strided_expected = ConvRotInt8Tensor.from_hp(
        -gpu_value[:, : group_size * 2 : 2], group_size=group_size
    )
    assert torch.equal(strided_actual.qdata, strided_expected.qdata)
    assert torch.equal(strided_actual.scale, strided_expected.scale)
