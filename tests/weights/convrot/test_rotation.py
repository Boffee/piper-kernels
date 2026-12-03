"""Tests for the rotation shared by ConvRot storage formats."""

import hashlib

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode

from piper_kernels.weights._convrot import _rotation


@pytest.mark.parametrize(
    ("size", "digest"),
    [
        (16, "9b46fb3c57a096bd73a10d9a089ce835fd22c80fc252f10576658e3f958d72ac"),
        (64, "42759176f7fc530ed4a0ae8acbfcf1bb3c4f86fc34ab1b89e3e50a4ed44383af"),
        (256, "de75fba5a830070acfbfec9cf3fba8a70ef4bfc05e9e6e4dc1fa9bb994f3bc5d"),
    ],
)
def test_regular_hadamard_order_matches_comfy_kitchen(size: int, digest: str) -> None:
    """Pin the full sign pattern; orthogonality alone cannot catch a basis reorder."""
    matrix = _rotation.build_hadamard(size)
    signs = (matrix * size**0.5).to(torch.int8).view(torch.uint8).flatten().tolist()
    assert hashlib.sha256(bytes(signs)).hexdigest() == digest
    assert torch.equal(matrix @ matrix.T, torch.eye(size))


@pytest.mark.parametrize("warm_cache", [False, True])
def test_fake_rotation_does_not_reuse_or_populate_concrete_cache(warm_cache: bool) -> None:
    _rotation._build_hadamard_cached.cache_clear()
    before = _rotation.build_hadamard(16) if warm_cache else None
    with FakeTensorMode():
        fake = _rotation.build_hadamard(16)
        assert isinstance(fake, FakeTensor)
        assert _rotation.build_hadamard(16) is not fake

    concrete = _rotation.build_hadamard(16)
    assert not isinstance(concrete, FakeTensor)
    assert _rotation.build_hadamard(16) is concrete
    if before is not None:
        assert concrete is before


@pytest.mark.parametrize("group_size", [16, 64, 256])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize("leading_shape", [(0,), (5,), (2, 3, 4)])
def test_cpu_butterfly_rotate_groups_matches_dense_hadamard(
    group_size: int,
    dtype: torch.dtype,
    leading_shape: tuple[int, ...],
) -> None:
    torch.manual_seed(17 + group_size)
    features = 2 * group_size
    value = torch.randn(*leading_shape, features, dtype=dtype)
    actual = _rotation.rotate_groups(value, group_size)
    reference_dtype = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
    matrix = _rotation.build_hadamard(group_size, value.device, reference_dtype)
    grouped = value.to(reference_dtype).reshape(-1, features // group_size, group_size)
    expected = torch.matmul(grouped, matrix).to(dtype).reshape(value.shape)
    assert actual.shape == value.shape
    assert actual.dtype is dtype
    torch.testing.assert_close(actual, expected)


def test_cpu_butterfly_rotate_groups_supports_autograd_and_empty_features() -> None:
    empty = torch.empty(3, 0, dtype=torch.float32)
    assert _rotation.rotate_groups(empty, 64).shape == (3, 0)

    x = torch.randn(4, 64, dtype=torch.float64, requires_grad=True)
    y = _rotation.rotate_groups(x, 64)
    y.square().sum().backward()
    assert x.grad is not None
    # H is orthogonal, so d/dx ||x H||^2 = 2x.
    torch.testing.assert_close(x.grad, 2.0 * x.detach())


@pytest.mark.parametrize("group_size", [16, 64, 256])
def test_cpu_butterfly_rotate_groups_preserves_fp32_large_magnitude_range(group_size: int) -> None:
    """Per-stage 0.5 scaling avoids intermediate FP32 overflow near FLT_MAX."""
    value = torch.full((2, group_size), 1e38, dtype=torch.float32)
    actual = _rotation.rotate_groups(value, group_size)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, value, rtol=1e-5, atol=1e2)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm GPU is not available")
@pytest.mark.parametrize("group_size", [16, 64, 256])
def test_gpu_rotate_groups_is_batch_invariant_and_matches_cpu_butterfly(group_size: int) -> None:
    """GPU FP32 rotation must be bit-exact with CPU butterfly across arbitrary batch sizes."""
    torch.manual_seed(41 + group_size)
    features = max(2048, group_size * 4)
    cpu_value = torch.randn(24, features, dtype=torch.float32)
    gpu_value = cpu_value.cuda()
    ids = torch.tensor([5, 0, 23, 11], device=gpu_value.device)

    cpu_rotated = _rotation.rotate_groups(cpu_value, group_size)
    gpu_full = _rotation.rotate_groups(gpu_value, group_size)
    gpu_subset = _rotation.rotate_groups(gpu_value[ids], group_size)

    assert torch.equal(gpu_full.cpu(), cpu_rotated)
    assert torch.equal(gpu_full[ids], gpu_subset)

    large = torch.full((2, group_size), 1e38, device=gpu_value.device, dtype=torch.float32)
    large_out = _rotation.rotate_groups(large, group_size)
    assert torch.isfinite(large_out).all()
    torch.testing.assert_close(large_out, large, rtol=1e-5, atol=1e2)

    neg_view = torch._neg_view(gpu_value)
    assert neg_view.is_neg()
    assert torch.equal(_rotation.rotate_groups(neg_view, group_size), -gpu_full)
    strided_neg = torch._neg_view(gpu_value[:, : group_size * 2 : 2])
    assert strided_neg.is_neg()
    assert torch.equal(
        _rotation.rotate_groups(strided_neg, group_size),
        _rotation.rotate_groups(-gpu_value[:, : group_size * 2 : 2], group_size),
    )
