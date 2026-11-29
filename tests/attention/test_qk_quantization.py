"""Tests for shared Sage-style Q/K reference preparation."""

import pytest
import torch

from piper_kernels.attention.kernels.qk_quantization.int8.sage import (
    triton as triton_qk_quantization,
)
from piper_kernels.attention.kernels.qk_quantization.int8.sage.reference import (
    encode_residual_int8,
    quantize_query_key,
    quantize_tile_centered_query_key,
)
from piper_kernels.attention.sage_attention_2pp import triton as sage_triton

_SIGNED_HADAMARD_MASK = (0xF62B39F3, 0x802576E6, 0x910D4CFD, 0x4F877B5A)


def _signed_hadamard(head_dim: int) -> torch.Tensor:
    signs = torch.tensor(
        [
            1.0 if _SIGNED_HADAMARD_MASK[index // 32] & (1 << (index % 32)) else -1.0
            for index in range(head_dim)
        ]
    )
    hadamard = torch.tensor([[1.0]])
    while hadamard.shape[0] < head_dim:
        hadamard = torch.cat(
            (
                torch.cat((hadamard, hadamard), dim=1),
                torch.cat((hadamard, -hadamard), dim=1),
            ),
            dim=0,
        )
    return signs[:, None] * hadamard / head_dim**0.5


@pytest.mark.parametrize("head_dim", [64, 128])
def test_quantize_query_key_uses_fixed_orthogonal_rotation(head_dim: int) -> None:
    torch.manual_seed(71)
    query = torch.randn(1, 2, 5, head_dim, dtype=torch.float16)
    key = torch.randn(1, 2, 5, head_dim, dtype=torch.float16)
    rotation = _signed_hadamard(head_dim)
    torch.testing.assert_close(
        rotation @ rotation.transpose(-1, -2),
        torch.eye(head_dim),
        atol=1e-5,
        rtol=1e-5,
    )

    query_int8, _, query_scale, _ = quantize_query_key(query, key, granularity="per_thread")
    expected_rotated = query.float() @ rotation
    dequantized = query_int8.float() * query_scale[..., None]
    assert bool(((dequantized - expected_rotated).abs() <= query_scale[..., None] / 2 + 1e-5).all())


def test_quantize_query_key_rejects_unsupported_head_widths() -> None:
    empty = torch.empty((1, 1, 2, 32), dtype=torch.float16)
    with pytest.raises(ValueError, match="must be one of 64, 128"):
        quantize_query_key(empty, empty, granularity="per_thread")


@pytest.mark.parametrize("granularity", ["per_thread", "per_warp"])
def test_quantize_query_key_centers_and_smooths_before_quantization(
    granularity: str,
) -> None:
    torch.manual_seed(70)
    query = torch.randn(2, 3, 35, 64, dtype=torch.float16)
    key = torch.randn(2, 3, 67, 64, dtype=torch.float16)

    query_int8, key_int8, query_scale, key_scale = quantize_query_key(
        query,
        key,
        granularity=granularity,  # type: ignore[arg-type]
    )

    rotation = _signed_hadamard(64)
    query_rotated = query.float() @ rotation
    key_centered = (key.float() - key.float().mean(dim=2, keepdim=True)) @ rotation
    query_error = (query_int8.float() * query_scale[..., None] - query_rotated).abs()
    key_error = (key_int8.float() * key_scale[..., None] - key_centered).abs()
    assert query_int8.shape == query.shape
    assert key_int8.shape == key.shape
    assert query_scale.shape == query.shape[:3]
    assert key_scale.shape == key.shape[:3]
    assert bool((query_error <= query_scale[..., None] / 2 + 1e-5).all())
    assert bool((key_error <= key_scale[..., None] / 2 + 1e-5).all())


def test_quantize_query_key_rejects_unknown_granularity() -> None:
    value = torch.empty((1, 1, 8, 64), dtype=torch.float16)

    with pytest.raises(ValueError, match="unknown Q/K quantization granularity"):
        quantize_query_key(value, value, granularity="row")  # type: ignore[arg-type]


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("grouped", [False, True])
def test_prepared_query_key_is_shared_quantization_contract(grouped: bool) -> None:
    torch.manual_seed(82 + grouped)
    query = torch.randn(1, 2, 35, 128, device="cuda", dtype=torch.bfloat16)
    key = torch.randn(1, 2, 67, 128, device="cuda", dtype=torch.bfloat16)
    key_mean = key.float().mean(dim=2)
    softmax_scale = 128**-0.5

    actual = sage_triton.prepare_query_key(
        query,
        key,
        key_mean,
        softmax_scale,
        grouped=grouped,
        storage_query_length=64,
        storage_key_length=128,
    )
    expected_query, expected_query_scale = triton_qk_quantization.prepare_query(
        query,
        softmax_scale,
        grouped=grouped,
        storage_query_length=64,
    )
    expected_key, expected_key_scale = sage_triton.prepare_key(
        key,
        key_mean,
        grouped=grouped,
        storage_key_length=128,
    )

    assert torch.equal(actual.query, expected_query)
    assert torch.equal(actual.key, expected_key)
    assert torch.equal(actual.query_scale, expected_query_scale)
    assert torch.equal(actual.key_scale, expected_key_scale)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.usefixtures("large_device_memory")
@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("strided_axis", [0, 1, 2], ids=["batch", "head", "sequence"])
def test_query_key_quantization_preserves_offsets_above_int32(
    grouped: bool, strided_axis: int
) -> None:
    """Small logical tensors exercise addresses beyond 2**31 elements."""
    if torch.cuda.mem_get_info()[0] < 7 * 2**30:
        pytest.skip("requires 7 GiB free for strided input and output storage")
    shape = [1, 1, 1, 128]
    shape[strided_axis] = 3
    torch.manual_seed(83)
    compact = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
    strides = list(compact.stride())
    strides[strided_axis] = 2**30
    value = torch.empty_strided(shape, strides, device="cuda", dtype=torch.bfloat16)
    value.copy_(compact)
    mean = compact.float().mean(dim=2)

    expected_query, expected_query_scale = triton_qk_quantization.prepare_query(
        compact, 128**-0.5, grouped=grouped
    )
    query, query_scale = triton_qk_quantization.prepare_query(value, 128**-0.5, grouped=grouped)
    torch.testing.assert_close(query, expected_query, atol=0, rtol=0)
    torch.testing.assert_close(query_scale, expected_query_scale, atol=0, rtol=0)

    expected_key, expected_key_scale = sage_triton.prepare_key(
        compact, mean, grouped=grouped, storage_key_length=shape[2]
    )
    # Exercise wide output offsets too; prepare_query owns compact output storage.
    key = torch.empty_strided(shape, strides, device="cuda", dtype=torch.int8)
    key_scale = torch.empty_like(expected_key_scale)
    sage_triton.prepare_key(
        value, mean, grouped=grouped, storage_key_length=shape[2], out=(key, key_scale)
    )
    torch.testing.assert_close(key, expected_key, atol=0, rtol=0)
    torch.testing.assert_close(key_scale, expected_key_scale, atol=0, rtol=0)


@pytest.mark.parametrize("granularity", ["per_thread", "per_warp"])
def test_quantize_tile_centered_query_key_masks_block_lengths(granularity: str) -> None:
    torch.manual_seed(79)
    query = torch.randn(2, 2, 128, 64, dtype=torch.bfloat16)
    key = torch.randn(2, 2, 128, 64, dtype=torch.bfloat16)
    valid_key_rows = torch.zeros((2, 64), dtype=torch.bool)
    valid_key_rows[0, :17] = True
    valid_key_rows[1, :51] = True

    (
        query_int8,
        key_int8,
        query_scale,
        key_scale,
        key_center,
        key_center_scale,
    ) = quantize_tile_centered_query_key(
        query,
        key,
        tile_rows=64,
        granularity=granularity,  # type: ignore[arg-type]
        valid_key_rows=valid_key_rows,
    )

    masked_tiles = key.float().reshape(2, 2, 2, 64, 64) * valid_key_rows[None, None, :, :, None]
    rotated_tiles = masked_tiles @ _signed_hadamard(64)
    valid_mask = valid_key_rows[None, None, :, :, None]
    tile_max = rotated_tiles.masked_fill(~valid_mask, -torch.inf).amax(dim=3)
    tile_min = rotated_tiles.masked_fill(~valid_mask, torch.inf).amin(dim=3)
    expected_center, expected_center_scale = encode_residual_int8(0.5 * (tile_max + tile_min))
    torch.testing.assert_close(key_center, expected_center, atol=0, rtol=0)
    torch.testing.assert_close(key_center_scale, expected_center_scale, atol=1e-6, rtol=1e-6)
    assert query_int8.shape == query.shape
    assert key_int8.shape == key.shape
    assert query_scale.shape == query.shape[:3]
    assert key_scale.shape == key.shape[:3]
    invalid = ~valid_key_rows.reshape(128)
    assert bool((key_int8[:, :, invalid] == 0).all())


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.usefixtures("large_device_memory")
@pytest.mark.parametrize("strided_axis", [0, 1, 2], ids=["batch", "head", "sequence"])
def test_tile_centered_key_quantization_preserves_offsets_above_int32(strided_axis: int) -> None:
    """Small logical tensors exercise addresses beyond 2**31 elements."""
    if torch.cuda.mem_get_info()[0] < 7 * 2**30:
        pytest.skip("requires 7 GiB free for strided input and output storage")
    shape = [1, 1, 1, 128]
    shape[strided_axis] = 3
    torch.manual_seed(84)
    compact = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
    strides = list(compact.stride())
    strides[strided_axis] = 2**30
    strided = torch.empty_strided(shape, strides, device="cuda", dtype=torch.bfloat16)
    strided.copy_(compact)

    expected = triton_qk_quantization.prepare_tile_centered_key(compact, storage_key_length=64)
    actual = triton_qk_quantization.prepare_tile_centered_key(strided, storage_key_length=64)
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want, atol=0, rtol=0)
