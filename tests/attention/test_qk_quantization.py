"""Tests for shared Piper Q/K rotation, reference quantization, and 64-bit stride safety."""

import pytest
import torch
from _accelerators import sm80_plus_available

from piper_kernels.attention._kernels.piper.reference import (
    encode_residual_int8,
    quantize_per_token,
    quantize_tile_centered_query_key,
    rotate_signed_hadamard_heads,
)
from piper_kernels.attention._piper._nvidia import backend as nv_backend

_SIGNED_HADAMARD_MASK = (
    0xF62B39F3,
    0x802576E6,
    0x910D4CFD,
    0x4F877B5A,
    0x259AFA6F,
    0xA414A619,
    0xA645CCC0,
    0x60F53CF1,
)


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


@pytest.mark.parametrize("head_dim", [64, 128, 256])
def test_rotate_and_quantize_per_token_uses_fixed_orthogonal_rotation(head_dim: int) -> None:
    torch.manual_seed(71)
    query = torch.randn(1, 2, 5, head_dim, dtype=torch.float16)
    rotation = _signed_hadamard(head_dim)
    torch.testing.assert_close(
        rotation @ rotation.transpose(-1, -2),
        torch.eye(head_dim),
        atol=1e-5,
        rtol=1e-5,
    )

    rotated = rotate_signed_hadamard_heads(query)
    expected_rotated = query.float() @ rotation
    torch.testing.assert_close(rotated, expected_rotated, atol=1e-5, rtol=1e-5)

    query_int8, query_scale = quantize_per_token(rotated, 127)
    dequantized = query_int8.float() * query_scale[..., None]
    assert bool(((dequantized - expected_rotated).abs() <= query_scale[..., None] / 2 + 1e-5).all())


def test_rotate_signed_hadamard_rejects_unsupported_head_widths() -> None:
    empty = torch.empty((1, 1, 2, 32), dtype=torch.float16)
    with pytest.raises(ValueError, match="must be one of 64, 128, 256"):
        rotate_signed_hadamard_heads(empty)


@pytest.mark.parametrize("head_dim", [64, 128, 256])
def test_quantize_tile_centered_query_key_centers_and_smooths_tiles(head_dim: int) -> None:
    torch.manual_seed(70 + head_dim)
    query = torch.randn(2, 3, 35, head_dim, dtype=torch.float16)
    key = torch.randn(2, 3, 128, head_dim, dtype=torch.float16) + 3.0

    (
        query_int8,
        key_int8,
        query_scale,
        key_scale,
        key_center,
        key_center_scale,
    ) = quantize_tile_centered_query_key(query, key, tile_rows=64)

    rotation = _signed_hadamard(head_dim)
    query_rotated = query.float() @ rotation
    key_tiles = key.float().reshape(2, 3, 2, 64, head_dim)
    rotated_tiles = key_tiles @ rotation
    tile_mean = rotated_tiles.mean(dim=3, keepdim=True)
    key_centered = (rotated_tiles - tile_mean).reshape_as(key)
    reconstructed_center = (
        key_center[..., 0, :].float() * key_center_scale[..., 0:1]
        + key_center[..., 1, :].float() * key_center_scale[..., 1:2]
    )
    torch.testing.assert_close(reconstructed_center, tile_mean.squeeze(3), atol=1e-3, rtol=1e-3)
    query_error = (query_int8.float() * query_scale[..., None] - query_rotated).abs()
    key_error = (key_int8.float() * key_scale[..., None] - key_centered).abs()
    assert query_int8.shape == query.shape
    assert key_int8.shape == key.shape
    assert query_scale.shape == query.shape[:3]
    assert key_scale.shape == key.shape[:3]
    assert bool((query_error <= query_scale[..., None] / 2 + 1e-5).all())
    assert bool((key_error <= key_scale[..., None] / 2 + 1e-5).all())


@pytest.mark.gpu
@pytest.mark.skipif(not sm80_plus_available(), reason="requires native NVIDIA Piper kernels")
@pytest.mark.usefixtures("large_device_memory")
@pytest.mark.parametrize("strided_axis", [0, 1, 2], ids=["batch", "head", "sequence"])
@pytest.mark.parametrize("emit_summaries", [False, True], ids=["dense", "sparse"])
def test_query_preparation_preserves_offsets_above_int32(
    strided_axis: int, emit_summaries: bool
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

    if not emit_summaries:
        expected = nv_backend.BACKEND.prepare_query(compact, 128**-0.5)
        actual = nv_backend.BACKEND.prepare_query(value, 128**-0.5)
        torch.testing.assert_close(actual.data, expected.data, atol=0, rtol=0)
        torch.testing.assert_close(actual.scale, expected.scale, atol=0, rtol=0)
    else:
        expected = nv_backend.BACKEND.prepare(
            compact,
            128**-0.5,
            sparse_key_blocks=1,
            combined_key=compact,
            combined_value=compact,
            emit_summaries=True,
        )
        actual = nv_backend.BACKEND.prepare(
            value,
            128**-0.5,
            sparse_key_blocks=1,
            combined_key=compact,
            combined_value=compact,
            emit_summaries=True,
        )
        torch.testing.assert_close(actual.query, expected.query, atol=0, rtol=0)
        torch.testing.assert_close(actual.query_scale, expected.query_scale, atol=0, rtol=0)
        assert actual.query_summary is not None
        assert expected.query_summary is not None
        torch.testing.assert_close(actual.query_summary, expected.query_summary, atol=0, rtol=0)


@pytest.mark.parametrize("head_dim", [64, 128, 256])
def test_quantize_tile_centered_query_key_masks_block_lengths(head_dim: int) -> None:
    torch.manual_seed(79 + head_dim)
    query = torch.randn(2, 2, 128, head_dim, dtype=torch.bfloat16)
    key = torch.randn(2, 2, 128, head_dim, dtype=torch.bfloat16)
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
        valid_key_rows=valid_key_rows,
    )

    masked_tiles = (
        key.float().reshape(2, 2, 2, 64, head_dim) * valid_key_rows[None, None, :, :, None]
    )
    rotated_tiles = masked_tiles @ _signed_hadamard(head_dim)
    valid_counts = valid_key_rows.sum(dim=1).clamp(min=1).float()
    tile_mean = rotated_tiles.sum(dim=3) / valid_counts[None, None, :, None]
    expected_center, expected_center_scale = encode_residual_int8(tile_mean)
    assert int((key_center.short() - expected_center.short()).abs().max()) <= 1
    actual_reconstructed = (
        key_center[..., 0, :].float() * key_center_scale[..., 0:1]
        + key_center[..., 1, :].float() * key_center_scale[..., 1:2]
    )
    expected_reconstructed = (
        expected_center[..., 0, :].float() * expected_center_scale[..., 0:1]
        + expected_center[..., 1, :].float() * expected_center_scale[..., 1:2]
    )
    torch.testing.assert_close(actual_reconstructed, expected_reconstructed, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(key_center_scale, expected_center_scale, atol=1e-6, rtol=1e-6)
    assert query_int8.shape == query.shape
    assert key_int8.shape == key.shape
    assert query_scale.shape == query.shape[:3]
    assert key_scale.shape == key.shape[:3]
    invalid = ~valid_key_rows.reshape(128)
    assert bool((key_int8[:, :, invalid] == 0).all())


@pytest.mark.gpu
@pytest.mark.skipif(not sm80_plus_available(), reason="requires native NVIDIA Piper kernels")
@pytest.mark.usefixtures("large_device_memory")
@pytest.mark.parametrize("strided_axis", [0, 1, 2], ids=["batch", "head", "sequence"])
@pytest.mark.parametrize("emit_summaries", [False, True], ids=["dense", "sparse"])
def test_key_and_value_preparation_preserves_offsets_above_int32(
    strided_axis: int, emit_summaries: bool
) -> None:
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

    if not emit_summaries:
        expected_k = nv_backend.BACKEND.prepare_key(compact)
        actual_k = nv_backend.BACKEND.prepare_key(strided)
        torch.testing.assert_close(actual_k.key, expected_k.key, atol=0, rtol=0)
        torch.testing.assert_close(actual_k.key_scale, expected_k.key_scale, atol=0, rtol=0)
        torch.testing.assert_close(actual_k.key_center, expected_k.key_center, atol=0, rtol=0)
        torch.testing.assert_close(
            actual_k.key_center_scale, expected_k.key_center_scale, atol=0, rtol=0
        )
        expected_v = nv_backend.BACKEND.prepare_value(compact)
        actual_v = nv_backend.BACKEND.prepare_value(strided)
        torch.testing.assert_close(actual_v.value, expected_v.value, atol=0, rtol=0)
        torch.testing.assert_close(actual_v.value_mean, expected_v.value_mean, atol=0, rtol=0)
        torch.testing.assert_close(
            actual_v.value_scale_multiplier, expected_v.value_scale_multiplier, atol=0, rtol=0
        )
    else:
        expected_s = nv_backend.BACKEND.prepare(
            compact,
            128**-0.5,
            sparse_key_blocks=1,
            combined_key=compact,
            combined_value=compact,
            emit_summaries=True,
        )
        actual_s = nv_backend.BACKEND.prepare(
            compact,
            128**-0.5,
            sparse_key_blocks=1,
            combined_key=strided,
            combined_value=compact,
            emit_summaries=True,
        )
        torch.testing.assert_close(actual_s.key, expected_s.key, atol=0, rtol=0)
        torch.testing.assert_close(actual_s.key_scale, expected_s.key_scale, atol=0, rtol=0)
        torch.testing.assert_close(actual_s.key_center, expected_s.key_center, atol=0, rtol=0)
        torch.testing.assert_close(
            actual_s.key_center_scale, expected_s.key_center_scale, atol=0, rtol=0
        )
        assert actual_s.key_summary is not None
        assert expected_s.key_summary is not None
        assert actual_s.key_aux is not None
        assert expected_s.key_aux is not None
        torch.testing.assert_close(actual_s.key_summary, expected_s.key_summary, atol=0, rtol=0)
        torch.testing.assert_close(actual_s.key_aux, expected_s.key_aux, atol=0, rtol=0)
