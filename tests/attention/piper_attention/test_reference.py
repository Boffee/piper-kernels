"""Tests for the portable Unified-K64 Piper Attention reference."""

import pytest
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from piper_kernels.attention._piper.reference import reference_piper_attention


@pytest.mark.parametrize("is_causal", [False, True])
@pytest.mark.parametrize("head_dim", [64, 128, 256])
def test_reference_is_close_to_exact_attention(
    head_dim: int,
    is_causal: bool,
) -> None:
    torch.manual_seed(51)
    query = torch.randn(1, 65, 2, head_dim, dtype=torch.bfloat16)
    key = torch.randn_like(query)
    value = torch.randn_like(query)

    actual = reference_piper_attention(
        query,
        key,
        value,
        head_dim**-0.5,
        is_causal,
    )
    # The math oracle avoids native BF16 CPU SDPA crashes on Windows runners.
    with sdpa_kernel(SDPBackend.MATH):
        expected = torch.nn.functional.scaled_dot_product_attention(
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            is_causal=is_causal,
        ).transpose(1, 2)
    error = (actual.float() - expected.float()).abs()

    assert actual.shape == query.shape
    assert actual.dtype is query.dtype
    assert torch.isfinite(actual).all()
    assert error.mean().item() < 0.01
    assert error.max().item() < 0.2


@pytest.mark.parametrize("is_causal", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_reference_centering_restores_constant_value(
    is_causal: bool,
    dtype: torch.dtype,
) -> None:
    torch.manual_seed(52)
    query = torch.randn(1, 65, 2, 64, dtype=dtype)
    key = torch.randn_like(query)
    value_row = torch.randn(1, 1, 2, 64, dtype=dtype)
    value = value_row.expand_as(query).contiguous()

    actual = reference_piper_attention(
        query,
        key,
        value,
        64**-0.5,
        is_causal,
    )

    if dtype is torch.bfloat16:
        torch.testing.assert_close(actual, value, atol=0.0, rtol=0.0)
    else:
        # V64 block means are stored in BF16; FP16 constant rows preserve BF16 precision.
        torch.testing.assert_close(actual, value, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("boundary", [64, 1024])
def test_causal_reference_is_independent_of_future_value_blocks(boundary: int) -> None:
    torch.manual_seed(53)
    query = torch.randn(1, boundary + 33, 1, 64, dtype=torch.float16)
    key = torch.randn_like(query)
    value = torch.randn_like(query)
    changed_value = value.clone()
    changed_value[:, boundary:] = torch.randn_like(changed_value[:, boundary:]) * 32

    original = reference_piper_attention(query, key, value, 64**-0.5, True)
    changed = reference_piper_attention(query, key, changed_value, 64**-0.5, True)

    torch.testing.assert_close(
        original[:, :boundary],
        changed[:, :boundary],
        atol=0.0,
        rtol=0.0,
    )


@pytest.mark.parametrize("is_causal", [False, True])
@pytest.mark.parametrize("constant_value", [2.0**100, -(2.0**100)])
def test_reference_restores_large_constant_value(
    is_causal: bool,
    constant_value: float,
) -> None:
    query = torch.zeros(1, 2048, 2, 64, dtype=torch.bfloat16)
    key = torch.zeros_like(query)
    value = torch.full_like(query, constant_value)

    actual = reference_piper_attention(query, key, value, 64**-0.5, is_causal)

    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, value, atol=0.0, rtol=0.0)


@pytest.mark.parametrize("is_causal", [False, True])
def test_reference_large_key_center_bias_stays_finite_in_fp32(is_causal: bool) -> None:
    query = torch.ones(1, 1025, 1, 64, dtype=torch.bfloat16)
    key = torch.full_like(query, 256.0)
    value = torch.ones_like(query)

    actual = reference_piper_attention(query, key, value, 1000.0, is_causal)

    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, value, atol=0.0, rtol=0.0)


@pytest.mark.parametrize("is_causal", [False, True])
def test_reference_preserves_score_precision_under_large_k_bias(is_causal: bool) -> None:
    # A huge shared key offset (k_bias ~ 2e8) must not wash out small intra-block
    # score differences before softmax exponentiation.
    query = torch.zeros(1, 64, 1, 64, dtype=torch.bfloat16)
    query[:, :, :, :2] = 2.0
    key = torch.zeros_like(query)
    key[:, :, :, 0] = 1.0e9
    key[:, 0, :, 1] = 64.0
    value = torch.zeros_like(query)
    value[:, 0, :, 0] = 1.0

    actual = reference_piper_attention(query, key, value, 0.1, is_causal)

    assert torch.isfinite(actual).all()
    assert actual[0, -1, 0, 0].item() > 0.9


@pytest.mark.parametrize("is_causal", [False, True])
def test_reference_scales_multi_block_key_bias(is_causal: bool) -> None:
    torch.manual_seed(54)
    query = torch.zeros(1, 1025, 1, 64, dtype=torch.bfloat16)
    query[:, :, :, 0] = 1.0
    key = torch.zeros_like(query)
    key[:, 1024:, :, 0] = 8.0
    value = torch.zeros_like(query)
    value[:, 1024:, :, 0] = 1.0

    actual = reference_piper_attention(query, key, value, 0.125, is_causal)
    with sdpa_kernel(SDPBackend.MATH):
        expected = torch.nn.functional.scaled_dot_product_attention(
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            scale=0.125,
            is_causal=is_causal,
        ).transpose(1, 2)

    torch.testing.assert_close(actual, expected, atol=0.01, rtol=0.02)


@pytest.mark.parametrize("is_causal", [False, True])
def test_reference_preserves_intra_block_weights_under_large_k_bias(is_causal: bool) -> None:
    query = torch.zeros(1, 128, 1, 64, dtype=torch.bfloat16)
    query[:, :, :, :2] = 1.0
    key = torch.zeros_like(query)
    key[:, :, :, 0] = 1.0e9
    # Put +128 / -128 inside each K64 block (>= 2 ULP of 1e9 in FP32 Hadamard) with
    # scale=0.0625 so k_bias ~ 9e7 would still wash out the +-8 score delta if folded in.
    for start in (0, 64):
        key[:, start : start + 32, :, 1] = 128.0
        key[:, start + 32 : start + 64, :, 1] = -128.0
    value = torch.zeros_like(query)
    for start in (0, 64):
        value[:, start : start + 32, :, 0] = 1.0

    actual = reference_piper_attention(query, key, value, 0.0625, is_causal)

    assert torch.isfinite(actual).all()
    assert actual[0, -1, 0, 0].item() > 0.9


@pytest.mark.parametrize("boundary", [64, 1024])
def test_causal_reference_is_independent_of_future_key_blocks(boundary: int) -> None:
    query = torch.zeros(1, boundary + 3, 1, 64, dtype=torch.bfloat16)
    query[:, :, :, 0] = 1.0
    key = torch.zeros_like(query)
    half = boundary // 2
    key[:, :half, :, 0] = 1.0
    key[:, half:boundary, :, 0] = -1.0
    value = torch.zeros_like(query)
    value[:, :half, :, 0] = 1.0
    changed_key = key.clone()
    changed_key[:, boundary, :, 0] = 2.0**60

    original = reference_piper_attention(query, key, value, 1.0, True)
    changed = reference_piper_attention(query, changed_key, value, 1.0, True)

    torch.testing.assert_close(
        original[:, :boundary],
        changed[:, :boundary],
        atol=0.0,
        rtol=0.0,
    )


@pytest.mark.parametrize("outer_bias", [0.0, 1.0e9])
def test_reference_preserves_maximum_across_negligible_large_bias_chunk(
    outer_bias: float,
) -> None:
    query = torch.zeros(1, 1, 1, 64, dtype=torch.bfloat16)
    query[:, :, :, 0] = 1.0
    key = torch.zeros(1, 3072, 1, 64, dtype=torch.bfloat16)
    key[:, :1024, :, 0] = outer_bias
    key[:, 1024:2048, :, 0] = -(2.0**30)
    key[:, 2048:, :, 0] = outer_bias
    value = torch.zeros(1, 3072, 1, 64, dtype=torch.bfloat16)
    value[:, 2048:, :, :] = 1.0

    actual = reference_piper_attention(query, key, value, 1.0, False)

    assert torch.isfinite(actual).all()
    torch.testing.assert_close(
        actual[0, 0, 0, 0],
        torch.tensor(0.5, dtype=actual.dtype),
        atol=0.01,
        rtol=0.01,
    )
