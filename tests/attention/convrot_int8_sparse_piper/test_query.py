"""Tests for fused ConvRot INT8 sparse-Piper query preparation."""

from __future__ import annotations

from dataclasses import dataclass

import pytest
import torch
from _accelerators import convrot_int8_sparse_projection_available as projection_available

from piper_kernels.attention._kernels.sparse_piper.layout import padded_sequence_length
from piper_kernels.attention._projected.convrot.int8_sparse_piper import dispatch as query_fusion
from piper_kernels.attention._projected.convrot.int8_sparse_piper.reference import (
    reference_project_query,
)

_MINMAX_ROUTING = 0
_MEAN_ROUTING = 1


@dataclass(frozen=True, slots=True)
class _Operands:
    input_qdata: torch.Tensor
    input_scale: torch.Tensor
    weight_qdata: torch.Tensor
    weight_scale: torch.Tensor
    norm_weight: torch.Tensor
    cos: torch.Tensor
    sin: torch.Tensor

    def as_tuple(self) -> tuple[torch.Tensor, ...]:
        return (
            self.input_qdata,
            self.input_scale,
            self.weight_qdata,
            self.weight_scale,
            self.norm_weight,
            self.cos,
            self.sin,
        )


def _random_operands(
    *,
    sequence_length: int = 64,
    input_features: int = 272,
    heads: int = 2,
    head_dim: int = 128,
) -> _Operands:
    torch.manual_seed(191)
    input_qdata = torch.randint(
        -127,
        128,
        (1, sequence_length, input_features),
        device="cuda",
        dtype=torch.int8,
    )
    input_scale = (
        torch.rand(
            (1, sequence_length),
            device="cuda",
            dtype=torch.float32,
        )
        .mul_(0.01)
        .add_(0.001)
    )
    weight_qdata = torch.randint(
        -127,
        128,
        (heads * head_dim, input_features),
        device="cuda",
        dtype=torch.int8,
    )
    weight_scale = (
        torch.rand(
            (heads * head_dim, 1),
            device="cuda",
            dtype=torch.float32,
        )
        .mul_(0.01)
        .add_(0.001)
    )
    norm_weight = torch.rand((head_dim,), device="cuda", dtype=torch.float32).add_(0.5).bfloat16()
    angles = torch.rand(
        (sequence_length, head_dim * 3 // 4),
        device="cuda",
        dtype=torch.float32,
    ).mul_(2 * torch.pi)
    return _Operands(
        input_qdata,
        input_scale,
        weight_qdata,
        weight_scale,
        norm_weight,
        angles.cos().contiguous(),
        angles.sin().contiguous(),
    )


@pytest.mark.gpu
@pytest.mark.skipif(not projection_available(), reason="requires fused sparse projection support")
@pytest.mark.parametrize("sequence_length", [64, 65])
@pytest.mark.parametrize(
    "head_dim",
    [
        pytest.param(
            64,
            marks=pytest.mark.skipif(
                not projection_available(64), reason="requires D64 fused sparse projection support"
            ),
        ),
        128,
    ],
)
@pytest.mark.parametrize("affine", [True, False])
@pytest.mark.parametrize("bias_dtype", [None, torch.float16, torch.bfloat16, torch.float32])
# NVIDIA projects 256 input features with Gluon and 272 with the shared Triton launchers.
@pytest.mark.parametrize("input_features", [256, 272])
def test_fused_query_projection_matches_the_fp32_composed_contract(
    input_features: int,
    bias_dtype: torch.dtype | None,
    affine: bool,
    sequence_length: int,
    head_dim: int,
) -> None:
    operands = _random_operands(
        sequence_length=sequence_length, input_features=input_features, head_dim=head_dim
    )
    bias = (
        torch.randn(2 * head_dim, device="cuda", dtype=bias_dtype)
        if bias_dtype is not None
        else None
    )
    if not affine:
        operands.norm_weight.fill_(1)
    options = {
        "norm_epsilon": 1e-6,
        "softmax_scale": head_dim**-0.5,
    }

    actual_query, actual_scale, actual_summary = query_fusion.launch_query_projection_range(
        *operands.as_tuple()[:4],
        operands.norm_weight if affine else None,
        *operands.as_tuple()[5:],
        options["norm_epsilon"],
        options["softmax_scale"],
        _MINMAX_ROUTING,
        head_dim=head_dim,
        bias=bias,
    )
    expected_query, expected_scale, expected_summary = reference_project_query(
        *operands.as_tuple(),
        head_dim=head_dim,
        routing_mode=_MINMAX_ROUTING,
        bias=bias,
        **options,
    )
    storage_length = padded_sequence_length(sequence_length)

    assert actual_query.shape == (1, 2, storage_length, head_dim)
    assert actual_query.dtype is torch.int8
    assert actual_scale.shape == (1, 2, storage_length // 32)
    assert actual_scale.dtype is torch.float32
    assert actual_summary.shape == (1, 2, storage_length // 64, head_dim)
    assert actual_summary.dtype is torch.float32
    assert int((actual_query.to(torch.int16) - expected_query).abs().max()) <= 1
    torch.testing.assert_close(
        actual_scale,
        expected_scale,
        atol=1e-5,
        rtol=2e-3,
    )
    torch.testing.assert_close(
        actual_summary,
        expected_summary,
        atol=0.125,
        rtol=0.01,
    )


@pytest.mark.gpu
@pytest.mark.skipif(not projection_available(), reason="requires fused sparse projection support")
@pytest.mark.parametrize("sequence_length", [64, 65])
def test_mean_pool_query_projection_emits_exact_valid_prefix_means(
    sequence_length: int,
) -> None:
    operands = _random_operands(sequence_length=sequence_length)

    actual_query, actual_scale, actual_mean = query_fusion.launch_query_projection_range(
        *operands.as_tuple(),
        1e-6,
        128**-0.5,
        _MEAN_ROUTING,
    )
    _, _, expected = reference_project_query(
        *operands.as_tuple(),
        head_dim=128,
        norm_epsilon=1e-6,
        softmax_scale=128**-0.5,
        routing_mode=_MEAN_ROUTING,
    )

    assert actual_query.dtype is torch.int8
    assert actual_scale.dtype is torch.float32
    torch.testing.assert_close(actual_mean, expected, atol=0.015625, rtol=0.01)


@pytest.mark.gpu
@pytest.mark.skipif(not projection_available(), reason="requires fused sparse projection support")
def test_fused_query_projection_supports_multiple_q64_blocks() -> None:
    operands = _random_operands(sequence_length=128, input_features=256, heads=3)

    query, query_scale, query_summary = query_fusion.launch_query_projection_range(
        *operands.as_tuple(),
        1e-6,
        128**-0.5,
        _MINMAX_ROUTING,
    )

    assert query.shape == (1, 3, 128, 128)
    assert query_scale.shape == (1, 3, 4)
    assert query_summary.shape == (1, 3, 2, 128)


@pytest.mark.gpu
@pytest.mark.skipif(not projection_available(), reason="requires fused sparse projection support")
@pytest.mark.parametrize("routing_mode", [_MEAN_ROUTING, _MINMAX_ROUTING])
def test_query_projection_range_uses_local_storage_and_global_rope_positions(
    routing_mode: int,
) -> None:
    operands = _random_operands(sequence_length=193)
    start, rows = 64, 65
    actual = query_fusion.launch_query_projection_range(
        *operands.as_tuple(),
        1e-6,
        128**-0.5,
        routing_mode,
        chunk_start=start,
        chunk_rows=rows,
    )
    expected = query_fusion.launch_query_projection_range(
        operands.input_qdata[:, start : start + rows],
        operands.input_scale[:, start : start + rows],
        operands.weight_qdata,
        operands.weight_scale,
        operands.norm_weight,
        operands.cos[start : start + rows],
        operands.sin[start : start + rows],
        1e-6,
        128**-0.5,
        routing_mode,
    )

    assert all(torch.equal(left, right) for left, right in zip(actual, expected, strict=True))


@pytest.mark.gpu
@pytest.mark.skipif(not projection_available(), reason="requires fused sparse projection support")
@pytest.mark.parametrize("routing_mode", [_MEAN_ROUTING, _MINMAX_ROUTING])
@pytest.mark.parametrize("input_features", [256, 272])
def test_fused_query_projection_ignores_internal_padding(
    routing_mode: int, input_features: int
) -> None:
    operands = _random_operands(sequence_length=192, input_features=input_features)
    block_lengths = torch.tensor([64, 17, 51], device="cuda", dtype=torch.int32)
    valid_rows = torch.arange(192, device="cuda") % 64
    valid_rows = valid_rows < block_lengths.repeat_interleave(64)
    corrupted_qdata = operands.input_qdata.clone()
    corrupted_scale = operands.input_scale.clone()
    corrupted_qdata[:, ~valid_rows] = 127
    corrupted_scale[:, ~valid_rows] = 100
    arguments = (*operands.as_tuple()[2:], 1e-6, 128**-0.5, routing_mode, block_lengths)

    expected = query_fusion.launch_query_projection_range(
        operands.input_qdata,
        operands.input_scale,
        *arguments,
    )
    actual = query_fusion.launch_query_projection_range(
        corrupted_qdata,
        corrupted_scale,
        *arguments,
    )

    assert all(torch.equal(left, right) for left, right in zip(actual, expected, strict=True))


@pytest.mark.gpu
@pytest.mark.skipif(not projection_available(), reason="requires fused sparse projection support")
@pytest.mark.parametrize("routing_mode", [_MEAN_ROUTING, _MINMAX_ROUTING])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("rows", [31, 32, 33, 64, 77, 128])
@pytest.mark.parametrize("lengths", [(64, 64, 64), (64, 17, 51)])
def test_query_window_intersects_block_lengths(routing_mode, head_dim, rows, lengths):
    operands = _random_operands(sequence_length=192, head_dim=head_dim)
    block_lengths = torch.tensor(lengths, device="cuda", dtype=torch.int32)
    start = 64
    actual = query_fusion.launch_query_projection_range(
        *operands.as_tuple(),
        1e-6,
        head_dim**-0.5,
        routing_mode,
        block_lengths,
        chunk_start=start,
        chunk_rows=rows,
    )
    # An aligned window with the final valid prefix shortened represents the same queries.
    effective_lengths = list(lengths)
    if rows % 64:
        final_block = (start + rows) // 64
        effective_lengths[final_block] = min(effective_lengths[final_block], rows % 64)
    expected = query_fusion.launch_query_projection_range(
        *operands.as_tuple(),
        1e-6,
        head_dim**-0.5,
        routing_mode,
        torch.tensor(effective_lengths, device="cuda", dtype=torch.int32),
        chunk_start=start,
        chunk_rows=padded_sequence_length(rows),
    )
    for left, right in zip(actual, expected, strict=True):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    assert torch.count_nonzero(actual[0][:, :, rows:]) == 0
    assert torch.count_nonzero(actual[1][:, :, (rows + 31) // 32 :]) == 0
