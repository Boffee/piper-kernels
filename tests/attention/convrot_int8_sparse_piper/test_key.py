"""Tests for fused ConvRot INT8 sparse-Piper key preparation."""

from __future__ import annotations

from dataclasses import dataclass

import pytest
import torch
from _accelerators import convrot_int8_sparse_projection_available as projection_available

from piper_kernels.attention._kernels.sparse_piper.layout import padded_sequence_length
from piper_kernels.attention._projected.convrot.int8_sparse_piper import ops as key_fusion
from piper_kernels.attention._projected.convrot.int8_sparse_piper.reference import (
    reconstruct_key_center,
    reference_project_key,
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
    batch: int = 1,
    sequence_length: int = 64,
    input_features: int = 272,
    heads: int = 2,
    head_dim: int = 128,
) -> _Operands:
    torch.manual_seed(197)
    input_qdata = torch.randint(
        -127,
        128,
        (batch, sequence_length, input_features),
        device="cuda",
        dtype=torch.int8,
    )
    input_scale = (
        torch.rand(
            (batch, sequence_length),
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
def test_fused_key_projection_matches_the_tile_centered_contract(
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
        "norm_epsilon": 1e-5,
    }

    (
        actual_key,
        actual_scale,
        actual_center,
        actual_center_scale,
        actual_max,
        actual_min,
    ) = key_fusion.project_key_op(
        *operands.as_tuple()[:4],
        operands.norm_weight if affine else None,
        *operands.as_tuple()[5:],
        options["norm_epsilon"],
        _MINMAX_ROUTING,
        head_dim=head_dim,
        bias=bias,
    )
    (
        expected_key,
        expected_key_scale,
        expected_key_center,
        expected_key_center_scale,
        expected_key_max,
        expected_key_min,
    ) = reference_project_key(
        *operands.as_tuple(),
        head_dim=head_dim,
        routing_mode=_MINMAX_ROUTING,
        bias=bias,
        **options,
    )
    storage_length = padded_sequence_length(sequence_length)
    storage_tiles = storage_length // 64

    assert actual_key.shape == (1, 2, storage_length, head_dim)
    assert actual_key.dtype is torch.int8
    assert actual_scale.shape == (1, 2, storage_tiles)
    assert actual_scale.dtype is torch.float32
    assert actual_center.shape == (1, 2, storage_tiles, 2, head_dim)
    assert actual_center.dtype is torch.int8
    assert actual_center_scale.shape == (1, 2, storage_tiles, 2)
    assert actual_center_scale.dtype is torch.float32
    assert actual_max.shape == (1, 2, storage_tiles, head_dim)
    assert actual_min.shape == actual_max.shape
    expected_scale = expected_key_scale.repeat_interleave(64, dim=2)[..., None]
    non_trivial = expected_scale > 1e-6
    code_diff = (actual_key.to(torch.int16) - expected_key).abs()
    assert int(code_diff.masked_fill(~non_trivial, 0).max()) <= 1
    dequant_actual = actual_key.float() * actual_scale.repeat_interleave(64, dim=2)[..., None]
    dequant_expected = expected_key.float() * expected_scale
    assert torch.all(
        (dequant_actual - dequant_expected).abs() <= torch.clamp(expected_scale * 1.05, min=1e-5)
    )
    torch.testing.assert_close(actual_scale, expected_key_scale, atol=1e-6, rtol=1e-4)
    torch.testing.assert_close(
        reconstruct_key_center(actual_center, actual_center_scale),
        reconstruct_key_center(expected_key_center, expected_key_center_scale),
        atol=1e-4,
        rtol=2e-4,
    )
    torch.testing.assert_close(actual_max, expected_key_max, atol=0.125, rtol=0.01)
    torch.testing.assert_close(actual_min, expected_key_min, atol=0.125, rtol=0.01)


@pytest.mark.gpu
@pytest.mark.skipif(not projection_available(), reason="requires fused sparse projection support")
@pytest.mark.parametrize("sequence_length", [64, 65])
def test_mean_pool_key_projection_emits_exact_valid_prefix_means(
    sequence_length: int,
) -> None:
    operands = _random_operands(sequence_length=sequence_length)

    actual_key, actual_scale, actual_center, actual_center_scale, actual_mean, actual_aux = (
        key_fusion.project_key_op(
            *operands.as_tuple(),
            1e-5,
            _MEAN_ROUTING,
        )
    )
    expected = reference_project_key(
        *operands.as_tuple(),
        head_dim=128,
        norm_epsilon=1e-5,
        routing_mode=_MEAN_ROUTING,
    )[4]

    assert actual_key.dtype is torch.int8
    assert actual_scale.dtype is torch.float32
    assert actual_center.dtype is torch.int8
    assert actual_center_scale.dtype is torch.float32
    assert actual_aux.numel() == 0
    torch.testing.assert_close(actual_mean, expected, atol=0.015625, rtol=0.01)


@pytest.mark.gpu
@pytest.mark.skipif(not projection_available(), reason="requires fused sparse projection support")
def test_fused_key_projection_supports_k64_tail_batches_and_odd_heads() -> None:
    # S192 is K64-aligned but leaves a half-M128 tail whose nonexistent rows
    # must not read beyond the physical RoPE buffers.
    operands = _random_operands(
        batch=2,
        sequence_length=192,
        input_features=256,
        heads=3,
    )

    key, key_scale, key_center, key_center_scale, key_max, key_min = key_fusion.project_key_op(
        *operands.as_tuple(),
        1e-5,
        _MINMAX_ROUTING,
    )

    assert key.shape == (2, 3, 192, 128)
    assert key_scale.shape == (2, 3, 3)
    assert key_center.shape == (2, 3, 3, 2, 128)
    assert key_center_scale.shape == (2, 3, 3, 2)
    assert key_max.shape == (2, 3, 3, 128)
    assert key_min.shape == key_max.shape


@pytest.mark.gpu
@pytest.mark.skipif(not projection_available(), reason="requires fused sparse projection support")
@pytest.mark.parametrize("routing_mode", [_MEAN_ROUTING, _MINMAX_ROUTING])
@pytest.mark.parametrize("input_features", [256, 272])
def test_fused_key_projection_ignores_internal_padding(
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
    arguments = (*operands.as_tuple()[2:], 1e-5, routing_mode, block_lengths)

    expected = key_fusion.project_key_op(
        operands.input_qdata,
        operands.input_scale,
        *arguments,
    )
    actual = key_fusion.project_key_op(
        corrupted_qdata,
        corrupted_scale,
        *arguments,
    )

    assert all(torch.equal(left, right) for left, right in zip(actual, expected, strict=True))
    ref_key, ref_scale, *_ = reference_project_key(
        *operands.as_tuple(),
        head_dim=128,
        norm_epsilon=1e-5,
        routing_mode=routing_mode,
        block_lengths=block_lengths,
    )
    non_trivial = (ref_scale > 1e-6).repeat_interleave(64, dim=2)[..., None]
    assert int((actual[0].short() - ref_key.short()).abs().masked_fill(~non_trivial, 0).max()) <= 1
    torch.testing.assert_close(actual[1], ref_scale, atol=1e-6, rtol=3e-4)


@pytest.mark.gpu
@pytest.mark.skipif(not projection_available(), reason="requires fused sparse projection support")
@pytest.mark.parametrize("routing_mode", [_MEAN_ROUTING, _MINMAX_ROUTING])
@pytest.mark.parametrize("sequence_length", [65, 193])
def test_constant_transformed_keys_are_centered_to_fp32_roundoff(routing_mode, sequence_length):
    operands = _random_operands(sequence_length=sequence_length)
    operands.input_qdata[:, 1:] = operands.input_qdata[:, :1].clone()
    operands.input_scale[:, 1:] = operands.input_scale[:, :1].clone()
    operands.cos.fill_(1)
    operands.sin.zero_()
    key, scale, _center, _center_scale, summary, _ = key_fusion.project_key_op(
        *operands.as_tuple(), 1e-5, routing_mode
    )
    # Reconstructing the tile center across Hadamard stages can leave FP32 roundoff.
    # With epsilon-sized scales even that can produce nonzero codes.
    decoded = key.float() * scale.repeat_interleave(64, dim=2)[..., None]
    error_bound = 4 * torch.finfo(torch.float32).eps * key.shape[-1] ** 0.5 * summary.abs().max()
    assert decoded.abs().max() <= error_bound
    assert (scale > 0).all()
    # Centering K must not center or round the values used to choose sparse routes.
    assert torch.count_nonzero(summary) > 0


@pytest.mark.gpu
@pytest.mark.skipif(not projection_available(), reason="requires fused sparse projection support")
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("sequence_length", [65, 192, 1025])
def test_sparse_keys_are_token_shard_invariant_and_cuda_graph_compatible(head_dim, sequence_length):
    if not projection_available(head_dim):
        pytest.skip("requires sparse fused projections at this width")
    operands = _random_operands(
        batch=2, sequence_length=sequence_length, heads=3, head_dim=head_dim
    )
    bias = torch.randn(3 * head_dim, device="cuda")
    arguments = operands.as_tuple()
    sparse = key_fusion.project_key_op(
        *arguments, 1e-5, _MINMAX_ROUTING, bias=bias, head_dim=head_dim
    )
    # Leading K64-aligned token shards must produce identical outputs without global reductions.
    prefix_rows = (sequence_length // 64) * 64
    prefix_operands = (
        operands.input_qdata[:, :prefix_rows].contiguous(),
        operands.input_scale[:, :prefix_rows].contiguous(),
        operands.weight_qdata,
        operands.weight_scale,
        operands.norm_weight,
        operands.cos[:prefix_rows].contiguous(),
        operands.sin[:prefix_rows].contiguous(),
    )
    sharded = key_fusion.project_key_op(
        *prefix_operands, 1e-5, _MINMAX_ROUTING, bias=bias, head_dim=head_dim
    )
    prefix_tiles = prefix_rows // 64
    assert torch.equal(sharded[0], sparse[0][:, :, :prefix_rows])
    assert torch.equal(sharded[1], sparse[1][:, :, :prefix_tiles])
    assert torch.equal(sharded[2], sparse[2][:, :, :prefix_tiles])
    assert torch.equal(sharded[3], sparse[3][:, :, :prefix_tiles])
    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        replayed = key_fusion.project_key_op(
            *arguments, 1e-5, _MINMAX_ROUTING, bias=bias, head_dim=head_dim
        )
    graph.replay()
    for actual, expected in zip(replayed, sparse, strict=True):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.gpu
@pytest.mark.skipif(not projection_available(), reason="requires fused sparse projection support")
@pytest.mark.parametrize("with_bias", [False, True])
def test_key_projection_custom_op_passes_opcheck(with_bias: bool) -> None:
    operands = _random_operands()
    bias = torch.randn(256, device="cuda") if with_bias else None
    result = torch.library.opcheck(
        key_fusion.project_key_op,
        (*operands.as_tuple(), 1e-5, _MINMAX_ROUTING),
        kwargs={"bias": bias},
    )

    assert set(result.values()) == {"SUCCESS"}

    mean_result = torch.library.opcheck(
        key_fusion.project_key_op,
        (*operands.as_tuple(), 1e-5, _MEAN_ROUTING),
        kwargs={"bias": bias},
    )
    assert set(mean_result.values()) == {"SUCCESS"}


@pytest.mark.gpu
@pytest.mark.skipif(not projection_available(), reason="requires fused sparse projection support")
def test_key_projection_runs_under_fullgraph_compile() -> None:
    operands = _random_operands()

    def prepare(*args: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return key_fusion.project_key_op(*args, 1e-5, _MINMAX_ROUTING)

    expected = prepare(*operands.as_tuple())
    compiled = torch.compile(prepare, backend="eager", fullgraph=True)
    actual = compiled(*operands.as_tuple())

    assert all(torch.equal(a, b) for a, b in zip(actual, expected, strict=True))


def test_key_projection_fake_kernels_propagate_shapes() -> None:
    key, key_scale, key_center, key_center_scale, key_max, key_min = key_fusion.project_key_op(
        torch.empty((2, 128, 272), device="meta", dtype=torch.int8),
        torch.empty((2, 128), device="meta", dtype=torch.float32),
        torch.empty((3 * 128, 272), device="meta", dtype=torch.int8),
        torch.empty((3 * 128, 1), device="meta", dtype=torch.float32),
        torch.empty((128,), device="meta", dtype=torch.bfloat16),
        torch.empty((128, 96), device="meta", dtype=torch.float32),
        torch.empty((128, 96), device="meta", dtype=torch.float32),
        1e-5,
        _MINMAX_ROUTING,
    )

    assert key.shape == (2, 3, 128, 128)
    assert key_scale.shape == (2, 3, 2)
    assert key_center.shape == (2, 3, 2, 2, 128)
    assert key_center_scale.shape == (2, 3, 2, 2)
    assert key_max.shape == (2, 3, 2, 128)
    assert key_min.shape == (2, 3, 2, 128)
    assert key.dtype is torch.int8
    assert key_scale.shape == (2, 3, 2)
    assert key_scale.dtype is torch.float32
    assert key_max.shape == (2, 3, 2, 128)
    assert key_max.dtype is torch.float32
    assert key_min.shape == key_max.shape
