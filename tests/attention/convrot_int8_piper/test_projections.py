"""Tests for fused ConvRot INT8 sparse-Piper query, key, and value projections."""

from __future__ import annotations

from dataclasses import dataclass

import pytest
import torch
from _accelerators import ensure_convrot_int8_linear_ops
from _accelerators import sparse_piper_native_available as projection_available

from piper_kernels.attention._projected.convrot.int8_piper import (
    contracts as projection_contracts,
)
from piper_kernels.attention._projected.convrot.int8_piper import (
    dispatch as projection_dispatch,
)
from piper_kernels.attention._projected.convrot.int8_piper import (
    ops as projection_ops,
)
from piper_kernels.attention._projected.convrot.int8_piper.reference import (
    pack_value_storage,
    reconstruct_key_center,
    reference_project_key,
    reference_project_query,
    reference_project_value,
)

_MINMAX_ROUTING = 0
_MEAN_ROUTING = 1


def _padded_sequence_length(rows: int) -> int:
    return ((rows + 63) // 64) * 64


@dataclass(frozen=True, slots=True)
class _ValueOperands:
    input_qdata: torch.Tensor
    input_scale: torch.Tensor
    weight_qdata: torch.Tensor
    weight_scale: torch.Tensor

    def as_tuple(self) -> tuple[torch.Tensor, ...]:
        return self.input_qdata, self.input_scale, self.weight_qdata, self.weight_scale


@dataclass(frozen=True, slots=True)
class _QKOperands(_ValueOperands):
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


def _random_value_operands(
    *,
    batch: int = 1,
    sequence_length: int = 64,
    input_features: int = 272,
    heads: int = 2,
    head_dim: int = 128,
    seed: int = 193,
) -> _ValueOperands:
    torch.manual_seed(seed)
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
    return _ValueOperands(input_qdata, input_scale, weight_qdata, weight_scale)


def _random_qk_operands(
    *,
    batch: int = 1,
    sequence_length: int = 64,
    input_features: int = 272,
    heads: int = 2,
    head_dim: int = 128,
    seed: int = 191,
) -> _QKOperands:
    base = _random_value_operands(
        batch=batch,
        sequence_length=sequence_length,
        input_features=input_features,
        heads=heads,
        head_dim=head_dim,
        seed=seed,
    )
    norm_weight = torch.rand((head_dim,), device="cuda", dtype=torch.float32).add_(0.5).bfloat16()
    angles = torch.rand(
        (sequence_length, head_dim * 3 // 4),
        device="cuda",
        dtype=torch.float32,
    ).mul_(2 * torch.pi)
    return _QKOperands(
        base.input_qdata,
        base.input_scale,
        base.weight_qdata,
        base.weight_scale,
        norm_weight,
        angles.cos().contiguous(),
        angles.sin().contiguous(),
    )


_D64_MARK = pytest.mark.skipif(
    not projection_available(64), reason="requires D64 fused sparse projection support"
)


@pytest.mark.gpu
@pytest.mark.skipif(not projection_available(), reason="requires fused sparse projection support")
# NVIDIA projects 256 input features with Gluon and 272 with the shared Triton launchers.
@pytest.mark.parametrize(
    ("sequence_length", "head_dim", "affine", "bias_dtype", "input_features"),
    [
        pytest.param(64, 64, True, None, 256, marks=_D64_MARK),
        pytest.param(65, 64, False, torch.bfloat16, 256, marks=_D64_MARK),
        pytest.param(64, 64, True, torch.float16, 272, marks=_D64_MARK),
        pytest.param(65, 64, False, torch.float32, 272, marks=_D64_MARK),
        (64, 128, True, None, 256),
        (65, 128, True, torch.bfloat16, 256),
        (64, 128, False, torch.float16, 256),
        (65, 128, False, torch.float32, 256),
        (64, 128, False, None, 272),
        (65, 128, True, torch.float32, 272),
        (64, 128, True, torch.float16, 272),
        (65, 128, False, torch.bfloat16, 272),
    ],
)
def test_fused_query_projection_matches_the_fp32_composed_contract(
    input_features: int,
    bias_dtype: torch.dtype | None,
    affine: bool,
    sequence_length: int,
    head_dim: int,
) -> None:
    operands = _random_qk_operands(
        sequence_length=sequence_length,
        input_features=input_features,
        head_dim=head_dim,
        seed=191,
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

    actual_query, actual_scale, actual_summary = projection_dispatch.launch_query_projection_range(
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
    storage_length = _padded_sequence_length(sequence_length)

    assert actual_query.shape == (1, 2, storage_length, head_dim)
    assert actual_query.dtype is torch.int8
    assert actual_scale.shape == (1, 2, storage_length)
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
    operands = _random_qk_operands(sequence_length=sequence_length, seed=191)

    actual_query, actual_scale, actual_mean = projection_dispatch.launch_query_projection_range(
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
    operands = _random_qk_operands(sequence_length=128, input_features=256, heads=3, seed=191)

    query, query_scale, query_summary = projection_dispatch.launch_query_projection_range(
        *operands.as_tuple(),
        1e-6,
        128**-0.5,
        _MINMAX_ROUTING,
    )

    assert query.shape == (1, 3, 128, 128)
    assert query_scale.shape == (1, 3, 128)
    assert query_summary.shape == (1, 3, 2, 128)


@pytest.mark.gpu
@pytest.mark.skipif(not projection_available(), reason="requires fused sparse projection support")
@pytest.mark.parametrize("routing_mode", [_MEAN_ROUTING, _MINMAX_ROUTING])
def test_query_projection_range_uses_local_storage_and_global_rope_positions(
    routing_mode: int,
) -> None:
    operands = _random_qk_operands(sequence_length=193, seed=191)
    start, rows = 64, 65
    actual = projection_dispatch.launch_query_projection_range(
        *operands.as_tuple(),
        1e-6,
        128**-0.5,
        routing_mode,
        chunk_start=start,
        chunk_rows=rows,
    )
    expected = projection_dispatch.launch_query_projection_range(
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
    operands = _random_qk_operands(sequence_length=192, input_features=input_features, seed=191)
    block_lengths = torch.tensor([64, 17, 51], device="cuda", dtype=torch.int32)
    valid_rows = torch.arange(192, device="cuda") % 64
    valid_rows = valid_rows < block_lengths.repeat_interleave(64)
    corrupted_qdata = operands.input_qdata.clone()
    corrupted_scale = operands.input_scale.clone()
    corrupted_qdata[:, ~valid_rows] = 127
    corrupted_scale[:, ~valid_rows] = 100
    arguments = (*operands.as_tuple()[2:], 1e-6, 128**-0.5, routing_mode, block_lengths)

    expected = projection_dispatch.launch_query_projection_range(
        operands.input_qdata,
        operands.input_scale,
        *arguments,
    )
    actual = projection_dispatch.launch_query_projection_range(
        corrupted_qdata,
        corrupted_scale,
        *arguments,
    )

    assert all(torch.equal(left, right) for left, right in zip(actual, expected, strict=True))


@pytest.mark.gpu
@pytest.mark.skipif(not projection_available(), reason="requires fused sparse projection support")
@pytest.mark.parametrize(
    ("routing_mode", "head_dim", "rows", "lengths"),
    [
        (_MINMAX_ROUTING, 64, 31, (64, 17, 51)),
        (_MINMAX_ROUTING, 64, 64, (64, 64, 64)),
        (_MEAN_ROUTING, 64, 77, (64, 17, 51)),
        (_MINMAX_ROUTING, 128, 32, (64, 17, 51)),
        (_MINMAX_ROUTING, 128, 33, (64, 64, 64)),
        (_MINMAX_ROUTING, 128, 77, (64, 17, 51)),
        (_MEAN_ROUTING, 128, 31, (64, 64, 64)),
        (_MEAN_ROUTING, 128, 64, (64, 17, 51)),
        (_MEAN_ROUTING, 128, 128, (64, 17, 51)),
    ],
)
def test_query_window_intersects_block_lengths(routing_mode, head_dim, rows, lengths):
    operands = _random_qk_operands(sequence_length=192, head_dim=head_dim, seed=191)
    block_lengths = torch.tensor(lengths, device="cuda", dtype=torch.int32)
    start = 64
    actual = projection_dispatch.launch_query_projection_range(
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
    expected = projection_dispatch.launch_query_projection_range(
        *operands.as_tuple(),
        1e-6,
        head_dim**-0.5,
        routing_mode,
        torch.tensor(effective_lengths, device="cuda", dtype=torch.int32),
        chunk_start=start,
        chunk_rows=_padded_sequence_length(rows),
    )
    for left, right in zip(actual, expected, strict=True):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    assert torch.count_nonzero(actual[0][:, :, rows:]) == 0
    assert torch.count_nonzero(actual[1][:, :, rows:]) == 0


@pytest.mark.gpu
@pytest.mark.skipif(not projection_available(), reason="requires fused sparse projection support")
# NVIDIA projects 256 input features with Gluon and 272 with the shared Triton launchers.
@pytest.mark.parametrize(
    ("sequence_length", "head_dim", "affine", "bias_dtype", "input_features"),
    [
        pytest.param(64, 64, True, None, 256, marks=_D64_MARK),
        pytest.param(65, 64, False, torch.bfloat16, 256, marks=_D64_MARK),
        pytest.param(64, 64, True, torch.float16, 272, marks=_D64_MARK),
        pytest.param(65, 64, False, torch.float32, 272, marks=_D64_MARK),
        (64, 128, True, None, 256),
        (65, 128, True, torch.bfloat16, 256),
        (64, 128, False, torch.float16, 256),
        (65, 128, False, torch.float32, 256),
        (64, 128, False, None, 272),
        (65, 128, True, torch.float32, 272),
        (64, 128, True, torch.float16, 272),
        (65, 128, False, torch.bfloat16, 272),
    ],
)
def test_fused_key_projection_matches_the_tile_centered_contract(
    input_features: int,
    bias_dtype: torch.dtype | None,
    affine: bool,
    sequence_length: int,
    head_dim: int,
) -> None:
    operands = _random_qk_operands(
        sequence_length=sequence_length,
        input_features=input_features,
        head_dim=head_dim,
        seed=197,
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
    ) = projection_ops.project_key_op(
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
    storage_length = _padded_sequence_length(sequence_length)
    storage_tiles = storage_length // 64

    assert actual_key.shape == (1, 2, storage_length, head_dim)
    assert actual_key.dtype is torch.int8
    assert actual_scale.shape == (1, 2, storage_length)
    assert actual_scale.dtype is torch.float32
    assert actual_center.shape == (1, 2, storage_tiles, 2, head_dim)
    assert actual_center.dtype is torch.int8
    assert actual_center_scale.shape == (1, 2, storage_tiles, 2)
    assert actual_center_scale.dtype is torch.float32
    assert actual_max.shape == (1, 2, storage_tiles, head_dim)
    assert actual_min.shape == actual_max.shape
    expected_scale = expected_key_scale[..., None]
    non_trivial = expected_scale > 1e-6
    code_diff = (actual_key.to(torch.int16) - expected_key).abs()
    assert int(code_diff.masked_fill(~non_trivial, 0).max()) <= 1
    dequant_actual = actual_key.float() * actual_scale[..., None]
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
    operands = _random_qk_operands(sequence_length=sequence_length, seed=197)

    actual_key, actual_scale, actual_center, actual_center_scale, actual_mean, actual_aux = (
        projection_ops.project_key_op(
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
    operands = _random_qk_operands(
        batch=2,
        sequence_length=192,
        input_features=256,
        heads=3,
        seed=197,
    )

    key, key_scale, key_center, key_center_scale, key_max, key_min = projection_ops.project_key_op(
        *operands.as_tuple(),
        1e-5,
        _MINMAX_ROUTING,
    )

    assert key.shape == (2, 3, 192, 128)
    assert key_scale.shape == (2, 3, 192)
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
    operands = _random_qk_operands(sequence_length=192, input_features=input_features, seed=197)
    block_lengths = torch.tensor([64, 17, 51], device="cuda", dtype=torch.int32)
    valid_rows = torch.arange(192, device="cuda") % 64
    valid_rows = valid_rows < block_lengths.repeat_interleave(64)
    corrupted_qdata = operands.input_qdata.clone()
    corrupted_scale = operands.input_scale.clone()
    corrupted_qdata[:, ~valid_rows] = 127
    corrupted_scale[:, ~valid_rows] = 100
    arguments = (*operands.as_tuple()[2:], 1e-5, routing_mode, block_lengths)

    expected = projection_ops.project_key_op(
        operands.input_qdata,
        operands.input_scale,
        *arguments,
    )
    actual = projection_ops.project_key_op(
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
    non_trivial = (ref_scale > 1e-6)[..., None]
    assert int((actual[0].short() - ref_key.short()).abs().masked_fill(~non_trivial, 0).max()) <= 1
    torch.testing.assert_close(actual[1], ref_scale, atol=1e-6, rtol=3e-4)


@pytest.mark.gpu
@pytest.mark.skipif(not projection_available(), reason="requires fused sparse projection support")
@pytest.mark.parametrize("routing_mode", [_MEAN_ROUTING, _MINMAX_ROUTING])
@pytest.mark.parametrize("sequence_length", [65, 193])
def test_constant_transformed_keys_are_centered_to_fp32_roundoff(routing_mode, sequence_length):
    operands = _random_qk_operands(sequence_length=sequence_length, seed=197)
    operands.input_qdata[:, 1:] = operands.input_qdata[:, :1].clone()
    operands.input_scale[:, 1:] = operands.input_scale[:, :1].clone()
    operands.cos.fill_(1)
    operands.sin.zero_()
    key, scale, _center, _center_scale, summary, _ = projection_ops.project_key_op(
        *operands.as_tuple(), 1e-5, routing_mode
    )
    # Reconstructing the tile center across Hadamard stages can leave FP32 roundoff.
    # With epsilon-sized scales even that can produce nonzero codes.
    decoded = key.float() * scale[..., None]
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
    operands = _random_qk_operands(
        batch=2, sequence_length=sequence_length, heads=3, head_dim=head_dim, seed=197
    )
    bias = torch.randn(3 * head_dim, device="cuda")
    arguments = operands.as_tuple()
    sparse = projection_ops.project_key_op(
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
    sharded = projection_ops.project_key_op(
        *prefix_operands, 1e-5, _MINMAX_ROUTING, bias=bias, head_dim=head_dim
    )
    prefix_tiles = prefix_rows // 64
    assert torch.equal(sharded[0], sparse[0][:, :, :prefix_rows])
    assert torch.equal(sharded[1], sparse[1][:, :, :prefix_rows])
    assert torch.equal(sharded[2], sparse[2][:, :, :prefix_tiles])
    assert torch.equal(sharded[3], sparse[3][:, :, :prefix_tiles])
    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        replayed = projection_ops.project_key_op(
            *arguments, 1e-5, _MINMAX_ROUTING, bias=bias, head_dim=head_dim
        )
    graph.replay()
    for actual, expected in zip(replayed, sparse, strict=True):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.gpu
@pytest.mark.skipif(not projection_available(), reason="requires fused sparse projection support")
@pytest.mark.parametrize("with_bias", [False, True])
def test_key_projection_custom_op_passes_opcheck(with_bias: bool) -> None:
    operands = _random_qk_operands(seed=197)
    bias = torch.randn(256, device="cuda") if with_bias else None
    result = torch.library.opcheck(
        projection_ops.project_key_op,
        (*operands.as_tuple(), 1e-5, _MINMAX_ROUTING),
        kwargs={"bias": bias},
    )

    assert set(result.values()) == {"SUCCESS"}

    mean_result = torch.library.opcheck(
        projection_ops.project_key_op,
        (*operands.as_tuple(), 1e-5, _MEAN_ROUTING),
        kwargs={"bias": bias},
    )
    assert set(mean_result.values()) == {"SUCCESS"}


@pytest.mark.gpu
@pytest.mark.skipif(not projection_available(), reason="requires fused sparse projection support")
def test_key_projection_runs_under_fullgraph_compile() -> None:
    operands = _random_qk_operands(seed=197)

    def prepare(*args: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return projection_ops.project_key_op(*args, 1e-5, _MINMAX_ROUTING)

    expected = prepare(*operands.as_tuple())
    compiled = torch.compile(prepare, backend="eager", fullgraph=True)
    actual = compiled(*operands.as_tuple())

    assert all(torch.equal(a, b) for a, b in zip(actual, expected, strict=True))


def test_key_projection_fake_kernels_propagate_shapes() -> None:
    key, key_scale, key_center, key_center_scale, key_max, key_min = projection_ops.project_key_op(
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
    assert key_scale.shape == (2, 3, 128)
    assert key_center.shape == (2, 3, 2, 2, 128)
    assert key_center_scale.shape == (2, 3, 2, 2)
    assert key_max.shape == (2, 3, 2, 128)
    assert key_min.shape == (2, 3, 2, 128)
    assert key.dtype is torch.int8
    assert key_scale.dtype is torch.float32
    assert key_max.dtype is torch.float32
    assert key_min.shape == key_max.shape


@pytest.mark.gpu
@pytest.mark.skipif(not projection_available(), reason="requires fused sparse projection support")
# NVIDIA projects 256 input features with Gluon and 272 with the shared Triton launchers.
@pytest.mark.parametrize(
    ("sequence_length", "head_dim", "bias_dtype", "input_features"),
    [
        pytest.param(64, 64, None, 256, marks=_D64_MARK),
        pytest.param(65, 64, torch.bfloat16, 256, marks=_D64_MARK),
        pytest.param(64, 64, torch.float16, 272, marks=_D64_MARK),
        pytest.param(65, 64, torch.float32, 272, marks=_D64_MARK),
        (64, 128, None, 256),
        (65, 128, torch.bfloat16, 256),
        (64, 128, torch.float16, 256),
        (65, 128, torch.float32, 256),
        (64, 128, None, 272),
        (65, 128, torch.float32, 272),
    ],
)
def test_fused_value_projection_matches_the_fp32_composed_contract(
    input_features: int,
    bias_dtype: torch.dtype | None,
    sequence_length: int,
    head_dim: int,
) -> None:
    operands = _random_value_operands(
        sequence_length=sequence_length,
        input_features=input_features,
        head_dim=head_dim,
        seed=193,
    )
    bias = (
        torch.randn(2 * head_dim, device="cuda", dtype=bias_dtype)
        if bias_dtype is not None
        else None
    )

    actual_value, actual_scale, actual_mean = projection_ops.project_value_op(
        *operands.as_tuple(),
        head_dim=head_dim,
        bias=bias,
    )
    expected_value, expected_scale_multiplier, expected_mean = reference_project_value(
        *operands.as_tuple(),
        head_dim=head_dim,
        packed_amd=torch.version.hip is not None,
        bias=bias,
    )
    storage_length = _padded_sequence_length(sequence_length)

    assert actual_value.shape == (1, 2, storage_length // 64, head_dim, 64)
    assert actual_value.dtype is torch.int8
    assert actual_scale.shape == (1, 2, storage_length)
    assert actual_scale.dtype is torch.float32
    assert actual_mean.shape == (1, 2, storage_length // 64, head_dim)
    assert actual_mean.dtype is torch.bfloat16
    assert int((actual_value.to(torch.int16) - expected_value).abs().max()) <= 1
    torch.testing.assert_close(
        actual_scale,
        expected_scale_multiplier,
        atol=2e-4,
        rtol=2e-5,
    )
    torch.testing.assert_close(actual_mean.float(), expected_mean.float(), atol=2e-4, rtol=1.6e-2)


@pytest.mark.gpu
@pytest.mark.skipif(not projection_available(), reason="requires fused sparse projection support")
@pytest.mark.parametrize("sequence_length", [64, 65, 192])
def test_fused_value_projection_emits_valid_prefix_tile_means(
    sequence_length: int,
) -> None:
    operands = _random_value_operands(sequence_length=sequence_length, seed=193)

    actual = projection_ops.project_value_op(*operands.as_tuple())
    expected_value, expected_scale_multiplier, expected_mean = reference_project_value(
        *operands.as_tuple(),
        head_dim=128,
        packed_amd=torch.version.hip is not None,
    )

    assert int((actual[0].to(torch.int16) - expected_value).abs().max()) <= 1
    torch.testing.assert_close(actual[1], expected_scale_multiplier, atol=2e-4, rtol=2e-5)
    assert actual[2].shape == expected_mean.shape
    torch.testing.assert_close(actual[2].float(), expected_mean.float(), atol=2e-4, rtol=1.6e-2)


@pytest.mark.gpu
@pytest.mark.skipif(not projection_available(), reason="requires fused sparse projection support")
@pytest.mark.parametrize("input_features", [256, 272])
def test_fused_value_tile_means_respect_internal_block_lengths(input_features: int) -> None:
    operands = _random_value_operands(sequence_length=128, input_features=input_features, seed=193)
    block_lengths = torch.tensor([64, 17], device="cuda", dtype=torch.int32)

    ensure_convrot_int8_linear_ops()
    actual = projection_ops.project_value_op(*operands.as_tuple(), block_lengths)
    projected = torch.ops.piper_kernels.convrot_int8_linear_prepared(
        *operands.as_tuple(),
        None,
        torch.float32,
    ).view(1, 128, 2, 128)
    expected = torch.stack(
        (projected[:, :64].mean(dim=1), projected[:, 64:81].mean(dim=1)),
        dim=2,
    )

    torch.testing.assert_close(actual[2].float(), expected, atol=2e-4, rtol=1.6e-2)
    valid = (torch.arange(128, device="cuda") % 64) < block_lengths.repeat_interleave(64)
    padding_codes = (~valid)[None, None, :, None].expand(1, 2, 128, 128).to(torch.int8)
    packed_padding = pack_value_storage(
        padding_codes, packed_amd=torch.version.hip is not None
    ).bool()
    assert not bool(actual[0][packed_padding].any())


@pytest.mark.gpu
@pytest.mark.skipif(not projection_available(), reason="requires fused sparse projection support")
def test_fused_value_projection_supports_full_blocks_batches_and_odd_heads() -> None:
    operands = _random_value_operands(
        batch=2,
        sequence_length=192,
        input_features=256,
        heads=3,
        seed=193,
    )
    value, value_scale_multiplier, value_mean = projection_ops.project_value_op(
        *operands.as_tuple()
    )

    assert value.shape == (2, 3, 3, 128, 64)
    assert value_scale_multiplier.shape == (2, 3, 192)
    assert value_mean.shape == (2, 3, 3, 128)
    assert value_mean.dtype is torch.bfloat16


@pytest.mark.gpu
@pytest.mark.skipif(not projection_available(), reason="requires fused sparse projection support")
def test_fused_value_mean_stays_below_the_tile_int8_error_floor() -> None:
    operands = _random_value_operands(sequence_length=192, input_features=256, heads=3, seed=193)
    ensure_convrot_int8_linear_ops()
    _value, value_scale_multiplier, value_mean = projection_ops.project_value_op(
        *operands.as_tuple()
    )
    materialized = torch.ops.piper_kernels.convrot_int8_linear_prepared(
        *operands.as_tuple(),
        None,
        torch.bfloat16,
    ).view(1, 192, 3, 128)
    exact_mean = materialized.float().unflatten(1, (3, 64)).mean(dim=2).permute(0, 2, 1, 3)
    tile_scale = value_scale_multiplier.unflatten(2, (3, 64)).amax(dim=-1) / 255.0

    assert bool(((value_mean.float() - exact_mean).abs() <= tile_scale[..., None] * 0.05).all())


@pytest.mark.gpu
@pytest.mark.skipif(not projection_available(), reason="requires fused sparse projection support")
@pytest.mark.parametrize("with_bias", [False, True])
def test_value_projection_custom_ops_pass_opcheck(with_bias: bool) -> None:
    operands = _random_value_operands(seed=193)
    bias = torch.randn(256, device="cuda") if with_bias else None

    value_result = torch.library.opcheck(
        projection_ops.project_value_op,
        operands.as_tuple(),
        kwargs={"bias": bias},
    )
    masked_value_result = torch.library.opcheck(
        projection_ops.project_value_op,
        (*operands.as_tuple(), torch.tensor([64], device="cuda", dtype=torch.int32)),
        kwargs={"bias": bias},
    )

    assert set(value_result.values()) == {"SUCCESS"}
    assert set(masked_value_result.values()) == {"SUCCESS"}


@pytest.mark.gpu
@pytest.mark.skipif(not projection_available(), reason="requires fused sparse projection support")
def test_value_projection_runs_under_fullgraph_compile() -> None:
    operands = _random_value_operands(seed=193)

    def prepare(*args: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return projection_ops.project_value_op(*args)

    expected = prepare(*operands.as_tuple())
    compiled = torch.compile(prepare, backend="eager", fullgraph=True)
    actual = compiled(*operands.as_tuple())

    assert all(torch.equal(a, b) for a, b in zip(actual, expected, strict=True))


@pytest.mark.parametrize("head_dim", [64, 128])
def test_value_projection_fake_kernels_propagate_shapes(head_dim) -> None:
    input_qdata = torch.empty((2, 128, 272), device="meta", dtype=torch.int8)
    input_scale = torch.empty((2, 128), device="meta", dtype=torch.float32)
    weight_qdata = torch.empty((3 * head_dim, 272), device="meta", dtype=torch.int8)
    weight_scale = torch.empty((3 * head_dim, 1), device="meta", dtype=torch.float32)

    value, value_scale_multiplier, value_mean = projection_ops.project_value_op(
        input_qdata,
        input_scale,
        weight_qdata,
        weight_scale,
        head_dim=head_dim,
    )

    assert value.shape == (2, 3, 2, head_dim, 64)
    assert value.dtype is torch.int8
    assert value_scale_multiplier.shape == (2, 3, 128)
    assert value_scale_multiplier.dtype is torch.float32
    assert value_mean.shape == (2, 3, 2, head_dim)
    assert value_mean.dtype is torch.bfloat16


@pytest.mark.gpu
@pytest.mark.skipif(not projection_available(), reason="requires fused sparse projection support")
@pytest.mark.parametrize("input_features", [256, 272])
@pytest.mark.parametrize("constant_value", [2.0**100, -(2.0**100)])
def test_fused_value_projection_bounds_large_constant_tile_scale(
    input_features: int,
    constant_value: float,
) -> None:
    input_qdata = torch.zeros((1, 128, input_features), device="cuda", dtype=torch.int8)
    input_scale = torch.ones((1, 128), device="cuda", dtype=torch.float32)
    weight_qdata = torch.zeros((2 * 128, input_features), device="cuda", dtype=torch.int8)
    weight_scale = torch.ones((2 * 128, 1), device="cuda", dtype=torch.float32)
    bias = torch.full((2 * 128,), constant_value, device="cuda", dtype=torch.bfloat16)

    value, value_scale_multiplier, value_mean = projection_ops.project_value_op(
        input_qdata,
        input_scale,
        weight_qdata,
        weight_scale,
        bias=bias,
    )

    assert not bool(value.any())
    torch.testing.assert_close(
        value_mean, torch.full_like(value_mean, constant_value), atol=0, rtol=0
    )
    assert bool((value_scale_multiplier >= abs(constant_value) * (2.0**-80) * 255.0).all())


@pytest.mark.gpu
@pytest.mark.skipif(not projection_available(), reason="requires fused sparse projection support")
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("sequence", [1, 17, 63, 128, 193])
def test_dense_no_summary_projections_match_sparse_and_handle_empty_batch(
    head_dim: int, sequence: int
) -> None:
    """Verify dense ``emit_summaries=False`` Q/K/V parity, short sequences, and ``B=0``."""
    if not projection_available(head_dim):
        pytest.skip("requires fused sparse projection support at this head_dim")
    torch.manual_seed(937 + head_dim + sequence)
    heads, width = 4, 256
    rotary_dim = 48 if head_dim == 64 else 96
    qdata = torch.randint(-128, 128, (2, sequence, width), device="cuda", dtype=torch.int8)
    scale = torch.rand((2, sequence), device="cuda") * 0.01 + 0.001
    w = torch.randint(-128, 128, (heads * head_dim, width), device="cuda", dtype=torch.int8)
    ws = torch.rand((heads * head_dim, 1), device="cuda") * 0.01 + 0.001
    norm = torch.rand(head_dim, dtype=torch.bfloat16, device="cuda") + 0.5
    angles = torch.rand((sequence, rotary_dim), device="cuda")
    cos, sin = angles.cos(), angles.sin()
    bias = torch.randn(heads * head_dim, dtype=torch.bfloat16, device="cuda")

    q_dense = projection_dispatch.launch_query_projection_range(
        qdata,
        scale,
        w,
        ws,
        norm,
        cos,
        sin,
        1e-5,
        head_dim**-0.5,
        0,
        head_dim=head_dim,
        bias=bias,
        emit_summaries=False,
    )
    k_dense = torch.ops.piper_kernels.convrot_int8_piper_project_key.default(
        qdata,
        scale,
        w,
        ws,
        norm,
        cos,
        sin,
        1e-5,
        0,
        None,
        bias,
        head_dim=head_dim,
        emit_summaries=False,
    )
    v_dense = torch.ops.piper_kernels.convrot_int8_piper_project_value.default(
        qdata, scale, w, ws, None, head_dim, bias
    )
    assert q_dense[2].shape == (0,)
    assert k_dense[4].shape == (0,)
    assert k_dense[5].shape == (0,)
    assert torch.isfinite(q_dense[1]).all()
    assert torch.isfinite(k_dense[1]).all()
    assert torch.isfinite(k_dense[3]).all()
    assert torch.isfinite(v_dense[1]).all()
    assert torch.isfinite(v_dense[2].float()).all()
    assert torch.count_nonzero(q_dense[1][:, :, sequence:]) == 0

    if sequence >= 64:
        q_sparse = projection_dispatch.launch_query_projection_range(
            qdata,
            scale,
            w,
            ws,
            norm,
            cos,
            sin,
            1e-5,
            head_dim**-0.5,
            0,
            head_dim=head_dim,
            bias=bias,
            emit_summaries=True,
        )
        k_sparse = torch.ops.piper_kernels.convrot_int8_piper_project_key.default(
            qdata,
            scale,
            w,
            ws,
            norm,
            cos,
            sin,
            1e-5,
            0,
            None,
            bias,
            head_dim=head_dim,
            emit_summaries=True,
        )
        assert int((q_dense[0].to(torch.int16) - q_sparse[0].to(torch.int16)).abs().max()) <= 1
        torch.testing.assert_close(q_dense[1], q_sparse[1], rtol=1e-6, atol=1e-8)
        for idx in (0, 2):
            assert (
                int((k_dense[idx].to(torch.int16) - k_sparse[idx].to(torch.int16)).abs().max()) <= 1
            )
        for idx in (1, 3):
            torch.testing.assert_close(k_dense[idx], k_sparse[idx], rtol=1e-6, atol=1e-8)

    if sequence == 17:
        empty_q = torch.empty((0, sequence, width), device="cuda", dtype=torch.int8)
        empty_s = torch.empty((0, sequence), device="cuda", dtype=torch.float32)
        k0 = torch.ops.piper_kernels.convrot_int8_piper_project_key.default(
            empty_q,
            empty_s,
            w,
            ws,
            norm,
            cos,
            sin,
            1e-5,
            0,
            None,
            bias,
            head_dim=head_dim,
            emit_summaries=False,
        )
        v0 = torch.ops.piper_kernels.convrot_int8_piper_project_value.default(
            empty_q, empty_s, w, ws, None, head_dim, bias
        )
        w_o = torch.randint(-128, 128, (width, heads * head_dim), device="cuda", dtype=torch.int8)
        w_os = torch.rand((width, 1), device="cuda") * 0.01 + 0.001
        out0 = projection_ops.projected_query_attention_output_op(
            empty_q,
            empty_s,
            w,
            ws,
            norm,
            cos,
            sin,
            1e-5,
            head_dim**-0.5,
            k0[0],
            k0[1],
            k0[2],
            k0[3],
            None,
            None,
            *v0,
            projection_contracts.DENSE_RATIO_PROFILE,
            0,
            sequence,
            0,
            w_o,
            w_os,
            None,
            64,
            output_dtype=torch.bfloat16,
            is_dense=True,
        )
        assert out0.shape == (0, sequence, width)
        assert out0.dtype is torch.bfloat16
        base0 = torch.empty((0, sequence, width), device="cuda", dtype=torch.bfloat16)
        gate0 = torch.ones((1, width), device="cuda", dtype=torch.bfloat16)
        idx0 = torch.zeros((0,), device="cuda", dtype=torch.int64)
        projection_ops.projected_query_attention_residual_add_op(
            base0,
            gate0,
            idx0,
            False,
            empty_q,
            empty_s,
            w,
            ws,
            norm,
            cos,
            sin,
            1e-5,
            head_dim**-0.5,
            k0[0],
            k0[1],
            k0[2],
            k0[3],
            None,
            None,
            *v0,
            projection_contracts.DENSE_RATIO_PROFILE,
            0,
            sequence,
            0,
            w_o,
            w_os,
            None,
            64,
            is_dense=True,
        )
        assert base0.shape == (0, sequence, width)
