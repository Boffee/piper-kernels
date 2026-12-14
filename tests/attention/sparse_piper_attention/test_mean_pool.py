"""Mean-pool packed routing and coarse residual tests."""

import pytest
import torch
from _accelerators import sparse_piper_native_available

from piper_kernels.attention import SparsePiperAttention, sparse_piper_coarse_residual
from piper_kernels.attention._sparse_piper.reference import mean_pool_block_values


def _block_indexed_values(
    total_blocks: int, heads: int, head_dim: int, dtype: torch.dtype, *, device: str = "cpu"
) -> torch.Tensor:
    return (
        torch.arange(total_blocks, dtype=dtype, device=device)
        .repeat_interleave(64)[None, :, None, None]
        .expand(1, total_blocks * 64, heads, head_dim)
        .contiguous()
    )


@pytest.mark.gpu
@pytest.mark.skipif(
    not sparse_piper_native_available(64),
    reason="requires a native sparse-attention backend",
)
def test_mean_routing_uses_per_head_mean_dot_products() -> None:
    query = torch.zeros((1, 4 * 64, 2, 64), dtype=torch.bfloat16, device="cuda")
    query[:, :64, 0, :2] = torch.tensor([1.0, 0.0], device="cuda")
    query[:, 64:128, 0, :2] = torch.tensor([0.0, 1.0], device="cuda")
    query[:, :64, 1, :2] = torch.tensor([-1.0, 0.0], device="cuda")
    query[:, 64:128, 1, :2] = torch.tensor([0.0, -1.0], device="cuda")

    key = torch.zeros_like(query)
    for k_block, vec in enumerate(([1.0, 0.0], [0.0, 1.0], [2.0, 2.0])):
        key[:, k_block * 64 : (k_block + 1) * 64, 0, :2] = torch.tensor(vec, device="cuda")
    for k_block, vec in enumerate(([1.0, 0.0], [0.0, 1.0], [-2.0, -2.0])):
        key[:, k_block * 64 : (k_block + 1) * 64, 1, :2] = torch.tensor(vec, device="cuda")

    value = _block_indexed_values(4, 2, 64, torch.bfloat16, device="cuda")
    actual = SparsePiperAttention((1 / 3, 2 / 3), routing="mean")(
        query, key, value, sparse_key_blocks=3, sparse_query_blocks=2, scale=1e-4
    )
    # Head 0 keeps block {2} (+ dense block 3); head 1 keeps {1, 2} (+ dense block 3).
    q0 = actual[0, :64, :, 0].float().mean(0).cpu()
    torch.testing.assert_close(q0, torch.tensor([2.5, (1.0 + 2.0 + 3.0) / 3.0]), atol=0.05, rtol=0)
    # Query block 1 keeps block {2} on head 0 and {0, 2} on head 1 (+ dense block 3).
    q1 = actual[0, 64:128, :, 0].float().mean(0).cpu()
    torch.testing.assert_close(q1, torch.tensor([2.5, (0.0 + 2.0 + 3.0) / 3.0]), atol=0.05, rtol=0)


@pytest.mark.gpu
@pytest.mark.skipif(
    not sparse_piper_native_available(64),
    reason="requires a native sparse-attention backend",
)
def test_exact_score_ties_prefer_lower_key_index() -> None:
    query = torch.zeros((1, 5 * 64, 1, 64), dtype=torch.bfloat16, device="cuda")
    key = torch.zeros_like(query)
    value = _block_indexed_values(5, 1, 64, torch.bfloat16, device="cuda")

    actual = SparsePiperAttention((0.5,), routing="mean")(
        query, key, value, sparse_key_blocks=4, sparse_query_blocks=2, scale=1e-4
    )
    # Keep 2 of 4 blocks on exact zero ties -> {0, 1} + dense block 4 -> average 5/3.
    expected = torch.full((2 * 64,), 5.0 / 3.0)
    torch.testing.assert_close(actual[0, : 2 * 64, 0, 0].float().cpu(), expected, atol=0.05, rtol=0)


def test_ragged_query_mean_uses_only_logical_rows() -> None:
    query = torch.zeros((1, 1, 65, 128), dtype=torch.bfloat16)
    query[:, :, :64] = 2
    query[:, :, 64] = 7

    pooled = mean_pool_block_values(query)
    torch.testing.assert_close(pooled[:, :, 0], torch.full_like(pooled[:, :, 0], 2))
    torch.testing.assert_close(pooled[:, :, 1], torch.full_like(pooled[:, :, 1], 7))


def test_chunked_mean_routing_matches_explicit_block_mean_coarse_residual() -> None:
    generator = torch.Generator().manual_seed(72)
    shape = (1, 385 * 64, 2, 8)
    query, key, value, gate = [torch.randn(shape, generator=generator) for _ in range(4)]
    coarse_scale = 8**-0.5

    actual = sparse_piper_coarse_residual(
        query, key, value, gate, routing="mean", coarse_scale=coarse_scale
    )
    query_mean = mean_pool_block_values(query.transpose(1, 2))
    key_mean = mean_pool_block_values(key.transpose(1, 2))
    pooled_value = mean_pool_block_values(value.transpose(1, 2))
    coarse_scores = (query_mean @ key_mean.mT) * coarse_scale
    expected_coarse = torch.softmax(coarse_scores, dim=-1) @ pooled_value
    expanded = expected_coarse.repeat_interleave(64, dim=2).transpose(1, 2)
    torch.testing.assert_close(actual, expanded * gate)


@pytest.mark.gpu
@pytest.mark.parametrize("head_major", [True, False])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_native_padded_summaries_match_portable_valid_prefix_means(
    require_native_routing: None, head_major: bool, dtype: torch.dtype
) -> None:
    generator = torch.Generator().manual_seed(73)
    block_lengths = torch.tensor([64, 17, 51], dtype=torch.int32)
    if head_major:
        query, key, value, gate = (
            torch.randn((1, 2, 3 * 64, 128), dtype=dtype, generator=generator).transpose(1, 2)
            for _ in range(4)
        )
    else:
        query, key, value, gate = (
            torch.randn((1, 3 * 64, 2, 128), dtype=dtype, generator=generator) for _ in range(4)
        )
    valid_rows = (torch.arange(64)[None, :] < block_lengths[:, None]).reshape(1, 3 * 64, 1, 1)
    corrupted_q = torch.where(valid_rows, query, torch.tensor(10_000, dtype=dtype))
    corrupted_k = torch.where(valid_rows, key, torch.tensor(-10_000, dtype=dtype))
    corrupted_v = torch.where(valid_rows, value, torch.tensor(10_000, dtype=dtype))
    if head_major:
        corrupted_q = corrupted_q.transpose(1, 2).contiguous().transpose(1, 2)
        corrupted_k = corrupted_k.transpose(1, 2).contiguous().transpose(1, 2)
        corrupted_v = corrupted_v.transpose(1, 2).contiguous().transpose(1, 2)

    scale = 128**-0.5
    expected = sparse_piper_coarse_residual(
        torch.where(valid_rows, query, torch.zeros_like(query)),
        torch.where(valid_rows, key, torch.zeros_like(key)),
        torch.where(valid_rows, value, torch.zeros_like(value)),
        gate,
        routing="mean",
        coarse_scale=scale,
        block_lengths=block_lengths,
    )
    actual = sparse_piper_coarse_residual(
        corrupted_q.cuda(),
        corrupted_k.cuda(),
        corrupted_v.cuda(),
        gate.cuda(),
        routing="mean",
        coarse_scale=scale,
        block_lengths=block_lengths.cuda(),
    )
    valid = valid_rows.expand_as(actual)
    tolerance = 2e-2 if dtype is torch.bfloat16 else 5e-3
    torch.testing.assert_close(actual.cpu()[valid], expected[valid], atol=tolerance, rtol=tolerance)


@pytest.mark.gpu
@pytest.mark.parametrize("sequence_length", [1, 32])
@pytest.mark.parametrize("head_dim", [64, 128])
def test_native_short_sequence_mean_summaries_and_coarse_residual(
    require_native_routing: None, sequence_length: int, head_dim: int
) -> None:
    generator = torch.Generator().manual_seed(74 + sequence_length + head_dim)
    query, key, value, gate = (
        torch.randn((1, sequence_length, 2, head_dim), dtype=torch.bfloat16, generator=generator)
        for _ in range(4)
    )
    scale = head_dim**-0.5
    expected_residual = sparse_piper_coarse_residual(
        query, key, value, gate, routing="mean", coarse_scale=scale
    )
    actual_residual = sparse_piper_coarse_residual(
        query.cuda(), key.cuda(), value.cuda(), gate.cuda(), routing="mean", coarse_scale=scale
    )
    torch.testing.assert_close(actual_residual.cpu(), expected_residual, atol=1e-2, rtol=1e-2)
