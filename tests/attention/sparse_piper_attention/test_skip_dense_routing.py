"""Full-keep routes can be represented without a materialized list."""

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from piper_kernels.attention._sparse_piper import _routing
from piper_kernels.attention._sparse_piper._budget import (
    _normalize_head_keep_ratios,
    _resolve_route_layout,
)
from piper_kernels.attention._sparse_piper.contracts import (
    MEAN_ROUTING as _MEAN_ROUTING,
)
from piper_kernels.attention._sparse_piper.contracts import (
    MINMAX_ROUTING as _MINMAX_ROUTING,
)
from piper_kernels.attention._sparse_piper.reference import reference_sparse_piper_attention


class _EmptyRoutesOnly(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        assert func is torch.ops.aten.empty.memory_format, (
            f"skip_dense_routing executed unexpected op {func}"
        )
        return func(*args, **(kwargs or {}))


@pytest.mark.parametrize("routing_mode", [_MINMAX_ROUTING, _MEAN_ROUTING])
def test_skip_dense_routing_skips_summaries_and_scores(routing_mode):
    query = torch.randn(2, 3, 193, 64)
    key = torch.randn(2, 3, 192, 64)
    layout = _resolve_route_layout(_normalize_head_keep_ratios([0.999] * 3), 3, query.device)
    with _EmptyRoutesOnly():
        result = _routing.packed_routes_from_sequences(
            query, key, layout, routing_mode, skip_dense_routing=True
        )
    assert result.indices.shape == (2, 4, 0)


def test_skip_dense_routing_preserves_coarse_output():
    query = torch.randn(1, 2, 4, 64)
    key = torch.randn(1, 2, 3, 64)
    value = torch.randn(1, 2, 3, 64)
    layout = _resolve_route_layout(_normalize_head_keep_ratios([1.0] * 2), 2, query.device)
    result = _routing.packed_routes_and_coarse_from_summaries(
        query,
        key,
        key[:, :, :0],
        value,
        layout,
        sparse_key_blocks=2,
        coarse_scale=0.125,
        routing_mode=_MEAN_ROUTING,
        skip_dense_routing=True,
    )
    expected = torch.softmax((query @ key.mT) * 0.125, dim=-1) @ value
    torch.testing.assert_close(result.coarse_output, expected)
    assert result.routes.indices.shape == (1, 4, 0)


@pytest.mark.parametrize("head_dim", [64, 128])
def test_skip_dense_routing_matches_portable_reference(head_dim):
    operands = [torch.randn(1, 2, 193, head_dim, dtype=torch.bfloat16) for _ in range(3)]
    query, key, _ = operands
    layout = _resolve_route_layout(_normalize_head_keep_ratios([1.0, 1.0]), 3, query.device)
    outputs = []
    for skip_dense_routing in (False, True):
        routes = _routing.packed_routes_from_sequences(
            query,
            key[:, :, :192],
            layout,
            _MINMAX_ROUTING,
            skip_dense_routing=skip_dense_routing,
        )
        outputs.append(
            reference_sparse_piper_attention(
                *(tensor.transpose(1, 2) for tensor in operands),
                routes,
                sparse_key_blocks=3,
                scale=head_dim**-0.5,
            )
        )
    torch.testing.assert_close(outputs[0], outputs[1], atol=0, rtol=0)


def test_score_chunk_selection_bounds_workspace_and_aligns_tiles():
    """Score chunk sizing respects byte budgets, live matrix count, and tile alignment."""
    # On CPU, unfused minmax allocates 2 FP32 matrices (8 B/elem); mean allocates 1 (4 B/elem).
    q = torch.empty((1, 32, 1024, 128), device="meta", dtype=torch.float32)
    k = torch.empty((1, 8, 512, 128), device="meta", dtype=torch.float32)
    k_empty = torch.empty((1, 8, 0, 128), device="meta", dtype=torch.float32)

    # Mean: 32 * 512 * 4 = 64 KiB / block -> 64 MiB fits all 1024 query blocks in 1 chunk.
    assert _routing._select_score_chunk_blocks(q, k, k_empty, _MEAN_ROUTING) == 1024
    # Unfused minmax: 128 KiB / block -> 512 blocks (aligned multiple of 128).
    assert _routing._select_score_chunk_blocks(q, k, k, _MINMAX_ROUTING) == 512
    # Mean + coarse probabilities: 128 KiB / block -> 512 blocks.
    assert (
        _routing._select_score_chunk_blocks(
            q, k, k_empty, _MEAN_ROUTING, include_probabilities=True
        )
        == 512
    )
    # Unfused minmax + coarse probabilities: 3 matrices (192 KiB / block) -> 341 -> aligned 256.
    assert (
        _routing._select_score_chunk_blocks(q, k, k, _MINMAX_ROUTING, include_probabilities=True)
        == 256
    )

    # Large K_blocks (8048) aligns down to 64 (mean) / 32 (unfused minmax).
    k_long = torch.empty((1, 8, 8048, 128), device="meta", dtype=torch.float32)
    assert _routing._select_score_chunk_blocks(q, k_long, k_empty, _MEAN_ROUTING) == 64
    assert _routing._select_score_chunk_blocks(q, k_long, k_long, _MINMAX_ROUTING) == 32

    # Extreme budget clamps cleanly to >= 1 block, and empty batches avoid division by zero.
    assert (
        _routing._select_score_chunk_blocks(
            q, k_long, k_long, _MINMAX_ROUTING, workspace_bytes=1024
        )
        == 1
    )
    q_empty_batch = torch.empty((0, 1, 2, 4), device="meta", dtype=torch.float32)
    k_empty_batch = torch.empty((0, 1, 2, 4), device="meta", dtype=torch.float32)
    assert (
        _routing._select_score_chunk_blocks(
            q_empty_batch, k_empty_batch, k_empty_batch[:, :, :0], _MEAN_ROUTING
        )
        == 2
    )
