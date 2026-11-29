"""Portable Sparse Piper reference tests."""

from types import SimpleNamespace

import torch

from piper_kernels.attention.sparse_piper_attention.reference import (
    reference_exact_sparse_attention,
    reference_sparse_piper_attention,
)


def _minmax_routes(
    query: torch.Tensor,
    key: torch.Tensor,
    head_keep_blocks: tuple[int, ...],
) -> SimpleNamespace:
    batch, sequence, heads, head_dim = query.shape
    query_blocks = (sequence + 63) // 64
    key_blocks = key.shape[1] // 64
    pad = query_blocks * 64 - sequence
    q_padded = torch.nn.functional.pad(query, (0, 0, 0, 0, 0, pad)).float()
    q_mean = (
        q_padded.reshape(batch, query_blocks, 64, heads, head_dim).mean(dim=2).permute(0, 2, 1, 3)
    )
    k_blocks = key.float().reshape(batch, key_blocks, 64, heads, head_dim)
    k_max = k_blocks.amax(dim=2).permute(0, 2, 1, 3)
    k_min = k_blocks.amin(dim=2).permute(0, 2, 1, 3)
    scores = torch.maximum(q_mean @ k_max.mT, q_mean @ k_min.mT)

    head_indices = [
        scores[:, head].topk(keep, dim=-1, sorted=False).indices.sort(dim=-1).values
        for head, keep in enumerate(head_keep_blocks)
    ]
    indices = torch.cat(head_indices, dim=-1).to(torch.uint16)
    offsets = [0]
    for keep in head_keep_blocks:
        offsets.append(offsets[-1] + keep)
    return SimpleNamespace(
        indices=indices,
        route_head_offsets=torch.tensor(offsets, dtype=torch.int32),
    )


def _inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, SimpleNamespace]:
    generator = torch.Generator().manual_seed(55)
    shape = (1, 3 * 64, 2, 128)
    query = torch.randn(shape, dtype=torch.bfloat16, generator=generator)
    key = torch.randn(shape, dtype=torch.bfloat16, generator=generator)
    value = torch.randn(shape, dtype=torch.bfloat16, generator=generator)
    routes = _minmax_routes(query, key[:, :128], (1, 2))
    return query, key, value, routes


def test_quantized_reference_stays_within_the_selected_exact_quality_gate() -> None:
    query, key, value, routes = _inputs()

    actual = reference_sparse_piper_attention(
        query,
        key,
        value,
        routes,  # type: ignore[arg-type]
        sparse_key_blocks=2,
        scale=128**-0.5,
    )
    exact = reference_exact_sparse_attention(
        query,
        key,
        value,
        routes,  # type: ignore[arg-type]
        sparse_key_blocks=2,
        scale=128**-0.5,
    )

    relative_l2 = (actual.float() - exact.float()).norm() / exact.float().norm()
    assert relative_l2 < 0.025


def test_quantized_reference_restores_constant_value_exactly() -> None:
    query, key, value, routes = _inputs()
    value_row = value[:, :1]
    value = value_row.expand_as(value).contiguous()

    actual = reference_sparse_piper_attention(
        query,
        key,
        value,
        routes,  # type: ignore[arg-type]
        sparse_key_blocks=2,
        scale=128**-0.5,
    )

    torch.testing.assert_close(actual, value, atol=0, rtol=0)


def test_quantized_reference_restores_large_constant_value() -> None:
    query = torch.zeros((1, 128, 1, 64), dtype=torch.bfloat16)
    key = torch.zeros_like(query)
    routes = SimpleNamespace(
        indices=torch.tensor([[[0, 1], [0, 1]]], dtype=torch.uint16),
        route_head_offsets=torch.tensor([0, 2], dtype=torch.int32),
    )
    for constant in (2.0**100, -(2.0**100)):
        value = torch.full_like(query, constant)
        actual = reference_sparse_piper_attention(
            query,
            key,
            value,
            routes,  # type: ignore[arg-type]
            sparse_key_blocks=2,
            scale=64**-0.5,
        )
        torch.testing.assert_close(actual, value, atol=0, rtol=0)
