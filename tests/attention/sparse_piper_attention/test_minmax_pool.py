"""Exact packed minmax-pool routing and coarse residual tests."""

import pytest
import torch
from _accelerators import sparse_piper_native_available

from piper_kernels.attention import SparsePiperAttention, sparse_piper_coarse_residual
from piper_kernels.attention._sparse_piper._budget import (
    _normalize_head_keep_ratios,
    _resolve_route_layout,
)
from piper_kernels.attention._sparse_piper._routing import (
    packed_routes_from_sequences,
    packed_routes_from_summaries,
    sequence_block_summaries,
)
from piper_kernels.attention._sparse_piper.contracts import MINMAX_ROUTING as _MINMAX_ROUTING
from piper_kernels.attention._sparse_piper.reference import reference_sparse_piper_attention

from ._coarse_reference import coarse_attention_residual, mean_pool_block_values


@pytest.mark.gpu
@pytest.mark.skipif(
    not sparse_piper_native_available(64),
    reason="requires a native sparse-attention backend",
)
def test_exact_score_ties_prefer_lower_key_index() -> None:
    query = torch.zeros((1, 5 * 64, 1, 64), dtype=torch.bfloat16, device="cuda")
    key = torch.zeros_like(query)
    value = (
        torch.arange(5, dtype=torch.bfloat16, device="cuda")
        .repeat_interleave(64)[None, :, None, None]
        .expand_as(query)
        .contiguous()
    )
    actual = SparsePiperAttention((0.5,), routing="minmax")(
        query, key, value, sparse_key_blocks=4, sparse_query_blocks=2, scale=1e-4
    )
    expected = torch.full((2 * 64,), 5.0 / 3.0)
    torch.testing.assert_close(actual[0, : 2 * 64, 0, 0].float().cpu(), expected, atol=0.05, rtol=0)


@pytest.mark.parametrize("padded", [False, True])
def test_minmax_routing_matches_explicit_extrema_and_ignores_invalid_tails(padded: bool) -> None:
    generator = torch.Generator().manual_seed(641 if padded else 55)
    block_lengths = torch.tensor([64, 17, 51], dtype=torch.int32) if padded else None
    seq = 3 * 64 if padded else 2 * 64 + 17
    query, key, value, gate = [
        torch.randn((1, seq, 2, 8), dtype=torch.bfloat16, generator=generator) for _ in range(4)
    ]
    scale = 8**-0.5

    if padded:
        assert block_lengths is not None
        valid = (torch.arange(64)[None, :] < block_lengths[:, None]).reshape(1, 3 * 64, 1, 1)
        clean_q = torch.where(valid, query, torch.zeros_like(query))
        clean_k = torch.where(valid, key, torch.zeros_like(key))
        clean_v = torch.where(valid, value, torch.zeros_like(value))
        expected = sparse_piper_coarse_residual(
            clean_q,
            clean_k,
            clean_v,
            gate,
            routing="minmax",
            coarse_scale=scale,
            block_lengths=block_lengths,
        )
        for fill in (-10_000.0, 10_000.0):
            corrupted_q = torch.where(valid, query, torch.tensor(fill, dtype=query.dtype))
            corrupted_k = torch.where(valid, key, torch.tensor(fill, dtype=key.dtype))
            corrupted_v = torch.where(valid, value, torch.tensor(fill, dtype=value.dtype))
            actual = sparse_piper_coarse_residual(
                corrupted_q,
                corrupted_k,
                corrupted_v,
                gate,
                routing="minmax",
                coarse_scale=scale,
                block_lengths=block_lengths,
            )
            torch.testing.assert_close(
                actual[valid.expand_as(actual)], expected[valid.expand_as(expected)]
            )
    else:
        q_float = query.transpose(1, 2).float()
        k_float = key.transpose(1, 2).float()
        q_s = torch.stack(
            (
                q_float[:, :, :64].amax(dim=2) + q_float[:, :, :64].amin(dim=2),
                q_float[:, :, 64:128].amax(dim=2) + q_float[:, :, 64:128].amin(dim=2),
                q_float[:, :, 128:].amax(dim=2) + q_float[:, :, 128:].amin(dim=2),
            ),
            dim=2,
        )
        k_max = torch.stack(
            (
                k_float[:, :, :64].amax(dim=2),
                k_float[:, :, 64:128].amax(dim=2),
                k_float[:, :, 128:].amax(dim=2),
            ),
            dim=2,
        )
        k_min = torch.stack(
            (
                k_float[:, :, :64].amin(dim=2),
                k_float[:, :, 64:128].amin(dim=2),
                k_float[:, :, 128:].amin(dim=2),
            ),
            dim=2,
        )
        query_summary, actual_k_max, actual_k_min = sequence_block_summaries(
            q_float, k_float, _MINMAX_ROUTING
        )
        torch.testing.assert_close(query_summary, q_s)
        torch.testing.assert_close(actual_k_max, k_max)
        torch.testing.assert_close(actual_k_min, k_min)

        layout = _resolve_route_layout(_normalize_head_keep_ratios((0.5, 1.0)), 2, query.device)
        expected_routes = packed_routes_from_summaries(
            q_s, k_max[:, :, :2], k_min[:, :, :2], layout, _MINMAX_ROUTING
        )
        actual_routes = packed_routes_from_sequences(
            q_float, k_float[:, :, :128], layout, _MINMAX_ROUTING
        )
        assert torch.equal(actual_routes.indices, expected_routes.indices)

        scores = torch.maximum(q_s @ k_max.mT, q_s @ k_min.mT)
        expected = coarse_attention_residual(
            scores * scale, mean_pool_block_values(value.transpose(1, 2)), gate.transpose(1, 2)
        ).transpose(1, 2)
        actual = sparse_piper_coarse_residual(
            query, key, value, gate, routing="minmax", coarse_scale=scale
        )
        torch.testing.assert_close(actual, expected, atol=1e-2, rtol=1e-2)


def test_sparse_piper_coarse_residual_matches_padded_minmax_composition() -> None:
    generator = torch.Generator().manual_seed(642)
    block_lengths = torch.tensor([64, 17, 51] + [64] * 381 + [37], dtype=torch.int32)
    shape = (1, 385 * 64, 2, 8)
    query, key, value, coarse_gate = [torch.randn(shape, generator=generator) for _ in range(4)]
    coarse_key_blocks = 3
    coarse_scale = shape[-1] ** -0.5

    q_bhsd = query.transpose(1, 2)
    k_bhsd = key.transpose(1, 2)
    q_blocks = q_bhsd.unflatten(2, (385, 64))
    k_blocks = k_bhsd[:, :, : coarse_key_blocks * 64].unflatten(2, (coarse_key_blocks, 64))
    query_summary = torch.stack(
        [
            block[:, :, : int(length)].amax(dim=2) + block[:, :, : int(length)].amin(dim=2)
            for block, length in zip(q_blocks.unbind(2), block_lengths, strict=True)
        ],
        dim=2,
    )
    key_max = torch.stack(
        [
            block[:, :, : int(length)].amax(dim=2)
            for block, length in zip(
                k_blocks.unbind(2), block_lengths[:coarse_key_blocks], strict=True
            )
        ],
        dim=2,
    )
    key_min = torch.stack(
        [
            block[:, :, : int(length)].amin(dim=2)
            for block, length in zip(
                k_blocks.unbind(2), block_lengths[:coarse_key_blocks], strict=True
            )
        ],
        dim=2,
    )
    pooled_value = mean_pool_block_values(value.transpose(1, 2), block_lengths)[
        :, :, :coarse_key_blocks
    ]
    scores = torch.maximum(query_summary @ key_max.mT, query_summary @ key_min.mT)
    expected = coarse_attention_residual(
        scores * coarse_scale, pooled_value, coarse_gate.transpose(1, 2)
    ).transpose(1, 2)

    actual = sparse_piper_coarse_residual(
        query,
        key,
        value,
        coarse_gate,
        routing="minmax",
        coarse_scale=coarse_scale,
        coarse_key_blocks=coarse_key_blocks,
        block_lengths=block_lengths,
    )
    torch.testing.assert_close(actual, expected)


def test_sparse_piper_coarse_residual_minmax_can_include_a_partial_block() -> None:
    generator = torch.Generator().manual_seed(643)
    shape = (1, 64 + 17, 2, 8)
    query, key, value, coarse_gate = [torch.randn(shape, generator=generator) for _ in range(4)]
    coarse_scale = shape[-1] ** -0.5

    actual = sparse_piper_coarse_residual(
        query, key, value, coarse_gate, routing="minmax", coarse_scale=coarse_scale
    )
    q_bhsd = query.transpose(1, 2)
    k_bhsd = key.transpose(1, 2)
    q_s = torch.stack(
        (
            q_bhsd[:, :, :64].amax(dim=2) + q_bhsd[:, :, :64].amin(dim=2),
            q_bhsd[:, :, 64:].amax(dim=2) + q_bhsd[:, :, 64:].amin(dim=2),
        ),
        dim=2,
    )
    k_max = torch.stack((k_bhsd[:, :, :64].amax(dim=2), k_bhsd[:, :, 64:].amax(dim=2)), dim=2)
    k_min = torch.stack((k_bhsd[:, :, :64].amin(dim=2), k_bhsd[:, :, 64:].amin(dim=2)), dim=2)
    pooled_value = mean_pool_block_values(value.transpose(1, 2))
    scores = torch.maximum(q_s @ k_max.mT, q_s @ k_min.mT)
    expected = coarse_attention_residual(
        scores * coarse_scale, pooled_value, coarse_gate.transpose(1, 2)
    ).transpose(1, 2)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("compile_function", [False, True])
def test_sparse_piper_coarse_residual_minmax_preserves_gradients(compile_function: bool) -> None:
    generator = torch.Generator().manual_seed(644)
    block_lengths = torch.tensor([64, 17], dtype=torch.int32)
    tensors = [
        torch.randn((1, 2 * 64, 2, 4), generator=generator, requires_grad=True) for _ in range(4)
    ]
    fn = (
        torch.compile(sparse_piper_coarse_residual, backend="eager", fullgraph=True)
        if compile_function
        else sparse_piper_coarse_residual
    )
    output = fn(
        *tensors,
        routing="minmax",
        coarse_scale=0.5,
        block_lengths=block_lengths,
    )
    output.square().sum().backward()
    for tensor in tensors:
        assert tensor.grad is not None
        assert bool(torch.all(torch.isfinite(tensor.grad)))


def test_sparse_piper_coarse_residual_minmax_compiles_with_dynamic_block_lengths() -> None:
    generator = torch.Generator().manual_seed(645)
    shape = (1, 2 * 64, 1, 4)
    query, key, value, coarse_gate = [torch.randn(shape, generator=generator) for _ in range(4)]
    captured_graphs = []

    def capture_backend(graph, _example_inputs):
        captured_graphs.append(graph)
        return graph.forward

    def run(candidate_block_lengths):
        return sparse_piper_coarse_residual(
            query,
            key,
            value,
            coarse_gate,
            routing="minmax",
            coarse_scale=shape[-1] ** -0.5,
            block_lengths=candidate_block_lengths,
        )

    compiled = torch.compile(run, backend=capture_backend, fullgraph=True)
    first = compiled(torch.tensor([64, 17], dtype=torch.int32))
    second = compiled(torch.tensor([63, 18], dtype=torch.int32))

    assert len(captured_graphs) == 1
    assert not torch.equal(first, second)
    torch.testing.assert_close(first, run(torch.tensor([64, 17], dtype=torch.int32)))
    torch.testing.assert_close(second, run(torch.tensor([63, 18], dtype=torch.int32)))


@pytest.mark.gpu
def test_native_packed_routes_match_the_portable_exact_policy(
    require_native_routing: None,
) -> None:
    generator = torch.Generator().manual_seed(54)
    query = torch.randn((1, 5 * 64, 3, 128), dtype=torch.bfloat16, generator=generator)
    key = torch.randn((1, 5 * 64, 3, 128), dtype=torch.bfloat16, generator=generator)
    value = torch.randn_like(key)
    attention = SparsePiperAttention((1 / 4, 3 / 4, 1.0), routing="minmax")

    expected = reference_sparse_piper_attention(
        query,
        key,
        value,
        head_keep_ratios=(1 / 4, 3 / 4, 1.0),
        sparse_key_blocks=4,
        routing="minmax",
    )
    actual = attention(query.cuda(), key.cuda(), value.cuda(), sparse_key_blocks=4)
    torch.testing.assert_close(actual.cpu().float(), expected.float(), atol=0.05, rtol=0.02)


@pytest.mark.gpu
@pytest.mark.parametrize("head_major", [True, False])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_native_padded_summaries_match_portable_valid_prefix_extrema(
    require_native_routing: None, head_major: bool, dtype: torch.dtype
) -> None:
    generator = torch.Generator().manual_seed(545)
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
        routing="minmax",
        coarse_scale=scale,
        block_lengths=block_lengths,
    )
    actual = sparse_piper_coarse_residual(
        corrupted_q.cuda(),
        corrupted_k.cuda(),
        corrupted_v.cuda(),
        gate.cuda(),
        routing="minmax",
        coarse_scale=scale,
        block_lengths=block_lengths.cuda(),
    )
    valid = valid_rows.expand_as(actual)
    tolerance = 2e-2 if dtype is torch.bfloat16 else 5e-3
    torch.testing.assert_close(actual.cpu()[valid], expected[valid], atol=tolerance, rtol=tolerance)


@pytest.mark.gpu
@pytest.mark.parametrize("head_major", [True, False])
def test_native_ragged_key_summaries_match_portable_extrema(
    require_native_routing: None, head_major: bool
) -> None:
    generator = torch.Generator().manual_seed(546)
    if head_major:
        query, key, value, gate = (
            torch.randn((1, 2, 193, 128), dtype=torch.bfloat16, generator=generator).transpose(1, 2)
            for _ in range(4)
        )
    else:
        query, key, value, gate = (
            torch.randn((1, 193, 2, 128), dtype=torch.bfloat16, generator=generator)
            for _ in range(4)
        )
    scale = 128**-0.5
    expected = sparse_piper_coarse_residual(
        query, key, value, gate, routing="minmax", coarse_scale=scale
    )
    actual = sparse_piper_coarse_residual(
        query.cuda(), key.cuda(), value.cuda(), gate.cuda(), routing="minmax", coarse_scale=scale
    )
    torch.testing.assert_close(actual.cpu(), expected, atol=2e-2, rtol=2e-2)


@pytest.mark.gpu
@pytest.mark.parametrize("sequence_length", [1, 32])
@pytest.mark.parametrize("head_dim", [64, 128])
def test_native_short_sequence_minmax_summaries_and_coarse_residual(
    require_native_routing: None, sequence_length: int, head_dim: int
) -> None:
    generator = torch.Generator().manual_seed(547 + sequence_length + head_dim)
    query, key, value, gate = (
        torch.randn((1, sequence_length, 2, head_dim), dtype=torch.bfloat16, generator=generator)
        for _ in range(4)
    )
    scale = head_dim**-0.5
    expected_residual = sparse_piper_coarse_residual(
        query, key, value, gate, routing="minmax", coarse_scale=scale
    )
    actual_residual = sparse_piper_coarse_residual(
        query.cuda(), key.cuda(), value.cuda(), gate.cuda(), routing="minmax", coarse_scale=scale
    )
    torch.testing.assert_close(actual_residual.cpu(), expected_residual, atol=1e-2, rtol=1e-2)


@pytest.mark.gpu
def test_native_ragged_routes_ignore_invalid_query_storage(
    require_native_routing: None,
) -> None:
    generator = torch.Generator(device="cuda").manual_seed(65)
    seq = 4 * 64 - 1
    query_storage = torch.randn(
        (1, 4 * 64 + 63, 2, 128), dtype=torch.bfloat16, generator=generator, device="cuda"
    )
    query = query_storage[:, :seq]
    key = torch.randn((1, seq, 2, 128), dtype=torch.bfloat16, generator=generator, device="cuda")
    value = torch.randn_like(key)
    attention = SparsePiperAttention((0.25, 0.75), routing="minmax")

    query_storage[:, seq:] = 10_000
    positive_out = attention(query, key, value, sparse_key_blocks=3)
    query_storage[:, seq:] = -10_000
    negative_out = attention(query, key, value, sparse_key_blocks=3)

    assert torch.equal(positive_out, negative_out)
