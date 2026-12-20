"""Mean/minmax pooling, FP32 routing scores, and stable GPU route selection tests."""

from types import SimpleNamespace
from typing import Literal
from unittest.mock import Mock

import pytest
import torch
from _accelerators import (
    exact_sm120_available,
    rdna4_available,
    sm8x_available,
    sparse_piper_native_available,
)
from _triton_inspection import capture_triton_launches

from piper_kernels.attention import (
    SparsePiperConfig,
    sparse_piper_attention,
    sparse_piper_coarse_residual,
)
from piper_kernels.attention._piper import (
    contracts,
    dispatch,
)
from piper_kernels.attention._piper._nvidia import backend as nv_backend
from piper_kernels.attention._piper.reference import (
    PackedRoutes,
    coarse_attention_residual,
    mean_pool_block_values,
    reference_sparse_piper_attention,
)


def _block_indexed_values(
    total_blocks: int, heads: int, head_dim: int, dtype: torch.dtype, *, device: str = "cpu"
) -> torch.Tensor:
    return (
        torch.arange(total_blocks, dtype=dtype, device=device)
        .repeat_interleave(64)[None, :, None, None]
        .expand(1, total_blocks * 64, heads, head_dim)
        .contiguous()
    )


def _layout(counts, device):
    offsets = [0]
    for count in counts:
        offsets.append(offsets[-1] + count)
    return SimpleNamespace(
        head_keep_blocks=torch.tensor(counts, device=device, dtype=torch.int32),
        route_head_offsets=torch.tensor(offsets, device=device, dtype=torch.int32),
        routes_per_query=offsets[-1],
        keeps_all_blocks=lambda blocks: all(count == blocks for count in counts),
    )


def _expected_routes(scores, counts, *, query_block_offset=0, force_block_mask=None):
    layout = _layout(counts, "cpu")
    cpu_scores = scores.cpu()
    batch, _heads, query_blocks, key_blocks = cpu_scores.shape
    query_stop = query_block_offset + query_blocks
    routes = torch.full(
        (batch, query_stop + 2, layout.routes_per_query),
        0xA5A5,
        dtype=torch.uint16,
    )
    forced = None
    if force_block_mask is not None:
        key_ids = torch.arange(key_blocks)
        words = force_block_mask.cpu()[query_block_offset:query_stop, key_ids // 32]
        forced = ((words >> (key_ids % 32)) & 1).bool()
    offsets = layout.route_head_offsets.tolist()
    for head, count in enumerate(counts):
        selected = torch.argsort(cpu_scores[:, head], dim=-1, descending=True, stable=True)
        if forced is not None:
            priority = forced[None].expand(batch, -1, -1).gather(-1, selected)
            priority_order = torch.argsort(priority.int(), dim=-1, descending=True, stable=True)
            selected = selected.gather(-1, priority_order)
        routes[:, query_block_offset:query_stop, offsets[head] : offsets[head + 1]] = (
            selected[..., :count].sort(dim=-1).values.to(torch.uint16)
        )
    return routes


def _minmax_score(query, primary, auxiliary, *, score_scale=None):
    scorer = dispatch.select_minmax_scores(query, primary, auxiliary)
    assert scorer is not None
    return scorer(query, primary, auxiliary, score_scale=score_scale)


def _prepare_summary_routing_operands(
    query_summary,
    key_primary,
    key_aux,
    ratios,
    routing_mode,
    *,
    backend=None,
):
    batch, heads, query_blocks, head_dim = query_summary.shape
    kv_heads, key_blocks = key_primary.shape[1], key_primary.shape[2]
    total_blocks = max(query_blocks, key_blocks)
    storage_seq = total_blocks * 64
    device = query_summary.device
    config = SparsePiperConfig(ratios)
    context = dispatch.prepare_quantized_sparse_piper_context(
        torch.empty((batch, kv_heads, storage_seq, head_dim), device=device, dtype=torch.int8),
        torch.empty((batch, kv_heads, storage_seq), device=device),
        torch.empty((batch, kv_heads, total_blocks, 2, head_dim), device=device, dtype=torch.int8),
        torch.empty((batch, kv_heads, total_blocks, 2), device=device),
        key_primary,
        key_aux,
        torch.empty((batch, kv_heads, total_blocks, head_dim, 64), device=device, dtype=torch.int8),
        torch.empty((batch, kv_heads, storage_seq), device=device),
        torch.empty((batch, kv_heads, total_blocks, head_dim), device=device, dtype=torch.bfloat16),
        config._ratio_profile,
        key_blocks,
        storage_seq,
        routing_mode,
        backend=backend,
    )
    query_int8 = torch.empty(
        (batch, heads, query_blocks * 64, head_dim), device=device, dtype=torch.int8
    )
    query_scale = torch.empty((batch, heads, query_blocks * 64), device=device)
    return context, query_int8, query_scale


def _fp64_scores(query, primary, auxiliary, scale=None):
    query_heads_per_kv_head = query.shape[1] // primary.shape[1]
    primary = primary.repeat_interleave(query_heads_per_kv_head, dim=1)
    auxiliary = auxiliary.repeat_interleave(query_heads_per_kv_head, dim=1)
    left = query.double() @ primary.double().transpose(-1, -2)
    right = query.double() @ auxiliary.double().transpose(-1, -2)
    if scale is not None:
        left, right = left * scale, right * scale
    return torch.maximum(left, right)


@pytest.fixture
def route_selector():
    if not (exact_sm120_available() or sm8x_available() or rdna4_available()):
        pytest.skip("requires SM8x, SM120, or RDNA4 route selection")
    selector = dispatch.select_route_selector(torch.empty(0, device="cuda", dtype=torch.uint16))
    assert selector is not None
    return selector


@pytest.fixture
def generator():
    if not (exact_sm120_available() or rdna4_available()):
        pytest.skip("requires RDNA4 or SM120 scoring")
    return torch.Generator(device="cuda").manual_seed(671)


@pytest.fixture
def summaries(generator):
    def make(rows, keys, *, heads=3, kv_heads=None):
        # Dense features, strided query rows and padded key-prefix views.
        query = torch.randn((2, heads, rows * 2, 136), device="cuda", generator=generator)
        primary = torch.randn(
            (2, heads if kv_heads is None else kv_heads, keys + 3, 144),
            device="cuda",
            generator=generator,
        )
        auxiliary = torch.empty_like(primary).normal_(generator=generator)
        return query[:, :, ::2, :128], primary[:, :, :keys, :128], auxiliary[:, :, :keys, :128]

    return make


# --- Mean & minmax pooling and summary tests ---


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
    actual = sparse_piper_attention(
        query,
        key,
        value,
        SparsePiperConfig((1 / 3, 2 / 3), routing="mean"),
        sparse_key_blocks=3,
        sparse_query_blocks=2,
        scale=1e-4,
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
@pytest.mark.parametrize("routing", ["mean", "minmax"])
def test_exact_score_ties_prefer_lower_key_index(routing: Literal["mean", "minmax"]) -> None:
    query = torch.zeros((1, 5 * 64, 1, 64), dtype=torch.bfloat16, device="cuda")
    key = torch.zeros_like(query)
    value = _block_indexed_values(5, 1, 64, torch.bfloat16, device="cuda")

    actual = sparse_piper_attention(
        query,
        key,
        value,
        SparsePiperConfig((0.5,), routing=routing),
        sparse_key_blocks=4,
        sparse_query_blocks=2,
        scale=1e-4,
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


@pytest.mark.parametrize("padded", [False, True])
def test_minmax_routing_matches_explicit_extrema_and_ignores_invalid_tails(padded: bool) -> None:
    generator = torch.Generator().manual_seed(641 if padded else 55)
    block_lengths = torch.tensor([64, 17, 51], dtype=torch.int32) if padded else None
    seq = 3 * 64 if padded else 2 * 64 + 17
    head_dim = 64
    query, key, value, gate = [
        torch.randn((1, seq, 2, head_dim), dtype=torch.bfloat16, generator=generator)
        for _ in range(4)
    ]
    scale = head_dim**-0.5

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
        context, q_int8, q_scale = _prepare_summary_routing_operands(
            q_s,
            k_max[:, :, :2].contiguous(),
            k_min[:, :, :2].contiguous(),
            (0.5, 1.0),
            contracts.MINMAX_ROUTING,
            backend=nv_backend.BACKEND,
        )
        prepared, _ = dispatch.prepare_quantized_sparse_piper_query(
            context, q_int8, q_scale, q_s, global_block_offset=0
        )
        assert prepared.query.routes is not None
        assert prepared.context.route_head_offsets is not None
        assert prepared.context.head_keep_blocks is not None
        summary_routes = PackedRoutes(
            indices=prepared.query.routes,
            route_head_offsets=prepared.context.route_head_offsets,
            head_keep_blocks=prepared.context.head_keep_blocks,
        )
        from_summaries = reference_sparse_piper_attention(
            query, key, value, summary_routes, sparse_key_blocks=2, scale=scale
        )
        from_sequences = reference_sparse_piper_attention(
            query,
            key,
            value,
            head_keep_ratios=(0.5, 1.0),
            sparse_key_blocks=2,
            scale=scale,
            routing="minmax",
        )
        torch.testing.assert_close(from_sequences, from_summaries, atol=0, rtol=0)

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
    config = SparsePiperConfig((1 / 4, 3 / 4, 1.0), routing="minmax")

    expected = reference_sparse_piper_attention(
        query,
        key,
        value,
        head_keep_ratios=(1 / 4, 3 / 4, 1.0),
        sparse_key_blocks=4,
        routing="minmax",
    )
    actual = sparse_piper_attention(
        query.cuda(), key.cuda(), value.cuda(), config, sparse_key_blocks=4
    )
    torch.testing.assert_close(actual.cpu().float(), expected.float(), atol=0.05, rtol=0.02)


@pytest.mark.gpu
@pytest.mark.parametrize(("routing", "seed"), [("mean", 73), ("minmax", 545)])
@pytest.mark.parametrize("head_major", [True, False])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_native_padded_summaries_match_portable_valid_prefix(
    require_native_routing: None,
    routing: Literal["mean", "minmax"],
    seed: int,
    head_major: bool,
    dtype: torch.dtype,
) -> None:
    generator = torch.Generator().manual_seed(seed)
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
        routing=routing,
        coarse_scale=scale,
        block_lengths=block_lengths,
    )
    actual = sparse_piper_coarse_residual(
        corrupted_q.cuda(),
        corrupted_k.cuda(),
        corrupted_v.cuda(),
        gate.cuda(),
        routing=routing,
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
@pytest.mark.parametrize(("routing", "seed_base"), [("mean", 74), ("minmax", 547)])
@pytest.mark.parametrize("sequence_length", [1, 32])
@pytest.mark.parametrize("head_dim", [64, 128])
def test_native_short_sequence_summaries_and_coarse_residual(
    require_native_routing: None,
    routing: Literal["mean", "minmax"],
    seed_base: int,
    sequence_length: int,
    head_dim: int,
) -> None:
    generator = torch.Generator().manual_seed(seed_base + sequence_length + head_dim)
    query, key, value, gate = (
        torch.randn((1, sequence_length, 2, head_dim), dtype=torch.bfloat16, generator=generator)
        for _ in range(4)
    )
    scale = head_dim**-0.5
    expected_residual = sparse_piper_coarse_residual(
        query, key, value, gate, routing=routing, coarse_scale=scale
    )
    actual_residual = sparse_piper_coarse_residual(
        query.cuda(), key.cuda(), value.cuda(), gate.cuda(), routing=routing, coarse_scale=scale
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
    config = SparsePiperConfig((0.25, 0.75), routing="minmax")

    query_storage[:, seq:] = 10_000
    positive_out = sparse_piper_attention(query, key, value, config, sparse_key_blocks=3)
    query_storage[:, seq:] = -10_000
    negative_out = sparse_piper_attention(query, key, value, config, sparse_key_blocks=3)

    assert torch.equal(positive_out, negative_out)


# --- Shared GPU route selection tests ---


@pytest.mark.gpu
@pytest.mark.parametrize(
    "key_blocks",
    [1, 7, 511, 512, 513, 1024, 1025, 1562, 2048, 2049, 4097, 65_536],
)
@pytest.mark.parametrize("strided", [False, True])
def test_stable_routes_match_portable_policy(route_selector, key_blocks, strided):
    generator = torch.Generator().manual_seed(546)
    storage = torch.randint(-16, 17, (2, 4, 8, key_blocks + 9), generator=generator).float()
    scores = storage[:, :, 1:7:2, :key_blocks]
    if not strided:
        scores = scores.contiguous()
    counts = [1, max(1, key_blocks // 4), max(1, key_blocks - 1), key_blocks]
    expected = _expected_routes(scores, counts, query_block_offset=2)
    # Preserve noncontiguous batch/head/query strides and a dense key prefix on GPU.
    gpu_storage = storage.cuda()
    gpu_scores = gpu_storage[:, :, 1:7:2, :key_blocks] if strided else scores.cuda()
    layout = _layout(counts, "cuda")
    actual = torch.full_like(expected, 0xA5A5, device="cuda")
    route_selector(
        gpu_scores,
        actual,
        layout.head_keep_blocks,
        layout.route_head_offsets,
        query_block_offset=2,
    )
    # Compare guard rows as well as all retained indices, including key65535.
    torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)


@pytest.mark.gpu
@pytest.mark.parametrize("pattern", ["ties", "signed_zero", "adjacent", "extremes"])
def test_fp32_ordering_and_ties_across_selector_tiles(route_selector, pattern):
    one = torch.tensor(1.0)
    if pattern == "ties":
        values = torch.tensor([-1.0, 2.0, 2.0, -1.0])
    elif pattern == "signed_zero":
        values = torch.tensor([-0.0, 0.0])
    elif pattern == "adjacent":
        next_one = torch.nextafter(one, one + 1)
        values = torch.stack((one, next_one, -one, -next_one))
    else:
        limit = torch.finfo(torch.float32)
        values = torch.tensor([-limit.max, -limit.tiny, limit.tiny, limit.max])
    scores = values.repeat(513)[:1025].expand(2, 4, 3, -1).contiguous()
    counts = [1, 511, 512, 1025]
    expected = _expected_routes(scores, counts, query_block_offset=1)
    layout = _layout(counts, "cuda")
    actual = torch.full_like(expected, 0xA5A5, device="cuda")
    route_selector(
        scores.cuda(),
        actual,
        layout.head_keep_blocks,
        layout.route_head_offsets,
        query_block_offset=1,
    )
    torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)


@pytest.mark.gpu
@pytest.mark.parametrize("query_blocks", [64, 27])
def test_h3_chunk_routes_avoid_host_readback(route_selector, monkeypatch, query_blocks):
    generator = torch.Generator(device="cuda").manual_seed(547)
    query_summary = torch.randint(
        -4, 5, (1, 56, query_blocks, 128), device="cuda", generator=generator
    ).float()
    key_summary = torch.randint(
        -4, 5, (1, 1, 1562, 128), device="cuda", generator=generator
    ).float()
    key_aux = key_summary[:, :, :0]
    ratios = (391 / 1562,) * 56
    assert SparsePiperConfig(ratios).resolve_head_keep_blocks(1562) == (391,) * 56
    scores = _fp64_scores(query_summary, key_summary, key_summary).float()
    expected = _expected_routes(scores, [391] * 56)[:, :query_blocks]
    context, q_int8, q_scale = _prepare_summary_routing_operands(
        query_summary, key_summary, key_aux, ratios, contracts.MEAN_ROUTING
    )
    # A selected route writer must not take the portable CPU-metadata or per-head-sort path.
    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "cpu", Mock(side_effect=AssertionError("host readback")))
        patch.setattr(torch.Tensor, "tolist", Mock(side_effect=AssertionError("host readback")))
        patch.setattr(torch, "argsort", Mock(side_effect=AssertionError("portable sort")))
        prepared, _ = dispatch.prepare_quantized_sparse_piper_query(
            context, q_int8, q_scale, query_summary, global_block_offset=0
        )
    assert prepared.query.routes is not None
    torch.testing.assert_close(prepared.query.routes.cpu(), expected, atol=0, rtol=0)


@pytest.mark.gpu
def test_route_selector_uses_nondefault_stream(route_selector):
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        scores = torch.randn((2, 3, 5, 1562), device="cuda")
        layout = _layout([1, 390, 1562], "cuda")
        actual = torch.empty((2, 5, layout.routes_per_query), device="cuda", dtype=torch.uint16)
        route_selector(
            scores,
            actual,
            layout.head_keep_blocks,
            layout.route_head_offsets,
            query_block_offset=0,
        )
    torch.cuda.current_stream().wait_stream(stream)
    expected = _expected_routes(scores, [1, 390, 1562])[:, :5]
    torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)


@pytest.mark.gpu
def test_route_selector_graph_replay_uses_updated_scores(route_selector):
    scores = torch.randn((1, 3, 5, 513), device="cuda")
    layout = _layout([1, 129, 513], "cuda")
    actual = torch.empty((1, 5, layout.routes_per_query), device="cuda", dtype=torch.uint16)

    def launch():
        route_selector(
            scores,
            actual,
            layout.head_keep_blocks,
            layout.route_head_offsets,
            query_block_offset=0,
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        launch()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        launch()
    for _ in range(3):
        scores.normal_()
        graph.replay()
        expected = _expected_routes(scores, [1, 129, 513])[:, :5]
        torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)


@pytest.mark.gpu
@pytest.mark.parametrize("key_blocks", [1029, 2053])
@pytest.mark.parametrize("branch", ["shift24", "shift16", "shift8", "shift0_ties", "full_keep"])
def test_radix_early_exit_branches_match_portable_policy(route_selector, key_blocks, branch):
    # Construct bit-level score patterns so the k-th boundary resolves at each shift.
    raw = torch.zeros((1, 2, 2, key_blocks), dtype=torch.int32)
    base_bits = 0x3F800000  # +1.0 in IEEE FP32
    indices = torch.arange(key_blocks, dtype=torch.int32)
    if branch == "shift24":
        # Distinct top-byte patterns isolate the top-16 bin on pass 24 (bin_count == 16).
        raw[:, :, :, :16] = 0x42000000
        raw[:, :, :, 16:] = 0x3F800000
        counts = [16, 16]
    elif branch == "shift16":
        # Shared top byte 0x3F; (key_blocks // 128) repeats of the highest bits 16..22
        # hit bin_count == rank on pass 16, while count=1 forces pass 0 index tie-breaks.
        raw[:] = base_bits | (((key_blocks - 1 - indices) & 0x7F) << 16)
        counts = [1, key_blocks // 128]
    elif branch == "shift8":
        # Identical top 16 bits; (key_blocks // 256) repeats resolve at pass 8.
        raw[:] = base_bits | (((key_blocks - 1 - indices) & 0xFF) << 8)
        counts = [key_blocks // 256, key_blocks // 256]
    elif branch == "shift0_ties":
        # Identical top 24 bits and repeated low bytes force pass 0 + index tie-breaks.
        raw[:] = base_bits | ((key_blocks - 1 - (indices % 32)) & 0xFF)
        counts = [7, 257]
    else:
        raw[:] = base_bits
        counts = [key_blocks, key_blocks]
    scores = raw.view(torch.float32)
    # Flip head 1 rows cleanly with varied magnitudes across passes when not shift0_ties.
    scores[0, 1, 1] = scores[0, 1, 1].flip(dims=(-1,))
    expected = _expected_routes(scores, counts, query_block_offset=0)[:, :2]
    layout = _layout(counts, "cuda")
    actual = torch.full((1, 2, sum(counts)), 0xA5A5, device="cuda", dtype=torch.uint16)
    route_selector(
        scores.cuda(),
        actual,
        layout.head_keep_blocks,
        layout.route_head_offsets,
        query_block_offset=0,
    )
    torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)


@pytest.mark.gpu
@pytest.mark.parametrize("key_blocks", [515, 2055])
@pytest.mark.parametrize(
    ("counts", "include_extreme"),
    [
        ([3, 3], False),
        ([3, 4], True),
        ([3, 17], False),
        ([3, 17], True),
    ],
)
def test_radix_early_exit_with_forced_tiles_and_extremes(
    route_selector, key_blocks, counts, include_extreme
):
    forced_ids = [2, 100, key_blocks - 1]
    scores = torch.randn(
        (1, 2, 2, key_blocks), dtype=torch.float32, generator=torch.Generator().manual_seed(548)
    )
    # Place +inf, +/-finfo.max, and -inf in non-forced positions so bin 0xFF splits across shifts.
    if include_extreme:
        scores[:, :, :, 0] = float("inf")
        scores[:, :, :, 1] = torch.finfo(torch.float32).max
        scores[:, :, :, 3] = -torch.finfo(torch.float32).max
        scores[:, :, :, 4] = float("-inf")
    force_ids = (
        torch.tensor(forced_ids, device="cuda", dtype=torch.int32).expand(2, -1).contiguous()
    )
    force_counts = torch.full((2,), len(forced_ids), device="cuda", dtype=torch.int32)
    force_mask = dispatch.build_force_block_bitmask(force_ids, force_counts, key_blocks)
    layout = _layout(counts, "cuda")
    actual = torch.full((1, 2, sum(counts)), 0xA5A5, device="cuda", dtype=torch.uint16)
    route_selector(
        scores.cuda(),
        actual,
        layout.head_keep_blocks,
        layout.route_head_offsets,
        query_block_offset=0,
        force_block_mask=force_mask,
    )
    expected = _expected_routes(scores, counts, force_block_mask=force_mask.cpu())[:, :2]
    torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)


# --- FP32 minmax scoring tests ---


@pytest.mark.gpu
@pytest.mark.parametrize("rows", [1, 27, 64])
@pytest.mark.parametrize("keys", [7, 513, 1562])
@pytest.mark.parametrize("scale", [None, 0.125, -0.5])
def test_scores_match_fp64_with_strides_tails_and_scaling(summaries, rows, keys, scale):
    tensors = summaries(rows, keys)
    actual = _minmax_score(*tensors, score_scale=scale)
    expected = _fp64_scores(*tensors, scale)
    assert actual.is_contiguous()
    assert actual.dtype is torch.float32
    torch.testing.assert_close(actual.double(), expected, atol=2e-5, rtol=2e-5)


@pytest.mark.gpu
@pytest.mark.parametrize("rows", [65, 128, 384, 385])
@pytest.mark.parametrize("scale", [None, 0.125, -0.5])
def test_large_query_scores_match_fp64_with_shared_kv(summaries, rows, scale):
    tensors = summaries(rows, 513, kv_heads=1)
    actual = _minmax_score(*tensors, score_scale=scale)
    torch.testing.assert_close(actual.double(), _fp64_scores(*tensors, scale), atol=2e-5, rtol=2e-5)


@pytest.mark.gpu
@pytest.mark.parametrize("rows", [384, 40], ids=["full_chunk", "final_chunk"])
def test_h56_150k_routing_chunks_match_fp64(generator, rows):
    # 150,000 tokens use 2,343 complete sparse key blocks and 2,344 query
    # blocks: six full 384-block chunks followed by one 40-block chunk.
    tensors = [
        torch.randn((1, 56, blocks, 128), device="cuda", generator=generator)
        for blocks in (rows, 2343, 2343)
    ]
    actual = _minmax_score(*tensors)
    # Keep FP64 temporaries bounded while exercising the complete target launch.
    for head in range(56):
        expected = _fp64_scores(*(tensor[:, head : head + 1] for tensor in tensors))
        torch.testing.assert_close(
            actual[:, head : head + 1].double(), expected, atol=2e-5, rtol=2e-5
        )


@pytest.mark.gpu
def test_large_query_routes_preserve_exact_ties_across_chunks(summaries):
    # B=2, H=16, K=1537 -> 196,736 B/q_block -> 64 MiB aligns to 256 blocks, so
    # 385 query blocks span two chunks (256 + 129) and test ties across the boundary.
    query, primary, auxiliary = [
        tensor.round().contiguous() for tensor in summaries(385, 1537, heads=16, kv_heads=1)
    ]
    # Repeated keys force ties with nonzero scores; zero query rows also check the
    # lower-index tie policy at both sides of the 256-row routing chunk boundary.
    primary[:, :, 1::2] = primary[:, :, :-1:2]
    auxiliary[:, :, 1::2] = auxiliary[:, :, :-1:2]
    # This duplicate pair straddles the scoring kernel's 64-key tile boundary.
    primary[:, :, 64] = primary[:, :, 63]
    auxiliary[:, :, 64] = auxiliary[:, :, 63]
    query[:, :, [0, 255, 256]] = 0
    counts = tuple((1, 257, 1537)[head % 3] for head in range(16))
    ratios = tuple(count / 1537 for count in counts)
    assert SparsePiperConfig(ratios).resolve_head_keep_blocks(1537) == counts
    context, q_int8, q_scale = _prepare_summary_routing_operands(
        query, primary, auxiliary, ratios, contracts.MINMAX_ROUTING
    )
    expected_scores = _fp64_scores(query, primary, auxiliary).cpu()
    expected_routes = torch.cat(
        [
            expected_scores[:, head]
            .argsort(dim=-1, descending=True, stable=True)[..., :count]
            .sort(dim=-1)
            .values
            for head, count in enumerate(counts)
        ],
        dim=-1,
    )
    with capture_triton_launches() as launched:
        actual, _ = dispatch.prepare_quantized_sparse_piper_query(
            context, q_int8, q_scale, query, global_block_offset=0
        )

    assert actual.query.routes is not None
    score_launches = [name for name in launched if "minmax_scores" in name]
    torch.testing.assert_close(actual.query.routes.cpu().long(), expected_routes, atol=0, rtol=0)
    assert len(score_launches) == 2
    lower_indices = torch.cat([torch.arange(count) for count in counts])
    torch.testing.assert_close(expected_routes[0, [0, 255, 256]], lower_indices.expand(3, -1))


@pytest.mark.gpu
def test_minmax_scoring_uses_the_shared_keyword_contract(summaries):
    query, primary, auxiliary = summaries(27, 513)
    actual = _minmax_score(query, primary, auxiliary, score_scale=-0.5)
    expected = _fp64_scores(query, primary, auxiliary, -0.5)
    torch.testing.assert_close(actual.double(), expected, atol=2e-5, rtol=2e-5)


@pytest.mark.gpu
def test_scores_support_unaligned_feature_views(generator):
    tensors = [
        torch.randn((2, 3, rows, width), device="cuda", generator=generator)[..., 1:129]
        for rows, width in [(27, 137), (513, 139), (513, 141)]
    ]
    assert all(tensor.data_ptr() % 16 != 0 for tensor in tensors)
    actual = _minmax_score(*tensors)
    torch.testing.assert_close(actual.double(), _fp64_scores(*tensors), atol=2e-5, rtol=2e-5)


@pytest.mark.gpu
@pytest.mark.parametrize("scale", [None, 0.125])
@pytest.mark.parametrize(("rows", "heads"), [(64, 56), (384, 3)])
def test_scores_bypass_torch_gemms_and_match_exact_integer_products(
    summaries, monkeypatch, scale, rows, heads
):
    tensors = [tensor.round() for tensor in summaries(rows, 1562, heads=heads)]
    expected = _fp64_scores(*tensors, scale).float()
    with monkeypatch.context() as patch:
        patch.setattr(torch, "bmm", Mock(side_effect=AssertionError("unfused scoring")))
        patch.setattr(torch, "baddbmm", Mock(side_effect=AssertionError("unfused scoring")))
        actual = _minmax_score(*tensors, score_scale=scale)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("query_scale", "key_scale"),
    [(1e20, 1e-20), (1e-20, 1e20), (torch.finfo(torch.float32).max, 1e-37)],
)
def test_scores_preserve_finite_fp32_range(summaries, generator, query_scale, key_scale):
    query, primary, auxiliary = summaries(27, 513)
    query.uniform_(-1, 1, generator=generator).mul_(query_scale)
    primary.uniform_(-1, 1, generator=generator).mul_(key_scale)
    auxiliary.uniform_(-1, 1, generator=generator).mul_(key_scale)
    actual = _minmax_score(query, primary, auxiliary)
    expected = _fp64_scores(query, primary, auxiliary)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual.double(), expected, atol=1e-4, rtol=2e-5)


@pytest.mark.gpu
def test_scores_propagate_nan(summaries):
    query, primary, auxiliary = summaries(1, 7)
    auxiliary[:, :, 0, 0] = float("nan")
    actual = _minmax_score(query, primary, auxiliary)
    expected = _fp64_scores(query, primary, auxiliary)
    torch.testing.assert_close(actual.double(), expected, atol=2e-5, rtol=2e-5, equal_nan=True)


@pytest.mark.gpu
@pytest.mark.parametrize("rows", [64, 384])
def test_scores_use_nondefault_stream_without_extra_score_storage(summaries, rows):
    tensors = summaries(rows, 1562)
    scorer = dispatch.select_minmax_scores(*tensors)
    assert scorer is not None
    torch.cuda.synchronize()
    allocated = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        actual = scorer(*tensors)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    # The only allocator-backed temporary is the returned score matrix. Large
    # requests may reuse a block rounded to the allocator's 2 MiB granularity.
    output_bytes = actual.numel() * actual.element_size()
    allocation_limit = output_bytes + 512
    if output_bytes >= 10 * 1024**2:
        allocation_quantum = 2 * 1024**2
        allocation_limit = (
            (output_bytes + allocation_quantum - 1) // allocation_quantum * allocation_quantum
        )
    assert torch.cuda.max_memory_allocated() - allocated <= allocation_limit
    torch.testing.assert_close(actual.double(), _fp64_scores(*tensors), atol=2e-5, rtol=2e-5)


@pytest.mark.gpu
@pytest.mark.parametrize("rows", [27, 384])
def test_scores_graph_replay_uses_updated_summaries(summaries, generator, rows):
    tensors = summaries(rows, 513)
    scorer = dispatch.select_minmax_scores(*tensors)
    assert scorer is not None
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        scorer(*tensors)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        actual = scorer(*tensors)
    for _ in range(3):
        tensors[0].normal_(generator=generator)
        graph.replay()
        torch.testing.assert_close(actual.double(), _fp64_scores(*tensors), atol=2e-5, rtol=2e-5)


@pytest.mark.gpu
def test_workspace_chunking_collapses_small_shapes_and_bounds_long_context_vram(
    summaries, generator
):
    # 1. Small score footprint (~4.7 MiB) runs in a single launch without splitting at 384.
    small_q, small_p, small_a = (
        tensor.contiguous() for tensor in summaries(385, 513, heads=3, kv_heads=1)
    )
    small_ctx, small_q_int8, small_q_scale = _prepare_summary_routing_operands(
        small_q, small_p, small_a, [0.25] * 3, contracts.MINMAX_ROUTING
    )
    with capture_triton_launches() as small_launched:
        dispatch.prepare_quantized_sparse_piper_query(
            small_ctx, small_q_int8, small_q_scale, small_q, global_block_offset=0
        )
    assert sum("minmax_scores" in name for name in small_launched) == 1

    # 2. Long context (B=1, H=32, Q=256, K=8048) bounds score workspace <= 64 MiB and frees
    # each score chunk before allocating the next (chunk=64 -> 4 launches).
    long_q = torch.randn((1, 32, 256, 128), device="cuda", generator=generator)
    long_p = torch.randn((1, 8, 8048, 128), device="cuda", generator=generator)
    long_a = torch.randn((1, 8, 8048, 128), device="cuda", generator=generator)
    long_ctx, long_q_int8, long_q_scale = _prepare_summary_routing_operands(
        long_q, long_p, long_a, [0.125] * 32, contracts.MINMAX_ROUTING
    )
    # Warm up Triton compilation before measuring peak memory.
    dispatch.prepare_quantized_sparse_piper_query(
        long_ctx, long_q_int8, long_q_scale, long_q, global_block_offset=0
    )
    torch.cuda.synchronize()
    base_bytes = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    with capture_triton_launches() as long_launched:
        prepared, _ = dispatch.prepare_quantized_sparse_piper_query(
            long_ctx, long_q_int8, long_q_scale, long_q, global_block_offset=0
        )
    torch.cuda.synchronize()
    assert prepared.query.routes is not None
    peak_delta = torch.cuda.max_memory_allocated() - base_bytes
    routes_bytes = prepared.query.routes.numel() * prepared.query.routes.element_size()
    assert sum("minmax_scores" in name for name in long_launched) == 4
    # Peak delta = routes + one <=64 MiB score chunk (plus allocator block rounding).
    assert peak_delta <= routes_bytes + 64 * 1024 * 1024 + 8 * 1024 * 1024
