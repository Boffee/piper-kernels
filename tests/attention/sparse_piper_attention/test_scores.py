"""RDNA4 and SM120 minmax scoring stay FP32 and share the routing-score contract."""

from unittest.mock import Mock

import pytest
import torch
from _accelerators import exact_sm120_available, rdna4_available

from piper_kernels.attention._sparse_piper import (
    _budget,
    _contracts,
    _routing,
)

pytestmark = pytest.mark.gpu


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


def _fp64_scores(query, primary, auxiliary, scale=None):
    query_heads_per_kv_head = query.shape[1] // primary.shape[1]
    primary = primary.repeat_interleave(query_heads_per_kv_head, dim=1)
    auxiliary = auxiliary.repeat_interleave(query_heads_per_kv_head, dim=1)
    left = query.double() @ primary.double().transpose(-1, -2)
    right = query.double() @ auxiliary.double().transpose(-1, -2)
    if scale is not None:
        left, right = left * scale, right * scale
    return torch.maximum(left, right)


@pytest.mark.parametrize("rows", [1, 27, 64])
@pytest.mark.parametrize("keys", [7, 513, 1562])
@pytest.mark.parametrize("scale", [None, 0.125, -0.5])
def test_scores_match_fp64_with_strides_tails_and_scaling(summaries, rows, keys, scale):
    tensors = summaries(rows, keys)
    actual = _routing.routing_scores(*tensors, _contracts._MINMAX_ROUTING, score_scale=scale)
    expected = _fp64_scores(*tensors, scale)
    assert actual.is_contiguous()
    assert actual.dtype is torch.float32
    torch.testing.assert_close(actual.double(), expected, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("rows", [65, 128, 384, 385])
@pytest.mark.parametrize("scale", [None, 0.125, -0.5])
def test_large_query_scores_match_fp64_with_shared_kv(summaries, rows, scale):
    tensors = summaries(rows, 513, kv_heads=1)
    actual = _routing.routing_scores(*tensors, _contracts._MINMAX_ROUTING, score_scale=scale)
    torch.testing.assert_close(actual.double(), _fp64_scores(*tensors, scale), atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("rows", [384, 40], ids=["full_chunk", "final_chunk"])
def test_h56_150k_routing_chunks_match_fp64(generator, rows):
    # 150,000 tokens use 2,343 complete sparse key blocks and 2,344 query
    # blocks: six full 384-block chunks followed by one 40-block chunk.
    tensors = [
        torch.randn((1, 56, blocks, 128), device="cuda", generator=generator)
        for blocks in (rows, 2343, 2343)
    ]
    actual = _routing.routing_scores(*tensors, _contracts._MINMAX_ROUTING)
    # Keep FP64 temporaries bounded while exercising the complete target launch.
    for head in range(56):
        expected = _fp64_scores(*(tensor[:, head : head + 1] for tensor in tensors))
        torch.testing.assert_close(
            actual[:, head : head + 1].double(), expected, atol=2e-5, rtol=2e-5
        )


def test_large_query_routes_preserve_exact_ties_across_chunks(summaries):
    import triton  # noqa: PLC0415 - GPU-only launch hook keeps CPU collection Triton-free

    # B=2, H=16, K=1537 -> 196,736 B/q_block -> 64 MiB aligns to 256 blocks, so
    # 385 query blocks span two chunks (256 + 129) and test ties across the boundary.
    query, primary, auxiliary = [
        tensor.round() for tensor in summaries(385, 1537, heads=16, kv_heads=1)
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
    layout = _budget._resolve_route_layout(
        _budget._normalize_head_keep_ratios(tuple(count / 1537 for count in counts)),
        1537,
        query.device,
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
    score_launches: list[str] = []

    def _record_launch(metadata) -> None:
        data = metadata.get()
        if isinstance(data, dict) and "minmax_scores" in str(data.get("name", "")):
            score_launches.append(str(data["name"]))

    triton.knobs.runtime.launch_enter_hook.add(_record_launch)
    try:
        actual = _routing.packed_routes_from_summaries(
            query, primary, auxiliary, layout, _contracts._MINMAX_ROUTING
        )
    finally:
        triton.knobs.runtime.launch_enter_hook.remove(_record_launch)

    torch.testing.assert_close(actual.indices.cpu().long(), expected_routes, atol=0, rtol=0)
    assert len(score_launches) == 2
    lower_indices = torch.cat([torch.arange(count) for count in counts])
    torch.testing.assert_close(expected_routes[0, [0, 255, 256]], lower_indices.expand(3, -1))


def test_minmax_scoring_uses_the_shared_keyword_contract(summaries):
    query, primary, auxiliary = summaries(27, 513)
    actual = _routing.routing_scores(
        query, primary, auxiliary, _contracts._MINMAX_ROUTING, score_scale=-0.5
    )
    expected = _fp64_scores(query, primary, auxiliary, -0.5)
    torch.testing.assert_close(actual.double(), expected, atol=2e-5, rtol=2e-5)


def test_scores_support_unaligned_feature_views(generator):
    tensors = [
        torch.randn((2, 3, rows, width), device="cuda", generator=generator)[..., 1:129]
        for rows, width in [(27, 137), (513, 139), (513, 141)]
    ]
    assert all(tensor.data_ptr() % 16 != 0 for tensor in tensors)
    actual = _routing.routing_scores(*tensors, _contracts._MINMAX_ROUTING)
    torch.testing.assert_close(actual.double(), _fp64_scores(*tensors), atol=2e-5, rtol=2e-5)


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
        actual = _routing.routing_scores(*tensors, _contracts._MINMAX_ROUTING, score_scale=scale)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize(
    ("query_scale", "key_scale"),
    [(1e20, 1e-20), (1e-20, 1e20), (torch.finfo(torch.float32).max, 1e-37)],
)
def test_scores_preserve_finite_fp32_range(summaries, generator, query_scale, key_scale):
    query, primary, auxiliary = summaries(27, 513)
    query.uniform_(-1, 1, generator=generator).mul_(query_scale)
    primary.uniform_(-1, 1, generator=generator).mul_(key_scale)
    auxiliary.uniform_(-1, 1, generator=generator).mul_(key_scale)
    actual = _routing.routing_scores(query, primary, auxiliary, _contracts._MINMAX_ROUTING)
    expected = _fp64_scores(query, primary, auxiliary)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual.double(), expected, atol=1e-4, rtol=2e-5)


def test_scores_propagate_nan(summaries):
    query, primary, auxiliary = summaries(1, 7)
    auxiliary[:, :, 0, 0] = float("nan")
    actual = _routing.routing_scores(query, primary, auxiliary, _contracts._MINMAX_ROUTING)
    expected = _fp64_scores(query, primary, auxiliary)
    torch.testing.assert_close(actual.double(), expected, atol=2e-5, rtol=2e-5, equal_nan=True)


@pytest.mark.parametrize("rows", [64, 384])
def test_scores_use_nondefault_stream_without_extra_score_storage(summaries, rows):
    tensors = summaries(rows, 1562)
    torch.cuda.synchronize()
    allocated = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        actual = _routing.routing_scores(*tensors, _contracts._MINMAX_ROUTING)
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


@pytest.mark.parametrize("rows", [27, 384])
def test_scores_graph_replay_uses_updated_summaries(summaries, generator, rows):
    tensors = summaries(rows, 513)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        _routing.routing_scores(*tensors, _contracts._MINMAX_ROUTING)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        actual = _routing.routing_scores(*tensors, _contracts._MINMAX_ROUTING)
    for _ in range(3):
        tensors[0].normal_(generator=generator)
        graph.replay()
        torch.testing.assert_close(actual.double(), _fp64_scores(*tensors), atol=2e-5, rtol=2e-5)


def test_workspace_chunking_collapses_small_shapes_and_bounds_long_context_vram(
    summaries, generator
):
    import triton  # noqa: PLC0415 - GPU-only launch hook keeps CPU collection Triton-free

    # 1. Small score footprint (~4.7 MiB) runs in a single launch without splitting at 384.
    small_q, small_p, small_a = (
        tensor.contiguous() for tensor in summaries(385, 513, heads=3, kv_heads=1)
    )
    small_layout = _budget._resolve_route_layout(
        _budget._normalize_head_keep_ratios([0.25] * 3), 513, small_q.device
    )
    launches: list[str] = []

    def _record_launch(metadata) -> None:
        data = metadata.get()
        if isinstance(data, dict) and "minmax_scores" in str(data.get("name", "")):
            launches.append(str(data["name"]))

    triton.knobs.runtime.launch_enter_hook.add(_record_launch)
    try:
        _routing.packed_routes_from_summaries(
            small_q, small_p, small_a, small_layout, _contracts._MINMAX_ROUTING
        )
    finally:
        triton.knobs.runtime.launch_enter_hook.remove(_record_launch)
    assert len(launches) == 1

    # 2. Long context (B=1, H=32, Q=256, K=8048) bounds score workspace <= 64 MiB and frees
    # each score chunk before allocating the next (chunk=64 -> 4 launches).
    long_q = torch.randn((1, 32, 256, 128), device="cuda", generator=generator)
    long_p = torch.randn((1, 8, 8048, 128), device="cuda", generator=generator)
    long_a = torch.randn((1, 8, 8048, 128), device="cuda", generator=generator)
    long_layout = _budget._resolve_route_layout(
        _budget._normalize_head_keep_ratios([0.125] * 32), 8048, long_q.device
    )
    # Warm up Triton compilation before measuring peak memory.
    _routing.packed_routes_from_summaries(
        long_q, long_p, long_a, long_layout, _contracts._MINMAX_ROUTING
    )
    torch.cuda.synchronize()
    launches.clear()
    base_bytes = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    triton.knobs.runtime.launch_enter_hook.add(_record_launch)
    try:
        routes = _routing.packed_routes_from_summaries(
            long_q, long_p, long_a, long_layout, _contracts._MINMAX_ROUTING
        )
    finally:
        triton.knobs.runtime.launch_enter_hook.remove(_record_launch)
    torch.cuda.synchronize()
    peak_delta = torch.cuda.max_memory_allocated() - base_bytes
    routes_bytes = routes.indices.numel() * routes.indices.element_size()
    assert len(launches) == 4
    # Peak delta = routes + one <=64 MiB score chunk (plus allocator block rounding).
    assert peak_delta <= routes_bytes + _routing._SCORE_WORKSPACE_BYTES + 8 * 1024 * 1024
