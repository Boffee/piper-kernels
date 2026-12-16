"""Skip-dense routing, forced-block budgets, and full-keep routing mode tests."""

import pytest
import torch
from _accelerators import forbid_triton_driver, sparse_piper_native_available
from _triton_inspection import capture_triton_launch_metadata, capture_triton_launches
from torch.utils._python_dispatch import TorchDispatchMode

from piper_kernels.attention import (
    SparsePiperConfig,
    sparse_piper_attention,
    sparse_piper_coarse_residual,
)
from piper_kernels.attention._sparse_piper import (
    _budget,
    _routing,
    contracts,
    dispatch,
)
from piper_kernels.attention._sparse_piper.reference import (
    coarse_attention,
    reference_sparse_piper_attention,
)
from piper_kernels.attention._sparse_piper.validation import validate_force_blocks

_requires_native = pytest.mark.skipif(
    not sparse_piper_native_available(),
    reason="requires native sparse attention",
)

_SELECTION_OPS = frozenset(
    {
        torch.ops.aten.topk.default,
        torch.ops.aten.sort.default,
        torch.ops.aten.sort.stable,
        torch.ops.aten.argsort.default,
        torch.ops.aten.argsort.stable,
    }
)
_SCORE_AND_SUMMARY_OPS = _SELECTION_OPS | frozenset(
    {
        torch.ops.aten.mm.default,
        torch.ops.aten.bmm.default,
        torch.ops.aten.matmul.default,
        torch.ops.aten.baddbmm.default,
        torch.ops.aten.mean.dim,
        torch.ops.aten.amax.default,
        torch.ops.aten.amin.default,
    }
)


class _EmptyRoutesOnly(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        assert func is torch.ops.aten.empty.memory_format, (
            f"skip_dense_routing executed unexpected op {func}"
        )
        return func(*args, **(kwargs or {}))


class _ForbidRoutingOps(TorchDispatchMode):
    def __init__(
        self,
        forbidden_ops: frozenset[object],
        *,
        forbidden_fp32_4d_dims: tuple[int, ...] = (),
    ) -> None:
        self._forbidden_ops = forbidden_ops
        self._forbidden_fp32_4d_dims = forbidden_fp32_4d_dims

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        assert func not in self._forbidden_ops, f"full keep ran routing/selection op {func}"
        result = func(*args, **(kwargs or {}))
        if (
            isinstance(result, torch.Tensor)
            and func in (torch.ops.aten.empty.memory_format, torch.ops.aten.new_empty.default)
            and result.dtype is torch.float32
            and result.ndim == 4
            and result.shape[:2] == (1, 2)
            and result.shape[3] in self._forbidden_fp32_4d_dims
        ):
            raise AssertionError(
                f"full keep allocated routing summary/score buffer {tuple(result.shape)}"
            )
        return result


def _resolve_layout(ratios, sparse_key_blocks: int, device: torch.device):
    return _budget._resolve_route_layout(
        _budget._normalize_head_keep_ratios(ratios), sparse_key_blocks, device
    )


def _forced_layout(counts: list[int], device: torch.device) -> _budget._ResolvedRouteLayout:
    offsets = [0]
    for count in counts:
        offsets.append(offsets[-1] + count)
    return _budget._ResolvedRouteLayout(
        torch.tensor(counts, dtype=torch.int32, device=device),
        torch.tensor(offsets, dtype=torch.int32, device=device),
        offsets[-1],
        tuple(counts),
        tuple(offsets),
    )


def _oracle(
    scores: torch.Tensor, ids: torch.Tensor, counts: torch.Tensor, budgets: list[int]
) -> torch.Tensor:
    batch, heads, queries, keys = scores.shape
    result = torch.empty((batch, queries, sum(budgets)), dtype=torch.uint16)
    for b in range(batch):
        for q in range(queries):
            forced = set(ids[q, : counts[q]].tolist())
            cursor = 0
            for h in range(heads):
                others = sorted(
                    (k for k in range(keys) if k not in forced),
                    key=lambda k: (-float(scores[b, h, q, k]), k),
                )
                selected = sorted(forced | set(others[: budgets[h] - len(forced)]))
                result[b, q, cursor : cursor + budgets[h]] = torch.tensor(
                    selected, dtype=torch.uint16
                )
                cursor += budgets[h]
    return result


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def force_device(request):
    if request.param == "cuda" and not sparse_piper_native_available():
        pytest.skip("requires native sparse attention")
    return torch.device("cuda", 0) if request.param == "cuda" else torch.device("cpu")


# --- Skip-dense routing tests ---


@pytest.mark.parametrize("routing_mode", [contracts.MINMAX_ROUTING, contracts.MEAN_ROUTING])
def test_skip_dense_routing_skips_summaries_and_scores(routing_mode):
    query = torch.randn(2, 3, 193, 64)
    key = torch.randn(2, 3, 192, 64)
    layout = _resolve_layout([0.999] * 3, 3, query.device)
    with _EmptyRoutesOnly():
        result = _routing.packed_routes_from_sequences(
            query, key, layout, routing_mode, skip_dense_routing=True
        )
    assert result.indices.shape == (2, 4, 0)


def test_skip_dense_routing_preserves_coarse_output():
    query = torch.randn(1, 2, 4, 64)
    key = torch.randn(1, 2, 3, 64)
    value = torch.randn(1, 2, 3, 64)
    layout = _resolve_layout([1.0] * 2, 2, query.device)
    result = _routing.packed_routes_and_coarse_from_summaries(
        query,
        key,
        key[:, :, :0],
        value,
        layout,
        sparse_key_blocks=2,
        coarse_scale=0.125,
        routing_mode=contracts.MEAN_ROUTING,
        skip_dense_routing=True,
    )
    expected = torch.softmax((query @ key.mT) * 0.125, dim=-1) @ value
    torch.testing.assert_close(result.coarse_output, expected)
    assert result.routes.indices.shape == (1, 4, 0)


@pytest.mark.parametrize("head_dim", [64, 128])
def test_skip_dense_routing_matches_portable_reference(head_dim):
    operands = [torch.randn(1, 2, 193, head_dim, dtype=torch.bfloat16) for _ in range(3)]
    query, key, _ = operands
    layout = _resolve_layout([1.0, 1.0], 3, query.device)
    outputs = []
    for skip_dense_routing in (False, True):
        routes = _routing.packed_routes_from_sequences(
            query,
            key[:, :, :192],
            layout,
            contracts.MINMAX_ROUTING,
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
    assert _routing._select_score_chunk_blocks(q, k, k_empty, contracts.MEAN_ROUTING) == 1024
    # Unfused minmax: 128 KiB / block -> 512 blocks (aligned multiple of 128).
    assert _routing._select_score_chunk_blocks(q, k, k, contracts.MINMAX_ROUTING) == 512
    # Mean + coarse probabilities: 128 KiB / block -> 512 blocks.
    assert (
        _routing._select_score_chunk_blocks(
            q, k, k_empty, contracts.MEAN_ROUTING, include_probabilities=True
        )
        == 512
    )
    # Unfused minmax + coarse probabilities: 3 matrices (192 KiB / block) -> 341 -> aligned 256.
    assert (
        _routing._select_score_chunk_blocks(
            q, k, k, contracts.MINMAX_ROUTING, include_probabilities=True
        )
        == 256
    )

    # Large K_blocks (8048) aligns down to 64 (mean) / 32 (unfused minmax).
    k_long = torch.empty((1, 8, 8048, 128), device="meta", dtype=torch.float32)
    assert _routing._select_score_chunk_blocks(q, k_long, k_empty, contracts.MEAN_ROUTING) == 64
    assert _routing._select_score_chunk_blocks(q, k_long, k_long, contracts.MINMAX_ROUTING) == 32

    # Extreme budget clamps cleanly to >= 1 block, and empty batches avoid division by zero.
    assert (
        _routing._select_score_chunk_blocks(
            q, k_long, k_long, contracts.MINMAX_ROUTING, workspace_bytes=1024
        )
        == 1
    )
    q_empty_batch = torch.empty((0, 1, 2, 4), device="meta", dtype=torch.float32)
    k_empty_batch = torch.empty((0, 1, 2, 4), device="meta", dtype=torch.float32)
    assert (
        _routing._select_score_chunk_blocks(
            q_empty_batch, k_empty_batch, k_empty_batch[:, :, :0], contracts.MEAN_ROUTING
        )
        == 2
    )


# --- Forced-block routing tests ---


@pytest.mark.parametrize("ties", [False, True])
@pytest.mark.parametrize("num_key_blocks", [65, 513])
def test_forced_routes_keep_exact_budget_and_scores(force_device, ties, num_key_blocks):
    budgets = [3, 17, num_key_blocks]
    scores = torch.randint(
        -5, 6, (2, 3, 6, num_key_blocks), generator=torch.Generator().manual_seed(83)
    ).float()
    if ties:
        scores.zero_()
    # Cover both membership-word boundaries and the selector's 512-key tile boundary.
    last_key = num_key_blocks - 1
    ids = torch.tensor(
        [[last_key, 31, 32, -999], [32, 0, last_key, -999], [31, 32, last_key, -999]] * 2,
        dtype=torch.int32,
    )
    counts = torch.tensor([0, 1, 3, 2, 3, 0], dtype=torch.int32)
    expected = _oracle(scores, ids, counts, budgets)
    builder = _routing.PackedRouteBuilder(
        _forced_layout(budgets, force_device),
        batch=2,
        heads=3,
        query_blocks=6,
        sparse_key_blocks=num_key_blocks,
        device=force_device,
        force_block_mask=dispatch.build_force_block_bitmask(
            ids.to(force_device), counts.to(force_device), num_key_blocks
        ),
    )
    actual_scores = scores.to(force_device)
    for start, stop in ((0, 2), (2, 6)):
        builder.write(actual_scores[:, :, start:stop], query_block_offset=start)
    torch.testing.assert_close(builder.routes.indices.cpu(), expected, atol=0, rtol=0)
    torch.testing.assert_close(actual_scores.cpu(), scores, atol=0, rtol=0)


def test_forced_routes_leave_coarse_attention_unchanged(force_device):
    scores = torch.randn(1, 2, 4, 9, device=force_device)
    values = torch.randn(1, 2, 9, 64, device=force_device)
    ids = torch.tensor([[7, 6]] * 4, device=force_device, dtype=torch.int32)
    counts = torch.full((4,), 2, dtype=torch.int32, device=force_device)
    expected = coarse_attention(scores.clone(), values)
    builder = _routing.PackedRouteAndCoarseBuilder(
        _forced_layout([2, 4], force_device),
        values,
        batch=1,
        heads=2,
        query_blocks=4,
        sparse_key_blocks=8,
        device=force_device,
        force_block_mask=dispatch.build_force_block_bitmask(ids, counts, 8),
    )
    builder.write(scores, query_block_offset=0)
    result = builder.finish()
    torch.testing.assert_close(result.coarse_output, expected, atol=0, rtol=0)
    assert set(result.routes.indices[0, 0, :2].cpu().tolist()) == {6, 7}


@pytest.mark.gpu
@_requires_native
@pytest.mark.parametrize("routing", ["mean", "minmax"])
def test_public_forced_routes_and_dense_query_suffix(routing):
    device = torch.device("cuda", 0)
    q = torch.zeros(1, 9 * 64, 2, 64, device=device, dtype=torch.bfloat16)
    v = (
        torch.arange(9, device=device)
        .repeat_interleave(64)[None, :, None, None]
        .expand_as(q)
        .contiguous()
        .to(q.dtype)
    )
    ids = torch.full((9, 1), 7, dtype=torch.int32, device=device)
    counts = torch.ones(9, dtype=torch.int32, device=device)
    config = SparsePiperConfig((0.25, 0.5), routing=routing)
    result = sparse_piper_attention(
        q,
        q,
        v,
        config,
        sparse_key_blocks=8,
        sparse_query_blocks=8,
        force_block_indices=ids,
        force_block_counts=counts,
    )
    expected = torch.tensor([(7 + 0 + 8) / 3, (7 + 0 + 1 + 2 + 8) / 5], device=device)
    torch.testing.assert_close(
        result[0, : 8 * 64, :, 0].float(), expected[None, :].expand(8 * 64, 2), atol=0.04, rtol=0
    )
    torch.testing.assert_close(
        result[:, 8 * 64 :], torch.full_like(result[:, 8 * 64 :], 4), atol=0.04, rtol=0
    )


@pytest.mark.gpu
@_requires_native
def test_changing_forced_data_reuses_one_compiled_graph():
    device = torch.device("cuda", 0)
    config = SparsePiperConfig((0.25,))
    q = torch.zeros(1, 8 * 64, 1, 64, device=device)
    v = (
        torch.arange(8, device=device)
        .repeat_interleave(64)[None, :, None, None]
        .expand_as(q)
        .contiguous()
        .float()
    )
    ids = torch.zeros((8, 2), dtype=torch.int32, device=device)
    counts = torch.zeros(8, dtype=torch.int32, device=device)
    graphs = []

    def backend(gm, _inputs):
        graphs.append(gm)
        return gm.forward

    compiled = torch.compile(sparse_piper_attention, backend=backend, fullgraph=True)
    for active, first, second in ((0, 7, 6), (1, 7, 6), (2, 7, 6), (1, 4, 3)):
        ids[:, 0], ids[:, 1] = first, second
        counts.fill_(active)
        actual = compiled(
            q, q, v, config, sparse_key_blocks=8, force_block_indices=ids, force_block_counts=counts
        )
        expected = sparse_piper_attention(
            q, q, v, config, sparse_key_blocks=8, force_block_indices=ids, force_block_counts=counts
        )
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert len(graphs) == 1


@pytest.mark.gpu
@_requires_native
@pytest.mark.parametrize("routing", ["mean", "minmax"])
@pytest.mark.parametrize("ratio", [0.34, 1.0])
def test_empty_forces_and_full_keep_match_baseline_with_gqa(routing, ratio):
    device = torch.device("cuda", 0)
    q = torch.randn(1, 193, 2, 64, device=device, dtype=torch.bfloat16)
    k = torch.randn(1, 193, 1, 64, device=device, dtype=torch.bfloat16)
    v = torch.randn_like(k)
    ids = torch.full((4, 2), -999, dtype=torch.int32, device=device)
    counts = torch.zeros(4, dtype=torch.int32, device=device)
    if ratio == 1:
        ids[:, 0] = 2
        counts.fill_(1)
    config = SparsePiperConfig((ratio, ratio), routing=routing)
    expected = sparse_piper_attention(q, k, v, config, sparse_key_blocks=3)
    actual = sparse_piper_attention(
        q, k, v, config, sparse_key_blocks=3, force_block_indices=ids, force_block_counts=counts
    )
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("mistake", ["missing", "dtype", "shape", "stride"])
def test_forced_metadata_is_validated(mistake):
    ids = torch.zeros((4, 2), dtype=torch.int32)
    counts = torch.ones(4, dtype=torch.int32)
    if mistake == "missing":
        counts = None
    elif mistake == "dtype":
        ids = ids.long()
    elif mistake == "shape":
        ids = ids[:3]
    else:
        ids = torch.zeros((4, 4), dtype=torch.int32)[:, ::2]
    with pytest.raises(ValueError, match="force"):
        validate_force_blocks(ids, counts, query_blocks=4, device=torch.device("cpu"))


@pytest.mark.gpu
@_requires_native
def test_graph_replay_reads_mutated_forced_ids_and_counts():
    device = torch.device("cuda", 0)
    num_key_blocks = 65
    total_blocks = num_key_blocks + 1
    q = torch.zeros((1, total_blocks * 64, 2, 64), device=device, dtype=torch.bfloat16)
    k = torch.zeros_like(q)
    # Monotone key feature gives deterministic score rank without quadratic scaling.
    k[..., 0] = (
        torch.arange(total_blocks, device=device, dtype=torch.bfloat16)
        .repeat_interleave(64)[None, :, None]
        .expand(1, total_blocks * 64, 2)
    )
    q[..., 0] = 1.0
    v = (
        torch.arange(total_blocks, device=device, dtype=torch.bfloat16)
        .repeat_interleave(64)[None, :, None, None]
        .expand_as(q)
        .contiguous()
    )
    ids = torch.tensor([[0, 31, 32]] * total_blocks, device=device, dtype=torch.int32)
    counts = torch.ones(total_blocks, device=device, dtype=torch.int32)
    config = SparsePiperConfig((3 / 65, 17 / 65), routing="mean")

    def run():
        return sparse_piper_attention(
            q,
            k,
            v,
            config,
            sparse_key_blocks=num_key_blocks,
            sparse_query_blocks=4,
            scale=1e-4,
            force_block_indices=ids,
            force_block_counts=counts,
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with capture_triton_launch_metadata() as records:
        with torch.cuda.stream(stream):
            run()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            output = run()
        for active, first in ((0, 1), (3, 2), (1, 64)):
            ids[:4, 0] = first
            counts[:4].fill_(active)
            graph.replay()
            expected = run()
            torch.testing.assert_close(output, expected, atol=0, rtol=0)
    for name in (
        "sparse_piper_scatter_force_block_bits_kernel",
        "sparse_piper_single_load_radix_select_packed_routes_kernel",
    ):
        functions = [info["function"] for info in records if info.get("name") == name]
        assert len(functions) >= 4, (name, functions)
        assert len(set(functions)) == 1, (name, functions)


# --- Full-keep routing bypass tests ---


@pytest.mark.parametrize("routing", ["minmax", "mean"])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("ratio", [0.999, 1.0])
def test_full_keep_cpu_routing_skips_selection_and_emits_canonical_routes(routing, head_dim, ratio):
    torch.manual_seed(701)
    query = torch.randn(1, 2, 193, head_dim, dtype=torch.bfloat16)
    key = torch.randn(1, 2, 192, head_dim, dtype=torch.bfloat16)
    full_keep = SparsePiperConfig((ratio, ratio), routing=routing)
    assert full_keep.resolve_head_keep_blocks(3) == (3, 3)

    layout = _resolve_layout((ratio, ratio), 3, query.device)
    with (
        forbid_triton_driver("CPU full-keep routing invoked GPU kernels"),
        _ForbidRoutingOps(_SELECTION_OPS),
    ):
        routes = _routing.packed_routes_from_sequences(query, key, layout, full_keep._routing_mode)
    expected = torch.tensor([0, 1, 2] * 2, dtype=torch.uint16).expand(1, 4, 6)
    torch.testing.assert_close(routes.indices, expected, atol=0, rtol=0)


@pytest.mark.parametrize("head_dim", [64, 128])
def test_full_keep_preserves_coarse_scores_and_output(head_dim):
    query = torch.randn(1, 2, 4, head_dim)
    key = torch.randn(1, 2, 3, head_dim)
    value = torch.randn(1, 2, 3, head_dim)
    layout = _resolve_layout([1.0] * 2, 2, query.device)
    with _ForbidRoutingOps(_SELECTION_OPS):
        result = _routing.packed_routes_and_coarse_from_summaries(
            query,
            key,
            key[:, :, :0],
            value,
            layout,
            sparse_key_blocks=2,
            coarse_scale=0.125,
            routing_mode=contracts.MEAN_ROUTING,
        )
    expected = torch.softmax((query @ key.mT) * 0.125, dim=-1) @ value
    torch.testing.assert_close(result.coarse_output, expected)
    expected_routes = torch.tensor([0, 1] * 2, dtype=torch.uint16).expand(1, 4, 4)
    torch.testing.assert_close(result.routes.indices, expected_routes, atol=0, rtol=0)


@pytest.mark.parametrize("head_dim", [64, 128])
def test_full_keep_preserves_coarse_residual_without_selection(head_dim):
    torch.manual_seed(702)
    shape = (1, 192, 2, head_dim)
    query, key, value, coarse_gate = [torch.randn(shape, dtype=torch.bfloat16) for _ in range(4)]
    with _ForbidRoutingOps(_SELECTION_OPS):
        coarse = sparse_piper_coarse_residual(
            query, key, value, coarse_gate, routing="mean", coarse_scale=head_dim**-0.5
        )
    assert coarse.shape == shape
    assert torch.isfinite(coarse).all()


@pytest.mark.parametrize("blocks", [3, 513, 65536])
@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=[pytest.mark.gpu, _requires_native])]
)
def test_canonical_routes_cover_heads_tail_and_uint16_limit(blocks, device):
    routes = torch.empty((2, 3, 2 * blocks), dtype=torch.uint16, device=device)
    expected = torch.arange(blocks, dtype=torch.int32).repeat(2).to(torch.uint16).expand(2, 3, -1)
    dispatch.fill_full_keep_routes(routes, blocks)
    torch.testing.assert_close(routes.cpu(), expected, atol=0, rtol=0)
    if device == "cuda":
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            dispatch.fill_full_keep_routes(routes, blocks)
        routes.zero_()
        graph.replay()
        torch.testing.assert_close(routes.cpu(), expected, atol=0, rtol=0)


def test_full_keep_keeps_input_validation():
    query = torch.randn(1, 3, 64, 128)
    layout = _resolve_layout([1.0] * 3, 1, query.device)
    with pytest.raises(ValueError, match="batch/head/feature"):
        _routing.packed_routes_from_sequences(query, query[:, :2], layout, contracts.MEAN_ROUTING)
    public_query = torch.randn(1, 64, 3, 128)
    config = SparsePiperConfig((1.0, 1.0, 1.0))
    with pytest.raises(ValueError, match="matching batch/sequence/features"):
        sparse_piper_attention(
            public_query,
            public_query[:, :, :2],
            public_query[:, :, :2],
            config,
            sparse_key_blocks=1,
        )


@pytest.mark.gpu
@_requires_native
@pytest.mark.parametrize("routing", ["minmax", "mean"])
@pytest.mark.parametrize("sequence", [193, 1797])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("ratio", [0.999, 1.0])
def test_full_keep_attention_matches_score_selected_routes_and_skips_routing_kernels(
    routing, sequence, head_dim, ratio
):
    torch.manual_seed(703)
    operands = [
        torch.randn(1, sequence, 2, head_dim, device="cuda", dtype=torch.bfloat16) for _ in range(3)
    ]
    sparse_key_blocks = sequence // 64
    expected = sparse_piper_attention(
        *operands,
        SparsePiperConfig((1.0, 0.5), routing=routing),
        sparse_key_blocks=sparse_key_blocks,
    )

    full_keep = SparsePiperConfig((ratio, ratio), routing=routing)
    with (
        capture_triton_launches() as launched,
        _ForbidRoutingOps(
            _SCORE_AND_SUMMARY_OPS,
            forbidden_fp32_4d_dims=(head_dim, sparse_key_blocks),
        ),
    ):
        actual = sparse_piper_attention(*operands, full_keep, sparse_key_blocks=sparse_key_blocks)

    assert launched
    torch.testing.assert_close(actual[:, :, :1], expected[:, :, :1], atol=0, rtol=0)
    assert all(
        "summary" not in name and "score" not in name and "radix" not in name for name in launched
    ), f"full keep launched routing kernels: {launched}"
    if torch.version.hip is None and head_dim == 64:
        assert all("full_keep" not in name for name in launched), (
            f"NVIDIA D64 full keep unexpectedly materialized full routes: {launched}"
        )


@pytest.mark.gpu
@_requires_native
def test_full_keep_attention_replays_cleanly_under_cuda_graph():
    torch.manual_seed(704)
    operands = [torch.randn(1, 193, 2, 128, device="cuda", dtype=torch.bfloat16) for _ in range(3)]
    config = SparsePiperConfig((1.0, 1.0), routing="minmax")
    expected = sparse_piper_attention(*operands, config, sparse_key_blocks=3).clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = sparse_piper_attention(*operands, config, sparse_key_blocks=3)
    actual.zero_()
    graph.replay()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
