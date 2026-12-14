"""Fixed-budget forced selection, dynamic tensor inputs, and graph reuse."""

from typing import Any

import pytest
import torch
from _accelerators import sparse_piper_native_available

from piper_kernels.attention import SparsePiperAttention
from piper_kernels.attention._sparse_piper import dispatch
from piper_kernels.attention._sparse_piper._budget import _ResolvedRouteLayout
from piper_kernels.attention._sparse_piper._routing import (
    PackedRouteAndCoarseBuilder,
    PackedRouteBuilder,
)
from piper_kernels.attention._sparse_piper.reference import coarse_attention
from piper_kernels.attention._sparse_piper.validation import validate_force_blocks


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def device(request):
    if request.param == "cuda" and not sparse_piper_native_available():
        pytest.skip("requires native sparse attention")
    return torch.device("cuda", 0) if request.param == "cuda" else torch.device("cpu")


def _layout(counts: list[int], device: torch.device) -> _ResolvedRouteLayout:
    offsets = [0]
    for count in counts:
        offsets.append(offsets[-1] + count)
    return _ResolvedRouteLayout(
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


@pytest.mark.parametrize("ties", [False, True])
@pytest.mark.parametrize("num_key_blocks", [65, 513])
def test_forced_routes_keep_exact_budget_and_scores(device, ties, num_key_blocks):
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
    builder = PackedRouteBuilder(
        _layout(budgets, device),
        batch=2,
        heads=3,
        query_blocks=6,
        sparse_key_blocks=num_key_blocks,
        device=device,
        force_block_mask=dispatch.build_force_block_bitmask(
            ids.to(device), counts.to(device), num_key_blocks
        ),
    )
    actual_scores = scores.to(device)
    for start, stop in ((0, 2), (2, 6)):
        builder.write(actual_scores[:, :, start:stop], query_block_offset=start)
    torch.testing.assert_close(builder.routes.indices.cpu(), expected, atol=0, rtol=0)
    torch.testing.assert_close(actual_scores.cpu(), scores, atol=0, rtol=0)


def test_forced_routes_leave_coarse_attention_unchanged(device):
    scores = torch.randn(1, 2, 4, 9, device=device)
    values = torch.randn(1, 2, 9, 64, device=device)
    ids = torch.tensor([[7, 6]] * 4, device=device, dtype=torch.int32)
    counts = torch.full((4,), 2, dtype=torch.int32, device=device)
    expected = coarse_attention(scores.clone(), values)
    builder = PackedRouteAndCoarseBuilder(
        _layout([2, 4], device),
        values,
        batch=1,
        heads=2,
        query_blocks=4,
        sparse_key_blocks=8,
        device=device,
        force_block_mask=dispatch.build_force_block_bitmask(ids, counts, 8),
    )
    builder.write(scores, query_block_offset=0)
    result = builder.finish()
    torch.testing.assert_close(result.coarse_output, expected, atol=0, rtol=0)
    assert set(result.routes.indices[0, 0, :2].cpu().tolist()) == {6, 7}


@pytest.mark.gpu
@pytest.mark.skipif(not sparse_piper_native_available(), reason="requires native sparse attention")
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
    attention = SparsePiperAttention((0.25, 0.5), routing=routing)
    result = attention(
        q,
        q,
        v,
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
@pytest.mark.skipif(not sparse_piper_native_available(), reason="requires native sparse attention")
def test_changing_forced_data_reuses_one_compiled_graph():
    device = torch.device("cuda", 0)
    attention = SparsePiperAttention((0.25,))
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

    compiled = torch.compile(attention, backend=backend, fullgraph=True)
    for active, first, second in ((0, 7, 6), (1, 7, 6), (2, 7, 6), (1, 4, 3)):
        ids[:, 0], ids[:, 1] = first, second
        counts.fill_(active)
        actual = compiled(
            q, q, v, sparse_key_blocks=8, force_block_indices=ids, force_block_counts=counts
        )
        expected = attention(
            q, q, v, sparse_key_blocks=8, force_block_indices=ids, force_block_counts=counts
        )
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert len(graphs) == 1


@pytest.mark.gpu
@pytest.mark.skipif(not sparse_piper_native_available(), reason="requires native sparse attention")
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
    attention = SparsePiperAttention((ratio, ratio), routing=routing)
    expected = attention(q, k, v, sparse_key_blocks=3)
    actual = attention(
        q, k, v, sparse_key_blocks=3, force_block_indices=ids, force_block_counts=counts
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
@pytest.mark.skipif(not sparse_piper_native_available(), reason="requires native sparse attention")
def test_graph_replay_reads_mutated_forced_ids_and_counts():
    import triton  # noqa: PLC0415 - GPU-only listener keeps CPU collection Triton-free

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
    attention = SparsePiperAttention((3 / 65, 17 / 65), routing="mean")

    def run():
        return attention(
            q,
            k,
            v,
            sparse_key_blocks=num_key_blocks,
            sparse_query_blocks=4,
            scale=1e-4,
            force_block_indices=ids,
            force_block_counts=counts,
        )

    launched: dict[str, list[Any]] = {
        "sparse_piper_scatter_force_block_bits_kernel": [],
        "sparse_piper_single_load_radix_select_packed_routes_kernel": [],
    }

    def record_launch(metadata: Any) -> None:
        info = metadata.get()
        name = info.get("name")
        if name in launched:
            launched[name].append(info["function"])

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    triton.knobs.runtime.launch_enter_hook.add(record_launch)
    try:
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
    finally:
        triton.knobs.runtime.launch_enter_hook.remove(record_launch)
    for name, functions in launched.items():
        assert len(functions) >= 4, (name, functions)
        assert len(set(functions)) == 1, (name, functions)
