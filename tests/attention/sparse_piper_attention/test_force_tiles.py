"""Fixed-budget forced selection, dynamic tensor inputs, and graph reuse."""

import pytest
import torch
from _accelerators import sparse_piper_native_available

from piper_kernels import SparsePiperAttention, sparse_piper_coarse_residual


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def device(request):
    if request.param == "cuda" and not sparse_piper_native_available():
        pytest.skip("requires native sparse attention")
    return torch.device("cuda", 0) if request.param == "cuda" else torch.device("cpu")


def _forced_oracle(
    scores: torch.Tensor,
    ids: torch.Tensor,
    counts: torch.Tensor,
    budgets: tuple[int, ...],
) -> torch.Tensor:
    query_blocks, _ = ids.shape
    selected = torch.zeros((query_blocks, len(budgets)), dtype=torch.float32)
    for q_block in range(query_blocks):
        forced = set(ids[q_block, : int(counts[q_block].item())].tolist())
        for head, budget in enumerate(budgets):
            others = sorted(
                (k for k in range(scores.shape[-1]) if k not in forced),
                key=lambda k: (-float(scores[head, q_block, k]), k),
            )
            chosen = sorted(forced | set(others[: budget - len(forced)]))
            selected[q_block, head] = sum(chosen) / len(chosen)
    return selected


def _distinct_block_inputs(
    *,
    num_key_blocks: int,
    heads: int,
    head_dim: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Store normalized block index in V[..., 0] so uniform attention reads block mean.
    total_blocks = num_key_blocks + 1
    query = torch.zeros((1, total_blocks * 64, heads, head_dim), device=device, dtype=dtype)
    key = torch.zeros((1, total_blocks * 64, heads, head_dim), device=device, dtype=dtype)
    value = (
        (torch.arange(total_blocks, device=device, dtype=dtype) / total_blocks)
        .repeat_interleave(64)[None, :, None, None]
        .expand_as(query)
        .contiguous()
    )
    return query, key, value


@pytest.mark.parametrize("ties", [False, True])
@pytest.mark.parametrize("num_key_blocks", [65, 513])
def test_forced_routes_keep_exact_budget_and_scores(device, ties, num_key_blocks):
    budgets = (3, 17)
    heads = len(budgets)
    query_blocks = 6
    generator = torch.Generator().manual_seed(83)
    ranks = torch.stack(
        [
            torch.stack(
                [torch.randperm(num_key_blocks, generator=generator) for _ in range(query_blocks)]
            )
            for _ in range(heads)
        ]
    )
    if ties:
        ranks.zero_()
    # Cover both 32-bit membership word boundaries (31/32) and >512 multi-tile selection (513).
    last_key = num_key_blocks - 1
    ids_sparse = torch.tensor(
        [[last_key, 31, 32, -999], [32, 0, last_key, -999], [31, 32, last_key, -999]] * 2,
        dtype=torch.int32,
        device=device,
    )
    counts_sparse = torch.tensor([0, 1, 3, 2, 3, 0], dtype=torch.int32, device=device)
    ids = torch.full((num_key_blocks + 1, 4), -999, dtype=torch.int32, device=device)
    ids[:query_blocks] = ids_sparse
    counts = torch.zeros(num_key_blocks + 1, dtype=torch.int32, device=device)
    counts[:query_blocks] = counts_sparse

    attention = SparsePiperAttention((3 / num_key_blocks, 17 / num_key_blocks), routing="mean")
    assert attention.resolve_head_keep_blocks(num_key_blocks) == budgets
    expected = _forced_oracle(ranks.float(), ids_sparse.cpu(), counts_sparse.cpu(), budgets)

    query, key, value = _distinct_block_inputs(
        num_key_blocks=num_key_blocks,
        heads=heads,
        head_dim=64,
        device=device,
        dtype=torch.float32,
    )
    if not ties:
        # Encode base-32 ranks per query block into dedicated feature pairs so scores are exact
        # and tie-free for >64 blocks in D64 without floating-point rounding drift.
        centered = ranks - (num_key_blocks // 2)
        for q_block in range(query_blocks):
            query[0, q_block * 64 : (q_block + 1) * 64, :, 2 * q_block] = 32.0
            query[0, q_block * 64 : (q_block + 1) * 64, :, 2 * q_block + 1] = 1.0
            for head in range(heads):
                for k_block in range(num_key_blocks):
                    rank = int(centered[head, q_block, k_block].item())
                    hi = rank // 32
                    lo = rank - hi * 32
                    key[0, k_block * 64 : (k_block + 1) * 64, head, 2 * q_block] = float(hi)
                    key[0, k_block * 64 : (k_block + 1) * 64, head, 2 * q_block + 1] = float(lo)

    actual = attention(
        query,
        key,
        value,
        sparse_key_blocks=num_key_blocks,
        scale=1e-6,
        force_tile_ids=ids,
        force_tile_counts=counts,
    )
    # Dense suffix block is index num_key_blocks, attended in addition to the sparse prefix.
    expected_with_dense = (
        expected * torch.tensor(budgets, dtype=torch.float32) + num_key_blocks
    ) / ((torch.tensor(budgets, dtype=torch.float32) + 1.0) * (num_key_blocks + 1))
    block_means = (
        actual[0, : query_blocks * 64, :, 0].float().reshape(query_blocks, 64, heads).mean(1)
    )
    torch.testing.assert_close(block_means.cpu(), expected_with_dense, atol=8e-5, rtol=0)


def test_forced_routes_leave_coarse_residual_unchanged(device):
    torch.manual_seed(91)
    shape = (1, 4 * 64, 2, 64)
    query, key, value, gate = [
        torch.randn(shape, device=device, dtype=torch.bfloat16) for _ in range(4)
    ]
    expected_coarse = sparse_piper_coarse_residual(
        query, key, value, gate, routing="minmax", coarse_scale=0.125
    )

    q_zero = torch.zeros_like(query)
    v_blocks = (
        torch.arange(4, device=device, dtype=torch.bfloat16)
        .repeat_interleave(64)[None, :, None, None]
        .expand_as(q_zero)
        .contiguous()
    )
    ids = torch.tensor([[1, 2]] * 4, device=device, dtype=torch.int32)
    counts = torch.full((4,), 2, dtype=torch.int32, device=device)
    out = SparsePiperAttention((0.5, 1.0), routing="minmax")(
        q_zero,
        q_zero,
        v_blocks,
        sparse_key_blocks=3,
        force_tile_ids=ids,
        force_tile_counts=counts,
    )
    # Head 0 keeps forced sparse blocks {1, 2} plus the dense suffix block 3.
    actual_coarse = sparse_piper_coarse_residual(
        query, key, value, gate, routing="minmax", coarse_scale=0.125
    )
    torch.testing.assert_close(actual_coarse, expected_coarse, atol=0, rtol=0)
    torch.testing.assert_close(
        out[0, :, 0, 0].float(), torch.full((4 * 64,), 2.0, device=device), atol=0.05, rtol=0
    )


@pytest.mark.parametrize("routing", ["mean", "minmax"])
def test_public_forced_routes_and_dense_query_suffix(device, routing):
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
        force_tile_ids=ids,
        force_tile_counts=counts,
    )
    expected = torch.tensor([(7 + 0 + 8) / 3, (7 + 0 + 1 + 2 + 8) / 5], device=device)
    torch.testing.assert_close(
        result[0, : 8 * 64, :, 0].float(), expected.expand(8 * 64, 2), atol=0.04, rtol=0
    )
    torch.testing.assert_close(
        result[:, 8 * 64 :], torch.full_like(result[:, 8 * 64 :], 4), atol=0.04, rtol=0
    )


def test_changing_forced_data_reuses_one_compiled_graph(device):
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
            q, q, v, sparse_key_blocks=8, force_tile_ids=ids, force_tile_counts=counts
        )
        expected = attention(
            q, q, v, sparse_key_blocks=8, force_tile_ids=ids, force_tile_counts=counts
        )
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert len(graphs) == 1


@pytest.mark.parametrize("routing", ["mean", "minmax"])
@pytest.mark.parametrize("ratio", [0.34, 1.0])
def test_empty_forces_and_full_keep_match_baseline_with_gqa(device, routing, ratio):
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
    actual = attention(q, k, v, sparse_key_blocks=3, force_tile_ids=ids, force_tile_counts=counts)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("mistake", ["missing", "dtype", "shape", "stride"])
def test_forced_metadata_is_validated(mistake):
    query = torch.empty((1, 4 * 64, 1, 64), dtype=torch.bfloat16)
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
    attention = SparsePiperAttention((0.5,))
    with pytest.raises(ValueError, match="force"):
        attention(
            query,
            query,
            query,
            sparse_key_blocks=4,
            force_tile_ids=ids,
            force_tile_counts=counts,
        )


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
            force_tile_ids=ids,
            force_tile_counts=counts,
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        output = run()

    compiles: list[str] = []
    previous = triton.knobs.compilation.listener

    def listener(*, src, metadata, metadata_group, times, cache_hit) -> None:
        compiles.append(f"{src.fn.__name__}:{metadata['hash']}")

    triton.knobs.compilation.listener = listener
    try:
        for active, first in ((0, 1), (3, 2), (1, 64)):
            ids[:4, 0] = first
            counts[:4].fill_(active)
            graph.replay()
            expected = run()
            torch.testing.assert_close(output, expected, atol=0, rtol=0)
    finally:
        triton.knobs.compilation.listener = previous
    assert compiles == []
