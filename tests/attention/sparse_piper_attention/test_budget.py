"""Semantic ratio and physical route-layout tests."""

import pytest
import torch
from _accelerators import sparse_piper_native_available
from torch.utils._python_dispatch import TorchDispatchMode

from piper_kernels.attention import SparsePiperAttention


def test_h3_ratio_profile_resolves_exact_physical_budget() -> None:
    attention = SparsePiperAttention((0.2, 0.4, 0.6))

    assert attention.resolve_head_keep_blocks(1036) == (207, 414, 622)


def test_ratio_rounding_is_consistent_across_head_profiles() -> None:
    assert SparsePiperAttention((0.3,) * 4).resolve_head_keep_blocks(8) == (3, 3, 2, 2)
    assert SparsePiperAttention((0.3,) * 2).resolve_head_keep_blocks(8) == (3, 2)


def test_largest_remainder_rounding_preserves_nearest_total() -> None:
    attention = SparsePiperAttention((0.5, 0.5))

    assert attention.resolve_head_keep_blocks(3) == (2, 1)


def test_minimum_route_does_not_reduce_a_dense_head() -> None:
    attention = SparsePiperAttention((0.001, 1.0))

    assert attention.resolve_head_keep_blocks(100) == (1, 100)


def test_budget_query_uses_host_configuration_only() -> None:
    class NoTensorOperations(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            raise AssertionError(f"budget query performed a tensor operation: {func}")

    attention = SparsePiperAttention((0.2, 0.4, 0.6))
    with NoTensorOperations():
        assert attention.resolve_head_keep_blocks(1036) == (207, 414, 622)
        assert attention.resolve_head_keep_blocks(1) == (1, 1, 1)
        assert attention.resolve_head_keep_blocks(65536) == (13107, 26214, 39322)


@pytest.mark.parametrize("sparse_key_blocks", [0, 65537])
def test_budget_query_rejects_out_of_range_prefix(sparse_key_blocks):
    with pytest.raises(ValueError, match="sparse key block count"):
        SparsePiperAttention((0.5,)).resolve_head_keep_blocks(sparse_key_blocks)


@pytest.mark.parametrize("sparse_key_blocks", [True, 1.5])
def test_budget_query_requires_integer_prefix(sparse_key_blocks):
    with pytest.raises(TypeError, match="must be an integer"):
        SparsePiperAttention((0.5,)).resolve_head_keep_blocks(sparse_key_blocks)


@pytest.mark.parametrize(
    "ratios",
    [(), (-0.1,), (0.0, 0.5), (1e-9,), (1.1,), (float("nan"),), (float("inf"),)],
)
def test_ratio_profile_rejects_invalid_values(ratios: tuple[float, ...]) -> None:
    with pytest.raises(ValueError, match="head keep ratios"):
        SparsePiperAttention(ratios)


@pytest.mark.parametrize("bad_ratio", [True, False, "0.5"])
def test_ratio_profile_rejects_non_numeric_scalars(bad_ratio: object) -> None:
    with pytest.raises(TypeError, match="head keep ratios"):
        SparsePiperAttention(bad_ratio)  # type: ignore[arg-type]


def test_scalar_and_zero_ratio_profiles_resolve_budgets() -> None:
    scalar = SparsePiperAttention(0.5)
    assert scalar.head_keep_ratios == (0.5,)
    assert scalar.resolve_head_keep_blocks(10) == (5,)
    assert scalar.resolve_head_keep_blocks(10, num_heads=4) == (5, 5, 5, 5)
    assert SparsePiperAttention(torch.tensor(0.25)).resolve_head_keep_blocks(8, num_heads=2) == (
        2,
        2,
    )

    zero_scalar = SparsePiperAttention(0.0)
    assert zero_scalar.head_keep_ratios == (0.0,)
    assert zero_scalar.resolve_head_keep_blocks(100_000) == (0,)
    assert zero_scalar.resolve_head_keep_blocks(100_000, num_heads=32) == (0,) * 32

    zero_heads = SparsePiperAttention((0.0, 0.0))
    assert zero_heads.resolve_head_keep_blocks(8048) == (0, 0)
    with pytest.raises(ValueError, match="one value per head"):
        zero_heads.resolve_head_keep_blocks(8048, num_heads=4)


def test_ratio_profile_rejects_integer_tensor() -> None:
    with pytest.raises(TypeError, match="floating-point"):
        SparsePiperAttention(torch.tensor([1], dtype=torch.int32))


@pytest.mark.gpu
@pytest.mark.skipif(not sparse_piper_native_available(), reason="requires native sparse attention")
def test_route_metadata_survives_graph_capture_and_host_allocation_reuse() -> None:
    torch.manual_seed(911)
    query = torch.randn((1, 5 * 64, 2, 64), device="cuda", dtype=torch.bfloat16)
    key = torch.randn_like(query)
    value = torch.randn_like(query)
    attentions = (SparsePiperAttention((0.25, 0.5)), SparsePiperAttention((0.75, 1.0)))
    assert attentions[0].resolve_head_keep_blocks(4) == (1, 2)
    assert attentions[1].resolve_head_keep_blocks(4) == (3, 4)

    expected = [attn(query, key, value, sparse_key_blocks=4).clone() for attn in attentions]
    graphs, outputs = [], []
    for attn in attentions:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outputs.append(attn(query, key, value, sparse_key_blocks=4))
        graphs.append(graph)
    for _ in range(16):
        torch.empty(5, dtype=torch.int32, pin_memory=True).fill_(-1)
    for graph, output in zip(reversed(graphs), reversed(outputs), strict=True):
        output.zero_()
        graph.replay()
    for actual, want in zip(outputs, expected, strict=True):
        torch.testing.assert_close(actual, want, atol=0, rtol=0)
