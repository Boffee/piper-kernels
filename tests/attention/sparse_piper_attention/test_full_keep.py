"""Full physical budgets bypass routing selection while keeping dense semantics."""

import pytest
import torch
from _accelerators import forbid_triton_driver, sparse_piper_native_available
from torch.utils._python_dispatch import TorchDispatchMode

from piper_kernels import SparsePiperAttention, sparse_piper_coarse_residual
from piper_kernels.attention.sparse_piper_attention import _backend, _routing
from piper_kernels.attention.sparse_piper_attention._budget import (
    _normalize_head_keep_ratios,
    _resolve_route_layout,
)
from piper_kernels.attention.sparse_piper_attention._contracts import _MEAN_ROUTING

requires_native = pytest.mark.skipif(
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


@pytest.mark.parametrize("routing", ["minmax", "mean"])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("ratio", [0.999, 1.0])
def test_full_keep_cpu_skips_selection_and_matches_score_selected_head(routing, head_dim, ratio):
    torch.manual_seed(701)
    query = torch.randn(1, 193, 2, head_dim, dtype=torch.bfloat16)
    key = torch.randn_like(query)
    value = torch.randn_like(query)
    full_keep = SparsePiperAttention((ratio, ratio), routing=routing)
    assert full_keep.resolve_head_keep_blocks(3) == (3, 3)

    mixed = SparsePiperAttention((1.0, 0.5), routing=routing)
    expected = mixed(query, key, value, sparse_key_blocks=3)
    with (
        forbid_triton_driver("CPU full keep invoked GPU kernels"),
        _ForbidRoutingOps(_SELECTION_OPS),
    ):
        actual = full_keep(query, key, value, sparse_key_blocks=3)
    torch.testing.assert_close(actual[:, :, :1], expected[:, :, :1], atol=0, rtol=0)


@pytest.mark.parametrize("head_dim", [64, 128])
def test_full_keep_preserves_coarse_scores_and_output(head_dim):
    query = torch.randn(1, 2, 4, head_dim)
    key = torch.randn(1, 2, 3, head_dim)
    value = torch.randn(1, 2, 3, head_dim)
    layout = _resolve_route_layout(_normalize_head_keep_ratios([1.0] * 2), 2, query.device)
    with _ForbidRoutingOps(_SELECTION_OPS):
        result = _routing.packed_routes_and_coarse_from_summaries(
            query,
            key,
            key[:, :, :0],
            value,
            layout,
            sparse_key_blocks=2,
            coarse_scale=0.125,
            routing_mode=_MEAN_ROUTING,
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
        full_keep = SparsePiperAttention((1.0, 1.0), routing="mean")(
            query, key, value, sparse_key_blocks=2, scale=head_dim**-0.5
        )
    assert coarse.shape == full_keep.shape == shape
    assert torch.isfinite(coarse).all()


@pytest.mark.parametrize("blocks", [3, 513, 65536])
@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=[pytest.mark.gpu, requires_native])]
)
def test_canonical_routes_cover_heads_tail_and_uint16_limit(blocks, device):
    routes = torch.empty((2, 3, 2 * blocks), dtype=torch.uint16, device=device)
    expected = torch.arange(blocks, dtype=torch.int32).repeat(2).to(torch.uint16).expand(2, 3, -1)
    _backend.fill_full_keep_routes(routes, blocks)
    torch.testing.assert_close(routes.cpu(), expected, atol=0, rtol=0)
    if device == "cuda":
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            _backend.fill_full_keep_routes(routes, blocks)
        routes.zero_()
        graph.replay()
        torch.testing.assert_close(routes.cpu(), expected, atol=0, rtol=0)


def test_full_keep_keeps_input_validation():
    query = torch.randn(1, 3, 64, 128)
    layout = _resolve_route_layout(_normalize_head_keep_ratios([1.0] * 3), 1, query.device)
    with pytest.raises(ValueError, match="batch/head/feature"):
        _routing.packed_routes_from_sequences(query, query[:, :2], layout, _MEAN_ROUTING)
    public_query = torch.randn(1, 64, 3, 128)
    attention = SparsePiperAttention((1.0, 1.0, 1.0))
    with pytest.raises(ValueError, match="matching batch/sequence/features"):
        attention(public_query, public_query[:, :, :2], public_query[:, :, :2], sparse_key_blocks=1)


@pytest.mark.gpu
@requires_native
@pytest.mark.parametrize("routing", ["minmax", "mean"])
@pytest.mark.parametrize("sequence", [193, 1797])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("ratio", [0.999, 1.0])
def test_full_keep_attention_matches_score_selected_routes_and_skips_routing_kernels(
    routing, sequence, head_dim, ratio
):
    import triton  # noqa: PLC0415 - GPU-only launch hook keeps CPU collection Triton-free

    torch.manual_seed(703)
    operands = [
        torch.randn(1, sequence, 2, head_dim, device="cuda", dtype=torch.bfloat16) for _ in range(3)
    ]
    sparse_key_blocks = sequence // 64
    expected = SparsePiperAttention((1.0, 0.5), routing=routing)(
        *operands, sparse_key_blocks=sparse_key_blocks
    )

    launched: list[str] = []

    def _record_launch(metadata) -> None:
        data = metadata.get()
        if isinstance(data, dict) and "name" in data:
            launched.append(str(data["name"]))

    full_keep = SparsePiperAttention((ratio, ratio), routing=routing)
    triton.knobs.runtime.launch_enter_hook.add(_record_launch)
    try:
        with _ForbidRoutingOps(
            _SCORE_AND_SUMMARY_OPS,
            forbidden_fp32_4d_dims=(head_dim, sparse_key_blocks),
        ):
            actual = full_keep(*operands, sparse_key_blocks=sparse_key_blocks)
    finally:
        triton.knobs.runtime.launch_enter_hook.remove(_record_launch)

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
@requires_native
def test_full_keep_attention_replays_cleanly_under_cuda_graph():
    torch.manual_seed(704)
    operands = [torch.randn(1, 193, 2, 128, device="cuda", dtype=torch.bfloat16) for _ in range(3)]
    attention = SparsePiperAttention((1.0, 1.0), routing="minmax")
    expected = attention(*operands, sparse_key_blocks=3).clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = attention(*operands, sparse_key_blocks=3)
    actual.zero_()
    graph.replay()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
